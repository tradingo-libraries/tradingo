"""Workdir, trial ledger and the agent iteration loop.

A workdir holds one research loop:

    loop.json         settings, fixed at ``init`` (windows, universe, costs, target)
    program.md        the agent's instructions
    strategy.py       the strategy under test: ``weights(panel) -> DataFrame``
    notes.md          the agent's research log
    ledger.jsonl      every in-sample evaluation, failed ones included
    trials/           code and daily net PnL of each trial
    best/strategy.py  best in-sample strategy so far
    holdout.jsonl     hold-out evaluations (each one burns the hold-out a little)

Every evaluation is a trial: the ledger's trial count feeds the deflated Sharpe, so
the bar rises with every variant tried.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import importlib.resources
import json
import logging
import pathlib
import shlex
import shutil
import subprocess
import traceback
import types
from typing import Any, cast

import pandas as pd

from .data import CARRY_PAIRS, Panel, load_panel
from .evaluate import CostModel, EvaluationError, StrategyFn, deflated_sharpe, evaluate

logger = logging.getLogger(__name__)

DEFAULT_AGENT_CMD = (
    "claude -p --permission-mode acceptEdits"
    " --allowedTools 'Read,Edit,Write,Glob,Grep,Bash(python -m tradingo.research_loop *)'"
    " --disallowedTools 'Bash(python -m tradingo.research_loop holdout*)'"
)


@dataclasses.dataclass
class LoopConfig:
    cache_dir: str
    is_start: str = "2012-01-01"
    is_end: str = "2021-12-31 21:00"
    holdout_start: str = "2022-01-01"
    pairs: list[str] = dataclasses.field(default_factory=lambda: list(CARRY_PAIRS))
    cost_floor_bp: float = 1.0
    exec_lag: int = 1
    carry: bool = True
    n_causal_cuts: int = 2
    target_sharpe: float = 1.5
    min_positive_years: float = 0.7
    min_dsr: float = 0.95
    max_top10_days_share: float = 0.5

    @property
    def costs(self) -> CostModel:
        return CostModel(self.cost_floor_bp, self.exec_lag, self.carry)

    @classmethod
    def load(cls, workdir: pathlib.Path) -> LoopConfig:
        return cls(**json.loads((workdir / "loop.json").read_text()))


def _ts(value: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tz is None else ts


def _template(name: str) -> str:
    return (
        importlib.resources.files("tradingo.research_loop")
        .joinpath("templates", name)
        .read_text()
    )


def init_workdir(workdir: pathlib.Path, config: LoopConfig) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    if (workdir / "loop.json").exists():
        raise FileExistsError(f"{workdir} already has a loop.json")
    (workdir / "loop.json").write_text(json.dumps(dataclasses.asdict(config), indent=2))
    for name in ("program.md", "strategy.py"):
        target = workdir / name
        if not target.exists():
            target.write_text(_template(name))
    (workdir / "notes.md").touch()
    (workdir / "trials").mkdir(exist_ok=True)
    (workdir / "best").mkdir(exist_ok=True)


def load_strategy(path: pathlib.Path) -> tuple[StrategyFn, str]:
    """Import ``weights`` and the module docstring's first line from a file.

    Compiled from source every time: an iteration can rewrite the file within the
    same second at the same size, and a cached ``.pyc`` would then run the old code.
    """
    module = types.ModuleType(f"strategy_{path.stem}")
    module.__file__ = str(path)
    try:
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    except Exception as exc:
        raise EvaluationError(f"can't import {path}: {exc!r}") from exc
    fn = getattr(module, "weights", None)
    if not callable(fn):
        raise EvaluationError(f"{path} defines no weights(panel) function")
    doc = (module.__doc__ or "").strip().splitlines()
    return cast(StrategyFn, fn), (doc[0] if doc else "")


def read_ledger(workdir: pathlib.Path) -> list[dict[str, Any]]:
    path = workdir / "ledger.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _append(path: pathlib.Path, entry: dict[str, Any]) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def _hash(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


class Workdir:
    def __init__(self, path: str | pathlib.Path, panel: Panel | None = None):
        self.path = pathlib.Path(path)
        self.config = LoopConfig.load(self.path)
        self._panel = panel

    @property
    def panel(self) -> Panel:
        if self._panel is None:
            self._panel = load_panel(self.config.cache_dir, self.config.pairs)
        return self._panel

    def is_panel(self) -> Panel:
        """The panel as the agent may see it: nothing after the in-sample end."""
        return self.panel.loc(None, _ts(self.config.is_end))

    def is_candidate(self, entry: dict[str, Any]) -> bool:
        c = self.config
        m = entry.get("metrics") or {}
        top10 = m.get("top10_days_share")
        return (
            entry.get("status") == "ok"
            and m.get("sharpe_net", -1e9) >= c.target_sharpe
            and m.get("frac_positive_years", 0.0) >= c.min_positive_years
            and entry.get("dsr", 0.0) >= c.min_dsr
            and top10 is not None
            and top10 <= c.max_top10_days_share
        )

    def evaluate_is(
        self, strategy_file: str | None = None, source: str = "agent"
    ) -> dict[str, Any]:
        """Score a strategy file in-sample and record it as a trial."""
        path = self.path / (strategy_file or "strategy.py")
        ledger = read_ledger(self.path)
        code_hash = _hash(path)
        entry: dict[str, Any] = {
            "trial": len(ledger) + 1,
            "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "hash": code_hash,
            "source": source,
        }
        snapshot = self.path / "trials" / f"{entry['trial']:04d}-{code_hash}.py"
        shutil.copyfile(path, snapshot)
        c = self.config
        try:
            fn, description = load_strategy(path)
            entry["description"] = description
            result = evaluate(
                fn,
                self.panel,
                _ts(c.is_start),
                _ts(c.is_end),
                c.costs,
                n_causal_cuts=c.n_causal_cuts,
            )
        except Exception as exc:  # noqa: BLE001 - every failure is a recorded trial
            entry["status"] = "error"
            entry["error"] = "".join(traceback.format_exception_only(exc)).strip()
            entry["traceback"] = traceback.format_exc()[-4000:]
            _append(self.path / "ledger.jsonl", entry)
            return entry
        result.daily.to_parquet(snapshot.with_suffix(".pnl.parquet"))
        m = result.metrics
        srs = [e["metrics"]["sr_daily"] for e in ledger if e.get("status") == "ok"]
        srs.append(m["sr_daily"])
        entry["status"] = "ok"
        entry["metrics"] = m
        dsr = deflated_sharpe(m["sr_daily"], m["n_days"], m["skew"], m["kurtosis"], srs)
        entry.update(dsr)
        entry["summary"] = result.summary()
        best = self.best()
        entry["is_best"] = (
            best is None or m["sharpe_net"] > best["metrics"]["sharpe_net"]
        )
        if entry["is_best"]:
            shutil.copyfile(path, self.path / "best" / "strategy.py")
        entry["candidate"] = self.is_candidate(entry)
        _append(self.path / "ledger.jsonl", entry)
        return entry

    def best(self) -> dict[str, Any] | None:
        ok = [e for e in read_ledger(self.path) if e.get("status") == "ok"]
        return max(ok, key=lambda e: e["metrics"]["sharpe_net"]) if ok else None

    def status(self, last: int = 15) -> str:
        ledger = read_ledger(self.path)
        c = self.config
        lines = [
            f"in-sample {c.is_start} .. {c.is_end}; {len(ledger)} trials; target net "
            f"Sharpe >= {c.target_sharpe}, positive years >= {c.min_positive_years:.0%},"
            f" DSR >= {c.min_dsr}, top-10 days <= {c.max_top10_days_share:.0%} of PnL",
        ]
        best = self.best()
        if best:
            lines.append(
                f"best: trial {best['trial']} ({best['hash']}) "
                f"{best.get('description', '')}\n  {best['summary']}\n"
                f"  DSR {best['dsr']:.3f} vs null max Sharpe "
                f"{best['expected_max_sharpe_null']:.2f}"
            )
        lines.append("recent trials:")
        for e in ledger[-last:]:
            if e.get("status") == "ok":
                m = e["metrics"]
                lines.append(
                    f"  #{e['trial']:>3} {e['hash']} net {m['sharpe_net']:+.2f} gross "
                    f"{m['sharpe_gross']:+.2f} to {m['turnover_per_year']:.0f}x "
                    f"+yrs {m['frac_positive_years']:.0%} | {e.get('description', '')}"
                )
            else:
                lines.append(
                    f"  #{e['trial']:>3} {e['hash']} ERROR {e.get('error', '')}"
                )
        return "\n".join(lines)

    def evaluate_holdout(
        self, strategy_file: str = "best/strategy.py"
    ) -> dict[str, Any]:
        """Score a frozen strategy on the hold-out. Once per code hash, ever."""
        path = self.path / strategy_file
        code_hash = _hash(path)
        log = self.path / "holdout.jsonl"
        looks = (
            [json.loads(x) for x in log.read_text().splitlines() if x]
            if log.exists()
            else []
        )
        if any(x["hash"] == code_hash for x in looks):
            raise RuntimeError(f"{code_hash} has already been scored on the hold-out")
        fn, description = load_strategy(path)
        c = self.config
        result = evaluate(
            fn,
            self.panel,
            _ts(c.holdout_start),
            self.panel.bid.index.max(),
            c.costs,
            n_causal_cuts=0,
        )
        trial = [e for e in read_ledger(self.path) if e.get("hash") == code_hash]
        entry = {
            "look": len(looks) + 1,
            "time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "hash": code_hash,
            "description": description,
            "is_trial": trial[-1]["trial"] if trial else None,
            "is_sharpe_net": trial[-1]["metrics"]["sharpe_net"] if trial else None,
            "n_is_trials": len(read_ledger(self.path)),
            "metrics": result.metrics,
            "summary": result.summary(),
        }
        result.daily.to_parquet(self.path / f"holdout-{code_hash}.pnl.parquet")
        _append(log, entry)
        return entry

    def prompt(self) -> str:
        return (
            (self.path / "program.md").read_text()
            + "\n\n# Current state\n\n"
            + self.status()
            + "\n"
        )

    def run(
        self,
        iterations: int,
        agent_cmd: str = DEFAULT_AGENT_CMD,
        timeout_s: int = 3600,
    ) -> dict[str, Any] | None:
        """Run the agent ``iterations`` times; stop early on a candidate.

        After each agent turn the loop scores ``strategy.py`` itself unless the agent
        already did (same code hash), so every iteration leaves a trial.
        """
        for i in range(iterations):
            logger.info("iteration %d/%d", i + 1, iterations)
            try:
                subprocess.run(
                    shlex.split(agent_cmd),
                    input=self.prompt(),
                    text=True,
                    cwd=self.path,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                logger.warning("agent turn timed out after %ss", timeout_s)
            code_hash = _hash(self.path / "strategy.py")
            if not any(e["hash"] == code_hash for e in read_ledger(self.path)):
                self.evaluate_is(source="loop")
            found = [e for e in read_ledger(self.path) if e.get("candidate")]
            if found:
                logger.info("candidate found: trial %s", found[-1]["trial"])
                return found[-1]
        return None
