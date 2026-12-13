"""``python -m tradingo.research_loop`` / ``tradingo-research-loop``.

build-panel --cache-dir DIR             cache hourly bid/ask from ArcticDB
init WORKDIR --cache-dir DIR            new loop (settings fixed from here on)
eval [WORKDIR] [--file strategy.py]     score in-sample, record a trial
explore [WORKDIR] script.py             run a script with the in-sample panel
status [WORKDIR]                        ledger summary
run [WORKDIR] --iterations N            agent loop
holdout [WORKDIR] --confirm             score best/strategy.py on the hold-out
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import runpy
import sys

from .data import G10_PAIRS, build_macro, build_panel
from .loop import DEFAULT_AGENT_CMD, LoopConfig, Workdir, init_workdir


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tradingo-research-loop", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-panel")
    b.add_argument("--cache-dir", required=True)
    b.add_argument("--pairs", nargs="*", default=list(G10_PAIRS))
    b.add_argument("--overwrite", action="store_true")

    i = sub.add_parser("init")
    i.add_argument("workdir")
    i.add_argument("--cache-dir", required=True)
    i.add_argument("--is-start", default=LoopConfig.is_start)
    i.add_argument("--is-end", default=LoopConfig.is_end)
    i.add_argument("--holdout-start", default=LoopConfig.holdout_start)
    i.add_argument("--target-sharpe", type=float, default=LoopConfig.target_sharpe)
    i.add_argument("--cost-floor-bp", type=float, default=LoopConfig.cost_floor_bp)

    for name in ("eval", "status", "explore", "run", "holdout"):
        s = sub.add_parser(name)
        s.add_argument("workdir", nargs="?", default=".")
        if name == "eval":
            s.add_argument("--file", default="strategy.py")
        if name == "explore":
            s.add_argument("script")
        if name == "run":
            s.add_argument("--iterations", type=int, default=10)
            s.add_argument("--agent-cmd", default=DEFAULT_AGENT_CMD)
            s.add_argument("--timeout", type=int, default=3600)
        if name == "holdout":
            s.add_argument("--file", default="best/strategy.py")
            s.add_argument("--confirm", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = _parser().parse_args(argv)
    if args.cmd == "build-panel":
        written = build_panel(args.cache_dir, args.pairs, overwrite=args.overwrite)
        build_macro(args.cache_dir)
        print(
            f"cached {len(written)} pairs, policy rates and releases in {args.cache_dir}"
        )
        return 0
    if args.cmd == "init":
        cfg = LoopConfig(
            cache_dir=str(pathlib.Path(args.cache_dir).resolve()),
            is_start=args.is_start,
            is_end=args.is_end,
            holdout_start=args.holdout_start,
            target_sharpe=args.target_sharpe,
            cost_floor_bp=args.cost_floor_bp,
        )
        init_workdir(pathlib.Path(args.workdir), cfg)
        print(f"initialised {args.workdir}")
        return 0

    wd = Workdir(args.workdir)
    if args.cmd == "eval":
        entry = wd.evaluate_is(args.file)
        if entry["status"] != "ok":
            print(f"trial {entry['trial']} FAILED: {entry['error']}")
            return 1
        print(f"trial {entry['trial']} ({entry['hash']}): {entry['summary']}")
        print(
            f"  DSR {entry['dsr']:.3f} (null max Sharpe "
            f"{entry['expected_max_sharpe_null']:.2f} over {entry['trial']} trials)"
            f"{'  NEW BEST' if entry['is_best'] else ''}"
            f"{'  CANDIDATE' if entry['candidate'] else ''}"
        )
        return 0
    if args.cmd == "status":
        print(wd.status())
        return 0
    if args.cmd == "explore":
        runpy.run_path(args.script, init_globals={"panel": wd.is_panel()})
        return 0
    if args.cmd == "run":
        found = wd.run(args.iterations, args.agent_cmd, args.timeout)
        print(wd.status())
        return 0 if found else 2
    if args.cmd == "holdout":
        if not args.confirm:
            print("the hold-out is scored once per strategy: pass --confirm")
            return 1
        entry = wd.evaluate_holdout(args.file)
        print(json.dumps({k: v for k, v in entry.items() if k != "metrics"}, indent=1))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
