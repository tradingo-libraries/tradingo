import json
import pathlib
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from tradingo.research_loop.data import Panel, load_panel
from tradingo.research_loop.evaluate import (
    CostModel,
    EvaluationError,
    backtest,
    deflated_sharpe,
    evaluate,
)
from tradingo.research_loop.loop import LoopConfig, Workdir, init_workdir

USD_PAIRS = [
    "EUR/USD",
    "GBP/USD",
    "AUD/USD",
    "NZD/USD",
    "USD/JPY",
    "USD/CAD",
    "USD/CHF",
]


def _panel(
    pairs: Sequence[str] = ("EUR/USD", "USD/JPY"),
    start: str = "2019-01-01",
    periods: int = 24 * 400,
    seed: int = 0,
) -> Panel:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq="1h", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    mid = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 1e-3, (len(idx), len(pairs))), axis=0)),
        index=idx,
        columns=list(pairs),
    )
    half = mid * 0.5e-4  # 0.5bp half-spread
    ccys = sorted({c for p in pairs for c in (p[:3], p[4:])})
    rates = pd.DataFrame(0.0, index=idx[:1], columns=ccys)
    return Panel(mid - half, mid + half, rates=rates)


def test_backtest_constant_weight_pays_entry_cost_and_earns_returns() -> None:
    panel = _panel()
    w = pd.DataFrame(1.0, index=panel.bid.index[:1], columns=["EUR/USD"])
    res = backtest(w, panel, CostModel(cost_floor_bp=1.0, exec_lag=1))
    mid = panel.mid["EUR/USD"]
    # entered at bar 1 (one bar lag), so it earns the returns from bar 2 on
    gross = res.daily["gross"].sum()
    rets = mid.pct_change().iloc[2:].sum()
    assert gross == pytest.approx(rets, rel=1e-9)
    # one unit traded once at max(0.5bp, 1bp)
    assert res.daily["cost"].sum() == pytest.approx(1e-4)


def test_quoted_spread_above_floor_is_charged() -> None:
    panel = _panel()
    w = pd.DataFrame(1.0, index=panel.bid.index[:1], columns=["EUR/USD"])
    res = backtest(w, panel, CostModel(cost_floor_bp=0.1))
    assert res.daily["cost"].sum() == pytest.approx(0.5e-4, rel=1e-6)


def test_exec_lag_delays_returns() -> None:
    panel = _panel()
    mid = panel.mid["EUR/USD"]
    # perfect foresight of the next bar's return: lag 0 profits, lag 1 doesn't
    fwd = np.sign(mid.pct_change().shift(-1)).fillna(0).to_frame()
    lag0 = backtest(fwd, panel, CostModel(cost_floor_bp=0, exec_lag=0)).metrics
    lag1 = backtest(fwd, panel, CostModel(cost_floor_bp=0, exec_lag=1)).metrics
    assert lag0["sharpe_gross"] > 20
    assert abs(lag1["sharpe_gross"]) < 3


def test_unknown_pair_and_inf_rejected() -> None:
    panel = _panel()
    with pytest.raises(EvaluationError, match="outside the universe"):
        backtest(pd.DataFrame(1.0, index=panel.bid.index[:1], columns=["X/Y"]), panel)
    bad = pd.DataFrame(np.inf, index=panel.bid.index[:1], columns=["EUR/USD"])
    with pytest.raises(EvaluationError, match="inf"):
        backtest(bad, panel)


def test_lookahead_detected() -> None:
    panel = _panel()

    def peeking(p: Panel) -> pd.DataFrame:
        mid = p.mid
        return mid / mid.mean() - 1  # full-sample mean

    with pytest.raises(EvaluationError, match="look-ahead"):
        evaluate(peeking, panel, panel.bid.index[100], panel.bid.index[-1])


def test_strategy_never_sees_after_end() -> None:
    panel = _panel()
    end = panel.bid.index[len(panel.bid) // 2]
    seen: list[pd.Timestamp] = []

    def spy(p: Panel) -> pd.DataFrame:
        seen.append(p.bid.index.max())
        return pd.DataFrame(1.0, index=p.bid.index[:1], columns=["EUR/USD"])

    res = evaluate(spy, panel, panel.bid.index[10], end)
    assert max(seen) <= end
    assert res.weights.index.max() <= end


def test_daily_snapshot_is_causal() -> None:
    panel = _panel()
    daily = panel.daily(hour_utc=21)
    stamps = pd.DatetimeIndex(daily.bid.index)
    assert (stamps.hour == 21).all()
    assert (stamps.day_of_week < 5).all()
    stamp = daily.bid.index[5]
    assert daily.bid.loc[stamp, "EUR/USD"] == panel.bid.loc[:stamp, "EUR/USD"].iloc[-1]


def test_deflated_sharpe_falls_with_trials() -> None:
    srs = list(np.random.default_rng(1).normal(0, 0.03, 200))
    one = deflated_sharpe(0.08, 2600, 0.0, 3.0, [0.08])
    many = deflated_sharpe(0.08, 2600, 0.0, 3.0, srs + [0.08])
    assert one["dsr"] > many["dsr"]
    assert many["expected_max_sharpe_null"] > 0


@pytest.fixture
def workdir(tmp_path: pathlib.Path) -> pathlib.Path:
    cache = tmp_path / "cache"
    cache.mkdir()
    panel = _panel(USD_PAIRS, start="2018-01-01", periods=24 * 365 * 3)
    for pair in USD_PAIRS:
        pd.DataFrame({"bid": panel.bid[pair], "ask": panel.ask[pair]}).to_parquet(
            cache / f"{pair.replace('/', '')}.parquet"
        )
    assert panel.rates is not None
    panel.rates.to_parquet(cache / "rates.parquet")
    wd = tmp_path / "wd"
    cfg = LoopConfig(
        cache_dir=str(cache),
        is_start="2018-06-01",
        is_end="2019-12-31 21:00",
        holdout_start="2020-01-01",
        pairs=USD_PAIRS,
    )
    init_workdir(wd, cfg)
    return wd


def test_workdir_eval_records_trials_and_best(workdir: pathlib.Path) -> None:
    wd = Workdir(workdir)
    assert load_panel(wd.config.cache_dir, USD_PAIRS).pairs == USD_PAIRS
    first = wd.evaluate_is()
    assert first["status"] == "ok", first.get("traceback")
    assert first["is_best"]
    assert first["metrics"]["end"] <= "2019-12-31"
    (workdir / "strategy.py").write_text(
        "def weights(panel):\n    raise ValueError('x')\n"
    )
    second = wd.evaluate_is()
    assert second["status"] == "error" and "ValueError" in second["error"]
    ledger = [
        json.loads(x) for x in (workdir / "ledger.jsonl").read_text().splitlines()
    ]
    assert [e["trial"] for e in ledger] == [1, 2]
    assert len(list((workdir / "trials").glob("*.py"))) == 2
    assert "best: trial 1" in wd.status()


def test_holdout_scored_once(workdir: pathlib.Path) -> None:
    wd = Workdir(workdir)
    wd.evaluate_is()
    look = wd.evaluate_holdout()
    assert look["metrics"]["start"] >= "2020-01-01"
    assert look["is_trial"] == 1
    with pytest.raises(RuntimeError, match="already"):
        wd.evaluate_holdout()


def test_run_scores_agent_edit(workdir: pathlib.Path) -> None:
    wd = Workdir(workdir)
    # a fake "agent" that halves the baseline's speed
    agent = (
        "python -c \"import pathlib; p = pathlib.Path('strategy.py'); "
        "p.write_text(p.read_text().replace('halflife=16', 'halflife=32'))\""
    )
    assert wd.run(iterations=1, agent_cmd=agent) is None
    ledger = [
        json.loads(x) for x in (workdir / "ledger.jsonl").read_text().splitlines()
    ]
    assert len(ledger) == 1 and ledger[0]["source"] == "loop"
    assert (
        "halflife=32" in (workdir / "trials").glob("0001-*.py").__next__().read_text()
    )


def test_rewritten_strategy_is_not_served_from_bytecode_cache(
    workdir: pathlib.Path,
) -> None:
    wd = Workdir(workdir)
    template = (
        '"""w{n}"""\nimport pandas as pd\n\n\ndef weights(panel):\n'
        '    return pd.DataFrame({n}.0, index=panel.bid.index[:1], columns=["EUR/USD"])\n'
    )
    (workdir / "strategy.py").write_text(template.format(n=1))
    first = wd.evaluate_is()
    # same size, same second: a cached .pyc would still return the old weights
    (workdir / "strategy.py").write_text(template.format(n=2))
    second = wd.evaluate_is()
    assert first["description"] == "w1" and second["description"] == "w2"
    assert second["metrics"]["mean_gross_exposure"] == pytest.approx(
        2 * first["metrics"]["mean_gross_exposure"]
    )


def test_carry_accrues_rate_differential_over_calendar_time() -> None:
    panel = _panel()
    idx = panel.bid.index
    # EUR 5%, USD 1%: long EUR/USD earns 4%/yr of notional, by elapsed time
    rates = pd.DataFrame({"EUR": [5.0], "USD": [1.0], "JPY": [0.0]}, index=idx[:1])
    panel = Panel(panel.bid, panel.ask, rates=rates)
    w = pd.DataFrame(1.0, index=idx[:1], columns=["EUR/USD"])
    res = backtest(w, panel, CostModel(cost_floor_bp=0.0))
    held_years = (idx[-1] - idx[1]).total_seconds() / (365 * 86400)
    assert res.daily["carry"].sum() == pytest.approx(0.04 * held_years, rel=1e-6)
    no_carry = backtest(w, panel, CostModel(cost_floor_bp=0.0, carry=False))
    assert no_carry.daily["carry"].sum() == 0.0
    assert res.metrics["ann_carry"] > 0


def test_carry_without_rates_for_a_held_pair_is_an_error() -> None:
    panel = _panel()
    rates = pd.DataFrame({"EUR": [1.0], "USD": [1.0]}, index=panel.bid.index[:1])
    panel = Panel(panel.bid, panel.ask, rates=rates)
    w = pd.DataFrame(1.0, index=panel.bid.index[:1], columns=["USD/JPY"])
    with pytest.raises(EvaluationError, match="JPY"):
        backtest(w, panel)


def test_loc_truncates_rates_and_events() -> None:
    panel = _panel()
    idx = panel.bid.index
    events = pd.DataFrame(
        {"currency": ["EUR", "USD"], "actual": [1.0, 2.0]}, index=[idx[10], idx[-10]]
    )
    panel = Panel(panel.bid, panel.ask, rates=panel.rates, events=events)
    cut = panel.loc(None, idx[100])
    assert cut.events is not None and list(cut.events["actual"]) == [1.0]
    assert cut.bid.index.max() == idx[100]
