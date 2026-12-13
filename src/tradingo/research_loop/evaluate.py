"""Fixed evaluator for the in-sample research loop.

A strategy is a function ``weights(panel) -> DataFrame``: target notional per unit of
capital for each pair, decided with data up to and including each row's timestamp.
The evaluator owns everything after that, so iterations can't change the scoring:

- execution: a weight known at bar ``t`` trades ``exec_lag`` bars later, at that bar's
  quotes; it then earns the mid-to-mid return of every following bar it is held;
- costs: each traded unit pays ``max(quoted half-spread, cost_floor_bp)``;
- carry: a position in X/Y accrues the policy-rate differential (X minus Y) for the
  calendar time it is held, when the panel has rates (spot-only PnL would credit a
  short in a high yielder with its depreciation but not charge the carry it costs);
- PnL is summed into trading days ending at 21:00 UTC (NY close) and annualised over
  260 weekdays;
- look-ahead: the strategy is re-run on the panel cut at earlier dates and its weights
  on the shared rows must not change.

The strategy only ever receives the panel up to the end of the window it is scored
on, so in-sample runs can't read the hold-out.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .data import Panel

StrategyFn = Callable[[Panel], pd.DataFrame]

DAYS_PER_YEAR = 260
# trading day boundary: bars up to 21:00 UTC belong to that day
_DAY_SHIFT = pd.Timedelta(hours=3) - pd.Timedelta(nanoseconds=1)


class EvaluationError(Exception):
    """The strategy's output can't be scored (bad shape, NaN/inf, look-ahead...)."""


@dataclasses.dataclass(frozen=True)
class CostModel:
    cost_floor_bp: float = 1.0
    exec_lag: int = 1
    carry: bool = True


@dataclasses.dataclass
class Result:
    metrics: dict[str, Any]
    daily: pd.DataFrame  # spot, carry, gross (= spot + carry), cost, net; of capital
    weights: pd.DataFrame  # executed weights, hourly

    def summary(self) -> str:
        m = self.metrics
        years = " ".join(f"{y}:{s:+.2f}" for y, s in m["sharpe_by_year"].items())
        return (
            f"net Sharpe {m['sharpe_net']:+.2f} (gross {m['sharpe_gross']:+.2f}, "
            f"t {m['t_net']:+.2f}) | ann ret {m['ann_return_net']:+.2%} "
            f"vol {m['ann_vol']:.2%} | maxDD {m['maxdd_vol_units']:.2f} vol | "
            f"turnover {m['turnover_per_year']:.1f}x/yr, gross "
            f"{m['gross_bp_per_unit']:.2f}bp/unit vs cost "
            f"{m['cost_bp_per_unit']:.2f}bp/unit | +years {m['frac_positive_years']:.0%}"
            f"\n  by year: {years}"
        )


def _align_weights(raw: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    if not isinstance(raw, pd.DataFrame):
        raise EvaluationError(f"strategy returned {type(raw).__name__}, not DataFrame")
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise EvaluationError("weights need a DatetimeIndex")
    unknown = sorted(set(map(str, raw.columns)) - set(panel.pairs))
    if unknown:
        raise EvaluationError(f"weights for pairs outside the universe: {unknown}")
    values = raw.to_numpy(dtype="float64", na_value=np.nan)
    if np.isinf(values).any():
        raise EvaluationError("weights contain inf")
    idx = pd.DatetimeIndex(panel.bid.index)
    w = raw.astype("float64").sort_index()
    w = w[~w.index.duplicated(keep="last")]
    w_idx = pd.DatetimeIndex(w.index)
    if w_idx.tz is None:
        w.index = w_idx.tz_localize(idx.tz)
    w = w.reindex(w.index.union(idx)).ffill().reindex(idx)
    return w.reindex(columns=panel.pairs).fillna(0.0)


def backtest(
    weights: pd.DataFrame, panel: Panel, costs: CostModel = CostModel()
) -> Result:
    """Score target weights on ``panel`` (see module docstring for the rules)."""
    target = _align_weights(weights, panel)
    held = target.shift(costs.exec_lag).fillna(0.0)

    mid = panel.mid.ffill(limit=48)
    rets = mid.pct_change(fill_method=None).fillna(0.0)
    prev = held.shift(1).fillna(0.0)
    spot = (prev * rets).sum(axis=1)
    carry = _carry(prev, panel) if costs.carry else spot * 0.0

    half = panel.half_spread.ffill(limit=48)
    half = half.fillna(half.median())
    unit_cost = np.maximum(half, costs.cost_floor_bp / 1e4)
    traded = held.diff().abs()
    traded.iloc[0] = held.iloc[0].abs()
    cost = (traded * unit_cost).sum(axis=1)

    day = (pd.DatetimeIndex(panel.bid.index) + _DAY_SHIFT).normalize()
    # weekend bars (Friday after the close, Sunday before midnight) roll into Monday
    day = day + pd.to_timedelta(
        np.select([day.day_of_week == 5, day.day_of_week == 6], [2, 1], 0), unit="D"
    )
    daily = (
        pd.DataFrame({"spot": spot, "carry": carry, "cost": cost}).groupby(day).sum()
    )
    days = pd.bdate_range(daily.index.min(), daily.index.max(), tz=day.tz)
    daily = daily.reindex(days, fill_value=0.0)
    daily["gross"] = daily["spot"] + daily["carry"]
    daily["net"] = daily["gross"] - daily["cost"]

    turnover = float(traded.sum().sum())
    gross_exposure = held.abs().sum(axis=1)
    metrics = _metrics(daily, turnover, float(gross_exposure.mean()))
    return Result(metrics=metrics, daily=daily, weights=held)


def _carry(prev: pd.DataFrame, panel: Panel) -> pd.Series:
    """Rate differential earned by ``prev`` positions over each bar's elapsed time."""
    if panel.rates is None:
        raise EvaluationError("carry needs policy rates: the panel has none")
    held = [p for p in prev.columns if (prev[p] != 0).any()]
    missing = sorted(
        {c for p in held for c in (str(p)[:3], str(p)[4:])} - set(panel.rates.columns)
    )
    if missing:
        raise EvaluationError(f"no policy rates for {missing}: can't charge carry")
    rates = panel.rates_at().shift(1).bfill() / 100
    idx = pd.DatetimeIndex(prev.index)
    years = pd.Series(idx, index=idx).diff().dt.total_seconds().fillna(0.0) / (
        365.0 * 86400
    )
    diff = pd.DataFrame(
        {p: rates[str(p)[:3]] - rates[str(p)[4:]] for p in held}, index=idx
    )
    return (prev[held] * diff).sum(axis=1) * years


def _sharpe(x: pd.Series) -> float:
    sd = float(x.std())
    return float(x.mean()) / sd * math.sqrt(DAYS_PER_YEAR) if sd > 0 else 0.0


def _metrics(daily: pd.DataFrame, turnover: float, mean_gross: float) -> dict[str, Any]:
    net = daily["net"]
    n = len(net)
    years = n / DAYS_PER_YEAR
    vol = float(net.std()) * math.sqrt(DAYS_PER_YEAR)
    equity = net.cumsum()
    maxdd = float((equity.cummax() - equity).max())
    by_year = net.groupby(pd.DatetimeIndex(net.index).year).apply(_sharpe)
    top = net.sort_values(ascending=False)
    total_gross = float(daily["gross"].sum())
    total_carry = float(daily["carry"].sum())
    total_cost = float(daily["cost"].sum())
    sr_daily = float(net.mean()) / float(net.std()) if net.std() > 0 else 0.0
    return {
        "sharpe_net": _sharpe(net),
        "sharpe_gross": _sharpe(daily["gross"]),
        "t_net": sr_daily * math.sqrt(n),
        "ann_return_net": float(net.mean()) * DAYS_PER_YEAR,
        "ann_vol": vol,
        "maxdd_vol_units": maxdd / vol if vol > 0 else float("nan"),
        "turnover_per_year": turnover / years / mean_gross if mean_gross > 0 else 0.0,
        "mean_gross_exposure": mean_gross,
        "gross_bp_per_unit": total_gross / turnover * 1e4 if turnover > 0 else 0.0,
        "cost_bp_per_unit": total_cost / turnover * 1e4 if turnover > 0 else 0.0,
        "cost_share_of_gross": total_cost / total_gross if total_gross > 0 else None,
        "ann_carry": total_carry / years,
        "sharpe_spot_only": _sharpe(daily["spot"] - daily["cost"]),
        "sharpe_by_year": {int(str(k)): round(float(v), 3) for k, v in by_year.items()},
        "frac_positive_years": float((by_year > 0).mean()),
        "top10_days_share": (
            float(top.head(10).sum() / net.sum()) if net.sum() > 0 else None
        ),
        "skew": float(net.skew()),  # type: ignore[arg-type]
        "kurtosis": float(net.kurt()) + 3.0,  # type: ignore[arg-type]
        "sr_daily": sr_daily,
        "n_days": n,
        "start": str(pd.DatetimeIndex(net.index).min().date()),
        "end": str(pd.DatetimeIndex(net.index).max().date()),
    }


def check_causal(
    strategy: StrategyFn,
    panel: Panel,
    full: pd.DataFrame,
    n_cuts: int = 2,
    tol: float = 1e-9,
) -> None:
    """Raise if the weights at any row change when later data is removed."""
    idx = panel.bid.index
    full = full.sort_index()
    for frac in np.linspace(0.35, 0.8, n_cuts):
        cut = idx[int(len(idx) * frac)]
        part = strategy(panel.loc(None, cut))
        a = full.loc[:cut].reindex(columns=sorted(map(str, full.columns)))
        b = part.sort_index().reindex(index=a.index, columns=a.columns)
        diff = (a.fillna(0.0) - b.fillna(0.0)).abs()
        scale = a.abs().max().max()
        if diff.max().max() > tol * max(1.0, float(scale)):
            where = diff.max(axis=1).idxmax()
            raise EvaluationError(
                f"look-ahead: weights at {where} change when the panel ends at {cut}"
            )


def evaluate(
    strategy: StrategyFn,
    panel: Panel,
    start: pd.Timestamp,
    end: pd.Timestamp,
    costs: CostModel = CostModel(),
    n_causal_cuts: int = 2,
) -> Result:
    """Run ``strategy`` on data up to ``end`` and score it on ``[start, end]``.

    The strategy sees all history before ``start`` as warm-up; it never sees anything
    after ``end``.
    """
    visible = panel.loc(None, end)
    weights = strategy(visible)
    if n_causal_cuts:
        check_causal(strategy, visible, weights, n_cuts=n_causal_cuts)
    scored = visible.loc(start, None)
    return backtest(weights, scored, costs)


def deflated_sharpe(
    sr_daily: float,
    n_days: int,
    skew: float,
    kurtosis: float,
    trial_srs_daily: Sequence[float],
) -> dict[str, float]:
    """Bailey & Lopez de Prado deflated Sharpe ratio.

    ``trial_srs_daily`` are the daily Sharpe ratios of every trial so far (including
    this one). Returns the expected maximum Sharpe of that many unskilled trials
    (annualised) and the probability that this Sharpe beats it.
    """
    n_trials = max(len(trial_srs_daily), 1)
    nd = statistics.NormalDist()
    if n_trials > 1:
        var = statistics.pvariance(trial_srs_daily)
    else:
        var = 0.0
    # floor: trials that barely differ still count as noise around zero
    var = max(var, 1.0 / max(n_days, 1))
    gamma = 0.5772156649
    if n_trials > 1:
        sr0 = math.sqrt(var) * (
            (1 - gamma) * nd.inv_cdf(1 - 1 / n_trials)
            + gamma * nd.inv_cdf(1 - 1 / (n_trials * math.e))
        )
    else:
        sr0 = 0.0
    denom = 1 - skew * sr_daily + (kurtosis - 1) / 4 * sr_daily**2
    z = (sr_daily - sr0) * math.sqrt(max(n_days - 1, 1)) / math.sqrt(max(denom, 1e-12))
    return {
        "n_trials": float(n_trials),
        "expected_max_sharpe_null": sr0 * math.sqrt(DAYS_PER_YEAR),
        "dsr": nd.cdf(z),
    }
