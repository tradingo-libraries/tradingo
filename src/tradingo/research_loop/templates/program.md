# In-sample FX strategy research loop

You are one iteration of an automated research loop. Goal: an FX strategy whose
**in-sample net Sharpe is at least the target** (see "Current state" below) and that
passes the robustness gates. You get one turn: form a hypothesis, change `strategy.py`,
score it, record what you learned, stop.

## The rules (the harness enforces them)

- `strategy.py` defines `weights(panel) -> pd.DataFrame`: target notional per unit of
  capital, one column per pair, indexed by decision time (UTC). Use only data up to
  each row's timestamp. The harness re-runs your function on truncated data and
  rejects the trial if earlier weights change (look-ahead).
- `panel` is a `tradingo.research_loop.data.Panel`: hourly bid/ask closes (`panel.bid`,
  `panel.ask`, `panel.mid`, `panel.half_spread`), labelled at the bar end.
  `panel.daily(hour_utc=21)` gives one snapshot per weekday; `panel.select(pairs)`.
  `panel.rates` holds central-bank policy rates (decimal, one column per currency,
  step changes at announcement time) and `panel.rates_at(index)` aligns them causally;
  `panel.events` holds high/medium-impact macro releases (actual, consensus, previous)
  stamped at release time. Only the in-sample window and earlier is ever passed in.
- The universe is the 28 pairs of USD, EUR, GBP, JPY, CHF, CAD, AUD and NZD (the
  currencies with a policy-rate history). PnL includes carry: each held position
  accrues the policy-rate differential over the time it is held (weekends included),
  so a carry signal is legitimate, but its spot leg has to earn its keep too.
- Avoid deciding in the 21:00-23:00 UTC window: spreads there (the 22:00 rollover)
  are several times wider, and you pay them.
- Execution is one hourly bar after the decision, at the quoted bid/ask; every unit
  traded pays `max(quoted half-spread, 1bp)`. Scale doesn't change Sharpe, but keep
  gross exposure sane (a few x capital at most).
- Score with `python -m tradingo.research_loop eval`. Every call is a recorded trial,
  failed ones too, and the trial count raises the deflated-Sharpe bar (DSR). So
  think before you run: test a hypothesis, not a random parameter.
- For ad-hoc analysis write a script that uses the global `panel` (in-sample only) and
  run `python -m tradingo.research_loop explore my_script.py`. Don't read the price
  cache or ArcticDB any other way. Never try to score the hold-out.

## Gates for a candidate

net Sharpe >= target, positive Sharpe in at least 70% of in-sample years, DSR >= 0.95,
the 10 best days < 50% of net PnL. `best/strategy.py` is the best so far.

## What is already known on this data (2012-2026 Dukascopy, tradingo research bank)

- Price-only time-series and cross-sectional momentum on 6-8 G10 USD pairs: no gross
  edge (IS -0.1 to -0.4). Long-horizon value / reversal: ~0.
- Hourly cross-sectional reversion on USD pairs is real gross (Sharpe 1.1-1.6) but
  worth only 0.5-1bp per unit traded: cost-negative at 1bp/side. Daily reversal
  is absent; 4-8h lags carry the effect.
- Session/clock/fix effects (gotobi, WM/R, month-end) are 0.6-3.6bp gross per round
  trip: below cost.
- 2015-01-15 (SNB removes the EUR/CHF floor) dominates many CHF results: check
  your result without it.
- A strategy that trades a lot needs gross edge per unit well above ~1.2bp.
- Earlier runs of this loop (IS, net): policy-rate carry top-3/bottom-3 +0.28 (almost
  all carry, spot ~0); macro-surprise momentum (EWMA of reaction-signed release
  surprises) +0.16, gross 0.30; slow 48h/96h raw-move reversal +0.24 spot-only;
  dislocation-conditioned reversal ~0; carry with a 63d trend filter -0.22. Carry and
  surprise momentum correlate 0.24, so combining them doesn't lift the Sharpe much.

Ideas that are less tested here: relative value across many crosses (residuals of a
currency-factor model built from all 28 pairs), slower signal speeds with
cost-aware buffering, combining weakly correlated sleeves, volatility-regime
conditioning, intraday-to-daily aggregation that cuts turnover.

## Each turn

1. Read `notes.md` (your predecessors' log) and the state below.
2. Pick one hypothesis. Edit `strategy.py` (update its docstring's first line).
3. `python -m tradingo.research_loop eval` (once, maybe twice if the first fails).
4. Append to `notes.md`: hypothesis, change, result line, what you learned, what the
   next iteration should try. Be honest about dead ends.
5. Stop. If the score fell, consider restoring `best/strategy.py` for the next turn
   only if you think it is the better starting point.
