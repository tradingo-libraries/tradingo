"""Baseline: daily EWMAC trend on G10 USD pairs, inverse-vol sized.

Edit this file. ``weights(panel)`` must return target notional per unit of capital
(columns = pairs, index = decision times), using only data up to each row's time.
The first docstring line is the trial's description in the ledger: keep it current.
"""

import numpy as np
import pandas as pd

from tradingo.research_loop.data import Panel

PAIRS = ["EUR/USD", "GBP/USD", "AUD/USD", "NZD/USD", "USD/JPY", "USD/CAD", "USD/CHF"]


def weights(panel: Panel) -> pd.DataFrame:
    daily = panel.select(PAIRS).daily()
    mid = daily.mid
    rets = mid.pct_change(fill_method=None)
    vol = rets.ewm(halflife=20, min_periods=20).std() * np.sqrt(260)
    signal = mid.ewm(halflife=16).mean() - mid.ewm(halflife=64).mean()
    signal = signal / (mid * rets.ewm(halflife=20).std())
    signal = signal.clip(-2, 2)
    out: pd.DataFrame = signal * (0.1 / len(PAIRS)) / vol
    return out
