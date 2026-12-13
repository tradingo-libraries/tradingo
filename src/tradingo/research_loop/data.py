"""Hourly FX bid/ask panel for the in-sample research loop.

The panel is built once from ArcticDB (``prices_dukascopy_5min``, per-symbol
``<PAIR>.bid`` / ``<PAIR>.ask`` bars) and cached as one parquet file per pair, so an
evaluation never touches ArcticDB. Bars are the last 5-minute close in each hour,
labelled at the hour's end (UTC): a value at 10:00 was known at 10:00.
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

G10 = ("AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "NOK", "NZD", "SEK", "USD")

# Dukascopy pairs whose two currencies are both G10. Spot-only data has no carry, so
# pairs with a large rate differential (TRY, RUB, ZAR, MXN, BRL, ...) would book their
# depreciation trend without paying the carry that funds it: they are not tradable here.
G10_PAIRS = (
    "AUD/CAD",
    "AUD/CHF",
    "AUD/JPY",
    "AUD/NZD",
    "AUD/USD",
    "CAD/CHF",
    "CAD/JPY",
    "CHF/JPY",
    "EUR/AUD",
    "EUR/CAD",
    "EUR/CHF",
    "EUR/GBP",
    "EUR/JPY",
    "EUR/NOK",
    "EUR/NZD",
    "EUR/SEK",
    "EUR/USD",
    "GBP/AUD",
    "GBP/CAD",
    "GBP/CHF",
    "GBP/JPY",
    "GBP/NZD",
    "GBP/USD",
    "NZD/CAD",
    "NZD/CHF",
    "NZD/JPY",
    "NZD/USD",
    "USD/CAD",
    "USD/CHF",
    "USD/JPY",
    "USD/NOK",
    "USD/SEK",
)

# ForexFactory policy-rate releases (``economic_calendar_ff``), oldest first: a later
# series takes over where an earlier one stops. Norway and Sweden aren't covered.
RATE_SYMBOLS: dict[str, tuple[str, ...]] = {
    "USD": ("usd_federal_funds_rate",),
    "EUR": ("eur_main_refinancing_rate",),
    "GBP": ("gbp_official_bank_rate",),
    "JPY": ("jpy_overnight_call_rate", "jpy_boj_policy_rate"),
    "CHF": ("chf_libor_rate", "chf_snb_policy_rate"),
    "CAD": ("cad_overnight_rate",),
    "AUD": ("aud_cash_rate",),
    "NZD": ("nzd_official_cash_rate",),
}
CARRY_CCYS = tuple(RATE_SYMBOLS)
# pairs whose two currencies both have a policy-rate history
CARRY_PAIRS = tuple(
    p for p in G10_PAIRS if p[:3] in RATE_SYMBOLS and p[4:] in RATE_SYMBOLS
)
# The Fed sets a 25bp range and ForexFactory reports its top: use the middle.
_FED_RANGE_MID = 0.125
# Euro overnight rates track the ECB deposit facility, not the main refinancing
# rate: DFR = MRO - corridor (ECB announcements; the corridor is the MRO-DFR gap).
_ECB_CORRIDOR = (
    ("2008-10-09", 0.50),
    ("2009-05-13", 1.00),
    ("2011-04-13", 0.75),
    ("2013-05-08", 0.50),
    ("2013-11-13", 0.25),
    ("2015-12-09", 0.35),
    ("2016-03-16", 0.40),
    ("2019-09-18", 0.50),
    ("2024-09-18", 0.15),
)

# A quote further than this from its 30-day rolling median (in log terms) is a bad
# print (e.g. USD/CNH at 10x its level in 2025): masked.
_MAX_LOG_DEVIATION = 0.25
# A quoted spread wider than this is a bad or stale quote: masked.
_MAX_SPREAD_BP = 50.0


@dataclasses.dataclass(frozen=True)
class Panel:
    """Aligned bid/ask closes: one row per bar (UTC, bar end), one column per pair."""

    bid: pd.DataFrame
    ask: pd.DataFrame
    # policy rates in %, columns = currencies, indexed by announcement time (UTC)
    rates: pd.DataFrame | None = None
    # data releases: currency, symbol, impact, actual, consensus, previous; indexed by
    # release time (UTC)
    events: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        if not self.bid.index.equals(self.ask.index):
            raise ValueError("bid and ask must share an index")
        if list(self.bid.columns) != list(self.ask.columns):
            raise ValueError("bid and ask must share columns")

    @property
    def mid(self) -> pd.DataFrame:
        return (self.bid + self.ask) / 2

    @property
    def half_spread(self) -> pd.DataFrame:
        """Quoted half-spread as a fraction of mid."""
        return (self.ask - self.bid) / (self.ask + self.bid)

    @property
    def pairs(self) -> list[str]:
        return [str(c) for c in self.bid.columns]

    def _with(self, bid: pd.DataFrame, ask: pd.DataFrame) -> Panel:
        return dataclasses.replace(self, bid=bid, ask=ask)

    def loc(self, start: pd.Timestamp | None, end: pd.Timestamp | None) -> Panel:
        """Bars with ``start <= t <= end``; rates and events up to ``end`` (all history)."""
        out = self._with(self.bid.loc[start:end], self.ask.loc[start:end])
        if end is not None:
            out = dataclasses.replace(
                out,
                rates=None if self.rates is None else self.rates.loc[:end],
                events=None if self.events is None else self.events.loc[:end],
            )
        return out

    def select(self, pairs: Iterable[str]) -> Panel:
        cols = list(pairs)
        return self._with(self.bid[cols], self.ask[cols])

    def rates_at(self, index: pd.DatetimeIndex | None = None) -> pd.DataFrame:
        """Policy rates in force at each bar (or ``index``), in %."""
        if self.rates is None:
            raise ValueError("this panel has no policy rates")
        idx = pd.DatetimeIndex(self.bid.index if index is None else index)
        rates = self.rates.sort_index()
        return rates.reindex(rates.index.union(idx)).ffill().reindex(idx)

    def daily(self, hour_utc: int = 21) -> Panel:
        """One snapshot a weekday: the last bar at or before ``hour_utc`` (21 = NY close).

        Labelled at the snapshot time, so it is causal.
        """
        stamp = pd.DatetimeIndex(self.bid.index)
        cutoff = stamp.normalize() + pd.Timedelta(hours=hour_utc)
        # bars after the cutoff belong to the next day's snapshot
        day = cutoff.where(stamp <= cutoff, cutoff + pd.Timedelta(days=1))
        keep = day.day_of_week < 5
        bid = self.bid.ffill(limit=24)[keep].groupby(day[keep]).last()
        ask = self.ask.ffill(limit=24)[keep].groupby(day[keep]).last()
        bid.index.name = ask.index.name = None
        return self._with(bid, ask)


def clean_quotes(bid: pd.Series, ask: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Mask crossed, too-wide and far-off-level quotes (both sides together)."""
    mid = (bid + ask) / 2
    bad = (ask < bid) | (bid <= 0) | ~np.isfinite(mid)
    bad |= (ask - bid) / mid * 1e4 > _MAX_SPREAD_BP
    median = mid.where(~bad).rolling("30D", min_periods=24).median()
    bad |= np.abs(np.log(mid / median)) > _MAX_LOG_DEVIATION
    return bid.mask(bad), ask.mask(bad)


def _cache_file(cache_dir: pathlib.Path, pair: str) -> pathlib.Path:
    return cache_dir / f"{pair.replace('/', '')}.parquet"


def build_panel(
    cache_dir: str | pathlib.Path,
    pairs: Iterable[str] = G10_PAIRS,
    arctic_uri: str | None = None,
    library: str = "prices_dukascopy_5min",
    freq: str = "1h",
    overwrite: bool = False,
) -> list[str]:
    """Resample each pair's bid/ask 5-minute closes to ``freq`` and cache them.

    Returns the pairs written. Pairs already cached are skipped unless ``overwrite``.
    """
    import os

    from arcticdb import Arctic

    cache = pathlib.Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    lib = Arctic(arctic_uri or os.environ["TP_ARCTIC_URI"]).get_library(library)
    written = []
    for pair in pairs:
        out = _cache_file(cache, pair)
        if out.exists() and not overwrite:
            continue
        sides = {}
        for side in ("bid", "ask"):
            close = lib.read(f"{pair}.{side}", columns=["Close"]).data["Close"]
            close = close[~close.index.duplicated(keep="last")].sort_index()
            sides[side] = close.resample(freq, label="right", closed="left").last()
        bid, ask = clean_quotes(sides["bid"], sides["ask"])
        frame = pd.DataFrame({"bid": bid, "ask": ask}).dropna(how="all")
        frame.to_parquet(out)
        written.append(pair)
        logger.info("cached %s: %d rows", pair, len(frame))
    return written


def _policy_rates(lib: Any) -> pd.DataFrame:
    columns = {}
    for ccy, symbols in RATE_SYMBOLS.items():
        parts = []
        for sym in symbols:
            actual = pd.to_numeric(lib.read(sym).data["actual"], errors="coerce")
            parts.append(actual.dropna())
        series = pd.concat(parts).sort_index()
        columns[ccy] = series[~series.index.duplicated(keep="last")]
    rates = pd.DataFrame(columns).sort_index().ffill()
    rates["USD"] -= _FED_RANGE_MID
    corridor = pd.Series(
        [c for _, c in _ECB_CORRIDOR],
        index=pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d, _ in _ECB_CORRIDOR]),
    )
    rates["EUR"] -= (
        corridor.reindex(corridor.index.union(rates.index))
        .ffill()
        .reindex(rates.index)
        .fillna(0.5)
    )
    return rates


def _release_events(lib: Any, currencies: Iterable[str]) -> pd.DataFrame:
    catalog = lib.read("catalog").data
    catalog = catalog[
        catalog["currency"].isin(list(currencies))
        & catalog["impact"].isin(["high", "medium"])
    ].set_index("symbol")
    frames = []
    for sym, item in zip(catalog.index, lib.read_batch(list(catalog.index))):
        data = getattr(item, "data", None)
        if data is None:
            continue
        frame = data[["actual", "consensus", "previous"]].apply(
            pd.to_numeric, errors="coerce"
        )
        frame["symbol"] = sym
        frame["currency"] = catalog.loc[sym, "currency"]
        frame["impact"] = catalog.loc[sym, "impact"]
        frames.append(frame)
    events: pd.DataFrame = pd.concat(frames).sort_index()
    events.index.name = None
    return events


def build_macro(
    cache_dir: str | pathlib.Path,
    arctic_uri: str | None = None,
    library: str = "economic_calendar_ff",
) -> None:
    """Cache policy rates (``rates.parquet``) and release events (``events.parquet``)."""
    import os

    from arcticdb import Arctic

    cache = pathlib.Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    lib = Arctic(arctic_uri or os.environ["TP_ARCTIC_URI"]).get_library(library)
    _policy_rates(lib).to_parquet(cache / "rates.parquet")
    _release_events(lib, G10).to_parquet(cache / "events.parquet")


def load_panel(
    cache_dir: str | pathlib.Path, pairs: Iterable[str] = G10_PAIRS
) -> Panel:
    """Load cached pairs into one aligned panel (union of their bar stamps)."""
    cache = pathlib.Path(cache_dir)
    bids, asks = {}, {}
    for pair in pairs:
        path = _cache_file(cache, pair)
        if not path.exists():
            raise FileNotFoundError(f"{pair} is not cached in {cache}: run build-panel")
        frame = pd.read_parquet(path)
        bids[pair], asks[pair] = frame["bid"], frame["ask"]
    bid = pd.DataFrame(bids).sort_index()
    ask = pd.DataFrame(asks).reindex(bid.index)
    rates = events = None
    if (cache / "rates.parquet").exists():
        rates = pd.read_parquet(cache / "rates.parquet")
    if (cache / "events.parquet").exists():
        events = pd.read_parquet(cache / "events.parquet")
    return Panel(bid.astype("float64"), ask.astype("float64"), rates, events)
