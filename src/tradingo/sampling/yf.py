"""Yahoo Finance data provider."""

import logging
from typing import Any, cast

import numpy as np
import pandas as pd
import pycountry
import yfinance as yf
from arcticdb import VersionedItem
from arcticdb.version_store.library import Library

from tradingo import symbols

logger = logging.getLogger(__name__)


_CCY_CODES = {c.alpha_3 for c in pycountry.currencies}  # pyright: ignore


class ProviderDataError(Exception):
    """Raised if there is an issue with data availability
    or gathering from provider."""


def currency_to_symbol(maybe_currency: str) -> str:
    """Convert a currency pair to a YF currency symbol, prepending '=X'."""
    if (
        len(maybe_currency) == 6
        and maybe_currency[:3] in _CCY_CODES
        and maybe_currency[3:] in _CCY_CODES
    ):
        return maybe_currency + "=X"
    return maybe_currency


def symbol_to_currency(symbol: str) -> str:
    """Convert a currency pair to a YF currency symbol, prepending '=X'."""
    if (
        symbol.endswith("=X")
        and len(symbol) == 8
        and symbol[:3] in _CCY_CODES
        and symbol[3:6] in _CCY_CODES
    ):
        return symbol[:-2]
    return symbol


def _get_ticker(ticker: str) -> str:
    if (ticker_ := currency_to_symbol(ticker)) != ticker:
        logger.info("converting currency ticker %s to %s", ticker, ticker_)
        return ticker_
    return ticker


def sample_equity(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str = "1d",
    actions: bool = False,
    repair: bool = False,
) -> pd.DataFrame:
    """sample one symbol from yahoo finance"""

    ticker = _get_ticker(ticker)

    logger.info(
        "querying yfinance ticker=%s start=%s end=%s interval=%s",
        ticker,
        start_date,
        end_date,
        interval,
    )

    if not end_date:
        raise ValueError("end_date must be defined")

    prices = yf.download(
        [ticker],
        start=pd.Timestamp(start_date) if start_date else None,
        end=pd.Timestamp(end_date),
        interval=interval,
        actions=actions,
        repair=repair,
        multi_level_index=False,
        threads=False,
        group_by="ticker",
        auto_adjust=True,
        prepost=True,
        progress=False,
        keepna=True,
    )
    if prices is None:
        raise ProviderDataError(f"Yahoo Finance returned no data for {ticker=}")

    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index, utc=True)
    if not prices.index.tz:
        prices = prices.tz_localize("utc")

    if "Volume" in prices.columns:
        # yfinance returns Volume as int64 when the window has no missing
        # values and float64 when it does (e.g. prepost gaps), which trips
        # ArcticDB's strict dtype match on update() against already-stored
        # data. Pin it to float64 so every fetch is schema-compatible.
        prices["Volume"] = prices["Volume"].astype("float64")

    return cast(pd.DataFrame, prices.tz_convert("utc"))


@symbols.lib_provider(pricelib="{raw_price_lib}")  # pyright: ignore
def create_universe(
    pricelib: Library,
    instruments: pd.DataFrame,
    end_date: pd.Timestamp | None,
    start_date: pd.Timestamp | None,
    actions: bool = False,
) -> tuple[pd.DataFrame, ...]:
    """
    Create one arctic symbol for each OHLCV prices from yahoo finance.
    Each symbol contains all tickers defined for the universe.

    With ``actions``, also returns Dividends and Stock Splits panels (the raw
    symbols must have been sampled with ``sample_equity(actions=True)``).
    """
    fields = ["Open", "High", "Low", "Close", "Volume"]
    if actions:
        fields += ["Dividends", "Stock Splits"]

    start_date = pd.Timestamp(start_date) if start_date else None
    end_date = pd.Timestamp(end_date) if end_date else None

    def get_data(symbol: str) -> pd.DataFrame:
        item = cast(
            VersionedItem, pricelib.read(symbol, date_range=(start_date, end_date))
        )
        df = pd.DataFrame(item.data)
        if isinstance(df.index, pd.DatetimeIndex):
            df.index = (
                df.index.tz_localize("UTC")
                if df.index.tz is None
                else df.index.tz_convert("UTC")
            )
        return df

    available_symbols = pricelib.list_symbols()
    if missing_symbol := set(instruments.index.difference(available_symbols)):
        logger.warning(
            "some symbols are missing from the library: %s",
            missing_symbol,
        )

    # keys must be built from the same filtered list as the frames, otherwise
    # a missing symbol shifts every later label onto the wrong series.
    present_symbols = [
        symbol for symbol in instruments.index.to_list() if symbol in available_symbols
    ]
    if not present_symbols:
        # nothing sampled yet (e.g. a first run outside market hours):
        # empty frames are skipped by the publisher.
        return tuple(pd.DataFrame() for _ in fields)
    result = pd.concat(
        [get_data(symbol) for symbol in present_symbols],
        axis=1,
        keys=present_symbols,
    ).reorder_levels([1, 0], axis=1)
    return tuple(cast(pd.DataFrame, result[field]) for field in fields)


# Earnings events, one row per event. Raw symbols (one per ticker) and the
# universe table share these columns; the universe adds ``ticker`` first. A
# fixed long schema means adding or removing tickers never changes a stored
# schema (static-schema libraries can't take new columns).
EARNINGS_INDEX = "earnings_date"
EARNINGS_COLUMNS = (
    "event_type",
    "eps_estimate",
    "reported_eps",
    "surprise_pct",
    "sampled_at",
)
_EARNINGS_RENAME = {
    "EPS Estimate": "eps_estimate",
    "Reported EPS": "reported_eps",
    "Surprise(%)": "surprise_pct",
    "Surprise (%)": "surprise_pct",
    "Event Type": "event_type",
}
# yfinance maps Yahoo's eventtype codes to names with a string regex, so codes
# that arrive as ints come through unmapped.
_EARNINGS_EVENT_TYPES = {
    "1": "call",
    "2": "earnings",
    "11": "meeting",
    "call": "call",
    "earnings": "earnings",
    "meeting": "meeting",
}


def _event_type(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    text = str(value).strip()
    return _EARNINGS_EVENT_TYPES.get(text.lower(), text.lower() or "unknown")


def _sort_earnings(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sort by the index, then ``by``: rows of one timestamp in a stable order."""
    return (
        df.reset_index()
        .sort_values([EARNINGS_INDEX, *by], kind="stable")
        .set_index(EARNINGS_INDEX)
    )


def normalise_earnings_dates(
    raw: pd.DataFrame,
    sampled_at: pd.Timestamp,
) -> pd.DataFrame:
    """``Ticker.get_earnings_dates`` output to the stored earnings schema.

    Index ``earnings_date`` (UTC, the event's start time as Yahoo has it, so
    before / after the open can be told in exchange time). ``surprise_pct`` is
    in percent. yfinance turns a reported or estimated 0.0 into NaN.
    """
    df = raw.rename(columns=_EARNINGS_RENAME)
    for column in EARNINGS_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
    index = pd.DatetimeIndex(df.index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    df.index = index.as_unit("ns").rename(EARNINGS_INDEX)
    df["event_type"] = df["event_type"].map(_event_type).astype(object)
    for column in ("eps_estimate", "reported_eps", "surprise_pct"):
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")
    df["sampled_at"] = pd.Timestamp(sampled_at).tz_convert("UTC").as_unit("ns")
    df = df.loc[:, list(EARNINGS_COLUMNS)]
    df = df[pd.notna(df.index)]
    df = df.reset_index().drop_duplicates().set_index(EARNINGS_INDEX)
    return _sort_earnings(df, ["event_type"])


# Yahoo's largest earnings page, and a ceiling on pages in case it ever ignores
# ``offset`` and keeps serving full ones.
_EARNINGS_PAGE = 100
_EARNINGS_MAX_PAGES = 10


def _fetch_earnings_dates(ticker: str, limit: int) -> pd.DataFrame | None:
    """The newest ``limit`` events; at Yahoo's page cap, all older pages too."""
    tk = yf.Ticker(ticker)
    page = tk.get_earnings_dates(limit=limit)
    if limit < _EARNINGS_PAGE or page is None or len(page) < _EARNINGS_PAGE:
        return cast("pd.DataFrame | None", page)
    pages = [page]
    for number in range(1, _EARNINGS_MAX_PAGES):
        page = tk.get_earnings_dates(limit=limit, offset=number * _EARNINGS_PAGE)
        if page is None or page.empty:
            break
        pages.append(page)
        if len(page) < _EARNINGS_PAGE:
            break
    return cast(pd.DataFrame, pd.concat(pages))


def sample_earnings_dates(
    ticker: str,
    limit: int = 100,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Past and upcoming earnings events of one ticker from Yahoo Finance.

    ``limit`` is the number of events. Yahoo caps a page at 100 (about 25 years
    of quarters including the next ~4 scheduled ones); at that cap the older
    pages are fetched as well, so the whole history comes back. The publisher
    updates the stored symbol over the returned range, so upcoming dates Yahoo has since
    moved are replaced rather than left behind, and history older than the
    response is kept.

    Yahoo has no earnings for ETFs and indices: those return an empty frame
    (nothing is written) with ``allow_empty``, and raise otherwise, so a
    vendor failure on a stock fails the task.
    """
    sampled_at = pd.Timestamp.now(tz="UTC")
    logger.info("querying yfinance earnings dates ticker=%s limit=%s", ticker, limit)
    raw = _fetch_earnings_dates(ticker, limit)
    if raw is None or raw.empty:
        if allow_empty:
            logger.warning("Yahoo Finance returned no earnings for %s", ticker)
            return pd.DataFrame(
                columns=list(EARNINGS_COLUMNS),
                index=pd.DatetimeIndex([], tz="UTC", name=EARNINGS_INDEX),
            )
        raise ProviderDataError(f"Yahoo Finance returned no earnings for {ticker=}")
    return normalise_earnings_dates(raw, sampled_at)


@symbols.lib_provider(earnings_lib="{earnings_lib}")  # pyright: ignore
def create_earnings_universe(
    earnings_lib: Library,
    tickers: list[str],
) -> pd.DataFrame:
    """Long table of every ticker's earnings events, from the raw symbols.

    One row per (``earnings_date``, ``ticker``, ``event_type``), sorted in that
    order; columns ``ticker`` then :data:`EARNINGS_COLUMNS`. Rebuilt in full
    on every run (a universe's history is a few thousand rows), so the update
    over its whole range drops tickers that left the universe and dates that
    moved. Tickers with no raw symbol yet are logged and left out.
    """
    available = set(earnings_lib.list_symbols())
    present = [t for t in tickers if t in available]
    if missing := sorted(set(tickers).difference(present)):
        logger.warning("no earnings sampled yet for: %s", missing)
    if not present:
        return pd.DataFrame()

    frames = []
    for ticker in present:
        df = pd.DataFrame(cast(VersionedItem, earnings_lib.read(ticker)).data)
        if df.empty:
            continue
        df.insert(0, "ticker", ticker)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames)
    result.index = (
        pd.DatetimeIndex(result.index).tz_convert("UTC").rename(EARNINGS_INDEX)
    )
    result["ticker"] = result["ticker"].astype(object)
    return _sort_earnings(result, ["ticker", "event_type"])


def adjust_fx_series(
    fx_series: pd.DataFrame,
    ref_ccy: str,
    add_self: bool = False,
    add_cent: bool = False,
) -> pd.DataFrame:
    """
    Adjust fx_series columns based on the reference currency.

    :param fx_series: DataFrame with XXXYYY columns where XXX and YYY are legs
    :param ref_ccy: Reference currency
    :return: Adjusted fx_series with renamed columns and inverted rates where necessary
    """
    adjusted_fx = fx_series.copy()
    new_columns = {}

    for col in fx_series.columns:
        base, quote = col[:3], col[3:]
        if quote == ref_ccy:
            new_columns[col] = base
        elif base == ref_ccy:
            new_columns[col] = quote
            adjusted_fx[col] = 1.0 / adjusted_fx[col]
        else:
            raise ValueError(
                f"Column {col} does not match reference currency {ref_ccy}"
            )

    adjusted_fx.rename(columns=new_columns, inplace=True)

    if add_self:
        adjusted_fx[ref_ccy] = 1.0

    if add_cent and "GBP" in adjusted_fx.columns:
        adjusted_fx["GBp"] = adjusted_fx["GBP"] * 0.01
    if add_cent and "EUR" in fx_series.columns:
        adjusted_fx["c"] = adjusted_fx["EUR"] * 0.01

    return adjusted_fx.loc[:, ~adjusted_fx.columns.duplicated()]


def _reindex_ffill(
    series: pd.Series,
    other: pd.DataFrame | pd.Series,
    limit: pd.offsets.BaseOffset,
) -> pd.Series:
    merged = pd.merge_asof(
        other.index.to_frame(name="datetime"),
        series.to_frame("value").reset_index(names="date"),
        left_on="datetime",
        right_on="date",
        direction="backward",
    )
    merged.loc[merged["datetime"] > merged["date"] + limit, "value"] = np.nan
    return merged.set_index("datetime")["value"].rename(series.name)  # type: ignore


def _align_series(
    series: pd.Series,
    other: pd.Series | float | int | None = None,
    limit: pd.offsets.BaseOffset = pd.offsets.BDay(1),
) -> tuple[pd.Series, pd.Series]:
    """
    align a series to another ahead of returns calculation

    :param series: reference series
    :param other: other series or value to align
    """

    if other is None:
        other = pd.Series(1.0, index=series.index, name=series.name)
    elif isinstance(other, (float, int)):
        other = pd.Series(other, index=series.index, name=series.name)
    elif isinstance(other, pd.Series):
        series = _reindex_ffill(series, other, limit)
    else:
        raise TypeError(type(other))

    return series, other


def convert_prices_to_ccy(
    instruments: pd.DataFrame,
    prices: dict[str, pd.DataFrame],
    fx_series: dict[str, pd.DataFrame],
    currency: str,
    ffill_limit: int = 10,
) -> tuple[pd.DataFrame, ...]:
    """
    Convert prices to a common currency using fx_series.

    :param instruments: DataFrame with instrument symbols and their currencies
    :param prices: a dictionary of DataFrame with prices indexed by instrument symbols
        each member of the dictionary corresponds to a bar observation (open/high...)
    :param fx_series: a dictionary of DataFrame with FX rates indexed by currency
        pairs (e.g., 'EURUSD') each member of the dictionary corresponds to a bar
        observation (open/high...)
    :param currency: Target currency to convert prices to
    :return: tuple of DataFrames with prices converted to the target currency
    """

    symbols_ccys = instruments.currency.to_dict()
    ccy_syms_map: dict[str, list[str]] = {}
    for symbol, ccy in symbols_ccys.items():
        if ccy not in ccy_syms_map:
            ccy_syms_map[ccy] = []
        ccy_syms_map[ccy].append(str(symbol))

    converted: list[pd.DataFrame] = []
    for name, df in prices.items():
        df_fx = adjust_fx_series(
            pd.DataFrame(fx_series[name]), currency, add_self=True, add_cent=True
        )
        if set(symbols_ccys) != set(df.columns):
            raise ValueError(
                f"prices columns {set(df.columns)} do not match currency_map symbols {set(symbols_ccys)}"
            )
        if missing_ccys := set(ccy_syms_map).difference(set(df_fx.columns)):
            raise ValueError(f"fx_series columns miss currencies: {missing_ccys}")

        result: list[pd.Series[float]] = []
        for sym in df.columns:
            filled = df[sym].ffill(limit=ffill_limit)
            trailing_nan = next(
                (i for i, v in enumerate(df[sym].iloc[::-1]) if not pd.isna(v)), 0
            )
            if trailing_nan > 0:
                logger.warning(
                    "Symbol %s trailing stale for %d days (ffill_limit=%d)",
                    sym,
                    trailing_nan,
                    ffill_limit,
                )
            df_, fx_ = _align_series(filled, df_fx[symbols_ccys[sym]])
            result.append(df_.mul(fx_).rename(str(df_.name)))
        converted.append(pd.concat(result, axis=1)[df.columns])

    return tuple(converted)
