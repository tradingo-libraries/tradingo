"""Dukascopy 1-minute bars from Dukascopy's S3 data export (end of day).

Dukascopy blocks scraping of its freeserv / datafeed HTTP endpoints ("Too Many
Requests (Bot blocked)") and points to the export instead:
https://wiki.dukascopy.com/en/development/data-export/

The export is the requester-pays bucket ``cfg-public-proper-wallaby``
(eu-west-1), read with the account's own AWS credentials (each request and GB is
billed to it: a day of the 110-instrument universe is ~220 GETs, ~3 MB). Layout:

    <SYMBOL>/<YYYY>/<MM, January = 00>/<DD>/{BID,ASK}_candles_min_1.bi5
    <SYMBOL>/metadata/HistoryStart.bi5

``SYMBOL`` is the JForex name without ``/`` and ``.`` (``EUR/USD`` ->
``EURUSD``, ``USA500.IDX/USD`` -> ``USA500IDXUSD``); dukascopy_python's
``E_*`` aliases are mapped in ``_ALIASES``. A candle file is raw LZMA of
24-byte big-endian records: seconds into the UTC day, open, close, low, high
(integers, price * 10**scale) and volume (float). It holds all 1440 minutes,
flat zero-volume bars included (weekends too); those are dropped, as the API
never returned them.

A day is published once, complete, at about 00:10-00:30 UTC the next day. No
intraday data: sample whole UTC days only, once they are over.
"""

from __future__ import annotations

import concurrent.futures
import functools
import logging
import lzma
import struct
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tradingo import symbols
from tradingo.sampling.ig import UniversePanels, build_universe

if TYPE_CHECKING:
    from arcticdb.version_store.library import Library

logger = logging.getLogger(__name__)

BUCKET = "cfg-public-proper-wallaby"
REGION = "eu-west-1"
#: Published every calendar day while Dukascopy runs: a missing file for it
#: means the day isn't out yet, not that one instrument stopped trading.
REFERENCE_SYMBOL = "EURUSD"
SIDES = ("BID", "ASK")
COLUMNS = ["Open", "High", "Low", "Close", "volume"]
_MINUTE_MS = 60_000
_DAY_SECONDS = 86_400
_FETCH_THREADS = 16

#: dukascopy_python ``E_*`` instrument names -> export symbols.
_ALIASES = {
    "E_Brent": "BRENTCMDUSD",
    "E_Light": "LIGHTCMDUSD",
    "E_D&J-Ind": "USA30IDXUSD",
    "E_NQ-100": "USATECHIDXUSD",
    "E_SandP-500": "USA500IDXUSD",
    "E_H-Kong": "HKGIDXHKD",
    "E_N225Jap": "JPNIDXJPY",
    "E_XJO-ASX": "AUSIDXAUD",
    "E_CAAC-40": "FRAIDXEUR",
    "E_DAAX": "DEUIDXEUR",
    "E_DJE50XX": "EUSIDXEUR",
    "E_Futsee-100": "GBRIDXGBP",
    "E_IBC-MAC": "ESPIDXEUR",
    "E_SWMI": "CHEIDXCHF",
}

#: price = integer / 10**scale. FX is 5 unless listed. Calibrated 2026-12-05
#: against the API's prices in prices_dukascopy_5min (exact on every bar).
_DEFAULT_SCALE = 5
_SCALES = {
    **dict.fromkeys(
        [
            # JPY / HUF quoted FX, metals
            "USD/JPY", "AUD/JPY", "CAD/JPY", "CHF/JPY", "EUR/JPY", "GBP/JPY",
            "NZD/JPY", "SGD/JPY", "TRY/JPY", "ZAR/JPY", "HKD/JPY", "MXN/JPY",
            "EUR/HUF", "USD/HUF", "XAG/USD", "XAU/USD",
            # bonds, commodities
            "BUND.TR/EUR", "UKGILT.TR/GBP", "USTBOND.TR/USD", "COCOA.CMD/USD",
            "COFFEE.CMD/USX", "COTTON.CMD/USX", "OJUICE.CMD/USX",
            "SOYBEAN.CMD/USX", "SUGAR.CMD/USD", "DIESEL.CMD/USD", "E_Brent",
            "E_Light", "XPD.CMD/USD", "XPT.CMD/USD",
            # indices
            "DOLLAR.IDX/USD", "E_D&J-Ind", "E_NQ-100", "E_SandP-500",
            "RUSSELL.IDX/USD", "USSC2000.IDX/USD", "CHI.IDX/USD", "E_H-Kong",
            "E_N225Jap", "E_XJO-ASX", "IND.IDX/USD", "SGD.IDX/SGD", "E_CAAC-40",
            "E_DAAX", "E_DJE50XX", "E_Futsee-100", "E_IBC-MAC", "E_SWMI",
            "ITA.IDX/EUR", "NLD.IDX/EUR", "PLN.IDX/PLN",
        ],
        3,
    ),
    **dict.fromkeys(
        ["EUR/CZK", "USD/CZK", "USD/THB", "GAS.CMD/USD", "COPPER.CMD/USD"], 4
    ),
    **dict.fromkeys(["VOL.IDX/USD", "SOA.IDX/ZAR"], 2),
    # crypto (calibrated against yfinance closes, 2026-12-03)
    **dict.fromkeys(["BTC/USD", "ETH/USD"], 1),
}  # fmt: skip
#: US-listed ETF and share CFDs (``SPY.US/USD``): 3 decimals, calibrated against
#: yfinance closes for 29 ETFs (2026-12-03). Not split-adjusted: SMH.US/USD
#: quotes ~1.8x yfinance's SMH, don't use it.
_US_LISTED_SCALE = 3

_CANDLE = np.dtype(
    [
        ("t", ">i4"),
        ("open", ">i4"),
        ("close", ">i4"),
        ("low", ">i4"),
        ("high", ">i4"),
        ("volume", ">f4"),
    ]
)


class DukascopyNotPublished(RuntimeError):
    """A day the export hasn't published yet (it lands ~00:30 UTC the next day)."""


def export_symbol(epic: str) -> str:
    """The export's name for a dukascopy instrument: ``EUR/USD`` -> ``EURUSD``."""
    return _ALIASES.get(epic) or epic.replace("/", "").replace(".", "")


def price_scale(epic: str) -> int:
    """Decimal places of the export's integer prices for ``epic``."""
    if epic in _SCALES:
        return _SCALES[epic]
    if epic.endswith(".US/USD"):
        return _US_LISTED_SCALE
    return _DEFAULT_SCALE


@functools.cache
def _client() -> Any:
    import boto3  # type: ignore[import-untyped]
    from botocore.config import Config  # type: ignore[import-untyped]

    return boto3.client(
        "s3",
        region_name=REGION,
        config=Config(
            retries={"max_attempts": 10, "mode": "adaptive"},
            max_pool_connections=_FETCH_THREADS * 2,
        ),
    )


def _get(key: str) -> bytes | None:
    """The object's bytes, ``None`` if there is no such key."""
    client = _client()
    try:
        response = client.get_object(Bucket=BUCKET, Key=key, RequestPayer="requester")
    except client.exceptions.NoSuchKey:
        return None
    return bytes(response["Body"].read())


def _day_key(symbol: str, day: pd.Timestamp, side: str) -> str:
    return (
        f"{symbol}/{day.year:04d}/{day.month - 1:02d}/{day.day:02d}"
        f"/{side}_candles_min_1.bi5"
    )


@functools.cache
def history_start(symbol: str) -> pd.Timestamp | None:
    """First 1-minute bar the export has for ``symbol``; ``None`` if it has none."""
    raw = _get(f"{symbol}/metadata/HistoryStart.bi5")
    if raw is None:
        return None
    for period_ms, start_ms in struct.iter_unpack(">qq", raw):
        if period_ms == _MINUTE_MS:
            return pd.Timestamp(start_ms, unit="ms", tz="UTC")
    return None


#: How far back a missing day can still be "not published yet". Older days
#: without a file have no data (before the reference's own history, or a gap).
PUBLICATION_LAG = pd.Timedelta("2D")


def _today() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("D")


@functools.lru_cache(maxsize=64)
def _published(day: pd.Timestamp) -> bool:
    """Whether the export has the day: always for days older than ``PUBLICATION_LAG``."""
    if day < _today() - PUBLICATION_LAG:
        return True
    return _get(_day_key(REFERENCE_SYMBOL, day, "BID")) is not None


def decode_candles(raw: bytes, day: pd.Timestamp, scale: int) -> pd.DataFrame:
    """One day's candle file as ``COLUMNS``, traded (volume > 0) minutes only."""
    data = lzma.decompress(raw)
    if len(data) % _CANDLE.itemsize:
        raise ValueError(f"{len(data)} bytes is not a whole number of candles")
    rec = np.frombuffer(data, dtype=_CANDLE)
    rec = rec[rec["volume"] > 0]
    if len(rec) and (rec["t"].min() < 0 or rec["t"].max() >= _DAY_SECONDS):
        raise ValueError(f"candle times outside the day: {rec['t'].min()}..")
    divisor = 10.0**scale
    index = pd.DatetimeIndex(
        day + pd.to_timedelta(rec["t"].astype("int64"), unit="s"), name="timestamp"
    )
    return pd.DataFrame(
        {
            "Open": rec["open"].astype("float64") / divisor,
            "High": rec["high"].astype("float64") / divisor,
            "Low": rec["low"].astype("float64") / divisor,
            "Close": rec["close"].astype("float64") / divisor,
            "volume": rec["volume"].astype("float64"),
        },
        index=index,
    )


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in COLUMNS},
        index=pd.DatetimeIndex([], name="timestamp", tz="UTC"),
    )


def day_window(
    start_date: pd.Timestamp | str, end_date: pd.Timestamp | str
) -> pd.DatetimeIndex:
    """The whole UTC days of a window: ``floor(start) <= day < floor(end)``.

    The DAG runs after midnight with a window ``[D-1 02:00, D 02:00)``: that is
    day ``D-1``. Consecutive windows give consecutive days; a midnight-aligned
    backfill window gives exactly its days.
    """
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start_date and end_date must be timezone aware")
    start = start.tz_convert("UTC").floor("D")
    end = end.tz_convert("UTC").floor("D")
    return pd.date_range(start, end, freq="D", inclusive="left")


def _fetch_day(symbol: str, day: pd.Timestamp, scale: int) -> list[pd.DataFrame]:
    """``[bid, ask]`` for one day; empty frames for a day without a file."""
    out = []
    for side in SIDES:
        raw = _get(_day_key(symbol, day, side))
        if raw is None:
            if not _published(day):
                raise DukascopyNotPublished(
                    f"{day.date()} is not in the Dukascopy export yet"
                    f" (no {REFERENCE_SYMBOL} file); it lands ~00:30 UTC next day"
                )
            # The instrument has no file that day: it stopped quoting
            # (e.g. EUR/RUB after 2026-07-22).
            out.append(_empty())
        else:
            out.append(decode_candles(raw, day, scale))
    return out


def sample_instrument(
    epic: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    interval: str = "1MIN",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bid and ask 1-minute bars of ``epic`` for the whole UTC days of the window.

    Args:
        epic: dukascopy instrument (``EUR/USD``, ``E_Brent``, ...).
        start_date, end_date: tz-aware; see :func:`day_window`.
        interval: must be ``1MIN``, the export's only bar size.

    Returns:
        ``(bid, ask)`` with columns Open, High, Low, Close, volume.

    Raises:
        DukascopyNotPublished: a day of the window isn't published yet.
    """
    if interval.upper() != "1MIN":
        raise ValueError(f"the Dukascopy export has 1MIN bars only, not {interval!r}")
    days = day_window(start_date, end_date)
    symbol = export_symbol(epic)
    first = history_start(symbol)
    if first is None:
        logger.warning("%s (%s) is not in the Dukascopy export", epic, symbol)
        return _empty(), _empty()
    days = days[days >= first.floor("D")]
    if days.empty:
        return _empty(), _empty()
    scale = price_scale(epic)
    logger.info(
        "Fetching %s (%s) %s..%s", epic, symbol, days[0].date(), days[-1].date()
    )
    with concurrent.futures.ThreadPoolExecutor(min(_FETCH_THREADS, len(days))) as pool:
        per_day = list(pool.map(lambda d: _fetch_day(symbol, d, scale), days))
    bid = pd.concat([d[0] for d in per_day if not d[0].empty] or [_empty()])
    ask = pd.concat([d[1] for d in per_day if not d[1].empty] or [_empty()])
    if bid.empty or ask.empty:
        logger.warning("No data for %s %s..%s", epic, days[0].date(), days[-1].date())
    return bid, ask


@symbols.lib_provider(pricelib="{raw_price_lib}")  # pyright: ignore
def create_universe(
    pricelib: Library,
    instruments: pd.DataFrame,
    end_date: pd.Timestamp,
    start_date: pd.Timestamp,
    permit_missing: bool = False,
) -> UniversePanels:
    """``tradingo.sampling.ig.create_universe`` over the window's whole days.

    The same days :func:`sample_instrument` wrote, so the panel has no hole
    between one run's days and the next's.
    """
    days = day_window(start_date, end_date)
    if days.empty:
        # A window inside one day (a manual run): rebuild that day from what's stored.
        start_ts = pd.Timestamp(start_date)
        days = day_window(start_ts, start_ts + pd.Timedelta("1D"))
    start, end = days[0], days[-1] + pd.Timedelta("1D")
    return build_universe(
        pricelib,
        instruments,
        start,
        end - pd.Timedelta("1ns"),
        permit_missing=permit_missing,
    )
