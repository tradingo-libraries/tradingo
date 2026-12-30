"""US macro series: FRED, US Treasury yields, the Fed's excess bond premium.

* :func:`sample_fred`: one FRED series. FRED's terms (https://fred.stlouisfed.org/legal/)
  bar storing its content in a database without the St. Louis Fed's permission, and the
  bank can't grant rights over third parties' series (e.g. Moody's). Only schedule it
  under a written permission, for series that covers.
* :func:`sample_treasury_yields`: the Treasury's daily par yield curve, nominal (1990
  onwards) or real (2003 onwards), from home.treasury.gov.
* :func:`sample_excess_bond_premium`: the Board's monthly GZ credit spread, excess bond
  premium and recession probability, 1973 onwards.

Indexes are ``observation_date``, UTC midnight: the day, or the first day of the period
for weekly and longer series. That is not when the value was known: yields come out after
the close, monthly data weeks after the month.

FRED and the excess bond premium are revised, so those functions return two frames, for
``<symbol>`` and ``<symbol>.vintages``: the series as served now, and the rows this
download added, changed or withdrew, indexed by ``sampled_at``. :func:`as_of` rebuilds
the series as sampled by any time. The first download is a single vintage: nothing
before it is point-in-time.
"""

from __future__ import annotations

import io
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import cast

import pandas as pd
from arcticdb import VersionedItem
from arcticdb.version_store.library import Library
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from tradingo import symbols

logger = logging.getLogger(__name__)

USER_AGENT = "tradingo (+https://github.com/tradingo-libraries/tradingo)"
TIMEOUT = 60.0
OBSERVATION_DATE = "observation_date"
SAMPLED_AT = "sampled_at"

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
EBP_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates"
    "/daily-treasury-rates.csv/{year}/all"
)
#: curve -> (the Treasury's name for it, first year, tenors). The tenors are fixed, so
#: every year has the same columns: NaN where the Treasury didn't publish one.
TREASURY_CURVES: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "nominal": (
        "daily_treasury_yield_curve",
        1990,
        (
            *("1m", "1.5m", "2m", "3m", "4m", "6m"),
            *("1y", "2y", "3y", "5y", "7y", "10y", "20y", "30y"),
        ),
    ),
    "real": (
        "daily_treasury_real_yield_curve",
        2003,
        ("5y", "7y", "10y", "20y", "30y"),
    ),
}
#: Re-read this far before a run's start, for late corrections around new year.
TREASURY_LOOKBACK = pd.Timedelta(days=7)


class MacroDataError(Exception):
    """A source served something other than the expected data."""


def _not_missing(error: BaseException) -> bool:
    return not (isinstance(error, urllib.error.HTTPError) and error.code == 404)


@retry(
    retry=retry_if_exception(_not_missing),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, max=30),
    reraise=True,
)
def fetch(url: str, **query: str) -> str:
    """GET ``url`` as text, retried unless it is a 404."""
    if query:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return cast(str, response.read().decode("utf-8-sig"))


def _observations(
    text: str, date_column: str, columns: list[str], date_format: str = "%Y-%m-%d"
) -> pd.DataFrame:
    """A CSV's ``columns`` as floats by observation date, all-blank rows dropped."""
    raw = pd.read_csv(io.StringIO(text), na_values=["."])
    if missing := {date_column, *columns}.difference(raw.columns):
        raise MacroDataError(f"no {sorted(missing)} in the download: {text[:80]!r}")
    dates = pd.to_datetime(raw[date_column], format=date_format, utc=True)
    frame = raw[columns].astype("float64")
    frame.index = pd.DatetimeIndex(dates).as_unit("ns").rename(OBSERVATION_DATE)
    return frame.dropna(how="all").sort_index()


def as_of(vintages: pd.DataFrame, when: pd.Timestamp | None = None) -> pd.DataFrame:
    """The series as sampled by ``when`` (default: now), from its vintages."""
    known = vintages if when is None else vintages[vintages.index <= when]
    last = known.drop_duplicates(OBSERVATION_DATE, keep="last")
    # ArcticDB stores tz-aware columns naive, in UTC.
    dates = pd.DatetimeIndex(pd.to_datetime(last[OBSERVATION_DATE], utc=True))
    frame = last.drop(columns=OBSERVATION_DATE)
    frame.index = dates.as_unit("ns").rename(OBSERVATION_DATE)
    return frame.dropna(how="all").sort_index()


def changes(
    current: pd.DataFrame, known: pd.DataFrame, sampled_at: pd.Timestamp
) -> pd.DataFrame:
    """Rows of ``current`` that differ from ``known``; all NaN for a withdrawn one."""
    index = pd.DatetimeIndex(current.index.union(known.index))
    new = current.reindex(index)
    old = known.reindex(index=index, columns=current.columns)
    changed = new[~(new.eq(old) | (new.isna() & old.isna())).all(axis=1)]
    out = changed.reset_index(names=OBSERVATION_DATE)
    out[OBSERVATION_DATE] = out[OBSERVATION_DATE].dt.tz_localize(None)
    stamp = pd.Timestamp(sampled_at).tz_convert("UTC").as_unit("ns")
    out.index = pd.DatetimeIndex([stamp] * len(out), tz="UTC", name=SAMPLED_AT)
    return out


def _with_changes(
    library: Library, symbol: str, current: pd.DataFrame, sampled_at: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if current.empty:
        raise MacroDataError(f"no observations for {symbol}")
    known = current.iloc[:0]
    if library.has_symbol(f"{symbol}.vintages"):
        stored = cast(VersionedItem, library.read(f"{symbol}.vintages")).data
        known = as_of(pd.DataFrame(stored))
    changed = changes(current, known, sampled_at)
    logger.info(
        "%s: %d observations to %s, %d new or revised",
        symbol,
        len(current),
        current.index[-1],
        len(changed),
    )
    return current, changed


@symbols.lib_provider(macro_lib="{macro_lib}")  # pyright: ignore
def sample_fred(
    macro_lib: Library, series_id: str, symbol: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task: a FRED series (column ``value``) and its changes since the last run."""
    sampled_at = pd.Timestamp.now(tz="UTC")
    current = _observations(
        fetch(FRED_URL, id=series_id), "observation_date", [series_id]
    ).rename(columns={series_id: "value"})
    return _with_changes(macro_lib, symbol, current, sampled_at)


@symbols.lib_provider(macro_lib="{macro_lib}")  # pyright: ignore
def sample_excess_bond_premium(
    macro_lib: Library, symbol: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task: ``gz_spread``, ``ebp`` (percentage points) and ``est_prob``, and changes.

    The Board re-estimates the whole history, so most rows change every month.
    """
    sampled_at = pd.Timestamp.now(tz="UTC")
    current = _observations(fetch(EBP_URL), "date", ["gz_spread", "ebp", "est_prob"])
    return _with_changes(macro_lib, symbol, current, sampled_at)


def _tenor(column: str) -> str:
    """``"1.5 Month"`` -> ``"1.5m"``, ``"10 YR"`` -> ``"10y"``."""
    number, _, unit = column.strip().partition(" ")
    return number + unit[:1].lower()


def parse_treasury_yields(text: str, curve: str) -> pd.DataFrame:
    """One year's download, with every tenor of the curve as a column."""
    _, _, tenors = TREASURY_CURVES[curve]
    header = pd.read_csv(io.StringIO(text), nrows=0)
    names = {c: _tenor(c) for c in header.columns if c != "Date"}
    if unknown := sorted(set(names.values()).difference(tenors)):
        logger.warning("Treasury %s curve: tenors not stored: %s", curve, unknown)
    frame = _observations(text, "Date", list(names), "%m/%d/%Y").rename(columns=names)
    return frame.reindex(columns=list(tenors))


def sample_treasury_yields(
    curve: str,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Task: a Treasury par yield curve in percent, one column per tenor.

    ``curve`` is ``"nominal"`` or ``"real"``. The Treasury serves calendar years, so this
    returns every year from ``start_date`` (default: the curve's first) to ``end_date``
    (default: now) whole.
    """
    name, first, tenors = TREASURY_CURVES[curve]
    end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now(tz="UTC")
    start = pd.Timestamp(start_date) - TREASURY_LOOKBACK if start_date else None
    frames = []
    for year in range(max(first, start.year) if start else first, end.year + 1):
        try:
            text = fetch(
                TREASURY_URL.format(year=year),
                type=name,
                field_tdr_date_value=str(year),
                _format="csv",
            )
        except urllib.error.HTTPError as error:
            # A 404 until the year's first yields are out.
            if error.code != 404 or year < end.year:
                raise
            continue
        frame = parse_treasury_yields(text, curve)
        if frame.empty and year < end.year:
            raise MacroDataError(f"no Treasury {curve} yields for {year}")
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=list(tenors), index=pd.DatetimeIndex([], tz="UTC"))
    result = pd.concat(frames)
    logger.info("Treasury %s curve: %d days", curve, len(result))
    return result
