"""Tests for the yfinance earnings sampler (tradingo.sampling.yf)."""

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo.sampling.yf import (
    EARNINGS_COLUMNS,
    ProviderDataError,
    create_earnings_universe,
    normalise_earnings_dates,
    sample_earnings_dates,
)
from tradingo.symbols import symbol_publisher

NOW = pd.Timestamp("2026-12-13 10:00", tz="UTC")


def _yf_frame(rows: list[tuple[str, float, float, float, Any]]) -> pd.DataFrame:
    """A frame shaped like ``Ticker.get_earnings_dates`` (exchange-local index)."""
    index = pd.DatetimeIndex(
        [pd.Timestamp(r[0]) for r in rows], name="Earnings Date"
    ).tz_localize("America/New_York")
    return pd.DataFrame(
        {
            "EPS Estimate": [r[1] for r in rows],
            "Reported EPS": [r[2] for r in rows],
            "Surprise(%)": [r[3] for r in rows],
            "Event Type": [r[4] for r in rows],
        },
        index=index,
    )


AAPL = _yf_frame(
    [
        # newest first, as Yahoo sorts them
        ("2027-01-28 16:30", 2.65, np.nan, np.nan, "Earnings"),
        ("2026-10-30 16:30", 1.77, 1.85, 4.5, "Earnings"),
        ("2026-10-30 16:30", np.nan, np.nan, np.nan, 1),
        ("2026-07-31 16:30", 1.43, 1.57, 9.79, "Earnings"),
    ]
)


def test_normalise_schema_and_utc_index() -> None:
    df = normalise_earnings_dates(AAPL, NOW)

    assert list(df.columns) == list(EARNINGS_COLUMNS)
    assert df.index.name == "earnings_date"
    assert str(pd.DatetimeIndex(df.index).tz) == "UTC"
    assert df.index.is_monotonic_increasing
    # 16:30 New York (EDT) is 20:30 UTC; the January date is EST.
    assert df.index[0] == pd.Timestamp("2026-07-31 20:30", tz="UTC")
    assert df.index[-1] == pd.Timestamp("2027-01-28 21:30", tz="UTC")
    # unmapped int event code is named, rows of one timestamp are ordered
    assert df["event_type"].tolist() == ["earnings", "call", "earnings", "earnings"]
    assert df["surprise_pct"].dtype == np.float64
    assert (df["sampled_at"] == NOW).all()


def test_normalise_missing_columns_and_naive_index() -> None:
    raw = pd.DataFrame(
        {"EPS Estimate": [1.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-01 21:00")]),
    )
    df = normalise_earnings_dates(raw, NOW)
    assert list(df.columns) == list(EARNINGS_COLUMNS)
    assert df.index[0] == pd.Timestamp("2026-01-01 21:00", tz="UTC")
    assert df["event_type"].tolist() == ["unknown"]
    assert np.isnan(df["reported_eps"].iloc[0])


@patch("tradingo.sampling.yf.yf.Ticker")
def test_sample_earnings_dates_calls_yahoo(ticker: MagicMock) -> None:
    ticker.return_value.get_earnings_dates.return_value = AAPL
    df = sample_earnings_dates("AAPL", limit=40)
    ticker.assert_called_once_with("AAPL")
    ticker.return_value.get_earnings_dates.assert_called_once_with(limit=40)
    assert len(df) == 4


def _page(start: str, rows: int) -> pd.DataFrame:
    """``rows`` quarterly events, newest first, ending at ``start``."""
    dates = pd.date_range(end=start, periods=rows, freq="91D")[::-1]
    return _yf_frame(
        [(f"{d:%Y-%m-%d} 16:00", 1.0, 1.0, 0.0, "Earnings") for d in dates]
    )


@pytest.mark.parametrize("last", [_page("1952-01-01", 13), None])
@patch("tradingo.sampling.yf.yf.Ticker")
def test_sample_earnings_dates_pages_past_the_cap(
    ticker: MagicMock, last: pd.DataFrame | None
) -> None:
    get = ticker.return_value.get_earnings_dates
    get.side_effect = [_page("2027-01-28", 100), _page("2002-01-01", 100), last]

    df = sample_earnings_dates("AAPL")

    assert [c.kwargs for c in get.call_args_list] == [
        {"limit": 100},
        {"limit": 100, "offset": 100},
        {"limit": 100, "offset": 200},
    ]
    assert len(df) == 200 + (0 if last is None else len(last))
    assert df.index.is_monotonic_increasing


@pytest.mark.parametrize("response", [None, pd.DataFrame()])
@patch("tradingo.sampling.yf.yf.Ticker")
def test_sample_earnings_dates_empty(ticker: MagicMock, response: Any) -> None:
    ticker.return_value.get_earnings_dates.return_value = response
    with pytest.raises(ProviderDataError):
        sample_earnings_dates("QQQ")
    df = sample_earnings_dates("QQQ", allow_empty=True)
    assert df.empty
    assert list(df.columns) == list(EARNINGS_COLUMNS)


@pytest.fixture
def arctic() -> Arctic:
    ac = Arctic("mem://test-yf-earnings")
    for lib in ac.list_libraries():
        ac.delete_library(lib)
    return ac


def _publish_raw(arctic: Arctic, ticker: str, frame: pd.DataFrame) -> None:
    task = symbol_publisher(f"earnings_yfinance/{ticker}")(sample_earnings_dates)
    with patch("tradingo.sampling.yf.yf.Ticker") as yf_ticker:
        yf_ticker.return_value.get_earnings_dates.return_value = frame
        task(arctic=arctic, dry_run=False, ticker=ticker)


def test_raw_update_replaces_moved_dates_and_keeps_old_history(
    arctic: Arctic,
) -> None:
    _publish_raw(arctic, "AAPL", AAPL)
    # Next day: the upcoming date moved a day later, and Yahoo served only
    # the last two quarters.
    moved = _yf_frame(
        [
            ("2027-01-29 16:30", 2.66, np.nan, np.nan, "Earnings"),
            ("2026-10-30 16:30", 1.77, 1.85, 4.5, "Earnings"),
        ]
    )
    _publish_raw(arctic, "AAPL", moved)

    stored = arctic.get_library("earnings_yfinance").read("AAPL").data
    dates = stored.index.strftime("%Y-%m-%d").tolist()
    # July kept (older than the response), 2027-01-28 gone, the call row in the
    # response range dropped with it
    assert dates == ["2026-07-31", "2026-10-30", "2027-01-29"]
    assert stored["eps_estimate"].iloc[-1] == 2.66


def test_create_earnings_universe_long_format(arctic: Arctic) -> None:
    msft = _yf_frame(
        [
            ("2027-01-27 16:05", 3.9, np.nan, np.nan, "Earnings"),
            ("2026-10-30 16:30", 3.67, 3.72, 1.4, "Earnings"),
        ]
    )
    _publish_raw(arctic, "AAPL", AAPL)
    _publish_raw(arctic, "MSFT", msft)

    task = symbol_publisher("earnings/ndx100")(create_earnings_universe)
    task(  # type: ignore[call-arg]
        arctic=arctic,
        dry_run=False,
        earnings_lib="earnings_yfinance",
        tickers=["MSFT", "AAPL", "NVDA"],
    )

    long = arctic.get_library("earnings").read("ndx100").data
    assert list(long.columns) == ["ticker", *EARNINGS_COLUMNS]
    assert long.index.is_monotonic_increasing
    assert len(long) == 6
    same_time = long.loc["2026-10-30 20:30"]
    assert same_time["ticker"].tolist() == ["AAPL", "AAPL", "MSFT"]
    assert same_time["event_type"].tolist() == ["call", "earnings", "earnings"]
    assert set(long["ticker"]) == {"AAPL", "MSFT"}

    # Rebuilt without MSFT: its rows go, since the update covers the range.
    task(  # type: ignore[call-arg]
        arctic=arctic,
        dry_run=False,
        earnings_lib="earnings_yfinance",
        tickers=["AAPL"],
    )
    long = arctic.get_library("earnings").read("ndx100").data
    assert set(long["ticker"]) == {"AAPL"}
    assert len(long) == 4


def test_create_earnings_universe_nothing_sampled(arctic: Arctic) -> None:
    lib = arctic.get_library("earnings_yfinance", create_if_missing=True)
    assert create_earnings_universe.__wrapped__(  # type: ignore[attr-defined]
        lib, tickers=["AAPL"]
    ).empty
