"""Tests for the macro series samplers (tradingo.sampling.macro)."""

import urllib.error
from collections.abc import Callable
from email.message import Message
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo.sampling import macro
from tradingo.symbols import symbol_publisher

T1 = pd.Timestamp("2026-11-05 21:00", tz="UTC")
T2 = pd.Timestamp("2026-12-04 21:00", tz="UTC")
T3 = pd.Timestamp("2026-12-05 21:00", tz="UTC")
FIRST = "observation_date,PERMIT\n2026-08-01,1403\n2026-09-01,1398\n2026-10-01,\n"
SECOND = "observation_date,PERMIT\n2026-08-01,1403\n2026-09-01,1390\n2026-10-01,1297\n"
EBP = (
    "date,gz_spread,ebp,est_prob\n2026-10-01,1.02,-0.26,0.12\n2026-11-01,1.08,{},0.17\n"
)
OLD_YEAR = 'Date,"3 Mo","10 Yr"\n12/31/2025,3.60,4.10\n12/30/2025,3.61,4.12\n'
NEW_YEAR = 'Date,"1.5 Month","3 Mo","10 Yr"\n01/02/2026,3.71,3.65,4.19\n'


@pytest.fixture
def arctic() -> Arctic:
    ac = Arctic("mem://test-macro")
    for lib in ac.list_libraries():
        ac.delete_library(lib)
    return ac


def _run(
    arctic: Arctic,
    function: Callable[..., Any],
    symbol: str,
    text: str,
    now: pd.Timestamp,
    **kwargs: Any,
) -> None:
    task = symbol_publisher(f"macro/{symbol}", f"macro/{symbol}.vintages")(function)
    with (
        patch("tradingo.sampling.macro.fetch", return_value=text),
        patch("tradingo.sampling.macro.pd.Timestamp.now", return_value=now),
    ):
        task(arctic=arctic, dry_run=False, macro_lib="macro", symbol=symbol, **kwargs)


def _permits(arctic: Arctic, text: str, now: pd.Timestamp) -> None:
    _run(arctic, macro.sample_fred, "fred.PERMIT", text, now, series_id="PERMIT")


def _read(arctic: Arctic, symbol: str) -> pd.DataFrame:
    data: pd.DataFrame = arctic.get_library("macro").read(symbol).data
    return data


def _values(frame: pd.DataFrame, column: str = "value") -> dict[str, float]:
    dates = pd.DatetimeIndex(frame.index).strftime("%Y-%m-%d")
    return dict(zip(dates, frame[column].tolist(), strict=True))


def test_revisions_are_kept_point_in_time(arctic: Arctic) -> None:
    _permits(arctic, FIRST, T1)
    _permits(arctic, SECOND, T2)

    latest = {"2026-08-01": 1403.0, "2026-09-01": 1390.0, "2026-10-01": 1297.0}
    stored = _read(arctic, "fred.PERMIT")
    assert _values(stored) == latest
    assert str(pd.DatetimeIndex(stored.index).tz) == "UTC"

    vintages = _read(arctic, "fred.PERMIT.vintages")
    assert vintages.index.tolist() == [T1, T1, T2, T2]
    assert _values(macro.as_of(vintages, T1)) == {
        "2026-08-01": 1403.0,
        "2026-09-01": 1398.0,
    }
    assert _values(macro.as_of(vintages, T3)) == latest
    assert macro.as_of(vintages, T1 - pd.Timedelta("1s")).empty


def test_unchanged_download_adds_no_vintage(arctic: Arctic) -> None:
    _permits(arctic, SECOND, T2)
    _permits(arctic, SECOND, T3)
    assert set(_read(arctic, "fred.PERMIT.vintages").index) == {T2}


def test_withdrawn_observation_leaves_the_later_vintage(arctic: Arctic) -> None:
    _permits(arctic, SECOND, T1)
    _permits(arctic, FIRST, T2)
    vintages = _read(arctic, "fred.PERMIT.vintages")
    assert "2026-10-01" in _values(macro.as_of(vintages, T1))
    assert "2026-10-01" not in _values(macro.as_of(vintages))


@pytest.mark.parametrize(
    "text", ["<html>error</html>", "observation_date,PERMIT\n2026-10-01,\n"]
)
def test_error_pages_and_empty_series_raise(arctic: Arctic, text: str) -> None:
    with pytest.raises(macro.MacroDataError):
        _permits(arctic, text, T1)


def test_excess_bond_premium_keeps_a_row_when_one_column_is_revised(
    arctic: Arctic,
) -> None:
    sample = macro.sample_excess_bond_premium
    _run(arctic, sample, "fed.ebp", EBP.format("-0.07"), T1)
    _run(arctic, sample, "fed.ebp", EBP.format("-0.05"), T2)
    vintages = _read(arctic, "fed.ebp.vintages")
    assert vintages.index.tolist() == [T1, T1, T2]
    assert _values(macro.as_of(vintages, T1), "ebp")["2026-11-01"] == -0.07
    assert _values(macro.as_of(vintages), "ebp")["2026-11-01"] == -0.05
    assert _values(macro.as_of(vintages), "gz_spread")["2026-11-01"] == 1.08


def _yields(start: str, end: str, pages: dict[int, str]) -> pd.DataFrame:
    def fetch(url: str, **query: str) -> str:
        year = int(query["field_tdr_date_value"])
        if year not in pages:
            raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)
        return pages[year]

    with patch("tradingo.sampling.macro.fetch", side_effect=fetch):
        return macro.sample_treasury_yields("nominal", start, end)


def test_treasury_years_share_one_schema(arctic: Arctic) -> None:
    pages = {2025: OLD_YEAR, 2026: NEW_YEAR}
    frame = _yields("2025-06-01", "2026-01-03", pages)
    assert list(frame.columns) == list(macro.TREASURY_CURVES["nominal"][2])
    assert frame.index.is_monotonic_increasing
    assert _values(frame, "10y") == {
        "2025-12-30": 4.12,
        "2025-12-31": 4.10,
        "2026-01-02": 4.19,
    }
    assert frame["1.5m"].isna().tolist() == [True, True, False]


def test_treasury_new_year_without_data_yet() -> None:
    # A run on 1 January still re-reads the year before; the new year is a 404.
    assert len(_yields("2026-01-01", "2026-01-01", {2025: OLD_YEAR})) == 2
    with pytest.raises(urllib.error.HTTPError):
        _yields("2025-06-01", "2026-01-03", {2026: NEW_YEAR})


@pytest.mark.parametrize(
    "error, calls",
    [
        (TimeoutError(), 4),
        (urllib.error.HTTPError("", 404, "Not Found", Message(), None), 1),
    ],
)
def test_fetch_retries_except_missing_pages(error: Exception, calls: int) -> None:
    with (
        patch.object(macro.fetch.retry, "sleep"),
        patch("urllib.request.urlopen", side_effect=error) as urlopen,
        pytest.raises(type(error)),
    ):
        macro.fetch("https://example.com")
    assert urlopen.call_count == calls
