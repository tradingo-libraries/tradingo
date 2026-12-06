from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo.dag import Task
from tradingo.sampling.tradingeconomics import (
    ReleaseParseError,
    parse_release,
    parse_value,
    parse_values,
    release_name,
    releases_from_mail,
)

FUNCTION = "tradingo.sampling.tradingeconomics.releases_from_mail"


def mail(
    subject: str = "United States Non Farm Payrolls",
    text: str = "Actual: 254K\nConsensus: 140K\nTEForecast: 150K\nPrevious: 159K\n",
    date: str | None = "2026-12-04T13:30:02+00:00",
    message_id: str = "<a@tradingeconomics.com>",
) -> dict[str, Any]:
    return {
        "message_id": message_id,
        "from": "alerts@tradingeconomics.com",
        "subject": subject,
        "date": date,
        "text": text,
        "rule": "tradingeconomics-releases",
    }


@pytest.mark.parametrize(
    "text,expected",
    [
        ("254K", (254_000.0, "")),
        ("-0.3%", (-0.3, "%")),
        ("−0.3%", (-0.3, "%")),
        ("$1,234.5B", (1_234.5e9, "")),
        ("2.25 %", (2.25, "%")),
        ("48.2", (48.2, "")),
        ("1.1M (rev)", (1.1e6, "")),
        ("n/a", None),
    ],
)
def test_parse_value(text: str, expected: tuple[float, str] | None) -> None:
    got = parse_value(text)
    if expected is None:
        assert got is None
    else:
        assert got is not None
        assert got[0] == pytest.approx(expected[0])
        assert got[1] == expected[1]


@pytest.mark.parametrize(
    "subject,name",
    [
        ("United States Non Farm Payrolls", "united_states_non_farm_payrolls"),
        ("Fwd: Euro Area CPI y/y", "euro_area_cpi_y_y"),
        ("[Trading Economics] Japan GDP Growth Rate QoQ", "japan_gdp_growth_rate_qoq"),
    ],
)
def test_release_name(subject: str, name: str) -> None:
    assert release_name(subject) == name


def test_release_name_pattern() -> None:
    pattern = r"^Alert: (?P<name>.+?) at "
    assert release_name("Alert: US Core CPI at 0.3%", pattern) == "us_core_cpi"
    with pytest.raises(ReleaseParseError):
        release_name("Something else", pattern)


def test_parse_values_layouts() -> None:
    expected = {
        "actual": (254_000.0, ""),
        "consensus": (140_000.0, ""),
        "forecast": (150_000.0, ""),
        "previous": (159_000.0, ""),
    }
    one_line = "Actual 254K Consensus 140K TEForecast 150K Previous 159K"
    cells = "Actual\n254K\nConsensus\n140K\nTE Forecast\n150K\nPrevious\n159K"
    colons = "Actual: 254K\nConsensus: 140K\nForecast: 150K\nPrevious: 159K"
    for text in (one_line, cells, colons):
        assert parse_values(text) == expected, text


def test_parse_values_negative_and_missing() -> None:
    got = parse_values("Actual: -0.2%\nPrevious: 0.1%\nThe actual figure surprised")
    assert got == {"actual": (-0.2, "%"), "previous": (0.1, "%")}


def test_parse_values_custom_labels() -> None:
    got = parse_values(
        "Ist: 1.5\nPrognose: 1.2", {"actual": "ist", "consensus": "prognose"}
    )
    assert got == {"actual": (1.5, ""), "consensus": (1.2, "")}


def test_parse_release_row() -> None:
    name, frame = parse_release(mail())
    assert name == "united_states_non_farm_payrolls"
    assert list(frame.columns) == [
        "actual",
        "consensus",
        "forecast",
        "previous",
        "revised",
        "unit",
    ]
    assert frame.index[0] == pd.Timestamp("2026-12-04T13:30:02Z")
    row = frame.iloc[0]
    assert row["actual"] == 254_000.0
    assert row["consensus"] == 140_000.0
    assert math.isnan(row["revised"])
    assert row["unit"] == ""


def test_parse_release_naive_date_is_utc() -> None:
    _, frame = parse_release(mail(date="2026-12-04T13:30:02", text="Actual 2.1%"))
    assert str(pd.DatetimeIndex(frame.index).tz) == "UTC"
    assert frame.iloc[0]["unit"] == "%"


@pytest.mark.parametrize(
    "kwargs", [{"text": "No numbers here"}, {"date": None}, {"subject": "  "}]
)
def test_parse_release_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ReleaseParseError):
        parse_release(mail(**kwargs))


def _run(arctic: Arctic, message: dict[str, Any]) -> None:
    """As tradingo.worker runs a tradingo-mail celery_task spec."""
    task = Task(
        name="mail.tradingeconomics-releases",
        function=FUNCTION,
        task_args=(),
        task_kwargs={"mail": message},
        symbols_out=[],
        symbols_in={},
        load_args={},
        publish_args={"template": "economic_releases/{0}"},
    )
    kwargs = Task.prepare_kwargs(
        dict(task.task_kwargs),
        {"dry_run": False, "end_date": pd.Timestamp("2026-12-06"), "arctic": arctic},
    )
    task.function(**kwargs)


def test_publishes_new_symbols_and_appends(tmp_path: Any) -> None:
    arctic = Arctic(f"lmdb://{tmp_path}")
    _run(arctic, mail())
    _run(arctic, mail(date="2027-01-08T13:30:01+00:00", text="Actual 180K"))
    _run(arctic, mail(subject="Euro Area CPI y/y", text="Actual 2.1%"))
    _run(arctic, mail())  # the same message again: same row, not a duplicate

    lib = arctic["economic_releases"]
    assert sorted(lib.list_symbols()) == [
        "euro_area_cpi_y_y",
        "united_states_non_farm_payrolls",
    ]
    nfp = lib.read("united_states_non_farm_payrolls").data
    assert list(nfp["actual"]) == [254_000.0, 180_000.0]
    assert math.isnan(nfp["consensus"].iloc[1])
    assert lib.read("euro_area_cpi_y_y").data["unit"].iloc[0] == "%"


def test_releases_from_mail_shape() -> None:
    [(frame, (name,))] = releases_from_mail(mail())
    assert name == "united_states_non_farm_payrolls"
    assert len(frame) == 1
