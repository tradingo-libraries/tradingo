from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo.dag import Task
from tradingo.sampling.tradingeconomics import (
    ReleaseParseError,
    parse_calendar,
    parse_calendar_rows,
    parse_period,
    parse_release,
    parse_value,
    parse_values,
    release_name,
    releases_from_mail,
)

FUNCTION = "tradingo.sampling.tradingeconomics.releases_from_mail"
# A real alert as tradingo-mail passes it (Mail.as_conf of the .eml, To dropped).
SAMPLE = Path(__file__).parent / "data" / "tradingeconomics_ea_cpi_flash.json"


def sample() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(SAMPLE.read_text())
    return data


def mail(
    subject: str, text: str, date: str | None = "2026-12-04T13:30:02+00:00"
) -> dict[str, Any]:
    return {
        "message_id": f"<{subject}@tradingeconomics.com>",
        "from": "alerts@tradingeconomics.com",
        "subject": subject,
        "date": date,
        "text": text,
    }


NFP = mail(
    "United States Non Farm Payrolls rose to 254K",
    "United States Non Farm Payrolls was reported at 254K in September from 159K in"
    "\nthe previous period. It was expected at 140K.",
)


def test_real_alert() -> None:
    [(frame, (name,))] = releases_from_mail(sample())
    assert name == "euro_area_inflation_rate_yoy_flash"
    assert frame.index[0] == pd.Timestamp("2026-12-01T10:00:38Z")
    assert frame.iloc[0].to_dict() == {
        "actual": 3.7,
        "consensus": 3.9,
        "previous": 4.0,
        "unit": "%",
        "period": "Nov",
    }


@pytest.mark.parametrize(
    "subject,name",
    [
        (
            "Euro Area Inflation Rate YoY Flash decreased to 3.7%",
            "euro_area_inflation_rate_yoy_flash",
        ),
        (
            "United States Non Farm Payrolls rose to 254K",
            "united_states_non_farm_payrolls",
        ),
        ("Japan Interest Rate remained unchanged at 0.75%", "japan_interest_rate"),
        (
            "Fwd: Germany GDP Growth Rate QoQ edged up to -0.1%",
            "germany_gdp_growth_rate_qoq",
        ),
        ("US Crude Oil Inventories fell to -3.2M", "us_crude_oil_inventories"),
        ("Hello there", None),
    ],
)
def test_release_name(subject: str, name: str | None) -> None:
    if name is None:
        with pytest.raises(ReleaseParseError):
            release_name(subject)
    else:
        assert release_name(subject) == name


def test_release_name_pattern() -> None:
    pattern = r"^Alert: (?P<name>.+?) at "
    assert release_name("Alert: US Core CPI at 0.3%", pattern) == "us_core_cpi"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("254K", (254_000.0, "")),
        ("-0.3%", (-0.3, "%")),
        ("−0.3%", (-0.3, "%")),
        ("$1,234.5B", (1_234.5e9, "")),
        ("48.2", (48.2, "")),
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


def test_parse_values_wrapped_and_scaled() -> None:
    assert parse_values(NFP["text"]) == {
        "actual": (254_000.0, ""),
        "previous": (159_000.0, ""),
        "consensus": (140_000.0, ""),
    }
    assert parse_period(NFP["text"]) == "September"


def test_no_consensus_is_nan() -> None:
    text = (
        "Japan Interest Rate was reported at 0.75% in Dec from 0.75% in the"
        " previous period."
    )
    _, frame = parse_release(
        mail("Japan Interest Rate remained unchanged at 0.75%", text)
    )
    row = frame.iloc[0]
    assert row["actual"] == 0.75 and row["previous"] == 0.75
    assert math.isnan(row["consensus"])
    assert row["period"] == "Dec"


def test_custom_patterns() -> None:
    got = parse_values("Ist: 1.5", {"actual": r"Ist:\s*(?P<value>\S+)"})
    assert got == {"actual": (1.5, "")}


def test_naive_date_is_utc() -> None:
    _, frame = parse_release({**NFP, "date": "2026-12-04T13:30:02"})
    assert str(pd.DatetimeIndex(frame.index).tz) == "UTC"


@pytest.mark.parametrize(
    "change", [{"text": "No numbers here"}, {"date": None}, {"subject": "Hello"}]
)
def test_rejects(change: dict[str, Any]) -> None:
    with pytest.raises(ReleaseParseError):
        parse_release({**sample(), **change})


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
    _run(arctic, sample())
    _run(arctic, NFP)
    later = mail(
        "Euro Area Inflation Rate YoY Flash decreased to 3.5%",
        "Euro Area Inflation Rate YoY Flash was reported at 3.5% in Dec from 3.7% in"
        " the previous period.",
        date="2027-01-07T10:00:21+00:00",
    )
    _run(arctic, later)
    _run(arctic, sample())  # the same message again: same row, not a duplicate

    lib = arctic["economic_releases"]
    assert sorted(lib.list_symbols()) == [
        "euro_area_inflation_rate_yoy_flash",
        "united_states_non_farm_payrolls",
    ]
    cpi = lib.read("euro_area_inflation_rate_yoy_flash").data
    assert list(cpi["actual"]) == [3.7, 3.5]
    assert list(cpi["period"]) == ["Nov", "Dec"]
    assert math.isnan(cpi["consensus"].iloc[1])
    nfp = lib.read("united_states_non_farm_payrolls").data
    assert nfp["actual"].iloc[0] == 254_000.0


DATA = Path(__file__).parent / "data"


def load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((DATA / name).read_text())
    return data


def test_unchanged_and_in_line_alert() -> None:
    # "unchanged at" subject, no "from X in the previous period", consensus "in line".
    [(frame, (name,))] = releases_from_mail(
        load("tradingeconomics_us_cpi_unchanged.json")
    )
    assert name == "united_states_inflation_rate_yoy"
    assert frame.iloc[0].to_dict() == {
        "actual": 3.7,
        "consensus": 3.7,
        "previous": 3.7,
        "unit": "%",
        "period": "Nov",
    }


def test_period_stops_at_next_sentence_without_full_stop() -> None:
    text = "X was reported at 2.4% in Apr It was expected at 2.1%. More"
    assert parse_period(text) == "Apr"


def test_expected_consensus_not_overridden_by_in_line() -> None:
    _, frame = parse_release(
        mail(
            "Euro Area Inflation Rate YoY Final unchanged at 2.0%",
            "Euro Area Inflation Rate YoY Final was reported at 2.0% in Oct It was"
            " expected at 2.1%. More",
        )
    )
    row = frame.iloc[0]
    assert (row["actual"], row["consensus"], row["previous"]) == (2.0, 2.1, 2.0)


def test_previous_not_inferred_without_unchanged() -> None:
    _, frame = parse_release(
        mail("US GDP rose to 2.0%", "US GDP was reported at 2.0% in Q3.")
    )
    assert math.isnan(frame.iloc[0]["previous"])


@pytest.mark.parametrize(
    "subject", ["Euro Area Inflation Rate YoY Flash unchanged at 2.4%"]
)
def test_release_name_unchanged(subject: str) -> None:
    assert release_name(subject) == "euro_area_inflation_rate_yoy_flash"


def test_calendar_digest() -> None:
    rows = dict(parse_calendar(load("tradingeconomics_us_calendar.json")))
    assert len(rows) == 10
    claims = rows["united_states_initial_jobless_claims"]
    assert claims.index[0] == pd.Timestamp("2026-12-10T17:43:42Z")
    assert claims.iloc[0]["actual"] == 193_000.0
    assert claims.iloc[0]["previous"] == 181_000.0
    assert math.isnan(claims.iloc[0]["consensus"])
    assert claims.iloc[0]["period"] == ""
    gas = rows["united_states_eia_natural_gas_stocks_change"].iloc[0]
    assert (gas["actual"], gas["previous"], gas["unit"]) == (-23.0, -24.0, "Bcf")
    # Event names that start with numbers stay whole.
    assert "united_states_30_year_mortgage_rate" in rows
    assert "united_states_jobless_claims_4_week_average" in rows


def test_calendar_currency_sign_spaced_from_number() -> None:
    # As in the 2026-12-11 US digest: "$ 2.911T" merged two rows into one.
    text = (
        "United States Economic Calendar Event Actual Previous Reserve Balances with"
        " Fed Banks $3.043T $ 2.911T Fed Balance Sheet $6.743T $6.738T Monthly Budget"
        " Statement $-183B $-404B More Download the Trading Economics app"
    )
    rows = {
        name: (actual[0], previous[0])
        for name, actual, previous in parse_calendar_rows(text)
    }
    assert rows == {
        "Reserve Balances with Fed Banks": (3.043e12, 2.911e12),
        "Fed Balance Sheet": (6.743e12, 6.738e12),
        "Monthly Budget Statement": (-183e9, -404e9),
    }


def test_calendar_sign_after_currency() -> None:
    rows = dict(parse_calendar(load("tradingeconomics_jp_calendar.json")))
    flows = rows["japan_stock_investment_by_foreigners"].iloc[0]
    assert flows["actual"] == pytest.approx(-260.8e9)
    assert flows["previous"] == pytest.approx(-467e9)
    assert "japan_bsi_large_manufacturing_qoq" in rows


@pytest.mark.parametrize(
    "event,expected",
    [
        ("GDP Growth Rate QoQ 2nd Est 0.6% 0.5%", ("GDP Growth Rate QoQ 2nd Est", 0.6)),
        ("Reuters Tankan Index 23 27", ("Reuters Tankan Index", 23.0)),
    ],
)
def test_calendar_rows(event: str, expected: tuple[str, float]) -> None:
    text = f"X Economic Calendar Event Actual Previous {event} More Download the Trading Economics app"
    [(name, actual, _)] = parse_calendar_rows(text)
    assert (name, actual[0]) == expected


@pytest.mark.parametrize(
    "change",
    [
        {"subject": "Stock Markets Update"},
        {"text": "no table"},
        {"text": "X Economic Calendar Event Actual Previous Dangling Event 1.0%"},
        {"date": None},
    ],
)
def test_calendar_rejects(change: dict[str, Any]) -> None:
    with pytest.raises(ReleaseParseError):
        parse_calendar({**load("tradingeconomics_us_calendar.json"), **change})


def test_calendar_publishes_one_symbol_per_row(tmp_path: Any) -> None:
    arctic = Arctic(f"lmdb://{tmp_path}")
    task = Task(
        name="mail.tradingeconomics-calendar",
        function="tradingo.sampling.tradingeconomics.calendar_from_mail",
        task_args=(),
        task_kwargs={"mail": load("tradingeconomics_us_calendar.json")},
        symbols_out=[],
        symbols_in={},
        load_args={},
        publish_args={"template": "economic_calendar/{0}"},
    )
    kwargs = Task.prepare_kwargs(
        dict(task.task_kwargs),
        {"dry_run": False, "end_date": pd.Timestamp("2026-12-11"), "arctic": arctic},
    )
    task.function(**kwargs)
    lib = arctic["economic_calendar"]
    assert len(lib.list_symbols()) == 10
    data = lib.read("united_states_inflation_rate_mom").data
    assert data.iloc[0]["actual"] == -0.1
