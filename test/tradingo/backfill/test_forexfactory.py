from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo.backfill import forexfactory as ff

# A trimmed copy of the real Feb 2024 month page (see the comment in the file).
PAGE = (Path(__file__).parent / "data" / "forexfactory_feb2024.html").read_text()


@dataclass
class Response:
    status_code: int
    text: str = ""


class Session:
    """Serves ``responses`` in turn (the last one again), recording the URLs."""

    def __init__(self, *responses: Response) -> None:
        self.responses = list(responses)
        self.urls: list[str] = []

    def get(self, url: str, *, timeout: float) -> Response:
        self.urls.append(url)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@pytest.fixture
def arctic(tmp_path: Path) -> Arctic:
    return Arctic(f"lmdb://{tmp_path}/db")


def test_month_url() -> None:
    assert (
        ff.month_url(pd.Period("2024-02", "M"))
        == "https://www.forexfactory.com/calendar?month=feb.2024"
    )


def test_parse_month_page() -> None:
    events = ff.parse_month_page(PAGE)
    assert len(events) == 15
    assert events[0]["name"] == "10-y Bond Auction"
    assert events[-1]["name"] == "German Prelim CPI m/m"  # JSON's "\/" unescaped


def test_parse_month_page_without_calendar() -> None:
    with pytest.raises(ff.CalendarPageError, match="no calendarComponentStates"):
        ff.parse_month_page("<html><title>Just a moment...</title></html>")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("3.1%", (3.1, "%")),
        ("-0.8%", (-0.8, "%")),
        ("353K", (353000.0, "")),
        ("222k", (222000.0, "")),
        ("-0.41T", (-4.1e11, "")),
        ("<0.10%", (0.1, "%")),
        ("0.74|3.6", (0.74, "")),  # auction: yield|bid-to-cover
        ("2-1-6", None),  # MPC votes
        ("0-0-9", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_ff_value(text: str | None, expected: tuple[float, str] | None) -> None:
    result = ff.parse_ff_value(text)
    if expected is None:
        assert result is None
    else:
        assert result is not None
        assert result[0] == pytest.approx(expected[0])
        assert result[1] == expected[1]


def test_events_frame_keeps_releases_only() -> None:
    events = ff.events_frame(ff.parse_month_page(PAGE))
    # Holidays, a speech and the MPC vote split have no numeric actual.
    assert len(events) == 12
    assert not events.name.isin(["Bank Holiday", "FOMC Member Bowman Speaks"]).any()
    assert "MPC Official Bank Rate Votes" not in set(events.name)
    assert events.timestamp.is_monotonic_increasing

    nfp = events.set_index("ebase_id").loc[66]
    assert nfp.timestamp == pd.Timestamp("2024-02-02 13:30", tz="UTC")
    assert (nfp.actual, nfp.consensus) == (353000.0, 187000.0)
    # previous is the prior month as revised in this release, as TE reports it.
    assert (nfp.previous, nfp.previous_unrevised) == (333000.0, 216000.0)
    assert (nfp.unit, nfp.impact, nfp.time_masked) == ("", "high", False)
    assert (
        nfp.url
        == "https://www.forexfactory.com/calendar/66-us-non-farm-employment-change"
    )

    cpi = events.set_index("ebase_id").loc[884]
    assert (cpi.actual, cpi.consensus, cpi.previous, cpi.unit) == (3.1, 2.9, 3.4, "%")
    assert cpi.previous_unrevised == 3.4  # no revision: same as previous

    auction = events.set_index("ebase_id").loc[574]
    assert auction.actual == 0.74 and pd.isna(auction.consensus)

    german = events.set_index("ebase_id").loc[169]
    assert german.time_masked  # "All Day": the 07:29 stamp is a placeholder


def test_events_frame_drops_repeated_events() -> None:
    page = ff.parse_month_page(PAGE)
    assert len(ff.events_frame(page + page)) == 12


def test_catalog_names_events_by_currency() -> None:
    names = ff.catalog(ff.events_frame(ff.parse_month_page(PAGE)))
    assert names.symbol.is_unique
    by_id = names.set_index("ebase_id").symbol
    assert by_id[884] == "usd_cpi_y_y"
    assert by_id[454] == "cny_cpi_y_y"
    assert by_id[117] == "usd_trade_balance"
    assert by_id[118] == "cad_trade_balance"
    assert by_id[169] == "eur_german_prelim_cpi_m_m"
    row = names.set_index("symbol").loc["usd_non_farm_employment_change"]
    assert row.releases == 1
    assert row["first"] == row["last"] == pd.Timestamp("2024-02-02 13:30", tz="UTC")


def test_catalog_suffixes_clashing_names() -> None:
    events = ff.events_frame(ff.parse_month_page(PAGE))
    # A second USD "CPI y/y" event with fewer releases than ebase 884's two.
    us_cpi = events[events.ebase_id == 884]
    later = us_cpi.assign(
        event_id=us_cpi.event_id + 1, timestamp=us_cpi.timestamp + pd.Timedelta("30D")
    )
    other = us_cpi.assign(event_id=1, ebase_id=999)
    names = ff.catalog(pd.concat([events, later, other], ignore_index=True))
    by_id = names.set_index("ebase_id").symbol
    assert by_id[884] == "usd_cpi_y_y"
    assert by_id[999] == "usd_cpi_y_y_999"


def test_catalog_uses_the_latest_name() -> None:
    events = ff.events_frame(ff.parse_month_page(PAGE))
    nfp = events[events.ebase_id == 66]
    renamed = nfp.assign(
        event_id=nfp.event_id + 1,
        timestamp=nfp.timestamp + pd.Timedelta("35D"),
        name="Nonfarm Payrolls",
    )
    names = ff.catalog(pd.concat([events, renamed], ignore_index=True))
    assert names.set_index("ebase_id").symbol[66] == "usd_nonfarm_payrolls"
    frames = ff.release_frames(pd.concat([events, renamed], ignore_index=True), names)
    frame, metadata = frames["usd_nonfarm_payrolls"]
    assert len(frame) == 2 and metadata["name"] == "Nonfarm Payrolls"


def test_fetch_month_retries_refusals_and_challenges() -> None:
    session = Session(
        Response(403),
        Response(200, "<title>Just a moment...</title>"),
        Response(200, PAGE),
    )
    waits: list[float] = []
    events = ff.fetch_month(session, pd.Period("2024-02", "M"), sleep=waits.append)
    assert len(events) == 15
    assert waits == [10.0, 20.0]
    assert session.urls == [ff.month_url(pd.Period("2024-02", "M"))] * 3


def test_fetch_month_gives_up() -> None:
    session = Session(Response(429))
    waits: list[float] = []
    with pytest.raises(ff.CalendarPageError, match="HTTP 429 after 3 attempts"):
        ff.fetch_month(
            session, pd.Period("2024-02", "M"), attempts=3, sleep=waits.append
        )
    assert waits == [10.0, 20.0]


def test_months() -> None:
    assert list(ff.months("2023-11", "2024-02").astype(str)) == [
        "2023-11",
        "2023-12",
        "2024-01",
        "2024-02",
    ]
    assert ff.months("2007-01")[-1] == pd.Timestamp.now(tz="UTC").tz_convert(
        None
    ).to_period("M")


def test_backfill_writes_one_symbol_per_event(arctic: Arctic) -> None:
    session = Session(Response(200, PAGE))
    waits: list[float] = []
    names = ff.backfill(
        arctic,
        start="2024-01",
        end="2024-02",
        session=session,
        pause=1.5,
        sleep=waits.append,
    )
    assert session.urls == [
        "https://www.forexfactory.com/calendar?month=jan.2024",
        "https://www.forexfactory.com/calendar?month=feb.2024",
    ]
    assert waits == [1.5]  # between pages, not before the first

    lib = arctic.get_library(ff.LIBRARY)
    assert set(lib.list_symbols()) == set(names.symbol) | {ff.CATALOG}
    assert len(names) == 12  # one symbol per event; each released once in Feb

    item = lib.read("usd_non_farm_employment_change")
    assert list(item.data.columns) == list(ff.COLUMNS)
    assert item.data.index.name == "timestamp"
    assert item.data.index[0] == pd.Timestamp("2024-02-02 13:30", tz="UTC")
    assert item.data.iloc[0].previous == 333000.0
    assert item.metadata == {
        "source": "forexfactory",
        "ebase_id": 66,
        "currency": "USD",
        "name": "Non-Farm Employment Change",
        "url": "https://www.forexfactory.com/calendar/66-us-non-farm-employment-change",
    }
    catalog = lib.read(ff.CATALOG).data
    assert set(catalog.symbol) == set(names.symbol)

    # A second run rewrites the same data (idempotent). Read through a new handle:
    # `lib` caches the version the run pruned.
    ff.backfill(
        arctic, start="2024-01", end="2024-02", session=session, sleep=waits.append
    )
    pd.testing.assert_frame_equal(
        arctic.get_library(ff.LIBRARY).read("usd_non_farm_employment_change").data,
        item.data,
    )


def test_backfill_dry_run_writes_nothing(arctic: Arctic) -> None:
    names = ff.backfill(
        arctic,
        start="2024-02",
        end="2024-02",
        session=Session(Response(200, PAGE)),
        dry_run=True,
    )
    assert len(names) == 12
    assert ff.LIBRARY not in arctic.list_libraries()
