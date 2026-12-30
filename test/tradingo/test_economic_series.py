from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo import economic_series as es
from tradingo.symbols import symbol_publisher


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def ff_frame(
    rows: list[tuple[str, float, float, float]], unit: str = "%"
) -> pd.DataFrame:
    """economic_calendar_ff rows: (timestamp, actual, consensus, previous)."""
    return pd.DataFrame(
        {
            "actual": [r[1] for r in rows],
            "consensus": [r[2] for r in rows],
            "previous": [r[3] for r in rows],
            "previous_unrevised": [r[3] for r in rows],
            "unit": unit,
            "impact": "High",
            "time_masked": False,
        },
        index=pd.DatetimeIndex([ts(r[0]) for r in rows], name="timestamp"),
    )


def te_frame(
    rows: list[tuple[str, float, float, float]], unit: str = "%"
) -> pd.DataFrame:
    """economic_releases / economic_calendar rows, stamped naive like ArcticDB returns."""
    return pd.DataFrame(
        {
            "actual": [r[1] for r in rows],
            "consensus": [r[2] for r in rows],
            "previous": [r[3] for r in rows],
            "unit": unit,
        },
        index=pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows], name="timestamp"),
    )


NAN = math.nan

# CPI y/y: ForexFactory to March, then TE alerts from February (overlapping
# February and March a minute late) to April.
FF = ff_frame(
    [
        ("2024-01-11 13:30", 3.4, 3.2, 3.1),
        ("2024-02-13 13:30", 3.1, 2.9, 3.4),
        ("2024-03-12 12:30", 3.2, 3.1, 3.1),
    ]
)
ALERTS = te_frame(
    [
        ("2024-02-13 13:31", 3.1, 2.9, 3.4),
        ("2024-03-12 12:31", 3.2, 3.1, 3.1),
        ("2024-04-10 12:31", 3.5, 3.4, 3.2),
    ]
)
# Digests: March and April again, and May, hours late and without consensus.
DIGESTS = te_frame(
    [
        ("2024-03-12 22:00", 3.2, NAN, 3.1),
        ("2024-04-10 22:00", 3.5, NAN, 3.2),
        ("2024-05-15 22:00", 3.4, NAN, 3.5),
    ]
)


def test_forexfactory_rows() -> None:
    rows = es.forexfactory_rows([FF])
    assert list(rows.columns) == list(es.COLUMNS)
    assert pd.DatetimeIndex(rows.index).tz is not None
    assert rows.actual.tolist() == [3.4, 3.1, 3.2]
    assert set(rows.source) == {"forexfactory"}
    assert set(rows.time_kind) == {"release"}


def test_forexfactory_rows_scale_unit_and_placeholder() -> None:
    gas = ff_frame([("2024-01-04 15:30", -2.3e10, -1.0e10, 5e9)], unit="B")
    gas["time_masked"] = True
    rows = es.forexfactory_rows([gas], scale=1e-9, unit="Bcf")
    assert rows.actual.iloc[0] == pytest.approx(-23.0)
    assert rows.consensus.iloc[0] == pytest.approx(-10.0)
    assert rows.unit.iloc[0] == "Bcf"
    assert rows.time_kind.iloc[0] == "placeholder"


def test_forexfactory_rows_prior_actual() -> None:
    final = ff_frame(
        [
            # Final CPI: FF's previous is the same month's flash.
            ("2024-01-17 10:00", 2.9, 2.9, 2.9),
            ("2024-02-22 10:00", 2.8, 2.8, 2.8),
            ("2024-03-19 10:00", 2.6, 2.6, 2.6),
        ]
    )
    rows = es.forexfactory_rows([final], previous="prior_actual")
    assert rows.previous.tolist()[1:] == [2.9, 2.8]
    assert math.isnan(rows.previous.iloc[0])
    with pytest.raises(ValueError, match="previous must be"):
        es.forexfactory_rows([final], previous="flash")


def test_forexfactory_rows_chain() -> None:
    old = ff_frame([("2019-03-21 08:30", -0.75, -0.75, -0.75)])
    new = ff_frame(
        [
            ("2019-06-13 07:30", -0.75, -0.75, -0.75),
            ("2019-09-19 07:30", -0.75, -0.75, -0.75),
        ]
    )
    new.loc[new.index[0], ["consensus", "previous"]] = NAN  # as FF has it
    rows = es.forexfactory_rows([old, new])
    assert len(rows) == 3
    assert rows.index.is_monotonic_increasing
    # The new link's first previous is the old link's last actual.
    assert rows.previous.tolist() == [-0.75, -0.75, -0.75]
    assert math.isnan(rows.consensus.iloc[1])


def test_tradingeconomics_rows() -> None:
    rows = es.tradingeconomics_rows(DIGESTS, received=True)
    assert pd.DatetimeIndex(rows.index).tz is not None
    assert set(rows.time_kind) == {"received"}
    assert set(rows.source) == {"tradingeconomics"}


def test_match_window() -> None:
    series = es.forexfactory_rows([FF])
    rows = es.tradingeconomics_rows(
        te_frame(
            [
                ("2024-02-13 13:20", 1, 1, 1),  # 10min early: same release
                ("2024-02-13 13:00", 1, 1, 1),  # 30min early: not
                ("2024-02-14 13:00", 1, 1, 1),  # 23.5h late: same release
                ("2024-02-14 14:00", 1, 1, 1),  # 24.5h late: not
            ]
        )
    )
    found = es.match(rows, series)
    assert found[ts("2024-02-13 13:20")] == ts("2024-02-13 13:30")
    assert pd.isna(found[ts("2024-02-13 13:00")])
    assert found[ts("2024-02-14 13:00")] == ts("2024-02-13 13:30")
    assert pd.isna(found[ts("2024-02-14 14:00")])


def test_merge_series() -> None:
    ff = es.forexfactory_rows([FF])
    te = [
        es.tradingeconomics_rows(ALERTS),
        es.tradingeconomics_rows(DIGESTS, received=True),
    ]
    merged = es.merge_series(ff, te)
    assert merged.actual.tolist() == [3.4, 3.1, 3.2, 3.5, 3.4]
    assert merged.source.tolist() == ["forexfactory"] * 3 + ["tradingeconomics"] * 2
    # April from the alert (not the digest), May from the digest.
    assert merged.index[3] == ts("2024-04-10 12:31")
    assert merged.time_kind.tolist()[3:] == ["release", "received"]
    assert merged.index.is_monotonic_increasing


def test_merge_series_fills_gaps() -> None:
    ff = es.forexfactory_rows([FF.drop(FF.index[1])])
    merged = es.merge_series(ff, [es.tradingeconomics_rows(ALERTS)])
    assert merged.source.tolist() == [
        "forexfactory",
        "tradingeconomics",
        "forexfactory",
        "tradingeconomics",
    ]


def test_merge_series_empty() -> None:
    merged = es.merge_series(es.forexfactory_rows([]), [])
    assert merged.empty
    assert list(merged.columns) == list(es.COLUMNS)


def test_assess_clean_join() -> None:
    ff = es.forexfactory_rows([FF])
    te = [
        es.tradingeconomics_rows(ALERTS),
        es.tradingeconomics_rows(DIGESTS, received=True),
    ]
    merged = es.merge_series(ff, te)
    report = es.assess(merged, ff, te)
    assert report["rows"] == 5
    assert report["forexfactory_rows"] == 3
    assert report["tradingeconomics_rows"] == 2
    assert report["splice"] == ts("2024-04-10 12:31")
    assert report["gap_fills"] == 0
    assert report["overlap"] == 2  # February and March, the alerts' rows
    assert report["actual_mismatch"] == 0
    assert report["raw_scale"] == 1.0
    assert report["consensus_diff_max"] == 0.0
    assert report["lag_minutes"] == pytest.approx(1.0)
    assert report["consensus_forexfactory"] == 1.0
    # Alerts for Feb-Apr, the digest's May (no consensus).
    assert report["consensus_tradingeconomics"] == pytest.approx(0.75)
    assert report["previous_prior_forexfactory"] == 1.0
    assert report["previous_prior_tradingeconomics"] == 1.0
    assert es.warnings_for("cpi", report) == []


def test_assess_flags_jumps() -> None:
    gas_ff = ff_frame(
        [
            ("2024-01-04 15:30", -2.3e10, -1.0e10, 5e9),
            ("2024-01-11 15:30", -1.4e11, -1.2e11, -2.3e10),
            ("2024-01-18 15:30", -1.54e11, -1.6e11, -1.4e11),
        ],
        unit="B",
    )
    gas_te = te_frame(
        [
            ("2024-01-18 23:00", -154.0, NAN, -140.0),
            ("2024-01-25 23:00", -326.0, NAN, -154.0),
        ],
        unit="Bcf",
    )
    te = [es.tradingeconomics_rows(gas_te, received=True)]
    # Without the scale every overlapping actual differs by 1e9.
    ff = es.forexfactory_rows([gas_ff])
    report = es.assess(es.merge_series(ff, te), ff, te)
    assert report["actual_mismatch"] == 1
    assert report["raw_scale"] == pytest.approx(1e-9)
    warnings = es.warnings_for("gas", report)
    assert any("overlapping actuals differ" in w for w in warnings)
    assert any("1e-09x ForexFactory" in w for w in warnings)
    assert any("consensus coverage drops from 100% to 0%" in w for w in warnings)
    assert any("late" in w for w in warnings)

    ff = es.forexfactory_rows([gas_ff], scale=1e-9, unit="Bcf")
    report = es.assess(es.merge_series(ff, te), ff, te, scale=1e-9)
    assert report["actual_mismatch"] == 0
    assert report["raw_scale"] == pytest.approx(1e-9)  # the scale given
    assert report["lag_minutes"] == pytest.approx(450.0)
    warnings = es.warnings_for("gas", report, scale=1e-9)
    assert not any("ForexFactory, scale" in w for w in warnings)
    assert not any("actuals differ" in w for w in warnings)
    # -326 after -154, against FF's changes of -117 and -14.
    assert report["splice_step_z"] == pytest.approx(-172 / (51.5 * 1.4826), rel=1e-3)


def test_assess_previous_semantics() -> None:
    final = ff_frame(
        [
            ("2024-01-17 10:00", 2.9, 2.9, 2.9),
            ("2024-02-22 10:00", 2.8, 2.8, 2.8),
            ("2024-03-19 10:00", 2.6, 2.6, 2.6),
        ]
    )
    te = [
        es.tradingeconomics_rows(
            te_frame(
                [
                    ("2024-03-19 10:01", 2.6, 2.6, 2.8),
                    ("2024-04-17 09:01", 2.4, 2.4, 2.6),
                ]
            )
        )
    ]
    ff = es.forexfactory_rows([final])
    report = es.assess(es.merge_series(ff, te), ff, te)
    assert report["previous_prior_forexfactory"] == 0.0
    assert report["previous_prior_tradingeconomics"] == 1.0
    assert any(
        "previous is the prior actual" in w for w in es.warnings_for("x", report)
    )

    ff = es.forexfactory_rows([final], previous="prior_actual")
    report = es.assess(es.merge_series(ff, te), ff, te)
    assert report["previous_prior_forexfactory"] == 1.0
    assert es.warnings_for("x", report) == []


@pytest.fixture
def arctic(tmp_path: Path) -> Arctic:
    arctic = Arctic(f"lmdb://{tmp_path}/db")
    arctic.create_library("economic_calendar_ff").write("usd_cpi_y_y", FF)
    arctic.create_library("economic_releases").write(
        "united_states_inflation_rate_yoy", ALERTS
    )
    arctic.create_library("economic_calendar").write(
        "united_states_inflation_rate_yoy", DIGESTS
    )
    return arctic


SERIES = {
    "united_states_inflation_rate_yoy": {
        "forexfactory": ["usd_cpi_y_y"],
        "tradingeconomics": [
            "economic_releases/united_states_inflation_rate_yoy",
            "economic_calendar/united_states_inflation_rate_yoy",
        ],
    },
    "missing": {
        "forexfactory": ["nope"],
        "tradingeconomics": ["economic_releases/nope"],
    },
}


def test_merge_economic_series(arctic: Arctic) -> None:
    out = es.merge_economic_series(arctic, SERIES, as_of="2024-06-01")
    assert [name for _, (name,) in out] == ["united_states_inflation_rate_yoy", "jumps"]
    merged, _ = out[0]
    assert merged.actual.tolist() == [3.4, 3.1, 3.2, 3.5, 3.4]
    assert merged.time_kind.tolist()[-1] == "received"
    jumps, _ = out[1]
    assert jumps.index.tolist() == [ts("2024-06-01")]
    assert jumps.series.tolist() == ["united_states_inflation_rate_yoy"]
    assert jumps.warnings.tolist() == [""]


def test_merge_economic_series_published(arctic: Arctic) -> None:
    task = symbol_publisher(template="economic_series/{0}", dynamic_schema=True)(
        es.merge_economic_series  # type: ignore[type-var]
    )
    for as_of in ("2024-06-01", "2024-06-02"):
        task(arctic=arctic, dry_run=False, series=SERIES, as_of=as_of)  # type: ignore
    lib = arctic.get_library("economic_series")
    merged = lib.read("united_states_inflation_rate_yoy").data
    assert len(merged) == 5
    assert merged.source.tolist()[-1] == "tradingeconomics"
    np.testing.assert_allclose(merged.actual, [3.4, 3.1, 3.2, 3.5, 3.4])
    jumps = lib.read("jumps").data
    assert len(jumps) == 2  # a row per run
    assert jumps.overlap.tolist() == [2, 2]
