from typing import Any

import numpy as np
import pandas as pd
import pytest
from arcticdb import Arctic

from tradingo.dag import DAG
from tradingo.resample import Resample, ResampleError, pop_resample
from tradingo.symbols import symbol_provider


@pytest.fixture
def arctic() -> Arctic:
    return Arctic("mem://resample-db")


@pytest.fixture
def bars() -> pd.DataFrame:
    """Two days of 1-minute OHLCV, with NaNs and a gap."""
    idx = pd.date_range("2026-01-05 08:00", "2026-01-06 17:59", freq="1min", tz="UTC")
    idx = idx[(idx.hour >= 8) & (idx.hour < 18)]
    rng = np.random.default_rng(0)
    close = 100 + rng.standard_normal(len(idx)).cumsum()
    data = pd.DataFrame(
        {
            "Open": close + rng.standard_normal(len(idx)) * 0.1,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": rng.integers(0, 100, len(idx)).astype(float),
        },
        index=idx,
    )
    data.iloc[rng.choice(len(idx), 200, replace=False), 3] = np.nan
    return data


@pytest.fixture
def panel(bars: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    data = pd.DataFrame(
        {
            "EUR/USD": bars["Close"],
            "IX.D.SPTRD.IFS.IP": bars["Close"] * 2,
            "AAPL": bars["Close"] * 3,
        }
    )
    data = data.mask(rng.random(data.shape) < 0.05)
    return data


def _provide(arctic: Arctic, symbol: str, **kwargs: Any) -> pd.DataFrame:
    @symbol_provider(data=symbol)
    def provider(data: pd.DataFrame) -> pd.DataFrame:
        return data

    return provider(arctic=arctic, **kwargs)


def test_parse_defaults() -> None:
    spec = Resample.parse({"resample": "15min"})
    assert spec.rule == "15min"
    assert spec.width == pd.Timedelta("15min")
    assert (spec.closed, spec.label, spec.partial) == ("left", "left", False)


def test_parse_agg_default_and_overrides() -> None:
    spec = Resample.parse({"resample": "1h", "agg": "mean,Volume:sum,EUR/USD:last"})
    assert spec.default_agg == "mean"
    assert spec.agg == {"Volume": "sum", "EUR/USD": "last"}
    assert spec.aggregations(["A", "Volume", "EUR/USD"]) == {
        "A": "mean",
        "Volume": "sum",
        "EUR/USD": "last",
    }


@pytest.mark.parametrize(
    "params",
    [
        {"resample": "1M"},  # calendar month: not fixed
        {"resample": "15min", "agg": "median"},
        {"resample": "15min", "closed": "middle"},
    ],
)
def test_parse_rejects(params: dict[str, str]) -> None:
    with pytest.raises(ResampleError):
        Resample.parse(params)


def test_pop_resample_requires_rule() -> None:
    with pytest.raises(ResampleError, match="without resample"):
        pop_resample({"agg": "last"})
    params: dict[str, object] = {"resample": "15min", "as_of": 3}
    assert pop_resample(params) is not None
    assert params == {"as_of": 3}


def test_aggregation_inference() -> None:
    spec = Resample.parse({"resample": "15min"})
    assert spec.aggregations(["Open", "High", "Low", "Close", "Volume", "x"]) == {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
        "x": "last",
    }
    # a panel's field comes from the symbol name and applies to every column
    assert spec.aggregations(["Open", "AAPL"], "u.bid.high") == {
        "Open": "max",
        "AAPL": "max",
    }
    # the raw symbol's side is not a field: fall back to the column names
    assert spec.aggregations(["Open"], "EUR/USD.bid") == {"Open": "first"}


def test_date_range_keeps_whole_buckets() -> None:
    spec = Resample.parse({"resample": "15min"})
    start = pd.Timestamp("2026-01-05 08:07", tz="UTC")
    end = pd.Timestamp("2026-01-05 10:07", tz="UTC")
    lo, hi = spec.date_range(start, end)
    assert lo == pd.Timestamp("2026-01-05 08:15", tz="UTC")
    assert hi == pd.Timestamp("2026-01-05 10:00", tz="UTC") - pd.Timedelta(1, "ns")
    # aligned end: the bucket starting at end is the forming one
    lo, hi = spec.date_range(None, pd.Timestamp("2026-01-05 10:00", tz="UTC"))
    assert lo is None
    assert hi == pd.Timestamp("2026-01-05 10:00", tz="UTC") - pd.Timedelta(1, "ns")
    right = Resample.parse({"resample": "15min", "closed": "right"})
    lo, hi = right.date_range(start, end)
    assert lo == pd.Timestamp("2026-01-05 08:15", tz="UTC") + pd.Timedelta(1, "ns")
    assert hi == pd.Timestamp("2026-01-05 10:00", tz="UTC")
    partial = Resample.parse({"resample": "15min", "partial": "true"})
    assert partial.date_range(start, end) == (start, end)


def test_date_range_buckets_are_utc() -> None:
    # ArcticDB buckets on UTC epoch, whatever the timestamps' zone
    spec = Resample.parse({"resample": "1D"})
    lo, hi = spec.date_range(
        pd.Timestamp("2026-01-05 10:00", tz="America/New_York"),
        pd.Timestamp("2026-01-07 10:00", tz="America/New_York"),
    )
    assert lo == pd.Timestamp("2026-01-06 00:00", tz="UTC")
    assert hi == pd.Timestamp("2026-01-07 00:00", tz="UTC") - pd.Timedelta(1, "ns")


def test_date_range_offset() -> None:
    spec = Resample.parse({"resample": "1h", "offset": "30min"})
    lo, hi = spec.date_range(
        pd.Timestamp("2026-01-05 08:00", tz="UTC"),
        pd.Timestamp("2026-01-05 10:45", tz="UTC"),
    )
    assert lo == pd.Timestamp("2026-01-05 08:30", tz="UTC")
    assert hi == pd.Timestamp("2026-01-05 10:30", tz="UTC") - pd.Timedelta(1, "ns")


@pytest.mark.parametrize("rule", ["5min", "15min", "1h", "1D"])
@pytest.mark.parametrize("closed", ["left", "right"])
def test_provider_ohlcv_matches_pandas(
    arctic: Arctic, bars: pd.DataFrame, rule: str, closed: str
) -> None:
    arctic.get_library("raw", create_if_missing=True).write("EUR/USD.bid", bars)
    query = f"resample={rule}&closed={closed}&label={closed}&partial=true"
    result = _provide(arctic, f"raw/EUR/USD.bid?{query}")

    expected = Resample.parse(
        {"resample": rule, "closed": closed, "label": closed}
    ).apply_pandas(
        bars,
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        },
    )
    assert list(result.columns) == list(bars.columns)
    pd.testing.assert_frame_equal(result, expected, check_freq=False)


def test_provider_panel_matches_pandas(arctic: Arctic, panel: pd.DataFrame) -> None:
    arctic.get_library("prices_1min", create_if_missing=True).write(
        "u.mid.close", panel
    )
    result = _provide(arctic, "prices_1min/u.mid.close?resample=15min&partial=true")
    expected = panel.resample("15min").last().dropna(how="all")
    assert list(result.columns) == list(panel.columns)
    assert isinstance(result.index, pd.DatetimeIndex) and result.index.tz
    pd.testing.assert_frame_equal(result, expected, check_freq=False)


def test_provider_drops_cut_buckets(arctic: Arctic, panel: pd.DataFrame) -> None:
    arctic.get_library("prices_1min", create_if_missing=True).write(
        "u.mid.close", panel
    )
    start = pd.Timestamp("2026-01-05 09:07", tz="UTC")
    end = pd.Timestamp("2026-01-05 10:07", tz="UTC")
    result = _provide(
        arctic,
        "prices_1min/u.mid.close?resample=15min",
        start_date=start,
        end_date=end,
    )
    assert list(result.index) == list(
        pd.date_range("2026-01-05 09:15", "2026-01-05 09:45", freq="15min", tz="UTC")
    )
    # the last whole bucket is the last 1-minute value before 10:00
    pd.testing.assert_series_equal(
        result.iloc[-1],
        panel.loc["2026-01-05 09:45":"2026-01-05 09:59"].ffill().iloc[-1],  # type: ignore[misc]
        check_names=False,
    )
    partial = _provide(
        arctic,
        "prices_1min/u.mid.close?resample=15min&partial=true",
        start_date=start,
        end_date=end,
    )
    assert partial.index[0] == pd.Timestamp("2026-01-05 09:00", tz="UTC")
    assert partial.index[-1] == pd.Timestamp("2026-01-05 10:00", tz="UTC")


def test_provider_columns_and_agg_override(arctic: Arctic, bars: pd.DataFrame) -> None:
    arctic.get_library("raw", create_if_missing=True).write("X", bars)
    result = _provide(
        arctic, "raw/X?columns=Close,Volume&resample=1h&agg=mean,Volume:max&partial=1"
    )
    assert list(result.columns) == ["Close", "Volume"]
    expected = (
        bars[["Close", "Volume"]].resample("1h").agg({"Close": "mean", "Volume": "max"})
    )
    pd.testing.assert_frame_equal(result, expected.dropna(how="all"), check_freq=False)


def test_provider_resample_per_symbol_in_list(
    arctic: Arctic, panel: pd.DataFrame
) -> None:
    lib = arctic.get_library("mixed", create_if_missing=True)
    lib.write("a.close", panel[["EUR/USD"]])
    lib.write("b.close", panel[["AAPL"]].resample("15min").last().dropna())

    @symbol_provider(
        close=["mixed/a.close?resample=15min&partial=true", "mixed/b.close"]
    )
    def provider(close: pd.DataFrame) -> pd.DataFrame:
        return close

    result = provider(arctic=arctic)  # type: ignore
    assert list(result.columns) == ["EUR/USD", "AAPL"]
    assert result.index.equals(lib.read("b.close").data.index)


def test_provider_resample_pickled_raises(arctic: Arctic) -> None:
    arctic.get_library("pk", create_if_missing=True).write_pickle("s", {"a": [1, 2]})
    with pytest.raises(ValueError, match="pickled"):
        _provide(arctic, "pk/s?resample=15min")


def returns(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change(fill_method=None)


def test_dag_task_reads_resampled(arctic: Arctic, panel: pd.DataFrame) -> None:
    arctic.get_library("prices_1min", create_if_missing=True).write(
        "u.mid.close", panel
    )
    dag = DAG.from_config(
        {
            "signals": {
                "returns": {
                    "function": "test.tradingo.test_resample.returns",
                    "depends_on": [],
                    "symbols_in": {"close": "prices_1min/u.mid.close?resample=15min"},
                    "symbols_out": ["signals/u.returns_15min"],
                    "params": {},
                }
            }
        }
    )
    dag["returns"].run(
        arctic=arctic,
        start_date=pd.Timestamp("2026-01-05 08:00", tz="UTC"),
        end_date=pd.Timestamp("2026-01-05 12:00", tz="UTC"),
        dry_run=False,
    )
    out = arctic.get_library("signals").read("u.returns_15min").data
    assert out.index[0] == pd.Timestamp("2026-01-05 08:00", tz="UTC")
    assert out.index[-1] == pd.Timestamp("2026-01-05 11:45", tz="UTC")
    assert (out.index.to_series().diff().dropna() == pd.Timedelta("15min")).all()
