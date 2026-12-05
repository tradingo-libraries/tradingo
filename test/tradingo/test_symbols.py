from collections.abc import Iterator
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from arcticdb import Arctic, LibraryOptions, OutputFormat
from arcticdb.exceptions import NoSuchVersionException, StreamDescriptorMismatch

from tradingo.symbols import (
    Symbol,
    SymbolParseError,
    lib_provider,
    symbol_provider,
    symbol_publisher,
)


@pytest.fixture
def arctic() -> Arctic:
    return Arctic("mem://test-db")


def test_symbol_provider(arctic: Arctic) -> None:

    @symbol_provider(input_1="my-lib/symbol")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    @symbol_publisher("my-lib/symbol")
    def publisher(input_1: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            1,
            index=pd.date_range("2025-01-01", "2026-01-01", unit="ns"),
            columns=["A"],
        )

    publisher(arctic=arctic, input_1=pd.DataFrame(), dry_run=False)
    res = provider(arctic=arctic, input_1="my-lib/symbol")  # type: ignore

    assert res["A"].mean() == 1


def test_symbols_function_is_provided_for_and_published(arctic: Arctic) -> None:

    data = pd.DataFrame(
        1,
        index=pd.date_range("2026-01-27", "2026-01-28", unit="ns"),
        columns=["A"],
    )

    @symbol_provider(input_1="my-lib/symbol")  # type: ignore
    @symbol_publisher("my-lib/out-symbol")
    def provider_publisher(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    lib.write("symbol", data)

    provider_publisher(arctic=arctic, input_1="my-lib/symbol", dry_run=False)  # type: ignore

    assert lib.list_symbols(regex="out-symbol")


def test_symbols_provider_fallsback_to_pickle(arctic: Arctic) -> None:

    data = pd.DataFrame(
        1,
        index=pd.date_range("2026-01-27", "2026-01-28", unit="ns"),
        columns=["A"],
    )

    @symbol_provider(input_1="my-lib/symbol")  # type: ignore
    @symbol_publisher("my-lib/out-symbol")
    def provider_publisher(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    lib.write_pickle("symbol", data)

    provider_publisher(arctic=arctic, input_1="my-lib/symbol", dry_run=False)  # type: ignore

    assert lib.list_symbols(regex="out-symbol")


def test_symbols_provider_pass_a_list(arctic: Arctic) -> None:

    data1 = pd.DataFrame(
        2.0,
        index=pd.date_range("2026-01-25", "2026-01-26", tz="utc", unit="ns"),
        columns=["A"],
    )
    data2 = pd.DataFrame(
        1.0,
        index=pd.date_range("2026-01-27", "2026-01-28", tz="utc", unit="ns"),
        columns=["A"],
    )

    @symbol_provider(input_1=["my-lib/symbol-1", "my-lib/symbol-2"])  # type: ignore
    @symbol_publisher("my-lib/out-symbol")
    def provider_publisher(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    lib.write("symbol-1", data1)
    lib.write("symbol-2", data2)

    provider_publisher(arctic=arctic, input_1=["my-lib/symbol-1", "my-lib/symbol-2"], dry_run=False)  # type: ignore

    assert lib.list_symbols(regex="out-symbol")

    data = lib.read("out-symbol")
    pd.testing.assert_frame_equal(
        pd.concat((data1, data2)), data.data, check_freq=False
    )


# =============================================================================
# Symbol.parse tests
# =============================================================================


def test_symbol_parse_basic() -> None:
    symbol = Symbol.parse("my-lib/my-symbol", {})
    assert symbol.library == "my-lib"
    assert symbol.symbol == "my-symbol"
    assert symbol.kwargs == {}


def test_symbol_parse_with_kwargs() -> None:
    symbol = Symbol.parse("my-lib/{name}", {"name": "test-symbol"})
    assert symbol.library == "my-lib"
    assert symbol.symbol == "test-symbol"


def test_symbol_parse_with_prefix_and_postfix() -> None:
    symbol = Symbol.parse(
        "my-lib/symbol",
        {},
        symbol_prefix="pre-",
        symbol_postfix="-post",
    )
    assert symbol.symbol == "pre-symbol-post"


def test_symbol_parse_with_query_params() -> None:
    symbol = Symbol.parse("my-lib/symbol?columns=A,B,C", {})
    assert symbol.kwargs == {"columns": ["A", "B", "C"]}


def test_symbol_parse_with_as_of() -> None:
    symbol = Symbol.parse("my-lib/symbol?as_of=123", {})
    assert symbol.kwargs == {"as_of": 123}


def test_symbol_parse_with_metadata_true() -> None:
    symbol = Symbol.parse("my-lib/symbol?metadata=true", {})
    assert symbol.kwargs == {"metadata": True}


def test_symbol_parse_with_metadata_false() -> None:
    symbol = Symbol.parse("my-lib/symbol?metadata=false", {})
    assert symbol.kwargs == {"metadata": False}


def test_symbol_parse_with_negative_as_of() -> None:
    symbol = Symbol.parse("my-lib/symbol?as_of=-1", {})
    assert symbol.kwargs == {"as_of": -1}


def test_symbol_parse_with_optional_true() -> None:
    symbol = Symbol.parse("my-lib/symbol?optional=true", {})
    assert symbol.kwargs == {"optional": True}


def test_symbol_parse_with_optional_false() -> None:
    symbol = Symbol.parse("my-lib/symbol?optional=false", {})
    assert symbol.kwargs == {"optional": False}


def test_symbol_parse_missing_param_raises() -> None:
    with pytest.raises(SymbolParseError, match="Missing parameter"):
        Symbol.parse("my-lib/{missing}", {})


def test_symbol_parse_invalid_format_raises() -> None:
    with pytest.raises(SymbolParseError, match="invalid"):
        Symbol.parse("invalid-no-slash", {})


@pytest.mark.parametrize(
    "value, expected",
    [
        ("POLARS", OutputFormat.POLARS),
        ("polars", OutputFormat.POLARS),
        ("PyArrow", OutputFormat.PYARROW),
        ("PANDAS", OutputFormat.PANDAS),
    ],
)
def test_symbol_parse_output_format(value: str, expected: OutputFormat) -> None:
    symbol = Symbol.parse(f"my-lib/symbol?output_format={value}&columns=A,B", {})
    assert symbol.kwargs == {"output_format": expected, "columns": ["A", "B"]}


def test_symbol_parse_invalid_output_format_raises() -> None:
    with pytest.raises(SymbolParseError, match="output_format='numpy' is invalid"):
        Symbol.parse("my-lib/symbol?output_format=numpy", {})


# =============================================================================
# symbol_provider tests
# =============================================================================


def test_symbol_provider_with_symbol_prefix(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        1.0,
        index=pd.date_range("2026-01-01", "2026-01-05", tz="utc", unit="ns"),
        columns=["A"],
    )
    lib.write("prefix-symbol", data)

    @symbol_provider(symbol_prefix="prefix-", input_1="my-lib/symbol")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    result = provider(arctic=arctic)  # type: ignore
    pd.testing.assert_frame_equal(result, data, check_freq=False)


def test_symbol_provider_with_no_date(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1, 2, 3]},
        index=[0, 1, 2],  # Non-datetime index
    )
    lib.write("no-date-symbol", data)

    @symbol_provider(no_date=True, input_1="my-lib/no-date-symbol")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    result = provider(arctic=arctic)  # type: ignore
    pd.testing.assert_frame_equal(result, data)


def test_symbol_provider_raise_if_missing_false(arctic: Arctic) -> None:
    @symbol_provider(input_1="my-lib/nonexistent")  # type: ignore
    def provider(input_1: pd.DataFrame | None) -> pd.DataFrame | None:
        return input_1

    result = provider(arctic=arctic, raise_if_missing=False)  # type: ignore
    assert result is None


def test_symbol_provider_raise_if_missing_true(arctic: Arctic) -> None:
    @symbol_provider(input_1="my-lib/nonexistent")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    with pytest.raises(NoSuchVersionException):
        provider(arctic=arctic, raise_if_missing=True)  # type: ignore


def test_symbol_provider_date_range_filtering(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": range(10)},
        index=pd.date_range("2026-01-01", periods=10, tz="utc", unit="ns"),
    )
    lib.write("range-symbol", data)

    @symbol_provider(input_1="my-lib/range-symbol")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    result = provider(  # type: ignore
        arctic=arctic,
        start_date=pd.Timestamp("2026-01-03", tz="utc"),
        end_date=pd.Timestamp("2026-01-07", tz="utc"),
    )
    assert len(result) == 5
    assert result.index[0] == pd.Timestamp("2026-01-03", tz="utc")
    assert result.index[-1] == pd.Timestamp("2026-01-07", tz="utc")


def test_symbol_provider_dict_of_symbols(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data1 = pd.DataFrame(
        {"A": [1.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    data2 = pd.DataFrame(
        {"B": [2.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("sym1", data1)
    lib.write("sym2", data2)

    @symbol_provider(input_1={"first": "my-lib/sym1", "second": "my-lib/sym2"})  # type: ignore
    def provider(input_1: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        return input_1

    result = provider(arctic=arctic)  # type: ignore
    assert "first" in result
    assert "second" in result
    pd.testing.assert_frame_equal(result["first"], data1, check_freq=False)
    pd.testing.assert_frame_equal(result["second"], data2, check_freq=False)


def test_symbol_provider_passes_dataframe_directly(arctic: Arctic) -> None:
    direct_data = pd.DataFrame({"A": [1, 2, 3]})

    @symbol_provider(input_1="my-lib/symbol")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    result = provider(arctic=arctic, input_1=direct_data)
    pd.testing.assert_frame_equal(result, direct_data)


def test_symbol_provider_with_none_symbol_skips(arctic: Arctic) -> None:
    @symbol_provider(input_1="my-lib/symbol")  # type: ignore
    def provider(input_1: pd.DataFrame | None = None) -> pd.DataFrame | None:
        return input_1

    result = provider(arctic=arctic, input_1=None)
    assert result is None


def test_symbol_provider_passes_dates_to_function(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("symbol", data)

    @symbol_provider(input_1="my-lib/symbol")  # type: ignore
    def provider(
        input_1: pd.DataFrame,
        start_date: pd.Timestamp | None = None,
        end_date: pd.Timestamp | None = None,
    ) -> tuple[pd.DataFrame, pd.Timestamp | None, pd.Timestamp | None]:
        return input_1, start_date, end_date

    start = pd.Timestamp("2026-01-01")
    end = pd.Timestamp("2026-01-10")
    result = provider(arctic=arctic, start_date=start, end_date=end)  # type: ignore
    assert result[1] == start
    assert result[2] == end


def test_symbol_provider_metadata_query_param(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("meta-sym", data, metadata={"run": 1, "reasoning": "bullish"})

    @symbol_provider(prev_meta="my-lib/meta-sym?metadata=true")  # type: ignore[type-var]
    def provider(prev_meta: dict[str, Any]) -> dict[str, Any]:
        return prev_meta

    result = provider(arctic=arctic)  # type: ignore[call-arg]
    assert result == {"run": 1, "reasoning": "bullish"}


def test_symbol_provider_metadata_with_as_of(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("versioned-meta", data, metadata={"run": 1})
    lib.write("versioned-meta", data, metadata={"run": 2})

    @symbol_provider(prev_meta="my-lib/versioned-meta?as_of=0&metadata=true")  # type: ignore[type-var]
    def provider(prev_meta: dict[str, Any]) -> dict[str, Any]:
        return prev_meta

    result = provider(arctic=arctic)  # type: ignore[call-arg]
    assert result == {"run": 1}


def test_symbol_provider_with_columns_query_param(arctic: Arctic) -> None:
    lib = arctic.get_library(name="my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1.0], "B": [2.0], "C": [3.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("multi-col-symbol", data)

    @symbol_provider(input_1="my-lib/multi-col-symbol?columns=A,B")
    def provider(input_1: pd.DataFrame) -> pd.DataFrame:
        return input_1

    result = provider(arctic=arctic)  # type: ignore
    assert list(result.columns) == ["A", "B"]


def test_symbol_provider_optional_returns_none_when_missing(arctic: Arctic) -> None:
    @symbol_provider(prev_positions="my-lib/nonexistent?optional=true")  # type: ignore[type-var]
    def provider(prev_positions: pd.DataFrame | None = None) -> pd.DataFrame | None:
        return prev_positions

    result = provider(arctic=arctic)
    assert result is None


def test_symbol_provider_optional_returns_data_when_present(arctic: Arctic) -> None:
    lib = arctic.get_library("my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("optional-sym", data)

    @symbol_provider(input_1="my-lib/optional-sym?optional=true")  # type: ignore[type-var]
    def provider(input_1: pd.DataFrame | None = None) -> pd.DataFrame | None:
        return input_1

    result = provider(arctic=arctic)
    assert result is not None
    pd.testing.assert_frame_equal(result, data, check_freq=False)


def test_symbol_provider_optional_with_metadata_returns_none_when_missing(
    arctic: Arctic,
) -> None:
    """Mirrors the agent.yaml first-run case: ?as_of=-1&metadata=true&optional=true."""

    @symbol_provider(prev_meta="my-lib/nonexistent?as_of=-1&metadata=true&optional=true")  # type: ignore[type-var]
    def provider(prev_meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
        return prev_meta

    result = provider(arctic=arctic)
    assert result is None


# =============================================================================
# symbol_publisher tests
# =============================================================================


def test_symbol_publisher_no_symbols_acts_as_envelope(arctic: Arctic) -> None:
    """Publisher with no symbols (sentinel/check task) consumes
    dry_run/snapshot/clean and dispatches to the inner function without
    leaking those kwargs into its signature."""

    captured: dict[str, object] = {}

    @symbol_publisher()
    def check(value: int) -> None:
        captured["value"] = value
        return None

    result = check(arctic=arctic, value=7, dry_run=False, snapshot="snap", clean=True)

    assert result is None
    assert captured == {"value": 7}


def test_symbol_publisher_dry_run_returns_concat(arctic: Arctic) -> None:
    @symbol_publisher("lib1/sym1", "lib2/sym2")
    def publisher() -> tuple[pd.DataFrame, pd.DataFrame]:
        df1 = pd.DataFrame(
            {"A": [1]}, index=pd.date_range("2026-01-01", periods=1, unit="ns")
        )
        df2 = pd.DataFrame(
            {"B": [2]}, index=pd.date_range("2026-01-01", periods=1, unit="ns")
        )
        return df1, df2

    result = publisher(arctic=arctic, dry_run=True)
    assert isinstance(result, pd.DataFrame)
    assert ("lib1/sym1", "A") in result.columns
    assert ("lib2/sym2", "B") in result.columns


def test_symbol_publisher_with_symbol_prefix(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/symbol", symbol_prefix="pre-")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    assert "pre-symbol" in lib.list_symbols()


def test_symbol_publisher_with_symbol_postfix(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/symbol", symbol_postfix="-post")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    assert "symbol-post" in lib.list_symbols()


def test_symbol_publisher_with_prefix_and_postfix(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/symbol", symbol_prefix="pre-", symbol_postfix="-post")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    assert "pre-symbol-post" in lib.list_symbols()


def test_symbol_publisher_with_astype_single(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/typed", astype=np.dtype("float32"))
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0, 2.0]},
            index=pd.date_range("2026-01-01", periods=2, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    result = cast(pd.DataFrame, lib.read("typed").data)
    assert result["A"].dtype == np.float32


def test_symbol_publisher_with_astype_dict(arctic: Arctic) -> None:
    @symbol_publisher(
        "my-lib/typed-dict",
        astype={"A": np.dtype("float32"), "B": np.dtype("int32")},
    )
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0, 2.0], "B": [3.0, 4.0]},
            index=pd.date_range("2026-01-01", periods=2, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    result = cast(pd.DataFrame, lib.read("typed-dict").data)
    assert result["A"].dtype == np.float32
    assert result["B"].dtype == np.int32


def test_symbol_publisher_with_template(arctic: Arctic) -> None:
    @symbol_publisher(template="{0}/{1}")  # type: ignore
    def publisher() -> (
        tuple[
            tuple[pd.DataFrame, tuple[str, str]], tuple[pd.DataFrame, tuple[str, str]]
        ]
    ):
        df1 = pd.DataFrame(
            {"A": [1]}, index=pd.date_range("2026-01-01", periods=1, unit="ns")
        )
        df2 = pd.DataFrame(
            {"B": [2]}, index=pd.date_range("2026-01-01", periods=1, unit="ns")
        )
        return (df1, ("lib1", "sym1")), (df2, ("lib2", "sym2"))

    publisher(arctic=arctic, dry_run=False)
    assert "sym1" in arctic.get_library("lib1").list_symbols()
    assert "sym2" in arctic.get_library("lib2").list_symbols()


def test_symbol_publisher_generator_publishes_each_batch(arctic: Arctic) -> None:
    def frame(start: str, value: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [value] * 2},
            index=pd.date_range(start, periods=2, freq="D", unit="ns"),
        )

    @symbol_publisher(template="batch-lib/{0}")  # type: ignore
    def publisher() -> Iterator[tuple[tuple[pd.DataFrame, tuple[str]], ...]]:
        yield (frame("2026-01-01", 1.0), ("sym",)), (frame("2026-01-01", 5.0), ("x",))
        yield ((frame("2026-01-03", 2.0), ("sym",)),)

    publisher(arctic=arctic, dry_run=False)
    publisher(arctic=arctic, dry_run=False, clean=True)

    lib = arctic.get_library("batch-lib")
    result = cast(pd.DataFrame, lib.read("sym").data)
    # clean deletes before the first batch only, so both batches survive.
    assert result["A"].tolist() == [1.0, 1.0, 2.0, 2.0]
    assert cast(pd.DataFrame, lib.read("x").data)["A"].tolist() == [5.0, 5.0]

    dry = publisher(arctic=arctic, dry_run=True)
    assert dry is not None
    assert dry[("batch-lib/sym", "A")].tolist() == [1.0, 1.0, 2.0, 2.0]


def test_symbol_publisher_write_pickle(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/pickled", write_pickle=True)
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1, 2, 3]},
            index=[0, 1, 2],  # Non-datetime index
        )

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    result = lib.read("pickled").data
    assert isinstance(result, pd.DataFrame)
    assert list(result["A"]) == [1, 2, 3]


def test_symbol_publisher_with_snapshot(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/snap-symbol")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False, snapshot="my-snapshot")
    lib = arctic.get_library("my-lib")
    assert "my-snapshot" in lib.list_snapshots()


def test_symbol_publisher_snapshot_replaces_existing(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/snap-replace")
    def publisher(value: int) -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [float(value)]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, value=1, dry_run=False, snapshot="replace-snap")
    publisher(arctic=arctic, value=2, dry_run=False, snapshot="replace-snap")

    lib = arctic.get_library("my-lib")
    snapshots = lib.list_snapshots()
    assert "replace-snap" in snapshots


def test_symbol_publisher_with_clean(arctic: Arctic) -> None:
    lib = arctic.get_library("my-lib", create_if_missing=True)
    old_data = pd.DataFrame(
        {"A": [0.0]},
        index=pd.date_range("2025-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("clean-symbol", old_data)

    @symbol_publisher("my-lib/clean-symbol")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False, clean=True)
    lib = arctic.get_library("my-lib", create_if_missing=True)
    result = cast(pd.DataFrame, lib.read("clean-symbol").data)
    assert len(result) == 1
    assert result.index[0].year == 2026


def test_symbol_publisher_skips_empty_dataframe(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/empty-symbol")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame()

    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib", create_if_missing=True)
    assert "empty-symbol" not in lib.list_symbols()


def test_symbol_publisher_dynamic_metadata(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/meta-symbol")  # type: ignore[type-var]
    def publisher() -> tuple[pd.DataFrame, dict[str, Any]]:
        df = pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )
        return df, {"reasoning": "bullish", "tokens_in": 100}

    publisher(arctic=arctic, dry_run=False)
    item = arctic.get_library("my-lib").read("meta-symbol")
    assert item.metadata == {"reasoning": "bullish", "tokens_in": 100}


def test_symbol_publisher_dynamic_metadata_merges_static(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/merge-meta", metadata={"static_key": "static_val"})  # type: ignore[type-var]
    def publisher() -> tuple[pd.DataFrame, dict[str, Any]]:
        df = pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )
        return df, {"dynamic_key": "dynamic_val"}

    publisher(arctic=arctic, dry_run=False)
    item = arctic.get_library("my-lib").read("merge-meta")
    assert item.metadata == {"static_key": "static_val", "dynamic_key": "dynamic_val"}


def test_symbol_publisher_dynamic_metadata_dry_run_excludes_dict(
    arctic: Arctic,
) -> None:
    @symbol_publisher("my-lib/dry-meta")  # type: ignore[type-var]
    def publisher() -> tuple[pd.DataFrame, dict[str, Any]]:
        df = pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )
        return df, {"reasoning": "test"}

    result = publisher(arctic=arctic, dry_run=True)
    assert isinstance(result, pd.DataFrame)
    assert ("my-lib/dry-meta", "A") in result.columns


def test_symbol_publisher_rejects_positional_args(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/symbol")
    def publisher(value: int) -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [float(value)]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    with pytest.raises(ValueError, match="Keyword only arguments"):
        publisher(arctic, False, None, False, 1)


def test_symbol_publisher_with_formatted_symbol(arctic: Arctic) -> None:
    @symbol_publisher("my-lib/{name}")
    def publisher(name: str) -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    publisher(arctic=arctic, name="formatted-sym", dry_run=False)
    lib = arctic.get_library("my-lib")
    assert "formatted-sym" in lib.list_symbols()


def test_symbol_publisher_with_library_options(arctic: Arctic) -> None:
    options = LibraryOptions(rows_per_segment=10)

    @symbol_publisher("options-lib/symbol", library_options=options)
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": range(100)},
            index=pd.date_range("2026-01-01", periods=100, unit="ns"),
        )

    publisher(arctic=arctic, dry_run=False)
    assert "options-lib" in arctic.list_libraries()


# =============================================================================
# lib_provider tests
# =============================================================================


def test_lib_provider_basic(arctic: Arctic) -> None:
    from arcticdb.version_store.library import Library

    @lib_provider(my_lib="test-lib")  # type: ignore
    def func(arctic: Arctic, my_lib: Library) -> str:
        return str(my_lib.name)

    result = func(arctic=arctic)  # type: ignore
    assert result == "test-lib"


def test_lib_provider_creates_library_if_missing(arctic: Arctic) -> None:
    from arcticdb.version_store.library import Library

    @lib_provider(new_lib="brand-new-lib")  # type: ignore
    def func(arctic: Arctic, new_lib: Library) -> str:
        return str(new_lib.name)

    result = func(arctic=arctic)  # type: ignore
    assert result == "brand-new-lib"
    assert "brand-new-lib" in arctic.list_libraries()


def test_lib_provider_override_via_kwarg(arctic: Arctic) -> None:
    from arcticdb.version_store.library import Library

    @lib_provider(my_lib="default-lib")  # type: ignore
    def func(arctic: Arctic, my_lib: Library) -> str:
        return str(my_lib.name)

    result = func(arctic=arctic, my_lib="override-lib")
    assert result == "override-lib"


def test_lib_provider_multiple_libs(arctic: Arctic) -> None:
    from arcticdb.version_store.library import Library

    @lib_provider(lib_a="lib-a", lib_b="lib-b")  # type: ignore
    def func(arctic: Arctic, lib_a: Library, lib_b: Library) -> tuple[str, str]:
        return lib_a.name, lib_b.name

    result = func(arctic=arctic)  # type: ignore
    assert result == ("lib-a", "lib-b")


# =============================================================================
# Combined decorator tests
# =============================================================================


def test_lib_provider_with_symbol_publisher(arctic: Arctic) -> None:
    from arcticdb.version_store.library import Library

    @lib_provider(output_lib="combined-lib")  # type: ignore
    @symbol_publisher("combined-lib/symbol")
    def func(arctic: Arctic, output_lib: Library) -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]},
            index=pd.date_range("2026-01-01", periods=1, unit="ns"),
        )

    func(arctic=arctic, dry_run=False)  # type: ignore
    lib = arctic.get_library("combined-lib")
    assert "symbol" in lib.list_symbols()


def test_provider_and_publisher_passes_arctic_to_function(arctic: Arctic) -> None:
    lib = arctic.get_library("my-lib", create_if_missing=True)
    data = pd.DataFrame(
        {"A": [1.0]},
        index=pd.date_range("2026-01-01", periods=1, tz="utc", unit="ns"),
    )
    lib.write("input-sym", data)

    @symbol_provider(input_1="my-lib/input-sym")  # type: ignore
    @symbol_publisher("my-lib/output-sym")
    def func(input_1: pd.DataFrame, arctic: Arctic) -> pd.DataFrame:
        assert arctic is not None
        return input_1

    func(arctic=arctic, dry_run=False)  # type: ignore
    assert "output-sym" in lib.list_symbols()


def test_coerce_to_schema_columns_and_index(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tradingo.symbols import _coerce_columns, _coerce_index

    idx = pd.date_range("2024-01-01", periods=3, freq="D", unit="ns")
    df = pd.DataFrame({"b": 1.0, "z": 2.0}, index=idx)

    with caplog.at_level("WARNING"):
        out = _coerce_columns(df, ["a", "b"], "sym")
    assert list(out.columns) == ["a", "b"]
    assert out["a"].isna().all()
    assert "adding missing" in caplog.text and "dropping" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        out = _coerce_index(df, "DateTime", True, "sym")
    assert isinstance(out.index, pd.DatetimeIndex)
    assert str(out.index.tz) == "UTC"
    assert out.index.name == "DateTime"
    assert "tz-naive" in caplog.text

    out = _coerce_index(df.tz_localize("US/Eastern"), None, True, "sym")
    assert isinstance(out.index, pd.DatetimeIndex)
    assert str(out.index.tz) == "UTC"


def test_coerce_types(caplog: pytest.LogCaptureFixture) -> None:
    from tradingo.symbols import _coerce_types

    df = pd.DataFrame(
        {
            "f": [1, 2],
            "s": pd.Series([1, None], dtype=object),
            "b": [1, 0],
            "keep": [1, 2],
        },
    )
    with caplog.at_level("WARNING"):
        out = _coerce_types(
            df, {"f": "FLOAT64", "s": "UTF_DYNAMIC64", "b": "BOOL8"}, "sym"
        )
    assert out["f"].dtype == np.float64
    assert out["b"].dtype == bool
    assert out["s"].tolist()[0] == "1" and pd.isna(out["s"].tolist()[1])
    assert out["keep"].dtype == df["keep"].dtype
    assert "casting column 'f'" in caplog.text


def test_symbol_publisher_coerce_types_float_to_int(
    arctic: Arctic, caplog: pytest.LogCaptureFixture
) -> None:
    index = pd.date_range("2026-01-01", periods=4, tz="UTC", unit="ns")

    rows: dict[str, Any] = {}

    @symbol_publisher("my-lib/ints", coerce_types=True)
    def publisher() -> pd.DataFrame:
        return pd.DataFrame({"A": rows["values"]}, index=rows["index"])

    rows.update(values=[1, 2], index=index[:2])
    publisher(arctic=arctic, dry_run=False)
    lib = arctic.get_library("my-lib")
    assert cast(pd.DataFrame, lib.read("ints").data)["A"].dtype == np.int64

    with caplog.at_level("WARNING"):
        rows.update(values=[3.0, 4.0], index=index[2:])
        publisher(arctic=arctic, dry_run=False)

    result = cast(pd.DataFrame, arctic.get_library("my-lib").read("ints").data)
    assert result["A"].dtype == np.int64
    assert result["A"].tolist() == [1, 2, 3, 4]
    assert "casting column 'A' from float64 to int64" in caplog.text


def _stored_with_float_strings(arctic: Arctic, sym: str) -> pd.DatetimeIndex:
    """A log first written when its string column was all NaN (float64)."""
    index = pd.date_range("2026-01-01", periods=4, tz="UTC", name="DateTime", unit="ns")
    arctic.get_library("my-lib", create_if_missing=True).write(
        sym,
        pd.DataFrame(
            {
                "dealId": [np.nan, np.nan],
                "epic": ["X", "nan"],
                "size": [1.0, 2.0],
                "old": [1, 2],
            },
            index=index[:2],
        ),
    )
    return index


def test_symbol_publisher_migrate_schema(
    arctic: Arctic, caplog: pytest.LogCaptureFixture
) -> None:
    index = _stored_with_float_strings(arctic, "migrate")

    @symbol_publisher("my-lib/migrate", migrate_schema=True)
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "dealId": pd.Series(["D1", None], dtype=object, index=index[2:]),
                "epic": pd.Series(["Y", None], dtype=object, index=index[2:]),
                "size": [3.0, np.nan],
                "level": [10.0, np.nan],
            },
            index=index[2:],
        )

    with caplog.at_level("WARNING"):
        publisher(arctic=arctic, dry_run=False)

    lib = arctic.get_library("my-lib")
    result = cast(pd.DataFrame, lib.read("migrate").data)
    assert list(result.columns) == ["dealId", "epic", "size", "level"]
    assert result["dealId"].astype(object).where(
        result["dealId"].notna(), None
    ).tolist() == [None, None, "D1", None]
    assert result["epic"].astype(object).where(
        result["epic"].notna(), None
    ).tolist() == ["X", None, "Y", None]
    assert result["size"].tolist()[:3] == [1.0, 2.0, 3.0]
    assert result["level"].isna().tolist() == [True, True, False, True]
    assert "migrating 2 rows (dropping columns ['old'])" in caplog.text
    # the pre-migration version is kept
    assert len(lib.list_versions("migrate")) == 3


def test_symbol_publisher_migrate_schema_index_name(
    arctic: Arctic, caplog: pytest.LogCaptureFixture
) -> None:
    """An unnamed stored index is renamed once, then updates go straight through."""
    index = pd.date_range("2026-01-01", periods=4, tz="UTC", name="DateTime")
    lib = arctic.get_library("my-lib", create_if_missing=True)
    lib.write(
        "index-name", pd.DataFrame({"a": [1.0, 2.0]}, index=index[:2].rename(None))
    )

    def publish(rows: slice) -> None:
        @symbol_publisher("my-lib/index-name", migrate_schema=True)
        def publisher() -> pd.DataFrame:
            return pd.DataFrame({"a": [3.0] * len(index[rows])}, index=index[rows])

        publisher(arctic=arctic, dry_run=False)

    with caplog.at_level("WARNING"):
        publish(slice(2, 3))
    assert "migrating 2 rows" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING"):
        publish(slice(3, 4))
    assert "migrating" not in caplog.text

    result = cast(pd.DataFrame, arctic.get_library("my-lib").read("index-name").data)
    assert result.index.name == "DateTime"
    assert result["a"].tolist() == [1.0, 2.0, 3.0, 3.0]


def test_symbol_publisher_schema_mismatch_raises_without_migrate(
    arctic: Arctic,
) -> None:
    index = _stored_with_float_strings(arctic, "no-migrate")

    @symbol_publisher("my-lib/no-migrate")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "dealId": pd.Series(["D1"], dtype=object),
                "size": [3.0],
                "old": [3],
            },
        ).set_axis(index[2:3])

    with pytest.raises(StreamDescriptorMismatch):
        publisher(arctic=arctic, dry_run=False)


def test_symbol_publisher_migrate_schema_union_keeps_all_columns(
    arctic: Arctic,
) -> None:
    """A universe whose epics change keeps the old epics' history."""
    index = pd.date_range("2026-01-01", periods=5, tz="UTC", name="DateTime")
    frames = iter(
        [
            pd.DataFrame(
                {"KA.SPY": [1.0, 2.0], "SMH": [0.0, 1.0], "note": ["a", "b"]},
                index=index[:2],
            ),
            # epic swapped, string column absent
            pd.DataFrame({"SI.SPY": [5.0, 0.0], "SMH": [3.0, 3.0]}, index=index[2:4]),
            # no new columns: a plain update, no migration
            pd.DataFrame({"SI.SPY": [7.0], "SMH": [4.0]}, index=index[4:]),
        ]
    )

    @symbol_publisher("my-lib/union", migrate_schema="union")
    def publisher() -> pd.DataFrame:
        return next(frames)

    for _ in range(3):
        publisher(arctic=arctic, dry_run=False)

    lib = arctic.get_library("my-lib")
    result = cast(pd.DataFrame, lib.read("union").data)
    assert list(result.columns) == ["KA.SPY", "SMH", "note", "SI.SPY"]
    assert result["KA.SPY"].tolist()[:2] == [1.0, 2.0]
    assert result["KA.SPY"].isna().tolist() == [False, False, True, True, True]
    assert result["SMH"].tolist() == [0.0, 1.0, 3.0, 3.0, 4.0]
    assert result["note"].tolist()[:2] == ["a", "b"]
    assert result["note"].isna().tolist() == [False, False, True, True, True]
    assert result["SI.SPY"].tolist()[2:] == [5.0, 0.0, 7.0]
    # write, migration rewrite + update, then a single update
    assert len(lib.list_versions("union")) == 4


def test_symbol_publisher_migrate_schema_union_new_symbol(arctic: Arctic) -> None:
    index = pd.date_range("2026-01-01", periods=2, tz="UTC", name="DateTime")

    @symbol_publisher("my-lib/union-new", migrate_schema="union")
    def publisher() -> pd.DataFrame:
        return pd.DataFrame({"A": [1.0, 2.0]}, index=index)

    publisher(arctic=arctic, dry_run=False)

    result = cast(pd.DataFrame, arctic.get_library("my-lib").read("union-new").data)
    assert result["A"].tolist() == [1.0, 2.0]


def test_symbol_publisher_dynamic_schema_creates_dynamic_library(
    arctic: Arctic,
) -> None:
    index = pd.date_range("2026-01-01", periods=4, tz="UTC", name="DateTime")
    frames = iter(
        [
            pd.DataFrame({"a": [1.0, 2.0]}, index=index[:2]),
            # a new column needs dynamic schema
            pd.DataFrame({"a": [3.0, 4.0], "b": [5.0, 6.0]}, index=index[2:]),
        ]
    )

    @symbol_publisher("dyn-lib/sym", dynamic_schema=True)
    def publisher() -> pd.DataFrame:
        return next(frames)

    publisher(arctic=arctic, dry_run=False)
    publisher(arctic=arctic, dry_run=False)

    lib = arctic.get_library("dyn-lib")
    assert lib.options().dynamic_schema
    result = cast(pd.DataFrame, lib.read("sym").data)
    assert list(result.columns) == ["a", "b"]
    assert result["a"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_symbol_publisher_dynamic_schema_overrides_library_options(
    arctic: Arctic,
) -> None:
    options = LibraryOptions(dynamic_schema=False, rows_per_segment=1000)

    @symbol_publisher("dyn-lib-opts/sym", library_options=options, dynamic_schema=True)
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"a": [1.0]},
            index=pd.DatetimeIndex(["2026-01-01"], tz="UTC", name="DateTime"),
        )

    publisher(arctic=arctic, dry_run=False)

    created = arctic.get_library("dyn-lib-opts").options()
    assert created.dynamic_schema
    assert created.rows_per_segment == 1000
    # the caller's options are not mutated
    assert not options.dynamic_schema


def test_symbol_publisher_dynamic_schema_warns_on_static_library(
    arctic: Arctic, caplog: pytest.LogCaptureFixture
) -> None:
    arctic.create_library("static-lib")

    @symbol_publisher("static-lib/sym", dynamic_schema=True)
    def publisher() -> pd.DataFrame:
        return pd.DataFrame(
            {"a": [1.0]},
            index=pd.DatetimeIndex(["2026-01-01"], tz="UTC", name="DateTime"),
        )

    with caplog.at_level("WARNING"):
        publisher(arctic=arctic, dry_run=False)

    assert not arctic.get_library("static-lib").options().dynamic_schema
    assert "library static-lib was created with" in caplog.text


# =============================================================================
# output_format (polars / pyarrow reads)
# =============================================================================


@pytest.fixture
def ten_days(arctic: Arctic) -> Any:
    data = pd.DataFrame(
        {"A": np.arange(10.0), "B": np.arange(10.0) * 2},
        index=pd.date_range(
            "2026-01-01", periods=10, tz="utc", unit="ns", name="DateTime"
        ),
    )
    arctic.get_library("my-lib", create_if_missing=True).write("ten-days", data)
    return data


def test_symbol_provider_reads_polars(arctic: Arctic, ten_days: pd.DataFrame) -> None:
    @symbol_provider(input_1="my-lib/ten-days?output_format=POLARS")
    def provider(input_1: Any) -> Any:
        return input_1

    result = provider(  # type: ignore
        arctic=arctic,
        start_date=pd.Timestamp("2026-01-03", tz="utc"),
        end_date=pd.Timestamp("2026-01-07", tz="utc"),
    )
    assert isinstance(result, pl.DataFrame)
    assert result.columns == ["DateTime", "A", "B"]
    assert result.schema["DateTime"] == pl.Datetime("ns", "UTC")
    assert result["A"].to_list() == [2.0, 3.0, 4.0, 5.0, 6.0]


def test_symbol_provider_reads_polars_columns_lowercase(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1="my-lib/ten-days?output_format=polars&columns=B")
    def provider(input_1: Any) -> Any:
        return input_1

    result = provider(arctic=arctic)  # type: ignore
    assert isinstance(result, pl.DataFrame)
    assert result.columns == ["DateTime", "B"]
    assert result["B"].to_list() == (ten_days["B"]).tolist()


def test_symbol_provider_reads_pyarrow(arctic: Arctic, ten_days: pd.DataFrame) -> None:
    @symbol_provider(input_1="my-lib/ten-days?output_format=PYARROW")
    def provider(input_1: Any) -> Any:
        return input_1

    result = provider(arctic=arctic)  # type: ignore
    assert isinstance(result, pa.Table)
    assert result.num_rows == 10


def test_symbol_provider_output_format_in_dict(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(
        inputs={"a": "my-lib/ten-days?output_format=POLARS", "b": "my-lib/ten-days"}  # type: ignore[arg-type]
    )
    def provider(inputs: dict[str, Any]) -> Any:
        return inputs

    result = provider(arctic=arctic)  # type: ignore
    assert isinstance(result["a"], pl.DataFrame)
    assert isinstance(result["b"], pd.DataFrame)


def test_symbol_provider_output_format_in_overridden_symbol(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    """The format is part of the symbol string, so a per-run override sets it."""

    @symbol_provider(input_1="my-lib/ten-days")
    def provider(input_1: Any) -> Any:
        return input_1

    result = provider(arctic=arctic, input_1="my-lib/ten-days?output_format=POLARS")
    assert isinstance(result, pl.DataFrame)


def test_symbol_provider_passes_polars_directly(arctic: Arctic) -> None:
    direct = pl.DataFrame({"A": [1, 2, 3]})

    @symbol_provider(input_1="my-lib/symbol")
    def provider(input_1: Any) -> Any:
        return input_1

    assert provider(arctic=arctic, input_1=direct) is direct


def test_symbol_provider_list_rejects_polars(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(
        input_1=["my-lib/ten-days?output_format=POLARS", "my-lib/ten-days"]
    )
    def provider(input_1: pd.DataFrame) -> Any:
        return input_1

    with pytest.raises(SymbolParseError, match="output_format must be PANDAS"):
        provider(arctic=arctic)  # type: ignore


def test_symbol_provider_polars_optional_missing(arctic: Arctic) -> None:
    @symbol_provider(input_1="my-lib/missing?output_format=POLARS&optional=true")
    def provider(input_1: Any) -> Any:
        return input_1

    assert provider(arctic=arctic) is None  # type: ignore


# =============================================================================
# ArcticDB 7 behaviour changes
# =============================================================================


def test_symbols_provider_falls_back_to_pickle_with_date_range(
    arctic: Arctic,
) -> None:
    """ArcticDB 7 raises SchemaException for a date_range read of pickled data."""
    data = pd.DataFrame({"A": [1, 2]}, index=pd.Index(["x", "y"]))
    arctic.get_library("my-lib", create_if_missing=True).write_pickle("pickled", data)

    @symbol_provider(input_1="my-lib/pickled")
    def provider(input_1: pd.DataFrame) -> Any:
        return input_1

    result = provider(  # type: ignore
        arctic=arctic,
        start_date=pd.Timestamp("2026-01-01", tz="utc"),
        end_date=pd.Timestamp("2026-01-02", tz="utc"),
    )
    pd.testing.assert_frame_equal(result, data)


@pytest.mark.parametrize("stored_tz", ["UTC", None])
def test_symbol_publisher_keeps_stored_index_tz(
    arctic: Arctic, stored_tz: str | None
) -> None:
    """Static schema rejects an index timezone change in ArcticDB 7 (6.x took it)."""
    index = pd.date_range("2026-01-01", periods=4, tz="utc", unit="ns")
    stored = pd.DataFrame({"A": [1.0, 2.0]}, index=index[:2].tz_convert(stored_tz))
    arctic.get_library("my-lib", create_if_missing=True).write("tz", stored)
    new_index = index[2:].tz_localize(None) if stored_tz else index[2:]

    @symbol_publisher("my-lib/tz")
    def publisher() -> Any:
        return pd.DataFrame({"A": [3.0, 4.0]}, index=new_index)

    publisher(arctic=arctic, dry_run=False)

    result = arctic.get_library("my-lib").read("tz").data
    assert str(result.index.tz) == str(stored_tz)
    assert result["A"].tolist() == [1.0, 2.0, 3.0, 4.0]


def test_symbol_publisher_tz_alignment_keeps_other_mismatches(arctic: Arctic) -> None:
    index = pd.date_range("2026-01-01", periods=2, tz="utc", unit="ns")
    lib = arctic.get_library("my-lib", create_if_missing=True)
    lib.write("cols", pd.DataFrame({"A": [1.0]}, index=index[:1]))

    @symbol_publisher("my-lib/cols")
    def publisher() -> Any:
        return pd.DataFrame({"B": [2.0]}, index=index[1:].tz_localize(None))

    with pytest.raises(StreamDescriptorMismatch):
        publisher(arctic=arctic, dry_run=False)


# =============================================================================
# output_format from the parameter's annotation
# =============================================================================


def test_symbol_provider_infers_polars_from_annotation(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1="my-lib/ten-days")
    def provider(input_1: pl.DataFrame) -> Any:
        return input_1

    result = provider(  # type: ignore
        arctic=arctic,
        start_date=pd.Timestamp("2026-01-03", tz="utc"),
        end_date=pd.Timestamp("2026-01-04", tz="utc"),
    )
    assert isinstance(result, pl.DataFrame)
    assert result["A"].to_list() == [2.0, 3.0]


def test_symbol_provider_infers_pyarrow_from_annotation(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1="my-lib/ten-days")
    def provider(input_1: pa.Table) -> Any:
        return input_1

    assert isinstance(provider(arctic=arctic), pa.Table)  # type: ignore


def test_symbol_provider_explicit_output_format_beats_annotation(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1="my-lib/ten-days?output_format=PANDAS")
    def provider(input_1: pl.DataFrame) -> Any:
        return input_1

    assert isinstance(provider(arctic=arctic), pd.DataFrame)  # type: ignore


def test_symbol_provider_override_without_format_keeps_annotation(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1="my-lib/other")
    def provider(input_1: pl.DataFrame) -> Any:
        return input_1

    result = provider(arctic=arctic, input_1="my-lib/ten-days")  # type: ignore
    assert isinstance(result, pl.DataFrame)


def test_symbol_provider_infers_through_publisher(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    """Task.function wraps the publisher first; the annotation is still seen."""
    seen: list[object] = []

    def task(input_1: pl.DataFrame | None) -> pd.DataFrame:
        seen.append(input_1)
        assert input_1 is not None
        return input_1.to_pandas().set_index("DateTime")

    function = symbol_provider(input_1="my-lib/ten-days")(  # type: ignore[type-var]
        symbol_publisher("my-lib/ten-days-copy")(task)
    )
    function(arctic=arctic, dry_run=False)  # type: ignore

    assert isinstance(seen[0], pl.DataFrame)
    copied = arctic.get_library("my-lib").read("ten-days-copy").data
    assert copied["A"].tolist() == ten_days["A"].tolist()


def test_symbol_provider_infers_dict_values(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(
        inputs={"a": "my-lib/ten-days", "b": "my-lib/ten-days?output_format=pandas"}  # type: ignore[arg-type]
    )
    def provider(inputs: dict[str, pl.DataFrame]) -> Any:
        return inputs

    result = provider(arctic=arctic)  # type: ignore
    assert isinstance(result["a"], pl.DataFrame)
    assert isinstance(result["b"], pd.DataFrame)


def test_symbol_provider_infers_from_unresolvable_string_annotation(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    """A forward reference that can't be evaluated is read as text."""

    def task(input_1: Any, other: Any = None) -> Any:
        return input_1

    task.__annotations__ = {"input_1": "pl.DataFrame | None", "other": "Missing"}
    provider = symbol_provider(input_1="my-lib/ten-days")(task)

    assert isinstance(provider(arctic=arctic), pl.DataFrame)  # type: ignore


def test_symbol_provider_list_rejects_polars_annotation(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1=["my-lib/ten-days", "my-lib/ten-days"])
    def provider(input_1: pl.DataFrame) -> Any:
        return input_1

    with pytest.raises(SymbolParseError, match="can't be annotated as POLARS"):
        provider(arctic=arctic)  # type: ignore


def test_symbol_provider_unannotated_and_mixed_union_read_pandas(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    @symbol_provider(input_1="my-lib/ten-days", input_2="my-lib/ten-days")
    def provider(input_1, input_2: pl.DataFrame | pd.DataFrame) -> Any:  # type: ignore[no-untyped-def]
        return input_1, input_2

    first, second = provider(arctic=arctic)  # type: ignore
    assert isinstance(first, pd.DataFrame)
    assert isinstance(second, pd.DataFrame)


# =============================================================================
# publishing polars
# =============================================================================


def test_symbol_publisher_polars_round_trip(
    arctic: Arctic, ten_days: pd.DataFrame
) -> None:
    """Read as polars, return polars (a NamedTuple too), publish; then update."""

    class Result(NamedTuple):
        doubled: pl.DataFrame
        gaps: pl.DataFrame

    @symbol_provider(prices="my-lib/ten-days")  # type: ignore[type-var]
    @symbol_publisher("out/doubled", "out/gaps", astype={"B": np.dtype("float32")})
    def task(prices: pl.DataFrame | pl.LazyFrame) -> Any:
        frame = prices.lazy().collect()
        return Result(
            frame.with_columns(pl.col("A", "B") * 2),
            frame.select("DateTime", pl.when(pl.col("A") > 4).then("A").alias("A")),
        )

    for _ in range(2):
        task(arctic=arctic, dry_run=False)  # type: ignore

    out = arctic.get_library("out")
    pd.testing.assert_frame_equal(
        out.read("doubled").data,
        (ten_days * 2).astype({"B": "float32"}),
        check_freq=False,
    )
    pd.testing.assert_frame_equal(
        out.read("gaps").data,
        ten_days[["A"]].where(ten_days["A"] > 4),
        check_freq=False,
    )


def test_symbol_publisher_polars_unnamed_and_missing_index(arctic: Arctic) -> None:
    times = pd.date_range("2026-01-01", periods=2, tz="utc", unit="ns")

    @symbol_publisher("out/unnamed", "out/no-index")
    def task() -> Any:
        return (
            pl.DataFrame({"__index__": times, "A": [1.0, 2.0]}),
            pl.DataFrame({"A": [1, 2]}),
        )

    task(arctic=arctic, dry_run=False)

    out = arctic.get_library("out")
    unnamed = out.read("unnamed").data
    assert unnamed.index.equals(times) and unnamed.index.name is None
    assert out.read("no-index").data.to_dict("list") == {"A": [1, 2]}


def test_symbol_publisher_polars_dry_run(arctic: Arctic) -> None:
    times = pd.date_range("2026-01-01", periods=2, tz="utc", unit="ns")

    @symbol_publisher("out/a")
    def task() -> Any:
        return pl.DataFrame({"DateTime": times, "A": [1.0, 2.0]})

    result = task(arctic=arctic, dry_run=True)
    assert result is not None
    assert result[("out/a", "A")].to_dict() == dict(zip(times, [1.0, 2.0]))


def test_symbol_publisher_publish_start_keeps_earlier_stored_rows(
    arctic: Arctic,
) -> None:
    """A warm-up read from start_date, published from publish_start only."""
    index = pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC", unit="ns")
    stored = pd.DataFrame({"A": np.arange(10.0)}, index=index)
    arctic.get_library("my-lib", create_if_missing=True).write("out", stored)

    @symbol_publisher("my-lib/out")
    def warmed_up(close: pd.DataFrame) -> pd.DataFrame:
        # The first rows of the window (the warm-up) are wrong.
        return close * 0 + 100.0

    # Stacked as Task.function does: the provider passes publish_start through.
    provided = cast(Any, symbol_provider(close="my-lib/out")(warmed_up))
    provided(
        arctic=arctic,
        dry_run=False,
        start_date=index[3],
        publish_start="2025-01-08T00:00:00+00:00",
    )

    result = arctic["my-lib"].read("out").data
    expected = stored.copy()
    expected.loc[index[7] :, "A"] = 100.0
    pd.testing.assert_frame_equal(result, expected, check_freq=False)


def test_symbol_publisher_publish_start_naive_index(arctic: Arctic) -> None:
    index = pd.date_range("2025-01-01", periods=4, freq="D", unit="ns")

    @symbol_publisher("my-lib/naive")
    def daily() -> pd.DataFrame:
        return pd.DataFrame({"A": np.arange(4.0)}, index=index)

    cast(Any, daily)(
        arctic=arctic, dry_run=False, publish_start="2025-01-03T00:00:00+00:00"
    )

    result = arctic["my-lib"].read("naive").data
    assert list(result.index) == list(index[2:])


def test_symbol_publisher_publish_start_after_all_rows_writes_nothing(
    arctic: Arctic,
) -> None:
    @symbol_publisher("my-lib/none")
    def old() -> pd.DataFrame:
        return pd.DataFrame(
            {"A": [1.0]}, index=pd.DatetimeIndex(["2025-01-01"], tz="UTC")
        )

    cast(Any, old)(arctic=arctic, dry_run=False, publish_start="2026-01-01")

    assert not arctic.get_library("my-lib", create_if_missing=True).has_symbol("none")


def test_symbol_publisher_relative_start_and_publish_start(arctic: Arctic) -> None:
    """Offsets before end_date: read 4 days for warm-up, publish the last 2."""
    index = pd.date_range("2025-01-01", periods=10, freq="D", tz="UTC", unit="ns")
    arctic.get_library("my-lib", create_if_missing=True).write(
        "rel-in", pd.DataFrame({"A": np.arange(10.0)}, index=index)
    )
    seen: list[pd.DataFrame] = []

    @symbol_publisher("my-lib/rel-out")
    def cumulative(close: pd.DataFrame) -> pd.DataFrame:
        seen.append(close)
        return close.cumsum()

    provided = cast(Any, symbol_provider(close="my-lib/rel-in")(cumulative))
    provided(
        arctic=arctic,
        dry_run=False,
        start_date="-4D",
        end_date="2025-01-10T00:00:00+00:00",
        publish_start="-2D",
    )

    assert list(seen[0].index) == list(index[5:])
    result = arctic["my-lib"].read("rel-out").data
    assert list(result.index) == list(index[7:])
    assert result["A"].tolist() == [5.0 + 6 + 7, 5.0 + 6 + 7 + 8, 5.0 + 6 + 7 + 8 + 9]


def test_resolve_date() -> None:
    from tradingo.symbols import resolve_date

    end = "2025-01-10T00:00:00+00:00"
    assert resolve_date("-800D", end) == pd.Timestamp("2022-11-02", tz="UTC")
    assert resolve_date("-7 days", end) == pd.Timestamp("2025-01-03", tz="UTC")
    assert resolve_date("2025-01-01", end) == "2025-01-01"
    assert resolve_date(None, end) is None
    with pytest.raises(ValueError, match="relative to end_date"):
        resolve_date("-1D", None)
