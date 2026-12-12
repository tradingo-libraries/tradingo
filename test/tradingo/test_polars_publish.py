"""Publishing polars frames: zero-copy conversion and pandas read-back."""

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from arcticdb import Arctic

from tradingo.symbols import (
    _published_frame,
    polars_to_pandas,
    symbol_provider,
    symbol_publisher,
)


@pytest.fixture
def arctic() -> Arctic:
    return Arctic("mem://test-polars-publish")


def _frame(start: dt.datetime, offset: float = 0.0) -> pl.DataFrame:
    times = pl.datetime_range(
        start, start + dt.timedelta(days=3), "1d", time_zone="UTC", eager=True
    )
    return pl.DataFrame(
        {
            "__index__": times,
            "f": [1.0, 2.0, 3.0, 4.0],
            "i": [1, 2, 3, 4],
            "f_null": [1.0, None, 3.0, 4.0],
            "i_null": [1, None, 3, 4],
            "ts": times,
            "s": ["a", "b", None, "d"],
        }
    ).with_columns(pl.col("f", "f_null") + offset)


def _polars_address(series: pl.Series) -> int:
    chunks = series.to_arrow()
    return int(chunks.buffers()[1].address)


def _pandas_address(series: pd.Series | pd.Index) -> int:
    array: Any = series.array
    if hasattr(array, "_pa_array"):  # pyarrow extension array
        return int(array._pa_array.chunks[0].buffers()[1].address)
    if hasattr(array, "_ndarray"):  # DatetimeArray and other NDArray-backed
        return int(array._ndarray.__array_interface__["data"][0])
    return int(np.asarray(array).__array_interface__["data"][0])


def _shares(df: pl.DataFrame, pdf: pd.DataFrame, column: str) -> bool:
    return _polars_address(df[column]) == _pandas_address(pdf[column])


# =============================================================================
# polars_to_pandas: buffer sharing
# =============================================================================


@pytest.mark.parametrize(
    ("mode", "shared"),
    [
        ("zero_copy", {"f", "i", "f_null", "i_null", "ts"}),
        ("numpy_zero_copy", {"f", "i", "ts"}),
        ("copy", set()),
    ],
)
def test_polars_to_pandas_shares_buffers(mode: Any, shared: set[str]) -> None:
    df = _frame(dt.datetime(2025, 1, 1))
    pdf = polars_to_pandas(df, mode)

    for column in ["f", "i", "f_null", "i_null", "ts"]:
        assert _shares(df, pdf, column) == (column in shared), column
    # Strings always copy: polars Utf8View has no layout pandas can share.
    assert not _shares(df, pdf, "s")


def test_polars_to_pandas_dtypes() -> None:
    df = _frame(dt.datetime(2025, 1, 1))

    copied = polars_to_pandas(df, "copy")
    numpy_shared = polars_to_pandas(df, "numpy_zero_copy")
    arrow_shared = polars_to_pandas(df, "zero_copy")

    # numpy_zero_copy is a drop-in for the copying conversion.
    pd.testing.assert_frame_equal(numpy_shared, copied)
    assert copied["i_null"].dtype == np.float64
    assert str(arrow_shared["f_null"].dtype) == "double[pyarrow]"
    assert str(arrow_shared["i_null"].dtype) == "int64[pyarrow]"
    assert arrow_shared["i_null"].isna().tolist() == [False, True, False, False]


def test_polars_to_pandas_shared_columns_never_modify_polars() -> None:
    df = _frame(dt.datetime(2025, 1, 1))
    pdf = polars_to_pandas(df, "numpy_zero_copy")
    assert not pdf["f"].to_numpy().flags.writeable

    # Element-wise in-place writes can't reach the shared buffer: pandas 3.1
    # raises (a later pandas may copy instead). Either way polars is untouched.
    try:
        pdf.loc[pdf.index[0], "f"] = 100.0
    except ValueError:
        pass
    # Replacing whole columns and copies are always fine.
    pdf["i"] = pdf["i"] * 2
    copied = pdf.copy()
    copied.loc[copied.index[0], "f"] = -1.0

    assert pdf["i"].tolist() == [2, 4, 6, 8]
    assert copied["f"].iloc[0] == -1.0
    assert df.equals(_frame(dt.datetime(2025, 1, 1)))


def test_polars_to_pandas_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="unknown"):
        polars_to_pandas(pl.DataFrame({"a": [1]}), "fast")  # type: ignore[arg-type]


def test_published_frame_shares_buffers() -> None:
    df = _frame(dt.datetime(2025, 1, 1))
    published = _published_frame(df)

    assert published.index.name is None
    assert _polars_address(df["__index__"]) == _pandas_address(published.index)
    for column in ["f", "i", "ts"]:
        assert _shares(df, published, column), column


# =============================================================================
# publish polars, read pandas
# =============================================================================


def _expected(start: str, offset: float = 0.0) -> pd.DataFrame:
    index = pd.date_range(start, periods=4, tz="UTC", unit="ns")
    return pd.DataFrame(
        {
            "f": np.array([1.0, 2.0, 3.0, 4.0]) + offset,
            "i": np.array([1, 2, 3, 4], dtype=np.int64),
            "f_null": np.array([1.0, np.nan, 3.0, 4.0]) + offset,
            "i_null": [1.0, np.nan, 3.0, 4.0],
            # ArcticDB returns tz-aware non-index columns as naive UTC (the same
            # for frames published from pandas).
            "ts": index.tz_convert(None),
            "s": pd.array(["a", "b", None, "d"], dtype="str"),
        },
        index=index,
    )


def test_publish_polars_read_pandas(arctic: Arctic) -> None:
    @symbol_publisher("out/frame")
    def task(start: dt.datetime, offset: float) -> Any:
        return _frame(start, offset)

    task(arctic=arctic, dry_run=False, start=dt.datetime(2025, 1, 1), offset=0.0)

    @symbol_provider(frame="out/frame")
    def read_frame(frame: pd.DataFrame) -> pd.DataFrame:
        return frame

    def read() -> pd.DataFrame:
        return read_frame(arctic=arctic)  # type: ignore[call-arg]

    expected = _expected("2025-01-01")
    pd.testing.assert_frame_equal(read(), expected, check_freq=False)
    pd.testing.assert_frame_equal(
        arctic.get_library("out").read("frame").data, expected, check_freq=False
    )

    # A second publish overlapping the first two days updates them and extends
    # the symbol (the publisher's update/upsert path).
    task(arctic=arctic, dry_run=False, start=dt.datetime(2025, 1, 3), offset=10.0)

    updated = pd.concat([expected.iloc[:2], _expected("2025-01-03", offset=10.0)])
    pd.testing.assert_frame_equal(read(), updated, check_freq=False)


def test_publish_polars_matches_publish_pandas(arctic: Arctic) -> None:
    df = _frame(dt.datetime(2025, 1, 1))

    @symbol_publisher("out/polars", "out/pandas")
    def task() -> Any:
        return df, df.to_pandas().set_index("__index__").rename_axis(None)

    task(arctic=arctic, dry_run=False)

    out = arctic.get_library("out")
    pd.testing.assert_frame_equal(out.read("polars").data, out.read("pandas").data)


# =============================================================================
# pandas inputs are unchanged
# =============================================================================


def test_published_frame_passes_pandas_through() -> None:
    frame = _expected("2025-01-01")
    assert _published_frame(frame) is frame


def test_publish_pandas_unchanged(arctic: Arctic) -> None:
    frame = _expected("2025-01-01")
    original = frame.copy()

    @symbol_publisher("out/pandas")
    def task() -> pd.DataFrame:
        return frame

    task(arctic=arctic, dry_run=False)

    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(
        arctic.get_library("out").read("pandas").data, original, check_freq=False
    )
