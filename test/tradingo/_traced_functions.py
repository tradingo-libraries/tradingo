"""Task functions for test_telemetry: in their own module so their calls count as ours."""

from collections.abc import Iterator

import pandas as pd
from arcticdb import Arctic


def _inner(values: pd.DataFrame) -> pd.DataFrame:
    return values * 2


def _helper(values: pd.DataFrame, factor: int) -> pd.DataFrame:
    return _inner(values) * factor


def _fail(message: str) -> None:
    raise KeyError(message)


def scale(prices: pd.DataFrame, factor: int = 2, **extra: object) -> pd.DataFrame:
    try:
        _fail("handled")
    except KeyError:
        pass
    _ = [_ for _ in range(3)]
    return _helper(prices.abs(), factor)


def explode() -> None:
    _fail("boom")


def batches(count: int) -> Iterator[pd.DataFrame]:
    for day in range(count):
        frame = pd.DataFrame(
            1, index=pd.date_range("2025-01-01", periods=1), columns=["A"]
        )
        yield _inner(frame.shift(day, freq="D"))


def many(count: int) -> None:
    for _ in range(count):
        _noop()


def _noop() -> None:
    pass


def connect(arctic: Arctic, api_key: str, uri: str, options: dict[str, str]) -> None:
    pass
