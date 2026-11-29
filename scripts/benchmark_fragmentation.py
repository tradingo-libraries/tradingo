"""Cost of fragmentation: one day of 1-minute bars, one segment per bar.

The sampler writes every bar as it closes (``lib.update`` over the new
bars, ``overlap_bars`` re-sampled), so an uncompacted 1-minute symbol holds
about one segment per minute. This replays that write pattern for a day and
compares reads against the same day written once, and after
``defragment_symbol_data``.

Layouts:

* ``compact``     — the day in one ``write``;
* ``append``      — 1,440 one-row ``append`` calls;
* ``sampler``     — 1,440 ``update`` calls of the bar plus ``overlap`` previous
  bars, pruning old versions (what tradingo-sampler's writer does);
* ``defragmented``— ``sampler`` then ``defragment_symbol_data``.

Usage::

    uv run python scripts/benchmark_fragmentation.py --uri lmdb:///tmp/frag
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from typing import Any

import arcticdb as adb
import numpy as np
import pandas as pd

from tradingo.resample import Resample

DAY = pd.Timestamp("2026-01-05", tz="UTC")


def frame(cols: int, rows: int = 1440, seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range(DAY, periods=rows, freq="1min")
    rng = np.random.default_rng(seed)
    if cols == 5:
        close = np.round(100 * np.exp((rng.standard_normal(rows) * 1e-4).cumsum()), 5)
        return pd.DataFrame(
            {
                "Open": close,
                "High": close + 1e-3,
                "Low": close - 1e-3,
                "Close": close,
                "Volume": rng.integers(0, 500, rows).astype(float),
            },
            index=idx,
        )
    data = np.round(
        100 * np.exp((rng.standard_normal((rows, cols)) * 1e-4).cumsum(axis=0)), 2
    )
    return pd.DataFrame(data, index=idx, columns=[f"I{i:03d}" for i in range(cols)])


def write_layout(
    lib: adb.library.Library, sym: str, data: pd.DataFrame, layout: str, overlap: int
) -> float:
    """Write ``data`` in the given layout; return seconds spent writing."""
    lib.delete(sym)
    t0 = time.perf_counter()
    if layout == "compact":
        lib.write(sym, data)
    elif layout == "append":
        lib.write(sym, data.iloc[:1])
        for i in range(1, len(data)):
            lib.append(sym, data.iloc[i : i + 1], prune_previous_versions=True)
    elif layout in ("sampler", "defragmented"):
        for i in range(len(data)):
            bars = data.iloc[max(0, i - overlap) : i + 1]
            lib.update(
                sym,
                bars,
                upsert=True,
                date_range=(bars.index[0], bars.index[-1]),
                prune_previous_versions=True,
            )
        if layout == "defragmented":
            lib.defragment_symbol_data(sym, prune_previous_versions=True)
    else:
        raise ValueError(layout)
    return time.perf_counter() - t0


def segments(lib: adb.library.Library, sym: str) -> int:
    return len(lib._nvs.read_index(sym))  # noqa: SLF001


def timed(fn: Callable[[], Any], repeat: int) -> float:
    fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run(uri: str, repeat: int, overlap: int, shapes: list[int]) -> pd.DataFrame:
    ac = adb.Arctic(uri)
    lib = ac.get_library("fragmentation", create_if_missing=True)
    spec = Resample.parse({"resample": "15min"})
    rows = []
    for cols in shapes:
        data = frame(cols)
        sym = "bars" if cols == 5 else "panel.mid.close"
        aggs = spec.aggregations(list(data.columns), sym)
        query = spec.query_builder(aggs)
        day = (DAY, DAY + pd.Timedelta(days=1) - pd.Timedelta(1, "ns"))
        last_hour = (day[1] - pd.Timedelta(hours=1), day[1])
        for layout in ("compact", "append", "sampler", "defragmented"):
            write_s = write_layout(lib, sym, data, layout, overlap)
            stored = lib.read(sym).data
            pd.testing.assert_frame_equal(stored, data, check_freq=False)
            reads: dict[str, Callable[[], Any]] = {
                "day": lambda: lib.read(sym, date_range=day).data,
                "day_resample_15min": lambda: lib.read(
                    sym, date_range=day, query_builder=query
                ).data,
                "last_hour": lambda: lib.read(sym, date_range=last_hour).data,
            }
            row: dict[str, Any] = {
                "cols": cols,
                "layout": layout,
                "segments": segments(lib, sym),
                "write_s": write_s,
            }
            for name, fn in reads.items():
                row[f"{name}_ms"] = timed(fn, repeat) * 1e3
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default="lmdb:///tmp/tradingo-fragmentation-bench")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--overlap", type=int, default=1, help="sampler overlap_bars")
    parser.add_argument("--cols", type=int, action="append", help="5 = OHLCV bars")
    parser.add_argument("--out")
    args = parser.parse_args()
    result = run(args.uri, args.repeat, args.overlap, args.cols or [5, 100])
    pd.set_option("display.width", 200)
    print(result.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    if args.out:
        result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
