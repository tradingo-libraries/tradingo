"""Benchmark reading 15-minute bars from stored 1-minute bars.

Compares, over five years of history:

* ``native``   — read a stored 15-minute series (the baseline);
* ``raw``      — read the 1-minute series as is (no resample);
* ``pandas``   — read the 1-minute series and resample client-side;
* ``arcticdb`` — read the 1-minute series with ``?resample=15min``
  (``QueryBuilder.resample``, through ``symbol_provider``).

Usage::

    uv run python scripts/benchmark_resample.py --uri lmdb:///tmp/bench --repeat 5

The store is written on the first run and reused while the shapes match.
Reported bytes are the compressed size of each symbol on disk: what an S3
read has to move over the network.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import arcticdb as adb
import numpy as np
import pandas as pd

from tradingo.resample import Resample
from tradingo.symbols import symbol_provider

START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2026-01-01", tz="UTC")


def fx_index() -> pd.DatetimeIndex:
    """24x5 minute bars (Sun 22:00 → Fri 22:00 UTC, roughly)."""
    idx = pd.date_range(START, END, freq="1min", inclusive="left")
    return idx[idx.dayofweek < 5]


def rth_index() -> pd.DatetimeIndex:
    """US regular trading hours, 14:30–21:00 UTC on weekdays."""
    idx = fx_index()
    minutes = idx.hour * 60 + idx.minute
    return idx[(minutes >= 14 * 60 + 30) & (minutes < 21 * 60)]


def random_walk(n: int, cols: int, decimals: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal((n, cols)) * 1e-4
    return np.round(100 * np.exp(steps.cumsum(axis=0)), decimals)


def ohlcv(idx: pd.DatetimeIndex) -> pd.DataFrame:
    close = random_walk(len(idx), 1, 5, 0)[:, 0]
    rng = np.random.default_rng(1)
    spread = np.round(np.abs(rng.standard_normal(len(idx))) * 1e-3, 5)
    return pd.DataFrame(
        {
            "Open": np.round(close + spread / 2, 5),
            "High": close + spread,
            "Low": close - spread,
            "Close": close,
            "Volume": rng.integers(0, 500, len(idx)).astype(float),
        },
        index=idx,
    )


def panel(idx: pd.DatetimeIndex, cols: int, decimals: int, nan: float) -> pd.DataFrame:
    data = random_walk(len(idx), cols, decimals, 2)
    data[np.random.default_rng(3).random(data.shape) < nan] = np.nan
    return pd.DataFrame(data, index=idx, columns=[f"I{i:03d}" for i in range(cols)])


CASES: dict[str, tuple[Callable[[], pd.DataFrame], str]] = {
    # name: (1-minute frame, symbol name: its last dotted part picks the agg)
    "fx_ohlcv_24x5": (lambda: ohlcv(fx_index()), "EURUSD.bid"),
    "fx_panel_24x5_30": (lambda: panel(fx_index(), 30, 5, 0.01), "fx.mid.close"),
    "ndx_panel_rth_100": (lambda: panel(rth_index(), 100, 2, 0.02), "ndx.mid.close"),
}


def symbol_bytes(uri: str, lib: str) -> int | None:
    if not uri.startswith("lmdb://"):
        return None
    path = Path(uri.removeprefix("lmdb://").split("?")[0]) / lib
    return sum(p.stat().st_blocks * 512 for p in path.rglob("*") if p.is_file())


def ensure(ac: adb.Arctic, case: str) -> tuple[str, str, dict[str, str]]:
    """Write the 1-minute and native 15-minute symbols; return their libs."""
    make, sym = CASES[case]
    lib_1m, lib_15m = f"{case}_1min", f"{case}_15min"
    l1 = ac.get_library(lib_1m, create_if_missing=True)
    l15 = ac.get_library(lib_15m, create_if_missing=True)
    spec = Resample.parse({"resample": "15min"})
    if not (l1.has_symbol(sym) and l15.has_symbol(sym)):
        data = make()
        aggs = spec.aggregations(list(data.columns), sym)
        l1.write(sym, data)
        l15.write(sym, spec.apply_pandas(data, aggs))
    columns = [c.name for c in l1.get_description(sym).columns]
    return lib_1m, lib_15m, spec.aggregations(columns, sym)


def timed(fn: Callable[[], Any], repeat: int) -> tuple[float, Any]:
    fn()  # warm-up: page cache, library handles, version map
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def provide(ac: adb.Arctic, symbol: str, start: Any, end: Any) -> pd.DataFrame:
    @symbol_provider(data=symbol)
    def read(data: pd.DataFrame) -> pd.DataFrame:
        return data

    return read(arctic=ac, start_date=start, end_date=end)  # type: ignore


def run(
    ac: adb.Arctic, uri: str, repeat: int, cases: list[str], window: str | None
) -> pd.DataFrame:
    rows = []
    for case in cases:
        lib_1m, lib_15m, aggs = ensure(ac, case)
        sym = CASES[case][1]
        spec = Resample.parse({"resample": "15min"})
        end = END
        start = START if window is None else END - pd.Timedelta(window).as_unit("ns")

        def pandas_resample() -> pd.DataFrame:
            data = provide(ac, f"{lib_1m}/{sym}", start, end - pd.Timedelta(1, "ns"))
            return spec.apply_pandas(data, aggs)

        variants: dict[str, Callable[[], pd.DataFrame]] = {
            "native": lambda: provide(
                ac, f"{lib_15m}/{sym}", start, end - pd.Timedelta(1, "ns")
            ),
            "raw": lambda: provide(
                ac, f"{lib_1m}/{sym}", start, end - pd.Timedelta(1, "ns")
            ),
            "pandas": pandas_resample,
            "arcticdb": lambda: provide(
                ac, f"{lib_1m}/{sym}?resample=15min", start, end
            ),
        }
        results = {}
        for name, fn in variants.items():
            seconds, out = timed(fn, repeat)
            results[name] = out
            rows.append(
                {
                    "case": case,
                    "window": window or "5y",
                    "variant": name,
                    "seconds": seconds,
                    "rows_out": len(out),
                    "cols": out.shape[1],
                    "stored_bytes": symbol_bytes(
                        uri, lib_15m if name == "native" else lib_1m
                    ),
                }
            )
        # the three 15-minute answers agree
        native = results["native"]
        for name in ("pandas", "arcticdb"):
            pd.testing.assert_frame_equal(
                results[name], native, check_freq=False, check_dtype=False
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default="lmdb:///tmp/tradingo-resample-bench")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--case", action="append", choices=sorted(CASES))
    parser.add_argument(
        "--window",
        action="append",
        help="read only the last WINDOW (pd.Timedelta), e.g. 30D; default 5y",
    )
    parser.add_argument("--out", help="write the results as CSV")
    args = parser.parse_args()
    windows = args.window or [None]
    ac = adb.Arctic(args.uri)
    frames = [
        run(ac, args.uri, args.repeat, args.case or list(CASES), w) for w in windows
    ]
    result = pd.concat(frames, ignore_index=True)
    base = result[result.variant == "native"].set_index(["case", "window"])["seconds"]
    result["x_native"] = result.seconds / [
        base[(c, w)] for c, w in zip(result.case, result.window, strict=True)
    ]
    pd.set_option("display.width", 200)
    print(result.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    if args.out:
        result.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
