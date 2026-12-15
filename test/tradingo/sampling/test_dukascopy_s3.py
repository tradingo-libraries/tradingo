"""``tradingo.sampling.dukascopy_s3`` against a fake export bucket."""

from __future__ import annotations

import lzma
import struct
from collections.abc import Iterator
from pathlib import Path

import arcticdb as adb
import pandas as pd
import pytest

from tradingo.sampling import dukascopy_s3 as ds3

DAY = pd.Timestamp("2026-12-04", tz="UTC")


def candles(rows: list[tuple[int, int, int, int, int, float]]) -> bytes:
    """A candle file: (seconds into day, open, close, low, high, volume) rows."""
    return lzma.compress(
        b"".join(struct.pack(">5if", *r) for r in rows), format=lzma.FORMAT_ALONE
    )


def history(start: pd.Timestamp) -> bytes:
    ms = int(start.timestamp() * 1000)
    return struct.pack(">qqqq", 0, ms, ds3._MINUTE_MS, ms)


class FakeBucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.gets: list[str] = []

    def put_day(
        self,
        symbol: str,
        day: pd.Timestamp,
        rows: list[tuple[int, int, int, int, int, float]],
        sides: tuple[str, ...] = ds3.SIDES,
    ) -> None:
        for side in sides:
            self.objects[ds3._day_key(symbol, day, side)] = candles(rows)

    def get(self, key: str) -> bytes | None:
        self.gets.append(key)
        return self.objects.get(key)


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeBucket]:
    fake = FakeBucket()
    monkeypatch.setattr(ds3, "_get", fake.get)
    monkeypatch.setattr(ds3, "_today", lambda: DAY + pd.Timedelta("1D"))
    ds3.history_start.cache_clear()
    ds3._published.cache_clear()
    yield fake
    ds3.history_start.cache_clear()
    ds3._published.cache_clear()


def test_export_symbol() -> None:
    assert ds3.export_symbol("EUR/USD") == "EURUSD"
    assert ds3.export_symbol("USA500.IDX/USD") == "USA500IDXUSD"
    assert ds3.export_symbol("E_SandP-500") == "USA500IDXUSD"
    assert ds3.export_symbol("E_DAAX") == "DEUIDXEUR"


def test_price_scale() -> None:
    assert ds3.price_scale("EUR/USD") == 5
    assert ds3.price_scale("USD/JPY") == 3
    assert ds3.price_scale("E_SandP-500") == 3
    assert ds3.price_scale("USD/CZK") == 4
    assert ds3.price_scale("VOL.IDX/USD") == 2
    assert ds3.price_scale("SPY.US/USD") == 3
    assert ds3.price_scale("BTC/USD") == 1


def test_us_listed_export_symbol() -> None:
    assert ds3.export_symbol("SPY.US/USD") == "SPYUSUSD"


def test_day_key_month_is_zero_based() -> None:
    assert (
        ds3._day_key("EURUSD", DAY, "BID") == "EURUSD/2026/11/04/BID_candles_min_1.bi5"
    )


def test_decode_candles_scales_and_drops_untraded_minutes() -> None:
    raw = candles(
        [
            (0, 108125, 108131, 108123, 108132, 286.85),
            (60, 108131, 108131, 108131, 108131, 0.0),  # flat, untraded
            (120, 108134, 108127, 108127, 108136, 1.5),
        ]
    )
    df = ds3.decode_candles(raw, DAY, scale=5)
    assert list(df.columns) == ds3.COLUMNS
    assert df.index.name == "timestamp"
    assert list(df.index) == [DAY, DAY + pd.Timedelta("2min")]
    assert df.iloc[0].to_dict() == pytest.approx(
        {
            "Open": 1.08125,
            "High": 1.08132,
            "Low": 1.08123,
            "Close": 1.08131,
            "volume": 286.85,
        }
    )
    assert df.dtypes.unique().tolist() == ["float64"]


def test_decode_candles_rejects_times_outside_the_day() -> None:
    with pytest.raises(ValueError, match="outside the day"):
        ds3.decode_candles(candles([(86_400, 1, 1, 1, 1, 1.0)]), DAY, scale=5)


@pytest.mark.parametrize(
    "start, end, days",
    [
        # the daily run at 02:00: yesterday
        ("2026-12-04 02:00", "2026-12-05 02:00", ["2026-12-04"]),
        # a midnight-aligned backfill chunk: exactly its days
        ("2026-12-01", "2026-12-04", ["2026-12-01", "2026-12-02", "2026-12-03"]),
        # inside one day: nothing complete
        ("2026-12-05 01:00", "2026-12-05 15:00", []),
    ],
)
def test_day_window(start: str, end: str, days: list[str]) -> None:
    window = ds3.day_window(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))
    assert list(window) == [pd.Timestamp(d, tz="UTC") for d in days]


def test_day_window_requires_tz() -> None:
    with pytest.raises(ValueError, match="timezone aware"):
        ds3.day_window(pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02"))


def test_sample_instrument(bucket: FakeBucket) -> None:
    bucket.objects["USDJPY/metadata/HistoryStart.bi5"] = history(DAY)
    bucket.put_day("USDJPY", DAY, [(0, 161058, 161068, 161049, 161074, 3.0)])
    bid, ask = ds3.sample_instrument(
        "USD/JPY",
        pd.Timestamp("2026-12-04 02:00", tz="UTC"),
        pd.Timestamp("2026-12-05 02:00", tz="UTC"),
        "1MIN",
    )
    assert bid.index.tolist() == [DAY]
    assert bid["Open"].iloc[0] == pytest.approx(161.058)
    assert ask["High"].iloc[0] == pytest.approx(161.074)


def test_days_before_history_start_are_not_requested(bucket: FakeBucket) -> None:
    bucket.objects["EURUSD/metadata/HistoryStart.bi5"] = history(DAY)
    bucket.put_day("EURUSD", DAY, [(0, 1, 1, 1, 1, 1.0)])
    bid, _ = ds3.sample_instrument(
        "EUR/USD", DAY - pd.Timedelta("30D"), DAY + pd.Timedelta("1D")
    )
    assert len(bid) == 1
    assert [k for k in bucket.gets if "candles" in k] == [
        ds3._day_key("EURUSD", DAY, side) for side in ds3.SIDES
    ]


def test_instrument_without_a_file_that_day_is_empty(bucket: FakeBucket) -> None:
    """EUR/RUB stopped quoting; EURUSD has the day, so it's published."""
    bucket.objects["EURRUBX/metadata/HistoryStart.bi5"] = history(DAY)
    bucket.put_day(ds3.REFERENCE_SYMBOL, DAY, [(0, 1, 1, 1, 1, 1.0)])
    bid, ask = ds3.sample_instrument("EUR/RUBX", DAY, DAY + pd.Timedelta("1D"))
    assert bid.empty and ask.empty
    assert list(bid.columns) == ds3.COLUMNS


def test_unpublished_day_raises(bucket: FakeBucket) -> None:
    bucket.objects["GBPUSD/metadata/HistoryStart.bi5"] = history(DAY)
    with pytest.raises(ds3.DukascopyNotPublished, match="2026-12-04"):
        ds3.sample_instrument("GBP/USD", DAY, DAY + pd.Timedelta("1D"))


def test_instrument_not_in_the_export_is_empty(bucket: FakeBucket) -> None:
    bid, ask = ds3.sample_instrument("PRT.IDX/EUR", DAY, DAY + pd.Timedelta("1D"))
    assert bid.empty and ask.empty


def test_only_1min(bucket: FakeBucket) -> None:
    with pytest.raises(ValueError, match="1MIN"):
        ds3.sample_instrument("EUR/USD", DAY, DAY + pd.Timedelta("1D"), "5MIN")


def test_create_universe_reads_whole_days(tmp_path: Path) -> None:
    """The panel covers the same whole days the samplers wrote, not the window."""
    arctic = adb.Arctic(f"lmdb://{tmp_path}")
    lib = arctic.get_library("raw", create_if_missing=True)
    index = pd.date_range(
        DAY - pd.Timedelta("1D"), DAY + pd.Timedelta("2D"), freq="1h", tz="UTC"
    )
    frame = pd.DataFrame(
        {c: range(len(index)) for c in ds3.COLUMNS}, index=index, dtype="float64"
    )
    lib.write("EUR/USD.bid", frame)
    lib.write("EUR/USD.ask", frame + 1)

    bid_open, *_, mid_close = ds3.create_universe(
        arctic=arctic,
        pricelib="raw",  # type: ignore[call-arg]  # resolved by lib_provider
        instruments=pd.DataFrame(index=pd.Index(["EUR/USD"], name="Symbol")),
        start_date=pd.Timestamp("2026-12-04 02:00", tz="UTC"),
        end_date=pd.Timestamp("2026-12-05 02:00", tz="UTC"),
    )
    assert bid_open.index[0] == DAY
    assert bid_open.index[-1] == DAY + pd.Timedelta("23h")
    assert list(bid_open.columns) == ["EUR/USD"]
    assert (mid_close["EUR/USD"] == frame.loc[bid_open.index, "Close"] + 0.5).all()


def test_old_day_without_any_file_is_empty(bucket: FakeBucket) -> None:
    """Before the reference's own history (EURUSD starts 2003-05-04): no data, no error."""
    old = pd.Timestamp("2003-05-01", tz="UTC")
    bucket.objects["XAUUSD/metadata/HistoryStart.bi5"] = history(old)
    bid, ask = ds3.sample_instrument("XAU/USD", old, old + pd.Timedelta("1D"))
    assert bid.empty and ask.empty
    assert not any(ds3.REFERENCE_SYMBOL in k for k in bucket.gets)
