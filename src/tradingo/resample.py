"""Resample a symbol on read, inside ArcticDB.

A task input asks for a lower frequency with query parameters on its
symbol string, so one stored 1-minute series can serve any coarser interval::

    symbols_in:
      close: "prices_1min/ndx100.mid.close?resample=15min"
      bars: "prices_dukascopy_1min/EUR/USD.bid?resample=1h&agg=last,Volume:sum"

Parameters (all but ``resample`` are optional, and only valid with it):

``resample``
    Bucket width: ``ns``, ``us``, ``ms``, ``s``, ``min``, ``h`` or ``D``
    multiples (what ``QueryBuilder.resample`` supports), e.g. ``15min``.
``agg``
    ``first``, ``last``, ``min``, ``max``, ``sum``, ``mean`` or ``count``.
    A bare name applies to every column, ``col:how`` to one column, and they
    combine (``agg=last,Volume:sum``). Columns without one are inferred from
    the field name: the symbol's last dotted part (``….mid.close``) for a
    panel, else the column name (``Open``, ``High``…): open → first,
    high → max, low → min, close → last, volume / count / trades → sum,
    anything else → last.
``closed`` / ``label``
    ``left`` (default) or ``right``, as in pandas.
``offset``
    Shift bucket edges, e.g. ``offset=30min`` (a ``pd.Timedelta`` string).
``partial``
    ``true`` keeps buckets cut by the read window. By default the date range
    is narrowed so that only buckets lying wholly inside
    ``[start_date, end_date]`` are returned: a run whose ``end_date`` is 10:07
    returns the 09:45 bucket but not the forming 10:00 one, like a native
    15-minute series whose bars are written once complete.

Buckets follow ArcticDB semantics: edges are anchored on the epoch (plus
``offset``), buckets with no rows are omitted rather than returned as NaN
(the sampler doesn't write empty bars either), and NaNs inside a bucket are
skipped as in pandas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import arcticdb as adb
import pandas as pd

AGGREGATIONS = frozenset(("first", "last", "min", "max", "sum", "mean", "count"))

#: Default aggregation by OHLCV field name (lower case).
FIELD_AGGREGATIONS: dict[str, str] = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "count": "sum",
    "trades": "sum",
}

DEFAULT_AGGREGATION = "last"

#: Query-string keys that belong to a resample, consumed by :func:`pop_resample`.
RESAMPLE_KEYS = ("resample", "agg", "closed", "label", "offset", "partial")

_ONE_NS = pd.Timedelta(1, "ns")


class ResampleError(ValueError):
    """An invalid resample request."""


@dataclass(frozen=True)
class Resample:
    """A resample read, parsed from a symbol's query string."""

    rule: str
    agg: dict[str, str] = field(default_factory=dict)
    default_agg: str | None = None
    closed: Literal["left", "right"] = "left"
    label: Literal["left", "right"] = "left"
    offset: pd.Timedelta | None = None
    partial: bool = False

    @classmethod
    def parse(cls, params: dict[str, str]) -> Resample:
        """Build from query parameters (the ``RESAMPLE_KEYS`` subset)."""
        rule = params["resample"]
        try:
            width = _width(rule)
        except (ValueError, TypeError) as ex:
            raise ResampleError(f"resample={rule!r} is not a fixed frequency") from ex
        if width <= pd.Timedelta(0):
            raise ResampleError(f"resample={rule!r} must be positive")

        agg: dict[str, str] = {}
        default_agg: str | None = None
        for item in filter(None, params.get("agg", "").split(",")):
            column, sep, how = item.rpartition(":")
            how = how.strip().lower()
            if how not in AGGREGATIONS:
                raise ResampleError(
                    f"agg={how!r} not one of {sorted(AGGREGATIONS)} in {item!r}"
                )
            if sep:
                agg[column] = how
            else:
                default_agg = how

        closed = params.get("closed", "left")
        label = params.get("label", "left")
        for name, value in (("closed", closed), ("label", label)):
            if value not in ("left", "right"):
                raise ResampleError(f"{name}={value!r} must be 'left' or 'right'")

        offset = pd.Timedelta(params["offset"]) if params.get("offset") else None
        partial = str(params.get("partial", "false")).lower() in ("true", "1")
        return cls(
            rule=rule,
            agg=agg,
            default_agg=default_agg,
            closed=closed,  # type: ignore[arg-type]
            label=label,  # type: ignore[arg-type]
            offset=offset,
            partial=partial,
        )

    @property
    def width(self) -> pd.Timedelta:
        return _width(self.rule)

    def aggregations(self, columns: list[str], symbol: str = "") -> dict[str, str]:
        """``{column: how}`` for every column, in column order."""
        field_ = symbol.rsplit(".", 1)[-1].lower() if "." in symbol else ""
        symbol_agg = FIELD_AGGREGATIONS.get(field_)
        return {
            column: self.agg.get(column)
            or self.default_agg
            or symbol_agg
            or FIELD_AGGREGATIONS.get(str(column).lower(), DEFAULT_AGGREGATION)
            for column in columns
        }

    def query_builder(self, aggregations: dict[str, str]) -> adb.QueryBuilder:
        return (
            adb.QueryBuilder()
            .resample(
                self.rule,
                closed=self.closed,
                label=self.label,
                offset=self.offset,
            )
            .agg(dict(aggregations))
        )

    def _floor(self, ts: pd.Timestamp) -> pd.Timestamp:
        # on UTC nanoseconds, as ArcticDB buckets are: Timestamp.floor works
        # on the wall clock of tz-aware timestamps
        width = self.width.value
        shift = 0 if self.offset is None else self.offset.value
        ns = ts.value - (ts.value - shift) % width
        return pd.Timestamp(ns, tz=ts.tz)

    def _ceil(self, ts: pd.Timestamp) -> pd.Timestamp:
        floor = self._floor(ts)
        return floor if floor == ts else floor + self.width

    def date_range(
        self,
        start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        """The source range to read so only whole buckets are returned.

        Bucket edges ``b`` sit on ``epoch + offset + k * width``. A bucket is
        ``[b, b + width)`` for ``closed=left`` and ``(b, b + width]`` for
        ``closed=right``; it is returned when it lies within ``[start, end]``.
        """
        if self.partial:
            return start, end
        lo = None if start is None else self._ceil(pd.Timestamp(start))
        hi = None if end is None else self._floor(pd.Timestamp(end))
        if self.closed == "left":
            hi = None if hi is None else hi - _ONE_NS
        else:
            lo = None if lo is None else lo + _ONE_NS
        return lo, hi

    def apply_pandas(
        self,
        data: pd.DataFrame,
        aggregations: dict[str, str],
    ) -> pd.DataFrame:
        """The same resample in pandas (empty buckets dropped, as ArcticDB
        does): the reference in tests and the client-side benchmark."""
        resampler = data.resample(
            self.rule,
            closed=self.closed,
            label=self.label,
            offset=self.offset,
            origin="epoch",
        )
        out = resampler.agg(aggregations)  # type: ignore[arg-type]
        counts = resampler.size()
        return pd.DataFrame(out[counts > 0])


def _width(rule: str) -> pd.Timedelta:
    # .nanos raises ValueError for calendar offsets (month, week, business day)
    return pd.Timedelta(pd.tseries.frequencies.to_offset(rule).nanos, "ns")


def pop_resample(params: dict[str, object]) -> Resample | None:
    """Remove the resample keys from read kwargs and parse them."""
    found = {k: str(params.pop(k)) for k in RESAMPLE_KEYS if k in params}
    if not found:
        return None
    if "resample" not in found:
        raise ResampleError(f"{sorted(found)} given without resample=<rule>")
    return Resample.parse(found)
