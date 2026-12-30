"""One series per economic release, merged from ForexFactory and tradingeconomics.

ForexFactory (``economic_calendar_ff``, tradingo.backfill.forexfactory) has the
history, from 2007, but is a one-off backfill. tradingeconomics
(``economic_releases`` from TE's alerts, ``economic_calendar`` from its daily
digests, tradingo.sampling.tradingeconomics) is the live feed, from when the alerts
were subscribed. :func:`merge_series` joins the two for one release and
:func:`assess` measures what changes at the join; :func:`merge_economic_series`
does both for a mapping of series, as a task publishing
``economic_series/<name>`` and ``economic_series/jumps``.

Merge rule: ForexFactory's rows up to its last release, then tradingeconomics'.
A tradingeconomics row is the same release as a row already in the series when it
is stamped up to ``match_before`` after it or ``match_after`` before it (TE's
alerts come a minute or so after the release, its digests up to ~18 hours after),
and is dropped: so ForexFactory wins where both have a release, and among
tradingeconomics sources the first listed wins (list alerts before digests). A
tradingeconomics row with no match is kept, after ForexFactory's end or as a
release ForexFactory lacks.

Columns: ``actual``, ``consensus``, ``previous`` (the prior period as it stood at
the release, i.e. revised), ``unit``, ``source`` (``"forexfactory"`` or
``"tradingeconomics"``) and ``time_kind``: ``"release"`` (the release time, or an
alert sent within minutes of it), ``"placeholder"`` (ForexFactory's "All Day" /
"Tentative" stamps) or ``"received"`` (a digest's arrival, hours late).

Options per series (the mapping's values):

The mapping can come from a CSV (``include: file://….csv`` with ``index_col``): a
list is then a string of names separated by spaces, and a blank cell the default.

* ``forexfactory``: ForexFactory symbols, oldest first, chained when ForexFactory
  renamed the event (CHF ``libor_rate`` to 2019, then ``snb_policy_rate``). A
  link's first row with no previous takes the last actual of the link before.
* ``tradingeconomics``: ``<library>/<symbol>`` paths, in priority order. One that
  doesn't exist yet (TE hasn't sent that release) is skipped.
* ``scale`` (default 1): multiplies ForexFactory's values into tradingeconomics'
  units, with ``unit`` replacing ForexFactory's (natural gas storage:
  ForexFactory's ``-23B`` is -2.3e10, TE's ``-23Bcf`` is -23, so ``scale: 1.0e-9``,
  ``unit: Bcf``).
* ``previous``: ``"source"`` (default) or ``"prior_actual"``. For "final" releases
  ForexFactory's previous is the same period's flash / prelim, tradingeconomics'
  the prior period's final; ``prior_actual`` makes ForexFactory's rows match.

:func:`assess` reports, per series: the rows from each source and where the series
switches source (``splice``); on the releases both have (``overlap``), how many
actuals differ (``actual_mismatch``), the ratio of their values before ``scale``
(``raw_scale``: a unit jump unless it is ``scale``), the consensus difference (the
two survey different economists) and the median delay of tradingeconomics' stamp
(``lag_minutes``); the consensus coverage of each source; how often each source's
previous is the prior release's actual; and the first tradingeconomics actual
after the splice against ForexFactory's last, in robust standard deviations of
ForexFactory's release-to-release changes (``splice_step_z``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from arcticdb import Arctic

logger = logging.getLogger(__name__)

FOREXFACTORY = "forexfactory"
TRADINGECONOMICS = "tradingeconomics"
FF_LIBRARY = "economic_calendar_ff"
#: tradingeconomics libraries stamped when the message arrived, not at the release.
RECEIVED_LIBRARIES = ("economic_calendar",)
COLUMNS = ("actual", "consensus", "previous", "unit", "source", "time_kind")
VALUES = ("actual", "consensus", "previous")
MATCH_BEFORE = pd.Timedelta("24h")
MATCH_AFTER = pd.Timedelta("15min")
#: Relative difference within which two actuals are the same value (FF rounds EIA
#: stocks to 0.1M: 2.362M is 2.4M).
RTOL = 0.03
ATOL = 1e-9


def _empty() -> pd.DataFrame:
    frame = pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in VALUES}
        | {c: pd.Series(dtype="str") for c in ("unit", "source", "time_kind")},
        index=pd.DatetimeIndex([], tz="UTC", name="timestamp"),
    )
    return frame[list(COLUMNS)]


def _utc(frame: pd.DataFrame) -> pd.DataFrame:
    index = pd.DatetimeIndex(frame.index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    return frame.set_axis(index.rename("timestamp"))


def forexfactory_rows(
    frames: Sequence[pd.DataFrame],
    scale: float = 1.0,
    unit: str | None = None,
    previous: str = "source",
) -> pd.DataFrame:
    """ForexFactory symbols (``economic_calendar_ff`` frames) as merged rows."""
    if previous not in ("source", "prior_actual"):
        raise ValueError(
            f"previous must be 'source' or 'prior_actual', not {previous!r}"
        )
    if not frames:
        return _empty()
    # Each link of a chain is marked, so its first row can take the previous
    # link's last actual when it has no previous (FF's first SNB policy rate).
    ff = pd.concat([_utc(f).assign(_link=i) for i, f in enumerate(frames)]).sort_index(
        kind="stable"
    )
    ff = ff[~ff.index.duplicated(keep="last")]
    out = pd.DataFrame(index=ff.index)
    for column in VALUES:
        out[column] = ff[column].astype("float64") * scale
    prior = out["actual"].shift()
    if previous == "prior_actual":
        out["previous"] = prior
    else:
        link_start = ff["_link"].ne(ff["_link"].shift()) & ff["_link"].gt(
            ff["_link"].min()
        )
        out["previous"] = out["previous"].where(
            ~(link_start & out.previous.isna()), prior
        )
    out["unit"] = ff["unit"].astype("str") if unit is None else unit
    out["source"] = FOREXFACTORY
    masked = ff["time_masked"].astype(bool) if "time_masked" in ff else False
    out["time_kind"] = np.where(masked, "placeholder", "release")
    return out[list(COLUMNS)]


def tradingeconomics_rows(frame: pd.DataFrame, received: bool = False) -> pd.DataFrame:
    """A tradingeconomics symbol (``economic_releases`` / ``economic_calendar``)."""
    te = _utc(frame).sort_index(kind="stable")
    out = pd.DataFrame(index=te.index)
    for column in VALUES:
        out[column] = te[column].astype("float64")
    out["unit"] = te["unit"].astype("str")
    out["source"] = TRADINGECONOMICS
    out["time_kind"] = "received" if received else "release"
    return out[list(COLUMNS)]


def match(
    rows: pd.DataFrame,
    series: pd.DataFrame,
    before: pd.Timedelta = MATCH_BEFORE,
    after: pd.Timedelta = MATCH_AFTER,
) -> pd.Series:
    """For each row, the timestamp of its release in ``series`` (NaT if none).

    A row stamped ``ts`` is the release in ``series`` stamped in
    ``[ts - before, ts + after]``; the latest one when there are several.
    """
    found = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]")
    if series.empty or rows.empty:
        return found
    stamps = series.index.sort_values()
    for ts in rows.index:
        lo = stamps.searchsorted(ts - before, side="left")
        hi = stamps.searchsorted(ts + after, side="right")
        if hi > lo:
            found.loc[ts] = stamps[hi - 1]
    return found


def merge_series(
    forexfactory: pd.DataFrame,
    tradingeconomics: Sequence[pd.DataFrame],
    before: pd.Timedelta = MATCH_BEFORE,
    after: pd.Timedelta = MATCH_AFTER,
) -> pd.DataFrame:
    """ForexFactory's rows, then the tradingeconomics rows no earlier row has.

    ``forexfactory`` is :func:`forexfactory_rows`; ``tradingeconomics`` are
    :func:`tradingeconomics_rows`, highest priority first.
    """
    merged = forexfactory
    for te in tradingeconomics:
        te = te[~te.index.duplicated(keep="last")]
        new = te[match(te, merged, before, after).isna()]
        if not new.empty:
            merged = pd.concat([merged, new]).sort_index(kind="stable")
    if merged.empty:
        return _empty()
    return merged[~merged.index.duplicated(keep="first")][list(COLUMNS)]


def _same(a: pd.Series, b: pd.Series) -> pd.Series:
    return pd.Series(np.isclose(a, b, rtol=RTOL, atol=ATOL), index=a.index) & a.notna()


def _share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else math.nan


def assess(
    merged: pd.DataFrame,
    forexfactory: pd.DataFrame,
    tradingeconomics: Sequence[pd.DataFrame],
    scale: float = 1.0,
    before: pd.Timedelta = MATCH_BEFORE,
    after: pd.Timedelta = MATCH_AFTER,
) -> dict[str, Any]:
    """Jump metrics for one merged series (see the module docstring)."""
    # One row per tradingeconomics release, the highest priority source's.
    te = merge_series(_empty(), tradingeconomics, before, after)
    ff_last = forexfactory.index.max() if len(forexfactory) else pd.NaT
    te_rows = merged[merged.source == TRADINGECONOMICS]
    after_ff = te_rows if pd.isna(ff_last) else te_rows[te_rows.index > ff_last]
    splice = after_ff.index.min() if len(after_ff) else pd.NaT

    # Releases both sources have: each TE row against its ForexFactory row.
    found = match(te, forexfactory, before, after).dropna()
    both = te.loc[found.index]
    ff_stamps = pd.DatetimeIndex(found)
    ff_of = forexfactory[~forexfactory.index.duplicated()].reindex(ff_stamps)
    ff_of.index = both.index
    raw_ratio = (both.actual / (ff_of.actual / scale)).replace(
        [np.inf, -np.inf], np.nan
    )
    consensus_diff = (both.consensus - ff_of.consensus).dropna()
    lag = (
        pd.TimedeltaIndex(pd.DatetimeIndex(both.index) - ff_stamps).total_seconds() / 60
    )

    def previous_is_prior(frame: pd.DataFrame) -> float:
        frame = frame[~frame.index.duplicated()]
        prior = frame.actual.shift()
        ok = frame.previous.notna() & prior.notna()
        return _share(_same(frame.previous[ok], prior[ok]))

    ff_changes = forexfactory.actual.diff().dropna()
    mad = float((ff_changes - ff_changes.median()).abs().median()) * 1.4826
    if pd.notna(splice) and len(forexfactory) and mad > 0:
        step = float(after_ff.actual.iloc[0] - forexfactory.actual.iloc[-1])
        splice_step_z = step / mad
    else:
        splice_step_z = math.nan

    return {
        "rows": len(merged),
        "forexfactory_rows": int((merged.source == FOREXFACTORY).sum()),
        "tradingeconomics_rows": len(te_rows),
        "forexfactory_first": (
            forexfactory.index.min() if len(forexfactory) else pd.NaT
        ),
        "forexfactory_last": ff_last,
        "tradingeconomics_first": te.index.min() if len(te) else pd.NaT,
        "splice": splice,
        "gap_fills": len(te_rows) - len(after_ff),
        "overlap": len(both),
        "actual_mismatch": int((~_same(both.actual, ff_of.actual)).sum()),
        "raw_scale": (
            float(10 ** round(math.log10(abs(raw_ratio.median()))))
            if raw_ratio.notna().any() and raw_ratio.median() != 0
            else math.nan
        ),
        "consensus_diff_mean": (
            float(consensus_diff.mean()) if len(consensus_diff) else math.nan
        ),
        "consensus_diff_max": (
            float(consensus_diff.abs().max()) if len(consensus_diff) else math.nan
        ),
        "consensus_forexfactory": _share(forexfactory.consensus.notna()),
        "consensus_tradingeconomics": _share(te.consensus.notna()),
        "lag_minutes": float(np.median(lag)) if len(lag) else math.nan,
        "previous_prior_forexfactory": previous_is_prior(
            merged[merged.source == FOREXFACTORY]
        ),
        "previous_prior_tradingeconomics": previous_is_prior(te),
        "splice_step_z": splice_step_z,
    }


def warnings_for(name: str, report: Mapping[str, Any], scale: float = 1.0) -> list[str]:
    """What in ``report`` breaks the series at the join."""
    out = []
    if report["actual_mismatch"]:
        out.append(f"{report['actual_mismatch']} overlapping actuals differ")
    raw = report["raw_scale"]
    if not math.isnan(raw) and not math.isclose(raw, scale, rel_tol=0.01):
        out.append(f"tradingeconomics is {raw:g}x ForexFactory, scale is {scale:g}")
    if report["consensus_tradingeconomics"] < 0.5 * report["consensus_forexfactory"]:
        out.append(
            "consensus coverage drops from"
            f" {report['consensus_forexfactory']:.0%} to"
            f" {report['consensus_tradingeconomics']:.0%}"
        )
    if report["lag_minutes"] > 60:
        out.append(f"tradingeconomics stamps are {report['lag_minutes']:.0f}min late")
    ff_prior = report["previous_prior_forexfactory"]
    te_prior = report["previous_prior_tradingeconomics"]
    if (
        not (math.isnan(ff_prior) or math.isnan(te_prior))
        and abs(ff_prior - te_prior) > 0.5
    ):
        out.append(
            f"previous is the prior actual in {ff_prior:.0%} of ForexFactory's rows"
            f" but {te_prior:.0%} of tradingeconomics'"
        )
    if abs(report["splice_step_z"]) > 4:
        out.append(f"step at the splice of {report['splice_step_z']:.1f} robust sd")
    for warning in out:
        logger.warning("economic series %s: %s", name, warning)
    return out


def _names(value: str | Iterable[str] | None) -> list[str]:
    """A list of names, or a string of them separated by spaces (a CSV cell)."""
    if value is None:
        return []
    return value.split() if isinstance(value, str) else list(value)


def _read(
    arctic: Arctic, path: str, default_library: str, level: int = logging.WARNING
) -> pd.DataFrame | None:
    library, _, symbol = path.rpartition("/")
    library = library or default_library
    lib = arctic.get_library(library)
    if not lib.has_symbol(symbol):
        logger.log(level, "economic series: %s/%s does not exist", library, symbol)
        return None
    data: pd.DataFrame = lib.read(symbol).data
    return data


def merge_economic_series(
    arctic: Arctic,
    series: Mapping[str, Mapping[str, Any]],
    ff_library: str = FF_LIBRARY,
    received_libraries: Iterable[str] = RECEIVED_LIBRARIES,
    as_of: pd.Timestamp | str | None = None,
) -> list[tuple[pd.DataFrame, tuple[str]]]:
    """Task: merge each series in ``series`` (name -> options, see the module doc).

    Returns ``(frame, (name,))`` pairs for ``symbol_publisher``'s ``template``
    mode (``template: economic_series/{0}``): one per series, then ``jumps``, the
    :func:`assess` report, one row per series stamped ``as_of`` (default: now), so
    the symbol keeps every run's report.
    """
    received = set(received_libraries)
    stamp = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now("UTC")
    stamp = (
        stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    )
    out: list[tuple[pd.DataFrame, tuple[str]]] = []
    reports = []
    for name, options in series.items():
        scale = float(options.get("scale", 1.0))
        ff_frames = [
            f
            for f in (
                _read(arctic, s, ff_library)
                for s in _names(options.get("forexfactory"))
            )
            if f is not None
        ]
        ff = forexfactory_rows(
            ff_frames,
            scale=scale,
            unit=options.get("unit"),
            previous=options.get("previous", "source"),
        )
        te = []
        for path in _names(options.get("tradingeconomics")):
            # TE creates a symbol at its first alert / digest: not there yet is normal.
            frame = _read(arctic, path, "", level=logging.DEBUG)
            if frame is not None and not frame.empty:
                te.append(
                    tradingeconomics_rows(
                        frame, received=path.split("/")[0] in received
                    )
                )
        merged = merge_series(ff, te)
        if merged.empty:
            logger.warning("economic series %s: no rows", name)
            continue
        report = assess(merged, ff, te, scale=scale)
        report["warnings"] = "; ".join(warnings_for(name, report, scale))
        reports.append({"series": name, **report})
        logger.info(
            "economic series %s: %d rows (%d ForexFactory, %d tradingeconomics)",
            name,
            report["rows"],
            report["forexfactory_rows"],
            report["tradingeconomics_rows"],
        )
        out.append((merged, (name,)))
    if reports:
        jumps = pd.DataFrame(
            reports, index=pd.DatetimeIndex([stamp] * len(reports), name="as_of")
        )
        out.append((jumps, ("jumps",)))
    return out
