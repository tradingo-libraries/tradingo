"""Economic calendar history from ForexFactory's month pages.

The tradingeconomics mail feed (``tradingo.sampling.tradingeconomics``) only has
history from when the alerts were subscribed. ForexFactory's calendar has every
release of the major currencies (AUD, CAD, CHF, CNY, EUR, GBP, JPY, NZD, USD) from
January 2007, with its consensus, and :func:`backfill` copies it into ArcticDB, one
symbol per event.

Each ``/calendar?month=<mon>.<year>`` page embeds the month as JSON
(``window.calendarComponentStates[1] = {days: [...]``). An event there has a stable
id (``ebaseId``: US Non-Farm Employment Change is 66), its release time as a Unix
``dateline`` (true UTC whatever the page's time-zone setting), and the values as
display strings: ``actual``, ``forecast`` (the consensus), ``previous`` (the prior
period's first print) and ``revision`` (the prior period as revised in this
release, empty when it wasn't). The page sits behind Cloudflare, which refuses
plain HTTP clients, so it is fetched with ``curl_cffi`` (a yfinance dependency)
impersonating a browser.

Symbols are ``<library>/<currency>_<event>`` (``economic_calendar_ff/usd_cpi_y_y``),
named from an event's latest name; when two events share a name in a currency, all
but the one with the most releases get ``_<ebaseId>`` appended. One row per
release, indexed by ``dateline`` (``timestamp``, UTC), with columns:

* ``actual``, ``consensus``: float, NaN when not given.
* ``previous``: the prior period as it stood at this release (``revision`` when
  given, else ``previous``), as tradingeconomics' "from X in the previous period".
* ``previous_unrevised``: the prior period's first print (``previous``).
* ``unit``: ``"%"`` or ``""``. Magnitude suffixes are applied (``254K`` ->
  ``254000.0``, ``-0.41T`` -> ``-4.1e11``), as in the tradingeconomics symbols.
* ``impact``: ``"high"``, ``"medium"``, ``"low"`` or ``"holiday"``.
* ``time_masked``: the page shows "All Day" / "Tentative" instead of a time, so the
  timestamp is ForexFactory's placeholder, not the release time (German state CPIs
  come out through the morning and are stamped 07:29).

Only releases are kept: an event with no numeric ``actual`` (speeches, holidays,
future releases, MPC vote splits such as ``2-1-6``) has no row. Bond auctions show
``yield|bid-to-cover`` and keep the yield. Each symbol's metadata has
``ebase_id``, ``currency``, ``name`` and ``url``, and the library's ``catalog``
symbol lists every event (one row per symbol).

ForexFactory's terms don't license this data; it is for research, not
redistribution. :func:`backfill` waits ``pause`` seconds between pages.

Run it with ``python -m tradingo.backfill.forexfactory --start 2007-01`` (needs
``TP_ARCTIC_URI``); tradingo-plat's migration 0007 runs it once.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

import pandas as pd
from arcticdb import Arctic, WritePayload

from tradingo.sampling.tradingeconomics import parse_value, slug

logger = logging.getLogger(__name__)

BASE_URL = "https://www.forexfactory.com"
LIBRARY = "economic_calendar_ff"
CATALOG = "catalog"
#: First month ForexFactory has.
FIRST_MONTH = "2007-01"
VALUE_COLUMNS = ("actual", "consensus", "previous", "previous_unrevised")
COLUMNS = (*VALUE_COLUMNS, "unit", "impact", "time_masked")

_STATE = re.compile(
    r"window\.calendarComponentStates\[1\]\s*=\s*\{\s*days:\s*(\[.*?\]),\s*\n\s*\w+\s*:",
    re.S,
)
_VOTES = re.compile(r"^\d+-\d+(?:-\d+)+$")


class CalendarPageError(RuntimeError):
    """The page has no calendar in it (a bot challenge, or a changed layout)."""


class _Response(Protocol):
    status_code: int
    text: str


class _Session(Protocol):
    def get(self, url: str, *, timeout: float) -> Any: ...


def browser_session() -> _Session:
    """A ``curl_cffi`` session that passes Cloudflare's browser check."""
    from curl_cffi import requests as curl_requests

    session: _Session = curl_requests.Session(impersonate="chrome")
    return session


def month_url(month: pd.Period) -> str:
    """``2024-02`` -> ``https://www.forexfactory.com/calendar?month=feb.2024``."""
    return f"{BASE_URL}/calendar?month={month.strftime('%b').lower()}.{month.year}"


def parse_month_page(html: str) -> list[dict[str, Any]]:
    """Every event (as ForexFactory's JSON has it) on a calendar page."""
    match = _STATE.search(html)
    if match is None:
        raise CalendarPageError(
            "no calendarComponentStates in the page"
            f" ({len(html)} bytes, starts {html[:80]!r})"
        )
    days = json.loads(match[1])
    return [event for day in days for event in day.get("events", ())]


def parse_ff_value(text: str | None) -> tuple[float, str] | None:
    """A display value as ``(number, unit)``, or None when it isn't one number.

    ``"0.74|3.6"`` (auction yield|bid-to-cover) -> the yield; ``"2-1-6"`` (votes)
    -> None; otherwise :func:`tradingo.sampling.tradingeconomics.parse_value`.
    """
    text = (text or "").strip()
    if not text or _VOTES.match(text):
        return None
    return parse_value(text.split("|", 1)[0])


def _number(text: str | None) -> float:
    value = parse_ff_value(text)
    return math.nan if value is None else value[0]


def events_frame(events: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """One row per release (an event with a numeric actual), oldest first."""
    rows = []
    for event in events:
        actual = parse_ff_value(event.get("actual"))
        if actual is None:
            continue
        previous_unrevised = _number(event.get("previous"))
        revision = _number(event.get("revision"))
        previous = parse_ff_value(event.get("previous"))
        rows.append(
            {
                "event_id": int(event["id"]),
                "ebase_id": int(event["ebaseId"]),
                "currency": str(event.get("currency") or ""),
                "name": str(event.get("name") or ""),
                "url": BASE_URL + str(event.get("soloUrl") or ""),
                "timestamp": pd.Timestamp(int(event["dateline"]), unit="s", tz="UTC"),
                "actual": actual[0],
                "consensus": _number(event.get("forecast")),
                "previous": (previous_unrevised if math.isnan(revision) else revision),
                "previous_unrevised": previous_unrevised,
                # A level the actual leaves out ("0" after a cut to zero) keeps
                # the unit of the previous print.
                "unit": actual[1] or (previous[1] if previous else ""),
                "impact": str(event.get("impactName") or ""),
                "time_masked": bool(event.get("timeMasked")),
            }
        )
    columns = [
        "event_id",
        "ebase_id",
        "currency",
        "name",
        "url",
        "timestamp",
        *COLUMNS,
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame[list(VALUE_COLUMNS)] = frame[list(VALUE_COLUMNS)].astype("float64")
    frame["time_masked"] = frame["time_masked"].astype(bool)
    return (
        frame.drop_duplicates("event_id", keep="last")
        .sort_values(["timestamp", "event_id"], kind="stable")
        .reset_index(drop=True)
    )


def catalog(events: pd.DataFrame) -> pd.DataFrame:
    """One row per event (``ebase_id``): its symbol, latest name and history."""
    latest = events.groupby("ebase_id").last()
    stats = events.groupby("ebase_id")["timestamp"].agg(["min", "max", "size"])
    out = latest[["currency", "name", "url", "impact"]].join(stats)
    out = out.rename(columns={"min": "first", "max": "last", "size": "releases"})
    out["symbol"] = [slug(f"{c} {n}") for c, n in zip(out.currency, out.name)]
    # The event with the most releases keeps a shared name; ties go to the lower id.
    out = out.sort_values(["releases"], ascending=False, kind="stable")
    clash = out["symbol"].duplicated(keep="first")
    out.loc[clash, "symbol"] = [
        f"{symbol}_{ebase_id}"
        for symbol, ebase_id in zip(out.symbol[clash], out.index[clash])
    ]
    out = out.sort_values("symbol").reset_index()
    return out[
        [
            "symbol",
            "ebase_id",
            "currency",
            "name",
            "impact",
            "first",
            "last",
            "releases",
            "url",
        ]
    ]


def release_frames(
    events: pd.DataFrame, names: pd.DataFrame | None = None
) -> dict[str, tuple[pd.DataFrame, dict[str, Any]]]:
    """Symbol -> (frame, metadata), for ``events`` named by ``names`` (a catalog)."""
    names = catalog(events) if names is None else names
    out: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {}
    for row in names.to_dict("records"):
        rows = events[events.ebase_id == row["ebase_id"]]
        frame = (
            rows.set_index("timestamp")[list(COLUMNS)].sort_index(kind="stable")
            # Two releases of one event in the same second: the later id wins.
            .pipe(lambda f: f[~f.index.duplicated(keep="last")])
        )
        frame.index = pd.DatetimeIndex(frame.index, name="timestamp")
        metadata = {
            "source": "forexfactory",
            "ebase_id": int(row["ebase_id"]),
            "currency": row["currency"],
            "name": row["name"],
            "url": row["url"],
        }
        out[str(row["symbol"])] = (frame, metadata)
    return out


def fetch_month(
    session: _Session,
    month: pd.Period,
    *,
    attempts: int = 5,
    backoff: float = 10.0,
    timeout: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """The events of ``month``, retrying refusals and pages with no calendar."""
    url = month_url(month)
    for attempt in range(1, attempts + 1):
        error: str
        try:
            response: _Response = session.get(url, timeout=timeout)
            if response.status_code == 200:
                # An event two pages show (days at a month's edge) is one row:
                # events_frame drops repeated ids.
                return parse_month_page(response.text)
            error = f"HTTP {response.status_code}"
        except (CalendarPageError, OSError) as exc:  # curl_cffi's errors are OSErrors
            error = f"{type(exc).__name__}: {exc}"
        if attempt == attempts:
            raise CalendarPageError(f"{url}: {error} after {attempts} attempts")
        wait = backoff * 2 ** (attempt - 1)
        logger.warning("%s: %s; retrying in %.0fs", url, error, wait)
        sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def months(
    start: str | pd.Period, end: str | pd.Period | None = None
) -> pd.PeriodIndex:
    """Months from ``start`` to ``end`` (default: this month), inclusive."""
    last = (
        pd.Period(end, "M")
        if end is not None
        else pd.Timestamp.now(tz="UTC").tz_convert(None).to_period("M")
    )
    return pd.period_range(pd.Period(start, "M"), last, freq="M")


def fetch_events(
    periods: Iterable[pd.Period],
    session: _Session | None = None,
    pause: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """:func:`events_frame` of every release in ``periods``."""
    session = session or browser_session()
    events: list[dict[str, Any]] = []
    for i, month in enumerate(periods):
        if i:
            sleep(pause)
        found = fetch_month(session, month, sleep=sleep)
        events.extend(found)
        logger.info("forexfactory %s: %d events", month, len(found))
    return events_frame(events)


def backfill(
    arctic: Arctic,
    start: str | pd.Period = FIRST_MONTH,
    end: str | pd.Period | None = None,
    library: str = LIBRARY,
    dry_run: bool = False,
    session: _Session | None = None,
    pause: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Write every release from ``start`` to ``end`` (months) to ``library``.

    Each symbol is rewritten whole, so a run replaces what an earlier one wrote:
    run it over the full history (the default) rather than a slice, or a slice's
    symbols lose their older rows. ``catalog`` is rewritten too. Returns the
    catalog; with ``dry_run`` nothing is written.
    """
    events = fetch_events(months(start, end), session=session, pause=pause, sleep=sleep)
    names = catalog(events)
    frames = release_frames(events, names)
    logger.info(
        "forexfactory %s..%s: %d releases of %d events",
        start,
        end or "now",
        len(events),
        len(frames),
    )
    if dry_run:
        return names
    lib = arctic.get_library(library, create_if_missing=True)
    payloads = [
        WritePayload(symbol, frame, metadata=metadata)
        for symbol, (frame, metadata) in frames.items()
    ]
    payloads.append(
        WritePayload(
            CATALOG,
            names.set_index("first", drop=False).rename_axis("timestamp").sort_index(),
            metadata={"source": "forexfactory", "start": str(start), "end": str(end)},
        )
    )
    for result in lib.write_batch(payloads, prune_previous_versions=True):
        if not hasattr(result, "version"):
            raise RuntimeError(f"forexfactory write failed: {result}")
    return names


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--start", default=FIRST_MONTH, help="first month, YYYY-MM")
    parser.add_argument("--end", default=None, help="last month (default: this one)")
    parser.add_argument("--library", default=LIBRARY)
    parser.add_argument(
        "--pause", type=float, default=2.0, help="seconds between pages"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    names = backfill(
        Arctic(os.environ["TP_ARCTIC_URI"]),
        start=args.start,
        end=args.end,
        library=args.library,
        dry_run=args.dry_run,
        pause=args.pause,
    )
    print(names.to_string())


if __name__ == "__main__":  # pragma: no cover
    main()
