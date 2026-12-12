"""Economic releases from tradingeconomics.com alert emails.

tradingo-mail sends each matching message to tradingo-worker (``celery_task``
action) as the ``mail`` keyword: a dict with at least ``subject``, ``text`` (the
plain-text body, HTML stripped) and ``date``. :func:`releases_from_mail` parses
the release out of it and returns ``(frame, (name,))`` pairs for
``symbol_publisher``'s ``template`` mode, so each release is written to its own
symbol, created the first time it is seen::

    action:
      type: celery_task
      function: tradingo.sampling.tradingeconomics.releases_from_mail
      publish_args:
        template: "economic_releases/{0}"

A TE alert (from alerts@tradingeconomics.com) looks like::

    Subject: Euro Area Inflation Rate YoY Flash decreased to 3.7%

    Euro Area Inflation Rate YoY Flash was reported at 3.7% in Nov from 4.0% in
    the previous period. It was expected at 3.9%.

The name is the subject up to its movement verb ("decreased to", "rose to",
"remained unchanged at", ...), slugged to ``[a-z0-9_]``:
``euro_area_inflation_rate_yoy_flash``. One row per alert, indexed by the
message's Date (UTC; TE sends it as the value is published), with float columns
``actual``, ``consensus`` and ``previous`` (NaN when the alert doesn't give one,
e.g. no "It was expected at"; "in line with expectations" sets the consensus to
the actual, and an "unchanged at" subject sets the previous to it) and strings ``unit`` (``"%"`` or ``""``) and
``period`` (the reference period, ``"Nov"``). Magnitude suffixes are applied
(``254K`` -> ``254000.0``). The publisher updates the row's timestamp with
upsert, so a message processed twice writes the same row.

``patterns`` (column -> regex with a ``value`` group), ``period_pattern`` (a
``period`` group) and ``name_pattern`` (a ``name`` group, searched in the
subject) are parameters, so the rule in tradingo-plat
``config/tradingo/mail.yaml`` can follow a change in TE's wording without a
release. Keep the columns fixed: the symbols have a static schema.

"<Country> Economic Calendar" digests (a table of the day's releases: Event,
Actual, Previous) go through :func:`calendar_from_mail` instead, one symbol per
row named ``<country>_<event>``, published under a separate template
(``economic_calendar/{0}``): a digest arrives hours after the release, so its
rows would duplicate alerts' rows at a different timestamp. "Markets Update"
digests and "to be released in approximately 5 minutes" previews carry no
release; the plat rules don't send them here.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

COLUMNS = ("actual", "consensus", "previous")

_VALUE = r"(?P<value>[-+−]?[$€£¥]?\d[\d,]*(?:\.\d+)?\s*(?:%|[KMBT]\b)?)"

# Column -> regex whose `value` group is the number (case-insensitive).
DEFAULT_PATTERNS: dict[str, str] = {
    "actual": rf"\bwas reported at\s+{_VALUE}",
    "consensus": rf"\bwas expected at\s+{_VALUE}",
    "previous": rf"\bfrom\s+{_VALUE}\s+in the previous period",
}
DEFAULT_PERIOD_PATTERN = (
    r"\bwas reported at\s+\S+\s+in\s+(?P<period>.+?)"
    r"(?:\s+from\b|\s+It\s+was\b|\.(?:\s|$))"
)
# "It was in line with expectations": the consensus equals the actual.
DEFAULT_IN_LINE_PATTERN = r"\bin line with (?:market\s+)?expectations\b"
# Subject verb meaning the previous value equals the actual ("unchanged at 2.4%");
# those alerts leave out "from X in the previous period".
DEFAULT_UNCHANGED_PATTERN = r"\b(?:unchanged|steady|flat)\b"
# Greedy name, then the last movement verb followed by to/at and a number
# ("remained" is never the end of the name: "remained unchanged at").
DEFAULT_NAME_PATTERN = (
    r"^(?:(?:re|fwd?)\s*:\s*)*(?P<name>.+)(?<!\sremained)\s+"
    r"(?:increased|decreased|rose|fell|remained(?:\s+unchanged)?|unchanged|was|stood|eased"
    r"|edged\s+(?:up|down)|jumped|dropped|declined|grew|contracted|expanded"
    r"|surged|slowed|accelerated|came\s+in|unexpectedly\s+\w+)"
    r"\s+(?:to|at)\s+[-+−]?[$€£¥]?\d"
)

_NUMBER = re.compile(
    r"(?P<sign>[-+−])?\s*[$€£¥]?\s*(?P<num>\d[\d,]*(?:\.\d+)?|\.\d+)"
    r"\s*(?P<suffix>%|[kmbt](?![a-z]))?",
    re.I,
)
_MULTIPLIER = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}


class ReleaseParseError(ValueError):
    """The message has no release in a recognised format."""


def slug(name: str) -> str:
    """A symbol-safe name: lower case, runs of other characters -> ``_``."""
    out = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not out:
        raise ReleaseParseError(f"no name in {name!r}")
    return out


def parse_value(text: str) -> tuple[float, str] | None:
    """``"254K"`` -> ``(254000.0, "")``, ``"-0.3%"`` -> ``(-0.3, "%")``."""
    match = _NUMBER.search(text)
    if match is None:
        return None
    value = float(match["num"].replace(",", ""))
    if match["sign"] in ("-", "−"):
        value = -value
    suffix = (match["suffix"] or "").lower()
    if suffix == "%":
        return value, "%"
    return value * _MULTIPLIER.get(suffix, 1.0), ""


def release_name(subject: str, name_pattern: str | None = None) -> str:
    pattern = name_pattern or DEFAULT_NAME_PATTERN
    match = re.search(pattern, subject.strip(), re.I)
    if match is None or not match.groupdict().get("name"):
        raise ReleaseParseError(
            f"subject {subject!r} does not match name_pattern {pattern!r}"
        )
    return slug(match["name"])


def parse_values(
    text: str, patterns: Mapping[str, str] | None = None
) -> dict[str, tuple[float, str]]:
    """Column -> (value, unit) for each pattern that matches ``text``."""
    text = " ".join(text.split())  # sentences may be wrapped across lines
    found: dict[str, tuple[float, str]] = {}
    for column, regex in (patterns or DEFAULT_PATTERNS).items():
        match = re.search(regex, text, re.I)
        if match is None:
            continue
        if (value := parse_value(match["value"])) is not None:
            found[column] = value
    return found


def parse_period(text: str, period_pattern: str | None = None) -> str:
    text = " ".join(text.split())
    match = re.search(period_pattern or DEFAULT_PERIOD_PATTERN, text, re.I)
    return match["period"].strip() if match else ""


def parse_release(
    mail: Mapping[str, Any],
    patterns: Mapping[str, str] | None = None,
    name_pattern: str | None = None,
    period_pattern: str | None = None,
    in_line_pattern: str | None = None,
    unchanged_pattern: str | None = None,
) -> tuple[str, pd.DataFrame]:
    """(name, one-row frame) for the release in a tradingo-mail message dict.

    A missing consensus is the actual when the body says the release was in line
    with expectations (``in_line_pattern``); a missing previous is the actual when
    the subject says it was unchanged (``unchanged_pattern``).
    """
    subject = str(mail.get("subject") or "")
    name = release_name(subject, name_pattern)
    text = str(mail.get("text") or "")
    values = parse_values(text, patterns)
    if "actual" in values:
        flat = " ".join(text.split())
        in_line = in_line_pattern or DEFAULT_IN_LINE_PATTERN
        if "consensus" not in values and re.search(in_line, flat, re.I):
            values["consensus"] = values["actual"]
        unchanged = unchanged_pattern or DEFAULT_UNCHANGED_PATTERN
        if "previous" not in values and re.search(unchanged, subject, re.I):
            values["previous"] = values["actual"]
    if "actual" not in values:
        raise ReleaseParseError(
            f"no actual value in message {mail.get('message_id')!r}"
            f" (subject {mail.get('subject')!r})"
        )
    if not mail.get("date"):
        raise ReleaseParseError(f"message {mail.get('message_id')!r} has no date")
    stamp = pd.Timestamp(mail["date"])
    stamp = (
        stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    )

    row: dict[str, Any] = {
        column: values[column][0] if column in values else math.nan
        for column in COLUMNS
    }
    row["unit"] = values["actual"][1]
    row["period"] = parse_period(text, period_pattern)
    frame = pd.DataFrame([row], index=pd.DatetimeIndex([stamp], name="timestamp"))
    frame[list(COLUMNS)] = frame[list(COLUMNS)].astype("float64")
    return name, frame


def releases_from_mail(
    mail: Mapping[str, Any],
    patterns: Mapping[str, str] | None = None,
    name_pattern: str | None = None,
    period_pattern: str | None = None,
    in_line_pattern: str | None = None,
    unchanged_pattern: str | None = None,
) -> list[tuple[pd.DataFrame, tuple[str]]]:
    """tradingo-mail ``celery_task`` entry point; see the module docstring.

    Raises :class:`ReleaseParseError` (the worker task fails and logs it) for a
    message with no recognisable release, rather than writing nothing silently.
    """
    name, frame = parse_release(
        mail, patterns, name_pattern, period_pattern, in_line_pattern, unchanged_pattern
    )
    logger.info("tradingeconomics release %s: %s", name, frame.iloc[0].to_dict())
    return [(frame, (name,))]


# --- Economic calendar digests ---------------------------------------------------
#
# TE also sends "<Country> Economic Calendar" digests: a table of the day's
# releases with columns Event, Actual, Previous (no consensus). tradingo-mail
# flattens the HTML, so the body arrives as one run of tokens:
#
#     United States Economic Calendar Event Actual Previous 30-Year Mortgage Rate
#     7.23% 7.21% Initial Jobless Claims 193K 181K More Download the Trading ...
#
# A row is an event name followed by two value tokens; the last two value tokens
# of a run are the actual and previous (an event name may end in one, "2nd").

DEFAULT_CALENDAR_SUBJECT_PATTERN = r"^(?P<country>.+?)\s+Economic Calendar\s*$"
DEFAULT_CALENDAR_HEADER_PATTERN = r"\bEvent\s+Actual\s+Previous\b"
DEFAULT_CALENDAR_FOOTER_PATTERN = (
    r"\s(?:More\s+)?Download (?:the )?Trading Economics app\b|\sTo unsubscribe\b"
)
# "7.23%", "193K", "-23Bcf", "¥-260.8B" (TE puts the sign after the currency).
_TOKEN_VALUE = re.compile(
    r"^[-+−]?[$€£¥]?[-+−]?\d[\d,]*(?:\.\d+)?(?:%|[A-Za-z]{1,4})?$"
)
_UNIT_SUFFIX = re.compile(r"\d([A-Za-z]{2,4})$")


def _calendar_value(token: str) -> tuple[float, str] | None:
    """Like :func:`parse_value`, but keeps a unit such as ``Bcf`` (``-23Bcf``)."""
    unit = _UNIT_SUFFIX.search(token)
    if unit is None:
        return parse_value(token)
    parsed = parse_value(token[: unit.start(1)])
    return None if parsed is None else (parsed[0], unit[1])


def parse_calendar_rows(
    text: str,
    header_pattern: str | None = None,
    footer_pattern: str | None = None,
) -> list[tuple[str, tuple[float, str], tuple[float, str]]]:
    """(event, actual, previous) for each row of a flattened calendar digest."""
    text = " ".join(text.split())
    header = re.search(header_pattern or DEFAULT_CALENDAR_HEADER_PATTERN, text, re.I)
    if header is None:
        raise ReleaseParseError("no 'Event Actual Previous' table in the digest")
    body = text[header.end() :]
    footer = re.search(footer_pattern or DEFAULT_CALENDAR_FOOTER_PATTERN, body, re.I)
    if footer is not None:
        body = body[: footer.start()]
    body = re.sub(r"\s+More\s*$", "", body)
    # TE sometimes spaces a currency sign from its number ("$ 2.911T"); a lone "$"
    # would end the run of values and merge the row into the next one.
    body = re.sub(r"([$€£¥])\s+(?=[-+−]?\d)", r"\1", body)

    tokens = body.split()
    rows: list[tuple[str, tuple[float, str], tuple[float, str]]] = []
    name: list[str] = []
    i = 0
    while i < len(tokens):
        # A row ends at the last two of a run of value tokens.
        if _TOKEN_VALUE.match(tokens[i]) and name:
            j = i
            while j < len(tokens) and _TOKEN_VALUE.match(tokens[j]):
                j += 1
            if j - i >= 2:
                name += tokens[i : j - 2]
                actual = _calendar_value(tokens[j - 2])
                previous = _calendar_value(tokens[j - 1])
                if actual is None or previous is None:  # pragma: no cover
                    raise ReleaseParseError(f"bad values in row {name!r}")
                rows.append((" ".join(name), actual, previous))
                name, i = [], j
                continue
            name += tokens[i:j]
            i = j
            continue
        name.append(tokens[i])
        i += 1
    if name:
        raise ReleaseParseError(f"digest row without two values: {' '.join(name)!r}")
    if not rows:
        raise ReleaseParseError("calendar digest has no rows")
    return rows


def parse_calendar(
    mail: Mapping[str, Any],
    subject_pattern: str | None = None,
    header_pattern: str | None = None,
    footer_pattern: str | None = None,
) -> list[tuple[str, pd.DataFrame]]:
    """(name, one-row frame) per row of a "<Country> Economic Calendar" digest.

    The name is ``slug("<country> <event>")`` and the frame has the same columns
    as :func:`parse_release` (``consensus`` NaN, ``period`` empty: the digest has
    neither), indexed by the message's Date.
    """
    subject = str(mail.get("subject") or "").strip()
    match = re.search(
        subject_pattern or DEFAULT_CALENDAR_SUBJECT_PATTERN, subject, re.I
    )
    if match is None or not match.groupdict().get("country"):
        raise ReleaseParseError(f"subject {subject!r} is not a calendar digest")
    if not mail.get("date"):
        raise ReleaseParseError(f"message {mail.get('message_id')!r} has no date")
    stamp = pd.Timestamp(mail["date"])
    stamp = (
        stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    )
    index = pd.DatetimeIndex([stamp], name="timestamp")
    out: dict[str, pd.DataFrame] = {}
    for event, actual, previous in parse_calendar_rows(
        str(mail.get("text") or ""), header_pattern, footer_pattern
    ):
        row = {
            "actual": actual[0],
            "consensus": math.nan,
            "previous": previous[0],
            "unit": actual[1] or previous[1],
            "period": "",
        }
        frame = pd.DataFrame([row], index=index)
        frame[list(COLUMNS)] = frame[list(COLUMNS)].astype("float64")
        # A digest can list an event twice (revisions); the last row wins.
        out[slug(f"{match['country']} {event}")] = frame
    return list(out.items())


def calendar_from_mail(
    mail: Mapping[str, Any],
    subject_pattern: str | None = None,
    header_pattern: str | None = None,
    footer_pattern: str | None = None,
) -> list[tuple[pd.DataFrame, tuple[str]]]:
    """tradingo-mail ``celery_task`` entry point for calendar digests.

    One ``(frame, (name,))`` pair per row, for ``symbol_publisher``'s ``template``
    mode, e.g. ``economic_calendar/united_states_initial_jobless_claims``. Kept
    apart from :func:`releases_from_mail`'s symbols: a digest is sent hours after
    the release, so its timestamp isn't the release time, and the same release
    would otherwise appear twice in one series.
    """
    rows = parse_calendar(mail, subject_pattern, header_pattern, footer_pattern)
    logger.info("tradingeconomics calendar %r: %d rows", mail.get("subject"), len(rows))
    return [(frame, (name,)) for name, frame in rows]
