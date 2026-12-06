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
e.g. no "It was expected at") and strings ``unit`` (``"%"`` or ``""``) and
``period`` (the reference period, ``"Nov"``). Magnitude suffixes are applied
(``254K`` -> ``254000.0``). The publisher updates the row's timestamp with
upsert, so a message processed twice writes the same row.

``patterns`` (column -> regex with a ``value`` group), ``period_pattern`` (a
``period`` group) and ``name_pattern`` (a ``name`` group, searched in the
subject) are parameters, so the rule in tradingo-plat
``config/tradingo/mail.yaml`` can follow a change in TE's wording without a
release. Keep the columns fixed: the symbols have a static schema.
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
    r"\bwas reported at\s+\S+\s+in\s+(?P<period>.+?)(?:\s+from\b|\.(?:\s|$))"
)
# Greedy name, then the last movement verb followed by to/at and a number.
DEFAULT_NAME_PATTERN = (
    r"^(?:(?:re|fwd?)\s*:\s*)*(?P<name>.+)\s+"
    r"(?:increased|decreased|rose|fell|remained(?:\s+unchanged)?|was|stood|eased"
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
) -> tuple[str, pd.DataFrame]:
    """(name, one-row frame) for the release in a tradingo-mail message dict."""
    name = release_name(str(mail.get("subject") or ""), name_pattern)
    text = str(mail.get("text") or "")
    values = parse_values(text, patterns)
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
) -> list[tuple[pd.DataFrame, tuple[str]]]:
    """tradingo-mail ``celery_task`` entry point; see the module docstring.

    Raises :class:`ReleaseParseError` (the worker task fails and logs it) for a
    message with no recognisable release, rather than writing nothing silently.
    """
    name, frame = parse_release(mail, patterns, name_pattern, period_pattern)
    logger.info("tradingeconomics release %s: %s", name, frame.iloc[0].to_dict())
    return [(frame, (name,))]
