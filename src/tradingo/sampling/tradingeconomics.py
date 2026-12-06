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

One row per release, indexed by the release time (the message's Date header, in
UTC; TE sends the alert as the value is published), with float columns
``actual``, ``consensus``, ``forecast`` (TE's own forecast), ``previous`` and
``revised`` (NaN where the alert doesn't give one) and the string ``unit``
(``"%"`` or ``""``). Magnitude suffixes are applied (``254K`` -> ``254000.0``),
so values with different suffixes compare. The publisher updates the row's
timestamp with upsert, so a message processed twice writes the same row.

The name comes from the subject (``name_pattern``'s ``name`` group if given,
else the whole subject without ``Re:``/``Fwd:``-style prefixes), slugged to
``[a-z0-9_]``: ``"United States Non Farm Payrolls"`` ->
``united_states_non_farm_payrolls``. Values are found in the body by label
(``labels``: column -> regex): the first number after the label, separated by
whitespace (newlines too: HTML table cells become lines once tags are stripped)
and an optional ``:``/``=``, e.g. ``Actual: 254K``, ``Actual 254K Consensus
140K``. Both are parameters so the rule
in tradingo-plat ``config/tradingo/mail.yaml`` can follow a change in TE's
format without a release.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

COLUMNS = ("actual", "consensus", "forecast", "previous", "revised")

# Column -> label regex, matched case-insensitively against the start of a line.
DEFAULT_LABELS: dict[str, str] = {
    "actual": r"actual",
    "consensus": r"consensus|expected|expectation",
    "forecast": r"te\s*forecast|forecast",
    "previous": r"previous|prior",
    "revised": r"revised(?:\s+from)?",
}

_PREFIX = re.compile(r"^\s*(?:(?:re|fw|fwd|alert)\s*:\s*|\[[^\]]*\]\s*)+", re.I)
_NUMBER = re.compile(
    r"""(?P<sign>[-+−])?\s*[$€£¥]?\s*
        (?P<num>\d[\d,]*(?:\.\d+)?|\.\d+)
        \s*(?P<suffix>%|[kmbt](?![a-z]))?""",
    re.I | re.X,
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
    if name_pattern:
        match = re.search(name_pattern, subject)
        if match is None or not match.groupdict().get("name"):
            raise ReleaseParseError(
                f"subject {subject!r} does not match name_pattern {name_pattern!r}"
            )
        return slug(match["name"])
    return slug(_PREFIX.sub("", subject))


def parse_values(
    text: str, labels: Mapping[str, str] | None = None
) -> dict[str, tuple[float, str]]:
    """Column -> (value, unit) for each label followed by a number (first wins)."""
    found: dict[str, tuple[float, str]] = {}
    for column, regex in (labels or DEFAULT_LABELS).items():
        pattern = re.compile(
            rf"(?<![a-z])(?:{regex})(?![a-z])\s*[:=]?\s*(?={_NUMBER.pattern})",
            re.I | re.X,
        )
        if (match := pattern.search(text)) is None:
            continue
        if (value := parse_value(text[match.end() :])) is not None:
            found[column] = value
    return found


def parse_release(
    mail: Mapping[str, Any],
    labels: Mapping[str, str] | None = None,
    name_pattern: str | None = None,
) -> tuple[str, pd.DataFrame]:
    """(name, one-row frame) for the release in a tradingo-mail message dict."""
    name = release_name(str(mail.get("subject") or ""), name_pattern)
    values = parse_values(str(mail.get("text") or ""), labels)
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

    units = {unit for _, unit in values.values()}
    row: dict[str, Any] = {
        column: values[column][0] if column in values else math.nan
        for column in COLUMNS
    }
    row["unit"] = "%" if "%" in units else ""
    frame = pd.DataFrame([row], index=pd.DatetimeIndex([stamp], name="timestamp"))
    frame[list(COLUMNS)] = frame[list(COLUMNS)].astype("float64")
    return name, frame


def releases_from_mail(
    mail: Mapping[str, Any],
    labels: Mapping[str, str] | None = None,
    name_pattern: str | None = None,
) -> list[tuple[pd.DataFrame, tuple[str]]]:
    """tradingo-mail ``celery_task`` entry point; see the module docstring.

    Raises :class:`ReleaseParseError` (the worker task fails and logs it) for a
    message with no recognisable release, rather than writing nothing silently.
    """
    name, frame = parse_release(mail, labels, name_pattern)
    logger.info("tradingeconomics release %s: %s", name, frame.iloc[0].to_dict())
    return [(frame, (name,))]
