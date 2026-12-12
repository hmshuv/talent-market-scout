"""Number grounding: every figure in the model's prose must be one the fact sheet holds.

Why: design rule 1. The model is handed formatted facts and asked to word them; this check
makes that a guarantee rather than a hope. Figures are normalised before comparison, so
'₹14.5 LPA', '14.5 lakh', '₹14,50,000' and '1,450,000' are the same number, '66%' matches
a 66% share, and '$85k' matches $85,000. A figure that matches nothing is invented and the
draft is rejected with the offending figures named, so the retry knows what to fix.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

NUMBER = re.compile(
    r"""
    (?<![\w.])                                  # not the tail of a word, code or decimal
    (?P<symbol>[₹$£])?\s?
    (?P<digits>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)
    (?:\s?(?P<unit>%|\uff05|\\%|(?i:per\s?cent)|LPA|lakhs?|L|k|K|crores?|Cr|M|million|bn)(?![A-Za-z]))?
    """,
    re.VERBOSE,
)
"""A figure with an optional currency symbol and unit. Words such as 'S3' or 'ISO27001'
are skipped by the look-behind; a skill named 'Python 3' is fine because its '3' is on the
fact sheet too."""

Figure = tuple[str, float]
"""(kind, value): kind '%' for a percentage, '' for any other figure. A percentage only
matches a percentage, so '40%' is not grounded by '40 stated salaries'."""

SCALE = {
    "lakh": 1e5, "lakhs": 1e5, "lpa": 1e5, "l": 1e5,
    "crore": 1e7, "crores": 1e7, "cr": 1e7,
    "k": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9,
}  # fmt: skip
"""Unit multipliers (case-insensitive). '%' keeps the raw value: 66% is compared as 66."""
PERCENT_UNITS = frozenset({"%", "\uff05", "\\%", "percent"})
"""Spellings of a percentage (full-width, LaTeX-escaped, 'percent', 'per cent' once spaces
are removed), all compared as '%'. Read as bare numbers, a correct '64 percent' for the fact
'(64%)' was rejected as invented. A percentage still only matches a percentage."""
RELATIVE_TOLERANCE = 0.005
ABSOLUTE_TOLERANCE = 0.5
"""A figure matches within max(0.5, 0.5% of the value): enough for '9.4 days' written as
'9 days' or '₹14,50,000' as '14.5 lakh', too tight for 16 -> 17 or ₹14.5 -> ₹14.4 LPA."""


def _parse(match: re.Match[str]) -> tuple[float, str]:
    """The figure's bare digits and its unit, lower-cased and without spaces ('' if none);
    every spelling of a percentage becomes '%'."""
    unit = "".join((match["unit"] or "").casefold().split())
    return float(match["digits"].replace(",", "")), "%" if unit in PERCENT_UNITS else unit


def figure_values(text: str) -> list[tuple[str, Figure]]:
    """Each figure in the text, as written, with its normalised (kind, value)."""
    found = []
    for match in NUMBER.finditer(text):
        raw, unit = _parse(match)
        kind = "%" if unit == "%" else ""
        found.append((match.group(0).strip(), (kind, raw * SCALE.get(unit, 1.0))))
    return found


def allowed_values(texts: Iterable[str]) -> set[Figure]:
    """Every figure the sheet allows: each one scaled by its unit, and also as bare digits
    so '11-15.5 LPA' is accepted for facts showing '₹11 LPA' and '₹15.5 LPA'."""
    values: set[Figure] = set()
    for text in texts:
        for match in NUMBER.finditer(text):
            raw, unit = _parse(match)
            if unit == "%":
                values.add(("%", raw))
            else:
                values.update({("", raw), ("", raw * SCALE.get(unit, 1.0))})
    return values


def matches(figure: Figure, allowed: set[Figure]) -> bool:
    """True if an allowed figure of the same kind is within tolerance."""
    kind, value = figure
    return any(
        kind == other_kind
        and abs(value - other) <= max(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * abs(other))
        for other_kind, other in allowed
    )


def ungrounded_figures(text: str, allowed: set[Figure]) -> list[str]:
    """Figures in the text that match no allowed figure, as written."""
    return [shown for shown, figure in figure_values(text) if not matches(figure, allowed)]
