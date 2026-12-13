"""Plain words for recruiters: what a confidence reason or an outlook label means for them.

Why: the readers are CSMs and their clients' talent teams, who forward the brief as is. The
JSON keeps the technical reason ('6 salaries, IQR/median 0.26') for a reviewer; every page a
recruiter reads shows the same facts in their words ('6 salaries, fairly close together').
Each rewrite is a fixed pattern over a reason this codebase generates, so no figure changes.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from scout.analysis.scoring import MAX_PAY_SPREAD
from scout.schemas import OutlookLabel, OutlookLean

PAY_RANGE_LABEL = "Typical pay range (middle half of salaries)"
"""The interquartile range, named for a recruiter: half of the stated salaries fall in it."""

IMPLICATIONS: dict[tuple[OutlookLabel | None, OutlookLean | None], str] = {
    ("Favourable", None): "Expect a good choice of candidates: you can take time to screen, "
    "and a clear salary still brings in stronger applicants.",
    ("Competitive", "favourable"): "Candidates should be there, but other employers are hiring "
    "too: show pay and reply to applicants within the week.",
    ("Competitive", None): "Other employers are hiring for this too: show pay and reply to "
    "applicants quickly, before they take another offer.",
    ("Competitive", "hard to fill"): "Expect competition for candidates: show pay, reply to "
    "applicants within days, and be ready to move fast on offers.",
    ("Hard to fill", None): "Expect a long search: show pay, reply to applicants within days, "
    "and consider widening the location or the experience you ask for.",
    (None, None): "There isn't enough data to judge how hard this will be, so treat the "
    "figures as a rough guide.",
}
"""One fixed implication per label and lean: advice a recruiter can act on, chosen by code,
with no figures (the label's own reason carries those), so it never needs grounding."""


def implication(label: OutlookLabel | None, lean: OutlookLean | None) -> str:
    """What the outlook means in practice; a lean is set only on Competitive."""
    return IMPLICATIONS.get((label, lean), IMPLICATIONS[(label, None)])


def _spread(match: re.Match[str]) -> str:
    """'6 salaries, IQR/median 0.26' -> '6 salaries, fairly close together'. The cut-off is
    the one confidence uses: above it the band is called wide and confidence drops."""
    close = float(match["spread"]) <= MAX_PAY_SPREAD
    return f"{match['n']} salaries, {'fairly close together' if close else 'widely spread'}"


Rewrite = tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]]
_REWRITES: tuple[Rewrite, ...] = (
    (
        re.compile(
            r"(?P<n>\d+) salaries, IQR/median (?P<spread>\d+(?:\.\d+)?)(?: \(wide spread\))?"
        ),
        _spread,
    ),
    (re.compile(r"\b1 relevant postings?\b"), "1 job ad"),
    (re.compile(r"(\d+) relevant postings"), r"\1 job ads"),
    (re.compile(r" \(no dominant skill\)"), "; no single skill stands out"),
    (
        re.compile(r"; from (\d+) full-text postings"),
        r"; counted in the \1 ads we could read in full",
    ),
    (re.compile(r"\b(\d+) of (\d+) signals had enough data"), r"\1 of \2 measures had enough data"),
    (re.compile(r"\bskill-listing postings\b"), "ads that list skills"),
    (re.compile(r"\bfull-text postings\b"), "ads we could read in full"),
    (re.compile(r"\bdated postings\b"), "ads with a date"),
    (re.compile(r"\bpostings\b"), "ads"),
    (re.compile(r"\bposting\b"), "ad"),
)


def plain_reason(reason: str) -> str:
    """A confidence reason in a recruiter's words; the figures in it are unchanged."""
    for pattern, replacement in _REWRITES:
        reason = pattern.sub(replacement, reason)
    return reason


def sentence(text: str) -> str:
    """Capitalised, with a full stop: fragments joined into lines a client reads."""
    text = text.strip()
    if not text:
        return text
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else ".")
