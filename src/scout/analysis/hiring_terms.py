"""Hiring words read by code, not left to the model: intern levels, PPO mentions and
'anywhere' answers.

Why: these decide what is searched and what is counted, so they must not depend on how a
model reads them on a given day. Indian job ads say 'fresher', 'trainee' or '0-1 years' for
entry-level roles that are hired like internships, and interns ask about a pre-placement
offer (PPO): an offer of a full-time job at the end of the internship. A PPO is a wish to
report on, never a search keyword (few ads put it in the title, so searching for it would
empty the sample). Every match is a whole-word match, as for skills.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from scout.analysis.skills import skill_key, whole_word_pattern

INTERN_TERMS = (
    "intern", "interns", "internship", "internships",
    "fresher", "freshers", "trainee", "trainees",
)  # fmt: skip
"""Words that make a request or a posting title intern-level."""
_ZERO_TO_ONE_YEAR = re.compile(
    r"(?<![\d.])0\s*(?:-|\u2013|\u2014|to)\s*1\s*(?:years?|yrs?)\b", re.IGNORECASE
)
"""'0-1 years', '0 to 1 yr', or with an en or em dash: the experience band of a fresher."""

CONVERSION_TERMS = (
    "PPO", "PPOs", "pre-placement offer", "pre-placement offers", "preplacement offer",
    "full-time conversion", "conversion to full-time", "convert to full-time",
    "converted to full-time", "full-time offer on completion",
)  # fmt: skip
"""Phrases that promise or mention a full-time job after the internship. Kept explicit and
short: each one is a claim that an ad mentions conversion, so each must be unambiguous."""
PPO_PREFERENCE = "pre-placement offer (PPO)"
"""How a PPO wish is recorded in HiringRequest.preferences."""

_VAGUE_PLACE = re.compile(
    r"\b(?:any\s?where|any\s+(?:city|location|place|state|region)|every\s?where|"
    r"does(?:n'?t| not)\s+matter|no\s+preference|(?:do(?:n'?t| not))\s+care|not\s+sure|"
    r"flexible|pan[\s-]?india|all\s+over|whichever)\b",
    re.IGNORECASE,
)
_VAGUE_WORD = frozenset({"any", "all", "open", "whatever", "either", "none"})


def _patterns(terms: Iterable[str]) -> list[re.Pattern[str]]:
    return [whole_word_pattern(skill_key(term)) for term in terms]


_INTERN_PATTERNS = _patterns(INTERN_TERMS)
_CONVERSION_PATTERNS = _patterns(CONVERSION_TERMS)


def names_intern_level(text: str) -> bool:
    """True if the text asks for, or the title offers, an intern-level role."""
    haystack = text.casefold()
    return bool(_ZERO_TO_ONE_YEAR.search(text)) or any(
        pattern.search(haystack) for pattern in _INTERN_PATTERNS
    )


def mentions_conversion(text: str) -> bool:
    """True if the text mentions a PPO or a conversion to a full-time job."""
    haystack = text.casefold()
    return any(pattern.search(haystack) for pattern in _CONVERSION_PATTERNS)


_EMPTY_BRACKETS = re.compile(r"[(\[]\s*[)\]]")
_DANGLING = re.compile(r"(?:\s+(?:with|and|plus|&)|[\s,+/&-])+$", re.IGNORECASE)


def without_conversion_terms(role: str) -> str:
    """The role with PPO words removed: 'AI Engineer + PPO' searches as 'AI Engineer'."""
    cleaned = role
    for term in sorted(CONVERSION_TERMS, key=len, reverse=True):
        cleaned = re.sub(rf"(?<![\w-]){re.escape(term)}(?![\w-])", " ", cleaned, flags=re.I)
    cleaned = _DANGLING.sub("", _EMPTY_BRACKETS.sub(" ", cleaned).rstrip())
    return " ".join(cleaned.split())


def is_vague_place(answer: str) -> bool:
    """True for a place answer that names no place: 'anywhere', "doesn't matter", 'any'.
    'Anywhere in India' is vague about the city but names the country, which intake reads."""
    words = answer.strip().strip(".!").casefold()
    return words in _VAGUE_WORD or bool(_VAGUE_PLACE.search(answer))
