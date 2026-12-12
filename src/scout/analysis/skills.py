"""Skill canonicalisation and grounding: is an extracted skill really named in the posting?

Why: the LLM extracts skills, but design rule 1 says it never gets the last word on facts.
Every extracted skill is checked against the posting's own title and description here, in
Python, and the same alias map later makes 'Postgres' and 'PostgreSQL' count as one skill.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

from rapidfuzz import fuzz

SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "PostgreSQL": ("postgres", "psql"),
    "Microsoft SQL Server": ("sql server", "mssql", "ms sql"),
    "Power BI": ("powerbi", "power-bi"),
    "Microsoft Excel": ("excel", "ms excel", "advanced excel"),
    "Google Sheets": ("gsheets", "google spreadsheets"),
    "Looker Studio": ("google data studio", "data studio"),
    "Google Analytics": ("ga4",),
    "Amazon Web Services": ("aws",),
    "Google Cloud Platform": ("gcp", "google cloud"),
    "Microsoft Azure": ("azure",),
    "Kubernetes": ("k8s",),
    "JavaScript": ("js",),
    "Node.js": ("nodejs",),
    "React": ("react.js", "reactjs"),
    "scikit-learn": ("sklearn", "scikit learn"),
    "Machine Learning": ("ml",),
    "Natural Language Processing": ("nlp",),
    "Artificial Intelligence": ("ai",),
    "ETL": ("extract, transform, load", "extract transform load"),
}
"""Canonical name -> other names used in postings. Kept small and hand-checked on purpose:
an alias is a claim that two strings mean the same skill, so each one must be unambiguous."""

FUZZY_MIN_LENGTH = 5
"""Shorter names are matched exactly only: at 4 letters one typo is already a 25% change,
so 'Java' ~ 'Jira' would pass a fuzzy check."""

FUZZY_MIN_SCORE = 90
"""rapidfuzz ratio needed to accept a spelling variant ('Tableu' 92, 'Postgress' 94) while
rejecting different words ('Excel' vs 'Excellent' 71)."""

_SEPARATOR = re.compile(r"[\s\-_]+")
_DIGITS = re.compile(r"\d+")
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.]*[a-z0-9+#]|[a-z0-9]")


def skill_key(name: str) -> str:
    """Comparison key: case- and separator-insensitive ('Power-BI' == 'power bi')."""
    return _SEPARATOR.sub(" ", name.strip().casefold())


@lru_cache(maxsize=1)
def _alias_index() -> dict[str, str]:
    """Every known name (canonical or alias, by key, with and without spaces) -> canonical."""
    index: dict[str, str] = {}
    for canonical, aliases in SKILL_ALIASES.items():
        for name in (canonical, *aliases):
            index[skill_key(name)] = canonical
            index[skill_key(name).replace(" ", "")] = canonical
    return index


def canonical_skill(name: str) -> str:
    """The canonical spelling of a skill: the alias map's name if known, else the input tidied."""
    key = skill_key(name)
    index = _alias_index()
    return index.get(key) or index.get(key.replace(" ", "")) or " ".join(name.split())


def surface_forms(name: str) -> set[str]:
    """All keys a skill may appear under in posting text: itself plus its alias group."""
    canonical = canonical_skill(name)
    group = SKILL_ALIASES.get(canonical, ())
    return {skill_key(form) for form in (name, canonical, *group)}


def whole_word_pattern(form: str) -> re.Pattern[str]:
    """Whole-word match that tolerates separators inside the name ('power bi' ~ 'Power-BI').

    The right edge also refuses '+' and '#', so 'C' does not match inside 'C++' or 'C#'.
    """
    body = r"[\s\-_]*".join(re.escape(part) for part in form.split(" "))
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9+#])")


def similar_names(a: str, b: str) -> bool:
    """Two skill keys are spelling variants of one name.

    Both must be at least FUZZY_MIN_LENGTH long, score FUZZY_MIN_SCORE on fuzz.ratio, and
    contain the same numbers: 'Java 8' / 'Java 11' and 'ISO 9001' / 'ISO 27001' are
    different skills however close the letters are.
    """
    if min(len(a.replace(" ", "")), len(b.replace(" ", ""))) < FUZZY_MIN_LENGTH:
        return False
    if _DIGITS.findall(a) != _DIGITS.findall(b):
        return False
    return fuzz.ratio(a, b) >= FUZZY_MIN_SCORE


def _fuzzy_found(form: str, tokens: list[str]) -> bool:
    """A window of as many words as the name that is a spelling variant of it.

    Whole-word windows with fuzz.ratio, not fuzz.partial_ratio: partial_ratio scores the best
    substring, so 'Excel' would score 100 against 'excellent communication skills'.
    """
    width = form.count(" ") + 1
    windows = (" ".join(tokens[i : i + width]) for i in range(len(tokens) - width + 1))
    return any(similar_names(form, window) for window in windows)


def skill_in_text(skill: str, text: str) -> bool:
    """True if the skill, one of its aliases, or a close spelling of either is in the text."""
    haystack = text.casefold()
    forms = [form for form in surface_forms(skill) if form]
    if any(whole_word_pattern(form).search(haystack) for form in forms):
        return True
    tokens = _TOKEN.findall(haystack)
    return any(_fuzzy_found(form, tokens) for form in forms)


def grounded_skills(skills: Iterable[str], text: str) -> tuple[list[str], list[str]]:
    """Split extracted skills into (found in the text, not found), keeping the LLM's order."""
    kept: list[str] = []
    dropped: list[str] = []
    for skill in skills:
        (kept if skill.strip() and skill_in_text(skill, text) else dropped).append(skill)
    return kept, dropped
