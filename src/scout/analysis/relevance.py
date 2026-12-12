"""Deterministic relevance prefilter: does a posting's title name the same occupation?

The rule: a posting counts as relevant if its normalised title contains the key token of
any approved title variant. A variant's key token is its head noun, the last word once
seniority words are removed ("analyst" for "data analyst", "developer" for "senior react
developer"). English job titles are head-final: the last word names the occupation and the
words before it narrow the specialism, so matching the head keeps "Senior Data Analyst" and
"Reporting Analyst" but drops "Data Engineer" from a Data Analyst search.

Why it exists: the broaden decision has to count relevant postings before any LLM has read
them. The rule is deliberately lenient (it favours recall); the LLM's per-posting
is_relevant judgement in analyse_batch is the fine filter, and only it removes postings
from the analysis.

Intern searches are the exception to head-final titles: "AI/ML Intern" and "Data Science
Internship" are headed by the level, not the occupation, so the head-noun rule found 5 of
the 29 relevant postings in the first live intern run and broadened a search that had
enough. In an intern search (a variant names an intern level), any intern-level title
counts: the query already asked the sources for the role.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from scout.analysis.hiring_terms import names_intern_level
from scout.schemas import Posting

SENIORITY_WORDS = frozenset(
    {
        "senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "chief",
        "associate", "intern", "trainee", "entry", "level", "i", "ii", "iii", "iv",
    }
)  # fmt: skip
"""Words that rank a job rather than name it; never a head noun ('Analyst II' -> analyst)."""

_WORD = re.compile(r"[a-z0-9+#]+")


def _singular(word: str) -> str:
    """'analysts' -> 'analyst'. Applied to both sides, so a rough rule is enough."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def title_tokens(title: str) -> list[str]:
    """Lower-case word tokens with simple plurals removed."""
    return [_singular(word) for word in _WORD.findall(title.casefold())]


def key_token(variant: str) -> str | None:
    """The head noun of a title variant, or None if it has only seniority words."""
    words = [word for word in title_tokens(variant) if word not in SENIORITY_WORDS]
    return words[-1] if words else None


def role_keys(variants: Iterable[str]) -> set[str]:
    return {key for key in map(key_token, variants) if key is not None}


def relevant_ids(postings: Iterable[Posting], variants: Sequence[str]) -> list[str]:
    """Ids of postings whose title shares a variant's key token, in input order.

    With no usable key token (variants made only of seniority words) every posting counts:
    the prefilter must never empty a search the LLM has not judged yet.
    """
    keys = role_keys(variants)
    intern_search = any(names_intern_level(variant) for variant in variants)
    return [
        posting.id
        for posting in postings
        if not keys
        or keys.intersection(title_tokens(posting.title))
        or (intern_search and names_intern_level(posting.title))
    ]
