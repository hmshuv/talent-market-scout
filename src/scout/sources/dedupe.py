"""Cross-source dedupe: one job advertised on Adzuna and on JSearch is counted once.

Why: the same ad often reaches both providers (an employer's Naukri listing is indexed by
both), so without this its title, employer, pay and skills would be counted twice. Ids differ
across providers, so a duplicate is recognised by its normalised title, company and city.
Within one source the provider's id is the identity, as before: one employer may genuinely
post two 'Data Analyst' ads in one city.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from scout.schemas import Posting

MIN_SIMILARITY = 92
"""token_sort_ratio of 'title company city'. 92 merges punctuation, case and word-order
variants of one ad ('Data Analyst - Acme' / 'Acme Data Analyst') and keeps apart ads that
differ by a level ('Senior Data Analyst' vs 'Data Analyst' at one employer scores ~89)."""
CITY_ALIASES = {
    "bengaluru": "bangalore",
    "gurugram": "gurgaon",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
    "new delhi": "delhi",
}
"""Official and common names of one city: providers disagree on which they use."""
COMPANY_SUFFIX = re.compile(
    r"\b(private|pvt|limited|ltd|llp|llc|inc|plc|corp|corporation|gmbh|co)\b\.?", re.IGNORECASE
)
"""Legal-form words one provider shows and another drops ('Acme Pvt Ltd' / 'Acme')."""
_NON_WORD = re.compile(r"[^\w\s]")


def _normal(text: str | None) -> str:
    return " ".join(_NON_WORD.sub(" ", (text or "").casefold()).split())


def _city(posting: Posting) -> str:
    """The first part of the location ('Bangalore, Karnataka' -> 'bangalore'), aliased."""
    city = _normal((posting.location or "").split(",")[0])
    return CITY_ALIASES.get(city, city)


def signature(posting: Posting) -> str:
    company = _normal(COMPANY_SUFFIX.sub(" ", posting.company or ""))
    return f"{_normal(posting.title)} {company} {_city(posting)}"


def richness(posting: Posting) -> tuple[bool, int]:
    """Prefer the record with a usable salary, then the one with more text to read."""
    has_pay = not posting.salary_is_predicted and (
        posting.salary_min is not None or posting.salary_max is not None
    )
    return has_pay, len(posting.text)


@dataclass
class Deduped:
    postings: list[Posting] = field(default_factory=list)
    removed: list[tuple[str, str]] = field(default_factory=list)
    """(dropped id, kept id) per duplicate, for the technical notes."""


def _match(posting: Posting, candidates: Iterable[Posting]) -> Posting | None:
    mine = signature(posting)
    return next(
        (
            other
            for other in candidates
            if other.source != posting.source
            and fuzz.token_sort_ratio(mine, signature(other)) >= MIN_SIMILARITY
        ),
        None,
    )


def remove_cross_source_duplicates(
    postings: Sequence[Posting], known: Sequence[Posting] = ()
) -> Deduped:
    """New postings minus cross-source duplicates, keeping the richer of each pair.

    ``known`` are postings already in the run (an earlier fetch): a new posting duplicating
    one of them is dropped, since state cannot swap out a posting it already holds.
    """
    result = Deduped()
    for posting in postings:
        earlier = _match(posting, known)
        if earlier is not None:
            result.removed.append((posting.id, earlier.id))
            continue
        twin = _match(posting, result.postings)
        if twin is None:
            result.postings.append(posting)
            continue
        keep, drop = (posting, twin) if richness(posting) > richness(twin) else (twin, posting)
        result.postings[result.postings.index(twin)] = keep
        result.removed.append((drop.id, keep.id))
    return result
