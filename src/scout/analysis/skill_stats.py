"""Skill ranking: which skills the relevant postings ask for, by share of postings.

Why: 'what should the candidate know' is the second thing a client asks. Spellings are
merged before counting (alias map first, then whole-name fuzzy clustering for variants the
map does not know, e.g. 'Tableu'), and each posting counts a skill at most once. Shares are
over postings that list any skill ('in 4 of 12 postings that list skills'): a snippet that
names no skill says nothing about which skills the job needs.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping

from scout.analysis.demand import counted
from scout.analysis.skills import SKILL_ALIASES, canonical_skill, similar_names, skill_key
from scout.schemas import Counted, Posting, PostingExtraction, SkillBasis, SkillMetrics

TRUNCATION_ASSUMPTION = (
    "Adzuna returns only a snippet of each description, so skill shares undercount how often "
    "a skill is really asked for; they are comparable with each other, not absolute."
)
MIN_FULL_TEXT_POSTINGS = 20
"""Full-text postings needed to count skills over them alone. A snippet names a fraction of
the ad's skills (9 of 10 JSearch postings listed skills vs 10 of 49 Adzuna snippets on the
Bangalore run), so mixing the two dilutes every share; below 20, one posting moves a share
by 5+ points, and all postings with the snippet caveat are the steadier choice."""


def skill_basis(
    extractions: Mapping[str, PostingExtraction], postings: Mapping[str, Posting]
) -> tuple[dict[str, PostingExtraction], SkillBasis]:
    """The relevant postings skill shares are counted over, and which basis that is."""
    full = {
        pid: ex for pid, ex in extractions.items() if pid in postings and postings[pid].full_text
    }
    if len(full) >= MIN_FULL_TEXT_POSTINGS:
        return full, "full_text"
    return dict(extractions), "all"


def skills_assumption(skills: SkillMetrics, snippets: int) -> list[str]:
    """The caveat that matches the basis; none when no posting is a snippet."""
    if skills.basis == "full_text":
        return [
            f"Skill shares are counted over the {skills.analysed_count} postings with the full "
            "ad text (JSearch); Adzuna's snippets name too few skills to count alongside them."
        ]
    return [TRUNCATION_ASSUMPTION] if snippets else []


TOP_SKILLS = 15
"""Enough to show the core stack and the start of the long tail; more reads as a keyword dump."""


def _postings_by_key(
    extractions: Mapping[str, PostingExtraction],
) -> tuple[dict[str, set[str]], dict[str, Counter[str]]]:
    """Skill key -> ids of postings naming it, and key -> how often each spelling was used."""
    ids: dict[str, set[str]] = defaultdict(set)
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    for posting_id, extraction in extractions.items():
        for raw in extraction.skills:
            key = skill_key(canonical_skill(raw))
            if key:
                ids[key].add(posting_id)
                spellings[key][" ".join(raw.split())] += 1
    return ids, spellings


def _fuzzy_match(key: str, representatives: list[str]) -> str | None:
    return next((rep for rep in representatives if similar_names(key, rep)), None)


def cluster_keys(counts: Mapping[str, int]) -> dict[str, str]:
    """Map each skill key to its cluster's representative key.

    Greedy, most-named first: a key joins the first representative it is a spelling variant
    of (similar_names: whole-name fuzz.ratio, same numbers, not too short), else it starts
    its own cluster. 'Java' and 'Jira' or 'Java 8' and 'Java 11' are never merged.
    """
    representatives: list[str] = []
    cluster: dict[str, str] = {}
    for key in sorted(counts, key=lambda k: (-counts[k], k)):
        match = _fuzzy_match(key, representatives)
        cluster[key] = match or key
        if match is None:
            representatives.append(key)
    return cluster


def _label(keys: list[str], spellings: Mapping[str, Counter[str]]) -> str:
    """The alias map's canonical name if the cluster has one, else its most used spelling."""
    for key in keys:
        if (canonical := canonical_skill(key)) in SKILL_ALIASES:
            return canonical
    merged: Counter[str] = Counter()
    for key in keys:
        merged.update(spellings[key])
    return merged.most_common(1)[0][0]


def role_terms(role: str) -> set[str]:
    """Exclude the occupation and its activity, retaining tools such as Java or Python."""

    clean = re.sub(r"\b(?:senior|junior|intern|lead|mid|sr)\b", "", role.casefold()).strip()
    terms = {
        clean,
        re.sub(r"analyst$", "analysis", clean),
        re.sub(r"engineer$", "engineering", clean),
        re.sub(r"scientist$", "science", clean),
        re.sub(r"manager$", "management", clean),
        re.sub(r"developer$", "development", clean),
    }
    for short, long in (("ai", "artificial intelligence"), ("ml", "machine learning")):
        if re.search(rf"\b{short}\b", clean) or long in clean:
            terms.update((short, long, long + " engineering", long + " engineer"))
    return {skill_key(t) for t in terms}


def skill_metrics(
    extractions: Mapping[str, PostingExtraction], basis: SkillBasis = "all", *, role: str = ""
) -> SkillMetrics:
    """Top skills over the postings in extractions (see skill_basis for which those are)."""
    excluded = role_terms(role)
    extractions = {
        k: e.model_copy(
            update={
                "skills": [
                    s
                    for s in e.skills
                    if skill_key(canonical_skill(s)) not in excluded
                    and skill_key(s) not in excluded
                ]
            }
        )
        for k, e in extractions.items()
    }
    ids, spellings = _postings_by_key(extractions)
    members: dict[str, list[str]] = defaultdict(list)
    for key, rep in cluster_keys({key: len(pids) for key, pids in ids.items()}).items():
        members[rep].append(key)
    order = list(extractions)  # evidence ids in posting order, for stable output
    listing = [pid for pid in order if extractions[pid].skills]
    ranked: list[Counted] = []
    merged_spellings: dict[str, list[str]] = {}
    for keys in members.values():
        label = _label(keys, spellings)
        posting_ids = set().union(*(ids[key] for key in keys))
        ranked.append(counted(label, [pid for pid in order if pid in posting_ids], len(listing)))
        others = sorted({spelling for key in keys for spelling in spellings[key]} - {label})
        if others:
            merged_spellings[label] = others
    ranked.sort(key=lambda item: (-item.count, item.label.casefold()))
    top = ranked[:TOP_SKILLS]
    return SkillMetrics(
        basis=basis,
        analysed_count=len(order),
        with_skills_count=len(listing),
        with_skills_ids=listing,
        top_skills=top,
        merged_spellings={
            i.label: merged_spellings[i.label] for i in top if i.label in merged_spellings
        },
    )
