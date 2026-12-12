"""Checks on the model's BriefDraft that need the run's data, run before it is accepted.

Why: the schema can say 'a list of strings'; only the run knows which metric keys exist,
which figures were computed, which skills ranked and which titles were searched. Each problem
is phrased as an instruction, because the list is sent back to the model for its retry.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from scout.brief.facts import FactSheet
from scout.brief.grounding import Figure, figure_values, ungrounded_figures
from scout.schemas import BriefDraft, Posting, count_sentences


@dataclass(frozen=True)
class DraftRules:
    """What a draft may use in this run."""

    facts: FactSheet
    allowed_numbers: set[Figure]
    titles: tuple[str, ...]
    skills: tuple[str, ...]


def allowed_titles(variants: Collection[str], postings: Mapping[str, Posting]) -> tuple[str, ...]:
    """The plan's title variants plus the most common title among relevant postings (all of
    them when tied), so the suggestion is a title employers really use."""
    counts = Counter(" ".join(p.title.split()) for p in postings.values() if p.title.strip())
    top = counts.most_common(1)[0][1] if counts else 0
    common = [title for title, n in counts.items() if n == top]
    return tuple(dict.fromkeys([*variants, *common]))


def _match(value: str, options: Collection[str]) -> str | None:
    """The option equal to value ignoring case and spacing, in the option's own spelling."""
    key = " ".join(value.split()).casefold()
    return next((o for o in options if " ".join(o.split()).casefold() == key), None)


def _figure_problems(where: str, text: str, allowed: set[Figure]) -> list[str]:
    invented = ungrounded_figures(text, allowed)
    if not invented:
        return []
    figures = ", ".join(f"'{figure}'" for figure in invented)
    return [f"{where} uses figures that are not in the metrics: {figures}. Use only metric values."]


def _insight_problems(draft: BriefDraft, rules: DraftRules) -> list[str]:
    problems = []
    keys = [insight.metric_key for insight in draft.insights]
    for key in sorted({k for k, n in Counter(keys).items() if n > 1}):
        problems.append(f"metric_key '{key}' is used twice; give each insight its own metric.")
    for i, insight in enumerate(draft.insights, start=1):
        if insight.metric_key not in rules.facts:
            problems.append(f"Insight {i}: metric_key '{insight.metric_key}' does not exist.")
        problems += _figure_problems(f"Insight {i}", insight.statement, rules.allowed_numbers)
        if not figure_values(insight.statement):
            problems.append(f"Insight {i} names no figure; state its number and posting count.")
    return problems


def draft_problems(draft: BriefDraft, rules: DraftRules) -> list[str]:
    """Every rule the draft breaks; empty when it can be assembled into the brief."""
    problems = _insight_problems(draft, rules)
    sentences = count_sentences(draft.summary)
    if not 2 <= sentences <= 3:
        problems.append(f"summary has {sentences} sentences; write 2 or 3.")
    problems += _figure_problems("summary", draft.summary, rules.allowed_numbers)
    problems += _figure_problems("outlook_reason", draft.outlook_reason, rules.allowed_numbers)
    unknown = [s for s in draft.lead_skills if _match(s, rules.skills) is None]
    if unknown:
        allowed = ", ".join(rules.skills) or "none (leave lead_skills empty)"
        problems.append(f"lead_skills {unknown} are not top skills; choose from: {allowed}.")
    if _match(draft.suggested_title, rules.titles) is None:
        problems.append(f"suggested_title must be one of: {', '.join(rules.titles)}.")
    return problems


def canonical(value: str, options: Collection[str]) -> str:
    """The option's own spelling of an accepted value (call only after draft_problems)."""
    return _match(value, options) or value
