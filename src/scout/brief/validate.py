"""Checks on the model's BriefDraft that need the run's data, run before it is accepted.

Why: the schema can say 'a list of strings'; only the run knows which metric keys exist,
which figures were computed, which skills ranked, which titles were searched and which ad
tips fired. Each problem is phrased as an instruction, because the list is sent back to the
model for its retry.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

from scout.brief.facts import MAX_LEAD_SKILLS, FactSheet
from scout.brief.grounding import (
    Figure,
    allowed_values,
    figure_values,
    matches,
    ungrounded_figures,
)
from scout.brief.required import Requirement, required_problems
from scout.schemas import AdTip, BriefDraft, InsightDraft, Posting, count_sentences

SCORE_WORD = re.compile(r"\bscore", re.IGNORECASE)
CAVEAT_WORDS = re.compile(r"rough guide|\bbased on only\b|\bsmall sample", re.IGNORECASE)
"""Ways a sentence can flag a figure from too few postings ('so treat it as a rough guide')."""
JARGON = re.compile(
    r"(?i)\b(?:IQR|inter-?quartile|quartiles?|percentiles?|p25|p75|directional|"
    r"middle 50 ?%|relevant postings|API)(?!\w)"
)
"""Words a recruiter reads as jargon; the facts give a plain name for each figure."""
SMALL_SAMPLE = re.compile(
    r"(?i)\b(?:small set|small pool|limited pool|few|only|just|small sample|thin sample|"
    r"low volume)\b(?P<between>.{0,55}?)\b(?:postings?|ads?|jobs?|listings?)\b"
)
"""A qualifier that belittles a count of postings ('only 12 postings', 'few ads')."""
SHARE_WORDS = re.compile(r"(?i)%|\bper ?cent\b|\bshare\b|\b(?:half|third|quarter|fifth)\b")
"""Between qualifier and noun, a share ('only 19% of postings') is a proportion, not a size."""
DIFFICULTY_WORDS = re.compile(
    r"(?i)hard|difficult|scarce|rare|competition|competitive|tight market"
)
CONFIDENCE_LABEL = re.compile(r"\b(?:high|medium|low)[- ]confidence\b", re.IGNORECASE)
"""A confidence label in the summary reads as jargon; the brief prints it beside each figure."""


@dataclass(frozen=True)
class DraftRules:
    """What a draft may use in this run."""

    facts: FactSheet
    allowed_numbers: set[Figure]
    titles: tuple[str, ...]
    skills: tuple[str, ...]
    lead_skills: tuple[str, ...] = ()  # the ranked skills an ad may lead with (facts.py)
    tips: Mapping[str, AdTip] = field(default_factory=dict)
    score: str | None = None  # the outlook score as shown; the summary may not quote it
    required: tuple[Requirement, ...] = ()  # facts the insights must state (brief.required)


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


def _key_problems(i: int, insight: InsightDraft, facts: FactSheet) -> list[str]:
    unknown = [key for key in insight.metric_keys if key not in facts]
    if unknown:
        return [f"Insight {i}: metric_keys {unknown} do not exist."]
    groups = sorted({facts[key].group for key in insight.metric_keys})
    if len(groups) > 1:
        return [f"Insight {i} mixes metric groups {groups}; use keys from one group."]
    return []


def _group_problems(insights: list[InsightDraft], facts: FactSheet) -> list[str]:
    """One insight per question: a second employer insight restates the first."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, insight in enumerate(insights, start=1):
        groups = {facts[key].group for key in insight.metric_keys if key in facts}
        if len(groups) == 1:
            by_group[groups.pop()].append(i)
    return [
        f"Insights {' and '.join(map(str, numbers))} all use '{group}' metrics; combine them "
        "into one insight that lists every key it uses in metric_keys."
        for group, numbers in sorted(by_group.items())
        if len(numbers) > 1
    ]


def _insight_problems(draft: BriefDraft, rules: DraftRules) -> list[str]:
    problems = []
    for i, insight in enumerate(draft.insights, start=1):
        problems += _key_problems(i, insight, rules.facts)
        for key in insight.metric_keys:
            if (
                key.startswith("trend.")
                and key in rules.facts
                and insight.statement != rules.facts[key].text
            ):
                problems.append(f"Insight {i}: omit {key}. Code supplies the dated comparison.")
        problems += _figure_problems(f"Insight {i}", insight.statement, rules.allowed_numbers)
        if not figure_values(insight.statement):
            problems.append(f"Insight {i} names no figure; state its number and posting count.")
    return problems + _group_problems(draft.insights, rules.facts)


def _caveat_problems(summary: str, facts: FactSheet) -> list[str]:
    """A figure only a directional fact backs must carry its caveat in the summary too.

    Figures that a firm fact also shows (e.g. 50 postings) are not flagged: the summary may be
    quoting the firm one.
    """
    if CAVEAT_WORDS.search(summary):
        return []
    directional = allowed_values(f.text for f in facts.values() if f.directional)
    firm = allowed_values(f.text for f in facts.values() if not f.directional)
    flagged = [
        shown
        for shown, figure in figure_values(summary)
        if matches(figure, directional) and not matches(figure, firm)
    ]
    if not flagged:
        return []
    return [
        f"summary quotes {flagged}, which come from too few postings; say so in the same "
        "sentence, e.g. 'based on only 7 salaries, so treat it as a rough guide'."
    ]


def _score_problems(where: str, text: str, rules: DraftRules) -> list[str]:
    """The score is internal (brief.json keeps it); the client reads the label and why."""
    if SCORE_WORD.search(text) or (rules.score and rules.score in text):
        return [f"{where} mentions the outlook score; explain with the signals, not a score."]
    return []


def _summary_problems(summary: str, rules: DraftRules) -> list[str]:
    problems = []
    sentences = count_sentences(summary)
    if not 2 <= sentences <= 3:
        problems.append(f"summary has {sentences} sentences; write 3.")
    problems += _score_problems("summary", summary, rules)
    if CONFIDENCE_LABEL.search(summary):
        problems.append(
            "summary names a confidence level; say the limit in plain words instead, e.g. "
            "'from 7 stated salaries' or 'based on only 7 salaries, so treat it as a rough guide'."
        )
    problems += _caveat_problems(summary, rules.facts)
    return problems + _figure_problems("summary", summary, rules.allowed_numbers)


def _tip_problems(draft: BriefDraft, rules: DraftRules) -> list[str]:
    keys = [tip.tip_key for tip in draft.ad_tips]
    problems = []
    unknown = sorted(set(keys) - set(rules.tips))
    missing = sorted(set(rules.tips) - set(keys))
    repeated = sorted(k for k, n in Counter(keys).items() if n > 1)
    if unknown:
        problems.append(f"ad_tips {unknown} are not in AD TIPS; do not add tips.")
    if missing or repeated:
        problems.append(f"ad_tips must reword each AD TIPS entry once: {sorted(rules.tips)}.")
    for tip in draft.ad_tips:
        problems += _figure_problems(f"ad tip {tip.tip_key}", tip.text, rules.allowed_numbers)
    return problems


def _lead_skill_problems(chosen: list[str], allowed: tuple[str, ...]) -> list[str]:
    """Lead skills come from LEAD SKILLS only: common enough, and at most five of them."""
    unknown = [s for s in chosen if _match(s, allowed) is None]
    options = ", ".join(allowed) or "none (leave lead_skills empty)"
    if unknown:
        return [f"lead_skills {unknown} are not in LEAD SKILLS; choose from: {options}."]
    if len(chosen) > MAX_LEAD_SKILLS:
        return [f"lead_skills lists {len(chosen)}; choose at most {MAX_LEAD_SKILLS}."]
    return []


def _cites_sample_size(text: str) -> bool:
    """'only 12 postings', 'a small pool of ads': a count of postings used as a reason.
    'only 19% of postings' is a share of the sample, not its size, so it does not count."""
    return any(
        not SHARE_WORDS.search(m["between"]) and not _is_caveat(text, m.start())
        for m in SMALL_SAMPLE.finditer(text)
    )


def _is_caveat(text: str, start: int) -> bool:
    """'based on only 7 ads that list skills' is the required thin-data caveat, not a
    sample size offered as a reason."""
    return text[:start].casefold().endswith("based on ")


def _jargon_problems(draft: BriefDraft) -> list[str]:
    """Recruiters forward the brief as is: no statistics or pipeline words in its prose."""
    texts = {
        "summary": draft.summary,
        "outlook_reason": draft.outlook_reason,
        **{f"Insight {i}": d.statement for i, d in enumerate(draft.insights, start=1)},
        **{f"ad tip {t.tip_key}": t.text for t in draft.ad_tips},
    }
    return [
        f"{where} uses {sorted(set(found))}; use the fact's plain words instead (e.g. 'typical "
        "pay range (middle half of salaries)', 'job ads', 'treat it as a rough guide')."
        for where, text in texts.items()
        if (found := [m.group(0) for m in JARGON.finditer(text)])
    ]


def _sample_size_problems(draft: BriefDraft) -> list[str]:
    """How many postings a search returned says nothing about how hard the hire is."""
    texts = (draft.outlook_reason, draft.summary, *(i.statement for i in draft.insights))
    if any(
        _cites_sample_size(text) and (text == draft.outlook_reason or DIFFICULTY_WORDS.search(text))
        for text in texts
    ):
        return ["Sample size cannot explain hiring difficulty. Use scored signals only."]
    return []


def draft_problems(draft: BriefDraft, rules: DraftRules) -> list[str]:
    """Every rule the draft breaks; empty when it can be assembled into the brief."""
    problems = _insight_problems(draft, rules) + _summary_problems(draft.summary, rules)
    problems += _score_problems("outlook_reason", draft.outlook_reason, rules)
    problems += _figure_problems("outlook_reason", draft.outlook_reason, rules.allowed_numbers)
    problems += _sample_size_problems(draft)
    problems += _jargon_problems(draft)
    problems += _tip_problems(draft, rules)
    problems += required_problems(draft.insights, rules.required)
    problems += _lead_skill_problems(draft.lead_skills, rules.lead_skills)
    if _match(draft.suggested_title, rules.titles) is None:
        problems.append(f"suggested_title must be one of: {', '.join(rules.titles)}.")
    return problems


def canonical(value: str, options: Collection[str]) -> str:
    """The option's own spelling of an accepted value (call only after draft_problems)."""
    return _match(value, options) or value
