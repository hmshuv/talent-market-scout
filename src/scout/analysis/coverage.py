"""Coverage: how many analysed postings carry data for each metric.

Why: a figure computed from a small, self-selected slice of postings (say the 4% that state a
work mode) describes that slice, not the market. A metric may produce an insight only when at
least MIN_COVERAGE of analysed postings have data for it; otherwise the brief reports it as a
data gap in the run notes, so the reader knows what is missing rather than reading a weak claim.
"""

from __future__ import annotations

from scout.schemas import (
    Counted,
    Coverage,
    CoverageKey,
    DemandMetrics,
    PayMetrics,
    SkillMetrics,
)

MIN_COVERAGE = 0.30
"""Below 30% the postings with data are a minority whose pattern need not hold for the rest."""

_GAP_WORDING: dict[CoverageKey, str] = {
    "pay": "pay not stated",
    "skills": "no skills listed",
    "seniority": "seniority not stated",
    "work_mode": "work mode not stated",
    "posting_age": "posting date missing",
    "employer": "employer name missing",
}


def coverage(key: CoverageKey, with_data: int, base: int) -> Coverage:
    share = with_data / base if base else 0.0
    eligible = base > 0 and share >= MIN_COVERAGE
    note = None
    if base and not eligible:
        note = f"{_GAP_WORDING[key]} in {1 - share:.0%} of postings ({base - with_data} of {base})"
    return Coverage(with_data=with_data, base=base, share=share, eligible=eligible, gap_note=note)


def _stated(mix: list[Counted], base: int) -> int:
    """Postings whose value is not 'any' (the extractor's 'not stated')."""
    return base - sum(item.count for item in mix if item.label == "any")


def metric_coverage(
    demand: DemandMetrics, pay: PayMetrics, skills: SkillMetrics
) -> dict[CoverageKey, Coverage]:
    """Coverage of every metric family over the analysed (relevant) postings."""
    base = demand.relevant_count
    return {
        "pay": coverage("pay", pay.disclosed_count, base),
        "skills": coverage("skills", skills.with_skills_count, base),
        "seniority": coverage("seniority", _stated(demand.seniority_mix, base), base),
        "work_mode": coverage("work_mode", _stated(demand.work_mode_mix, base), base),
        "posting_age": coverage("posting_age", demand.dated_count, base),
        "employer": coverage("employer", base - demand.unknown_employer_count, base),
    }
