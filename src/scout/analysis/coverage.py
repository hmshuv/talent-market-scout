"""Coverage: how many analysed postings carry data for each metric, and what that allows.

Why "show, but demote": in markets where few ads state pay (14% in Bangalore), hiding pay
would hide the one figure a client asks for first. A metric is reported once it clears a small
floor of postings with data; if those are under 30% of the analysed postings it is capped at
Low confidence and says so ('based on only 7 salaries, so treat it as a rough guide'). Below
the floor a figure is anecdote, so it becomes a data gap in the run notes instead.
"""

from __future__ import annotations

from scout.schemas import (
    ChannelMetrics,
    Counted,
    Coverage,
    CoverageKey,
    DemandMetrics,
    MetricConfidence,
    PayMetrics,
    SkillMetrics,
)

DEMOTE_BELOW = 0.30
"""Under 30% of postings, those with data may differ from the rest (e.g. ads that state pay
are often the higher-paying ones), so the figure can be directional at best: Low."""
MIN_POSTINGS_WITH_DATA = 5
"""The floor: 5 salaries give a median and quartiles that one posting cannot set alone, and
5 postings are the fewest where a share means more than a list of examples."""
MIN_TOP_SKILL_POSTINGS = 3
"""Skills also need one skill named in 3+ postings; otherwise there is no common ask to report."""
MIN_EMPLOYER_POSTINGS = 2
"""A top hiring employer posted 2+ of the ads: with one ad each, every employer ties and a
'top' list would just be the first five names alphabetically."""

_GAP_WORDING: dict[CoverageKey, str] = {
    "pay": "no usable stated salary",  # stated, in the run's currency and inside the bounds
    "skills": "no skills listed",
    "seniority": "seniority not stated",
    "work_mode": "work mode not stated",
    "posting_age": "posting date missing",
    "employer": "employer name missing",
    "channels": "job board not named",  # replaced by _channel_coverage's own note
}
_DATA_NOUN: dict[CoverageKey, str] = {
    "pay": "salaries",
    "skills": "ads that list skills",
    "seniority": "ads that state a level",
    "work_mode": "ads that state a work mode",
    "posting_age": "dated ads",
    "employer": "ads that name the employer",
    "channels": "ads whose job board is named",
}
"""What the postings with data are, so a caveat says 'only 7 salaries', not '7 postings'."""


def rough_guide(key: CoverageKey, with_data: int) -> str:
    """The thin-figure caveat in plain words: 'based on only 7 salaries, so treat it as a
    rough guide'. Recruiters read 'directional' as jargon; this says what to do with it."""
    return f"based on only {with_data} {_DATA_NOUN[key]}, so treat it as a rough guide"


def coverage(key: CoverageKey, with_data: int, base: int, extra_floor_ok: bool = True) -> Coverage:
    """Whether a metric is reported, demoted to Low, or left out as a data gap."""
    share = with_data / base if base else 0.0
    eligible = base > 0 and with_data >= MIN_POSTINGS_WITH_DATA and extra_floor_ok
    demoted = eligible and share < DEMOTE_BELOW
    note = None
    if base and not eligible:
        note = (
            f"{_GAP_WORDING[key]} in {1 - share:.0%} of postings ({base - with_data} of {base}); "
            "too few to report"
        )
    return Coverage(
        with_data=with_data,
        base=base,
        share=share,
        eligible=eligible,
        demoted=demoted,
        caveat=rough_guide(key, with_data) if demoted else None,
        gap_note=note,
    )


def cap(confidence: MetricConfidence, coverage: Coverage | None) -> MetricConfidence:
    """Low, with the caveat appended, when the metric's coverage is under 30%.

    Idempotent, so a confidence capped in compute_metrics can be capped again by the fact
    sheet without repeating its caveat.
    """
    if coverage is None or not coverage.demoted:
        return confidence
    caveat = coverage.caveat or ""
    if caveat in confidence.reason:
        return MetricConfidence(level="Low", reason=confidence.reason)
    return MetricConfidence(level="Low", reason=f"{confidence.reason}; {caveat}")


def _stated(mix: list[Counted], base: int) -> int:
    """Postings whose value is not 'any' (the extractor's 'not stated')."""
    return base - sum(item.count for item in mix if item.label == "any")


def metric_coverage(
    demand: DemandMetrics,
    pay: PayMetrics,
    skills: SkillMetrics,
    channels: ChannelMetrics | None = None,
) -> dict[CoverageKey, Coverage]:
    """Coverage of every metric family over the analysed (relevant) postings."""
    base = demand.relevant_count
    top_skill = skills.top_skills[0].count if skills.top_skills else 0
    skills_floor = top_skill >= MIN_TOP_SKILL_POSTINGS
    return {
        "pay": coverage("pay", pay.sample_size, base),
        "skills": coverage(
            "skills", skills.with_skills_count, skills.analysed_count, skills_floor
        ),  # over the skill basis: full-text postings when there are enough
        "seniority": coverage("seniority", _stated(demand.seniority_mix, base), base),
        "work_mode": coverage("work_mode", _stated(demand.work_mode_mix, base), base),
        "posting_age": coverage("posting_age", demand.dated_count, base),
        "employer": coverage("employer", base - demand.unknown_employer_count, base),
        "top_employers": _top_employer_coverage(demand),
        **({"channels": _channel_coverage(channels)} if channels else {}),
    }


def _channel_coverage(channels: ChannelMetrics) -> Coverage:
    """Like any metric, but its gap says why: Adzuna never names the board an ad came from,
    so an Adzuna-only run has no channel mix rather than a mix nobody stated."""
    found = coverage("channels", channels.named_count, channels.analysed_count)
    if found.gap_note is None:
        return found
    note = (
        f"where competitors advertise: {channels.named_count} of {channels.analysed_count} "
        "postings name their job board (Adzuna's never do); too few to report"
    )
    return found.model_copy(update={"gap_note": note})


def repeat_employers(demand: DemandMetrics) -> list[Counted]:
    """The top employers that posted at least MIN_EMPLOYER_POSTINGS ads, largest first."""
    return [item for item in demand.top_employers if item.count >= MIN_EMPLOYER_POSTINGS]


def _top_employer_coverage(demand: DemandMetrics) -> Coverage:
    """A ranking, not a sample estimate: reported if any employer repeats, never demoted."""
    base = demand.relevant_count
    with_data = sum(item.count for item in repeat_employers(demand))
    named = base - demand.unknown_employer_count
    note = None
    if not with_data and named >= MIN_POSTINGS_WITH_DATA:
        note = f"no employer posted more than one of the {base} postings; no top employers to name"
    return Coverage(
        with_data=with_data,
        base=base,
        share=with_data / base if base else 0.0,
        eligible=with_data > 0,
        gap_note=note,
    )
