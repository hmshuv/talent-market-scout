"""Recruiter-facing views built by code: skill tiers, where competitors advertise, the bottom
line, the email text and the job-ad starter.

Why: the readers are busy and forward results as they are. Each view is a fixed template over
computed figures, each figure a fact-sheet value with the postings behind it, so none of it is
model wording and every number in it can be traced (tests ground each one against the facts).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from scout.analysis.demand import level_name
from scout.analysis.scoring import describe_label
from scout.brief.facts import named_boards, ranked_skills
from scout.brief.money import percent, short_money
from scout.brief.plain import PAY_RANGE_LABEL, implication, sentence
from scout.schemas import (
    OUTLOOK_CAVEAT,
    Counted,
    CoverageKey,
    Finding,
    MarketBrief,
    MarketMetrics,
    Recommendations,
    SalaryBand,
    SkillTiers,
)

MUST_HAVE_FROM = 0.50
"""Half or more of the ads that list skills ask for it: leave it out and most rivals ask more."""
COMMON_FROM = 0.20
"""One ad in five or more: a frequent ask, but one many rivals do without."""
DIFFERENTIATORS = 3
"""The three most asked-for rarer skills: enough to stand out without a wish list."""
LINK = "{link}"
"""Where the email text puts the brief's address; the browser fills in its own URL."""


def _listed(words: Sequence[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _ids(items: Iterable[Counted]) -> list[str]:
    return list(dict.fromkeys(pid for item in items for pid in item.evidence_ids))


def _caveat(metrics: MarketMetrics, key: CoverageKey) -> str | None:
    coverage = metrics.coverage.get(key)
    return coverage.caveat if coverage is not None else None


def skill_tiers(metrics: MarketMetrics) -> SkillTiers | None:
    """Must-have (>= 50% of the ads that list skills), common (20% to under 50%) and the
    top three differentiators (under 20%), over the skills the brief may name; None while
    skills are a data gap."""
    coverage = metrics.coverage.get("skills")
    if coverage is None or not coverage.eligible:
        return None
    ranked = ranked_skills(metrics.skills)
    return SkillTiers(
        must_have=[i for i in ranked if i.share >= MUST_HAVE_FROM],
        common=[i for i in ranked if COMMON_FROM <= i.share < MUST_HAVE_FROM],
        differentiators=[i for i in ranked if i.share < COMMON_FROM][:DIFFERENTIATORS],
        base=metrics.skills.with_skills_count,
        caveat=coverage.caveat,
    )


def channel_finding(metrics: MarketMetrics) -> Finding | None:
    """'Competitors advertise mostly on LinkedIn (30%) and Naukri (20%) ...', or 'spread across
    many job boards' when those two carry under half, with the scope stated; None while the
    mix is a data gap (no named boards, e.g. Adzuna-only runs)."""
    channels, coverage = metrics.channels, metrics.coverage.get("channels")
    if channels is None or coverage is None or not coverage.eligible:
        return None
    boards = named_boards(channels)[:2]
    if not boards:
        return None
    named = _listed([f"{b.label} ({percent(b.share)})" for b in boards])
    # 'Mostly' only when the boards named carry most ads; otherwise the mix is the finding.
    lead = (
        f"Competitors advertise mostly on {named}"
        if sum(b.count for b in boards) * 2 >= channels.named_count
        else f"Competitors' ads are spread across many job boards; the most used are {named}"
    )
    lines = [f"{lead}, of the {channels.named_count} ads whose job board we know."]
    if engine := channels.search_engine:
        lines.append(
            f"Another {engine.count} came through Adzuna, which doesn't say where they were "
            "first posted."
        )
    if coverage.caveat:
        lines.append(sentence(coverage.caveat))
    lines.append("This reflects the sources we searched, not the whole market.")
    return Finding(key="channels", text=" ".join(lines), evidence_ids=_ids(boards))


def money(band: SalaryBand, amount: float) -> str:
    """'₹14.8 LPA', '$146,550 a year' or '₹15,000/month': the period always said once."""
    shown = short_money(amount, band.currency, band.period)
    annual = band.period == "annual" and band.currency != "INR"  # 'LPA' already says it
    return f"{shown} a year" if annual else shown


def _offer(metrics: MarketMetrics, band: SalaryBand | None) -> Finding:
    """What to offer: the median and typical range, or what to do when pay data is thin."""
    pay, relevant = metrics.pay, metrics.demand.relevant_count
    if band is None:
        stated = (
            f"only {pay.disclosed_count} of {relevant} ads state"
            if pay.disclosed_count
            else f"none of the {relevant} ads states"
        )
        text = (
            f"Pay data is thin: {stated} a salary. Set pay from your own recent offers, and "
            "state a range in the ad to stand out."
        )
        return Finding(key="bottom.offer", text=text, evidence_ids=pay.disclosed_ids)
    text = (
        f"Offer around {money(band, band.median)}: the typical pay range (middle half of "
        f"salaries) is {money(band, band.p25)} to {money(band, band.p75)}."
    )
    if caveat := _caveat(metrics, "pay"):
        text += f" {sentence(caveat)}"
    return Finding(key="bottom.offer", text=text, evidence_ids=pay.evidence_ids)


def _difficulty(metrics: MarketMetrics) -> Finding:
    """How hard, in the label's words, then what that means in practice (fixed text)."""
    outlook = metrics.outlook
    advice = implication(outlook.label, outlook.lean)
    label = describe_label(outlook.label, outlook.lean)
    text = advice if outlook.label is None else f"{label}. {advice}"
    return Finding(key="bottom.difficulty", text=text, evidence_ids=metrics.demand.evidence_ids)


def _lead(metrics: MarketMetrics, tiers: SkillTiers | None, recs: Recommendations) -> Finding:
    """The must-have skills, else the most asked-for ones, else the title and pay."""
    lead = (tiers.must_have or tiers.common)[:3] if tiers else []
    if tiers is None or not lead:
        text = (
            f"Lead the ad with a clear title ({recs.suggested_title}) and the pay range: too "
            "few ads list skills to rank them."
        )
        return Finding(key="bottom.lead", text=text)
    names = _listed([item.label for item in lead])
    counts = _listed([str(item.count) for item in lead])
    them = "it" if len(lead) == 1 else "them"
    text = (
        f"Lead the ad with {names}: {counts} of the {tiers.base} ads that list skills ask "
        f"for {them}."
    )
    if not tiers.must_have:
        text += " No skill appears in half the ads."
    if tiers.caveat:
        text += f" {sentence(tiers.caveat)}"
    return Finding(key="bottom.lead", text=text, evidence_ids=_ids(lead))


def bottom_line(metrics: MarketMetrics, recs: Recommendations) -> list[Finding]:
    """Three lines a recruiter reads first: what to offer, how hard, what to lead with."""
    return [
        _offer(metrics, recs.salary_band),
        _difficulty(metrics),
        _lead(metrics, recs.skill_tiers, recs),
    ]


def complete(brief: MarketBrief, metrics: MarketMetrics) -> MarketBrief:
    """The brief with every recruiter view filled in by the current code: on assembly, and
    again when a saved run is re-presented, so an older brief reads the same way."""
    recs = brief.recommendations.model_copy(
        update={"skill_tiers": skill_tiers(metrics), "channels": channel_finding(metrics)}
    )
    outlook = brief.hiring_outlook.model_copy(
        update={
            "implication": implication(brief.hiring_outlook.label, brief.hiring_outlook.lean),
            "caveat": OUTLOOK_CAVEAT,
        }
    )
    return brief.model_copy(
        update={
            "recommendations": recs,
            "hiring_outlook": outlook,
            "bottom_line": bottom_line(metrics, recs),
        }
    )


def scale_line(brief: MarketBrief) -> str:
    """'We read 96 job ads; Adzuna lists 201 live ads for this search.' The API total is
    named only when it is at least the sample, since below that it measures Adzuna's keyword
    match, not the market (CLAUDE.md, location scope)."""
    notes = brief.run_notes
    read = f"We read {notes.postings_analysed} job ads"
    total = notes.market_total
    if total is not None and total >= notes.postings_analysed:
        return f"{read}; Adzuna lists {total:,} live ads for this search."
    return f"{read}."


def _key_numbers(brief: MarketBrief, metrics: MarketMetrics) -> list[str]:
    demand, recs = metrics.demand, brief.recommendations
    lines = [scale_line(brief)]
    fresh = next((w for w in demand.posted_within if w.label == "last 14 days"), None)
    if fresh is not None and demand.dated_count:
        lines.append(
            f"{fresh.count} of {demand.dated_count} ({percent(fresh.share)}) went up in the "
            "last 14 days."
        )
    if band := recs.salary_band:
        caveat = _caveat(metrics, "pay")
        lines.append(
            f"{PAY_RANGE_LABEL}: {money(band, band.p25)} to {money(band, band.p75)}; median "
            f"{money(band, band.median)}, from {band.sample_size} salaries"
            + (f" ({caveat})." if caveat else ".")
        )
    pay = metrics.pay
    lines.append(
        f"{pay.disclosed_count} of {demand.relevant_count} ads ({percent(pay.disclosure_rate)}) "
        "state a salary."
    )
    if (tiers := recs.skill_tiers) and tiers.must_have:
        shown = _listed([f"{i.label} ({percent(i.share)})" for i in tiers.must_have])
        lines.append(f"Must-have skills (share of the ads that list skills): {shown}.")
    if recs.channels:
        lines.append(recs.channels.text.split(". ")[0].rstrip(".") + ".")
    return lines


def email_text(brief: MarketBrief, metrics: MarketMetrics) -> str:
    """A plain-text summary to paste into an email: the bottom line, the key numbers, the
    link (LINK, filled in by the browser) and the attribution Adzuna's terms ask for."""
    title = f"Talent market brief: {brief.role}, {brief.location}"
    when = f"{brief.generated_at.day} {brief.generated_at:%b %Y}"
    lines = [
        f"{title} ({when})",
        "",
        "Bottom line",
        *(f"- {line.text}" for line in brief.bottom_line),
        "",
        "Key numbers",
        *(f"- {line}" for line in _key_numbers(brief, metrics)),
        "",
        brief.hiring_outlook.caveat,
        "",
        f"Full brief: {LINK}",
    ]
    if "Adzuna" in brief.run_notes.source_split:
        lines.append("Jobs by Adzuna: https://www.adzuna.com")
    return "\n".join(lines) + "\n"


def _title_line(brief: MarketBrief, metrics: MarketMetrics) -> str:
    """The title with its level: the client's own, else a slot naming the market's level."""
    recs = brief.recommendations
    if not recs.title_note:
        return recs.suggested_title
    top = metrics.demand.dominant_seniority
    if top is None:
        return f"[Level] {recs.suggested_title}"
    level = level_name(top.label).lower()
    return f"[Level] {recs.suggested_title} (most competing ads that state a level are {level})"


def _skills_lines(tiers: SkillTiers | None) -> list[str]:
    if tiers is None or not (tiers.must_have or tiers.common):
        return ["Skills: [the skills you need]"]
    must = tiers.must_have or tiers.common[:2]
    extra = [i for i in [*tiers.common, *tiers.differentiators] if i not in must][:4]
    lines = [f"Must-have skills: {', '.join(i.label for i in must)}"]
    if extra:
        lines.append(f"Nice to have: {', '.join(i.label for i in extra)}")
    return lines


def ad_starter(brief: MarketBrief, metrics: MarketMetrics) -> str:
    """A job-ad template filled by code from the facts, with brackets where only the client
    knows the answer. Nothing in it is model wording."""
    band = brief.recommendations.salary_band
    pay = f"{money(band, band.p25)} to {money(band, band.p75)}" if band else "Competitive pay"
    lines = [
        _title_line(brief, metrics),
        f"Location: {brief.location} · Work mode: [on-site / hybrid / remote]",
        f"Pay: {pay}",
        *_skills_lines(brief.recommendations.skill_tiers),
        "",
        "[A few lines on the team, the work and why to join.]",
    ]
    return "\n".join(lines) + "\n"
