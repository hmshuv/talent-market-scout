"""The client-facing Markdown brief.

Why: a CSM forwards this as is, so it opens with the bottom line (what to offer, how hard,
what to lead the ad with), then reads top-down the way a hiring client asks questions (what's
the market, how hard is it, what should I do, what backs that) in plain words, and folds how
the brief was made into a closed section a reviewer opens. Deterministic templating keeps the
format stable and golden-testable.
"""

from __future__ import annotations

from collections.abc import Mapping

from scout.analysis.scoring import describe_label
from scout.brief.money import format_money, percent
from scout.brief.plain import PAY_RANGE_LABEL, plain_reason
from scout.brief.recruiter import scale_line
from scout.schemas import (
    Counted,
    HiringOutlook,
    Insight,
    MarketBrief,
    Posting,
    Recommendations,
    RunNotes,
    SkillTiers,
    TechnicalNotes,
)

EVIDENCE_LINKS = 3
"""Three example postings per insight let a client spot-check it without a wall of links."""


def _date(brief: MarketBrief) -> str:
    when = brief.generated_at
    return f"{when.day} {when:%b %Y}"


def _cell(text: str) -> str:
    """Table-safe text: a pipe would end the cell, a newline the row."""
    return " ".join(text.replace("|", "\\|").split())


def _link_text(text: str) -> str:
    return text.replace("[", "(").replace("]", ")")


ADZUNA_ATTRIBUTION = "[Jobs by Adzuna](https://www.adzuna.com)"
"""Adzuna's terms ask every page showing its data to credit it with this link."""
TOP_PUBLISHERS = 6
"""Enough to show the mix; the long tail is summed as 'others'."""


def source_split(notes: RunNotes) -> str:
    """'112 postings: 62 JSearch, 50 Adzuna, 9 duplicates removed'."""
    total = sum(notes.source_split.values())
    parts = [f"{count} {label}" for label, count in notes.source_split.items()]
    if notes.duplicates_removed:
        plural = "s" if notes.duplicates_removed > 1 else ""
        parts.append(f"{notes.duplicates_removed} duplicate{plural} removed")
    return f"{total} postings: {', '.join(parts)}" if parts else f"{total} postings"


def publisher_mix(notes: RunNotes) -> str:
    """'Adzuna 50, LinkedIn 20, Naukri 15 and 4 others (7)'."""
    ranked = list(notes.publishers.items())
    shown = [f"{name} {count}" for name, count in ranked[:TOP_PUBLISHERS]]
    rest = ranked[TOP_PUBLISHERS:]
    if rest:
        shown.append(f"{len(rest)} others ({sum(count for _, count in rest)})")
    return ", ".join(shown)


def _header(brief: MarketBrief, request_text: str) -> list[str]:
    return [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        f'**Request:** "{request_text}"  ',
        f"**Date:** {_date(brief)} · {scale_line(brief)}",
        *bottom_line_lines(brief),
        "",
        "## Summary",
        "",
        brief.summary,
    ]


def bottom_line_lines(brief: MarketBrief) -> list[str]:
    """The three lines a recruiter reads first; absent in a brief saved before them."""
    if not brief.bottom_line:
        return []
    return ["", "## Bottom line", "", *(f"- {line.text}" for line in brief.bottom_line)]


def _outlook(outlook: HiringOutlook) -> list[str]:
    label = describe_label(outlook.label, outlook.lean)
    reason = plain_reason(outlook.confidence_reason)
    return [
        "",
        f"## Hiring outlook: {label}",
        "",
        *([f"**What it means:** {outlook.implication}", ""] if outlook.implication else []),
        outlook.reason,
        "",
        f"Confidence: {outlook.confidence} ({reason}).",
        "",
        f"> {outlook.caveat}",
    ]


def _confidence(level: str, reason: str) -> str:
    """'Low confidence: based on only 7 salaries, so treat it as a rough guide' (italics)."""
    return f"_{level} confidence: {plain_reason(reason)}_" if reason else f"_{level} confidence_"


def _pay_line(recommendations: Recommendations, notes: RunNotes) -> str:
    band = recommendations.salary_band
    if band is None:
        gap = next((g for g in notes.data_gaps if g.startswith("pay")), "too few stated salaries")
        return f"Not reported: {plain_reason(gap)}. See run notes."
    values = (band.p25, band.median, band.p75)
    low, mid, high = (format_money(v, band.currency, band.period) for v in values)
    display = f"{band.currency} " if notes.display_currency == band.currency else ""
    return (
        f"{display}{low} to {high}; median {mid}, from {band.sample_size} stated salaries "
        f"({percent(band.disclosure_rate)} of ads state pay). "
        f"{_confidence(band.confidence, band.confidence_reason)}"
    )


def _tier(name: str, items: list[Counted]) -> list[str]:
    shown = ", ".join(f"{item.label} ({percent(item.share)})" for item in items)
    return [f"  - {name}: {shown}"] if items else []


def skill_tier_lines(recs: Recommendations) -> list[str]:
    """Must-have, common and differentiating skills, with the share each is asked for."""
    tiers: SkillTiers | None = recs.skill_tiers
    if tiers is None:
        return ["- **Skills:** Not reported: too few ads list skills. See run notes."]
    confidence = (
        f" {_confidence(recs.lead_skills_confidence, recs.lead_skills_reason)}"
        if recs.lead_skills_confidence
        else ""
    )
    return [
        f"- **Skills** (share of the {tiers.base} ads that list skills):{confidence}",
        *_tier("Must-have", tiers.must_have),
        *_tier("Common", tiers.common),
        *_tier("Differentiators", tiers.differentiators),
    ]


def recommendation_lines(brief: MarketBrief) -> list[str]:
    """The recommendations as Markdown bullets (brief.md and the UI show the same text)."""
    recs = brief.recommendations
    tips = [f"  - {tip.text} _({tip.posting_count} ads)_" for tip in recs.ad_tips]
    return [
        f"- **Title to advertise:** {recs.suggested_title}"
        + (f"; {recs.title_note}" if recs.title_note else ""),
        f"- **{PAY_RANGE_LABEL}:** {_pay_line(recs, brief.run_notes)}",
        *skill_tier_lines(recs),
        *(
            ["- **Skill areas:** " + ", ".join(dict.fromkeys(recs.skill_categories.values()))]
            if recs.skill_categories
            else []
        ),
        *([f"- **Where competitors advertise:** {recs.channels.text}"] if recs.channels else []),
        *(["- **Job ad tips:**", *tips] if tips else []),
    ]


def _recommendations(brief: MarketBrief) -> list[str]:
    return ["", "## Recommendations", "", *recommendation_lines(brief)]


def _insight_table(insights: list[Insight]) -> list[str]:
    rows = [
        f"| {i} | {insight.dimension.capitalize()} | {_cell(insight.statement)} | "
        f"{insight.confidence} | {insight.posting_count} |"
        for i, insight in enumerate(insights, start=1)
    ]
    return [
        "",
        "## Insights",
        "",
        "| # | Dimension | Insight | Confidence | Ads |",
        "|---|---|---|---|---|",
        *rows,
    ]


def public_url(posting: Posting) -> str | None:
    """The link a client may follow. Adzuna's redirect links carry tracking parameters
    (including the app id) and the bare details URL opens the same ad; other sources' query
    strings can identify the job (Indeed's '?jk='), so they are kept."""
    if not posting.url or posting.source != "adzuna":
        return posting.url
    return posting.url.split("?", 1)[0]


def _posting_link(posting: Posting) -> str:
    company = f", {posting.company}" if posting.company else ""
    text = _link_text(f"{posting.title}{company}")
    url = public_url(posting)
    return f"[{text}]({url})" if url else text


def _evidence_line(index: int, insight: Insight, postings: Mapping[str, Posting]) -> list[str]:
    known = [postings[pid] for pid in insight.evidence_ids if pid in postings]
    links = "; ".join(_posting_link(p) for p in known[:EVIDENCE_LINKS])
    more = len(insight.evidence_ids) - min(len(known), EVIDENCE_LINKS)
    sample = f"{links} and {more} more" if more > 0 else links
    lines = [f"{index}. **{insight.statement}**"]
    if insight.source == "api_count":
        lines.append(f"   Total reported by {insight.query}.")
        sample = f"Ads we read: {sample}"
    lines.append(f"   {sample}." if sample else "   No ads.")
    lines.append(f"   Confidence {insight.confidence}: {plain_reason(insight.confidence_reason)}.")
    return lines


def _evidence(brief: MarketBrief, postings: Mapping[str, Posting]) -> list[str]:
    lines = ["", "## Evidence", ""]
    for i, insight in enumerate(brief.insights, start=1):
        lines += _evidence_line(i, insight, postings)
    return lines


def _bullets(title: str, items: list[str]) -> list[str]:
    return [f"**{title}:**", *(f"- {item}" for item in items), ""] if items else []


def _posting_counts(notes: RunNotes) -> str:
    """'109 fetched, 107 distinct (1 returned by more than one search, 1 cross-source
    duplicate); 87 name the role's key word in their title; 96 are this role on reading the ad'.

    Why each clause: fetched counts a posting once per search that returned it, so both
    kinds of removal are named or the totals look inconsistent; the title match is only a
    pre-check, and the model, reading the whole ad, may keep more postings than it matched.
    """
    repeats = notes.postings_fetched - notes.postings_after_dedupe - notes.duplicates_removed
    removed = []
    if repeats > 0:
        removed.append(f"{repeats} returned by more than one search")
    if notes.duplicates_removed:
        plural = "s" if notes.duplicates_removed > 1 else ""
        removed.append(f"{notes.duplicates_removed} cross-source duplicate{plural}")
    detail = f" ({', '.join(removed)})" if removed else ""
    return (
        f"{notes.postings_fetched} fetched, {notes.postings_after_dedupe} distinct{detail}; "
        f"{notes.postings_relevant_by_title} name the role's key word in their title; "
        f"{notes.postings_analysed} are this role on reading the ad"
    )


def run_notes_lines(notes: RunNotes) -> list[str]:
    """What a client must read to trust the figures: caveats and what could not be
    reported (brief.md and the UI show the same text). The rest is in made_lines."""
    lines = [
        *_bullets("Caveats", notes.warnings),
        *_bullets("Not enough data to report", [plain_reason(g) for g in notes.data_gaps]),
    ]
    return lines or ["No caveats: every figure had enough data.", ""]


def made_lines(notes: RunNotes) -> list[str]:
    """How this brief was made: the counts, sources, questions, searches and assumptions a
    reviewer checks, folded away from the client (brief.md and the UI show the same text)."""
    steps = notes.broaden_attempts
    broadened = f"; the search was broadened {steps} time(s) to find enough" if steps else ""
    counts = f"{_posting_counts(notes)}{broadened}."
    questions = [f"{qa.question} — {qa.answer}" for qa in notes.questions_asked]
    return [
        f"**Postings:** {counts}",
        "",
        f"**Sources:** {source_split(notes)}.",
        "",
        *([f"**Publishers:** {publisher_mix(notes)}.", ""] if notes.publishers else []),
        *_bullets("Questions asked", questions),
        *_bullets("Plan edits", notes.plan_edits),
        *_bullets("Searches run", notes.searches),
        *_bullets("Assumptions", notes.assumptions),
    ]


def technical_lines(tech: TechnicalNotes) -> list[str]:
    """How the run was served: replay, models, cache (brief.md folds it; the UI too)."""
    return [
        *_bullets("Notes", tech.notes),
        *_bullets("Models skipped until their quota resets", tech.models_out_of_quota),
        *_bullets("Models used", list(dict.fromkeys(tech.models_used))),
        *_bullets("Search calls", tech.queries_run),
        f"Extractions read from cache: {tech.extraction_cache_hits}.",
    ]


def _run_notes(notes: RunNotes) -> list[str]:
    """Client caveats, then how the brief was made, collapsed: in any Markdown viewer that
    renders HTML a reviewer opens it, a client reading a forwarded brief need not."""
    return [
        "",
        "## Run notes",
        "",
        *run_notes_lines(notes),
        "<details>",
        "<summary>How this brief was made</summary>",
        "",
        *made_lines(notes),
        "**Technical details**",
        "",
        *technical_lines(notes.technical),
        "",
        "</details>",
    ]


def render_markdown(brief: MarketBrief, postings: Mapping[str, Posting], request_text: str) -> str:
    """The whole brief as Markdown, run notes last."""
    lines = [
        *_header(brief, request_text),
        *_outlook(brief.hiring_outlook),
        *_recommendations(brief),
        *_insight_table(brief.insights),
        *_evidence(brief, postings),
        *_run_notes(brief.run_notes),
        *_footer(brief.run_notes),
    ]
    return "\n".join(lines).rstrip() + "\n"


def _footer(notes: RunNotes) -> list[str]:
    """The attribution each source's terms require, whenever its data is in the brief."""
    return ["", "---", "", ADZUNA_ATTRIBUTION] if "Adzuna" in notes.source_split else []
