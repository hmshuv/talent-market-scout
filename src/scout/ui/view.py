"""What the web UI shows, computed without the UI framework so it is typed and tested.

Why: the Streamlit script should only lay things out. Every figure it displays comes from
MarketMetrics or the MarketBrief, formatted by the same helpers as brief.md, so the screen
and the file never disagree.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from scout.analysis.coverage import repeat_employers
from scout.analysis.scoring import skills_confidence
from scout.brief.assemble import salary_band
from scout.brief.facts import MIN_SKILL_MENTIONS, build_facts, ranked_skills
from scout.brief.money import pay_noun, percent, short_money
from scout.brief.recruiter import COMMON_FROM, MUST_HAVE_FROM, channel_finding
from scout.knowledge import entries
from scout.schemas import Confidence, Counted, FetchedAd, MarketMetrics, RunNotes, SearchPlan
from scout.ui.runner import Pause

STEPS = ("Request", "Questions", "Plan", "Search", "Analysis", "Brief")
NODE_STEP = {
    "intake": 0,
    "clarify": 1,
    "plan": 2,
    "approve_plan": 2,
    "fetch": 3,
    "broaden": 3,
    "analyse_batch": 4,
    "merge": 4,
    "analysis_failed": 4,
    "compute_metrics": 4,
    "write_brief": 5,
    "render": 5,
    "stop": 0,
}
"""Which step of the stepper each node belongs to."""
PAUSE_STEP = {"clarify": 1, "approve_plan": 2, "analysis_failed": 4}
StepState = Literal["done", "current", "todo", "skipped"]
BadgeColour = Literal["green", "orange", "red", "gray", "blue"]
OUTLOOK_COLOURS: dict[str, BadgeColour] = {
    "Favourable": "green",
    "Competitive": "orange",
    "Hard to fill": "red",
}
CONFIDENCE_COLOURS: dict[str, BadgeColour] = {"High": "green", "Medium": "orange", "Low": "gray"}


def current_step(values: Mapping[str, Any], pause: Pause | None, last_node: str | None) -> int:
    """The stepper position: the pause's step, the finished brief, or the last node seen."""
    if pause is not None:
        return PAUSE_STEP.get(pause.kind, 0)
    if values.get("brief") is not None:
        return len(STEPS) - 1
    return NODE_STEP.get(last_node or "", 0)


def step_states(
    values: Mapping[str, Any], pause: Pause | None, nodes: Sequence[str]
) -> list[StepState]:
    """Each stepper step from the nodes that actually ran (the run's progress events).

    A step a node ran in is done; the step running or paused is current; a step the run
    passed without entering (no questions needed) is skipped, as is every step after a stop;
    the rest are to do. Why history, not the latest state: the state says where a run is,
    not which steps it went through.
    """
    reached = {NODE_STEP[node] for node in nodes if node in NODE_STEP and node != "stop"}
    if "stop_notice" in values:
        return ["done" if i in reached or i == 0 else "skipped" for i in range(len(STEPS))]
    finished = values.get("brief") is not None
    current = len(STEPS) if finished else current_step(values, pause, nodes[-1] if nodes else None)
    return [
        "current" if i == current
        else "todo" if i > current
        else "done" if i in reached
        else "skipped"
        for i in range(len(STEPS))
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# The plan card
# ---------------------------------------------------------------------------
def plan_changes(plan: SearchPlan, form: Mapping[str, Any]) -> dict[str, Any]:
    """The fields the user changed, ready to resume approve_plan with (empty = approve).

    Title variants arrive as one comma-separated string; everything else as typed values.
    The node validates the edited plan as a whole, so nothing is checked twice here.
    """
    edited = dict(form)
    if isinstance(edited.get("title_variants"), str):
        edited["title_variants"] = [
            part.strip() for part in edited["title_variants"].split(",") if part.strip()
        ]
    current = plan.model_dump()
    return {key: value for key, value in edited.items() if current.get(key) != value}


# ---------------------------------------------------------------------------
# Headline tiles
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Tile:
    label: str
    value: str
    caption: str
    evidence_ids: tuple[str, ...] = ()
    """The postings behind the value, so a client can open them from the tile."""
    confidence: Confidence | None = None
    """Shown only when below High: a firm figure needs no badge, a thin one must say so."""


def _flag(level: Confidence) -> Confidence | None:
    return None if level == "High" else level


def _volume_tile(metrics: MarketMetrics, notes: RunNotes | None) -> Tile:
    """How many ads were read; Adzuna's own total only when it is at least the sample (below
    that it measures Adzuna's keyword match, not the market). ``notes`` is unused: the tile
    reads the same before and after the brief exists."""
    demand = metrics.demand
    total = demand.market_size
    caption = (
        f"Adzuna lists {total:,} live ads for this search"
        if total is not None and total >= demand.relevant_count
        else "from the job sites we searched"
    )
    return Tile(
        "Job ads read",
        str(demand.relevant_count),
        caption,
        tuple(demand.evidence_ids),
        _flag(metrics.confidence["demand"].level),
    )


def _freshness_tile(metrics: MarketMetrics) -> Tile:
    window = next((w for w in metrics.demand.posted_within if "14" in w.label), None)
    if window is None or not metrics.demand.dated_count:
        return Tile("Posted in the last 14 days", "n/a", "no posting dates")
    caption = f"{window.count} of {metrics.demand.dated_count} ads with a date"
    return Tile(
        "Posted in the last 14 days",
        percent(window.share),
        caption,
        tuple(window.evidence_ids),
        _flag(metrics.confidence["demand"].level),
    )


def _pay_tile(metrics: MarketMetrics) -> Tile:
    band, pay = salary_band(metrics), metrics.pay
    label = f"Median {pay_noun(pay.period)}"
    if band is None:
        stated = f"{pay.disclosed_count} of {metrics.demand.relevant_count} ads state pay"
        return Tile(label, "Not enough data", stated, tuple(pay.disclosed_ids))
    # Short figures ('₹14.5 LPA'): a tile is a glance; the brief spells out the full amounts.
    # The label names the period ('Median monthly stipend'), so the figures don't repeat it.
    low, high = (
        short_money(v, band.currency, band.period, per=False) for v in (band.p25, band.p75)
    )
    middle = f"{low} to {high}"
    coverage = metrics.coverage.get("pay")
    thin = "; treat it as a rough guide" if coverage is not None and coverage.caveat else ""
    caption = f"typical range {middle}; {plural(band.sample_size, 'stated salary')}{thin}"
    value = short_money(band.median, band.currency, band.period, per=False)
    ids = tuple(pay.evidence_ids)
    return Tile(label, value, caption, ids, _flag(band.confidence))


def _skill_tile(metrics: MarketMetrics) -> Tile:
    coverage = metrics.coverage.get("skills")
    ranked = ranked_skills(metrics.skills)
    if coverage is None or not coverage.eligible or not ranked:
        return Tile("Top skill", "Not enough data", "too few ads list skills")
    top, base = ranked[0], metrics.skills.with_skills_count
    caption = f"in {top.count} of {base} ads that list skills{_full_ads(metrics)}"
    level = skills_confidence(metrics.skills, top).level
    return Tile("Top skill", top.label, caption, tuple(top.evidence_ids), _flag(level))


def _conversion_tile(metrics: MarketMetrics) -> list[Tile]:
    """Intern searches only: how many postings mention a PPO or full-time conversion."""
    conversion = metrics.conversion
    if conversion is None or not conversion.analysed_count:
        return []
    item, n = conversion.mentions, conversion.analysed_count
    noun = "ads we could read in full" if conversion.basis == "full_text" else "ads"
    caption = f"{item.count} of {n} {noun}"
    return [Tile("Mention a PPO", percent(item.share), caption, tuple(item.evidence_ids))]


def tiles(metrics: MarketMetrics, notes: RunNotes | None = None) -> list[Tile]:
    """Headline figures: how many, how fresh, what it pays, what it asks for, and for an
    intern search how many postings mention a PPO. Notes add the source split once the brief
    exists; before that (metrics streamed mid-run) the tiles are already complete."""
    return [
        _volume_tile(metrics, notes),
        _freshness_tile(metrics),
        _pay_tile(metrics),
        _skill_tile(metrics),
        *_conversion_tile(metrics),
    ]


def plural(count: int, noun: str) -> str:
    """'1 stated salary', '7 stated salaries', '2 postings': counts read naturally."""
    if count == 1:
        return f"1 {noun}"
    word = f"{noun[:-1]}ies" if noun.endswith("y") and noun[-2:-1] not in "aeiou" else f"{noun}s"
    return f"{count} {word}"


# ---------------------------------------------------------------------------
# Pay strip
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StripMark:
    label: str
    value: str
    at: float
    """Position along the strip, 0 (lowest salary) to 100 (highest), computed here."""
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class PayStrip:
    """Min and max at the ends, the typical range (middle half of salaries) shaded, a median
    marker, and the same facts as one sentence for screen readers."""

    title: str
    """'Annual pay', or 'Monthly stipend' for an intern search."""
    marks: tuple[StripMark, ...]
    band: tuple[float, float]
    description: str


def _at(value: float, low: float, high: float) -> float:
    return 50.0 if high == low else round(100 * (value - low) / (high - low), 1)


def pay_strip(metrics: MarketMetrics) -> PayStrip | None:
    """The salary distribution on one line; None below the pay floor or without a range."""
    band, pay = salary_band(metrics), metrics.pay
    if band is None or pay.minimum is None or pay.maximum is None:
        return None
    low, high = pay.minimum, pay.maximum
    points = (
        ("Lowest", low, pay.minimum_ids),
        ("Typical range from", band.p25, pay.evidence_ids),
        ("Median", band.median, pay.evidence_ids),
        ("Typical range to", band.p75, pay.evidence_ids),
        ("Highest", high, pay.maximum_ids),
    )
    marks = tuple(
        StripMark(
            label, short_money(value, band.currency, band.period), _at(value, low, high), tuple(ids)
        )
        for label, value, ids in points
    )
    lowest, p25, median, p75, highest = (mark.value for mark in marks)
    coverage = metrics.coverage.get("pay")
    caveat = f" ({coverage.caveat})" if coverage is not None and coverage.caveat else ""
    title = pay_noun(band.period).capitalize()
    description = (
        f"{title} from {plural(band.sample_size, 'stated salary')}{caveat}: lowest {lowest}, "
        f"typical range (middle half of salaries) {p25} to {p75}, median {median}, "
        f"highest {highest}."
    )
    return PayStrip(title, marks, (marks[1].at, marks[3].at), description)


# ---------------------------------------------------------------------------
# Skills chart
# ---------------------------------------------------------------------------
CHART_SKILLS = 10
"""Bars drawn; more skills turn the chart into a list nobody reads, so they fold away."""


Tier = Literal["Must-have", "Common", "Differentiator"]


@dataclass(frozen=True)
class SkillBar:
    label: str
    count: int
    share: float
    category: str
    evidence_ids: tuple[str, ...]
    tier: Tier = "Differentiator"
    """By share of the ads that list skills, on the same cut-offs as the brief's tiers."""


@dataclass(frozen=True)
class SkillChart:
    bars: tuple[SkillBar, ...]
    more: tuple[SkillBar, ...]
    """Ranked skills past the top 10, and single mentions: listed under '+N more'."""
    base: str
    """What a share is of: 'of 22 ads that list skills'."""


def skill_chart(metrics: MarketMetrics) -> SkillChart | None:
    """The top 10 skills asked for by 2+ postings as bars, the rest folded; None while
    skills are a data gap."""
    coverage = metrics.coverage.get("skills")
    if coverage is None or not coverage.eligible:
        return None
    skills = metrics.skills
    shown = [s for s in skills.top_skills if s.count >= MIN_SKILL_MENTIONS][:CHART_SKILLS]
    rest = [s for s in skills.top_skills if s not in shown]
    return SkillChart(
        tuple(_bar(item) for item in shown),
        tuple(_bar(item) for item in rest),
        f"of {skills.with_skills_count} ads that list skills{_full_ads(metrics)}",
    )


def _full_ads(metrics: MarketMetrics) -> str:
    """Say when skill shares are counted over full-text ads only (analysis/skill_stats)."""
    return " (full ads only)" if metrics.skills.basis == "full_text" else ""


def tier_of(share: float) -> Tier:
    if share >= MUST_HAVE_FROM:
        return "Must-have"
    return "Common" if share >= COMMON_FROM else "Differentiator"


def _bar(item: Counted) -> SkillBar:
    category = entries("skills").get(item.label, {}).get("category", "Other")
    return SkillBar(
        item.label, item.count, item.share, category, tuple(item.evidence_ids), tier_of(item.share)
    )


# ---------------------------------------------------------------------------
# Where competitors advertise
# ---------------------------------------------------------------------------
CHART_CHANNELS = 6
"""Boards drawn; the long tail of one-ad boards is summed in the note."""


@dataclass(frozen=True)
class ChannelChart:
    headline: str
    """'Competitors advertise mostly on LinkedIn (30%) and Naukri (20%), ...', scope stated."""
    bars: tuple[Counted, ...]
    """Boards by ads carried, largest first; share of the ads whose board is named."""
    evidence_ids: tuple[str, ...]


def channel_chart(metrics: MarketMetrics) -> ChannelChart | None:
    """The board mix behind the brief's channel line; None while it is a data gap."""
    finding, channels = channel_finding(metrics), metrics.channels
    if finding is None or channels is None:
        return None
    bars = tuple(channels.boards[:CHART_CHANNELS])
    return ChannelChart(finding.text, bars, tuple(finding.evidence_ids))


# ---------------------------------------------------------------------------
# Changes since the previous brief
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Change:
    text: str
    evidence_ids: tuple[str, ...]


def changes(metrics: MarketMetrics) -> list[Change]:
    """The dated comparison with the previous run of this profile, exactly as the brief's
    trend facts state it; empty on a first run."""
    return [
        Change(fact.text, tuple(fact.evidence_ids))
        for key, fact in build_facts(metrics).items()
        if key.startswith("trend.")
    ]


# ---------------------------------------------------------------------------
# Chart data (one row per mark; the app draws them with Altair)
# ---------------------------------------------------------------------------
Rows = list[dict[str, Any]]


def skill_rows(metrics: MarketMetrics) -> Rows:
    """The charted skills, with their share of skill-listing postings."""
    chart = skill_chart(metrics)
    if chart is None:
        return []
    return [{"skill": bar.label, "postings": bar.count, "share": bar.share} for bar in chart.bars]


def freshness_rows(metrics: MarketMetrics) -> Rows:
    return [
        {"window": w.label, "postings": w.count, "share": w.share}
        for w in metrics.demand.posted_within
    ]


@dataclass(frozen=True)
class EmployerChart:
    bars: tuple[Counted, ...]
    """Up to 5 employers with 2+ postings, largest first, each with its evidence."""
    note: str | None
    """Why there are no bars: 'No named employers' or a fragmented-hiring line."""


def employer_chart(metrics: MarketMetrics) -> EmployerChart:
    """Employers with 2+ postings only: one ad is not a hiring pattern, so a list of 1s
    becomes one line saying hiring is fragmented."""
    demand = metrics.demand
    bars = tuple(repeat_employers(demand)[:5])
    if bars:
        return EmployerChart(bars, None)
    if not demand.unique_employers:
        return EmployerChart((), "No named employers.")
    named = plural(demand.unique_employers, "employer")
    return EmployerChart((), f"{named}, none with more than one posting (fragmented hiring).")


def employer_rows(metrics: MarketMetrics) -> Rows:
    return [
        {"employer": item.label, "postings": item.count} for item in employer_chart(metrics).bars
    ]


def pay_rows(metrics: MarketMetrics) -> Rows:
    strip = pay_strip(metrics)
    if strip is None:
        return []
    pay = metrics.pay
    values = (pay.minimum, pay.p25, pay.median, pay.p75, pay.maximum)
    per_year = 12 if pay.period == "monthly" else 1  # stipends are charted per month
    return [
        {"figure": mark.label, "pay": round(value / per_year)}
        for mark, value in zip(strip.marks, values, strict=True)
        if value is not None
    ]


# ---------------------------------------------------------------------------
# Insight evidence and the graph diagram
# ---------------------------------------------------------------------------
def evidence_links(ids: Sequence[str], evidence: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Markdown links for the postings behind an insight, in its order."""
    links = []
    for pid in ids:
        item = evidence.get(pid)
        if item is None:
            continue
        company = f", {item['company']}" if item.get("company") else ""
        text = f"{item['title']}{company}".replace("[", "(").replace("]", ")")
        links.append(f"[{text}]({item['url']})" if item.get("url") else text)
    return links


def ad_markdown(ad: FetchedAd) -> str:
    """'[Developer Advocate](https://...) · Ericsson · Stockholm': linked when a URL exists.

    Square brackets are escaped: a title like 'Analyst [Remote]' would otherwise break the
    link syntax.
    """
    title = ad.title.replace("[", "\\[").replace("]", "\\]")
    head = f"[{title}]({ad.url})" if ad.url else title
    return " · ".join(part for part in (head, ad.company, ad.location) if part)


def graph_dot(graph: Any) -> str:
    """The compiled graph as Graphviz DOT: dashed edges are routing decisions."""
    drawable = graph.get_graph()
    lines = [
        "digraph scout {",
        "  rankdir=TB; node [shape=box, style=rounded, fontname=Helvetica];",
    ]
    for node in drawable.nodes:
        shape = ', shape=circle, label=""' if node in ("__start__", "__end__") else ""
        lines.append(f'  "{node}" [id="{node}"{shape}];')
    for edge in drawable.edges:
        style = " [style=dashed]" if edge.conditional else ""
        lines.append(f'  "{edge.source}" -> "{edge.target}"{style};')
    return "\n".join([*lines, "}"])
