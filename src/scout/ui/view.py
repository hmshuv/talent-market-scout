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
from scout.brief.facts import ranked_skills
from scout.brief.markdown import source_split
from scout.brief.money import format_money, percent
from scout.schemas import MarketBrief, MarketMetrics, SearchPlan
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
    "compute_metrics": 4,
    "write_brief": 5,
    "render": 5,
    "stop": 0,
}
"""Which step of the stepper each node belongs to."""
PAUSE_STEP = {"clarify": 1, "approve_plan": 2}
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


def _volume_tile(brief: MarketBrief, metrics: MarketMetrics) -> Tile:
    notes = brief.run_notes
    listed = f"; {notes.market_total} listed on Adzuna" if notes.market_total else ""
    split = source_split(notes) if notes.source_split else ""
    return Tile("Relevant postings", str(metrics.demand.relevant_count), f"{split}{listed}")


def _freshness_tile(metrics: MarketMetrics) -> Tile:
    window = next((w for w in metrics.demand.posted_within if "14" in w.label), None)
    if window is None or not metrics.demand.dated_count:
        return Tile("Posted in the last 14 days", "n/a", "no posting dates")
    caption = f"{window.count} of {metrics.demand.dated_count} dated postings"
    return Tile("Posted in the last 14 days", percent(window.share), caption)


def _pay_tile(brief: MarketBrief, metrics: MarketMetrics) -> Tile:
    band, pay = brief.recommendations.salary_band, metrics.pay
    if band is None:
        stated = f"{pay.disclosed_count} of {metrics.demand.relevant_count} postings state pay"
        return Tile("Median annual pay", "Not enough data", stated)
    middle = f"{format_money(band.p25, band.currency)} to {format_money(band.p75, band.currency)}"
    coverage = metrics.coverage.get("pay")
    thin = f"; {coverage.caveat}" if coverage is not None and coverage.caveat else ""
    caption = f"middle 50% {middle}; {band.sample_size} stated salaries{thin}"
    return Tile("Median annual pay", format_money(band.median, band.currency), caption)


def _skill_tile(metrics: MarketMetrics) -> Tile:
    coverage = metrics.coverage.get("skills")
    ranked = ranked_skills(metrics.skills)
    if coverage is None or not coverage.eligible or not ranked:
        return Tile("Top skill", "Not enough data", "too few postings list skills")
    top, base = ranked[0], metrics.skills.with_skills_count
    noun = "full-text postings" if metrics.skills.basis == "full_text" else "postings"
    return Tile("Top skill", top.label, f"in {top.count} of {base} {noun} that list skills")


def _conversion_tile(metrics: MarketMetrics) -> list[Tile]:
    """Intern searches only: how many postings mention a PPO or full-time conversion."""
    conversion = metrics.conversion
    if conversion is None or not conversion.analysed_count:
        return []
    item, n = conversion.mentions, conversion.analysed_count
    noun = "full-text postings" if conversion.basis == "full_text" else "postings"
    return [Tile("Mention a PPO", percent(item.share), f"{item.count} of {n} {noun}")]


def tiles(brief: MarketBrief, metrics: MarketMetrics) -> list[Tile]:
    """Headline figures: how many, how fresh, what it pays, what it asks for, and for an
    intern search how many postings mention a PPO."""
    return [
        _volume_tile(brief, metrics),
        _freshness_tile(metrics),
        _pay_tile(brief, metrics),
        _skill_tile(metrics),
        *_conversion_tile(metrics),
    ]


# ---------------------------------------------------------------------------
# Chart data (one row per mark; the app draws them with Altair)
# ---------------------------------------------------------------------------
Rows = list[dict[str, Any]]


def skill_rows(metrics: MarketMetrics) -> Rows:
    """The skills the brief may name, with their share of skill-listing postings."""
    coverage = metrics.coverage.get("skills")
    if coverage is None or not coverage.eligible:
        return []
    return [
        {"skill": item.label, "postings": item.count, "share": item.share}
        for item in ranked_skills(metrics.skills)
    ]


def freshness_rows(metrics: MarketMetrics) -> Rows:
    return [
        {"window": w.label, "postings": w.count, "share": w.share}
        for w in metrics.demand.posted_within
    ]


def employer_rows(metrics: MarketMetrics) -> Rows:
    """Employers with 2+ postings only: one ad is not a hiring pattern."""
    return [
        {"employer": item.label, "postings": item.count}
        for item in repeat_employers(metrics.demand)[:5]
    ]


def pay_rows(metrics: MarketMetrics) -> Rows:
    pay = metrics.pay
    coverage = metrics.coverage.get("pay")
    if pay.median is None or pay.p25 is None or pay.p75 is None:
        return []
    if coverage is None or not coverage.eligible:
        return []
    return [
        {"figure": "Lower quartile", "annual": pay.p25},
        {"figure": "Median", "annual": pay.median},
        {"figure": "Upper quartile", "annual": pay.p75},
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
