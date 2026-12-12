"""Ad tips: advice for the client's job ad, each triggered by a fixed rule over the metrics.

Why: Joveo optimises job ads, so a brief should end in actions an ad can take. Each rule
reads computed metrics, cites its figure and the postings behind it, and fires only past a
stated threshold, so the same market always yields the same advice. The write_brief model may
reword a tip but cannot add one (scout.brief.validate checks the tip keys and their figures).
"""

from __future__ import annotations

from scout.analysis.coverage import MIN_POSTINGS_WITH_DATA
from scout.brief.money import percent
from scout.schemas import AdTip, Counted, MarketMetrics

SHOW_SALARY_BELOW = 0.40
"""If fewer than 40% of competing ads state pay, a stated range is a differentiator."""
STATE_WORK_MODE_ABOVE = 0.70
"""If over 70% of ads are silent on work mode, saying it answers a question others leave open."""
LEVEL_IN_TITLE_FROM = 0.60
"""The dominant-seniority threshold (scout.analysis.demand): most ads target one level."""
FRESH_ABOVE = 0.50
"""Over half the ads posted in 14 days means new ads keep arriving and push older ones down."""
FRESH_WINDOW = "last 14 days"
LEVEL_WORDS = {"mid": "Mid-level"}


def _tip(key: str, text: str, ids: list[str]) -> AdTip:
    return AdTip(key=key, text=text, posting_count=len(ids), evidence_ids=ids)


def _show_salary(metrics: MarketMetrics) -> AdTip | None:
    demand, pay = metrics.demand, metrics.pay
    if not demand.relevant_count or pay.disclosure_rate >= SHOW_SALARY_BELOW:
        return None
    disclosed = set(pay.disclosed_ids)
    silent = [pid for pid in demand.evidence_ids if pid not in disclosed]
    share = percent(len(silent) / demand.relevant_count)
    return _tip(
        "tip.show_salary",
        f"Show the salary range in the ad: {share} of competing postings "
        f"({len(silent)} of {demand.relevant_count}) don't, so a stated range stands out.",
        silent,
    )


def _state_work_mode(metrics: MarketMetrics) -> AdTip | None:
    demand = metrics.demand
    silent = next((item for item in demand.work_mode_mix if item.label == "any"), None)
    if silent is None or not demand.relevant_count or silent.share <= STATE_WORK_MODE_ABOVE:
        return None
    return _tip(
        "tip.state_work_mode",
        f"State the work mode (on-site, hybrid or remote): {percent(silent.share)} of competing "
        f"postings ({silent.count} of {demand.relevant_count}) don't say.",
        silent.evidence_ids,
    )


def _level_in_title(metrics: MarketMetrics, role: str) -> AdTip | None:
    top: Counted | None = metrics.demand.dominant_seniority
    stated = sum(i.count for i in metrics.demand.seniority_mix if i.label != "any")
    if top is None or top.share < LEVEL_IN_TITLE_FROM or stated < MIN_POSTINGS_WITH_DATA:
        return None
    level = LEVEL_WORDS.get(top.label, top.label.capitalize())
    return _tip(
        "tip.level_in_title",
        f"Put the level in the title, e.g. '{level} {role}': {top.label} roles are "
        f"{percent(top.share)} of the postings that state a level ({top.count} of {stated}).",
        top.evidence_ids,
    )


def _post_soon(metrics: MarketMetrics) -> AdTip | None:
    demand = metrics.demand
    window = next((c for c in demand.posted_within if c.label == FRESH_WINDOW), None)
    if window is None or demand.dated_count < MIN_POSTINGS_WITH_DATA:
        return None
    if window.share <= FRESH_ABOVE:
        return None
    return _tip(
        "tip.post_soon",
        f"Post soon and refresh the ad weekly: {percent(window.share)} of postings "
        f"({window.count} of {demand.dated_count}) went up in the {FRESH_WINDOW}, so newer ads "
        "quickly push older ones down.",
        window.evidence_ids,
    )


def ad_tips(metrics: MarketMetrics, role: str) -> list[AdTip]:
    """Every tip whose rule fires, in a fixed order: pay, work mode, title, timing."""
    tips = [
        _show_salary(metrics),
        _state_work_mode(metrics),
        _level_in_title(metrics, role),
        _post_soon(metrics),
    ]
    return [tip for tip in tips if tip is not None]
