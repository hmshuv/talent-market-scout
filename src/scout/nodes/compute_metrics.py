"""compute_metrics node: compute every number in the brief in Python, each with its evidence ids.

Why: the LLM never does arithmetic; this node is the only source of figures. It calls the
pure functions in scout.analysis, assigns confidence by code and scores the hiring outlook.
"""

from __future__ import annotations

from typing import Any

from scout.analysis.coverage import cap, metric_coverage
from scout.analysis.demand import AGE_ASSUMPTION, demand_metrics
from scout.analysis.salary import ASSUMPTIONS as PAY_ASSUMPTIONS
from scout.analysis.salary import pay_metrics
from scout.analysis.scoring import (
    demand_confidence,
    hiring_outlook,
    pay_confidence,
    skills_confidence,
)
from scout.analysis.skill_stats import TRUNCATION_ASSUMPTION, skill_metrics
from scout.nodes.intake import CURRENCY_BY_COUNTRY
from scout.progress import report
from scout.schemas import MarketMetrics
from scout.state import ScoutState


def run_currency(state: ScoutState) -> str:
    """The searched country's currency: the approved plan's country decides, since an edit
    or a broadening step may differ from the original request."""
    plan = state.get("plan")
    if plan is not None:
        return CURRENCY_BY_COUNTRY[plan.country_code]
    return state["request"].currency or "INR"


def build_metrics(state: ScoutState) -> tuple[MarketMetrics, list[str]]:
    postings = state.get("postings", {})
    extractions = state.get("extractions", {})
    demand = demand_metrics(
        postings, extractions, state.get("market_size"), state.get("market_query")
    )
    pay, warnings = pay_metrics(postings, extractions, run_currency(state))
    skills = skill_metrics(extractions)
    coverage = metric_coverage(demand, pay, skills)
    metrics = MarketMetrics(
        demand=demand,
        pay=pay,
        skills=skills,
        confidence={
            "demand": demand_confidence(demand),
            "compensation": cap(pay_confidence(pay), coverage["pay"]),
            "skills": cap(skills_confidence(skills), coverage["skills"]),
        },
        outlook=hiring_outlook(demand, pay, skills),
        coverage=coverage,
        assumptions=[*PAY_ASSUMPTIONS, AGE_ASSUMPTION, TRUNCATION_ASSUMPTION],
    )
    return metrics, warnings


def compute_metrics(state: ScoutState) -> dict[str, Any]:
    """Compute and store the run's metrics; pay exclusions go to the run notes."""
    report("compute_metrics", "Computing demand, pay and skills figures")
    metrics, warnings = build_metrics(state)
    label = metrics.outlook.label or "not scored"
    report("compute_metrics", f"Outlook: {label}; {metrics.pay.sample_size} salaries used")
    return {"metrics": metrics, "warnings": warnings}
