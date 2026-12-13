"""compute_metrics node: compute every number in the brief in Python, each with its evidence ids.

Why: the LLM never does arithmetic; this node is the only source of figures. It calls the
pure functions in scout.analysis, assigns confidence by code and scores the hiring outlook.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from scout import memory
from scout.analysis.channels import channel_metrics
from scout.analysis.conversion import conversion_assumptions, conversion_metrics
from scout.analysis.coverage import MIN_POSTINGS_WITH_DATA, cap, metric_coverage
from scout.analysis.demand import AGE_ASSUMPTION, demand_metrics, level_name
from scout.analysis.salary import ASSUMPTIONS as PAY_ASSUMPTIONS
from scout.analysis.salary import pay_metrics
from scout.analysis.scoring import (
    demand_confidence,
    describe_label,
    hiring_outlook,
    pay_confidence,
    skills_confidence,
)
from scout.analysis.skill_stats import skill_basis, skill_metrics, skills_assumption
from scout.knowledge import contains, lookup_place
from scout.nodes.intake import CURRENCY_BY_COUNTRY
from scout.progress import report
from scout.schemas import (
    COUNTRY_SEARCH_NAMES,
    Comparison,
    DemandMetrics,
    MarketMetrics,
    MetricConfidence,
)
from scout.state import ScoutState


def run_currency(state: ScoutState) -> str:
    """The searched country's currency: the approved plan's country decides, since an edit
    or a broadening step may differ from the original request."""
    plan = state.get("plan")
    if plan is not None:
        return CURRENCY_BY_COUNTRY[plan.country_code]
    return state["request"].currency or "INR"


def _pay_context(confidence: MetricConfidence, demand: DemandMetrics) -> MetricConfidence:
    """Say when one level dominates the postings: a median from mostly senior ads is not the
    pay for the role at large, and the reader of the pay band needs to know that."""
    top = demand.dominant_seniority
    stated = sum(item.count for item in demand.seniority_mix if item.label != "any")
    if top is None or stated < MIN_POSTINGS_WITH_DATA:
        return confidence
    level = level_name(top.label).lower()
    skew = f"skewed toward {level} roles ({top.count} of {stated} that state a level)"
    return confidence.model_copy(update={"reason": f"{confidence.reason}; {skew}"})


def analysed_location(state: ScoutState) -> tuple[str, list[str], list[str]]:
    """Count retained additions outside the approved scope, never the attempted queries."""
    initial = state.get("approved_scope") or state.get("plan")
    if not initial:
        return state["request"].location or "", [], []
    place = lookup_place(initial.location)
    elsewhere = []
    unknown = []
    for pid in state.get("wider_ids", []):
        if pid not in state.get("extractions", {}):
            continue
        location = state["postings"][pid].location or ""
        if (
            not location.strip()
            or location.casefold() == COUNTRY_SEARCH_NAMES[initial.country_code].casefold()
        ):
            unknown.append(pid)
            continue
        actual = lookup_place(location)
        if contains(location, initial.location) or (
            actual
            and place
            and (
                actual["name"] == place["name"]
                or (initial.location_scope == "region" and actual["region"] == place["name"])
            )
        ):
            continue
        elsewhere.append(pid)
    label = initial.place
    if elsewhere:
        label += f" + {len(elsewhere)} elsewhere in {COUNTRY_SEARCH_NAMES[initial.country_code]}"
    if unknown:
        label += f" + {len(unknown)} without a specific location"
    return label, elsewhere, unknown


def build_metrics(state: ScoutState) -> tuple[MarketMetrics, list[str]]:
    postings = state.get("postings", {})
    extractions = state.get("extractions", {})
    demand = demand_metrics(
        postings, extractions, state.get("market_size"), state.get("market_query")
    )
    intern = state["request"].seniority == "intern"
    pay, warnings = pay_metrics(postings, extractions, run_currency(state), intern)
    skills = skill_metrics(*skill_basis(extractions, postings), role=state["request"].role or "")
    snippets = sum(1 for pid in extractions if pid in postings and not postings[pid].full_text)
    channels = channel_metrics(postings, demand.evidence_ids)
    coverage = metric_coverage(demand, pay, skills, channels)
    conversion = conversion_metrics(extractions, postings) if intern else None
    label, outside, unknown = analysed_location(state)
    metrics = MarketMetrics(
        location_label=label,
        elsewhere_ids=outside,
        unspecified_location_ids=unknown,
        demand=demand,
        pay=pay,
        skills=skills,
        confidence={
            "demand": demand_confidence(demand),
            "compensation": _pay_context(cap(pay_confidence(pay), coverage["pay"]), demand),
            "skills": cap(skills_confidence(skills), coverage["skills"]),
        },
        outlook=hiring_outlook(demand, pay, skills),
        coverage=coverage,
        assumptions=[
            *PAY_ASSUMPTIONS,
            AGE_ASSUMPTION,
            *skills_assumption(skills, snippets),
            *(conversion_assumptions(conversion, snippets) if conversion else []),
        ],
        conversion=conversion,
        channels=channels,
    )
    return metrics, warnings


def compute_metrics(state: ScoutState) -> dict[str, Any]:
    """Compute and store the run's metrics; pay exclusions go to the run notes."""
    report("compute_metrics", "Computing demand, pay and skills figures")
    metrics, warnings = build_metrics(state)
    tech = []
    if memory.context()[0] is not None and "plan" in state:
        try:
            prior = memory.parent(state.get("parent_run", ""))
            old = (
                prior["sample"]
                if prior
                else memory.previous(state.get("approved_scope", state["plan"]))
            )
            if prior:
                fields = prior["fields"]
                metrics.assumptions.append(
                    f"Compared with the selected brief for {fields['role']} "
                    f"in {fields['location']}. A change of scope can change the sample."
                )
            if old:
                metrics.previous = Comparison.model_validate(old)
                tech.append(f"Prior sample evidence: {metrics.previous.run}/metrics.json")
                report(
                    "compute_metrics",
                    f"Since {old['date'][:10]}: {old['count']} to "
                    f"{metrics.demand.relevant_count} analysed postings, "
                    f"{old['employers']} to {metrics.demand.unique_employers} employers",
                )
            else:
                metrics.assumptions.append("no earlier run to compare")
                report("compute_metrics", "no earlier run to compare")
        except (ValueError, sqlite3.Error, OSError) as exc:
            tech.append(f"Earlier snapshot unavailable: {exc}")
    label = describe_label(metrics.outlook.label, metrics.outlook.lean)
    report("compute_metrics", f"Outlook: {label}; {metrics.pay.sample_size} salaries used")
    return {"metrics": metrics, "warnings": warnings, **({"tech_notes": tech} if tech else {})}
