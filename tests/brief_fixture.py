"""The synthetic Bangalore postings (shaped like a real recording) with extractions shaped like
the real run's, as state for brief tests (see tests/fixtures/README.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scout.brief.ad_tips import ad_tips
from scout.brief.facts import (
    build_facts,
    lead_skill_options,
    outlook_lines,
    quotable_texts,
    ranked_skills,
)
from scout.brief.grounding import allowed_values
from scout.brief.required import required_facts
from scout.brief.validate import DraftRules
from scout.nodes.compute_metrics import build_metrics
from scout.schemas import HiringRequest, PostingExtraction, SearchPlan
from scout.sources.adzuna import parse_postings
from scout.state import ScoutState

FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"
QUERY = 'Adzuna search: "data analyst" in Bangalore, India, last 30 days'
STATED_SALARY = {
    "stated_salary_min": 1_200_000, "stated_salary_max": 1_800_000,
    "stated_salary_currency": "INR", "stated_salary_period": "annual",
    "salary_quote": "₹12,00,000 - ₹18,00,000 a year",
}  # fmt: skip
"""The stated salary in posting 8000000042, as the extractor found it on the real run."""
LEVELS = ["senior"] * 16 + ["lead"] * 3 + ["mid"] * 2
"""The real run's seniority mix: 21 postings state a level, 29 do not."""
SKILLS = [["SQL"]] * 4 + [["Power BI"]] * 3 + [["Python"]] * 2 + [["Excel"], ["Tableau"]]
"""11 postings list skills, as on the real run: SQL 4, Power BI 3, Python 2, two singletons."""


def _fields(index: int, posting_id: str) -> dict[str, Any]:
    fields: dict[str, Any] = {"seniority": LEVELS[index] if index < len(LEVELS) else "any"}
    if 20 <= index < 20 + len(SKILLS):
        fields["skills"] = SKILLS[index - 20]
    if posting_id == "8000000042":
        fields |= STATED_SALARY
    return fields


def fixture_state() -> ScoutState:
    record = json.loads(FIXTURE.read_text())
    postings, _ = parse_postings(record["response"]["results"], "data analyst")
    extractions = {
        p.id: PostingExtraction(posting_id=p.id, is_relevant=True, **_fields(i, p.id))
        for i, p in enumerate(postings)
    }
    state: ScoutState = {
        "request": HiringRequest(
            raw_text="Data Analyst, Bangalore",
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
            currency="INR",
        ),
        "plan": SearchPlan(
            title_variants=["data analyst"], location="Bangalore", country_code="in", rationale="r"
        ),
        "postings": {p.id: p for p in postings},
        "extractions": extractions,
        "relevant_count": len(postings),
        "raw_fetched_count": len(postings),
        "market_size": 211,
        "market_query": QUERY,
        "warnings": ["An earlier warning."],
        "models_used": ["anthropic:fast-model"],
        "extraction_cache_hits": 0,
    }
    state["metrics"] = build_metrics(state)[0]
    return state


def rules_for(state: ScoutState) -> DraftRules:
    metrics = state["metrics"]
    facts = build_facts(metrics)
    tips = {tip.key: tip for tip in ad_tips(metrics, "Data Analyst")}
    texts = [
        *quotable_texts(facts),
        *(tip.text for tip in tips.values()),
        *outlook_lines(metrics),
    ]
    return DraftRules(
        facts=facts,
        allowed_numbers=allowed_values(texts),
        titles=("data analyst",),
        skills=tuple(item.label for item in ranked_skills(metrics.skills)),
        lead_skills=tuple(item.label for item in lead_skill_options(metrics.skills)),
        tips=tips,
        score="0.59",
        required=required_facts(facts, metrics),
    )
