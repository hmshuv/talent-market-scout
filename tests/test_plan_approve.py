"""plan and approve_plan: what code pins, how edits are validated, and the plan prompt."""

from __future__ import annotations

from typing import Any

import pytest

from scout.nodes.approve_plan import _as_edits, apply_plan_edits
from scout.nodes.plan import describe_plan, fallback_plan, pin_to_request
from scout.prompts.plan import SYSTEM_PROMPT, build_plan_messages
from scout.schemas import HiringRequest, SearchPlan

REQUEST = HiringRequest(
    raw_text="senior data analyst bangalore",
    role="Data  Analyst",
    location="Bangalore",
    country_code="in",
    seniority="senior",
)


def proposal(**overrides: Any) -> SearchPlan:
    fields: dict[str, Any] = {
        "title_variants": ["business intelligence analyst"],
        "location": "Bengaluru",
        "country_code": "gb",
        "rationale": "r",
    }
    return SearchPlan(**{**fields, **overrides})


def test_pin_puts_the_users_role_first_and_keeps_their_place() -> None:
    pinned = pin_to_request(proposal(), REQUEST)
    assert pinned.title_variants == ["data analyst", "business intelligence analyst"]
    assert (pinned.location, pinned.country_code) == ("Bangalore", "in")


def test_pin_dedupes_the_role_and_keeps_the_variant_cap() -> None:
    llm_variants = ["Data Analyst", "bi analyst", "reporting analyst", "insights analyst"]
    pinned = pin_to_request(proposal(title_variants=llm_variants), REQUEST)
    assert pinned.title_variants == ["data analyst", "bi analyst", "reporting analyst"]


def test_fallback_plan_searches_only_the_requested_title() -> None:
    plan = fallback_plan(REQUEST)
    assert (plan.title_variants, plan.location, plan.max_days_old) == (
        ["data  analyst"],
        "Bangalore",
        30,
    )
    assert describe_plan(plan).endswith("in Bangalore, posted in the last 30 days")


def test_plan_prompt_forbids_broader_roles_and_carries_the_request() -> None:
    flat = " ".join(SYSTEM_PROMPT.split())
    assert "Never add a broader or different role" in flat
    assert "Do not add seniority or work-mode words" in flat
    human = str(build_plan_messages(REQUEST)[1].content)
    assert 'role="Data  Analyst"' in human
    assert 'seniority="senior"' in human


# ---------------------------------------------------------------------------
# approve_plan
# ---------------------------------------------------------------------------
PLAN = pin_to_request(proposal(), REQUEST)


@pytest.mark.parametrize("reply", [None, "", "approve", " Yes ", "ok"])
def test_approval_replies_mean_no_edits(reply: object) -> None:
    assert _as_edits(reply) == ({}, [])


def test_unreadable_reply_is_warned_and_the_plan_kept() -> None:
    edits, warnings = _as_edits(42)
    assert edits == {}
    assert warnings == ["Did not understand the plan reply 42; the proposed plan was used."]


def test_valid_edits_are_applied_and_logged() -> None:
    edited, log, warnings = apply_plan_edits(PLAN, {"max_days_old": "60", "location": "Pune"})
    assert (edited.max_days_old, edited.location) == (60, "Pune")
    assert log == ["max_days_old: 30 -> 60", "location: Bangalore -> Pune"]
    assert warnings == []


def test_edits_are_all_or_nothing() -> None:
    edited, log, warnings = apply_plan_edits(PLAN, {"location": "Pune", "max_days_old": 0})
    assert edited == PLAN
    assert log == []
    assert warnings[0].startswith("Ignored plan edits (max_days_old: Input should be greater")


def test_rationale_is_not_editable_and_unchanged_values_are_not_logged() -> None:
    edited, log, warnings = apply_plan_edits(PLAN, {"rationale": "x", "max_days_old": 30})
    assert edited == PLAN
    assert log == []
    assert warnings == ["Ignored unknown plan field(s): rationale."]


def test_variant_edits_go_through_the_same_cleanup_as_llm_output() -> None:
    edited, _, _ = apply_plan_edits(PLAN, {"title_variants": [" BI analyst ", "bi analyst", ""]})
    assert edited.title_variants == ["BI analyst"]
