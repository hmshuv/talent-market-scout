"""approve_plan node: interrupt so the user can approve or edit the SearchPlan.

Why: the user knows their market, and nothing is spent until they agree. Edits are validated
as a whole against SearchPlan (all or nothing, so a half-applied edit can never surprise the
user), and every applied change is logged to plan_edits for the run notes.

Resume with Command(resume=...): None, "" or "approve" approves the plan as proposed; a dict
of EDITABLE_FIELDS approves it with those changes, e.g. {"max_days_old": 60}. Never resume
with a bare {}: LangGraph reads an empty dict as an empty map of interrupt ids and pauses
again. Clients should resume with {interrupt.id: value}, as the CLI does.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Mapping
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from scout import countries, memory
from scout.nodes.plan import describe_plan
from scout.progress import report
from scout.schemas import SearchPlan
from scout.sources.countries import searchable, searchable_countries, source_note, why_not
from scout.sources.library import check_plan, closest, library
from scout.state import ScoutState

EDITABLE_FIELDS = (
    "title_variants", "location", "location_scope", "remote", "country_code",
    "max_days_old", "target_postings",
)  # fmt: skip
"""Rationale is excluded: it explains the proposal, and the edit log explains the changes."""

APPROVALS = frozenset({"", "approve", "approved", "yes", "y", "ok"})


def _as_edits(reply: object) -> tuple[Mapping[str, Any], list[str]]:
    """Read the resume value as a dict of edits, or say why it was not understood."""
    if reply is None:
        return {}, []
    if isinstance(reply, str) and reply.strip().lower() in APPROVALS:
        return {}, []
    if isinstance(reply, Mapping):
        return reply, []
    return {}, [f"Did not understand the plan reply {reply!r}; the proposed plan was used."]


def _validation_summary(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'plan'}: {error['msg']}"
        for error in exc.errors()
    )


def apply_plan_edits(
    plan: SearchPlan, edits: Mapping[str, Any]
) -> tuple[SearchPlan, list[str], list[str]]:
    """Apply the user's edits if the edited plan is valid. Returns (plan, change log, warnings)."""
    unknown = sorted(set(edits) - set(EDITABLE_FIELDS))
    warnings = [f"Ignored unknown plan field(s): {', '.join(unknown)}."] if unknown else []
    known = {field: value for field, value in edits.items() if field in EDITABLE_FIELDS}
    if not known:
        return plan, [], warnings
    try:
        edited = SearchPlan.model_validate({**plan.model_dump(), **known})
    except ValidationError as exc:
        reason = _validation_summary(exc)
        return plan, [], [*warnings, f"Ignored plan edits ({reason}); used the proposed plan."]
    if not searchable(edited.country_code):
        reason = why_not(edited.country_code, edited.location)
        return plan, [], [*warnings, f"Ignored plan edits ({reason}); used the proposed plan."]
    before, after = plan.model_dump(), edited.model_dump()
    log = [
        f"{field}: {before[field]} -> {after[field]}"
        for field in known
        if before[field] != after[field]
    ]
    return edited, log, warnings


def recordings(plan: SearchPlan, role: str | None) -> dict[str, Any] | None:
    """In replay mode, which planned titles have recordings; with none, the recorded
    searches closest to the role, each with the plan edits that replay it exactly.

    Why at the plan step: a plan with no recording can only end with no data, and saying so
    before the search costs nothing, while after it the user has waited for a dead end.
    None when a live source will search anyway.
    """
    check = check_plan(plan)
    if check is None:
        return None
    alternatives = (
        closest(role, library(), place=plan.location, country=plan.country_code)
        if check.nothing_recorded
        else []
    )
    return {
        "recorded": check.recorded,
        "missing": check.missing,
        "nothing_recorded": check.nothing_recorded,
        "alternatives": [{"text": s.request_text, "edits": s.plan_edits()} for s in alternatives],
    }


def country_choices(plan: SearchPlan) -> list[dict[str, str]]:
    """The countries an edit may pick: every one an enabled source covers, by name."""
    codes = searchable_countries()
    if plan.country_code not in codes:
        codes = [plan.country_code, *codes]
    return [{"code": code, "name": countries.name(code)} for code in codes]


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Pause until the user approves the plan, applying any edits they make."""
    proposed = state["plan"]
    reply = interrupt(
        {
            "kind": "approve_plan",
            "plan": proposed.model_dump(),
            "saved": state.get("saved_fields", {}),
            "editable": list(EDITABLE_FIELDS),
            "countries": country_choices(proposed),
            "sources_note": source_note(proposed.country_code),
            "recordings": recordings(proposed, state["request"].role),
        }
    )
    field = reply.get("remove_default") if isinstance(reply, dict) else None
    if isinstance(field, str) and field in state.get("saved_fields", {}):
        store, user, _ = memory.context()
        if store:
            try:
                memory.forget(store, user, "prefs", field)
            except (sqlite3.Error, OSError) as exc:
                return {
                    "reconsider": True,
                    "tech_notes": [f"Could not remove saved default: {exc}"],
                }
        return {"reconsider": True}
    edits, warnings = _as_edits(reply)
    approved, log, edit_warnings = apply_plan_edits(proposed, edits)
    status = f"with {len(log)} edit(s)" if log else "as proposed"
    report("approve_plan", f"Plan approved {status}: {describe_plan(approved)}")
    return {
        "plan": approved,
        "approved_at": time.time(),
        "approved_scope": approved,
        "plan_edits": log,
        "warnings": [*warnings, *edit_warnings],
    }
