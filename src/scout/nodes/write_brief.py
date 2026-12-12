"""write_brief node: the quality model words the brief; code checks it and assembles it.

Why: separates wording (LLM) from numbers, evidence and confidence (code), so every figure in
the brief stays traceable. The model sees only the fact sheet; its draft is rejected and
retried if it cites an unknown metric, a figure not on the sheet, a skill that did not rank
or a title nobody searched. If no model produces a usable draft, the brief is built from
templates over the same facts and the run notes say so: the run never ends without a brief.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from scout.brief.assemble import BriefContext, assemble, template_brief
from scout.brief.facts import TOP_SKILL_FACTS, FactSheet, build_facts, outlook_lines
from scout.brief.grounding import allowed_values
from scout.brief.validate import DraftRules, allowed_titles, draft_problems
from scout.config import get_settings
from scout.llm import StructuredCallError, structured_call
from scout.progress import report
from scout.prompts.write_brief import build_write_brief_messages
from scout.schemas import BriefDraft, MarketBrief, MarketMetrics, RunNotes
from scout.state import ScoutState

logger = logging.getLogger(__name__)

MIN_FACTS_FOR_MODEL = 3
"""A draft needs 3 insights on distinct metrics; with fewer facts the call cannot succeed."""


def _skills(metrics: MarketMetrics) -> tuple[str, ...]:
    """The ranked skills the model is shown; none if skills are a data gap."""
    coverage = metrics.coverage.get("skills")
    if coverage is None or not coverage.eligible:
        return ()
    return tuple(item.label for item in metrics.skills.top_skills[:TOP_SKILL_FACTS])


def _rules(state: ScoutState, facts: FactSheet, outlook: list[str]) -> DraftRules:
    """What this run's draft may cite: the facts, plus the client's own words."""
    metrics, request = state["metrics"], state["request"]
    sources = [
        *(f"{fact.text} {fact.confidence.reason}" for fact in facts.values()),
        *outlook,
        *metrics.data_gaps,
        request.raw_text,
        *(qa.answer for qa in state.get("clarifications", [])),
    ]
    relevant = {pid: state["postings"][pid] for pid in state.get("extractions", {})}
    return DraftRules(
        facts=facts,
        allowed_numbers=allowed_values(sources),
        titles=allowed_titles(state["plan"].title_variants, relevant),
        skills=_skills(metrics),
    )


def run_notes(state: ScoutState, extra_warnings: list[str], extra_models: list[str]) -> RunNotes:
    """Run notes come entirely from state: what was asked, searched, kept and went wrong."""
    metrics = state["metrics"]
    return RunNotes(
        questions_asked=state.get("clarifications", []),
        plan_edits=state.get("plan_edits", []),
        postings_fetched=state.get("raw_fetched_count", 0),
        postings_after_dedupe=len(state.get("postings", {})),
        postings_relevant_by_title=state.get("relevant_count", 0),
        postings_analysed=len(state.get("extractions", {})),
        market_total=metrics.demand.market_size,
        data_gaps=metrics.data_gaps,
        broaden_attempts=state.get("broaden_attempts", 0),
        queries_run=state.get("queries_run", []),
        assumptions=metrics.assumptions,
        warnings=[*state.get("warnings", []), *extra_warnings],
        models_used=[*state.get("models_used", []), *extra_models],
    )


def _drafted(
    state: ScoutState, context: BriefContext, outlook: list[str]
) -> tuple[MarketBrief, str]:
    """Ask the quality model (then the fallback) for a draft that passes every check."""
    metrics, rules = context.metrics, context.rules
    messages = build_write_brief_messages(
        state["request"],
        state.get("clarifications", []),
        rules.facts,
        outlook,
        metrics.data_gaps,
        state.get("warnings", []),
        rules.titles,
    )
    draft, label = structured_call(
        BriefDraft, messages, purpose="quality", check=lambda d: draft_problems(d, rules)
    )
    return assemble(draft, replace(context, run_notes=run_notes(state, [], [label]))), label


def _fallback_note(brief: MarketBrief, label: str) -> dict[str, Any]:
    """A brief worded by the fallback model is still checked, but the reader should know."""
    if label == get_settings().primary_for("quality").label:
        return {}
    warning = f"The brief was worded by the fallback model ({label}): the primary failed."
    brief.run_notes.warnings.append(warning)
    return {"warnings": [warning]}


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Write the brief with the quality model, or from templates if that fails."""
    report("write_brief", "Writing the brief around the computed figures")
    metrics = state["metrics"]
    facts = build_facts(metrics)
    outlook = outlook_lines(metrics)
    context = BriefContext(
        role=state["request"].role or state["plan"].title_variants[0],
        location=state["plan"].location,
        generated_at=datetime.now(UTC),
        metrics=metrics,
        rules=_rules(state, facts, outlook),
        run_notes=run_notes(state, [], []),
    )
    if len(facts) < MIN_FACTS_FOR_MODEL:
        reason = f"only {len(facts)} figure(s) had enough data for a written brief"
    else:
        try:
            brief, label = _drafted(state, context, outlook)
            return {"brief": brief, "models_used": [label], **_fallback_note(brief, label)}
        except (StructuredCallError, ValidationError) as exc:
            logger.warning("write_brief fell back to templates: %s", exc)
            reason = f"the brief writer failed ({exc})"
    warning = f"Brief built from templates because {reason}; figures are unaffected."
    brief = template_brief(replace(context, run_notes=run_notes(state, [warning], [])))
    report("write_brief", "Built the brief from templates")
    return {"brief": brief, "warnings": [warning]}
