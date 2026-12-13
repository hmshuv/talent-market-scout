"""write_brief node: the quality model words the brief; code checks it and assembles it.

Why: separates wording (LLM) from numbers, evidence and confidence (code), so every figure in
the brief stays traceable. The model sees only the fact sheet; its draft is rejected and
retried if it cites an unknown metric, a figure not on the sheet, a skill that did not rank
or a title nobody searched. If no model produces a usable draft, the brief is built from
templates over the same facts and the run notes say so: the run never ends without a brief.
"""

from __future__ import annotations

import logging
import sqlite3
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from scout.brief.ad_tips import ad_tips, titled
from scout.brief.assemble import BriefContext, assemble, template_brief
from scout.brief.facts import (
    FactSheet,
    build_facts,
    lead_skill_options,
    outlook_lines,
    quotable_texts,
    ranked_skills,
)
from scout.brief.grounding import allowed_values
from scout.brief.money import score_text
from scout.brief.required import required_facts
from scout.brief.validate import DraftRules, allowed_titles, draft_problems
from scout.config import SOURCE_LABELS, get_settings
from scout.llm import StructuredCallError, structured_call
from scout.model_quota import get_quota_ledger
from scout.progress import report
from scout.prompts.write_brief import build_write_brief_messages
from scout.schemas import BriefDraft, MarketBrief, MarketMetrics, RunNotes, TechnicalNotes
from scout.state import ScoutState

logger = logging.getLogger(__name__)

MIN_GROUPS_FOR_MODEL = 3
"""A draft needs 3 insights, one per metric group; with fewer groups the call cannot succeed."""


def _skills(metrics: MarketMetrics, lead: bool = False) -> tuple[str, ...]:
    """The ranked skills the model is shown (or, with lead, those an ad may lead with); none
    if skills are a data gap."""
    coverage = metrics.coverage.get("skills")
    if coverage is None or not coverage.eligible:
        return ()
    items = lead_skill_options(metrics.skills) if lead else ranked_skills(metrics.skills)
    return tuple(item.label for item in items)


def _rules(state: ScoutState, facts: FactSheet, outlook: list[str], role: str) -> DraftRules:
    """What this run's draft may cite: the facts and tips, plus the client's own words."""
    metrics, request = state["metrics"], state["request"]
    tips = {tip.key: tip for tip in ad_tips(metrics, role, request.seniority)}
    sources = [
        *quotable_texts(facts),
        *(tip.text for tip in tips.values()),
        *outlook,
        *metrics.data_gaps,
        metrics.location_label,
        request.raw_text,
        *(qa.answer for qa in state.get("clarifications", [])),
    ]
    relevant = {pid: state["postings"][pid] for pid in state.get("extractions", {})}
    score = metrics.outlook.score
    return DraftRules(
        facts=facts,
        allowed_numbers=allowed_values(sources),
        titles=allowed_titles(state["plan"].title_variants, relevant),
        skills=_skills(metrics),
        lead_skills=_skills(metrics, lead=True),
        tips=tips,
        score=score_text(score) if score is not None else None,
        required=required_facts(facts, metrics),
    )


def _out_of_quota() -> list[str]:
    """Models of either chain still out of quota as the brief is written: they were skipped."""
    settings = get_settings()
    labels = {spec.label for purpose in ("fast", "quality") for spec in settings.chain(purpose)}
    try:
        active = get_quota_ledger().active()
    except (sqlite3.Error, OSError) as exc:
        return [f"Model quota ledger unavailable: {exc}"]
    return [f"{label}: {e.describe()}" for label, e in sorted(active.items()) if label in labels]


def _largest_first(counts: Counter[str]) -> dict[str, int]:
    return dict(counts.most_common())


def _sources(state: ScoutState) -> dict[str, Any]:
    """Where the postings came from: per source after dedupe, and per publishing site
    (Adzuna is its own publisher; JSearch names LinkedIn, Naukri, ...)."""
    postings = list(state.get("postings", {}).values())
    return {
        "source_split": _largest_first(Counter(SOURCE_LABELS[p.source] for p in postings)),
        "duplicates_removed": state.get("duplicates_removed", 0),
        "publishers": _largest_first(
            Counter(p.publisher or SOURCE_LABELS[p.source] for p in postings)
        ),
    }


def run_notes(state: ScoutState, extra_notes: list[str], extra_models: list[str]) -> RunNotes:
    """Run notes come entirely from state: the client's record of what was asked, searched and
    kept, and the technical record of how it was served."""
    metrics = state["metrics"]
    technical = TechnicalNotes(
        notes=[*state.get("tech_notes", []), *extra_notes],
        queries_run=state.get("queries_run", []),
        models_used=[*state.get("models_used", []), *extra_models],
        models_out_of_quota=_out_of_quota(),
        extraction_cache_hits=state.get("extraction_cache_hits", 0),
    )
    return RunNotes(
        display_currency=state.get("display_currency"),
        questions_asked=state.get("clarifications", []),
        plan_edits=state.get("plan_edits", []),
        postings_fetched=state.get("raw_fetched_count", 0),
        postings_after_dedupe=len(state.get("postings", {})),
        postings_relevant_by_title=state.get("relevant_count", 0),
        postings_analysed=len(state.get("extractions", {})),
        market_total=metrics.demand.market_size,
        data_gaps=metrics.data_gaps,
        broaden_attempts=state.get("broaden_attempts", 0),
        **_sources(state),
        searches=state.get("searches", []),
        assumptions=list(
            dict.fromkeys(
                [
                    *(
                        a
                        for a in state.get("assumptions", [])
                        if not a.startswith("used saved preference:")
                        or a.removeprefix("used saved preference: ")
                        in state.get("saved_fields", {}).values()
                    ),
                    *metrics.assumptions,
                    f"Location analysed: {metrics.location_label or state['plan'].place}.",
                ]
            )
        ),
        warnings=state.get("warnings", []),
        technical=technical,
    )


def _drafted(
    state: ScoutState, context: BriefContext, outlook: list[str]
) -> tuple[MarketBrief, str]:
    """Ask the quality model (then the fallback) for a draft that passes every check."""
    metrics, rules = context.metrics, context.rules
    messages = build_write_brief_messages(
        state["request"],
        metrics.location_label or state["plan"].place,
        state.get("clarifications", []),
        rules,
        outlook,
        metrics.data_gaps,
        state.get("warnings", []),
    )
    draft, label = structured_call(
        BriefDraft, messages, purpose="quality", check=lambda d: draft_problems(d, rules)
    )
    return assemble(draft, replace(context, run_notes=run_notes(state, [], [label]))), label


def _fallback_note(brief: MarketBrief, label: str) -> dict[str, Any]:
    """A brief worded by the fallback model is still checked, but the reader should know."""
    first = get_settings().chain("quality")[0].label
    if label == first:
        return {}
    note = f"The brief was worded by {label}: {first} failed or was out of quota."
    brief.run_notes.technical.notes.append(note)
    return {"tech_notes": [note]}


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Write the brief with the quality model, or from templates if that fails."""
    report("write_brief", "Writing the brief around the computed figures")
    metrics = state["metrics"]
    facts = build_facts(metrics)
    outlook = outlook_lines(metrics)
    request = state["request"]
    role = request.role or state["plan"].title_variants[0]
    context = BriefContext(
        # The title keeps the level asked for ('Data Analyst Intern'); intake parses it apart.
        role=role if request.seniority == "any" else titled(role, request.seniority),
        location=metrics.location_label or state["plan"].place,
        generated_at=datetime.now(UTC),
        metrics=metrics,
        rules=_rules(state, facts, outlook, role),
        run_notes=run_notes(state, [], []),
        seniority=request.seniority,
    )
    groups = {fact.group for fact in facts.values()}
    attempts: list[str] = []
    if len(groups) < MIN_GROUPS_FOR_MODEL:
        reason = f"only {len(groups)} kind(s) of figure had enough data for a written brief"
    else:
        try:
            brief, label = _drafted(state, context, outlook)
            report("write_brief", f"Brief written by {label}; every figure checked")
            return {"brief": brief, "models_used": [label], **_fallback_note(brief, label)}
        except (StructuredCallError, ValidationError) as exc:
            logger.warning("write_brief fell back to templates: %s", exc)
            reason, attempts = _failure(exc)
    notes = [f"Brief built from templates because {reason}; figures are unaffected.", *attempts]
    brief = template_brief(replace(context, run_notes=run_notes(state, notes, [])))
    report("write_brief", "Built the brief from templates")
    return {"brief": brief, "tech_notes": notes}


def _failure(exc: StructuredCallError | ValidationError) -> tuple[str, list[str]]:
    """The reason in one clause, then one note per failed attempt (a wall of text otherwise)."""
    if isinstance(exc, StructuredCallError):
        return "no model wrote a valid brief", [f"Attempt: {f}" for f in exc.failures]
    return f"the brief did not assemble ({exc.error_count()} validation error(s))", [str(exc)]
