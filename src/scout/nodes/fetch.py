"""fetch node: the fast model calls the search_jobs tool to carry out the approved plan.

Why: the single point where external data enters the graph. The model is bound to the tool
and decides how to use it (how to group the title variants into calls, how many postings to
ask for given each source's remaining budget). Code keeps every guarantee the model cannot:
  - each tool call is validated: bad arguments, other tools and searches outside the
    approved plan (other titles, places or recency) become warnings, not searches;
  - the plan's scope (city, region, country) and remote filter are set by code on every
    search, never chosen by the model;
  - every enabled source (SOURCES) is searched through its guarded client, which enforces
    its budget and per-run cap before every request; postings are deduped by id, then
    across sources by title, company and city (sources/dedupe.py);
  - if the model fails or makes no usable call, the approved plan is run directly.
Lookup results can inform another turn. Only the graph may widen a thin search.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from scout import knowledge, memory
from scout.analysis.relevance import relevant_ids
from scout.config import ConfigError
from scout.llm import StructuredCallError, tool_turn
from scout.nodes.broaden import ENOUGH_POSTINGS, MAX_BROADENS, should_broaden
from scout.nodes.plan import describe_plan, known_scope
from scout.progress import report
from scout.prompts.fetch import build_fetch_messages
from scout.schemas import COUNTRY_SEARCH_NAMES, Country, Posting, SearchPlan, SearchScope
from scout.sources.dedupe import remove_cross_source_duplicates
from scout.sources.search import (
    PROCESS_RUN_ID,
    SearchResult,
    live_calls_left,
    preferred,
    search_jobs,
)
from scout.state import ScoutState
from scout.trace import emit, timed

logger = logging.getLogger(__name__)


class SearchArgs(BaseModel):
    """The arguments the model may choose, plus the plan's scope and remote filter, which
    code sets after validating the call (run_id too, at execution)."""

    model_config = ConfigDict(extra="forbid")
    title_variants: list[str] = Field(min_length=1, max_length=3)
    location: str
    country: Country
    max_days_old: int = 30
    target_postings: int = Field(100, ge=10, le=500)
    location_scope: SearchScope = "city"
    remote: bool = False

    def pinned_to(self, plan: SearchPlan) -> SearchArgs:
        return self.model_copy(
            update={"location_scope": plan.location_scope, "remote": plan.remote}
        )


@dataclass
class _Collected:
    """Postings and notes gathered across this fetch's searches."""

    steps: int = 0
    postings: dict[str, Posting] = field(default_factory=dict)
    raw_count: int = 0
    queries: list[str] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    """Technical: rejected tool calls, replay and budget notes. They go to tech_notes."""
    searched: set[str] = field(default_factory=set)
    totals: dict[str, int] = field(default_factory=dict)
    answered: set[str] = field(default_factory=set)
    asked: set[str] = field(default_factory=set)
    unrecorded: set[str] = field(default_factory=set)

    @property
    def nothing_recorded(self) -> bool:
        """Every source asked was in replay mode with no recording: no API call was made."""
        return bool(self.asked) and self.asked == self.unrecorded


def _run_id(config: RunnableConfig) -> str:
    """The thread id: the per-run API call cap counts calls per conversation."""
    return str(config.get("configurable", {}).get("thread_id") or PROCESS_RUN_ID)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _run_search(args: SearchArgs, run_id: str) -> SearchResult:
    """Execute one search through the guarded client; setup failures become a warning."""
    try:
        result: SearchResult = search_jobs.invoke({**args.model_dump(), "run_id": run_id})
    except (ConfigError, sqlite3.Error, OSError) as exc:
        logger.warning("Search failed: %s", exc)
        return SearchResult(postings=[], warnings=[f"Job search failed: {exc}"])
    return result


def _describe_call(args: SearchArgs) -> str:
    pinned = "" if args.location_scope == "city" else f", scope={args.location_scope!r}"
    pinned += ", remote=True" if args.remote else ""
    return (
        f"search_jobs(title_variants={args.title_variants}, location={args.location!r}, "
        f"country={args.country!r}, max_days_old={args.max_days_old}, "
        f"target_postings={args.target_postings}{pinned})"
    )


def _check_call(call: ToolCall, plan: SearchPlan) -> SearchArgs | str:
    """The call's arguments if it stays inside the approved plan; otherwise why not."""
    if call["name"] != search_jobs.name:
        return f"Ignored a call to unknown tool {call['name']!r}."
    try:
        args = SearchArgs.model_validate(call["args"])
    except ValidationError as exc:
        problem = exc.errors()[0]
        where = ".".join(str(part) for part in problem["loc"])
        return f"Ignored a search_jobs call with invalid arguments ({where}: {problem['msg']})."
    approved = {_norm(variant) for variant in plan.title_variants}
    outside = [variant for variant in args.title_variants if _norm(variant) not in approved]
    if outside or _norm(args.location) != _norm(plan.location):
        return f"Ignored {_describe_call(args)}: it searches outside the approved plan."
    if args.country != plan.country_code or args.max_days_old != plan.max_days_old:
        return f"Ignored {_describe_call(args)}: country or recency differs from the plan."
    if args.target_postings > plan.target_postings:
        return "Ignored a tool call above the approved posting target."
    return args.pinned_to(plan)


def _found_text(found: dict[str, int | None]) -> str:
    """'60 postings (Adzuna 50, JSearch 10)'; 'no results available' when no source served a
    page (an API failure, or no recording in replay mode), which is not the same as 0."""
    served = {label: n for label, n in found.items() if n is not None}
    if not served:
        return "no results available"
    total = f"{sum(served.values())} postings"
    if len(found) == 1:
        return total
    parts = [f"{label} {n}" if n is not None else f"{label}: none" for label, n in found.items()]
    return f"{total} ({', '.join(parts)})"


def _place_words(location: str, country: Country, scope: SearchScope, remote: bool) -> str:
    """'Bangalore, India', 'Texas, US (remote)', 'all of India (remote)'."""
    name = COUNTRY_SEARCH_NAMES[country]
    place = f"all of {name}" if scope == "country" else f"{location}, {name}"
    return f"{place} (remote)" if remote else place


def plain_search(variant: str, args: SearchArgs, found: dict[str, int | None]) -> str:
    """One search as a client reads it, with what each source found."""
    place = _place_words(args.location, args.country, args.location_scope, args.remote)
    where = f"'{variant}' in {place}, posted in the last {args.max_days_old} days"
    return f"{where}: {_found_text(found)}"


def _execute(args: SearchArgs, label: str, run_id: str, collected: _Collected) -> None:
    """Run one search for the variants not yet searched in this fetch, and collect it."""
    distinct = {_norm(v): v for v in args.title_variants}
    fresh = [v for k, v in distinct.items() if k not in collected.searched]
    if not fresh:
        emit(
            "tool_skipped", "Variants already searched", tool="search_jobs", args=args.model_dump()
        )
        return
    args = args.model_copy(update={"title_variants": fresh})
    collected.searched.update(_norm(variant) for variant in fresh)
    collected.steps += 1
    with timed("tool_latency", "search_jobs"):
        result = _run_search(args, run_id)
    emit(
        "tool",
        f"search_jobs: {len(result.postings)} postings",
        tool="search_jobs",
        args=args.model_dump(),
        result={"postings": len(result.postings), "warnings": len(result.warnings)},
    )
    collected.queries += [f"{label}: {_describe_call(args)}", *result.queries_run]
    collected.searches += [plain_search(v, args, result.found.get(v, {})) for v in fresh]
    collected.warnings += result.warnings
    collected.answered.update(result.answered)
    collected.asked.update(result.searched)
    collected.unrecorded.update(result.unrecorded)
    collected.raw_count += result.raw_count
    collected.totals.update({_norm(v): count for v, count in result.total_available.items()})
    for posting in result.postings:
        collected.postings.setdefault(posting.id, posting)


MAX_STEPS = 6
"""One run-wide allowance, including broadened searches and deterministic fallback."""


def _lookups(plan: SearchPlan) -> dict[str, BaseTool]:
    """Zero-argument tools close over the approved plan. No other market is accessible."""

    @tool
    def lookup_location() -> dict[str, Any]:
        """Look up the approved place in the local geography index."""
        return knowledge.lookup_place(plan.location) or {"location": plan.location}

    @tool
    def title_variants() -> list[str]:
        """Return related titles that are also in the approved plan."""
        related = {_norm(v) for v in knowledge.variants(plan.title_variants[0])}
        return [t for t in plan.title_variants if _norm(t) in related]

    @tool
    def recall_past_run() -> dict[str, Any]:
        """Recall the latest sample for this user and approved market, if available."""
        return {k: v for k, v in memory.previous(plan).items() if k != "run"}

    return {t.name: t for t in (lookup_location, title_variants, recall_past_run)}


def _dispatch(
    call: ToolCall, tools: dict[str, BaseTool], plan: SearchPlan, run_id: str, collected: _Collected
) -> str:
    """Only executed calls spend the allowance. Reserve the last step for search."""
    name = call["name"]
    if collected.steps >= MAX_STEPS:
        warning = "Tool limit reached (6 steps)."
    elif name in tools:
        if call["args"]:
            warning = f"Ignored arguments to plan-bound {name}."
        elif collected.steps == MAX_STEPS - 1 and not collected.searched:
            warning = "Last step reserved for search_jobs."
        else:
            collected.steps += 1
            try:
                with timed("tool_latency", name):
                    result = tools[name].invoke({})
                msg = json.dumps(result)
            except (ValueError, sqlite3.Error, OSError) as exc:
                msg = f"{name} unavailable: {type(exc).__name__}"
                collected.warnings.append(msg)
            emit("tool", f"{name}: {msg}", tool=name, args={}, result=msg)
            return msg
    else:
        checked = _check_call(call, plan)
        if not isinstance(checked, str):
            _execute(checked, f"Model call {collected.steps + 1}", run_id, collected)
            return f"{len(collected.postings)} postings collected"
        warning = checked
    collected.warnings.append(warning)
    emit("tool_rejected", warning, tool=name)
    return warning


def _search_plan(plan: SearchPlan, run_id: str, steps: int = 0) -> tuple[_Collected, list[str]]:
    """Let lookups inform the next model turn. Stop on search, no progress or the cap."""
    collected = _Collected(steps=steps)
    models: list[str] = []
    tools = _lookups(plan)
    try:
        messages = build_fetch_messages(plan, live_calls_left(run_id))
        while collected.steps < MAX_STEPS:
            before = collected.steps
            reply, model = tool_turn(messages, [search_jobs, *tools.values()], purpose="fast")
            models.append(model)
            messages.append(reply)
            if reply.invalid_tool_calls:
                collected.warnings.append("Ignored malformed tool arguments.")
                emit("tool_rejected", "Malformed tool arguments")
            for call in reply.tool_calls:
                result = _dispatch(call, tools, plan, run_id, collected)
                messages.append(ToolMessage(content=result, tool_call_id=call.get("id") or "call"))
            if collected.searched or before == collected.steps or collected.steps >= MAX_STEPS - 1:
                break
    except StructuredCallError as exc:
        collected.warnings.append(f"Search model failed, so the plan was run directly: {exc}")
    except (ConfigError, sqlite3.Error, OSError) as exc:
        collected.warnings.append(f"Cannot read source budget: {exc}")
    if not collected.searched and collected.steps < MAX_STEPS:
        if models:
            collected.warnings.append(
                "The model made no usable search_jobs call, so the plan was run directly."
            )
        plan_args = SearchArgs(
            title_variants=plan.title_variants, location=plan.location,
            country=plan.country_code, max_days_old=plan.max_days_old,
            target_postings=plan.target_postings,
        ).pinned_to(plan)  # fmt: skip
        _execute(plan_args, "Direct search (plan)", run_id, collected)
    if not collected.searched:
        collected.warnings.append("Tool limit reached (6 steps).")
    skipped = [v for v in plan.title_variants if _norm(v) not in collected.searched]
    if skipped:
        collected.warnings.append(f"The model chose not to search: {', '.join(skipped)}.")
    return collected, models


def _thin_sample_warning(relevant: int, state: ScoutState, steps: int = 0) -> list[str]:
    """Warn once, when the sample is final: no broadening step will follow this fetch."""
    attempts = state.get("broaden_attempts", 0)
    if relevant >= ENOUGH_POSTINGS or (
        steps < MAX_STEPS and should_broaden(relevant, attempts, state["plan"])
    ):
        return []
    return [
        f"Only {relevant} relevant postings after {attempts} of {MAX_BROADENS} broadening "
        f"step(s) (target {ENOUGH_POSTINGS}); figures from this sample carry lower confidence."
    ]


def market_query(plan: SearchPlan) -> str:
    """The search Adzuna's total belongs to, in words a client can read and re-run."""
    what = f"{plan.title_variants[0]} remote" if plan.remote else plan.title_variants[0]
    place = _place_words(plan.location, plan.country_code, plan.location_scope, remote=False)
    return f'Adzuna search: "{what}" in {place}, last {plan.max_days_old} days'


@dataclass
class _NewPostings:
    postings: dict[str, Posting]
    duplicates: int
    notes: list[str]


def _cross_source(collected: _Collected, known: dict[str, Posting]) -> _NewPostings:
    """New postings minus cross-source duplicates, and one technical note listing them."""
    fresh = [posting for pid, posting in collected.postings.items() if pid not in known]
    deduped = remove_cross_source_duplicates(fresh, list(known.values()))
    pairs = ", ".join(f"{dropped} (kept {kept})" for dropped, kept in deduped.removed)
    count = len(deduped.removed)
    notes = [f"Removed {count} cross-source duplicate(s): {pairs}."] if count else []
    return _NewPostings({p.id: p for p in deduped.postings}, count, notes)


def market_context(
    plan: SearchPlan, totals: dict[str, int], in_hand: int
) -> tuple[dict[str, Any], list[str]]:
    """Adzuna's total for the main title, as the market size; or nothing, with a note.

    A total below the postings already in hand describes Adzuna's keyword match, not the
    market (the first live intern run: 0 for "ai engineer intern remote" with 30 postings
    found), so the outlook omits market size and rescales the other signals.
    """
    market = totals.get(_norm(plan.title_variants[0]))
    if market is None:
        return {}, []
    if market < in_hand:
        note = (
            f"Adzuna's total ({market}) is below the {in_hand} relevant postings found, so it "
            "was not used as the market size."
        )
        return {}, [note]
    return {"market_size": market, "market_query": market_query(plan)}, []


def fetch(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Search every enabled source for the approved plan and add the postings not seen
    before."""
    plan, corrected = known_scope(state["plan"])
    if corrected:
        emit("scope", corrected, location=plan.location, scope=plan.location_scope)
    report("fetch", f"Searching job sources: {describe_plan(plan)}")
    token = preferred.set(tuple(state.get("preferred_sources", [])))
    try:
        collected, models = _search_plan(plan, _run_id(config), state.get("tool_steps", 0))
    finally:
        preferred.reset(token)
    known = state.get("postings", {})
    added = _cross_source(collected, known)
    new = added.postings
    everything = [*known.values(), *new.values()]
    relevant = len(relevant_ids(everything, plan.title_variants))
    report("fetch", f"{len(everything)} postings so far, {relevant} with a matching title")
    emit(
        "found",
        f"{len(new)} new, {added.duplicates} duplicates, {relevant}/{len(everything)} relevant",
        postings=len(new),
        duplicates=added.duplicates,
        relevant=relevant,
        total=len(everything),
    )
    market, market_notes = market_context(plan, collected.totals, relevant)
    return {
        **market,
        **({"plan": plan} if corrected else {}),
        "wider_ids": [*state.get("wider_ids", []), *new]
        if plan.location_scope == "country"
        and state.get("approved_scope", plan).location_scope != "country"
        else state.get("wider_ids", []),
        "tool_steps": collected.steps,
        "postings": new,
        "raw_fetched_count": state.get("raw_fetched_count", 0) + collected.raw_count,
        "relevant_count": relevant,
        "sources_answered": sorted(collected.answered),
        "nothing_recorded": collected.nothing_recorded,
        "duplicates_removed": state.get("duplicates_removed", 0) + added.duplicates,
        "queries_run": collected.queries,
        "searches": collected.searches,
        "models_used": models,
        "tech_notes": list(
            dict.fromkeys(
                [*collected.warnings, *added.notes, *market_notes, *filter(None, [corrected])]
            )
        ),
        "warnings": _thin_sample_warning(relevant, state, collected.steps),
    }
