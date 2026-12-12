"""fetch node: the fast model calls the search_jobs tool to carry out the approved plan.

Why: the single point where external data enters the graph. The model is bound to the tool
and decides how to use it (how to group the title variants into calls, how many postings to
ask for given the remaining API budget). Code keeps every guarantee the model cannot:
  - each tool call is validated: bad arguments, other tools and searches outside the
    approved plan (other titles, places or recency) become warnings, not searches;
  - the guarded Adzuna client enforces the lifetime budget and per-run cap before every
    request, and postings are deduped by id;
  - if the model fails or makes no usable call, the approved plan is run directly.
One model turn per fetch, not a loop: widening a thin search is the graph's broaden step.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import ToolCall
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ValidationError

from scout.analysis.relevance import relevant_ids
from scout.config import ConfigError
from scout.llm import StructuredCallError, tool_turn
from scout.nodes.broaden import (
    COUNTRY_SEARCH_NAMES,
    ENOUGH_POSTINGS,
    MAX_BROADENS,
    should_broaden,
)
from scout.nodes.plan import describe_plan
from scout.progress import report
from scout.prompts.fetch import build_fetch_messages
from scout.schemas import Posting, SearchPlan
from scout.state import ScoutState
from scout.tools.adzuna import (
    PROCESS_RUN_ID,
    AdzunaError,
    SearchResult,
    get_adzuna_client,
    search_jobs,
)

logger = logging.getLogger(__name__)


class SearchArgs(BaseModel):
    """The arguments the model may choose; run_id is injected by code, never by the model."""

    title_variants: list[str]
    location: str
    country: str
    max_days_old: int = 30
    target_postings: int = 100


@dataclass
class _Collected:
    """Postings and notes gathered across this fetch's searches."""

    postings: dict[str, Posting] = field(default_factory=dict)
    raw_count: int = 0
    queries: list[str] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    """Technical: rejected tool calls, replay and budget notes. They go to tech_notes."""
    searched: set[str] = field(default_factory=set)
    totals: dict[str, int] = field(default_factory=dict)


def _run_id(config: RunnableConfig) -> str:
    """The thread id: the per-run API call cap counts calls per conversation."""
    return str(config.get("configurable", {}).get("thread_id") or PROCESS_RUN_ID)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _run_search(args: SearchArgs, run_id: str) -> SearchResult:
    """Execute one search through the guarded client; setup failures become a warning."""
    try:
        result: SearchResult = search_jobs.invoke({**args.model_dump(), "run_id": run_id})
    except (ConfigError, AdzunaError, sqlite3.Error, OSError) as exc:
        logger.warning("Search failed: %s", exc)
        return SearchResult(postings=[], warnings=[f"Job search failed: {exc}"])
    return result


def _describe_call(args: SearchArgs) -> str:
    return (
        f"search_jobs(title_variants={args.title_variants}, location={args.location!r}, "
        f"country={args.country!r}, max_days_old={args.max_days_old}, "
        f"target_postings={args.target_postings})"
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
    return args


def plain_search(variant: str, args: SearchArgs, found: int | None) -> str:
    """One search as a client reads it; 'no results available' when no page was served
    (an API failure, or no recording in replay mode), which is not the same as 0 postings."""
    country = COUNTRY_SEARCH_NAMES.get(args.country, args.country.upper())
    where = (
        f"'{variant}' in {args.location}, {country}, posted in the last {args.max_days_old} days"
    )
    return f"{where}: {'no results available' if found is None else f'{found} postings'}"


def _execute(args: SearchArgs, label: str, run_id: str, collected: _Collected) -> None:
    """Run one search for the variants not yet searched in this fetch, and collect it."""
    fresh = [v for v in args.title_variants if _norm(v) not in collected.searched]
    if not fresh:
        return
    args = args.model_copy(update={"title_variants": fresh})
    collected.searched.update(_norm(variant) for variant in fresh)
    result = _run_search(args, run_id)
    collected.queries += [f"{label}: {_describe_call(args)}", *result.queries_run]
    collected.searches += [plain_search(v, args, result.found.get(v)) for v in fresh]
    collected.warnings += result.warnings
    collected.raw_count += result.raw_count
    collected.totals.update({_norm(v): count for v, count in result.total_available.items()})
    for posting in result.postings:
        collected.postings.setdefault(posting.id, posting)


def _model_calls(plan: SearchPlan, run_id: str) -> tuple[list[ToolCall], list[str], list[str]]:
    """Ask the model for search_jobs calls. Returns (calls, models used, warnings)."""
    try:
        calls_left = get_adzuna_client().live_calls_left(run_id)
    except (ConfigError, sqlite3.Error, OSError) as exc:
        return [], [], [f"Could not read the API budget, so the plan was run directly: {exc}"]
    try:
        reply, model = tool_turn(
            build_fetch_messages(plan, calls_left), [search_jobs], purpose="fast"
        )
    except StructuredCallError as exc:
        return [], [], [f"Search model failed, so the plan was run directly: {exc}"]
    return list(reply.tool_calls), [model], []


def _search_plan(plan: SearchPlan, run_id: str) -> tuple[_Collected, list[str]]:
    """Run the model's valid calls, or the plan itself if there are none."""
    collected = _Collected()
    calls, models, warnings = _model_calls(plan, run_id)
    collected.warnings += warnings
    checked = [_check_call(call, plan) for call in calls]
    collected.warnings += [outcome for outcome in checked if isinstance(outcome, str)]
    valid = [outcome for outcome in checked if isinstance(outcome, SearchArgs)]
    for number, args in enumerate(valid, start=1):
        _execute(args, f"Model call {number}", run_id, collected)
    if not valid:
        if calls or not warnings:
            collected.warnings.append(
                "The model made no usable search_jobs call, so the plan was run directly."
            )
        plan_args = SearchArgs(
            title_variants=plan.title_variants, location=plan.location,
            country=plan.country_code, max_days_old=plan.max_days_old,
            target_postings=plan.target_postings,
        )  # fmt: skip
        _execute(plan_args, "Direct search (plan)", run_id, collected)
    skipped = [v for v in plan.title_variants if _norm(v) not in collected.searched]
    if skipped:
        collected.warnings.append(f"The model chose not to search: {', '.join(skipped)}.")
    return collected, models


def _thin_sample_warning(relevant: int, state: ScoutState) -> list[str]:
    """Warn once, when the sample is final: no broadening step will follow this fetch."""
    attempts = state.get("broaden_attempts", 0)
    if relevant >= ENOUGH_POSTINGS or should_broaden(relevant, attempts, state["plan"]):
        return []
    return [
        f"Only {relevant} relevant postings after {attempts} of {MAX_BROADENS} broadening "
        f"step(s) (target {ENOUGH_POSTINGS}); figures from this sample carry lower confidence."
    ]


def market_query(plan: SearchPlan) -> str:
    """The search Adzuna's total belongs to, in words a client can read and re-run."""
    country = COUNTRY_SEARCH_NAMES[plan.country_code]
    return (
        f'Adzuna search: "{plan.title_variants[0]}" in {plan.location}, {country}, '
        f"last {plan.max_days_old} days"
    )


def fetch(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Search Adzuna for the approved plan and add the postings not seen before."""
    plan = state["plan"]
    report("fetch", f"Searching Adzuna: {describe_plan(plan)}")
    collected, models = _search_plan(plan, _run_id(config))
    known = state.get("postings", {})
    new = {pid: posting for pid, posting in collected.postings.items() if pid not in known}
    everything = [*known.values(), *new.values()]
    relevant = len(relevant_ids(everything, plan.title_variants))
    report("fetch", f"{len(everything)} postings so far, {relevant} with a matching title")
    market = collected.totals.get(_norm(plan.title_variants[0]))
    return {
        **({} if market is None else {"market_size": market, "market_query": market_query(plan)}),
        "postings": new,
        "raw_fetched_count": state.get("raw_fetched_count", 0) + collected.raw_count,
        "relevant_count": relevant,
        "queries_run": collected.queries,
        "searches": collected.searches,
        "models_used": models,
        "tech_notes": collected.warnings,
        "warnings": _thin_sample_warning(relevant, state),
    }
