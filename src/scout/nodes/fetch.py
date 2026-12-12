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
from scout.nodes.broaden import ENOUGH_POSTINGS, MAX_BROADENS, should_broaden
from scout.nodes.plan import describe_plan
from scout.progress import report
from scout.prompts.fetch import build_fetch_messages
from scout.schemas import COUNTRY_SEARCH_NAMES, Country, Posting, SearchPlan, SearchScope
from scout.sources.dedupe import remove_cross_source_duplicates
from scout.sources.search import PROCESS_RUN_ID, SearchResult, live_calls_left, search_jobs
from scout.state import ScoutState

logger = logging.getLogger(__name__)


class SearchArgs(BaseModel):
    """The arguments the model may choose, plus the plan's scope and remote filter, which
    code sets after validating the call (run_id too, at execution)."""

    title_variants: list[str]
    location: str
    country: Country
    max_days_old: int = 30
    target_postings: int = 100
    location_scope: SearchScope = "city"
    remote: bool = False

    def pinned_to(self, plan: SearchPlan) -> SearchArgs:
        return self.model_copy(
            update={"location_scope": plan.location_scope, "remote": plan.remote}
        )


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
    fresh = [v for v in args.title_variants if _norm(v) not in collected.searched]
    if not fresh:
        return
    args = args.model_copy(update={"title_variants": fresh})
    collected.searched.update(_norm(variant) for variant in fresh)
    result = _run_search(args, run_id)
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


def _model_calls(plan: SearchPlan, run_id: str) -> tuple[list[ToolCall], list[str], list[str]]:
    """Ask the model for search_jobs calls. Returns (calls, models used, warnings)."""
    try:
        calls_left = live_calls_left(run_id)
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
        ).pinned_to(plan)  # fmt: skip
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


def _market(
    plan: SearchPlan, totals: dict[str, int], in_hand: int
) -> tuple[dict[str, Any], list[str]]:
    """Adzuna's total for the main title, as the market size; or nothing, with a note.

    A total below the postings already in hand describes Adzuna's keyword match, not the
    market (the first live intern run: 0 for "ai engineer intern remote" with 30 postings
    found), so the outlook falls back to the relevant postings instead of calling the role
    rare.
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
    plan = state["plan"]
    report("fetch", f"Searching job sources: {describe_plan(plan)}")
    collected, models = _search_plan(plan, _run_id(config))
    known = state.get("postings", {})
    added = _cross_source(collected, known)
    new = added.postings
    everything = [*known.values(), *new.values()]
    relevant = len(relevant_ids(everything, plan.title_variants))
    report("fetch", f"{len(everything)} postings so far, {relevant} with a matching title")
    market, market_notes = _market(plan, collected.totals, relevant)
    return {
        **market,
        "postings": new,
        "raw_fetched_count": state.get("raw_fetched_count", 0) + collected.raw_count,
        "relevant_count": relevant,
        "sources_answered": sorted(collected.answered),
        "nothing_recorded": collected.nothing_recorded,
        "duplicates_removed": state.get("duplicates_removed", 0) + added.duplicates,
        "queries_run": collected.queries,
        "searches": collected.searches,
        "models_used": models,
        "tech_notes": list(dict.fromkeys([*collected.warnings, *added.notes, *market_notes])),
        "warnings": _thin_sample_warning(relevant, state),
    }
