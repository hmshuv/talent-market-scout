"""Typed graph state for the Talent Market Scout agent.

Every field is listed with: who writes it, who reads it, and why it exists.
Fields with a reducer (Annotated[..., reducer]) are *merged* across node updates
instead of overwritten — needed for parallel Send branches and for accumulating logs.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from scout.schemas import (
    QA,
    AnalysisFailure,
    BatchExtraction,
    ClarifyQuestion,
    DroppedSkill,
    HiringRequest,
    MarketBrief,
    MarketMetrics,
    Posting,
    PostingExtraction,
    SearchPlan,
    StopNotice,
)


def merge_postings(left: dict[str, Posting], right: dict[str, Posting]) -> dict[str, Posting]:
    """Reducer: union of postings keyed by source id (Adzuna ids are bare, JSearch ids prefixed)."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class ScoutState(TypedDict, total=False):
    # --- Intake & clarification -------------------------------------------
    trace_path: str
    """Persisted event log, including runs that stop before a brief is available."""
    approved_scope: SearchPlan
    """Retain the approved geography when broadening a retrieval query."""
    approved_at: float
    """Epoch seconds of plan approval: model calls end by RUN_DEADLINE_S after it."""
    wider_ids: list[str]
    """New posting IDs first observed on the country pass, before relevance checks."""
    latest_answer_count: int
    """Only answers submitted alongside an opt-in can become new suggestions."""
    remember: bool
    """One explicit opt-in for the current request or clarification."""
    saved_fields: dict[str, str]
    """Inherited defaults shown with individual remove controls before search."""
    reconsider: bool
    """A removed default requires intake again before approving any query."""
    parent_run: str
    """Explicitly selected earlier thread, scoped to this profile by the server."""
    live_refused: str
    """Why a visitor cap refused this web run a live search (sources/public.py), in the
    visitor's words: the run uses saved data, and a stop notice says why instead of 'off'."""
    owner: str
    """Opaque profile id for checking access before resuming a paused run."""
    tool_steps: int
    """Cumulative count of fetch tool invocations across broadening, including fallback."""
    display_currency: str | None
    """Optional ISO label for local pay. Never used for exchange rate calculations."""
    preferred_sources: list[str]
    """Explicit source preferences can narrow but never extend the configured allowlist."""
    request: HiringRequest
    """Parsed request. Written by intake (re-parsed after each clarification). Read by plan."""

    pending_questions: list[ClarifyQuestion]
    """Questions to show at the next interrupt, each tagged role or location. Written by
    intake; read by clarify, which records the topic with the answer."""

    clarifications: Annotated[list[QA], operator.add]
    """Every Q&A pair so far (append-only). Written by clarify; read by intake + run notes."""

    clarify_rounds: int
    """How many times we paused to ask. Caps the loop at 2 so a vague user can't loop forever."""

    assumptions: Annotated[list[str], operator.add]
    """Readings intake made to keep a request searchable ('anywhere' -> all of India). Shown
    first among the brief's assumptions (deduplicated: intake re-runs after each answer)."""

    stop_notice: StopNotice
    """Why the run ended without searching, what was understood and what is missing.
    Written by stop; read by the CLI and the UI. Absent on runs that produce a brief."""

    # --- Planning ----------------------------------------------------------
    plan: SearchPlan
    """Search plan. Written by plan / broaden / approve_plan (user edits). Read by fetch."""

    plan_edits: Annotated[list[str], operator.add]
    """User edits to the plan at the approval pause, for run notes."""

    # --- Fetching ----------------------------------------------------------
    postings: Annotated[dict[str, Posting], merge_postings]
    """Deduped postings keyed by id. Merged across fetch attempts."""

    raw_fetched_count: int
    """Total postings returned before dedupe (to report dedupe effect)."""

    relevant_count: int
    """Postings whose title passes the relevance prefilter (analysis/relevance.py), counted
    over all postings so far. Written by fetch; read by route_after_fetch (the 30-posting
    threshold) and run notes, which pair it with len(postings): '112 fetched, 97 relevant'."""

    market_size: int
    """Adzuna's own count of ads matching the main (first) title variant on its latest search.
    Written by fetch; a market-wide demand signal for the outlook, cited with its query."""

    market_query: str
    """The search market_size counts, e.g. '"Data Analyst" in Bangalore, India, last 30 days'.
    An API total has no posting ids, so the brief cites this query as its evidence instead."""

    queries_run: Annotated[list[str], operator.add]
    """Technical log of every tool call and API page, with where each page came from."""

    searches: Annotated[list[str], operator.add]
    """The searches in plain words for the client: title, place, recency and postings found."""

    broaden_attempts: int
    """0..2. Read by route_after_fetch to stop the broaden loop."""

    sources_answered: list[str]
    """Labels of the sources that served at least one page on the latest fetch. Read by
    route_after_fetch: with no postings and no source answering, broadening cannot help."""
    nothing_recorded: bool
    """The last fetch was a replay miss for every source: no recording, no API call. The stop
    notice must then say so, not that the search ran and found nothing."""

    duplicates_removed: int
    """Cross-source duplicates dropped so far (sources/dedupe.py), for the source split."""

    # --- Analysis ----------------------------------------------------------
    batch_results: Annotated[list[BatchExtraction], operator.add]
    """One entry per parallel analyse_batch branch (Send). Merged by reducer."""

    extractions: dict[str, PostingExtraction]
    """Posting id -> verified extraction, for analysed postings the LLM judged relevant.
    Written by merge; the base of every metric."""

    irrelevant_ids: list[str]
    """Analysed postings the LLM judged to be a different role. Written by merge, for notes."""

    extraction_cache_hits: Annotated[int, operator.add]
    """Postings whose extraction was read from the cache instead of an LLM call. Summed across
    analyse_batch branches; shown in run notes so a reader knows a rerun cost nothing."""

    unanalysed_ids: list[str]
    """Fetched postings no model analysed, as of the last merge. Read by route_after_merge,
    and by a retry, which sends only these back to analysis."""

    analysis_attempt: int
    """0 for the first analysis; +1 for each Retry analysis the user asks for."""

    analysis_failures: Annotated[list[AnalysisFailure], operator.add]
    """Batches that left postings unanalysed, tagged with their attempt, so the pause can say
    whether the models were at capacity on the latest one."""

    retry_analysis: bool
    """The user's answer at the analysis_failed pause: True retries, False stops."""

    models_unavailable: bool
    """Intake failed because no model answered (quota, rate limit, stall), not because the
    request was unreadable: the stop notice says to try again instead of how to rephrase."""

    dropped_skills: Annotated[list[DroppedSkill], operator.add]
    """Extracted skills their posting's text does not name. Written by analyse_batch (from
    verify_extraction); merge turns them into ONE run-level warning, not one per posting."""

    metrics: MarketMetrics
    """Python-computed numbers (counts, salary percentiles, skill counts, outlook score)
    with evidence id lists. Written by compute_metrics. The ONLY source of numbers for the
    brief."""

    # --- Output ------------------------------------------------------------
    brief: MarketBrief | None
    """The assembled brief. Written by write_brief (model draft or templates); read by render."""

    brief_markdown: str
    """The client Markdown. Written by render; shown by the CLI and the UI."""

    output_dir: str
    """runs/<timestamp>_<slug>/ holding brief.json, brief.md and transcript.json. By render."""

    # --- Cross-cutting -----------------------------------------------------
    warnings: Annotated[list[str], operator.add]
    """Caveats a client should read (thin sample, broadened search, postings left out). Shown
    in the brief's run notes and given to the brief writer as context."""

    tech_notes: Annotated[list[str], operator.add]
    """How the run was served, for a reviewer (replay fixtures, model failovers, cache and
    verification notes). Shown under the brief's collapsed technical details, never to the
    brief writer."""

    models_used: Annotated[list[str], operator.add]
    """Which model served each LLM call (shows when the fallback kicked in)."""
