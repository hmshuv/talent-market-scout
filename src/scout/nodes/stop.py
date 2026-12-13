"""stop node: end a run that cannot be searched with a clear, useful final message.

Why: after the clarification rounds run out (or intake fails), stopping silently would leave
the user guessing. The notice says what was understood, every question with the answer given,
what is missing and two requests that would work, keeping the level, work mode and country
already understood. It is built by code from state, so it cannot fail and costs no LLM call.
"""

from __future__ import annotations

from typing import Any

from scout import countries
from scout.brief.ad_tips import titled
from scout.nodes.analysis_failed import failure_message, fetched_ads
from scout.nodes.intake import MAX_CLARIFY_ROUNDS
from scout.progress import report
from scout.schemas import COUNTRY_SEARCH_NAMES, FetchedAd, HiringRequest, StopNotice, StopReason
from scout.sources.countries import nearest_searchable, searchable, why_not
from scout.sources.library import closest, library, replay_only
from scout.state import ScoutState

EXAMPLE_ROLES = ("Data Analyst", "Backend Engineer")
EXAMPLE_PLACES = ("Bangalore", "London")
"""Defaults for example requests: one Indian and one UK city, so users see both work."""
MAX_EXAMPLES = 2
"""StopNotice holds two example requests: enough to show the pattern, short to read."""

TRY_AGAIN = "Nothing in your request: try it again in a few minutes."
"""models_unavailable: the request was never read, so no field can be called missing."""
MISSING_ROLE = "A specific job title, e.g. Data Analyst rather than just 'analyst'."
MISSING_COUNTRY = "A country to search (a city or state is optional)."
NO_SIMILAR = "No similar saved searches."


def _understood(request: HiringRequest) -> list[str]:
    lines = []
    if request.role:
        lines.append(f"Role: {request.role}")
    if request.location:
        code = request.country_code
        country = countries.in_sentence(code) if code is not None else None
        whole = request.location_scope == "country"
        where = f"all of {request.location}" if whole else request.location
        lines.append(f"Location: {where}" + (f", {country}" if country and not whole else ""))
    if request.seniority != "any":
        lines.append(f"Seniority: {request.seniority}")
    if request.work_mode != "any":
        lines.append(f"Work mode: {request.work_mode}")
    if request.preferences:
        lines.append(f"Preferences: {', '.join(request.preferences)}")
    return lines


def _missing(request: HiringRequest) -> list[str]:
    missing = [] if request.role else [MISSING_ROLE]
    code = request.country_code
    if code is not None and not searchable(code):
        nearest = [countries.in_sentence(c) for c in nearest_searchable(code)]
        missing.append(
            f"{why_not(code, request.location)} Nearest countries we can search: "
            f"{', '.join(nearest)}."
        )
    elif request.location and not code:
        missing.append(
            f"A place we can search: '{request.location}' isn't a country we know, or could "
            "be in more than one."
        )
    elif not code:
        missing.append(MISSING_COUNTRY)
    return missing or [MISSING_ROLE]


def _example(role: str, request: HiringRequest, place: str) -> str:
    """'AI Engineer Intern, remote, India': the understood level and work mode kept."""
    titled_role = titled(role, request.seniority) if request.seniority != "any" else role
    mode = f", {request.work_mode}" if request.work_mode != "any" else ""
    return f"{titled_role}{mode}, {place}"


def _examples(request: HiringRequest) -> list[str]:
    """Two requests that would work, reusing whatever part of this request was usable: the
    country-wide search and one city in it, or two places when no country is known."""
    code = request.country_code
    if code is not None and not searchable(code):
        places = [COUNTRY_SEARCH_NAMES[c] for c in nearest_searchable(code)[:MAX_EXAMPLES]]
    elif code is not None:
        narrow = request.location if request.location_scope != "country" else None
        places = [COUNTRY_SEARCH_NAMES[code], narrow or countries.example_city(code)]
    else:
        places = list(EXAMPLE_PLACES)
    if request.role:
        return [_example(request.role, request, place) for place in places]
    pairs = zip(EXAMPLE_ROLES, places, strict=False)  # nearest may offer fewer places
    return [_example(role, request, place) for role, place in pairs]


NO_POSTINGS = (
    "Job postings: no enabled source returned any for the approved search (each source's "
    "problem is listed in the technical notes)."
)


NOT_RECORDED = (
    "A recording of this search: replay mode serves recorded searches only and makes no API calls."
)


def _reason(state: ScoutState) -> StopReason:
    """A run that searched stops only for lack of postings: not_recorded when no source had a
    recording (no call was made, so 'the search ran' would be false). Before a search, an
    unclear assessment always carries questions, so an unsearchable request with rounds left
    can only mean intake itself failed (its error is in the run's warnings)."""
    if state.get("retry_analysis") is False:
        return "analysis_failed"
    if "plan" in state and "sources_answered" in state:
        return "not_recorded" if state.get("nothing_recorded") else "no_postings"
    if state.get("models_unavailable"):
        return "models_unavailable"
    return (
        "still_unclear"
        if state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS
        else ("not_understood")
    )


def _suggestions(request: HiringRequest) -> list[str]:
    """Replay mode: only related recorded searches (same role family or country), closest
    first; anything else would stop again or be noise. Live mode: the request's own level,
    mode and country, or the nearest searchable countries when its own isn't covered."""
    if replay_only():
        recorded = closest(
            request.role, library(), MAX_EXAMPLES, request.location, request.country_code
        )
        return [search.request_text for search in recorded]
    return _examples(request)


def _not_recorded_message(suggestions: list[str], refused: str | None = None) -> str:
    replayable = (
        f" Recorded searches you can replay: {'; '.join(suggestions)}."
        if suggestions
        else f" {NO_SIMILAR}"
    )
    if refused:
        return f"This search hasn't been recorded, so there is no data to analyse. {refused}"
    return (
        "This search hasn't been recorded, and live mode is off, so there is no data to "
        f"analyse.{replayable}"
    )


ANALYSIS_LATER = (
    "An analysis of these ads: ask again later, when the AI models have room. Nothing was "
    "computed from them, so this run has no figures."
)


def _analysis_failed_notice(state: ScoutState) -> StopNotice:
    """Ads were found but not analysed: list them with links, never a figure."""
    request = state["request"]
    return StopNotice(
        reason="analysis_failed",
        message=failure_message(state),
        understood=_understood(request),
        answers=state.get("clarifications", []),
        missing=[ANALYSIS_LATER],
        example_requests=[request.raw_text],
        ads=fetched_ads(state),
    )


def _retry(state: ScoutState) -> list[str]:
    """The same request to send again; none for a refinement, whose text alone ('remote
    roles only') would start an unrelated search instead of refining the brief."""
    return [] if state.get("parent_run") else [state["request"].raw_text]


def build_stop_notice(state: ScoutState) -> StopNotice:
    request = state["request"]
    reason = _reason(state)
    if reason == "analysis_failed":
        return _analysis_failed_notice(state)
    suggestions = _suggestions(request)
    messages: dict[StopReason, str] = {
        "still_unclear": f"No search was run: after {MAX_CLARIFY_ROUNDS} rounds of questions "
        "the request is still missing something a job search needs.",
        "not_understood": "No search was run: the request could not be interpreted (see run "
        "notes).",
        "models_unavailable": "No search was run: the AI models that read requests are busy "
        "or out of quota right now, so your request wasn't read.",
        "no_postings": "No brief was written: no job source returned a posting to analyse.",
        "not_recorded": _not_recorded_message(suggestions, state.get("live_refused")),
    }
    missing = {
        "no_postings": [NO_POSTINGS],
        "not_recorded": [NOT_RECORDED],
        "models_unavailable": [TRY_AGAIN],
    }
    return StopNotice(
        reason=reason,
        message=messages[reason],
        understood=_understood(request),
        answers=state.get("clarifications", []),
        missing=missing.get(reason) or _missing(request),
        example_requests=_retry(state) if reason == "models_unavailable" else suggestions,
    )


def stop(state: ScoutState) -> dict[str, Any]:
    """Final node for unsearchable requests: write the stop notice."""
    notice = build_stop_notice(state)
    whys = {
        "no_postings": "no postings to analyse",
        "not_recorded": "this search isn't recorded",
        "analysis_failed": "the ads could not be analysed",
        "models_unavailable": "the AI models are busy",
    }
    why = whys.get(notice.reason, "cannot search yet")
    report("stop", f"Stopping: {why}")
    return {"stop_notice": notice}


def ad_line(ad: FetchedAd) -> str:
    """'Developer Advocate · Ericsson · Stockholm · https://...' (missing parts left out)."""
    return " · ".join(part for part in (ad.title, ad.company, ad.location, ad.url) if part)


def format_stop_notice(notice: StopNotice) -> str:
    """Plain-text rendering for the terminal; the UI renders the same object its own way."""
    understood = notice.understood or ["Nothing specific enough to search yet."]
    lines = [notice.message, "", "What I understood:"]
    lines += [f"  - {line}" for line in understood]
    if notice.answers:
        lines += ["", "Questions and your answers:"]
        lines += [f"  - {qa.question} -> {qa.answer}" for qa in notice.answers]
    if notice.ads:
        lines += [
            "",
            f"Ads found ({len(notice.ads)}):",
            *(f"  - {ad_line(ad)}" for ad in notice.ads),
        ]
    lines += ["", "What is still missing:", *(f"  - {line}" for line in notice.missing)]
    if not notice.example_requests:
        return "\n".join([*lines, "", NO_SIMILAR])
    lines += [
        "",
        "Try a request like:",
        *(f'  - "{example}"' for example in notice.example_requests),
    ]
    return "\n".join(lines)
