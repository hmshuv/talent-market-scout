"""stop node: end a run that cannot be searched with a clear, useful final message.

Why: after the clarification rounds run out (or intake fails), stopping silently would leave
the user guessing. The notice says what was understood, every question with the answer given,
what is missing and two requests that would work, keeping the level, work mode and country
already understood. It is built by code from state, so it cannot fail and costs no LLM call.
"""

from __future__ import annotations

from typing import Any

from scout.brief.ad_tips import titled
from scout.nodes.intake import MAX_CLARIFY_ROUNDS
from scout.progress import report
from scout.schemas import COUNTRY_SEARCH_NAMES, HiringRequest, StopNotice, StopReason
from scout.sources.library import closest, library, replay_only
from scout.state import ScoutState

COUNTRY_NAMES = {"in": "India", "us": "the US", "gb": "the UK"}
EXAMPLE_ROLES = ("Data Analyst", "Backend Engineer")
EXAMPLE_PLACES = ("Bangalore", "London")
"""Defaults for example requests: one Indian and one UK city, so users see both work."""
MAX_EXAMPLES = 2
"""StopNotice holds two example requests: enough to show the pattern, short to read."""
EXAMPLE_CITY = {"in": "Bangalore", "us": "New York", "gb": "London"}
"""A city in the understood country, for the narrower of the two example requests."""

MISSING_ROLE = "A specific job title, e.g. Data Analyst rather than just 'analyst'."
MISSING_COUNTRY = "A country to search: India, the US or the UK (a city or state is optional)."


def _understood(request: HiringRequest) -> list[str]:
    lines = []
    if request.role:
        lines.append(f"Role: {request.role}")
    if request.location:
        country = COUNTRY_NAMES.get(request.country_code or "")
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
    if request.location and not request.country_code:
        missing.append(
            f"A place we can search: '{request.location}' is outside India, the US and the "
            "UK, or could be in more than one of them."
        )
    elif not request.country_code:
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
    if request.country_code:
        country = COUNTRY_SEARCH_NAMES[request.country_code]
        narrow = request.location if request.location_scope != "country" else None
        places = [country, narrow or EXAMPLE_CITY[request.country_code]]
    else:
        places = list(EXAMPLE_PLACES)
    if request.role:
        return [_example(request.role, request, place) for place in places]
    return [
        _example(role, request, place) for role, place in zip(EXAMPLE_ROLES, places, strict=True)
    ]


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
    if "plan" in state and "sources_answered" in state:
        return "not_recorded" if state.get("nothing_recorded") else "no_postings"
    return (
        "still_unclear"
        if state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS
        else ("not_understood")
    )


def _suggestions(request: HiringRequest) -> list[str]:
    """Replay mode: only recorded searches, closest role first (anything else would stop
    again). Live mode: the request's own level, mode and country."""
    if replay_only():
        recorded = closest(
            request.role, library(), MAX_EXAMPLES, request.location, request.country_code
        )
        return [search.request_text for search in recorded]
    return _examples(request)


def _not_recorded_message(suggestions: list[str]) -> str:
    replayable = (
        f" Recorded searches you can replay: {'; '.join(suggestions)}." if suggestions else ""
    )
    return (
        "This search hasn't been recorded, and live mode is off, so there is no data to "
        f"analyse.{replayable}"
    )


def build_stop_notice(state: ScoutState) -> StopNotice:
    request = state["request"]
    reason = _reason(state)
    suggestions = _suggestions(request)
    messages: dict[StopReason, str] = {
        "still_unclear": f"No search was run: after {MAX_CLARIFY_ROUNDS} rounds of questions "
        "the request is still missing something a job search needs.",
        "not_understood": "No search was run: the request could not be interpreted (see run "
        "notes).",
        "no_postings": "No brief was written: no job source returned a posting to analyse.",
        "not_recorded": _not_recorded_message(suggestions),
    }
    missing = {"no_postings": [NO_POSTINGS], "not_recorded": [NOT_RECORDED]}
    return StopNotice(
        reason=reason,
        message=messages[reason],
        understood=_understood(request),
        answers=state.get("clarifications", []),
        missing=missing.get(reason) or _missing(request),
        example_requests=suggestions,
    )


def stop(state: ScoutState) -> dict[str, Any]:
    """Final node for unsearchable requests: write the stop notice."""
    notice = build_stop_notice(state)
    whys = {"no_postings": "no postings to analyse", "not_recorded": "this search isn't recorded"}
    why = whys.get(notice.reason, "cannot search yet")
    report("stop", f"Stopping: {why}")
    return {"stop_notice": notice}


def format_stop_notice(notice: StopNotice) -> str:
    """Plain-text rendering for the terminal; the UI renders the same object its own way."""
    understood = notice.understood or ["Nothing specific enough to search yet."]
    lines = [notice.message, "", "What I understood:"]
    lines += [f"  - {line}" for line in understood]
    if notice.answers:
        lines += ["", "Questions and your answers:"]
        lines += [f"  - {qa.question} -> {qa.answer}" for qa in notice.answers]
    lines += ["", "What is still missing:", *(f"  - {line}" for line in notice.missing)]
    if not notice.example_requests:
        return "\n".join([*lines, "", "No searches have been recorded yet."])
    lines += [
        "",
        "Try a request like:",
        *(f'  - "{example}"' for example in notice.example_requests),
    ]
    return "\n".join(lines)
