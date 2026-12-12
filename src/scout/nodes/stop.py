"""stop node: end a run that cannot be searched with a clear, useful final message.

Why: after the clarification rounds run out (or intake fails), stopping silently would leave
the user guessing. The notice says what was understood, what is missing and two requests that
would work. It is built by code from state, so it cannot fail and costs no LLM call.
"""

from __future__ import annotations

from typing import Any

from scout.nodes.intake import MAX_CLARIFY_ROUNDS
from scout.progress import report
from scout.schemas import HiringRequest, StopNotice, StopReason
from scout.state import ScoutState

COUNTRY_NAMES = {"in": "India", "us": "the US", "gb": "the UK"}
EXAMPLE_ROLES = ("Data Analyst", "Backend Engineer")
EXAMPLE_CITIES = ("Bangalore", "London")
"""Defaults for example requests: one Indian and one UK city, so users see both work."""

MISSING_ROLE = "A specific job title, e.g. Data Analyst rather than just 'analyst'."
MISSING_LOCATION = "A city in India, the US or the UK."


def _understood(request: HiringRequest, answered: int) -> list[str]:
    lines = []
    if request.role:
        lines.append(f"Role: {request.role}")
    if request.location:
        country = COUNTRY_NAMES.get(request.country_code or "")
        lines.append(f"Location: {request.location}" + (f", {country}" if country else ""))
    if request.seniority != "any":
        lines.append(f"Seniority: {request.seniority}")
    if request.work_mode != "any":
        lines.append(f"Work mode: {request.work_mode}")
    if answered:
        lines.append(f"Answers given: {answered}")
    return lines


def _missing(request: HiringRequest) -> list[str]:
    missing = [] if request.role else [MISSING_ROLE]
    if request.location and not request.country_code:
        missing.append(
            f"A location we can search: '{request.location}' is outside India, the US and the "
            "UK, or could be in more than one of them."
        )
    elif not request.location:
        missing.append(MISSING_LOCATION)
    return missing or [MISSING_ROLE]


def _examples(request: HiringRequest) -> list[str]:
    """Two requests that would work, reusing whatever part of this request was usable."""
    if request.role:
        return [f"{request.role}, {city}" for city in EXAMPLE_CITIES]
    if request.location and request.country_code:
        return [f"{role}, {request.location}" for role in EXAMPLE_ROLES]
    return [f"{role}, {city}" for role, city in zip(EXAMPLE_ROLES, EXAMPLE_CITIES, strict=True)]


NO_POSTINGS = (
    "Job postings: no enabled source returned any for the approved search (each source's "
    "problem is listed in the technical notes)."
)


def _reason(state: ScoutState) -> StopReason:
    """A run that searched stops only for lack of postings. Before a search, an unclear
    assessment always carries questions, so an unsearchable request with rounds left can only
    mean intake itself failed (its error is in the run's warnings)."""
    if "plan" in state and "sources_answered" in state:
        return "no_postings"
    return (
        "still_unclear"
        if state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS
        else ("not_understood")
    )


def build_stop_notice(state: ScoutState) -> StopNotice:
    request = state["request"]
    reason = _reason(state)
    messages: dict[StopReason, str] = {
        "still_unclear": f"No search was run: after {MAX_CLARIFY_ROUNDS} rounds of questions "
        "the request is still missing something a job search needs.",
        "not_understood": "No search was run: the request could not be interpreted (see run "
        "notes).",
        "no_postings": "No brief was written: the search ran, but no job source returned a "
        "posting to analyse.",
    }
    return StopNotice(
        reason=reason,
        message=messages[reason],
        understood=_understood(request, len(state.get("clarifications", []))),
        missing=[NO_POSTINGS] if reason == "no_postings" else _missing(request),
        example_requests=_examples(request),
    )


def stop(state: ScoutState) -> dict[str, Any]:
    """Final node for unsearchable requests: write the stop notice."""
    notice = build_stop_notice(state)
    why = "no postings to analyse" if notice.reason == "no_postings" else "cannot search yet"
    report("stop", f"Stopping: {why}")
    return {"stop_notice": notice}


def format_stop_notice(notice: StopNotice) -> str:
    """Plain-text rendering for the terminal; the UI renders the same object its own way."""
    understood = notice.understood or ["Nothing specific enough to search yet."]
    lines = [notice.message, "", "What I understood:"]
    lines += [f"  - {line}" for line in understood]
    lines += ["", "What is still missing:", *(f"  - {line}" for line in notice.missing)]
    lines += [
        "",
        "Try a request like:",
        *(f'  - "{example}"' for example in notice.example_requests),
    ]
    return "\n".join(lines)
