"""intake node: parse the raw request into a HiringRequest and judge whether it is clear.

Why: searching on an ambiguous role or location wastes API quota and yields a misleading brief.
The LLM parses and writes questions; code keeps the user's raw text, sets currency from the
country, asks its own question when a required field is missing, and enforces the round cap.
"""

from __future__ import annotations

import logging
from typing import Any

from scout.llm import StructuredCallError, structured_call
from scout.progress import report
from scout.prompts.intake import build_intake_messages
from scout.schemas import ClarityAssessment, HiringRequest
from scout.state import ScoutState

logger = logging.getLogger(__name__)

MAX_CLARIFY_ROUNDS = 2
"""Two rounds resolve almost every real ambiguity; a third question reads as an interrogation,
and a vague user must not be able to loop forever."""

CURRENCY_BY_COUNTRY = {"in": "INR", "us": "USD", "gb": "GBP"}
"""Job boards report pay in the country's currency, so currency follows country, not the LLM."""

ROLE_QUESTION = "Which job title should we research (for example Data Analyst)?"
LOCATION_QUESTION = "Which city should we search? We cover India, the US and the UK."


def is_searchable(request: HiringRequest) -> bool:
    """Role, location and a supported country are the minimum to query the job sources."""
    return bool(request.role and request.location and request.country_code)


def _finalise(parsed: HiringRequest, raw_text: str) -> HiringRequest:
    currency = CURRENCY_BY_COUNTRY.get(parsed.country_code or "")
    return parsed.model_copy(update={"raw_text": raw_text, "currency": currency})


def _questions(assessment: ClarityAssessment, request: HiringRequest) -> list[str]:
    """The LLM's questions; or code's own when the LLM calls the request clear but a
    required field is missing (the verdict is checked, not trusted)."""
    if not assessment.is_clear:
        return assessment.questions
    missing = []
    if not request.role:
        missing.append(ROLE_QUESTION)
    if not (request.location and request.country_code):
        missing.append(LOCATION_QUESTION)
    return missing


def _out_of_rounds_warning(request: HiringRequest, ambiguities: list[str]) -> str:
    if is_searchable(request):
        detail = "; ".join(ambiguities) or "the answers did not settle every question"
        return (
            f"Proceeding after {MAX_CLARIFY_ROUNDS} clarification rounds with the best reading "
            f"of the request ({request.role}, {request.location}). Still unclear: {detail}."
        )
    missing = " and ".join(
        name
        for name, value in (("role", request.role), ("location", request.location))
        if not value
    )
    rounds = f"{MAX_CLARIFY_ROUNDS} clarification rounds"
    return f"Stopped: no usable {missing or 'country'} after {rounds}."


def intake(state: ScoutState) -> dict[str, Any]:
    """Parse the request (plus any answers) and decide what the user must still be asked."""
    request = state["request"]
    rounds = state.get("clarify_rounds", 0)
    messages = build_intake_messages(request.raw_text, state.get("clarifications", []))
    report("intake", "Reading the request" if not rounds else "Reading your answers")
    try:
        assessment, model = structured_call(ClarityAssessment, messages, purpose="fast")
    except StructuredCallError as exc:
        logger.warning("Intake failed: %s", exc)
        return {
            "pending_questions": [],
            "warnings": ["The request could not be read automatically."],
            "tech_notes": [f"Intake model failed: {exc}"],
        }

    parsed = _finalise(assessment.parsed, request.raw_text)
    questions = _questions(assessment, parsed)
    update: dict[str, Any] = {"request": parsed, "models_used": [model], "pending_questions": []}
    if questions and rounds < MAX_CLARIFY_ROUNDS:
        update["pending_questions"] = questions
        report("intake", f"Need {len(questions)} answer(s) before searching")
    elif questions:
        update["warnings"] = [_out_of_rounds_warning(parsed, assessment.ambiguities)]
    else:
        report("intake", f"Request understood: {parsed.role} in {parsed.location}")
    return update
