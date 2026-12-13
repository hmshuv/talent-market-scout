"""intake node: parse the raw request into a HiringRequest and judge whether it is clear.

Why: searching on an ambiguous role or place wastes API quota and yields a misleading brief.
The LLM parses and writes questions; code owns what decides the search:
  - a city is never required: a role and a country are enough (country-wide search), so
    location questions are dropped once a country is known;
  - a vague place answer ('anywhere', "doesn't matter") means country-wide, never another
    question; with no country at all it means DEFAULT_COUNTRY, recorded as an assumption;
  - intern words (intern, fresher, trainee, 0-1 years) set the level, PPO words leave the
    role and become a preference (analysis/hiring_terms.py);
  - the user's raw text, the currency and the round cap.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from scout import memory
from scout.analysis.hiring_terms import (
    PPO_PREFERENCE,
    is_vague_place,
    mentions_conversion,
    names_intern_level,
    without_conversion_terms,
)
from scout.knowledge import contains, entries, hints
from scout.llm import StructuredCallError, structured_call
from scout.progress import report
from scout.prompts.intake import build_intake_messages
from scout.schemas import (
    COUNTRY_SEARCH_NAMES,
    MAX_CLARIFY_QUESTIONS,
    QA,
    ClarifyQuestion,
    ClarityAssessment,
    Country,
    HiringRequest,
)
from scout.state import ScoutState
from scout.tools import intake_cache
from scout.trace import emit

logger = logging.getLogger(__name__)

MAX_CLARIFY_ROUNDS = 2
"""Two rounds resolve almost every real ambiguity; a third question reads as an interrogation,
and a vague user must not be able to loop forever."""

CURRENCY_BY_COUNTRY = {"in": "INR", "us": "USD", "gb": "GBP"}
"""Job boards report pay in the country's currency, so currency follows country, not the LLM."""

DEFAULT_COUNTRY: Country = "in"
"""Used only when a place answer is vague and nothing names a country. India: the market the
product serves first. Safe because the plan shows it for approval before any call is spent."""

COUNTRY_ALIASES: dict[Country, tuple[str, ...]] = {
    "in": ("india", "bharat"),
    "us": ("us", "usa", "united states", "united states of america", "america"),
    "gb": ("uk", "united kingdom", "great britain", "britain", "england"),
}
"""Location strings that name a whole country, so 'India' is read as country-wide."""

ROLE_QUESTION = ClarifyQuestion(
    about="role", text="Which job title should we research (for example Data Analyst)?"
)
LOCATION_QUESTION = ClarifyQuestion(
    about="location",
    text="Which country should we search: India, the US or the UK? Add a city or state "
    "to narrow it.",
)


def is_searchable(request: HiringRequest) -> bool:
    """A role and a supported country are the minimum: a city or state only narrows it.
    (finalise sets location to the country's name for a country-wide search.)"""
    return bool(request.role and request.country_code and request.location)


def _vague_place_answer(clarifications: list[QA]) -> str | None:
    """The latest answer to a location question, if it names no place ('anywhere')."""
    latest = next((qa for qa in reversed(clarifications) if qa.about == "location"), None)
    return latest.answer if latest is not None and is_vague_place(latest.answer) else None


def _names_country(location: str | None, country: Country) -> bool:
    return (location or "").strip().casefold() in COUNTRY_ALIASES[country]


def _place(parsed: HiringRequest, vague: str | None) -> tuple[dict[str, Any], list[str]]:
    """Scope, location and country as a search needs them, and any assumption made.

    A named city or state keeps its scope; anything else with a known country (the
    country's name, 'remote', a vague answer, no place at all) is a country-wide search.
    """
    scope, work_mode, country = parsed.location_scope, parsed.work_mode, parsed.country_code
    if scope == "remote":
        scope, work_mode = "country", "remote"
    assumptions: list[str] = []
    if country is None and vague is not None:
        country = DEFAULT_COUNTRY
        assumptions.append(
            f"No country was named ('{vague}'), so all of {COUNTRY_SEARCH_NAMES[country]} "
            "was searched."
        )
    if country is None:
        return {"location_scope": scope, "work_mode": work_mode}, assumptions
    narrow = bool(parsed.location) and scope != "country"
    narrow = narrow and not _names_country(parsed.location, country)
    if not narrow and vague is not None and not assumptions:
        name = COUNTRY_SEARCH_NAMES[country]
        assumptions.append(f"'{vague}' was read as anywhere in {name}: a country-wide search.")
    kept_scope = scope if scope in ("city", "region") else "city"
    fields = {
        "location_scope": kept_scope if narrow else "country",
        "location": parsed.location if narrow else COUNTRY_SEARCH_NAMES[country],
        "country_code": country,
        "work_mode": work_mode,
    }
    return fields, assumptions


def _hiring_terms(parsed: HiringRequest, said: str) -> dict[str, Any]:
    """Level and preferences from the user's own words, which the parse may have missed."""
    fields: dict[str, Any] = {}
    if names_intern_level(said):
        fields["seniority"] = "intern"
    if parsed.role and mentions_conversion(parsed.role):
        fields["role"] = without_conversion_terms(parsed.role) or None
    if mentions_conversion(said) and PPO_PREFERENCE not in parsed.preferences:
        fields["preferences"] = [*parsed.preferences, PPO_PREFERENCE]
    return fields


def finalise(
    parsed: HiringRequest, raw_text: str, clarifications: list[QA]
) -> tuple[HiringRequest, list[str]]:
    """The parse with code-owned fields applied, and the assumptions that made it searchable."""
    said = " ".join([raw_text, *(qa.answer for qa in clarifications)])
    place, assumptions = _place(parsed, _vague_place_answer(clarifications))
    request = parsed.model_copy(
        update={**place, **_hiring_terms(parsed, said), "raw_text": raw_text}
    )
    currency = CURRENCY_BY_COUNTRY.get(request.country_code or "")
    return request.model_copy(update={"currency": currency}), assumptions


def questions_to_ask(
    assessment: ClarityAssessment, request: HiringRequest
) -> list[ClarifyQuestion]:
    """The LLM's questions minus location ones once a country is known, plus code's own for
    a required field nobody asked about (the verdict is checked, not trusted)."""
    asked = [] if assessment.is_clear else assessment.questions
    kept = [q for q in asked if not (q.about == "location" and request.country_code)]
    topics = {q.about for q in kept}
    if not request.role and "role" not in topics:
        kept.append(ROLE_QUESTION)
    if not request.country_code and "location" not in topics:
        kept.append(LOCATION_QUESTION)
    return kept[:MAX_CLARIFY_QUESTIONS]


REGION_QUESTION = "Whole state, or a specific city?"


def options_for(q: ClarifyQuestion, raw: str) -> ClarifyQuestion:
    """Render the same choices in the sentence and in the controls."""
    if q.text == REGION_QUESTION:
        return q
    choices = q.options
    if not choices and q.about == "role":
        families = {
            "engineer": [
                "Software Engineer",
                "Data Engineer",
                "Mechanical Engineer",
                "Civil Engineer",
            ],
            "analyst": ["Data Analyst", "Business Analyst", "Financial Analyst"],
            "marketing": [
                "Marketing Manager",
                "Digital Marketing Specialist",
                "Product Marketing Manager",
            ],
        }
        choices = next(
            (v for k, v in families.items() if contains(raw, k)),
            ["Data Analyst", "Software Engineer", "Product Manager"],
        )
    elif not choices:
        choices = (
            ["Cambridge, UK", "Cambridge, MA, US"]
            if contains(raw, "Cambridge")
            else ["India", "US", "UK"]
        )
    options = list(dict.fromkeys(x.strip() for x in choices if x.strip()))
    stem = "Which role should we research?" if q.about == "role" else "Where should we search?"
    return q.model_copy(update={"text": stem + " " + " · ".join(options), "options": options})


def _out_of_rounds_warning(request: HiringRequest, ambiguities: list[str]) -> str:
    rounds = f"{MAX_CLARIFY_ROUNDS} clarification rounds"
    if is_searchable(request):
        detail = "; ".join(ambiguities) or "the answers did not settle every question"
        return (
            f"Proceeding after {rounds} with the best reading of the request "
            f"({request.role}, {request.location}). Still unclear: {detail}."
        )
    missing = " and ".join(
        name
        for name, value in (("role", request.role), ("country", request.country_code))
        if not value
    )
    return f"Stopped: no usable {missing} after {rounds}."


def _parse(
    raw: str, answers: list[QA], known: dict[str, Any], notes: list[str], use_cache: bool
) -> tuple[ClarityAssessment, list[str]]:
    """Only the neutral, validated parse is cached. User defaults are reapplied on every hit."""
    identity = intake_cache.key(raw, answers, memory.context()[1]) if use_cache else ""
    if use_cache:
        try:
            cached = intake_cache.lookup(identity)
            emit(
                "cache", "Intake hit" if cached else "Intake miss", cache="intake", hit=bool(cached)
            )
            if cached:
                return cached, []
        except (OSError, sqlite3.Error) as exc:
            notes.append(f"Intake cache unavailable: {exc}")
    messages = build_intake_messages(raw, answers, known)
    assessment, model = structured_call(ClarityAssessment, messages, purpose="fast")
    if use_cache:
        try:
            assessment = intake_cache.lookup(identity, assessment) or assessment
        except (OSError, sqlite3.Error) as exc:
            notes.append(f"Cannot save intake parse: {exc}")
    return assessment, [model]


def _resolved(raw: str, answers: list[QA]) -> dict[str, Any]:
    """Later answers take precedence over the original wording."""
    known = hints(raw)
    for answer in answers:
        if REGION_QUESTION in answer.question and contains(answer.answer, "whole state"):
            known.update(hints(answer.answer))
            continue
        if answer.about == "role" and known.get("role") is None:
            known.pop("role", None)
        if answer.about == "location" and known.get("country_code") is None:
            for key in ("location", "location_scope", "country_code"):
                known.pop(key, None)
        known.update(hints(answer.answer))
    return known


def intake(state: ScoutState, *, use_cache: bool = True) -> dict[str, Any]:
    """Parse the request (plus any answers) and decide what the user must still be asked."""
    request = state["request"]
    rounds = state.get("clarify_rounds", 0)
    clarifications = state.get("clarifications", [])
    known = _resolved(request.raw_text, clarifications)
    notes: list[str] = []
    report("intake", "Reading the request" if not rounds else "Reading your answers")
    prompt_text = request.raw_text
    try:
        prior = memory.parent(state.get("parent_run", ""))
        if prior:
            prompt_text = (
                f"Earlier approved fields: {prior['fields']}. Keep unmodified fields. "
                f"The new request overrides them: {request.raw_text}"
            )
    except (sqlite3.Error, OSError) as exc:
        notes.append(f"Earlier context unavailable: {exc}")
    try:
        assessment, models = _parse(prompt_text, clarifications, known, notes, use_cache)
    except StructuredCallError as exc:
        logger.warning("Intake failed: %s", exc)
        return {
            "pending_questions": [],
            "warnings": ["The request could not be read automatically."],
            "tech_notes": [f"Intake model failed: {exc}"],
        }

    fields = {
        k: v for k, v in known.items() if k in HiringRequest.model_fields and k != "preferences"
    }
    # The model cannot add preferences by rewriting the user's own words.
    parsed = assessment.parsed.model_copy(update={**fields, "raw_text": request.raw_text})
    currency = None
    sources: list[str] = []
    used: list[str] = []
    inherited: dict[str, str] = {}
    latest_count = state.get("latest_answer_count", 1)
    refine = bool(state.get("parent_run"))
    remember = state.get("remember", False) and not refine
    try:
        parsed, used, sources, currency = memory.defaults(
            parsed,
            clarifications,
            blocked="country_code" in known or bool(parsed.location),
            remember=remember,
            refine=refine,
            latest_count=latest_count,
            inherited=inherited,
        )
    except (sqlite3.Error, OSError) as exc:
        notes.append(f"Preferences unavailable: {exc}")
    parsed, assumptions = finalise(parsed, request.raw_text, clarifications)
    questions = questions_to_ask(assessment, parsed)
    if known.get("role"):
        questions = [q for q in questions if q.about != "role"]
    if parsed.location_scope == "region" and not any(
        REGION_QUESTION in a.question for a in clarifications
    ):
        cities = [
            k
            for k, v in entries("locations").items()
            if v["scope"] == "city" and v["region"] == parsed.location
        ]
        questions = [q for q in questions if q.about != "location"][: MAX_CLARIFY_QUESTIONS - 1]
        questions.append(
            ClarifyQuestion(
                about="location", text=REGION_QUESTION, options=[*cities[:3], "Whole state"]
            )
        )
    try:
        if not refine:
            questions = memory.suggest(
                request.raw_text, clarifications[-latest_count:], questions, remember=remember
            )
    except (sqlite3.Error, OSError) as exc:
        notes.append(f"Clarification memory unavailable: {exc}")
    update: dict[str, Any] = {
        "request": parsed,
        "models_used": models,
        "remember": False,
        "saved_fields": inherited,
        "reconsider": False,
        "preferred_sources": sources,
        "display_currency": currency,
        **({"tech_notes": notes} if notes else {}),
        "pending_questions": [],
        "assumptions": [*used, *assumptions],
    }
    questions = [options_for(q, request.raw_text) for q in questions]
    if questions and rounds < MAX_CLARIFY_ROUNDS:
        update["pending_questions"] = questions
        report("intake", f"Need {len(questions)} answer(s) before searching")
    elif questions:
        update["warnings"] = [_out_of_rounds_warning(parsed, assessment.ambiguities)]
    else:
        report("intake", f"Request understood: {parsed.role}, {parsed.location}")
    return update
