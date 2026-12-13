"""scout-eval-intake: run only the intake step on the robustness set and print a table.

Why: intake decides what every later step spends API calls on, and its model is the part
most likely to read a messy request differently from one day to the next. Each case's parse,
questions and route are checked against tests/robustness/requests.yaml.

By default the model is scripted (offline, free): it answers as the case expects, so the
run checks the code's half of intake, as tests/test_robustness.py does. --live calls the
real fast chain, capped by --max-calls: one live pass of 31 cases with three trials spent a
whole Gemini daily quota on 13 Dec 2026, so live runs are opt-in and bounded.

Run: uv run scout-eval-intake [path] [--repeat N] [--live --max-calls N]
Exit code: 0 if every case matches, 1 if any differs or the budget ran out, 2 for config.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import yaml
from pydantic import BaseModel, Field

from scout.config import ConfigError, get_settings
from scout.graph import route_after_intake
from scout.llm import CallBudget, call_budget
from scout.nodes import intake as intake_node
from scout.nodes.clarify import pair_answers
from scout.nodes.intake import intake
from scout.schemas import COUNTRY_SEARCH_NAMES, HiringRequest, QuestionTopic
from scout.state import ScoutState

CASES_PATH = Path("tests/robustness/requests.yaml")
Route = Literal["plan", "clarify", "stop"]
PLACE_FIELDS = ("location", "location_scope", "country_code")
"""The fields a location question asks about (role questions ask about 'role')."""
ASKED_FIELDS = {"role": ("role",), "location": PLACE_FIELDS}
MAX_CALLS_DEFAULT = 50
"""--live's cap on model calls (every attempt, fallbacks included). One pass of the set is
about 40 calls; three trials need the cap raised on purpose."""


class Case(BaseModel):
    """One messy request and what intake should make of it (see the YAML's header)."""

    request: str
    answers: list[str] = Field(default_factory=list)
    asks: list[QuestionTopic]
    route: Route
    expect: dict[str, Any]
    code_sets: list[str] = Field(default_factory=list)
    why: str


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [Case.model_validate(item) for item in raw]


def _expected_parse(case: Case, leave_out: set[str]) -> dict[str, Any]:
    """The expected parse as a model would return it: first alternatives, minus fields."""
    parsed: dict[str, Any] = {"raw_text": case.request}
    for name, value in case.expect.items():
        if name in leave_out or name in case.code_sets:
            continue
        parsed[name] = value[0] if isinstance(value, list) and name != "preferences" else value
    return parsed


def scripted_replies(case: Case) -> list[dict[str, Any]]:
    """What a reasonable model answers, round by round: in round one the expected parse
    without the fields it asks about, with questions on exactly the expected topics; after
    each answer, the expected parse. Fields under code_sets are never in a reply, so code
    must fill them from the user's own words."""
    asked = {name for topic in case.asks for name in ASKED_FIELDS[topic]}
    first = {
        "is_clear": not case.asks,
        "questions": [{"about": topic, "text": f"Which {topic}?"} for topic in case.asks],
        "parsed": _expected_parse(case, asked),
    }
    after: dict[str, Any] = {
        "is_clear": case.route == "plan",
        "questions": [] if case.route == "plan" else first["questions"],
        "parsed": _expected_parse(case, set()),
    }
    return [first, *[after] * len(case.answers)]


@contextmanager
def scripted(case: Case) -> Iterator[None]:
    """Intake's model call answers from scripted_replies: offline, no key, no quota."""
    replies = iter(scripted_replies(case))

    def answer(schema: type[BaseModel], *_: Any, **__: Any) -> tuple[BaseModel, str]:
        return schema.model_validate(next(replies)), "scripted"

    with patch.object(intake_node, "structured_call", answer):
        yield


@dataclass
class Outcome:
    """What intake did with one case, over every round."""

    case: Case
    asked: list[QuestionTopic] = field(default_factory=list)
    """The topics of the first round's questions."""
    questions: list[str] = field(default_factory=list)
    """Every question asked, all rounds."""
    request: HiringRequest | None = None
    route: str = ""
    assumptions: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


APPENDED_KEYS = ("assumptions", "warnings", "tech_notes", "models_used")
"""The state keys whose reducer appends (operator.add); every other key is replaced."""


def _apply(state: ScoutState, update: dict[str, Any]) -> None:
    """Merge a node update the way the graph's reducers would."""
    merged: dict[str, Any] = dict(state)
    for key, value in update.items():
        merged[key] = [*merged.get(key, []), *value] if key in APPENDED_KEYS else value
    state.update(merged)  # type: ignore[typeddict-item]


def run_case(case: Case) -> Outcome:
    """Intake, then each answer to the questions it asked, as the clarify loop would."""
    outcome = Outcome(case)
    state: ScoutState = {"request": HiringRequest(raw_text=case.request)}
    for number in range(len(case.answers) + 1):
        _apply(state, intake(state, use_cache=False))
        pending = state.get("pending_questions", [])
        if number == 0:
            outcome.asked = [question.about for question in pending]
        outcome.questions += [question.text for question in pending]
        if not pending or number == len(case.answers):
            break
        state["clarifications"] = [
            *state.get("clarifications", []),
            *pair_answers(pending, case.answers[number]),
        ]
        state["clarify_rounds"] = number + 1
    outcome.request = state.get("request")
    outcome.route = route_after_intake(state)
    outcome.assumptions = state.get("assumptions", [])
    outcome.errors = state.get("tech_notes", [])
    return outcome


def _matches(field_name: str, expected: Any, actual: Any) -> bool:
    if field_name == "preferences":
        found = " ".join(actual or []).casefold()
        return all(str(word).casefold() in found for word in expected)
    if isinstance(expected, list):
        return any(_matches(field_name, option, actual) for option in expected)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.casefold() == actual.casefold()
    return bool(expected == actual)


def problems(outcome: Outcome) -> list[str]:
    """How the outcome differs from the case's expectations; [] when it matches."""
    case, request = outcome.case, outcome.request
    found = [f"error: {error}" for error in outcome.errors]
    if sorted(outcome.asked) != sorted(case.asks):
        found.append(f"asked about {outcome.asked or 'nothing'}, expected {case.asks or 'nothing'}")
    if outcome.route != case.route:
        found.append(f"route {outcome.route}, expected {case.route}")
    for name, expected in case.expect.items():
        actual = getattr(request, name, None)
        if not _matches(name, expected, actual):
            found.append(f"{name}={actual!r}, expected {expected!r}")
    return found


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------
def describe(request: HiringRequest | None) -> str:
    """'AI Engineer · India (country-wide, remote) · intern · PPO' in one cell."""
    if request is None:
        return "(no parse)"
    place = request.location or "?"
    if request.location_scope == "country" and request.country_code:
        place = f"{COUNTRY_SEARCH_NAMES[request.country_code]} (country-wide)"
    elif request.country_code:
        place = f"{place}, {request.country_code} ({request.location_scope})"
    parts = [request.role or "?", place]
    parts += [request.seniority] if request.seniority != "any" else []
    parts += [request.work_mode] if request.work_mode != "any" else []
    parts += request.preferences
    return " · ".join(parts)


def _row(number: int, outcome: Outcome) -> str:
    case = outcome.case
    said = case.request + "".join(f' → "{answer}"' for answer in case.answers)
    asked = ", ".join(outcome.asked) or "-"
    found = problems(outcome)
    verdict = "ok" if not found else "; ".join(found)
    cells = [str(number), said, asked, describe(outcome.request), outcome.route, verdict]
    return "| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |"


def table(outcomes: Sequence[Outcome]) -> str:
    header = [
        "| # | Request → answers | Asked about (round 1) | Parse | Route | Check |",
        "|---|---|---|---|---|---|",
    ]
    rows = [_row(number, outcome) for number, outcome in enumerate(outcomes, 1)]
    return "\n".join([*header, *rows])


def details(outcomes: Sequence[Outcome]) -> str:
    """Every question asked and every assumption made, below the table."""
    lines = []
    for number, outcome in enumerate(outcomes, 1):
        for question in outcome.questions:
            lines.append(f"{number}. asked: {question}")
        for assumption in outcome.assumptions:
            lines.append(f"{number}. assumed: {assumption}")
    return "\n".join(lines)


def _arguments(args: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Intake evaluations (parse cache bypassed)")
    parser.add_argument("path", nargs="?", type=Path, default=CASES_PATH)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--live", action="store_true", help="call the real fast model chain")
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS_DEFAULT)
    options = parser.parse_args(args)
    if options.repeat < 1 or options.max_calls < 1:
        parser.error("--repeat and --max-calls must be positive")
    return options


def _trial(case: Case, live: bool) -> Outcome:
    if live:
        return run_case(case)
    with scripted(case):
        return run_case(case)


def _repeat(cases: list[Case], repeat: int, live: bool, budget: CallBudget) -> bool:
    """Pass counts per case; True if all passed. Stops before a case the budget can't cover."""
    failed = False
    for i, case in enumerate(cases, 1):
        if live and budget.limit - budget.used < repeat * (len(case.answers) + 1):
            print(f"Stopped before case {i}: --max-calls {budget.limit} would be exceeded.")
            return False
        errors = [problems(_trial(case, live)) for _ in range(repeat)]
        passes = sum(not issues for issues in errors)
        failed |= passes != repeat
        found = " / ".join("; ".join(e) for e in errors if e)
        print(f"{i} | {case.request} {case.answers} | {passes}/{repeat} | {found}", flush=True)
    return not failed


def _once(cases: list[Case], live: bool, budget: CallBudget) -> bool:
    outcomes: list[Outcome] = []
    for case in cases:
        if live and budget.limit - budget.used < len(case.answers) + 1:
            print(f"Stopped after {len(outcomes)} cases: --max-calls {budget.limit} reached.")
            break
        outcomes.append(_trial(case, live))
    print(table(outcomes))
    print()
    print(details(outcomes))
    matched = sum(1 for outcome in outcomes if not problems(outcome))
    print(f"\n{matched} of {len(cases)} cases match their expectations.")
    return matched == len(cases)


def main(argv: Sequence[str] | None = None) -> int:
    options = _arguments(list(sys.argv[1:] if argv is None else argv))
    logging.basicConfig(level=logging.ERROR)
    if options.live:
        try:
            get_settings()
        except ConfigError as exc:
            print(exc, file=sys.stderr)
            return 2
    cases = load_cases(options.path)
    mode = f"live, at most {options.max_calls} model calls" if options.live else "scripted model"
    print(f"Intake eval ({mode}).", flush=True)
    with call_budget(options.max_calls) as budget:
        if options.repeat > 1:
            passed = _repeat(cases, options.repeat, options.live, budget)
        else:
            passed = _once(cases, options.live, budget)
    if options.live:
        print(f"Model calls: {budget.used} of {budget.limit}.")
    return 0 if passed else 1
