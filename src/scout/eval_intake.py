"""scout-eval-intake: run only the intake step, live, on the robustness set and print a table.

Why: intake decides what every later step spends API calls on, and its model is the part
most likely to read a messy request differently from one day to the next. This runs the
real fast model on tests/robustness/requests.yaml (one call per clarification round, no
job-API calls) and checks each parse, the questions asked and the route against the
expectations, so a prompt change can be judged on 20+ requests in a minute. The same
cases replay offline with a mocked model in tests/test_robustness.py.

Run: uv run scout-eval-intake [path/to/requests.yaml]
Exit code: 0 if every case matches, 1 if any differs, 2 for a configuration problem.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from scout.config import ConfigError, get_settings
from scout.graph import route_after_intake
from scout.nodes.clarify import pair_answers
from scout.nodes.intake import intake
from scout.schemas import COUNTRY_SEARCH_NAMES, HiringRequest, QuestionTopic
from scout.state import ScoutState

CASES_PATH = Path("tests/robustness/requests.yaml")
Route = Literal["plan", "clarify", "stop"]
PLACE_FIELDS = ("location", "location_scope", "country_code")
"""The fields a location question asks about (role questions ask about 'role')."""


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


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.ERROR)
    try:
        get_settings()
        problems_found: list[str] = []
    except ConfigError as exc:
        problems_found = exc.problems
    if problems_found:
        print(ConfigError(problems_found), file=sys.stderr)
        return 2

    parser = argparse.ArgumentParser(
        description="Independent intake evaluations, bypassing the parse cache"
    )
    parser.add_argument("path", nargs="?", type=Path, default=CASES_PATH)
    parser.add_argument("--repeat", type=int, default=1)
    options = parser.parse_args(args)
    if options.repeat < 1:
        parser.error("--repeat must be positive")
    cases = load_cases(options.path)
    if options.repeat > 1:
        failed = False
        for i, case in enumerate(cases, 1):
            errors = [problems(run_case(case)) for _ in range(options.repeat)]
            passes = sum(not issues for issues in errors)
            failed |= passes != options.repeat
            print(
                f"{i} | {case.request} {case.answers} | {passes}/{options.repeat} | "
                + " / ".join("; ".join(e) for e in errors if e),
                flush=True,
            )
        return int(failed)
    outcomes = [run_case(case) for case in cases]
    print(table(outcomes))
    print()
    print(details(outcomes))
    matched = sum(1 for outcome in outcomes if not problems(outcome))
    print(f"\n{matched} of {len(outcomes)} cases match their expectations.")
    return 0 if matched == len(outcomes) else 1
