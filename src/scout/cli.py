"""Terminal runner: drives the graph, prints progress and answers its pauses from stdin.

Why: the fastest way for a reviewer to run the agent end to end. Progress events arrive on
LangGraph's custom stream; pauses (clarify, approve_plan) arrive as interrupts and are
answered with Command(resume=...). This is a command-line entry point, so it prints.

Usage: scout "Data Analyst, Bangalore"   (or: uv run python cli.py "...")
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Mapping
from typing import Any

from scout.config import ConfigError, config_problems
from scout.graph import build_graph, memory_checkpointer
from scout.nodes.plan import describe_plan
from scout.nodes.stop import format_stop_notice
from scout.schemas import SearchPlan
from scout.ui import runner

Ask = Callable[[str], str]
Say = Callable[[str], None]

EDIT_HINT = (
    "Press Enter to approve, or type edits separated by ';', e.g.\n"
    "  max_days_old=60; title_variants=data analyst, bi analyst; location=Pune"
)


def parse_plan_edits(text: str) -> dict[str, Any]:
    """'max_days_old=60; title_variants=a, b' -> {'max_days_old': '60', 'title_variants': [...]}.

    Values stay strings (pydantic coerces '60'); the approve_plan node validates them.
    """
    edits: dict[str, Any] = {}
    for part in filter(None, (piece.strip() for piece in text.split(";"))):
        field, sep, value = part.partition("=")
        if not sep or not field.strip():
            raise ValueError(f"'{part}' is not field=value")
        value = value.strip()
        is_list = field.strip() == "title_variants"
        edits[field.strip()] = [v.strip() for v in value.split(",")] if is_list else value
    return edits


def _answer_clarify(payload: Mapping[str, Any], ask: Ask, say: Say) -> list[str]:
    say(f"\nA few questions first (round {payload['round']} of {payload['max_rounds']}):")
    return [ask(f"  {question}\n  > ") for question in payload["questions"]]


NOT_RECORDED_WARNING = (
    "  Warning: none of these searches has been recorded, and live mode is off, so this "
    "search will find no data."
)


def edit_line(edits: Mapping[str, Any]) -> str:
    """Plan edits as the line a user types: 'title_variants=a, b; location=Pune'."""
    return "; ".join(
        f"{field}={', '.join(value) if isinstance(value, list) else value}"
        for field, value in edits.items()
    )


def recording_lines(recordings: Mapping[str, Any] | None) -> list[str]:
    """The plan prompt's warning when nothing planned is recorded, with paste-able edits."""
    if not recordings or not recordings.get("nothing_recorded"):
        return []
    lines = [NOT_RECORDED_WARNING]
    if recordings["alternatives"]:
        lines.append("  Recorded searches you can replay instead (paste a line below):")
        for option in recordings["alternatives"]:
            lines += [f"    {option['text']}:", f"      {edit_line(option['edits'])}"]
    return lines


def _answer_plan(payload: Mapping[str, Any], ask: Ask, say: Say) -> dict[str, Any] | str:
    plan = SearchPlan.model_validate(payload["plan"])
    say(f"\nProposed search: {describe_plan(plan)}.\n  Why: {plan.rationale}")
    for line in recording_lines(payload.get("recordings")):
        say(line)
    say(EDIT_HINT)
    while True:
        try:
            return parse_plan_edits(ask("  > ")) or "approve"
        except ValueError as exc:
            say(f"  Could not read that ({exc}). Try again, or press Enter to approve.")


def answer(payload: Mapping[str, Any], ask: Ask, say: Say) -> Any:
    """Turn one interrupt into the value the paused node expects on resume."""
    if payload.get("kind") == "clarify":
        return _answer_clarify(payload, ask, say)
    if payload.get("kind") == "approve_plan":
        return _answer_plan(payload, ask, say)
    raise ValueError(f"Unknown pause kind: {payload.get('kind')!r}")


def _summary(values: Mapping[str, Any]) -> list[str]:
    if "stop_notice" in values:
        return ["", format_stop_notice(values["stop_notice"])]
    lines = [
        "",
        f"{len(values.get('postings', {}))} fetched ({values.get('raw_fetched_count', 0)} before "
        f"dedupe), {values.get('relevant_count', 0)} relevant by title.",
    ]
    if (metrics := values.get("metrics")) is not None:
        score = metrics.outlook.score
        outlook = f"{metrics.outlook.label} ({score:.2f})" if score is not None else "not scored"
        lines.append(
            f"Analysed: {metrics.demand.relevant_count} relevant postings, "
            f"{metrics.pay.sample_size} usable salaries. Outlook: {outlook}."
        )
    lines += [f"  Plan edit: {edit}" for edit in values.get("plan_edits", [])]
    lines += [f"  Query: {query}" for query in values.get("queries_run", [])]
    if folder := values.get("output_dir"):
        lines.append(f"Brief saved to {folder}/brief.md (and brief.json, transcript.json).")
    return lines


def run(graph: Any, request_text: str, ask: Ask = input, say: Say = print) -> dict[str, Any]:
    """Drive one run to the end, answering every pause; returns the final state values."""
    config = runner.new_run_config()
    payload: Any = runner.start(request_text)
    while True:
        done = runner.step(graph, payload, config, lambda event: say(f"  · {event['message']}"))
        if done.pause is None:
            break
        payload = runner.answer(done.pause, answer(done.pause.payload, ask, say))
    values = done.values
    for line in _summary(values):
        say(line)
    for title, key in (("Caveats", "warnings"), ("Technical notes", "tech_notes")):
        if values.get(key):
            say(f"\n{title}:")
            for note in values[key]:
                say(f"  - {note}")
    return values


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 finished (with a result or a stop notice), 2 config problem, 130 cancelled."""
    parser = argparse.ArgumentParser(prog="scout", description="Talent market scout.")
    parser.add_argument("request", nargs="*", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    problems = config_problems()
    if problems:
        print(ConfigError(problems), file=sys.stderr)
        return 2
    try:
        text = " ".join(args.request) or input("What role and city should I research? > ")
        run(build_graph(checkpointer=memory_checkpointer()), text)
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0
