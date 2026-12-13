"""Terminal runner: drives the graph, prints progress and answers its pauses from stdin.

Why: the fastest way for a reviewer to run the agent end to end. Progress events arrive on
LangGraph's custom stream; pauses (clarify, approve_plan, analysis_failed) arrive as
interrupts and are answered with Command(resume=...). This is a command-line entry point, so
it prints.

Usage: scout "Data Analyst, Bangalore"   (or: uv run python cli.py "...")
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from scout.analysis.scoring import describe_label
from scout.config import ConfigError, config_problems
from scout.durable import durable_graph, restore
from scout.memory import open_store, profile
from scout.nodes.analysis_failed import RETRY, STOP
from scout.nodes.plan import describe_plan
from scout.nodes.stop import ad_line, format_stop_notice
from scout.schemas import FetchedAd, SearchPlan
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
    if not recordings["alternatives"]:
        return [*lines, "  No similar saved searches."]
    lines.append("  Recorded searches you can replay instead (paste a line below):")
    for option in recordings["alternatives"]:
        lines += [f"    {option['text']}:", f"      {edit_line(option['edits'])}"]
    return lines


def _answer_plan(payload: Mapping[str, Any], ask: Ask, say: Say) -> dict[str, Any] | str:
    plan = SearchPlan.model_validate(payload["plan"])
    say(f"\nProposed search: {describe_plan(plan)}.\n  Why: {plan.rationale}")
    if payload.get("sources_note"):
        say(f"  {payload['sources_note']}")
    for line in recording_lines(payload.get("recordings")):
        say(line)
    say(EDIT_HINT)
    while True:
        try:
            return parse_plan_edits(ask("  > ")) or "approve"
        except ValueError as exc:
            say(f"  Could not read that ({exc}). Try again, or press Enter to approve.")


def _answer_analysis(payload: Mapping[str, Any], ask: Ask, say: Say) -> str:
    """Ads found, analysis failed: list them, then retry (Enter) or stop."""
    say(f"\n{payload['message']}")
    say(f"Ads found ({len(payload['ads'])}):")
    for ad in payload["ads"]:
        say(f"  - {ad_line(FetchedAd.model_validate(ad))}")
    say(f"{payload['retry_note']} Press Enter to retry the analysis, or type 'stop'.")
    return STOP if ask("  > ").strip().lower() in {STOP, "s", "n", "no"} else RETRY


def answer(payload: Mapping[str, Any], ask: Ask, say: Say) -> Any:
    """Turn one interrupt into the value the paused node expects on resume."""
    if payload.get("kind") == "clarify":
        return _answer_clarify(payload, ask, say)
    if payload.get("kind") == "approve_plan":
        return _answer_plan(payload, ask, say)
    if payload.get("kind") == "analysis_failed":
        return _answer_analysis(payload, ask, say)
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
        shown = describe_label(metrics.outlook.label, metrics.outlook.lean)
        outlook = f"{shown} ({score:.2f})" if score is not None else "not scored"
        lines.append(
            f"Analysed: {metrics.demand.relevant_count} relevant postings, "
            f"{metrics.pay.sample_size} usable salaries. Outlook: {outlook}."
        )
    lines += [f"  Plan edit: {edit}" for edit in values.get("plan_edits", [])]
    lines += [f"  Query: {query}" for query in values.get("queries_run", [])]
    if folder := values.get("output_dir"):
        lines.append(f"Brief saved to {folder}/brief.md (and brief.json, transcript.json).")
    return lines


def run(
    graph: Any,
    request_text: str,
    ask: Ask = input,
    say: Say = print,
    *,
    user: str = "local",
    resume: str | None = None,
) -> dict[str, Any]:
    """Drive one run to the end, answering every pause; returns the final state values."""
    config = runner.new_run_config(user_id=user)
    payload: Any = runner.start(request_text)
    if resume:
        config["configurable"]["thread_id"] = resume
        pause = restore(graph, config).pause
        if pause:
            payload = runner.answer(pause, answer(pause.payload, ask, say))

    def compact(event: Mapping[str, Any]) -> None:
        # Render timely progress and decisions. The full timings are in the trace file.
        if event.get("event") in {"start", "finish", "tool_latency"}:
            return
        latency = event.get("latency_ms")
        suffix = f" ({latency:g} ms)" if latency is not None else ""
        say(f"  · {event['message']}{suffix}")

    while True:
        done = runner.step(graph, payload, config, compact)
        if done.pause is None:
            break
        say(f"Thread {config['configurable']['thread_id']} (scout --resume to resume)")
        payload = runner.answer(done.pause, answer(done.pause.payload, ask, say))
    values = done.values
    for line in _summary(values):
        say(line)
    if trace := values.get("trace_path"):
        say(f"Trace: {trace}")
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
    parser.add_argument("--user", default="local", help="Local memory profile")
    parser.add_argument("--resume", help="Paused thread ID")
    parser.add_argument("--memory", choices=("show", "reset"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    if not args.user or "." in args.user or ":" in args.user:
        print("Choose a non-empty profile without periods or colons.", file=sys.stderr)
        return 2
    if args.memory:
        try:
            store = open_store(Path(".cache/memory.sqlite"))
            print(json.dumps(profile(store, args.user, args.memory == "reset"), indent=2))
            return 0
        except (OSError, sqlite3.Error) as exc:
            print(f"Memory unavailable: {exc}", file=sys.stderr)
            return 2
    problems = config_problems()
    if problems:
        print(ConfigError(problems), file=sys.stderr)
        return 2
    try:
        text = " ".join(args.request)
        if not args.resume and not text:
            text = input("What role and location should I research? > ")
        run(durable_graph(), text, user=args.user, resume=args.resume)
    except (ValueError, sqlite3.Error, OSError) as exc:
        print(f"Unable to run: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0
