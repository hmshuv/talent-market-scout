"""clarify node: interrupt to ask the user the pending questions, then record the answers.

Why: a human resolves ambiguity better than a guess. interrupt() checkpoints the run and
returns the user's answer when it resumes. LangGraph re-runs this node from the top on resume,
so nothing here may have side effects before interrupt(). intake enforces the round cap.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.nodes.intake import MAX_CLARIFY_ROUNDS
from scout.progress import report
from scout.schemas import QA, ClarifyQuestion
from scout.state import ScoutState

NO_ANSWER = "(no answer)"


def pair_answers(questions: list[ClarifyQuestion], raw: object) -> list[QA]:
    """Pair questions with answers, keeping each question's topic.

    A list is one answer per question (missing ones become NO_ANSWER). A single string is one
    free-text reply; with several questions it is kept as one pair so nothing is misattributed
    (its topic is kept only if every question shares it).
    """
    if isinstance(raw, list | tuple):
        answers = [str(answer).strip() for answer in raw]
        answers = (answers + [""] * len(questions))[: len(questions)]
        return [
            QA(question=q.text, answer=a or NO_ANSWER, about=q.about)
            for q, a in zip(questions, answers, strict=True)
        ]
    answer = str(raw or "").strip() or NO_ANSWER
    topics = {q.about for q in questions}
    about = topics.pop() if len(topics) == 1 else None
    text = " / ".join(q.text for q in questions)
    return [QA(question=text, answer=answer, about=about)]


def clarify(state: ScoutState) -> dict[str, Any]:
    """Pause for the user's answers to the pending questions, then hand back to intake."""
    questions = state.get("pending_questions", [])
    rounds = state.get("clarify_rounds", 0) + 1
    raw = interrupt(
        {
            "kind": "clarify",
            "questions": [question.text for question in questions],
            "options": [q.options for q in questions],
            "round": rounds,
            "max_rounds": MAX_CLARIFY_ROUNDS,
        }
    )
    # Reported after interrupt() returns: code before it re-runs on resume and would repeat.
    report("clarify", f"Answers received (round {rounds} of {MAX_CLARIFY_ROUNDS})")
    pairs = pair_answers(questions, raw.get("answers", []) if isinstance(raw, dict) else raw)
    return {
        "latest_answer_count": len(pairs),
        "remember": isinstance(raw, dict) and raw.get("remember") is True,
        "clarifications": pairs,
        "clarify_rounds": rounds,
        "pending_questions": [],
    }
