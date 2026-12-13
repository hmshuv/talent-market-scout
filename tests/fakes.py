"""Offline test doubles shared across test modules."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from scout.nodes.fetch import SearchArgs
from scout.schemas import Posting
from scout.sources.search import SearchResult

Reply = dict[str, Any] | str | Exception | AIMessage | Callable[[list[BaseMessage]], Any]
"""A scripted reply: tool-call args (dict), plain text with no tool call (str), an error, a
full AIMessage (e.g. several tool calls in one turn), or a function of the prompt returning
one of those (e.g. an extraction for whichever postings the prompt contains)."""


HANG = "<hang>"
"""A scripted reply that never comes: the provider stalls until RELEASE is set."""
RELEASE = threading.Event()
"""Set by the deadline tests' teardown so abandoned worker threads end."""


class ScriptedChatModel(BaseChatModel):
    """Offline chat model that plays back one scripted reply per call.

    It goes through LangChain's real ``with_structured_output`` path (bind_tools plus the
    Pydantic tool parser), so tests exercise the same parsing and validation as production.
    Every prompt it receives is recorded for assertions.
    """

    replies: list[Any]  # Reply; Any so pydantic does not coerce functions into messages
    prompts: list[list[BaseMessage]] = Field(default_factory=list)
    tool_name: str = ""

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        self.tool_name = convert_to_openai_tool(tools[0])["function"]["name"]
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any
    ) -> ChatResult:
        self.prompts.append(list(messages))
        if not self.replies:
            raise AssertionError("ScriptedChatModel called more times than scripted")
        reply = self.replies.pop(0)
        if reply is HANG:
            RELEASE.wait(30)
            raise TimeoutError("released after the test")
        if callable(reply):
            reply = reply(list(messages))
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, AIMessage):
            message = reply
        elif isinstance(reply, str):
            message = AIMessage(content=reply)
        else:
            call = {"name": self.tool_name, "args": reply, "id": f"call_{len(self.prompts)}"}
            message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])


InstallModels = Callable[..., tuple[ScriptedChatModel, ...]]
"""Signature of the install_models fixture: replies per chain position -> models in order."""


def make_postings(count: int, prefix: str) -> list[Posting]:
    return [
        Posting(id=f"{prefix}-{i}", title="Data Analyst", description="SQL reporting.")
        for i in range(count)
    ]


@dataclass
class FakeSearch:
    """Stands in for the Adzuna search in graph tests: one scripted outcome per fetch.

    Replaces the fetch node's guarded search, after the model's tool call was validated. An
    int is that many new postings; a SearchResult is returned as is. Records the arguments
    of every search.
    """

    outcomes: list[int | SearchResult]
    searches: list[SearchArgs] = dataclass_field(default_factory=list)
    run_ids: list[str] = dataclass_field(default_factory=list)

    def __call__(self, args: SearchArgs, run_id: str) -> SearchResult:
        self.searches.append(args)
        self.run_ids.append(run_id)
        if not self.outcomes:
            raise AssertionError("FakeSearch called more times than scripted")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, SearchResult):
            return outcome
        postings = make_postings(outcome, prefix=f"call{len(self.searches)}")
        return SearchResult(
            postings=postings, raw_count=outcome, queries_run=["fake query"], answered=["Adzuna"]
        )


InstallSearch = Callable[..., FakeSearch]
"""Signature of the fake_search fixture: (*outcomes) -> the installed FakeSearch."""


POSTING_ID = re.compile(r"### posting_id: (\S+)")


def extract_all(**fields: Any) -> Callable[[list[BaseMessage]], dict[str, Any]]:
    """An extraction reply covering every posting in the prompt, with the given fields."""

    def reply(messages: list[BaseMessage]) -> dict[str, Any]:
        ids = POSTING_ID.findall(str(messages[-1].content))
        return {"items": [{"posting_id": pid, "is_relevant": True, **fields} for pid in ids]}

    return reply


METRIC_LINE = re.compile(r"^- (\S+) \[(\w+)\]: (.+?) \[confidence", re.MULTILINE)
TIP_LINE = re.compile(r"^- (tip\.\w+): (.+)$", re.MULTILINE)
ALLOWED_TITLE = re.compile(r"ALLOWED TITLES\n- (.+)")


def sentence(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}."


def draft_from_prompt(messages: list[BaseMessage]) -> dict[str, Any]:
    """A valid BriefDraft for whatever the write_brief prompt contains: one insight per metric
    group, citing its first four keys and stating every fact of the group as displayed, so
    every required name and figure is present and grounded; every ad tip as given."""
    text = next(str(m.content) for m in messages if "METRICS (metric_key" in str(m.content))
    groups: dict[str, list[tuple[str, str]]] = {}
    for key, group, shown in METRIC_LINE.findall(text):
        groups.setdefault(group, []).append((key, shown))
    insights = [
        {"dimension": "demand", "metric_keys": [key for key, _ in facts[:4]],
         "statement": sentence("; ".join(shown for _, shown in facts))}
        for facts in groups.values()
    ][:8]  # fmt: skip
    title = ALLOWED_TITLE.search(text)
    return {
        "summary": f"{insights[0]['statement']} Details follow.",
        "insights": insights,
        "suggested_title": title[1] if title else "",
        "lead_skills": [],
        "outlook_reason": insights[0]["statement"],
        "ad_tips": [{"tip_key": key, "text": tip} for key, tip in TIP_LINE.findall(text)],
    }


def analyse_or_write(**fields: Any) -> Callable[[list[BaseMessage]], dict[str, Any]]:
    """One scripted reply for whichever LLM step reaches it after the search: an extraction
    batch (every posting, with the given fields) or the brief draft."""
    extract = extract_all(**fields)

    def reply(messages: list[BaseMessage]) -> dict[str, Any]:
        if POSTING_ID.search(str(messages[-1].content)):
            return extract(messages)
        return draft_from_prompt(messages)

    return reply
