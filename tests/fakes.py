"""Offline test doubles shared across test modules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from scout.schemas import Posting, SearchPlan
from scout.state import ScoutState
from scout.tools.adzuna import SearchResult

Reply = dict[str, Any] | str | Exception
"""A scripted reply: tool-call args (dict), plain text with no tool call (str), or an error."""


class ScriptedChatModel(BaseChatModel):
    """Offline chat model that plays back one scripted reply per call.

    It goes through LangChain's real ``with_structured_output`` path (bind_tools plus the
    Pydantic tool parser), so tests exercise the same parsing and validation as production.
    Every prompt it receives is recorded for assertions.
    """

    replies: list[Reply]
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
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            message = AIMessage(content=reply)
        else:
            call = {"name": self.tool_name, "args": reply, "id": f"call_{len(self.prompts)}"}
            message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])


InstallModels = Callable[..., tuple[ScriptedChatModel, ScriptedChatModel]]
"""Signature of the install_models fixture: (primary replies, fallback replies) -> models."""


def make_postings(count: int, prefix: str) -> list[Posting]:
    return [Posting(id=f"{prefix}-{i}", title="Data Analyst") for i in range(count)]


@dataclass
class FakeSearch:
    """Stands in for the Adzuna search in graph tests: one scripted outcome per fetch.

    An int is that many new postings; a SearchResult is returned as is; an exception is
    raised from the search. Records the plan each fetch searched with.
    """

    outcomes: list[int | SearchResult | Exception]
    plans: list[SearchPlan] = dataclass_field(default_factory=list)

    def __call__(self, state: ScoutState, config: Any) -> SearchResult:
        self.plans.append(state["plan"])
        if not self.outcomes:
            raise AssertionError("FakeSearch called more times than scripted")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, SearchResult):
            return outcome
        postings = make_postings(outcome, prefix=f"call{len(self.plans)}")
        return SearchResult(postings=postings, raw_count=outcome, queries_run=["fake query"])


InstallSearch = Callable[..., FakeSearch]
"""Signature of the fake_search fixture: (*outcomes) -> the installed FakeSearch."""
