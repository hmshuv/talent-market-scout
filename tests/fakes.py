"""Offline test doubles shared across test modules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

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
