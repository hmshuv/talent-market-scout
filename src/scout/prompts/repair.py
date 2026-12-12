"""Prompt for the repair retry: tell the model its last reply failed schema validation.

Role: a corrective follow-up turn appended to the original conversation, used once by
``scout.config.structured_call`` when the primary model's output does not validate.
Inputs: the schema name and the validation error text.
Rules: answer the original request again in full, fix what the errors name, reply only
through the schema, no commentary.
Output: the same structured output the original call asked for.

Why a plain user turn: the failed reply may be a tool call, and re-sending a tool call
without a tool result is rejected by some providers, so the error is described in words instead.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage

MAX_ERROR_CHARS = 2_000
"""Validation errors for a 50-posting batch can run to many kilobytes; the first 2,000
characters name the broken fields, which is what the model needs, and keep the retry cheap."""

REPAIR_TEMPLATE = """\
Your previous reply could not be used: it did not validate against the {schema} schema.

Validation errors:
{errors}

Answer the original request again, in full, and make sure the output satisfies the \
{schema} schema exactly. Fix every problem listed above. Reply only through the {schema} \
schema, with no commentary or apology."""


def build_repair_message(schema_name: str, error_text: str) -> HumanMessage:
    """Build the single follow-up message for a retry after invalid structured output."""
    errors = error_text.strip() or "(no error details were available)"
    if len(errors) > MAX_ERROR_CHARS:
        errors = errors[:MAX_ERROR_CHARS] + "\n... (truncated)"
    return HumanMessage(content=REPAIR_TEMPLATE.format(schema=schema_name, errors=errors))
