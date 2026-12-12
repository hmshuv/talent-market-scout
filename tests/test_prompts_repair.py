"""Tests for the repair prompt used by structured_call's validation retry."""

from __future__ import annotations

from scout.prompts.repair import MAX_ERROR_CHARS, build_repair_message


def test_names_schema_and_includes_errors() -> None:
    content = str(build_repair_message("BriefDraft", "insights: too short").content)
    assert "BriefDraft" in content
    assert "insights: too short" in content


def test_long_error_is_truncated() -> None:
    content = str(build_repair_message("BatchExtraction", "e" * 50_000).content)
    assert "... (truncated)" in content
    assert len(content) < MAX_ERROR_CHARS + 1_000


def test_braces_in_error_text_are_kept_verbatim() -> None:
    """Tricky input: pydantic errors echo dict inputs, which contain {braces}."""
    error = "input_value={'is_clear': 'maybe', '{schema}': 1}"
    content = str(build_repair_message("ClarityAssessment", error).content)
    assert error in content


def test_empty_error_text_still_gives_guidance() -> None:
    content = str(build_repair_message("SearchPlan", "   ").content)
    assert "(no error details were available)" in content
