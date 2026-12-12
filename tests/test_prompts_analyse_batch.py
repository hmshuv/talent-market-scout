"""The extraction prompt: its worked example must obey the checks its output will face."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from scout.analysis.salary_text import parse_salary_text
from scout.analysis.skills import skill_in_text
from scout.prompts.analyse_batch import SYSTEM_PROMPT, build_extraction_messages
from scout.schemas import Posting

EXAMPLE_TEXT = SYSTEM_PROMPT.split("Example\n", 1)[1].split("Item:", 1)[0]


def _example_list(field: str) -> list[str]:
    match = re.search(rf"{field}=\[(.*?)\]", SYSTEM_PROMPT, re.S)
    assert match is not None
    return re.findall(r'"(.*?)"', match.group(1).replace("\n", " "))


def test_example_skills_all_survive_grounding() -> None:
    """A worked example that would fail verify_extraction would teach the model to fail it."""
    skills = _example_list("skills")
    assert skills == ["LIMS", "SAP", "ERP", "relational databases", "SQL", "A/B testing"]
    assert all(skill_in_text(skill, EXAMPLE_TEXT) for skill in skills)


def test_example_salary_matches_what_python_reads_from_its_quote() -> None:
    quote = "Rs. 6-8 LPA"
    assert quote in EXAMPLE_TEXT
    parsed = parse_salary_text(quote)
    assert parsed is not None
    assert (parsed.low, parsed.high, parsed.period) == (600_000, 800_000, "annual")
    assert "stated_salary_min=600000, stated_salary_max=800000" in SYSTEM_PROMPT


def test_prompt_states_the_recall_rule_and_its_limits() -> None:
    flat = " ".join(SYSTEM_PROMPT.split())
    assert "including acronyms (e.g. LIMS, ERP) and generic ones (e.g. relational databases)" in (
        flat
    )
    assert "do not list the employer's own products or services" in flat
    assert "Never estimate pay." in flat


def test_messages_list_postings_in_order_with_exact_ids() -> None:
    postings = [
        Posting(id="8000000002", title="Data Analyst", description="Power BI, DAX."),
        Posting(id="42", title="Senior Data Analyst", description=""),
    ]
    system, human = build_extraction_messages("Data Analyst", "Bangalore", postings)
    assert isinstance(system, SystemMessage)
    assert isinstance(human, HumanMessage)
    body = str(human.content)
    assert body.startswith("Search: Data Analyst in Bangalore. 2 postings follow.")
    assert body.index("posting_id: 8000000002") < body.index("posting_id: 42")
    assert "description: (none)" in body
