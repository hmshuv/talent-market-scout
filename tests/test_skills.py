"""Skill grounding: an extracted skill survives only if the posting's own text names it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scout.analysis.skills import canonical_skill, grounded_skills, skill_in_text
from scout.nodes.merge import dropped_skills_warning
from scout.schemas import BatchExtraction, DroppedSkill, Posting, verify_extraction
from scout.sources.adzuna import parse_postings

FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"


@pytest.fixture(scope="module")
def postings() -> dict[str, Posting]:
    """The 50 synthetic Bangalore 'data analyst' postings (tests/fixtures/README.md)."""
    record = json.loads(FIXTURE.read_text())
    parsed, _ = parse_postings(record["response"]["results"], "data analyst")
    return {posting.id: posting for posting in parsed}


def text_of(posting: Posting) -> str:
    return f"{posting.title}\n{posting.description}"


# Skills gemini-3.8-flash extracted from the real recording (batch of 50); the synthetic fixture
# names each in the same posting, so grounding must keep them all.
FLASH_EXTRACTED = {
    "8000000001": ["LIMS", "ERP"],
    "8000000002": ["Power BI", "DAX", "Power Query", "SQL"],
    "8000000005": ["relational databases"],
    "8000000009": ["SQL", "PL/SQL", "Python", "SAS", "PySpark"],
    "8000000010": ["SAP", "Databricks"],
    "8000000015": ["Ind AS 109"],
    "8000000035": ["Azure"],
    "8000000044": ["Salesforce"],
}


@pytest.mark.parametrize(("posting_id", "skills"), FLASH_EXTRACTED.items())
def test_real_extracted_skills_are_all_kept(
    postings: dict[str, Posting], posting_id: str, skills: list[str]
) -> None:
    kept, dropped = grounded_skills(skills, text_of(postings[posting_id]))
    assert (kept, dropped) == (skills, [])


def test_upi_is_dropped_where_the_posting_never_names_it(postings: dict[str, Posting]) -> None:
    """Flash-Lite returned 'UPI'; on a posting that never mentions it, it must go."""
    kept, dropped = grounded_skills(["Power BI", "UPI"], text_of(postings["8000000002"]))
    assert (kept, dropped) == (["Power BI"], ["UPI"])


def test_upi_is_kept_where_the_posting_names_it(postings: dict[str, Posting]) -> None:
    """Honest limit: Fintrail's blurb says 'payments through UPI', so grounding keeps it.

    Whether a company's product is a skill is a relevance call, left to the extraction prompt.
    """
    assert skill_in_text("UPI", text_of(postings["8000000008"]))


def test_invented_tool_is_dropped_from_a_real_posting(postings: dict[str, Posting]) -> None:
    kept, dropped = grounded_skills(["SQL", "Tableau"], text_of(postings["8000000002"]))
    assert (kept, dropped) == (["SQL"], ["Tableau"])


@pytest.mark.parametrize(
    ("skill", "text"),
    [
        ("PostgreSQL", "Strong Postgres and Redis experience."),
        ("Postgres", "Experience with PostgreSQL 15."),
        ("Power BI", "Dashboards in PowerBI."),
        ("PowerBI", "Dashboards in Power-BI."),
        ("Microsoft Excel", "Advanced Excel is a must."),
        ("Kubernetes", "We run on k8s."),
        ("sql", "Write SQL daily."),
        ("C++", "Modern C++ and Rust."),
    ],
    ids=[
        "alias",
        "alias-reverse",
        "separator",
        "hyphen",
        "canonical",
        "abbreviation",
        "case",
        "symbols",
    ],
)
def test_found_exactly_or_through_an_alias(skill: str, text: str) -> None:
    assert skill_in_text(skill, text)


@pytest.mark.parametrize(
    ("skill", "text"),
    [
        ("Tableau", "Build Tableu dashboards."),
        ("Python", "Scripting in Pyton."),
        ("PostgreSQL", "Postgress administration."),
        ("Machine Learning", "applied machine-lerning models"),
    ],
)
def test_small_spelling_variants_are_found_by_fuzzy_match(skill: str, text: str) -> None:
    assert skill_in_text(skill, text)


@pytest.mark.parametrize(
    ("skill", "text"),
    [
        ("Excel", "Excellent communication skills."),
        ("SQL", "NoSQL stores such as MongoDB."),
        ("C", "Strong C++ background."),
        ("Java", "Tickets tracked in Jira."),
        ("ML", "Knowledge of HTML and CSS."),
        ("R", ""),
        ("ISO 27001", "Certified to ISO 9001 standards."),
        ("   ", "anything"),
    ],
    ids=[
        "prefix-word",
        "suffix-word",
        "c-in-cpp",
        "short-no-fuzzy",
        "inside-word",
        "empty",
        "other-number",
        "blank",
    ],
)
def test_lookalikes_are_not_matches(skill: str, text: str) -> None:
    kept, dropped = grounded_skills([skill], text)
    assert (kept, dropped) == ([], [skill])


def test_canonical_skill_merges_aliases_and_keeps_unknown_names() -> None:
    assert canonical_skill("postgres") == "PostgreSQL"
    assert canonical_skill("Power-BI") == "Power BI"
    assert canonical_skill("  Ind  AS 109 ") == "Ind AS 109"


def test_verify_extraction_drops_ungrounded_skills_with_salary_in_one_pass(
    postings: dict[str, Posting],
) -> None:
    """Both checks run in the same validation; dropped skills come back as data, not warnings."""
    batch = BatchExtraction.model_validate(
        {
            "items": [
                {"posting_id": "8000000002", "is_relevant": True, "skills": ["DAX", "UPI"]},
                {"posting_id": "8000000044", "is_relevant": True, "skills": ["Salesforce"]},
                {"posting_id": "unknown", "is_relevant": True, "skills": ["SQL"]},
            ]
        }
    )
    verified = verify_extraction(batch, postings)
    assert [item.skills for item in verified.batch.items] == [["DAX"], ["Salesforce"], []]
    assert verified.dropped_skills == [
        DroppedSkill(posting_id="8000000002", skill="UPI"),
        DroppedSkill(posting_id="unknown", skill="SQL"),
    ]
    assert verified.warnings == []


def test_dropped_skills_become_one_run_level_warning() -> None:
    dropped = [
        DroppedSkill(posting_id=f"p{i % 3}", skill=skill)
        for i, skill in enumerate(["UPI", "UPI", "A1", "A2", "A3", "A4", "A5"])
    ]
    assert dropped_skills_warning(dropped) == (
        "Dropped 7 extracted skill(s) across 3 posting(s) because the posting text does not "
        "name them: UPI, A1, A2, A3, A4 and 1 more."
    )
    assert dropped_skills_warning([]) is None
