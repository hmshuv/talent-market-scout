"""The title prefilter: a posting is relevant if its title contains a variant's head noun."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scout.analysis.relevance import key_token, relevant_ids, title_tokens
from scout.prompts.fetch import build_fetch_messages
from scout.schemas import Posting, SearchPlan
from scout.sources.adzuna import parse_postings

FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"


@pytest.mark.parametrize(
    ("variant", "key"),
    [
        ("data analyst", "analyst"),
        ("Senior React Developer", "developer"),
        ("Data Analyst II", "analyst"),
        ("machine learning engineers", "engineer"),
        ("Accountant", "accountant"),
        ("Senior Lead", None),
    ],
)
def test_key_token_is_the_head_noun(variant: str, key: str | None) -> None:
    assert key_token(variant) == key


def test_tokens_ignore_case_punctuation_and_plurals() -> None:
    assert title_tokens("Sr. Data-Analysts (Finance)") == ["sr", "data", "analyst", "finance"]


@pytest.mark.parametrize(
    ("title", "relevant"),
    [
        ("Senior Data Analyst", True),
        ("Data Analyst- Finance", True),
        ("Salesforce Data & Reporting Analyst", True),
        ("Data Engineer", False),
        ("Analytics Manager", False),
        ("Business Analysts (2 openings)", True),
    ],
)
def test_titles_against_data_analyst_variants(title: str, relevant: bool) -> None:
    posting = Posting(id="1", title=title)
    variants = ["data analyst", "business intelligence analyst"]
    assert (relevant_ids([posting], variants) == ["1"]) is relevant


def test_every_recorded_bangalore_posting_is_an_analyst_role() -> None:
    """Checked by hand: all 50 recorded titles end in or contain 'Analyst'."""
    record = json.loads(FIXTURE.read_text())
    postings, _ = parse_postings(record["response"]["results"], "data analyst")
    assert len(relevant_ids(postings, ["data analyst"])) == 50
    # The one title naming an engineer is 'Analyst - Data Engineer': lenient by design.
    assert relevant_ids(postings, ["data engineer"]) == ["8000000049"]


def test_no_usable_key_keeps_everything() -> None:
    postings = [Posting(id="1", title="Anything"), Posting(id="2", title="Else")]
    assert relevant_ids(postings, ["senior"]) == ["1", "2"]


def test_fetch_prompt_carries_the_plan_and_the_budget() -> None:
    plan = SearchPlan(
        title_variants=["data analyst"], location="Bangalore", country_code="in", rationale="r"
    )
    budgets = {"Adzuna": 2, "JSearch": None}
    prompt = str(build_fetch_messages(plan, budgets)[1].content)
    assert "title_variants=['data analyst'], location='Bangalore', country='in'" in prompt
    assert "- Adzuna: 2 live API call(s) left for this run." in prompt
    assert "- JSearch: replay mode (recorded responses, no live API calls)." in prompt
