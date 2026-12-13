"""render: the client Markdown (golden file), and the three files every run leaves behind."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scout.brief.markdown import render_markdown
from scout.nodes.render import render, run_folder, slugify
from scout.schemas import (
    QA,
    AdTip,
    Counted,
    Finding,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    Posting,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
    SkillTiers,
    TechnicalNotes,
)
from scout.state import ScoutState

GOLDEN = Path(__file__).parent / "golden" / "brief.md"
"""Regenerate after an intended format change: UPDATE_GOLDEN=1 pytest tests/test_render.py."""
QUERY = 'Adzuna search: "data analyst" in Bangalore, India, last 30 days'


def postings() -> dict[str, Posting]:
    companies = ["Lumenics", "Orb", None, "Acme | Data", "NovaHR"]
    return {
        f"p{i}": Posting(
            id=f"p{i}",
            title="Senior Data Analyst [SQL]" if i == 0 else "Data Analyst",
            company=company,
            url=f"https://www.adzuna.in/details/{i}",
        )
        for i, company in enumerate(companies)
    }


def insight(statement: str, ids: list[str], **fields: object) -> Insight:
    data: dict[str, object] = {
        "dimension": "demand",
        "statement": statement,
        "confidence": "High",
        "confidence_reason": f"{len(ids)} relevant postings",
        "posting_count": len(ids),
        "evidence_ids": ids,
    }
    return Insight.model_validate(data | fields)


def fixed_brief() -> MarketBrief:
    """A brief exercising every section: API total, pay band, gaps, Q&A, edits, warnings."""
    ids = [f"p{i}" for i in range(5)]
    return MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        generated_at=datetime(2026, 12, 1, 9, 30, tzinfo=UTC),
        summary="Demand is broad: 211 ads are listed on Adzuna and 5 were analysed. "
        "The middle half of stated pay is ₹11 LPA to ₹15.5 LPA.",
        insights=[
            insight(
                "211 ads listed on Adzuna; 5 analysed.",
                ids,
                source="api_count",
                market_total=211,
                query=QUERY,
            ),
            insight(
                "Pay | median ₹14.5 LPA (₹14,50,000), from 3 stated salaries.",
                ids[:3],
                dimension="compensation",
                confidence="Low",
                confidence_reason="3 salaries, IQR/median 0.31",
            ),
            insight("Lumenics: 1 of 5 postings (20%).", ids[:1]),
        ],
        recommendations=Recommendations(
            suggested_title="Data Analyst",
            salary_band=SalaryBand(
                currency="INR",
                p25=1_100_000,
                median=1_450_000,
                p75=1_550_000,
                sample_size=3,
                disclosure_rate=0.6,
                confidence="Low",
                confidence_reason="3 salaries, IQR/median 0.31; based on only 3 salaries, so "
                "treat it as a rough guide",
            ),
            lead_skills=["SQL", "Power BI"],
            lead_skills_confidence="Low",
            lead_skills_reason="4 postings list skills, top skill in 3 of 4",
            ad_tips=[
                AdTip(
                    key="tip.show_salary",
                    text="Show the salary range: 40% of competing postings (2 of 5) don't.",
                    posting_count=2,
                    evidence_ids=["p3", "p4"],
                )
            ],
            skill_tiers=SkillTiers(
                must_have=[Counted(label="SQL", count=3, share=0.75, evidence_ids=ids[:3])],
                common=[Counted(label="Power BI", count=2, share=0.5, evidence_ids=ids[:2])],
                base=4,
            ),
            channels=Finding(
                key="channels",
                text="Competitors advertise mostly on LinkedIn (50%) and Naukri (50%), of the 2 "
                "ads whose job board we know.",
                evidence_ids=["p3", "p4"],
            ),
        ),
        bottom_line=[
            Finding(key="bottom.offer", text="Offer around ₹14.5 LPA.", evidence_ids=ids[:3]),
            Finding(key="bottom.difficulty", text="Competitive. Show pay.", evidence_ids=ids),
            Finding(key="bottom.lead", text="Lead the ad with SQL.", evidence_ids=ids[:3]),
        ],
        hiring_outlook=HiringOutlook(
            label="Competitive",
            reason="66% of postings went up in the last 14 days.",
            score=0.59,
            confidence="Medium",
            confidence_reason="3 of 5 signals had enough data",
            implication="Other employers are hiring for this too.",
        ),
        run_notes=RunNotes(
            questions_asked=[QA(question="Which city?", answer="Bangalore")],
            plan_edits=["max_days_old: 30 -> 60"],
            postings_fetched=6,
            postings_after_dedupe=5,
            postings_relevant_by_title=5,
            postings_analysed=5,
            market_total=211,
            source_split={"Adzuna": 3, "JSearch": 2},
            duplicates_removed=1,
            publishers={"Adzuna": 3, "LinkedIn": 1, "Naukri": 1},
            data_gaps=["work mode not stated in 96% of postings (48 of 50)"],
            searches=["'data analyst' in Bangalore, India, posted in the last 30 days: 5 postings"],
            assumptions=["Ages are counted from the newest posting."],
            warnings=["1 posting could not be analysed and is left out of the figures."],
            technical=TechnicalNotes(
                notes=["Batch 1/1: 1 posting(s) not analysed (timeout)"],
                queries_run=["'data analyst' in bangalore (in) page 1: 5 postings [fixture]"],
                models_used=["google:fast", "google:quality"],
                models_out_of_quota=["google:big: quota used up until 13 Dec 2026 08:00 UTC"],
                extraction_cache_hits=5,
            ),
        ),
    )


def test_markdown_matches_the_golden_file() -> None:
    markdown = render_markdown(fixed_brief(), postings(), "Data Analyst, Bangalore")
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(markdown, encoding="utf-8")
    assert markdown == GOLDEN.read_text(encoding="utf-8")


def test_markdown_shows_three_links_then_a_count_and_escapes_table_pipes() -> None:
    markdown = render_markdown(fixed_brief(), postings(), "Data Analyst, Bangalore")
    assert (
        "[Senior Data Analyst (SQL), Lumenics](https://www.adzuna.in/details/0); "
        "[Data Analyst, Orb](https://www.adzuna.in/details/1); "
        "[Data Analyst](https://www.adzuna.in/details/2) and 2 more."
    ) in markdown
    assert "| Pay \\| median ₹14.5 LPA (₹14,50,000)" in markdown
    assert "₹11 LPA (₹11,00,000) to ₹15.5 LPA (₹15,50,000)" in markdown


def test_missing_pay_and_skills_point_to_the_run_notes() -> None:
    brief = fixed_brief()
    brief.recommendations = Recommendations(suggested_title="Data Analyst")
    brief.run_notes.data_gaps = ["pay not stated in 86% of postings (43 of 50)"]
    markdown = render_markdown(brief, postings(), "Data Analyst, Bangalore")
    assert (
        "**Typical pay range (middle half of salaries):** Not reported: pay not stated in 86% "
        "of ads (43 of 50)."
    ) in markdown
    assert "**Skills:** Not reported: too few ads list skills." in markdown


def state(brief: MarketBrief) -> ScoutState:
    return {
        "brief": brief,
        "postings": postings(),
        "request": HiringRequest(raw_text="Data Analyst, Bangalore"),
        "clarifications": brief.run_notes.questions_asked,
        "plan": SearchPlan(
            title_variants=["data analyst"], location="Bangalore", country_code="in", rationale="r"
        ),
        "plan_edits": brief.run_notes.plan_edits,
        "queries_run": brief.run_notes.technical.queries_run,
        "searches": brief.run_notes.searches,
    }


def test_render_writes_json_markdown_and_transcript(tmp_path: Path) -> None:
    brief = fixed_brief()
    update = render(state(brief), {"configurable": {"runs_dir": str(tmp_path)}})
    folder = Path(update["output_dir"])
    assert folder == tmp_path / "20261201-093000_data-analyst-bangalore"
    assert MarketBrief.model_validate_json((folder / "brief.json").read_text()) == brief
    assert (folder / "brief.md").read_text(encoding="utf-8") == update["brief_markdown"]
    transcript = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
    assert transcript["request"] == "Data Analyst, Bangalore"
    assert transcript["questions"] == [
        {"question": "Which city?", "answer": "Bangalore", "about": None}
    ]
    assert transcript["plan_edits"] == ["max_days_old: 30 -> 60"]
    assert transcript["approved_plan"]["title_variants"] == ["data analyst"]
    assert transcript["searches"] == brief.run_notes.searches
    assert transcript["technical"]["notes"] == brief.run_notes.technical.notes
    assert transcript["technical"]["extraction_cache_hits"] == 5


def test_sources_publishers_and_attribution_are_shown() -> None:
    markdown = render_markdown(fixed_brief(), postings(), "Data Analyst, Bangalore")
    assert "**Sources:** 5 postings: 3 Adzuna, 2 JSearch, 1 duplicate removed." in markdown
    assert "We read 5 job ads; Adzuna lists 211 live ads for this search." in markdown
    assert "**Publishers:** Adzuna 3, LinkedIn 1, Naukri 1." in markdown
    assert markdown.rstrip().endswith("[Jobs by Adzuna](https://www.adzuna.com)")


def test_no_adzuna_attribution_without_adzuna_data() -> None:
    brief = fixed_brief()
    brief.run_notes.source_split = {"JSearch": 5}
    markdown = render_markdown(brief, postings(), "Data Analyst, Bangalore")
    assert "Jobs by Adzuna" not in markdown


def test_publishers_beyond_the_top_six_are_summed() -> None:
    brief = fixed_brief()
    brief.run_notes.publishers = {f"Site {i}": 10 - i for i in range(8)}
    markdown = render_markdown(brief, postings(), "Data Analyst, Bangalore")
    assert "Site 5 5, 2 others (7)." in markdown


def test_how_the_brief_was_made_is_folded_below_the_client_notes() -> None:
    markdown = render_markdown(fixed_brief(), postings(), "Data Analyst, Bangalore")
    client, technical = markdown.split("<details>")
    technical = technical.split("</details>")[0]
    assert "<summary>How this brief was made</summary>" in technical
    assert "1 posting could not be analysed" in client, "caveats stay in view"
    for line in (
        "Searches run",
        "**Sources:**",
        "[fixture]",
        "not analysed (timeout)",
        "google:quality",
        "cache: 5",
    ):
        assert line not in client
        assert line in technical


def test_a_disk_error_is_a_warning_and_the_markdown_is_kept(tmp_path: Path) -> None:
    blocker = tmp_path / "runs"
    blocker.write_text("a file where the runs folder should be")
    update = render(state(fixed_brief()), {"configurable": {"runs_dir": str(blocker)}})
    assert update["warnings"][0].startswith("Could not save the brief:")
    assert update["brief_markdown"].startswith("# Talent market brief: Data Analyst, Bangalore")


@pytest.mark.parametrize(
    ("text", "slug"),
    [("Data Analyst Bangalore", "data-analyst-bangalore"), ("C++ / Pune", "c-pune"), ("", "brief")],
)
def test_slugify(text: str, slug: str) -> None:
    assert slugify(text) == slug


def test_run_folder_is_timestamped() -> None:
    assert run_folder(fixed_brief(), Path("runs")).name == "20261201-093000_data-analyst-bangalore"


def test_posting_counts_reconcile_repeats_duplicates_and_the_title_pre_check() -> None:
    from scout.brief.markdown import _posting_counts
    from scout.schemas import RunNotes

    notes = RunNotes(
        postings_fetched=109, postings_after_dedupe=107, duplicates_removed=1,
        postings_relevant_by_title=87, postings_analysed=96,
    )  # fmt: skip
    assert _posting_counts(notes) == (
        "109 fetched, 107 distinct (1 returned by more than one search, 1 cross-source "
        "duplicate); 87 name the role's key word in their title; 96 are this role on reading the ad"
    )
