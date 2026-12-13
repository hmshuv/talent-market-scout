"""Recruiter views: skill tiers, the channel line, the bottom line, the email text, the job-ad
starter, the two new ad tips and plain words. Every figure in them must be a fact's figure."""

from __future__ import annotations

import re

import pytest

from scout.brief.ad_tips import ad_tips
from scout.brief.assemble import salary_band
from scout.brief.facts import build_facts, quotable_texts
from scout.brief.grounding import allowed_values, ungrounded_figures
from scout.brief.plain import IMPLICATIONS, implication, plain_reason
from scout.brief.recruiter import (
    LINK,
    ad_starter,
    bottom_line,
    channel_finding,
    complete,
    email_text,
    skill_tiers,
)
from scout.brief.validate import JARGON, draft_problems
from scout.nodes.compute_metrics import build_metrics
from scout.schemas import (
    OUTLOOK_CAVEAT,
    MarketMetrics,
    Recommendations,
)
from scout.state import ScoutState
from tests.brief_fixture import fixture_state, rules_for
from tests.test_brief import GOOD, draft
from tests.test_render import fixed_brief

BOARDS = ["LinkedIn"] * 12 + ["Naukri.com"] * 8 + ["Indeed"] * 4 + ["Shine"] * 2
"""26 of the 50 fixture postings re-labelled as JSearch ads carried by these boards."""
SKILL_LISTS = (
    [["SQL", "Python"]] * 10
    + [["SQL", "Power BI"]] * 2
    + [["Power BI", "Excel"]] * 3
    + [["Tableau"]] * 3
    + [["Airflow", "Spark"]] * 2
)
"""20 postings list skills: SQL 12 (60%), Python 10 (50%), Power BI 5 (25%), Excel and
Tableau 3 (15%), Airflow and Spark 2 (10%)."""


def recruiter_state() -> ScoutState:
    """The fixture run with a channel mix and a must-have tier, recomputed by code."""
    state = fixture_state()
    ids = list(state["postings"])
    for pid, board in zip(ids, BOARDS, strict=False):
        posting = state["postings"][pid]
        update = {"source": "jsearch", "publisher": board}
        state["postings"][pid] = posting.model_copy(update=update)
    for i, pid in enumerate(ids):
        skills = SKILL_LISTS[i] if i < len(SKILL_LISTS) else []
        state["extractions"][pid] = state["extractions"][pid].model_copy(update={"skills": skills})
    state["metrics"] = build_metrics(state)[0]
    return state


@pytest.fixture
def rich() -> MarketMetrics:
    return recruiter_state()["metrics"]


def _allowed(metrics: MarketMetrics) -> set[tuple[str, float]]:
    """What a brief may quote: every fact (with its reason and complement) and every tip."""
    facts = build_facts(metrics)
    return allowed_values(
        [*quotable_texts(facts), *(t.text for t in ad_tips(metrics, "Data Analyst"))]
    )


def _recs(metrics: MarketMetrics) -> Recommendations:
    return Recommendations(
        suggested_title="Data Analyst",
        salary_band=salary_band(metrics),
        skill_tiers=skill_tiers(metrics),
        channels=channel_finding(metrics),
    )


# ---------------------------------------------------------------------------
# Skill tiers
# ---------------------------------------------------------------------------
def test_skills_split_at_half_and_a_fifth_with_three_differentiators(rich: MarketMetrics) -> None:
    tiers = skill_tiers(rich)
    assert tiers is not None
    assert tiers.base == 20
    assert [i.label for i in tiers.must_have] == ["SQL", "Python"], "60% and exactly 50%"
    assert [i.label for i in tiers.common] == ["Power BI"], "25%"
    assert len(tiers.differentiators) == 3, "top three under 20%"
    assert all(i.share < 0.2 and i.count >= 2 for i in tiers.differentiators)
    assert tiers.caveat is None, "20 of 50 postings list skills: 40% coverage"


def test_thin_skills_carry_their_caveat_and_gaps_give_no_tiers() -> None:
    metrics = fixture_state()["metrics"]
    tiers = skill_tiers(metrics)
    assert tiers is not None
    assert not tiers.must_have, "SQL tops out at 36%"
    assert tiers.caveat == "based on only 11 ads that list skills, so treat it as a rough guide"
    gap = metrics.model_copy(deep=True)
    gap.coverage["skills"].eligible = False
    assert skill_tiers(gap) is None


# ---------------------------------------------------------------------------
# Where competitors advertise
# ---------------------------------------------------------------------------
def test_the_channel_line_names_the_top_boards_and_its_scope(rich: MarketMetrics) -> None:
    finding = channel_finding(rich)
    assert finding is not None
    assert finding.text == (
        "Competitors advertise mostly on LinkedIn (46%) and Naukri (31%), of the 26 ads whose "
        "job board we know. Another 24 came through Adzuna, which doesn't say where they were "
        "first posted. This reflects the sources we searched, not the whole market."
    )
    assert len(finding.evidence_ids) == 20, "LinkedIn's 12 and Naukri's 8"


def test_a_fragmented_mix_is_not_called_mostly(rich: MarketMetrics) -> None:
    """LinkedIn 5 and Shine 5 of 26 named ads is 38%: the spread is the finding, not 'mostly'."""
    spread = rich.model_copy(deep=True)
    assert spread.channels is not None
    spread.channels.boards[0].count, spread.channels.boards[1].count = 5, 5
    spread.channels.boards[0].share = spread.channels.boards[1].share = 5 / 26
    finding = channel_finding(spread)
    assert finding is not None
    assert finding.text.startswith(
        "Competitors' ads are spread across many job boards; the most used are LinkedIn (19%) "
        "and Naukri (19%), of the 26 ads whose job board we know."
    )


def test_no_channel_line_for_an_adzuna_only_run() -> None:
    assert channel_finding(fixture_state()["metrics"]) is None


def test_channel_facts_are_on_the_sheet_for_the_model(rich: MarketMetrics) -> None:
    facts = build_facts(rich)
    assert facts["channels.top[0]"].text == "LinkedIn: 12 of 26 ads whose job board is named (46%)"
    assert facts["channels.top[0]"].group == "channels"
    assert "channels.top[3]" not in facts, "three boards at most"


# ---------------------------------------------------------------------------
# Ad tips
# ---------------------------------------------------------------------------
def test_skill_and_channel_tips_fire_with_their_evidence(rich: MarketMetrics) -> None:
    tips = {tip.key: tip for tip in ad_tips(rich, "Data Analyst")}
    split = tips["tip.split_skills"]
    assert split.text == (
        "List SQL (60%) and Python (50%) as must-haves and Power BI, Microsoft Excel, Tableau "
        "and Airflow as nice-to-haves (shares of the 20 ads that list skills), so the ad "
        "doesn't read as a wish list."
    )
    assert split.posting_count == 12, "every posting asking for a must-have"
    channels = tips["tip.where_to_post"]
    assert channels.text == (
        "Post on LinkedIn and Naukri first: they carry 46% and 31% of the competing ads whose "
        "job board we know (12 and 8 of 26). This reflects the sources we searched, not the "
        "whole market."
    )
    assert channels.posting_count == 20


def test_no_channel_tip_below_ten_named_ads() -> None:
    state = fixture_state()
    for pid in list(state["postings"])[:9]:
        posting = state["postings"][pid]
        state["postings"][pid] = posting.model_copy(update={"source": "jsearch", "publisher": "X"})
    metrics = build_metrics(state)[0]
    assert "tip.where_to_post" not in {t.key for t in ad_tips(metrics, "Data Analyst")}


# ---------------------------------------------------------------------------
# Bottom line
# ---------------------------------------------------------------------------
def test_the_bottom_line_offers_pay_says_how_hard_and_what_to_lead_with() -> None:
    metrics = fixture_state()["metrics"]
    offer, difficulty, lead = bottom_line(metrics, _recs(metrics))
    assert offer.text == (
        "Offer around ₹14.5 LPA: the typical pay range (middle half of salaries) is ₹11 LPA "
        "to ₹15.5 LPA. Based on only 7 salaries, so treat it as a rough guide."
    )
    assert len(offer.evidence_ids) == 7
    assert difficulty.text == f"Competitive. {IMPLICATIONS[('Competitive', None)]}"
    assert lead.text == (
        "Lead the ad with SQL and Power BI: 4 and 3 of the 11 ads that list skills ask for "
        "them. No skill appears in half the ads. Based on only 11 ads that list skills, so "
        "treat it as a rough guide."
    )
    assert len(lead.evidence_ids) == 7


def test_thin_pay_says_what_to_do_instead_of_a_figure() -> None:
    metrics = fixture_state()["metrics"]
    recs = _recs(metrics).model_copy(update={"salary_band": None})
    assert bottom_line(metrics, recs)[0].text == (
        "Pay data is thin: only 7 of 50 ads state a salary. Set pay from your own recent "
        "offers, and state a range in the ad to stand out."
    )
    silent = metrics.model_copy(deep=True)
    silent.pay.disclosed_count, silent.pay.disclosed_ids = 0, []
    assert bottom_line(silent, recs)[0].text.startswith(
        "Pay data is thin: none of the 50 ads states a salary."
    )


def test_without_skills_the_ad_leads_with_title_and_pay() -> None:
    metrics = fixture_state()["metrics"]
    recs = _recs(metrics).model_copy(update={"skill_tiers": None})
    assert bottom_line(metrics, recs)[2].text == (
        "Lead the ad with a clear title (Data Analyst) and the pay range: too few ads list "
        "skills to rank them."
    )


@pytest.mark.parametrize("state", [fixture_state, recruiter_state])
def test_every_figure_in_the_recruiter_views_is_a_fact(state: object) -> None:
    """Grounding, as for the model's prose: no view may show a number the sheet lacks."""
    metrics = state()["metrics"]  # type: ignore[operator]
    allowed = _allowed(metrics)
    brief = complete(fixed_brief().model_copy(update={"recommendations": _recs(metrics)}), metrics)
    texts = [line.text for line in brief.bottom_line]
    texts += [brief.recommendations.channels.text] if brief.recommendations.channels else []
    body = email_text(brief, metrics).split("Key numbers")[1].split(OUTLOOK_CAVEAT)[0]
    texts += body.splitlines()
    for text in texts:
        assert ungrounded_figures(text, allowed) == [], text


def test_implications_cover_every_label_and_carry_no_figures() -> None:
    for label, lean in IMPLICATIONS:
        assert implication(label, lean)
        assert not re.search(r"\d", implication(label, lean))
    assert implication("Competitive", "hard to fill") != implication("Competitive", None)


# ---------------------------------------------------------------------------
# Email text and the job-ad starter
# ---------------------------------------------------------------------------
def test_the_email_text_has_the_bottom_line_numbers_link_and_attribution(
    rich: MarketMetrics,
) -> None:
    brief = complete(fixed_brief().model_copy(update={"recommendations": _recs(rich)}), rich)
    text = email_text(brief, rich)
    assert text.startswith("Talent market brief: Data Analyst, Bangalore (1 Dec 2026)\n")
    for line in brief.bottom_line:
        assert f"- {line.text}" in text
    assert "- We read 5 job ads; Adzuna lists 211 live ads for this search." in text
    assert "Must-have skills (share of the ads that list skills): SQL (60%) and Python (50%)." in (
        text
    )
    assert "- Competitors advertise mostly on LinkedIn (46%) and Naukri (31%)" in text
    assert f"Full brief: {LINK}" in text
    assert text.rstrip().endswith("Jobs by Adzuna: https://www.adzuna.com")
    assert not JARGON.search(text)


def test_the_ad_starter_fills_facts_and_leaves_brackets_for_the_client(
    rich: MarketMetrics,
) -> None:
    brief = complete(fixed_brief().model_copy(update={"recommendations": _recs(rich)}), rich)
    starter = ad_starter(brief, rich)
    assert starter.splitlines()[:5] == [
        "Data Analyst",
        "Location: Bangalore · Work mode: [on-site / hybrid / remote]",
        "Pay: ₹11 LPA to ₹15.5 LPA",
        "Must-have skills: SQL, Python",
        "Nice to have: Power BI, Microsoft Excel, Tableau, Airflow",
    ]
    unknown = brief.model_copy(deep=True)
    unknown.recommendations.salary_band = None
    unknown.recommendations.title_note = "add the level you are hiring for"
    lines = ad_starter(unknown, rich).splitlines()
    assert lines[0] == "[Level] Data Analyst (most competing ads that state a level are senior)"
    assert lines[2] == "Pay: Competitive pay"


# ---------------------------------------------------------------------------
# Plain words
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("reason", "plain"),
    [
        ("7 salaries, IQR/median 0.31", "7 salaries, fairly close together"),
        ("40 salaries, IQR/median 0.62 (wide spread)", "40 salaries, widely spread"),
        ("50 relevant postings", "50 job ads"),
        ("1 relevant postings", "1 job ad"),
        (
            "38 postings list skills, SQL in 27 of 38; from 41 full-text postings",
            "38 ads list skills, SQL in 27 of 38; counted in the 41 ads we could read in full",
        ),
        ("33 dated postings", "33 ads with a date"),
        ("4 of 5 signals had enough data", "4 of 5 measures had enough data"),
        ("12 postings list skills, top skill in 4 of 12 (no dominant skill)",
         "12 ads list skills, top skill in 4 of 12; no single skill stands out"),
    ],
)  # fmt: skip
def test_confidence_reasons_read_in_plain_words(reason: str, plain: str) -> None:
    assert plain_reason(reason) == plain
    assert not JARGON.search(plain_reason(reason))


def test_complete_brings_an_older_brief_up_to_date() -> None:
    metrics = fixture_state()["metrics"]
    old = fixed_brief().model_copy(update={"bottom_line": []})
    old.hiring_outlook.caveat = "Outlook reflects employer demand and competition."
    new = complete(old, metrics)
    assert len(new.bottom_line) == 3
    assert new.hiring_outlook.caveat == OUTLOOK_CAVEAT
    assert new.hiring_outlook.implication == implication("Competitive", None)
    assert new.recommendations.skill_tiers is not None
    assert old.bottom_line == [], "the saved brief is not changed in place"


@pytest.mark.parametrize(
    ("statement", "word"),
    [
        ("Median pay is ₹14.5 LPA; the IQR is ₹11 LPA to ₹15.5 LPA.", "IQR"),
        ("The lower quartile is ₹11 LPA, from 7 stated salaries.", "quartile"),
        ("Median pay is ₹14.5 LPA, directional, from 7 stated salaries.", "directional"),
        ("50 relevant postings were analysed.", "relevant postings"),
    ],
)
def test_jargon_in_the_prose_is_sent_back(statement: str, word: str) -> None:
    insights = [(["demand.market_total"], statement), *GOOD[1:]]
    problems = draft_problems(draft(*insights), rules_for(fixture_state()))
    assert any("uses [" in p and word in p for p in problems), problems


def test_a_thin_data_caveat_is_not_a_sample_size_excuse() -> None:
    """'based on only 11 ads that list skills' beside 'competitive' is the required caveat."""
    summary = (
        "211 ads are listed on Adzuna and 50 were analysed. SQL leads a competitive market, "
        "based on only 11 ads that list skills, so treat it as a rough guide. Show the salary."
    )
    problems = draft_problems(draft(*GOOD, summary=summary), rules_for(fixture_state()))
    assert not any("Sample size" in p for p in problems), problems
