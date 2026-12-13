"""International countries: the knowledge base, which sources cover which country, the
explained location question, no silent re-asks, related suggestions only, and currency.

The reported bug: "Dev rel role in sweden" asked "Where should we search? India · US · UK"
twice without a word of explanation, then stopped suggesting AI/ML Engineer in Bangalore.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langgraph.types import Command

from scout import countries
from scout.analysis.salary import sanity_bounds
from scout.brief.money import short_money
from scout.brief.recruiter import money
from scout.config import get_source_settings
from scout.graph import build_graph, memory_checkpointer
from scout.knowledge import ROOT, entries
from scout.nodes.approve_plan import apply_plan_edits, country_choices
from scout.nodes.compute_metrics import run_currency
from scout.nodes.intake import intake
from scout.schemas import QA, HiringRequest, SalaryBand, SearchPlan
from scout.sources import adzuna
from scout.sources.countries import (
    covers,
    nearest_searchable,
    searchable_countries,
    source_note,
    sources_for,
    why_not,
)
from scout.sources.library import RecordedSearch, closest, role_family
from tests.fakes import InstallModels, InstallSearch

CONFIG: Any = {"configurable": {"thread_id": "countries"}}
SWEDEN_WHY = (
    "We can't search Sweden with our current sources: Adzuna, our only source turned on, "
    "covers 19 countries, and Sweden isn't one of them."
)


def use_sources(monkeypatch: pytest.MonkeyPatch, sources: str) -> None:
    monkeypatch.setenv("SOURCES", sources)
    get_source_settings.cache_clear()


def parse(clear: bool, questions: list[dict[str, str]] | None = None, **fields: Any) -> dict:
    """A scripted intake reply."""
    return {
        "is_clear": clear,
        "ambiguities": ["place"] if not clear else ["none"],
        "questions": questions or [],
        "parsed": {"raw_text": "Dev rel role in sweden", **fields},
    }


SWEDEN = parse(
    True,
    role="Developer Relations",
    location="Sweden",
    location_scope="country",
    country_code="se",
)


def start(graph: Any, raw: str) -> dict[str, Any]:
    return graph.invoke({"request": HiringRequest(raw_text=raw)}, CONFIG)  # type: ignore[no-any-return]


def resume(graph: Any, paused: dict[str, Any], value: Any) -> dict[str, Any]:
    pause = paused["__interrupt__"][0]
    return graph.invoke(Command(resume={pause.id: value}), CONFIG)  # type: ignore[no-any-return]


def question(paused: dict[str, Any]) -> tuple[str, list[str]]:
    payload = paused["__interrupt__"][0].value
    return payload["questions"][0], payload["options"][0]


# ---------------------------------------------------------------------------
# The knowledge base
# ---------------------------------------------------------------------------
def test_every_country_is_an_iso_code_with_a_known_currency_and_region() -> None:
    raw = json.loads((ROOT / "countries.json").read_text(encoding="utf-8"))
    for code, item in raw["entries"].items():
        assert len(code) == 2, code
        assert code.isascii(), code
        assert code.islower(), code
        assert item["currency"] in entries("currencies"), code
        assert item["region"] in raw["regions"] or item["region"] == "Asia", code
    for name, region in raw["regions"].items():
        assert all(countries.known(c) for c in region["suggest"]), name


def test_every_adzuna_country_is_in_the_knowledge_base() -> None:
    assert len(adzuna.COUNTRIES) == 19
    assert all(countries.known(code) for code in adzuna.COUNTRIES)


def test_names_aliases_and_regions_resolve() -> None:
    assert countries.resolve("Sverige") == "se"
    assert countries.resolve("the netherlands") == "nl"
    assert countries.in_sentence("gb") == "the UK"
    assert countries.resolve("Latin America") is None, "'America' alone is not the US"
    region = countries.region("Remote frontend developer, Europe")
    assert region is not None
    assert region.name == "Europe"


# ---------------------------------------------------------------------------
# Which source covers which country
# ---------------------------------------------------------------------------
def test_adzuna_covers_its_19_sites_and_jsearch_every_known_country() -> None:
    assert covers("adzuna", "de")
    assert not covers("adzuna", "se")
    assert covers("jsearch", "se")
    assert not covers("jsearch", "xx"), "an unknown code is never searched"
    assert sources_for("se", ["adzuna", "jsearch"]) == ["jsearch"]
    assert len(searchable_countries(["adzuna"])) == 19


def test_an_uncovered_country_gets_a_plain_reason_and_the_nearest_covered_ones() -> None:
    assert why_not("se", "Sweden", ["adzuna"]) == SWEDEN_WHY
    assert [countries.name(c) for c in nearest_searchable("se", ["adzuna"])] == [
        "Poland", "Germany", "Netherlands",
    ]  # fmt: skip
    assert why_not(None, "Atlantis", ["adzuna"]) == (
        "We can't search “Atlantis”: it isn't a country we know yet."
    )


def test_the_plan_says_when_a_source_is_left_out() -> None:
    assert source_note("se", ["adzuna", "jsearch"]) == (
        "Adzuna doesn't cover Sweden, so only JSearch is searched."
    )
    assert source_note("de", ["adzuna", "jsearch"]) == "", "both cover Germany"


def test_a_search_skips_a_source_that_lacks_the_country(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scout.sources import search
    from scout.sources.base import SearchQuery, SourceResult

    asked: list[str] = []

    class Recorder:
        def __init__(self, name: Any, label: str) -> None:
            self.name, self.label = name, label

        def search(self, query: SearchQuery) -> SourceResult:
            asked.append(self.label)
            return SourceResult(source=self.name)

        def live_calls_left(self, run_id: str) -> int | None:
            return None

    use_sources(monkeypatch, "adzuna,jsearch")
    for name, label in (("adzuna", "Adzuna"), ("jsearch", "JSearch")):
        monkeypatch.setitem(search.FACTORIES, name, lambda n=name, lb=label: Recorder(n, lb))
    query = SearchQuery(("developer relations",), "Sweden", "se", 30, 30, "r", "country")
    result = search.search_all(query)
    assert asked == ["JSearch"]
    assert result.searched == ["JSearch"]


# ---------------------------------------------------------------------------
# Intake: explained questions, never a silent re-ask
# ---------------------------------------------------------------------------
def test_sweden_with_adzuna_alone_says_why_and_never_searches_elsewhere(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """The reported bug, with only Adzuna on: explained, offered the nearest covered
    countries, asked again only with the answer acknowledged, then a plain stop."""
    install_models([SWEDEN, SWEDEN, SWEDEN])
    searcher = fake_search()
    graph = build_graph(checkpointer=memory_checkpointer())
    first = start(graph, "Dev rel role in sweden")
    text, options = question(first)
    assert text == f"{SWEDEN_WHY} Where should we search? Poland · Germany · Netherlands"
    assert options == ["Poland", "Germany", "Netherlands"]
    second = resume(graph, first, ["Sweden"])
    again, _ = question(second)
    assert again != text
    assert again.startswith("Your answer “Sweden” didn't change this. " + SWEDEN_WHY)
    result = resume(graph, second, ["Sweden"])
    notice = result["stop_notice"]
    assert notice.missing[0].startswith(SWEDEN_WHY)
    assert notice.example_requests == []  # replay mode, nothing related recorded
    assert searcher.searches == []


@pytest.mark.parametrize(
    ("reply", "answer", "why"),
    [
        (
            parse(False, [{"about": "location", "text": "Which country?"}], role="Analyst"),
            "Atlantis",
            "We can't search “Atlantis”: it isn't a country we know yet.",
        ),
        (
            parse(
                False,
                [{"about": "role", "text": "Which role?"}],
                location="India",
                location_scope="country",
                country_code="in",
            ),
            "stuff",
            "We couldn't turn “stuff” into one job title to search.",
        ),
    ],
)
def test_the_same_question_is_never_asked_twice_without_an_explanation(
    install_models: InstallModels, reply: dict[str, Any], answer: str, why: str
) -> None:
    """The model asks the same question again after an unusable answer; the user must be
    told why, and the second question must not read like the first."""
    install_models([reply, reply])
    request = HiringRequest(raw_text="x")
    first = intake({"request": request}, use_cache=False)["pending_questions"]
    answered = [QA(question=q.text, answer=answer, about=q.about) for q in first]
    state: Any = {"request": request, "clarifications": answered, "clarify_rounds": 1}
    second = intake(state, use_cache=False)["pending_questions"]
    assert {q.text for q in second}.isdisjoint({q.text for q in first})
    assert all(q.text.startswith(why) for q in second)


def test_a_region_is_one_question_offering_its_covered_countries(
    install_models: InstallModels,
) -> None:
    install_models([parse(True, role="Frontend Developer", location="Europe", work_mode="remote")])
    update = intake({"request": HiringRequest(raw_text="Remote frontend developer, Europe")})
    [asked] = update["pending_questions"]
    assert asked.text.startswith("Europe spans several countries, and we search one at a time.")
    assert asked.options == ["UK", "Germany", "Netherlands", "France"], "Adzuna's, in order"


def test_an_answer_about_the_place_never_unsettles_the_role(
    install_models: InstallModels,
) -> None:
    """Seen live: after "Germany", the model dropped the role it had read and asked about it."""
    forgot = parse(
        False,
        [{"about": "role", "text": "Which role should we research?"}],
        location="Germany",
        location_scope="country",
        country_code="de",
        work_mode="remote",
    )
    install_models(
        [parse(True, role="Frontend Developer", location="Europe", work_mode="remote"), forgot]
    )
    first = intake({"request": HiringRequest(raw_text="Remote frontend developer, Europe")})
    [asked] = first["pending_questions"]
    state: Any = {
        "request": first["request"],
        "clarifications": [QA(question=asked.text, answer="Germany", about="location")],
        "clarify_rounds": 1,
    }
    second = intake(state)
    assert second["pending_questions"] == []
    assert (second["request"].role, second["request"].country_code) == ("Frontend Developer", "de")


def test_a_covered_country_needs_no_question_and_takes_its_currency(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_models([SWEDEN])
    use_sources(monkeypatch, "adzuna,jsearch")
    update = intake({"request": HiringRequest(raw_text="Dev rel role in sweden")})
    assert update["pending_questions"] == []
    assert (update["request"].country_code, update["request"].currency) == ("se", "SEK")


# ---------------------------------------------------------------------------
# Plan approval
# ---------------------------------------------------------------------------
PLAN = SearchPlan(
    title_variants=["developer relations"],
    location="Sweden",
    location_scope="country",
    country_code="se",
    rationale="r",
)


def test_an_edit_to_an_uncovered_country_is_refused_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_sources(monkeypatch, "adzuna")
    edited, log, warnings = apply_plan_edits(PLAN.model_copy(update={"country_code": "de"}), {
        "country_code": "se", "location": "Sweden",
    })  # fmt: skip
    assert edited.country_code == "de"
    assert log == []
    assert warnings == [f"Ignored plan edits ({SWEDEN_WHY}); used the proposed plan."]


def test_the_country_picker_lists_covered_countries_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_sources(monkeypatch, "adzuna")
    choices = country_choices(PLAN)
    assert choices[0] == {"code": "se", "name": "Sweden"}, "the plan's own country is kept"
    assert {"code": "de", "name": "Germany"} in choices
    assert len(choices) == 20, "Adzuna's 19 plus the plan's own"


def test_the_run_currency_follows_the_plans_country() -> None:
    assert run_currency({"plan": PLAN}) == "SEK"  # type: ignore[typeddict-item]


# ---------------------------------------------------------------------------
# Related suggestions only
# ---------------------------------------------------------------------------
def recorded(variant: str, location: str, country: str) -> RecordedSearch:
    return RecordedSearch("jsearch", variant, location, country, False, 30, 1)


LIBRARY = [
    recorded("ai/ml engineer", "Bangalore", "in"),
    recorded("software developer", "Texas", "us"),
    recorded("data analyst", "London", "gb"),
]


def test_role_family_is_the_head_noun_without_level_words() -> None:
    assert role_family("Senior Backend Developer") == "developer"
    assert role_family("AI Engineer Intern") == "engineer"
    assert role_family("Developer Relations") == "relations"


def test_unrelated_recordings_are_never_suggested() -> None:
    assert closest("Developer Relations", LIBRARY, country="se") == []
    assert [s.variant for s in closest("Backend developer", LIBRARY, country="sg")] == [
        "software developer"
    ]
    assert [s.variant for s in closest("Sales Manager", LIBRARY, country="gb")] == [
        "data analyst"
    ], "same country, different role: still related"


# ---------------------------------------------------------------------------
# Currency per country
# ---------------------------------------------------------------------------
def test_lpa_only_for_inr_and_codes_elsewhere() -> None:
    assert short_money(540_000, "SEK") == "SEK 540,000"
    assert short_money(1_450_000, "INR") == "₹14.5 LPA"
    assert short_money(54_000, "EUR") == "€54,000"
    band = SalaryBand(
        p25=480_000, median=540_000, p75=600_000, currency="SEK", sample_size=6,
        disclosure_rate=0.1, evidence_ids=[f"p{i}" for i in range(6)],
    )  # fmt: skip
    assert money(band, band.median) == "SEK 540,000 a year"


def test_pay_bounds_exist_for_every_country_currency() -> None:
    for code in countries.codes():
        low, high = sanity_bounds(countries.currency(code))
        assert 0 < low < high < float("inf"), code
    assert sanity_bounds("SEK") == (150_000, 10_000_000)
