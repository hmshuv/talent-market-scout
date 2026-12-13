"""Where competitors advertise: board names, the Adzuna split and the coverage rule."""

from __future__ import annotations

from scout.analysis.channels import board_name, channel_metrics
from scout.analysis.coverage import metric_coverage
from scout.schemas import Posting
from tests.brief_fixture import fixture_state


def _posting(pid: str, source: str = "jsearch", publisher: str | None = None) -> Posting:
    return Posting(id=pid, title="Data Analyst", source=source, publisher=publisher)  # type: ignore[arg-type]


def test_board_names_drop_domains_and_spacing() -> None:
    assert board_name("Naukri.com") == "Naukri"
    assert board_name("  LinkedIn ") == "LinkedIn"
    assert board_name("Reed.co.uk") == "Reed"
    assert board_name("Built In") == "Built In"


def test_adzuna_ads_are_counted_apart_and_boards_share_the_named_base() -> None:
    postings = {
        "a1": _posting("a1", "adzuna", "Adzuna"),
        "a2": _posting("a2", "adzuna", "Adzuna"),
        "j1": _posting("j1", publisher="LinkedIn"),
        "j2": _posting("j2", publisher="linkedin"),
        "j3": _posting("j3", publisher="Naukri.com"),
        "j4": _posting("j4", publisher=None),
        "x": _posting("x", publisher="Indeed"),
    }
    mix = channel_metrics(postings, ["a1", "a2", "j1", "j2", "j3", "j4", "missing"])
    assert (mix.analysed_count, mix.named_count) == (6, 3), "j4 has no board; x not analysed"
    assert [(b.label, b.count, round(b.share, 2)) for b in mix.boards] == [
        ("LinkedIn", 2, 0.67),
        ("Naukri", 1, 0.33),
    ]
    assert mix.boards[0].evidence_ids == ["j1", "j2"], "boards merge ignoring case"
    assert mix.search_engine is not None
    assert (mix.search_engine.count, mix.search_engine.evidence_ids) == (2, ["a1", "a2"])


def test_an_adzuna_only_run_has_a_channel_gap_that_says_why() -> None:
    metrics = fixture_state()["metrics"]
    assert metrics.channels is not None
    assert metrics.channels.named_count == 0
    gap = metrics.coverage["channels"]
    assert not gap.eligible
    assert gap.gap_note == (
        "where competitors advertise: 0 of 50 postings name their job board (Adzuna's never "
        "do); too few to report"
    )


def test_few_named_boards_are_reported_as_a_rough_guide() -> None:
    metrics = fixture_state()["metrics"]
    postings = {f"j{i}": _posting(f"j{i}", publisher="LinkedIn") for i in range(6)}
    postings |= {f"a{i}": _posting(f"a{i}", "adzuna") for i in range(30)}
    channels = channel_metrics(postings, list(postings))
    found = metric_coverage(metrics.demand, metrics.pay, metrics.skills, channels)["channels"]
    assert (found.eligible, found.demoted) == (True, True), "6 of 36 is under 30%"
    assert found.caveat == (
        "based on only 6 ads whose job board is named, so treat it as a rough guide"
    )
