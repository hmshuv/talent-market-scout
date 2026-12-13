"""The sample gallery: rows with size and date, figures re-presented by current code, and
rebuilding only what the current schemas reject. Runs on the bundled synthetic sample."""

import json
import shutil
from pathlib import Path

import pytest
from api.gallery import BAKED, _servable, bake, catalog, entry, folder, load, recorded

from scout.sources.library import library, recorded_on

BUNDLED = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample() -> Path:
    shutil.copytree(BUNDLED, "tests/fixtures")
    return folder(library()[0])


def test_a_gallery_row_gives_postings_and_the_recording_date(sample: Path) -> None:
    item = library()[0]
    row = entry(recorded(item))
    metrics = json.loads((sample / "metrics.json").read_text())
    assert row["postings"] == metrics["demand"]["relevant_count"]
    assert row["recorded_at"] == recorded_on(item.request_text)
    assert row["title"] == "Data Analyst, Bangalore"


def test_an_unreadable_sample_is_listed_without_figures(sample: Path) -> None:
    (sample / "metrics.json").write_text("{}")
    assert entry(recorded(library()[0]))["postings"] is None


def test_opening_a_sample_re_presents_its_figures_with_current_code(sample: Path) -> None:
    meta = json.loads((sample / "metadata.json").read_text())
    assert "tiles" not in meta, "only the posting-level view is stored"
    shown = load(recorded(library()[0]))
    assert {"tiles", "pay_strip", "skill_chart", "changes", "brief", "evidence"} <= set(shown)
    assert len(shown["brief"]["recommendations"]["lead_skills"]) <= 5


def test_a_saved_brief_gains_the_recruiter_views_and_a_current_markdown(sample: Path) -> None:
    """A sample saved before the bottom line existed still opens with it, and its download
    is rendered by the current code rather than served stale."""
    shown = load(recorded(library()[0]))
    assert [line["key"] for line in shown["brief"]["bottom_line"]] == [
        "bottom.offer",
        "bottom.difficulty",
        "bottom.lead",
    ]
    assert shown["brief"]["hiring_outlook"]["implication"]
    assert "{link}" in shown["email"]
    assert shown["ad_starter"].splitlines()[2].startswith("Pay: ")
    assert shown["scale"].startswith("We read ")
    assert len(shown["plain"]["insights"]) == len(shown["brief"]["insights"])
    assert "IQR" not in " ".join(shown["plain"]["insights"])
    assert shown["markdown"].startswith("# Talent market brief")
    assert "## Bottom line" in shown["markdown"]
    assert "How this brief was made" in shown["markdown"]


def test_a_sample_the_schemas_reject_is_rebuilt_and_a_valid_one_kept(sample: Path) -> None:
    item = library()[0]
    assert _servable(sample, item)
    brief = json.loads((sample / "brief.json").read_text())
    brief["recommendations"]["lead_skills"] = ["SQL", "Python", "Excel", "Power BI", "R", "SAS"]
    (sample / "brief.json").write_text(json.dumps(brief))
    assert not _servable(sample, item), "six lead skills break the current rule"
    with pytest.raises(ValueError, match="lead_skills"):
        load(recorded(library()[0]))


def test_a_sample_built_from_an_older_recording_is_rebuilt(sample: Path) -> None:
    """A recording that gained pages must be rebuilt: load() would refuse the stale sample."""
    meta = json.loads((sample / "metadata.json").read_text())
    meta["recording"]["pages"] += 1
    (sample / "metadata.json").write_text(json.dumps(meta))
    assert not _servable(sample, library()[0])
    with pytest.raises(ValueError, match="Recording changed"):
        load(recorded(library()[0]))


def test_baked_samples_serve_with_no_recording_present(sample: Path) -> None:
    """The hosted image has no fixtures/live: the committed gallery still opens, without ad
    text, and its download is rendered by the current code."""
    bake(recorded(library()[0]))
    baked = BAKED / sample.name
    assert sorted(p.name for p in baked.iterdir()) == [
        "brief.json", "metadata.json", "metrics.json", "trace.json",
    ]  # fmt: skip
    meta = json.loads((baked / "metadata.json").read_text())
    assert all(
        set(p) <= {"title", "company", "url", "source", "age"} for p in meta["evidence"].values()
    )
    shutil.rmtree("tests/fixtures")
    assert library() == []
    (only,) = catalog().values()
    assert only.path == baked
    assert entry(only)["title"] == "Data Analyst, Bangalore"
    assert load(only)["markdown"].startswith("# Talent market brief")


def test_a_baked_sample_outranks_the_synthetic_example(sample: Path) -> None:
    bake(recorded(library()[0]))
    (only,) = catalog().values()
    assert only.path == BAKED / sample.name


def test_the_presented_report_survives_json_dumps(
    sample: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live event stream json.dumps every metrics update. A channel chart's bars are
    pydantic models inside a dataclass, which asdict() leaves as objects: a run with a board
    mix failed with 'Counted is not JSON serializable' until present() converted them."""
    from api import reports

    from scout.schemas import Counted, MarketMetrics
    from scout.ui.view import ChannelChart

    bar = Counted(label="LinkedIn", count=2, share=0.5, evidence_ids=["a", "b"])
    chart = ChannelChart("Competitors advertise mostly on LinkedIn.", (bar,), ("a", "b"))
    monkeypatch.setattr(reports.view, "channel_chart", lambda metrics: chart)
    metrics = MarketMetrics.model_validate_json((sample / "metrics.json").read_text())
    shown = json.loads(json.dumps(reports.present(metrics)))
    assert shown["channel_chart"]["bars"][0]["label"] == "LinkedIn"


def test_recording_with_extra_pages_does_not_shadow_packaged_dashboard(
    sample: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from api import gallery

    original = recorded(library()[0])
    bake(original)
    live = gallery.LIVE / sample.name
    shutil.copytree(sample, live)
    extended = replace(original.search, pages=original.search.pages + 1)
    monkeypatch.setattr(gallery, "library", lambda: [extended])
    monkeypatch.setattr(gallery, "recorded", lambda item: gallery.Sample(item, live, None))
    (item,) = catalog().values()
    assert item.path == BAKED / sample.name
    assert load(item)["brief"]["role"] == "Data Analyst"
