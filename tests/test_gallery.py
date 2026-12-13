"""The sample gallery: rows with size and date, figures re-presented by current code, and
rebuilding only what the current schemas reject. Runs on the bundled synthetic sample."""

import json
import shutil
from pathlib import Path

import pytest
from api.gallery import _servable, entry, folder, load

from scout.sources.library import library, recorded_on

BUNDLED = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample() -> Path:
    shutil.copytree(BUNDLED, "tests/fixtures")
    return folder(library()[0])


def test_a_gallery_row_gives_postings_and_the_recording_date(sample: Path) -> None:
    item = library()[0]
    row = entry(item)
    metrics = json.loads((sample / "metrics.json").read_text())
    assert row["postings"] == metrics["demand"]["relevant_count"]
    assert row["recorded_at"] == recorded_on(item.request_text)
    assert row["title"] == "Data Analyst, Bangalore"


def test_an_unreadable_sample_is_listed_without_figures(sample: Path) -> None:
    (sample / "metrics.json").write_text("{}")
    assert entry(library()[0])["postings"] is None


def test_opening_a_sample_re_presents_its_figures_with_current_code(sample: Path) -> None:
    meta = json.loads((sample / "metadata.json").read_text())
    assert "tiles" not in meta, "only the posting-level view is stored"
    shown = load(library()[0])
    assert {"tiles", "pay_strip", "skill_chart", "changes", "brief", "evidence"} <= set(shown)
    assert len(shown["brief"]["recommendations"]["lead_skills"]) <= 5


def test_a_saved_brief_gains_the_recruiter_views_and_a_current_markdown(sample: Path) -> None:
    """A sample saved before the bottom line existed still opens with it, and its download
    is rendered by the current code rather than served stale."""
    shown = load(library()[0])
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
        load(library()[0])


def test_a_sample_built_from_an_older_recording_is_rebuilt(sample: Path) -> None:
    """A recording that gained pages must be rebuilt: load() would refuse the stale sample."""
    meta = json.loads((sample / "metadata.json").read_text())
    meta["recording"]["pages"] += 1
    (sample / "metadata.json").write_text(json.dumps(meta))
    assert not _servable(sample, library()[0])
    with pytest.raises(ValueError, match="Recording changed"):
        load(library()[0])
