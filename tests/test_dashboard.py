"""Overview figures keep the same denominators as the downloaded brief."""

from api.reports import present

from tests.brief_fixture import fixture_state


def test_dashboard_activity_is_disjoint_and_complete():
    metrics = fixture_state()["metrics"]
    demand = metrics.demand
    report = present(metrics, dated=set(demand.evidence_ids))
    assert report["country"] == "in"
    groups = report["activity"]
    assert sorted(pid for group in groups for pid in group["ids"]) == sorted(demand.evidence_ids)
    assert groups[0]["ids"] == demand.posted_within[0].evidence_ids
    assert set(groups[0]["ids"] + groups[1]["ids"]) == set(demand.posted_within[1].evidence_ids)


def test_old_and_undated_ads_are_never_counted_as_recent():
    metrics = fixture_state()["metrics"]
    demand = metrics.demand
    demand.evidence_ids.extend(["old", "no-date"])
    groups = present(metrics, dated={*demand.evidence_ids} - {"no-date"})["activity"]
    assert groups[-2:] == [
        {"label": "Over 30 days", "ids": ["old"]},
        {"label": "Undated", "ids": ["no-date"]},
    ]
