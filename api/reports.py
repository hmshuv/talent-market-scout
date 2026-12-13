"""Project the original graph output into the browser report and evidence views."""

from typing import Any

from scout.analysis.demand import _ages
from scout.brief.facts import build_facts
from scout.brief.markdown import public_url
from scout.brief.money import percent, short_money
from scout.knowledge import entries
from scout.state import ScoutState


def project(state: ScoutState) -> dict[str, Any]:
    """Give the client denominators and links, never the underlying job descriptions."""
    postings = state.get("postings", {})
    metrics = state.get("metrics")
    if not metrics:
        return {}
    _, ages = _ages({k: postings[k] for k in metrics.demand.evidence_ids if k in postings})
    pay = metrics.pay
    # Equal-width weekly bins preserve relative frequency. Every observation has an ID.
    bins: dict[int, list[str]] = {}
    for key, age in ages.items():
        bins.setdefault(int(age // 7), []).append(key)
    result: dict[str, Any] = {
        "weeks": [
            {"label": f"{i * 7}\u2013{i * 7 + 6} days", "ids": bins.get(i, [])}
            for i in range(max(bins, default=-1) + 1)
        ],
        "salary": [
            short_money(v, pay.currency) for v in (pay.p25, pay.median, pay.p75) if v is not None
        ],
        "fresh": percent(metrics.demand.posted_within[1].share)
        if len(metrics.demand.posted_within) > 1
        else None,
        "disclosure": percent(pay.disclosure_rate),
        "metrics": metrics.model_dump(mode="json"),
        "facts": [
            f.model_dump(include={"text", "evidence_ids", "query"})
            for f in build_facts(metrics).values()
        ],
        "synthetic": any(
            (p.url or "").startswith("https://example.com/synthetic/") for p in postings.values()
        ),
        "categories": {
            item.label: entries("skills").get(item.label, {}).get("category", "Other")
            for item in metrics.skills.top_skills
        },
        "evidence": {
            k: {
                "title": p.title,
                "company": p.company,
                "url": public_url(p),
                "source": p.source,
                "age": ages.get(k),
            }
            for k, p in postings.items()
        },
    }
    if metrics.unspecified_location_ids:
        ids = metrics.unspecified_location_ids
        result["facts"].append(
            {"text": f"{len(ids)} without a specific location", "evidence_ids": ids, "query": None}
        )
    if metrics.elsewhere_ids:
        result["facts"].append(
            {"text": metrics.location_label, "evidence_ids": metrics.elsewhere_ids, "query": None}
        )
    if brief := state.get("brief"):
        result.update(brief=brief.model_dump(mode="json"), markdown=state.get("brief_markdown", ""))
    return result
