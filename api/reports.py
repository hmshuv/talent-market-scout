"""Project graph output into the browser's report: every figure computed here, in Python.

Why: the browser only lays figures out. Tiles, the pay strip, the skills chart and the dated
changes come from scout.ui.view, the same functions Streamlit draws, so the two interfaces
cannot disagree with each other or with brief.md.
"""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, cast

from pydantic_core import to_jsonable_python

from scout.analysis.demand import _ages
from scout.brief.facts import build_facts
from scout.brief.markdown import public_url, render_markdown
from scout.brief.money import percent, short_money
from scout.brief.plain import plain_reason
from scout.brief.recruiter import ad_starter, complete, email_text, scale_line
from scout.knowledge import entries, lookup_place
from scout.schemas import MarketBrief, MarketMetrics, Posting
from scout.state import ScoutState
from scout.ui import view


def _activity(metrics: MarketMetrics, dated: set[str]) -> list[dict[str, Any]]:
    """Partition cumulative windows once so every square links to exactly one analysed ad."""
    demand = metrics.demand
    unseen = dict.fromkeys(demand.evidence_ids)
    groups = []
    for label, window in zip(
        ("Past week", "8\u201314 days", "15\u201330 days"), demand.posted_within, strict=False
    ):
        ids = [key for key in window.evidence_ids if key in unseen]
        groups.append({"label": label, "ids": ids})
        for key in ids:
            del unseen[key]
    for label, known in (("Over 30 days", True), ("Undated", False)):
        if rest := [key for key in unseen if (key in dated) == known]:
            groups.append({"label": label, "ids": rest})
    return groups


def present(
    metrics: MarketMetrics, brief: MarketBrief | None = None, *, dated: set[str] | None = None
) -> dict[str, Any]:
    """The figures that depend only on the metrics and the brief, so a saved sample is
    re-presented by the current code instead of serving a stale projection."""
    pay, chart, employers = metrics.pay, view.skill_chart(metrics), view.employer_chart(metrics)
    channels = view.channel_chart(metrics)
    place = lookup_place(brief.location if brief else metrics.location_label or "")
    result: dict[str, Any] = {
        "activity": _activity(metrics, dated or set()),
        "country": place["country"] if place and place["scope"] != "country" else None,
        "salary": [
            short_money(v, pay.currency, pay.period)
            for v in (pay.p25, pay.median, pay.p75)
            if v is not None
        ],
        "fresh": percent(metrics.demand.posted_within[1].share)
        if len(metrics.demand.posted_within) > 1
        else None,
        "disclosure": percent(pay.disclosure_rate),
        "metrics": metrics.model_dump(mode="json"),
        "tiles": [asdict(t) for t in view.tiles(metrics, brief.run_notes if brief else None)],
        "pay_strip": asdict(strip) if (strip := view.pay_strip(metrics)) else None,
        "skill_chart": asdict(chart) if chart else None,
        "employer_chart": {
            "bars": [item.model_dump() for item in employers.bars],
            "note": employers.note,
        },
        "channel_chart": asdict(channels) if channels else None,
        "changes": [asdict(change) for change in view.changes(metrics)],
        "reasons": {key: plain_reason(c.reason) for key, c in metrics.confidence.items()},
        "facts": _facts(metrics),
        "categories": {
            item.label: entries("skills").get(item.label, {}).get("category", "Other")
            for item in metrics.skills.top_skills
        },
    }
    if brief is not None:
        result |= _recruiter(complete(brief, metrics), metrics)
    # dataclasses.asdict leaves pydantic models (a chart's Counted bars) as objects; the event
    # stream json.dumps this, so convert every nested value here, once, for every caller.
    return cast(dict[str, Any], to_jsonable_python(result))


def _recruiter(brief: MarketBrief, metrics: MarketMetrics) -> dict[str, Any]:
    """The brief as recruiters read it: re-completed by the current code (so a saved brief
    gains the bottom line), the email and ad texts, and each confidence reason in plain
    words. brief.json itself keeps the technical reasons."""
    notes = brief.run_notes
    return {
        "brief": brief.model_dump(mode="json"),
        "scale": scale_line(brief),
        "email": email_text(brief, metrics),
        "ad_starter": ad_starter(brief, metrics),
        "plain": {
            "insights": [plain_reason(i.confidence_reason) for i in brief.insights],
            "outlook": plain_reason(brief.hiring_outlook.confidence_reason),
            "notes": [plain_reason(line) for line in [*notes.warnings, *notes.data_gaps]],
        },
    }


def saved_markdown(
    metrics: MarketMetrics,
    brief: MarketBrief,
    evidence: Mapping[str, Mapping[str, Any]],
    request_text: str,
) -> str:
    """brief.md for a saved run, rendered by the current code from its brief and evidence
    links, so a downloaded sample matches what the page shows."""
    postings = {
        pid: Posting(
            id=pid,
            title=item["title"],
            company=item.get("company"),
            url=item.get("url"),
            source=item["source"],
        )
        for pid, item in evidence.items()
    }
    return render_markdown(complete(brief, metrics), postings, request_text)


def _facts(metrics: MarketMetrics) -> list[dict[str, Any]]:
    """Each quotable fact with its evidence, for linking the brief's figures to postings."""
    facts = [
        f.model_dump(include={"text", "evidence_ids", "query"})
        for f in build_facts(metrics).values()
    ]
    if ids := metrics.unspecified_location_ids:
        facts.append(
            {"text": f"{len(ids)} without a specific location", "evidence_ids": ids, "query": None}
        )
    if metrics.elsewhere_ids:
        facts.append(
            {"text": metrics.location_label, "evidence_ids": metrics.elsewhere_ids, "query": None}
        )
    return facts


def project(state: ScoutState) -> dict[str, Any]:
    """Give the client denominators and links, never the underlying job descriptions."""
    postings = state.get("postings", {})
    metrics = state.get("metrics")
    if not metrics:
        return {}
    _, ages = _ages({k: postings[k] for k in metrics.demand.evidence_ids if k in postings})
    # Equal-width weekly bins preserve relative frequency. Every observation has an ID.
    bins: dict[int, list[str]] = {}
    for key, age in ages.items():
        bins.setdefault(int(age // 7), []).append(key)
    result = present(metrics, state.get("brief"), dated=set(ages))
    result |= {
        "weeks": [
            {"label": f"{i * 7}\u2013{i * 7 + 6} days", "ids": bins.get(i, [])}
            for i in range(max(bins, default=-1) + 1)
        ],
        "synthetic": any(
            (p.url or "").startswith("https://example.com/synthetic/") for p in postings.values()
        ),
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
    if "brief" in result:
        result["markdown"] = state.get("brief_markdown", "")
    return result
