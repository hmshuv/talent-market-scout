"""Small browser projections. Recorded previews use the same metrics and templates, offline."""

from typing import Any

from scout.analysis.demand import _ages
from scout.analysis.hiring_terms import names_intern_level
from scout.analysis.relevance import relevant_ids
from scout.analysis.skills import SKILL_ALIASES, surface_forms, whole_word_pattern
from scout.brief.facts import build_facts
from scout.brief.markdown import public_url, render_markdown
from scout.brief.money import percent, short_money
from scout.knowledge import entries
from scout.nodes.compute_metrics import build_metrics
from scout.nodes.fetch import market_context
from scout.nodes.write_brief import write_brief
from scout.schemas import HiringRequest, Posting, PostingExtraction, SearchPlan
from scout.sources.base import SearchQuery
from scout.sources.dedupe import remove_cross_source_duplicates
from scout.sources.guarded import web_mode
from scout.sources.library import RecordedSearch
from scout.sources.search import search_all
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
    if brief := state.get("brief"):
        result.update(brief=brief.model_dump(mode="json"), markdown=state.get("brief_markdown", ""))
    return result


def _literal(p: Posting) -> PostingExtraction:
    """Offline previews count literal dictionary hits only. No claims about inferred skills."""
    text = f"{p.title} {p.text}".casefold()
    skills = [
        k
        for k in SKILL_ALIASES
        if any(whole_word_pattern(f).search(text) for f in surface_forms(k))
    ]
    return PostingExtraction(posting_id=p.id, is_relevant=True, skills=skills)


def preview(item: RecordedSearch) -> dict[str, Any]:
    """Force fixtures even on an owner's machine. A gallery click never spends credits."""
    token = web_mode.set("replay")
    plan = SearchPlan.model_validate(
        {
            **item.plan_edits(),
            "location": item.display_location,
            "target_postings": 100,
            "rationale": "Recorded example",
        }
    )
    try:
        result = search_all(
            SearchQuery(
                (item.variant,),
                plan.location,
                item.country,
                item.max_days_old,
                100,
                "sample",
                plan.location_scope,
                item.remote,
            )
        )
    finally:
        web_mode.reset(token)
    clean = remove_cross_source_duplicates(result.postings)
    postings = {p.id: p for p in clean.postings}
    ids = relevant_ids(clean.postings, plan.title_variants)
    if not ids:
        raise ValueError("No readable matching postings")
    request = HiringRequest(
        raw_text=item.request_text,
        role=item.request_text.split(",")[0],
        seniority="intern" if names_intern_level(item.variant) else "any",
    )
    state: ScoutState = {
        "request": request,
        "plan": plan,
        "postings": postings,
        "extractions": {k: _literal(postings[k]) for k in ids},
        "raw_fetched_count": result.raw_count,
        "duplicates_removed": len(clean.removed),
        "relevant_count": len(ids),
        "searches": [item.request_text],
        "queries_run": result.queries_run,
        "assumptions": [
            "Recorded preview. Title matching, dictionary skills and structured pay only."
        ],
    }
    totals = {k.casefold(): count for k, count in result.total_available.items()}
    market, notes = market_context(plan, totals, len(ids))
    if market:
        state["market_size"] = market["market_size"]
        state["market_query"] = market["market_query"]
    state["tech_notes"] = notes
    state["metrics"], state["warnings"] = build_metrics(state)
    state["brief"] = write_brief(state, offline=True)["brief"]
    assert state["brief"] is not None
    state["brief_markdown"] = render_markdown(state["brief"], postings, item.request_text)
    return project(state)
