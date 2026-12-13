"""LangGraph store access. Defaults never override an explicit request or enable a source."""

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.config import get_config, get_store
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from scout.knowledge import contains, entries, hints, normal
from scout.schemas import (
    COUNTRY_SEARCH_NAMES,
    QA,
    ClarifyQuestion,
    HiringRequest,
    MarketMetrics,
    SearchPlan,
)
from scout.trace import emit


def open_store(path: Path) -> SqliteStore:
    """SqliteStore manages its own transactions and is shared by graph worker threads."""
    path.parent.mkdir(exist_ok=True, parents=True)
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
    store = SqliteStore(conn)
    store.setup()
    return store


def context() -> tuple[BaseStore | None, str, str]:
    """No implicit shared profile when a caller omits its identity."""
    try:
        config = get_config().get("configurable", {})
        uid = str(config.get("user_id") or "")
        return (get_store() if uid else None, uid, str(config.get("thread_id", "")))
    except RuntimeError:
        return None, "", ""


def read(store: BaseStore, namespace: tuple[str, ...], key: str) -> dict[str, Any]:
    item = store.get(namespace, key)
    emit(
        "memory_read",
        f"{namespace[0]} {'hit' if item else 'miss'}",
        space=namespace[0],
        hit=item is not None,
    )
    return item.value if item else {}


def write(store: BaseStore, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
    store.put(namespace, key, value)
    emit("memory_write", f"Saved {namespace[0]}", space=namespace[0])


def profile(store: BaseStore, user: str, reset: bool = False) -> dict[str, Any]:
    """The management surface only exposes this user's preferences and saved meanings."""
    result = {}
    for space in ("prefs", "clarifications"):
        ns = (space, user)
        if reset:
            store.delete(ns, "current")
        result[space] = read(store, ns, "current")
    return result


def _explicit(text: str, request: HiringRequest) -> dict[str, Any]:
    """Only save supported values actually present in the request or its answers."""
    found: dict[str, Any] = {}
    for name, item in entries("locations").items():
        if (
            item["scope"] == "country"
            and request.country_code == item["country"]
            and any(contains(text, a) for a in [name, *item["aliases"]])
        ):
            found["country_code"] = request.country_code
    for field in ("seniority", "work_mode"):
        value = getattr(request, field)
        if value != "any" and contains(text, value):
            found[field] = value
    explicit = hints(text)
    for field in ("seniority", "work_mode"):
        if field in explicit:
            found[field] = explicit[field]
    if contains(text, "WFH"):
        found["work_mode"] = "remote"
    if match := re.search(
        r"\b(?:display|show|currency|prefer|in)\s+(?:in\s+)?(INR|USD|GBP)\b", text, re.I
    ):
        found["currency"] = match[1].upper()
    if match := re.search(
        r"\b(?:sources?[: ]+|use |prefer |search )"
        r"((?:adzuna|jsearch)(?:[, +and]+(?:adzuna|jsearch))?)\b",
        text,
        re.I,
    ):
        found["sources"] = re.findall("adzuna|jsearch", match[1].lower())
    return found


def defaults(
    request: HiringRequest, answers: list[QA], blocked: bool = False
) -> tuple[HiringRequest, list[str], list[str], str | None]:
    """Learn separately from the cached parse, so reset takes effect immediately."""
    store, user, _ = context()
    if not store:
        return request, [], [], None
    ns = ("prefs", user)
    saved = read(store, ns, "current")
    text = " ".join([request.raw_text, *(a.answer for a in answers)])
    explicit = _explicit(text, request)
    prefs = {**saved, **explicit}
    if prefs != saved:
        write(store, ns, "current", prefs)
    updates: dict[str, Any] = {}
    notes = []
    if not request.country_code and not blocked and (code := saved.get("country_code")):
        name = COUNTRY_SEARCH_NAMES[code]
        updates.update(country_code=code, location_scope="country", location=name)
        notes.append(f"used saved preference: {name}")
    for field in ("work_mode", "seniority"):
        if (
            getattr(request, field) == "any"
            and field in saved
            and not contains(text, f"any {field.replace('_', ' ')}")
        ):
            updates[field] = saved[field]
            notes.append(f"used saved preference: {saved[field]}")
    if currency := prefs.get("currency"):
        if "currency" not in explicit:
            notes.append(f"used saved preference: {currency}")
        notes.append(f"Display preference {currency}. Pay stays in its original currency.")
    sources = prefs.get("sources", [])
    if sources and "sources" not in explicit:
        notes.append(f"used saved preference: {', '.join(sources)}")
    return request.model_copy(update=updates), notes, sources, currency


def suggest(raw: str, answers: list[QA], questions: list[ClarifyQuestion]) -> list[ClarifyQuestion]:
    """A remembered job family is a suggestion, never consent to a new search."""
    store, user, _ = context()
    if not store:
        return questions
    ns = ("clarifications", user)
    known = read(store, ns, "current")
    for topic in ("role", "location"):
        term = (
            next(
                (
                    word
                    for word in ("engineer", "analyst", "marketing", "developer", "designer")
                    if contains(raw, word)
                ),
                normal(raw),
            )
            if topic == "role"
            else normal(raw)
        )
        k = f"{topic}:{term}"
        answer = next((a.answer for a in reversed(answers) if a.about == topic), None)
        if answer and answer != "(no answer)" and not any(q.about == topic for q in questions):
            known[k] = answer[:120]
            write(store, ns, "current", known)
        elif k in known:
            questions = [
                q.model_copy(update={"text": f"{q.text} Previously: {known[k]}."})
                if q.about == topic
                else q
                for q in questions
            ]
    return questions


def namespace(plan: SearchPlan) -> tuple[str, ...]:
    def slug(text: str) -> str:
        return re.sub("[^a-z0-9]+", "-", normal(text)).strip("-") or "other"

    return ("runs", slug(plan.title_variants[0]), slug(plan.place))


def previous(plan: SearchPlan) -> dict[str, Any]:
    store, user, _ = context()
    if not store:
        return {}
    return read(store, namespace(plan), user)


def parent(thread: str) -> dict[str, Any]:
    """Resolve an explicit refinement independently of later, unrelated searches."""
    store, user, _ = context()
    if not thread or not store:
        return {}
    return read(store, ("followups", user), thread)


def snapshot(plan: SearchPlan, metrics: MarketMetrics, folder: str, request: HiringRequest) -> None:
    """Store only aggregates and the current evidence reference, never posting text."""
    store, user, thread = context()
    if not store or not metrics.demand.relevant_count:
        return
    row = {
        "date": datetime.now(UTC).isoformat(),
        "run": folder,
        "count": metrics.demand.relevant_count,
        "employers": metrics.demand.unique_employers,
        "median": metrics.pay.median if metrics.coverage["pay"].eligible else None,
        "currency": metrics.pay.currency,
        "disclosure": metrics.pay.disclosure_rate,
    }
    ns = namespace(plan)
    write(store, ns, f"snapshot:{user}:{thread}", row)
    write(store, ns, user, row)
    # Use the approved search scope, which may differ from the original intake.
    prior = request.model_dump(include={"role", "work_mode", "seniority", "preferences"})
    prior.update(
        country_code=plan.country_code,
        location=plan.location,
        location_scope=plan.location_scope,
        role=plan.title_variants[0],
    )
    if plan.remote:
        prior["work_mode"] = "remote"
    elif prior["work_mode"] == "remote":
        prior["work_mode"] = "any"
    write(store, ("followups", user), thread, {"fields": prior, "sample": row})
