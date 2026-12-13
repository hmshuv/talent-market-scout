"""LangGraph store access. Defaults never override an explicit request or enable a source."""

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langgraph.config import get_config, get_store
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from scout import countries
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


_CURRENCY_CODES = "|".join(entries("currencies"))
"""Every currency the knowledge base knows; a code counts only in capitals ('in SEK'), so
'try' or 'pen' in a sentence never reads as Turkish lira or Peruvian sol."""


def _explicit(text: str, request: HiringRequest) -> dict[str, Any]:
    """Only save supported values actually present in the request or its answers."""
    found: dict[str, Any] = {}
    code = request.country_code
    if code is not None and any(contains(text, a) for a in countries.aliases(code)):
        found["country_code"] = code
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
        rf"\b(?:display|show|currency|prefer|in)\s+(?:in\s+)?(?-i:({_CURRENCY_CODES}))\b",
        text,
        re.I,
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


def forget(store: BaseStore, user: str, space: str, key: str) -> None:
    """Remove only the named preference, never run history or a different profile."""
    if space not in ("prefs", "clarifications"):
        raise ValueError("Unknown preference group")
    ns = (space, user)
    current = read(store, ns, "current")
    if key in current:
        del current[key]
        write(store, ns, "current", current)


SAVE = re.compile(r"\b(?:always|by default|i usually hire|remember (?:this|that))\b", re.I)


def defaults(
    request: HiringRequest,
    answers: list[QA],
    blocked: bool = False,
    *,
    remember: bool = False,
    refine: bool = False,
    latest_count: int = 1,
    inherited: dict[str, str] | None = None,
) -> tuple[HiringRequest, list[str], list[str], str | None]:
    """Learn separately from the cached parse, so reset takes effect immediately."""
    store, user, _ = context()
    if not store:
        return request, [], [], None
    ns = ("prefs", user)
    saved = read(store, ns, "current")
    text = " ".join([request.raw_text, *(a.answer for a in answers)])
    explicit = _explicit(text, request)
    # Apply one-off constraints to this run only. Never promote a refinement.
    prefs = {**saved, **explicit}
    statements = [a.answer for a in answers[-latest_count:]] if answers else [request.raw_text]
    opted = [s for s in statements for s in re.split(r"[.;!?]", s) if SAVE.search(s)]
    if remember:
        opted = statements
    learned = _explicit(" ".join(opted), request) if opted and not refine else {}
    if learned and {**saved, **learned} != saved:
        write(store, ns, "current", {**saved, **learned})
    inherited = {} if inherited is None else inherited
    updates: dict[str, Any] = {}
    notes = []
    if not request.country_code and not blocked and (code := saved.get("country_code")):
        name = COUNTRY_SEARCH_NAMES[code]
        updates.update(country_code=code, location_scope="country", location=name)
        inherited["country_code"] = name
        notes.append(f"used saved preference: {name}")
    for field in ("work_mode", "seniority"):
        if (
            getattr(request, field) == "any"
            and field in saved
            and field not in explicit
            and not contains(text, f"any {field.replace('_', ' ')}")
        ):
            updates[field] = saved[field]
            inherited[field] = str(saved[field])
            notes.append(f"used saved preference: {saved[field]}")
    if currency := prefs.get("currency"):
        if "currency" not in explicit:
            inherited["currency"] = currency
            notes.append(f"used saved preference: {currency}")
        notes.append(f"Display preference {currency}. Pay stays in its original currency.")
    sources = prefs.get("sources", [])
    if sources and "sources" not in explicit:
        inherited["sources"] = ", ".join(sources)
        notes.append(f"used saved preference: {', '.join(sources)}")
    return request.model_copy(update=updates), notes, sources, currency


def suggest(
    raw: str, answers: list[QA], questions: list[ClarifyQuestion], *, remember: bool = False
) -> list[ClarifyQuestion]:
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
        if (
            (remember or SAVE.search(answer or ""))
            and answer
            and answer not in ("(no answer)", "Whole state")
            and not any(q.about == topic for q in questions)
        ):
            known[k] = answer[:120]
            write(store, ns, "current", known)
        elif k in known:
            questions = [
                q.model_copy(update={"options": list(dict.fromkeys([known[k], *q.options]))})
                if q.about == topic and "Whole state" not in q.options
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
