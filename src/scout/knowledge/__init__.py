"""Small versioned dictionaries. Unrecognised phrases remain for structured intake."""

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent


@cache
def entries(name: str) -> dict[str, Any]:
    """Read once per process, including when installed from a wheel."""
    data: dict[str, Any] = json.loads((ROOT / f"{name}.json").read_text())["entries"]
    return data


def normal(text: str) -> str:
    return " ".join(text.casefold().split())


def contains(text: str, term: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(normal(term))}(?!\w)", normal(text)))


def _matching(items: dict[str, Any], text: str) -> list[str]:
    """Prefer longer names, so 'Chartered Accountant' beats 'Accountant'."""
    return sorted(
        [
            name
            for name, item in items.items()
            if any(contains(text, a) for a in (name, *item["aliases"]))
        ],
        key=len,
        reverse=True,
    )


def matches(book: str, text: str) -> list[str]:
    return _matching(entries(book), text)


@cache
def places() -> dict[str, Any]:
    """Every known country as a country-wide place (countries.json), then the cities and
    regions of locations.json: one index, so a country needs no second entry."""
    found: dict[str, Any] = {
        item["name"]: {
            "country": code,
            "currency": item["currency"],
            "scope": "country",
            "region": None,
            "aliases": item["aliases"],
        }
        for code, item in entries("countries").items()
    }
    found.update(entries("locations"))
    return found


def lookup_place(text: str) -> dict[str, Any] | None:
    """Resolve only one consistent geography. Cambridge alone stays ambiguous."""
    candidates = _matching(places(), text)
    if re.search(r"\b(?:contact|join|help|for|with) us\b", text, re.I):
        candidates = [k for k in candidates if k != "US"]
    places_found = [dict(name=k, **places()[k]) for k in candidates]
    if len({p["country"] for p in places_found}) > 1:
        return None
    for scope in ("city", "region", "country"):
        options = [p for p in places_found if p["scope"] == scope]
        if options:
            return options[0] if len(options) == 1 else None
    return None


def place_scope(location: str, country: str) -> str | None:
    """The knowledge base's scope for a named place in this country ('Texas' -> 'region',
    'Austin, Texas' -> 'city'), or None for a place it doesn't know or places elsewhere."""
    place = lookup_place(location) if location.strip() else None
    if place is None or place["country"] != country:
        return None
    return str(place["scope"])


def variants(role: str) -> list[str]:
    found = matches("titles", role)
    if not found:
        return []
    item = entries("titles")[found[0]]
    return [found[0], *item["related"]]


def hints(text: str) -> dict[str, Any]:
    """Resolve explicit fields before prompting. Never infer a city from a currency."""
    from scout.analysis.hiring_terms import mentions_conversion, names_intern_level

    fields: dict[str, Any] = {}
    glossary = entries("glossary")
    if place := lookup_place(text):
        fields.update(
            location=place["name"],
            country_code=place["country"],
            location_scope=place["scope"],
            currency=place["currency"],
        )
    elif contains(text, "Cambridge"):
        fields.update(country_code=None, location=None, location_scope=None)
    roles = matches("titles", text)
    if roles and all(normal(other) in normal(roles[0]) for other in roles[1:]):
        fields["role"] = roles[0]
    # A bare family followed by a place cannot identify a specialism.
    family = re.split(r",| in ", normal(text))[0]
    if not roles and family in (
        "analyst",
        "engineer",
        "developer",
        "marketing",
        "designer",
        "manager",
    ):
        fields["role"] = None
    if level := re.search(r"\bsde[- ]?([123])\b", text, re.I):
        fields.update(
            role="Software Development Engineer", seniority=glossary[f"SDE-{level[1]}"][0]
        )
    for value in ("senior", "junior", "mid", "lead"):
        if contains(text, value):
            fields["seniority"] = value
    if names_intern_level(text):
        fields["seniority"] = "intern"
    if mentions_conversion(text):
        fields["preferences"] = ["pre-placement offer (PPO)"]
    for term in ("CTC", "LPA"):
        if contains(text, term):
            fields[term] = glossary[term][0]
    if any(contains(text, v) for v in glossary["WFH"]) and not contains(text, "not remote"):
        fields["work_mode"] = "remote"
    return fields
