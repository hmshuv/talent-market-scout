"""Countries the scout knows: ISO 3166-1 alpha-2 codes read from knowledge/countries.json.

Why one module: a country decides the search's place words, the run's currency, the
example requests and the nearest alternatives when no source covers it. Reading all of
that from the versioned knowledge file keeps code free of per-country tables, and a code
outside the file is refused rather than guessed (schemas.Country validates against it).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from typing import Any

from scout.knowledge import ROOT, contains, entries, normal


@dataclass(frozen=True)
class Region:
    """A name that spans several countries ('Europe', 'Nordics'): never a search place."""

    name: str
    suggest: tuple[str, ...]
    """Country codes to offer first when someone names the region."""


def codes() -> list[str]:
    """Every known country code, in file order (alphabetical)."""
    return list(entries("countries"))


def known(code: str | None) -> bool:
    return code is not None and code in entries("countries")


def _entry(code: str) -> dict[str, Any]:
    entry: dict[str, Any] = entries("countries")[code]
    return entry


def name(code: str) -> str:
    """How a search and the brief name it: 'Sweden', 'UK', 'US'."""
    return str(_entry(code)["name"])


def in_sentence(code: str) -> str:
    """The name inside a sentence: 'Sweden', 'the UK', 'the Netherlands'."""
    return str(_entry(code).get("in_sentence", name(code)))


def currency(code: str) -> str:
    """The ISO 4217 currency job boards in the country post pay in."""
    return str(_entry(code)["currency"])


def example_city(code: str) -> str:
    """A large job market in the country, for example requests ('Data Analyst, Stockholm')."""
    return str(_entry(code)["example_city"])


def aliases(code: str) -> tuple[str, ...]:
    """Every way a request may name the whole country, its own name first."""
    return (name(code), *_entry(code)["aliases"])


def resolve(text: str | None) -> str | None:
    """The code of the country a phrase names exactly ('sverige' -> 'se'), else None."""
    wanted = normal(text or "")
    if not wanted:
        return None
    return next(
        (code for code in codes() if wanted in {normal(a) for a in (code, *aliases(code))}),
        None,
    )


def mentioned(text: str) -> list[str]:
    """Codes of the countries a request names anywhere in its words ('... in sweden')."""
    return [code for code in codes() if any(contains(text, a) for a in aliases(code))]


@cache
def _regions() -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = json.loads(
        (ROOT / "countries.json").read_text(encoding="utf-8")
    )["regions"]
    return data


def region(text: str | None) -> Region | None:
    """The multi-country region a place answer names ('Europe', 'EU', 'Nordics'), if any."""
    for region_name, item in _regions().items():
        if any(contains(text or "", a) for a in (region_name, *item["aliases"])):
            return Region(region_name, tuple(item["suggest"]))
    return None


def _distance_km(a: str, b: str) -> float:
    """Great-circle distance between two countries' rough centroids."""
    (lat1, lon1), (lat2, lon2) = _entry(a)["centroid"], _entry(b)["centroid"]
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def nearest(code: str, among: Iterable[str], limit: int = 3) -> list[str]:
    """The countries in ``among`` closest to ``code``: the honest 'nearest options' when a
    country cannot be searched (Sweden -> Poland, Germany, Netherlands for Adzuna)."""
    others = [c for c in among if c != code and known(c)]
    if not known(code):
        return others[:limit]
    return sorted(others, key=lambda other: _distance_km(code, other))[:limit]
