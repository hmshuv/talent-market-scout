"""Read salary amounts, period and currency from a short quote of posting text.

Why: the LLM only finds and quotes salary text. Turning "₹8-12 LPA" into 800,000-1,200,000 a
year is arithmetic, which stays in Python (design rule 1). Reading the numbers back from the
verified quote also catches an LLM that quotes real text but reports different figures.
Handles Indian (lakh, LPA, crore, 6,00,000), US and UK formats.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

PayPeriod = Literal["annual", "monthly", "hourly"]

_MULTIPLIERS = {
    "lpa": 100_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "l": 100_000,
    "cr": 10_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "k": 1_000,
    "thousand": 1_000,
}
_INDIAN_UNITS = {"lpa", "lakh", "lakhs", "lac", "lacs", "l", "cr", "crore", "crores"}

_CURRENCY = r"(?:₹|rs\.?|inr|rupees|\$|usd|£|gbp)"
_NUMBER = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_UNIT = r"(lpa|lakhs?|lacs?|crores?|cr|thousand|k|l)?(?![a-z])"
_RANGE_SEPARATOR = "(?:-|" + chr(0x2013) + "|" + chr(0x2014) + "|to)"
"""Hyphen, en dash, em dash or the word "to"."""
_RANGE = re.compile(
    rf"{_NUMBER}\s*{_UNIT}(?:\s*{_RANGE_SEPARATOR}\s*{_CURRENCY}?\s*{_NUMBER}\s*{_UNIT})?",
    re.IGNORECASE,
)
_NOT_PAY = re.compile(r"\s*\+?\s*(?:years?|yrs?|%|openings?|positions?)", re.IGNORECASE)
_CURRENCY_BEFORE = re.compile(rf"{_CURRENCY}\s*$", re.IGNORECASE)

_PERIODS: list[tuple[PayPeriod, re.Pattern[str]]] = [
    ("hourly", re.compile(r"per\s*hour|/\s*h(?:ou)?r\b|\bhourly\b|\ban\s+hour\b", re.I)),
    (
        "monthly",
        re.compile(r"per\s*month|/\s*m(?:on)?th\b|/\s*mo\b|\bmonthly\b|\bp\.?\s*m\.?(?!\w)", re.I),
    ),
    (
        "annual",
        re.compile(
            r"\blpa\b|per\s*annum|\bp\.?\s*a\.?(?!\w)|per\s*year|/\s*y(?:ea)?r\b|"
            r"\bannual(?:ly)?\b|\byearly\b|\ba\s+year\b|\bctc\b",
            re.I,
        ),
    ),
]
_CURRENCIES = [
    ("INR", re.compile(r"₹|\brs\.?|\binr\b|\brupees\b", re.I)),
    ("USD", re.compile(r"\$|\busd\b", re.I)),
    ("GBP", re.compile(r"£|\bgbp\b", re.I)),
]

MIN_UNMARKED_AMOUNT = 1_000
"""A bare number below this with no unit or currency sign ("2 openings") is not pay."""


@dataclass(frozen=True)
class ParsedSalary:
    low: float
    high: float
    currency: str | None
    period: PayPeriod | None
    indian_unit: bool
    """Stated in lakh or crore, which Indian postings use for annual pay."""


def normalise_whitespace(text: str) -> str:
    return " ".join(text.split())


def quote_form(text: str) -> str:
    """Text as a salary quote is compared: whitespace collapsed and currency signs dropped.

    Why the signs: models drop or mangle them when copying. Gemini Flash-Lite returned
    'INR₹ 15,000 /month' as 'INR 15,000 /month' with thin spaces in the first live intern
    run, and 5 real stipends failed the check. The amounts, words and currency codes must
    still match exactly, and the currency is re-read from the quote.
    """
    return normalise_whitespace(
        "".join(" " if unicodedata.category(char) == "Sc" else char for char in text)
    )


def _amount(number: str, unit: str | None) -> float:
    return float(number.replace(",", "")) * _MULTIPLIERS.get((unit or "").lower(), 1)


def _first_pay_range(quote: str) -> tuple[float, float, bool] | None:
    """The first number or range that reads as pay, skipping experience, counts and shares."""
    for match in _RANGE.finditer(quote):
        if _NOT_PAY.match(quote, match.end()):
            continue
        low_number, low_unit, high_number, high_unit = match.groups()
        unit = (low_unit or high_unit or "").lower()
        low = _amount(low_number, low_unit or high_unit)
        high = _amount(high_number, high_unit or low_unit) if high_number else low
        marked = bool(unit) or bool(_CURRENCY_BEFORE.search(quote[: match.start()]))
        if marked or high >= MIN_UNMARKED_AMOUNT:
            return low, high, unit in _INDIAN_UNITS
    return None


def parse_salary_text(quote: str) -> ParsedSalary | None:
    """Amounts in full currency units, plus period and currency when the quote states them."""
    found = _first_pay_range(quote)
    if found is None:
        return None
    low, high, indian_unit = found
    if low <= 0 or high < low:
        return None
    period = next((name for name, pattern in _PERIODS if pattern.search(quote)), None)
    currency = next((code for code, pattern in _CURRENCIES if pattern.search(quote)), None)
    return ParsedSalary(low, high, currency, period, indian_unit)
