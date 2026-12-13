"""Tests for reading pay out of quoted posting text (scout.analysis.salary_text)."""

from __future__ import annotations

import pytest

from scout.analysis.salary import stated_currency
from scout.analysis.salary_text import DOLLAR, KRONA, ParsedSalary, parse_salary_text

EN_DASH = chr(0x2013)


@pytest.mark.parametrize(
    ("quote", "expected"),
    [
        ("₹8-12 LPA", ParsedSalary(800_000, 1_200_000, "INR", "annual", True)),
        ("8 to 12 lakhs per annum", ParsedSalary(800_000, 1_200_000, None, "annual", True)),
        ("INR 50,000/month", ParsedSalary(50_000, 50_000, "INR", "monthly", False)),
        ("Rs. 6L", ParsedSalary(600_000, 600_000, "INR", None, True)),
        (
            f"₹6,00,000 {EN_DASH} 9,00,000 p.a.",
            ParsedSalary(600_000, 900_000, "INR", "annual", False),
        ),
        ("Rs. 12.5 lacs CTC", ParsedSalary(1_250_000, 1_250_000, "INR", "annual", True)),
        ("1.2 Cr per annum", ParsedSalary(12_000_000, 12_000_000, None, "annual", True)),
        ("₹40k - 60k per month", ParsedSalary(40_000, 60_000, "INR", "monthly", False)),
        ("$45/hour", ParsedSalary(45, 45, DOLLAR, "hourly", False)),
        ("£35k - £40k a year", ParsedSalary(35_000, 40_000, "GBP", "annual", False)),
        ("$90,000 to $110,000 annually", ParsedSalary(90_000, 110_000, DOLLAR, "annual", False)),
        ("USD 85,000 per year", ParsedSalary(85_000, 85_000, "USD", "annual", False)),
        ("SEK 45 000 per month", ParsedSalary(45_000, 45_000, "SEK", "monthly", False)),
        ("45 000 kr per month", ParsedSalary(45_000, 45_000, KRONA, "monthly", False)),
        ("€60,000 per year", ParsedSalary(60_000, 60_000, "EUR", "annual", False)),
        ("AED 15,000 per month", ParsedSalary(15_000, 15_000, "AED", "monthly", False)),
        # Seen live in a Swedish JSearch ad: the code after each number, not before.
        (
            f"900,000 SEK {EN_DASH} 1,560,000 SEK for Level 4",
            ParsedSalary(900_000, 1_560_000, "SEK", None, False),
        ),
        ("60 000 kr - 70 000 kr per month", ParsedSalary(60_000, 70_000, KRONA, "monthly", False)),
        ("350 SEK per hour", ParsedSalary(350, 350, "SEK", "hourly", False)),
    ],
)
def test_reads_indian_us_uk_and_other_formats(quote: str, expected: ParsedSalary) -> None:
    assert parse_salary_text(quote) == expected


def test_experience_years_before_the_pay_are_skipped() -> None:
    """Tricky case: '3-5 years' is a range too, but not pay."""
    parsed = parse_salary_text("3-5 years experience, ₹8-12 LPA")
    assert parsed is not None
    assert (parsed.low, parsed.high) == (800_000, 1_200_000)


@pytest.mark.parametrize(
    "quote", ["2 openings", "Competitive salary", "", "10% bonus", "Salary: best in industry"]
)
def test_text_without_a_pay_amount_gives_nothing(quote: str) -> None:
    assert parse_salary_text(quote) is None


def test_reversed_range_is_rejected() -> None:
    assert parse_salary_text("₹12-8 LPA") is None


@pytest.mark.parametrize(
    ("stated", "run", "expected"),
    [
        (DOLLAR, "CAD", "CAD"),  # a Toronto ad's '$95,000' is Canadian
        (DOLLAR, "SGD", "SGD"),
        (DOLLAR, "USD", "USD"),
        (DOLLAR, "GBP", "USD"),  # '$' in a UK ad is US dollars, excluded as another currency
        (KRONA, "SEK", "SEK"),
        (KRONA, "EUR", KRONA),  # unknown krona: excluded rather than misread
        (None, "SEK", "SEK"),
        ("EUR", "SEK", "EUR"),
    ],
)
def test_a_shared_sign_is_read_as_the_runs_currency_where_its_country_uses_it(
    stated: str | None, run: str, expected: str
) -> None:
    assert stated_currency(stated, run) == expected


def test_a_lowercase_word_is_not_a_currency_code() -> None:
    """'try' is a word; only a code in capitals names a currency (TRY: Turkish lira)."""
    parsed = parse_salary_text("try 50,000 per month")
    assert parsed is not None
    assert parsed.currency is None
