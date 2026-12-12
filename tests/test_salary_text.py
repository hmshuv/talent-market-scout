"""Tests for reading pay out of quoted posting text (scout.analysis.salary_text)."""

from __future__ import annotations

import pytest

from scout.analysis.salary_text import ParsedSalary, parse_salary_text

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
        ("$45/hour", ParsedSalary(45, 45, "USD", "hourly", False)),
        ("£35k - £40k a year", ParsedSalary(35_000, 40_000, "GBP", "annual", False)),
        ("$90,000 to $110,000 annually", ParsedSalary(90_000, 110_000, "USD", "annual", False)),
    ],
)
def test_reads_indian_us_and_uk_formats(quote: str, expected: ParsedSalary) -> None:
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
