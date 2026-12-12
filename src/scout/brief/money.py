"""Money and number formatting for the brief.

Why: Indian clients read pay in lakhs per annum, so INR is shown as '₹8.5 LPA (₹8,50,000)'
with Indian digit grouping; USD and GBP use their symbol and thousands separators. One
formatter feeds both the facts given to the LLM and the Markdown, so the figures match.
"""

from __future__ import annotations

import math

SYMBOLS = {"INR": "₹", "USD": "$", "GBP": "£"}
LAKH = 100_000


def indian_grouping(amount: float) -> str:
    """12,50,000 style: the last three digits, then groups of two."""
    digits = str(round(amount))
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *groups, tail] if head else [*groups, tail])


def short_number(value: float) -> str:
    """One decimal place, without a trailing '.0': 14.5, 12, 9.4."""
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def short_money(amount: float, currency: str | None) -> str:
    """'₹14.5 LPA' for INR (how Indian salaries are quoted); '$85,000' or '£45,000' otherwise."""
    if currency == "INR":
        return f"₹{short_number(amount / LAKH)} LPA"
    symbol = SYMBOLS.get(currency or "", f"{currency} " if currency else "")
    return f"{symbol}{round(amount):,}"


def format_money(amount: float, currency: str | None) -> str:
    """short_money, plus the full rupee amount for INR: '₹14.5 LPA (₹14,50,000)'."""
    short = short_money(amount, currency)
    return f"{short} (₹{indian_grouping(amount)})" if currency == "INR" else short


def percent(share: float) -> str:
    return f"{share:.0%}"


def score_text(score: float) -> str:
    """Two decimals, truncated: 0.595 shows as 0.59, so a score never displays on the far
    side of a label cut-off (Hard to fill starts at 0.60)."""
    return f"{math.floor(score * 100) / 100:.2f}"
