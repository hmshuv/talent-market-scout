"""Money and number formatting for the brief.

Why: Indian clients read pay in lakhs per annum, so INR (and only INR) is shown as
'₹8.5 LPA (₹8,50,000)' with Indian digit grouping. USD, GBP and EUR use their unambiguous
symbols; every other currency its ISO code ('SEK 540,000'), since '$' alone would not say
whether dollars are Canadian or Singaporean. One formatter feeds both the facts given to
the LLM and the Markdown, so the figures match.
"""

from __future__ import annotations

import math
from typing import Literal

Shown = Literal["annual", "monthly"]  # schemas.ShownPeriod; money imports nothing from scout

SYMBOLS = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€"}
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


def short_money(
    amount: float, currency: str | None, period: Shown = "annual", *, per: bool = True
) -> str:
    """'₹14.5 LPA' for INR (how Indian salaries are quoted); '$85,000', '€54,000' or
    'SEK 540,000' otherwise.
    Monthly (intern stipends): the annual amount / 12, as '₹15,000/month' or '$1,250/month';
    per=False drops '/month' where a label already says 'monthly' (a tile)."""
    symbol = SYMBOLS.get(currency or "", f"{currency} " if currency else "")
    if period == "monthly":
        month = amount / 12
        shown = indian_grouping(month) if currency == "INR" else f"{round(month):,}"
        return f"{symbol}{shown}/month" if per else f"{symbol}{shown}"
    if currency == "INR":
        return f"₹{short_number(amount / LAKH)} LPA"
    return f"{symbol}{round(amount):,}"


def format_money(amount: float, currency: str | None, period: Shown = "annual") -> str:
    """short_money, plus the full rupee amount for annual INR: '₹14.5 LPA (₹14,50,000)'."""
    short = short_money(amount, currency, period)
    if currency == "INR" and period == "annual":
        return f"{short} (₹{indian_grouping(amount)})"
    return short


def pay_noun(period: Shown) -> str:
    """What the pay figures are called: 'annual pay', or 'monthly stipend' for interns."""
    return "monthly stipend" if period == "monthly" else "annual pay"


def percent(share: float) -> str:
    return f"{share:.0%}"


def score_text(score: float) -> str:
    """Two decimals, truncated: 0.595 shows as 0.59, so a score never displays on the far
    side of a label cut-off (Hard to fill starts at 0.60)."""
    return f"{math.floor(score * 100) / 100:.2f}"
