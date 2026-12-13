"""Pay metrics: one annual figure per posting, one currency, outliers removed, then quartiles.

Why: pay is the most scrutinised figure in a brief, so every step is explicit:
  1. Source, in priority order: Adzuna's structured salary when it is NOT predicted; else a
     salary stated in the description whose quote was verified (verify_extraction). Adzuna's
     predicted salaries are never used; they are counted and listed as excluded.
  2. A posting's pay is the midpoint of its range (or its single figure).
  3. Converted to annual (ANNUAL_FACTOR), in the run's currency; other currencies are excluded.
  4. Outliers: 1.5 x IQR fences when there are at least IQR_MIN_SAMPLE salaries, otherwise
     per-currency sanity bounds (too few points to estimate a spread).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

import numpy as np

from scout.analysis.demand import share
from scout.analysis.salary_text import DOLLAR, KRONA
from scout.knowledge import entries
from scout.schemas import (
    ListedPeriod,
    OutlierMethod,
    PayMetrics,
    Posting,
    PostingExtraction,
    SalarySource,
)

ANNUAL_FACTOR: dict[ListedPeriod, int] = {
    "annual": 1,
    "monthly": 12,
    "weekly": 52,
    "daily": 260,
    "hourly": 2_080,
}
"""To annual: 52 weeks, 260 working days (5 x 52), 2,080 hours (40 x 52)."""
"""Monthly x 12; hourly x 2,080 = 40 hours x 52 weeks, i.e. full-time all year."""
IQR_MIN_SAMPLE = 8
"""Below 8 points the quartiles themselves are unstable, so IQR fences would be noise."""
IQR_FENCE = 1.5
"""Tukey's fences: the standard, explainable outlier rule."""
SANITY_BOUNDS: dict[str, tuple[float, float]] = {
    code: (item["annual_floor"], item["annual_ceiling"])
    for code, item in entries("currencies").items()
}
"""Annual pay outside these is a parsing or data-entry error, not a market signal: a monthly
or hourly rate read as annual, or a typo (INR 1 lakh to 5 crore; USD and GBP from below
minimum wage to executive pay; knowledge/currencies.json sets the rest by hand, rounded)."""
INTERN_FLOORS: dict[str, float] = {
    code: item["intern_floor"] for code, item in entries("currencies").items()
}
"""Lower bounds for intern searches, whose pay is a stipend: Indian boards list stipends
from INR 1,000 a month (12,000 a year), and the full-time floor (INR 1 lakh, about 8,300 a
month) removed real stipends in the first live intern run. USD and GBP: about 250 a month;
other currencies a fifth of their full-time floor."""

ASSUMPTIONS = (
    "Job boards' salary fields are annualised by their stated period; Adzuna's are annual.",
    "A posting's pay is the midpoint of its stated range.",
    "Monthly pay is annualised x 12; hourly pay x 2,080 (40 hours x 52 weeks).",
    "A stated salary with no currency is taken to be in the country's currency.",
)


@dataclass(frozen=True)
class PaySample:
    posting_id: str
    annual: float
    source: SalarySource
    currency: str


class PayResult(NamedTuple):
    metrics: PayMetrics
    warnings: list[str]


def _midpoint(low: float | None, high: float | None) -> float | None:
    values = [value for value in (low, high) if value is not None and value > 0]
    return sum(values) / len(values) if values else None


def stated_currency(stated: str | None, run: str) -> str:
    """The currency of a salary stated in the ad's text. No currency: the run's. A bare '$' or
    'kr' is the run's own currency where its country uses that sign (a Toronto ad's
    '$95,000' is Canadian); elsewhere '$' is US dollars and 'kr' stays unknown, so it is
    excluded as another currency rather than misread."""
    if stated is None:
        return run
    if stated in (DOLLAR, KRONA):
        if entries("currencies").get(run, {}).get("local_sign") == stated:
            return run
        return "USD" if stated == DOLLAR else stated
    return stated


def pay_sample(posting: Posting, extraction: PostingExtraction, currency: str) -> PaySample | None:
    """The posting's annual pay from the best real source, or None if it discloses none."""
    if not posting.salary_is_predicted:  # Adzuna's estimates never count; JSearch has none
        listed = _midpoint(posting.salary_min, posting.salary_max)
        if listed is not None:
            annual = listed * ANNUAL_FACTOR[posting.salary_period]
            return PaySample(posting.id, annual, "listed", posting.salary_currency or currency)
    stated = _midpoint(extraction.stated_salary_min, extraction.stated_salary_max)
    if stated is None or extraction.stated_salary_period is None:
        return None
    annual = stated * ANNUAL_FACTOR[extraction.stated_salary_period]
    unit = stated_currency(extraction.stated_salary_currency, currency)
    return PaySample(posting.id, annual, "stated", unit)


def sanity_bounds(currency: str, intern: bool = False) -> tuple[float, float]:
    low, high = SANITY_BOUNDS.get(currency, (0.0, float("inf")))
    return (INTERN_FLOORS.get(currency, low), high) if intern else (low, high)


def remove_outliers(
    samples: Sequence[PaySample], currency: str, intern: bool = False
) -> tuple[list[PaySample], list[str], OutlierMethod]:
    """(kept, removed ids, method). IQR fences for n >= IQR_MIN_SAMPLE, else sanity bounds
    (with the stipend floor for an intern search)."""
    values = np.array([sample.annual for sample in samples])
    if len(samples) >= IQR_MIN_SAMPLE:
        q1, q3 = np.percentile(values, [25, 75])
        low, high = q1 - IQR_FENCE * (q3 - q1), q3 + IQR_FENCE * (q3 - q1)
        method: OutlierMethod = "iqr"
    else:
        low, high = sanity_bounds(currency, intern)
        method = "sanity_bounds"
    kept = [sample for sample in samples if low <= sample.annual <= high]
    removed = [sample.posting_id for sample in samples if not low <= sample.annual <= high]
    return kept, removed, method


class _Quartiles(TypedDict):
    p25: float | None
    median: float | None
    p75: float | None
    iqr_to_median: float | None
    minimum: float | None
    maximum: float | None
    minimum_ids: list[str]
    maximum_ids: list[str]


def _quartiles(samples: Sequence[PaySample]) -> _Quartiles:
    """Quartiles and the range of the kept salaries, each end with the postings that state it,
    so the pay strip's min and max labels are as traceable as its median."""
    if not samples:
        return _Quartiles(
            p25=None,
            median=None,
            p75=None,
            iqr_to_median=None,
            minimum=None,
            maximum=None,
            minimum_ids=[],
            maximum_ids=[],
        )
    values = [s.annual for s in samples]
    p25, median, p75 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    low, high = min(values), max(values)
    return _Quartiles(
        p25=p25,
        median=median,
        p75=p75,
        iqr_to_median=(p75 - p25) / median if median else None,
        minimum=low,
        maximum=high,
        minimum_ids=[s.posting_id for s in samples if s.annual == low],
        maximum_ids=[s.posting_id for s in samples if s.annual == high],
    )


def pay_metrics(
    postings: Mapping[str, Posting],
    extractions: Mapping[str, PostingExtraction],
    currency: str,
    intern: bool = False,
) -> PayResult:
    """Pay over the relevant postings (the keys of extractions), in one annual currency;
    ``intern`` lowers the sanity floor to stipend levels."""
    relevant = [pid for pid in extractions if pid in postings]
    disclosed = [
        sample
        for pid in relevant
        if (sample := pay_sample(postings[pid], extractions[pid], currency)) is not None
    ]
    mismatch = [s.posting_id for s in disclosed if s.currency != currency]
    same_currency = [s for s in disclosed if s.currency == currency]
    kept: list[PaySample] = []
    outliers: list[str] = []
    method: OutlierMethod | None = None
    if same_currency:
        kept, outliers, method = remove_outliers(same_currency, currency, intern)
    metrics = PayMetrics(
        currency=currency,
        period="monthly" if intern else "annual",
        sample_size=len(kept),
        evidence_ids=[s.posting_id for s in kept],
        disclosed_count=len(disclosed),
        disclosed_ids=[s.posting_id for s in disclosed],
        disclosure_rate=share(len(disclosed), len(relevant)),
        source_split=dict(Counter(s.source for s in kept)),
        predicted_excluded_ids=[pid for pid in relevant if _is_predicted(postings[pid])],
        currency_mismatch_ids=mismatch,
        outlier_ids=outliers,
        outlier_method=method,
        **_quartiles(kept),
    )
    return PayResult(metrics, _warnings(metrics, currency))


def _is_predicted(posting: Posting) -> bool:
    has_figure = posting.salary_min is not None or posting.salary_max is not None
    return posting.salary_is_predicted and has_figure


def _warnings(metrics: PayMetrics, currency: str) -> list[str]:
    warnings = []
    if metrics.currency_mismatch_ids:
        ids = ", ".join(metrics.currency_mismatch_ids)
        warnings.append(f"Excluded salaries not in {currency} from pay figures (postings {ids}).")
    if metrics.outlier_ids:
        rule = "1.5 x IQR fences" if metrics.outlier_method == "iqr" else "sanity bounds"
        ids = ", ".join(metrics.outlier_ids)
        warnings.append(f"Removed outlier salaries by {rule} (postings {ids}).")
    return warnings
