"""Pydantic models for every structured object in the agent.

Split into three groups:
  1. Inputs & planning   - what the user asked for and how we search
  2. Data & extraction    - postings from Adzuna and what the LLM extracts from them
  3. The market brief     - the final structured output (JSON + Markdown)

Design rule: the LLM fills *Draft* models (prose only). Python fills every number and
assigns confidence, then assembles the final MarketBrief.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from scout import countries
from scout.analysis.hiring_terms import names_intern_level
from scout.analysis.salary_text import PayPeriod, parse_salary_text, quote_form
from scout.analysis.skills import grounded_skills
from scout.config import SourceName

# ---------------------------------------------------------------------------
# Shared literals and limits
# ---------------------------------------------------------------------------
Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
ShownPeriod = Literal["annual", "monthly"]
"""How pay figures are shown. Values are always stored annual; an intern search shows them per
month, because stipends are quoted monthly and '₹1.8 LPA' reads as a salary, not a stipend."""
OutlookLean = Literal["favourable", "hard to fill"]
"""Which way a Low-confidence Competitive label leans (analysis/scoring.py)."""
Dimension = Literal["demand", "compensation", "skills"]
WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "any"]
SearchScope = Literal["city", "region", "country"]
"""How wide a search is: one city, a state or region, or the whole country."""
LocationScope = Literal["city", "region", "country", "remote"]
"""What intake may read from a request. 'remote' (no place narrower than a country) is
normalised by code to a country-wide search with work_mode='remote', so search has one path."""
QuestionTopic = Literal["role", "location"]
"""What a clarifying question asks about; code drops location questions once a country is
known, so the topic must be explicit rather than guessed from the wording."""


def _known_country(code: str) -> str:
    """A lowercase ISO 3166-1 alpha-2 code present in knowledge/countries.json."""
    code = code.strip().casefold()
    if not countries.known(code):
        raise ValueError(f"'{code}' is not a country code the scout knows (ISO 3166-1 alpha-2)")
    return code


Country = Annotated[str, AfterValidator(_known_country)]
"""Any country in the knowledge base. Which sources can search it is decided separately
(sources/countries.py), so adding a source never changes this type."""
COUNTRY_SEARCH_NAMES: dict[str, str] = {code: countries.name(code) for code in countries.codes()}
"""Each country's name as a search location ('India', 'UK', 'Sweden'): Adzuna's own
top-level names for its countries, so a whole-country search matches its geocoder, and the
name a country-wide brief is labelled with."""

MAX_CLARIFY_QUESTIONS = 3
"""More than 3 questions per round reads as an interrogation; users answer fewer well."""

MAX_TITLE_VARIANTS = 3
"""Each variant costs 1-2 Adzuna calls; 3 variants x 2 pages fits the 6-call per-run cap."""

# A sentence ends at '.', '!' or '?' followed by whitespace or the end of the text, so
# figures such as "8.5 LPA" or "₹12.5L" never end a sentence.
_SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")
# Abbreviations that sit mid-sentence and are followed by a space ("e.g. SQL",
# "approx. 40 postings"). Their dots are removed before counting so they are not
# mistaken for sentence ends. "etc." is deliberately absent: it usually ends a sentence.
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|approx|vs|incl|avg|est)\.(?=\s)", re.IGNORECASE)


def count_sentences(text: str) -> int:
    """Count sentences in prose that may contain decimals, currency figures and abbreviations."""
    masked = _ABBREVIATION.sub(lambda m: m.group(0).replace(".", ""), text)
    return sum(1 for part in _SENTENCE_END.split(masked) if part.strip())


# ---------------------------------------------------------------------------
# 1. Inputs & planning
# ---------------------------------------------------------------------------
class HiringRequest(BaseModel):
    """The user's request after parsing. Optional fields stay None until known.

    A city is never required: a state or region, or a whole country, is a searchable request.
    """

    raw_text: str = Field(description="Exactly what the user typed.")
    role: str | None = Field(None, description="Normalised job title, e.g. 'Data Analyst'.")
    location: str | None = Field(
        None,
        description="The place to search: a city ('Bangalore'), a state or region ('Texas'), "
        "or the country itself ('India') for a country-wide search.",
    )
    location_scope: LocationScope | None = Field(
        None, description="city, region, country, or remote (anywhere in the country)."
    )
    country_code: str | None = Field(
        None,
        description="ISO 3166-1 alpha-2 code, lowercase, of the country the place is in "
        "('se' for Stockholm); null when no single country is certain.",
    )
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: str | None = Field(None, description="ISO code, e.g. INR. Defaults from country.")
    preferences: list[str] = Field(
        default_factory=list,
        description="Wishes that are not search terms, e.g. 'pre-placement offer (PPO)'. "
        "Recorded and reported on; never searched for.",
    )

    @field_validator("country_code", mode="before")
    @classmethod
    def _known_or_none(cls, value: object) -> object:
        """An unknown code is read as 'country not known yet', never an error: the model's
        parse must not fail on 'is' (Iceland), and intake explains from the place's name."""
        if isinstance(value, str):
            code = value.strip().casefold()
            return code if countries.known(code) else None
        return value


class ClarifyQuestion(BaseModel):
    """One question for the user, tagged with what it asks about."""

    about: QuestionTopic = Field(description="role or location.")
    text: str = Field(description="The question stem only, without listing choices.")
    options: list[str] = Field(
        default_factory=list, description="All suggested answers, one per chip."
    )


class QA(BaseModel):
    """One clarifying question and the user's answer."""

    question: str
    answer: str
    about: QuestionTopic | None = Field(
        None, description="What the question asked about; None for a combined reply."
    )


class ClarityAssessment(BaseModel):
    """LLM verdict on whether the request is specific enough to search."""

    is_clear: bool = Field(description="True only if the role AND the country are known.")
    ambiguities: list[str] = Field(
        default_factory=list,
        description="What is unclear, e.g. 'Engineer could be software, civil or mechanical'.",
    )
    questions: list[ClarifyQuestion] = Field(
        default_factory=list,
        description="1-3 targeted questions, each answerable in a few words. Empty if is_clear.",
    )
    parsed: HiringRequest = Field(description="Best parse of the request so far.")

    @model_validator(mode="after")
    def questions_iff_unclear(self) -> ClarityAssessment:
        """Questions exist exactly when the request is unclear.

        Harmless over-generation is repaired rather than rejected: stray questions on a clear
        request are dropped, blank questions are removed and extra questions are trimmed to
        the first MAX_CLARIFY_QUESTIONS. Repairing is free; failing validation costs an LLM
        retry for output whose intent was already usable. Only an unclear request with no
        usable question fails, because there is nothing to ask the user.
        """
        if self.is_clear:
            self.questions = []
            return self
        questions = [
            q.model_copy(update={"text": q.text.strip()}) for q in self.questions if q.text.strip()
        ]
        if not questions:
            raise ValueError("Unclear request must come with at least one question.")
        self.questions = questions[:MAX_CLARIFY_QUESTIONS]
        return self


StopReason = Literal[
    "still_unclear",
    "not_understood",
    "models_unavailable",
    "no_postings",
    "not_recorded",
    "analysis_failed",
]


class FetchedAd(BaseModel):
    """A fetched posting as a user can check it: what, who, where, and the link to the ad.

    Why: when analysis fails, the ads were still found; listing them with their links is
    honest about what the search did and still useful, without any computed figure.
    """

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    url: str | None = None
    publisher: str | None = None

    @classmethod
    def of(cls, posting: Posting) -> FetchedAd:
        return cls.model_validate(posting.model_dump(include=set(cls.model_fields)))


class AnalysisFailure(BaseModel):
    """One analysis batch that left postings unanalysed, and whether capacity was the cause.

    Why the attempt number: retries append to the same list, and the pause explains only the
    latest attempt.
    """

    attempt: int = Field(ge=0)
    capacity: bool = Field(description="A quota, rate limit, overload or stall, not bad output.")


class StopNotice(BaseModel):
    """The run's final message when no search can be made. Built by code, never by the LLM.

    Why: a run that ends without a brief must still tell the user what it understood, what it
    still needs and how to ask, instead of ending silently.
    """

    reason: StopReason = Field(
        description="still_unclear: questions ran out; not_understood: every model replied "
        "but none could read the request; models_unavailable: no model answered at all "
        "(quota, rate limit, stall), so the request was never read; "
        "no_postings: the search ran but no source returned a posting; not_recorded: replay "
        "mode had no recording of the search, so no API call was made; analysis_failed: ads "
        "were found but the models could not analyse most of them, and the user stopped."
    )
    message: str = Field(description="One-sentence summary of why no search was run.")
    understood: list[str] = Field(default_factory=list, description="e.g. 'Role: Data Analyst'.")
    answers: list[QA] = Field(
        default_factory=list, description="Every question asked, with the answer given."
    )
    missing: list[str] = Field(min_length=1, description="What a search still needs.")
    example_requests: list[str] = Field(
        min_length=0,
        max_length=2,
        description="Requests that would work as typed: two, or in replay mode the recorded "
        "searches only (empty if no recordings exist).",
    )
    ads: list[FetchedAd] = Field(
        default_factory=list, description="analysis_failed only: the ads found, with links."
    )


class SearchPlan(BaseModel):
    """How we will query the job sources. Shown to the user for approval before fetching."""

    title_variants: list[str] = Field(
        min_length=1,
        description=(
            "1-3 search phrases, most specific first, e.g. ['data analyst', 'business analyst']."
        ),
    )
    location: str = Field(description="City, state or region, or the country's name.")
    location_scope: SearchScope = Field(
        "city", description="country: the whole country (Adzuna gets no 'where')."
    )
    remote: bool = Field(
        False,
        description="Remote jobs only: JSearch's work_from_home filter, 'remote' in Adzuna's "
        "keywords.",
    )
    country_code: Country
    max_days_old: int = Field(30, ge=1, le=180, description="Only postings newer than this.")
    target_postings: int = Field(100, ge=10, le=500)
    rationale: str = Field(description="One sentence on why these variants.")

    @model_validator(mode="after")
    def distinct_variants_within_cap(self) -> SearchPlan:
        """Every variant spends API quota, so blanks and case-insensitive duplicates are
        dropped and the list is trimmed to MAX_TITLE_VARIANTS, most specific first. As with
        clarifying questions, repairing over-generation is cheaper than an LLM retry."""
        distinct: dict[str, str] = {}
        for variant in (v.strip() for v in self.title_variants):
            if variant:
                distinct.setdefault(variant.casefold(), variant)
        if not distinct:
            raise ValueError("title_variants must contain at least one non-blank phrase.")
        self.title_variants = list(distinct.values())[:MAX_TITLE_VARIANTS]
        return self

    @model_validator(mode="after")
    def country_wide_location_is_the_country(self) -> SearchPlan:
        """A country-wide plan searches the country by name on every source (JSearch's
        '<title> in India'), whatever an edit left in location."""
        if self.location_scope == "country":
            self.location = COUNTRY_SEARCH_NAMES[self.country_code]
        return self

    @property
    def place(self) -> str:
        """Where the search looks, as the brief names it: 'Bangalore', 'Texas (remote)',
        'India (country-wide, remote)'."""
        qualifiers = ["country-wide"] if self.location_scope == "country" else []
        qualifiers += ["remote"] if self.remote else []
        return f"{self.location} ({', '.join(qualifiers)})" if qualifiers else self.location


# ---------------------------------------------------------------------------
# 2. Data & extraction
# ---------------------------------------------------------------------------
ListedPeriod = Literal["annual", "monthly", "weekly", "daily", "hourly"]
"""The period of a job board's own salary fields (JSearch states it; Adzuna's are annual)."""


class Posting(BaseModel):
    """One job posting, normalised from any source's raw payload."""

    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    highlights: list[str] = Field(
        default_factory=list,
        description="JSearch's qualifications and responsibilities bullets; read like text.",
    )
    full_text: bool = Field(
        default=False,
        description="True when description is the whole ad (JSearch); False for a snippet "
        "(Adzuna), which names fewer skills than the ad does.",
    )
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period: ListedPeriod = "annual"
    salary_currency: str | None = Field(None, description="None: the run country's currency.")
    salary_is_predicted: bool = Field(
        False, description="Adzuna's own estimate: never used for pay figures."
    )
    contract_time: str | None = None  # full_time / part_time
    url: str | None = None
    source: SourceName = "adzuna"
    publisher: str | None = Field(None, description="The site that carried the ad, e.g. LinkedIn.")
    matched_query: str = Field("", description="Which title variant found it (for run notes).")

    @property
    def text(self) -> str:
        """Everything a skill or a salary quote may be checked against."""
        return "\n".join([self.description, *self.highlights])


class PostingExtraction(BaseModel):
    """What the LLM pulls out of ONE posting. No arithmetic here."""

    posting_id: str
    is_relevant: bool = Field(description="False if the posting is clearly a different role.")
    skills: list[str] = Field(
        default_factory=list,
        description="Every tool, system, framework, method and technical concept named in the "
        "title or description, as written. Never inferred.",
    )
    pay_period_hint: PayPeriod | None = Field(
        None, description="If text states pay is hourly/monthly/annual. None if not stated."
    )
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    stated_salary_min: float | None = Field(
        None, ge=0, description="Lowest pay stated in the text. Null if no pay is stated."
    )
    stated_salary_max: float | None = Field(
        None, ge=0, description="Highest pay stated in the text (same as min if one figure)."
    )
    stated_salary_currency: str | None = Field(
        None, description="ISO 4217 code, e.g. INR, USD, SEK; '$' or 'kr' for a bare sign."
    )
    stated_salary_period: PayPeriod | None = Field(None, description="Period the pay is per.")
    salary_quote: str | None = Field(
        None,
        description="The salary text copied exactly, character for character, from the "
        "description, e.g. '₹8-12 LPA'. Null if the description states no pay.",
    )

    @property
    def has_stated_salary(self) -> bool:
        fields = (self.stated_salary_min, self.stated_salary_max, self.salary_quote)
        return any(value is not None for value in fields)

    @model_validator(mode="after")
    def grounded_in_posting(self, info: ValidationInfo) -> PostingExtraction:
        """Keep only what the posting's own text supports: stated salary and skills; and an
        intern word in the title fixes the level (analysis/hiring_terms.py).

        Runs when the caller passes the postings as validation context (the LLM output parser
        cannot; see verify_extraction). Anything unsupported is dropped and recorded, and the
        rest of the extraction stands. An id the batch did not contain has no text, so
        everything extracted for it is dropped.
        """
        context = info.context or {}
        postings: dict[str, Posting] | None = context.get(POSTINGS_CONTEXT)
        if postings is None:
            return self
        posting = postings.get(self.posting_id)
        self._verify_stated_salary(posting.text if posting else "", context)
        if posting is not None and names_intern_level(posting.title):
            self.seniority = "intern"  # 'Data Analyst Intern' is intern-level, whatever was read
        text = f"{posting.title}\n{posting.text}" if posting else ""
        self.skills, dropped = grounded_skills(self.skills, text)
        context.setdefault(DROPPED_SKILLS_CONTEXT, []).extend(
            DroppedSkill(posting_id=self.posting_id, skill=skill) for skill in dropped
        )
        return self

    def _verify_stated_salary(self, description: str, context: dict[str, Any]) -> None:
        """A stated salary counts only if its quote is really in the description.

        Amounts, period and currency are re-read from the quote in Python, so the LLM's own
        figures are never used (design rule 1). A failing salary is dropped with a warning.
        """
        if not self.has_stated_salary:
            return
        reason = self._adopt_quoted_salary(description)
        if reason is not None:
            self._clear_stated_salary()
            warning = f"Dropped stated salary for posting {self.posting_id}: {reason}."
            context.setdefault(WARNINGS_CONTEXT, []).append(warning)

    def _adopt_quoted_salary(self, description: str) -> str | None:
        """Verify the quote and replace the figures with ones parsed from it; or say why not."""
        quote = (self.salary_quote or "").strip()
        if not quote:
            return "no quote of the posting text was given"
        if quote_form(quote) not in quote_form(description):
            return f"the quote {quote!r} is not in the posting text"
        parsed = parse_salary_text(quote)
        if parsed is None:
            return f"no pay amount could be read from {quote!r}"
        # Lakh and crore figures without a stated period are annual CTC by Indian convention.
        period = parsed.period or self.stated_salary_period
        if period is None and parsed.indian_unit:
            period = "annual"
        if period is None:
            return f"the quote {quote!r} states no pay period"
        self.stated_salary_min, self.stated_salary_max = parsed.low, parsed.high
        self.stated_salary_currency = parsed.currency or self.stated_salary_currency
        self.stated_salary_period = period
        return None

    def _clear_stated_salary(self) -> None:
        self.stated_salary_min = self.stated_salary_max = None
        self.stated_salary_currency = self.stated_salary_period = self.salary_quote = None


POSTINGS_CONTEXT = "postings"
"""Validation-context key: posting id -> Posting, the text extractions are checked against."""
WARNINGS_CONTEXT = "warnings"
"""Validation-context key: list that collects one warning per dropped salary."""
DROPPED_SKILLS_CONTEXT = "dropped_skills"
"""Validation-context key: list that collects every skill not found in its posting's text."""


class DroppedSkill(BaseModel):
    """A skill the LLM extracted that the posting text does not contain.

    Kept as data, not as a warning per posting: merge reports one count per run.
    """

    posting_id: str
    skill: str


class BatchExtraction(BaseModel):
    """LLM output for one batch of postings (structured output target)."""

    items: list[PostingExtraction]


class VerifiedExtraction(NamedTuple):
    """An extraction after checking against its postings, with what was dropped and why."""

    batch: BatchExtraction
    warnings: list[str]
    dropped_skills: list[DroppedSkill]


def verify_extraction(
    batch: BatchExtraction, postings: Mapping[str, Posting]
) -> VerifiedExtraction:
    """Re-validate an LLM extraction against the postings it was made from, in one pass.

    Unverifiable stated salaries are dropped with one warning each; skills not named in the
    posting's title or description are dropped and returned for a per-run count. Every
    BatchExtraction stored in graph state must have passed through here.
    """
    warnings: list[str] = []
    dropped: list[DroppedSkill] = []
    context = {
        POSTINGS_CONTEXT: dict(postings),
        WARNINGS_CONTEXT: warnings,
        DROPPED_SKILLS_CONTEXT: dropped,
    }
    verified = BatchExtraction.model_validate(batch.model_dump(), context=context)
    return VerifiedExtraction(verified, warnings, dropped)


# ---------------------------------------------------------------------------
# 3. The market brief
# ---------------------------------------------------------------------------
EvidenceSource = Literal["postings", "api_count"]


class Insight(BaseModel):
    """A single finding. Confidence and counts are set by code, not the LLM."""

    dimension: Dimension
    statement: str = Field(description="One specific sentence containing the supporting number.")
    confidence: Confidence
    confidence_reason: str = Field(
        description="Why this confidence, e.g. '42 postings, tight IQR'."
    )
    posting_count: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)
    source: EvidenceSource = Field(
        "postings",
        description="postings: the figure is computed from evidence_ids. api_count: the figure "
        "is Adzuna's own total (market_total) for `query`; evidence_ids is the analysed sample.",
    )
    market_total: int | None = Field(None, ge=0, description="Adzuna's reported count.")
    query: str | None = Field(None, description="The search the reported count belongs to.")

    @model_validator(mode="after")
    def api_counts_cite_their_query(self) -> Insight:
        """A total no posting id can back is allowed only as a cited API count."""
        is_api = self.source == "api_count"
        if is_api != (self.market_total is not None) or (is_api and not self.query):
            raise ValueError(
                "market_total and query are required for source='api_count' and only for it."
            )
        return self

    @model_validator(mode="after")
    def count_matches_evidence(self) -> Insight:
        """Every counted posting is a distinct, citable posting id.

        Only a zero count may have empty evidence. Duplicate ids are rejected because they
        would let a count overstate how many distinct postings back the claim.
        """
        if self.posting_count != len(self.evidence_ids):
            raise ValueError(
                f"posting_count must equal len(evidence_ids): got {self.posting_count} "
                f"and {len(self.evidence_ids)} ids. Only a zero count may have empty evidence."
            )
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("evidence_ids must not contain duplicates.")
        return self


class SalaryBand(BaseModel):
    currency: str
    period: ShownPeriod = "annual"
    p25: float
    median: float
    p75: float
    sample_size: int = Field(ge=0, description="Postings with a real (non-predicted) salary.")
    disclosure_rate: float = Field(
        ge=0, le=1, description="Share of analysed postings disclosing pay."
    )
    confidence: Confidence = "Low"
    confidence_reason: str = Field("", description="e.g. 'directional: based on 7 of 50 postings'.")

    @model_validator(mode="after")
    def ordered(self) -> SalaryBand:
        if not (self.p25 <= self.median <= self.p75):
            raise ValueError("Expected p25 <= median <= p75.")
        return self


class AdTip(BaseModel):
    """Advice for the client's job ad, triggered by a fixed rule in code and citing its figure.

    Why: Joveo optimises job ads, so the brief ends in actions. The rule (scout.brief.ad_tips)
    decides that a tip applies and which postings back it; the model may only reword it.
    """

    key: str = Field(description="The rule that produced it, e.g. 'tip.show_salary'.")
    text: str
    posting_count: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def count_matches_evidence(self) -> AdTip:
        if self.posting_count != len(set(self.evidence_ids)):
            raise ValueError("posting_count must equal the number of distinct evidence_ids.")
        return self


class Finding(BaseModel):
    """A recruiter-facing sentence built by code from the metrics, with the postings behind
    it. Why: the bottom line and the channel line are read first and forwarded most, so
    they are templates over computed figures, never model wording."""

    key: str = Field(description="What it answers, e.g. 'bottom.offer' or 'channels'.")
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


class SkillTiers(BaseModel):
    """Skills by how many skill-listing postings ask for them (scout.brief.recruiter).

    Why: 'lead with SQL, Python, Power BI' hides that SQL is in 71% of ads and Power BI in
    47%; an ad lists the first as requirements and the rest as nice-to-haves.
    """

    must_have: list[Counted] = Field(default_factory=list, description=">= 50% of the base.")
    common: list[Counted] = Field(default_factory=list, description="20% to under 50%.")
    differentiators: list[Counted] = Field(
        default_factory=list, description="Under 20%: the three most asked for."
    )
    base: int = Field(ge=0, description="Postings that list skills: every share's base.")
    caveat: str | None = Field(None, description="Set when skills are a thin, rough figure.")


class Recommendations(BaseModel):
    skill_categories: dict[str, str] = Field(
        default_factory=dict, description="Curated categories of the selected lead skills."
    )
    suggested_title: str = Field(description="With the client's level, if the request gave one.")
    title_note: str = Field(
        "", description="Set when the level tip fired but the request named no level."
    )
    salary_band: SalaryBand | None = Field(
        None, description="None when too few real salaries; run notes explain why."
    )
    lead_skills: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="At most 5, each in >= 15% of skill-listing postings; empty when none is.",
    )
    lead_skills_confidence: Confidence | None = None
    lead_skills_reason: str = ""
    ad_tips: list[AdTip] = Field(default_factory=list)
    skill_tiers: SkillTiers | None = Field(None, description="None while skills are a gap.")
    channels: Finding | None = Field(
        None, description="Where competitors advertise; None while the mix is a data gap."
    )


OUTLOOK_CAVEAT = "We can see how many companies are hiring, not how many people are looking."
"""Fixed text for every brief: the score has no supply-side signal, and the reader must know."""


class HiringOutlook(BaseModel):
    label: OutlookLabel | None = Field(description="None when no signal had enough data.")
    lean: OutlookLean | None = Field(
        None, description="Set at Low confidence, where the label is held at Competitive."
    )
    reason: str = Field(description="One line, citing the signal that drove the label.")
    score: float | None = Field(
        None, ge=0, le=1, description="Code-computed difficulty score (0 easy, 1 hard)."
    )
    confidence: Confidence = "Low"
    confidence_reason: str = ""
    caveat: str = OUTLOOK_CAVEAT
    implication: str = Field(
        "", description="What the label means for the recruiter: fixed text per label and lean."
    )


class TechnicalNotes(BaseModel):
    """How the run was served: for a reviewer, folded away below the client's run notes."""

    notes: list[str] = Field(
        default_factory=list, description="Replay fixtures, model failovers, cache and checks."
    )
    queries_run: list[str] = Field(default_factory=list, description="Tool calls and API pages.")
    models_used: list[str] = Field(default_factory=list)
    models_out_of_quota: list[str] = Field(
        default_factory=list, description="Models skipped until their quota resets."
    )
    extraction_cache_hits: int = Field(
        0, ge=0, description="Postings whose extraction came from the cache (no LLM call)."
    )


class RunNotes(BaseModel):
    """What a client needs to trust the brief; the technical record sits in ``technical``."""

    display_currency: str | None = Field(
        None, description="Preferred ISO display, no currency conversion."
    )
    questions_asked: list[QA] = Field(default_factory=list)
    plan_edits: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_relevant_by_title: int = 0
    postings_analysed: int = Field(0, description="Postings the model judged to be this role.")
    market_total: int | None = Field(None, description="Adzuna's own count for the main title.")
    data_gaps: list[str] = Field(
        default_factory=list, description="Metrics left out because too few postings had data."
    )
    broaden_attempts: int = 0
    source_split: dict[str, int] = Field(
        default_factory=dict,
        description="Postings kept per source label after removing duplicates, largest first.",
    )
    duplicates_removed: int = Field(0, description="Cross-source duplicates dropped.")
    publishers: dict[str, int] = Field(
        default_factory=dict, description="Postings per site that carried the ad, largest first."
    )
    searches: list[str] = Field(default_factory=list, description="In plain words.")
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list, description="Caveats for the client.")
    technical: TechnicalNotes = Field(default_factory=TechnicalNotes)


class MarketBrief(BaseModel):
    """The final deliverable."""

    role: str
    location: str
    generated_at: datetime
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    bottom_line: list[Finding] = Field(
        default_factory=list,
        description="Three lines by code: what to offer, how hard, what to lead the ad with.",
    )

    @field_validator("summary")
    @classmethod
    def two_or_three_sentences(cls, v: str) -> str:
        """A client skims the summary: 2-3 sentences is enough to orient, short enough to read."""
        n = count_sentences(v)
        if not 2 <= n <= 3:
            raise ValueError(f"Summary should be 2-3 sentences, got {n}.")
        return v.strip()


# ---------------------------------------------------------------------------
# LLM-facing drafts (prose only; code fills the rest)
# ---------------------------------------------------------------------------
class InsightDraft(BaseModel):
    """LLM writes the sentence and names which computed metrics it rests on."""

    dimension: Dimension
    statement: str
    metric_keys: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Keys from METRICS this sentence uses, all from one group, e.g. "
        "['salary.median', 'salary.range'].",
    )


class AdTipDraft(BaseModel):
    """The model's wording of one tip from AD TIPS; it cannot add tips."""

    tip_key: str
    text: str


class BriefDraft(BaseModel):
    """Structured-output target for the write_brief LLM call."""

    summary: str = Field(description="2-3 sentences for a hiring client.")
    insights: list[InsightDraft] = Field(min_length=3, max_length=8)
    suggested_title: str = Field(description="A title from the allowed list.")
    lead_skills: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="From LEAD SKILLS only; code rejects more than 5 with a retry message.",
    )
    outlook_reason: str = Field(description="One line explaining the given outlook label.")
    ad_tips: list[AdTipDraft] = Field(
        default_factory=list, description="Every tip from AD TIPS, reworded; no new ones."
    )


# ---------------------------------------------------------------------------
# 4. Computed metrics (Python only; the brief's single source of numbers)
# ---------------------------------------------------------------------------
class Counted(BaseModel):
    """A labelled count of postings with the ids behind it, e.g. an employer or a skill."""

    label: str
    count: int = Field(ge=0)
    share: float = Field(ge=0, le=1, description="count / the metric's base, stated with it.")
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def count_is_evidence(self) -> Counted:
        """Same rule as Insight: a count is exactly the distinct postings that back it."""
        if self.count != len(self.evidence_ids) or len(set(self.evidence_ids)) != self.count:
            raise ValueError(f"{self.label}: count must equal the number of distinct ids.")
        return self


class DemandMetrics(BaseModel):
    relevant_count: int = Field(ge=0, description="Postings the LLM judged to be this role.")
    evidence_ids: list[str] = Field(default_factory=list)
    as_of: datetime | None = Field(None, description="Newest posting date; ages count from it.")
    dated_count: int = Field(0, ge=0, description="Postings with a creation date (age base).")
    posted_within: list[Counted] = Field(
        default_factory=list, description="Cumulative: last 7, 14 and 30 days, share of dated."
    )
    median_age_days: float | None = None
    unique_employers: int = Field(0, ge=0)
    unknown_employer_count: int = Field(0, ge=0)
    top_employers: list[Counted] = Field(default_factory=list, description="Up to 5.")
    top5_employer_share: float = Field(0, ge=0, le=1, description="Of relevant postings.")
    seniority_mix: list[Counted] = Field(default_factory=list)
    work_mode_mix: list[Counted] = Field(default_factory=list)
    market_size: int | None = Field(
        None, description="Adzuna's own count of matching ads for the main title (not sampled)."
    )
    market_query: str | None = Field(None, description="The search market_size belongs to.")
    dominant_seniority: Counted | None = Field(
        None,
        description="A level held by >= 60% of postings that state one; share is of those "
        "postings. Explains a pay median pulled by, e.g., senior roles.",
    )


SalarySource = Literal["listed", "stated"]
"""listed: the job board's salary fields; stated: a figure quoted in the ad's text."""
OutlierMethod = Literal["iqr", "sanity_bounds"]


class PayMetrics(BaseModel):
    currency: str | None
    period: ShownPeriod = Field(
        "annual", description="'monthly' for intern searches; the values below stay annual."
    )
    sample_size: int = Field(0, ge=0, description="Salaries used after exclusions.")
    evidence_ids: list[str] = Field(default_factory=list)
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    iqr_to_median: float | None = Field(None, description="Spread: (p75 - p25) / median.")
    minimum: float | None = Field(None, description="Lowest kept salary: the pay strip's left end.")
    maximum: float | None = Field(None, description="Highest kept salary: the strip's right end.")
    minimum_ids: list[str] = Field(default_factory=list, description="Postings at the minimum.")
    maximum_ids: list[str] = Field(default_factory=list, description="Postings at the maximum.")
    disclosed_count: int = Field(0, ge=0, description="Relevant postings with real pay.")
    disclosed_ids: list[str] = Field(
        default_factory=list, description="Those postings: the evidence for the disclosure rate."
    )
    disclosure_rate: float = Field(0, ge=0, le=1, description="disclosed / relevant postings.")
    source_split: dict[SalarySource, int] = Field(default_factory=dict)
    predicted_excluded_ids: list[str] = Field(
        default_factory=list, description="Adzuna estimates, never used in pay figures."
    )
    currency_mismatch_ids: list[str] = Field(default_factory=list)
    outlier_ids: list[str] = Field(default_factory=list)
    outlier_method: OutlierMethod | None = None


SkillBasis = Literal["full_text", "all"]
"""Which relevant postings skill shares are counted over (analysis/skill_stats.skill_basis)."""


class SkillMetrics(BaseModel):
    basis: SkillBasis = Field(
        default="all",
        description="full_text: only postings with the whole ad; all: every relevant posting.",
    )
    analysed_count: int = Field(ge=0, description="Relevant postings in the basis.")
    with_skills_count: int = Field(
        ge=0, description="Postings listing at least one skill: the base of every share."
    )
    with_skills_ids: list[str] = Field(default_factory=list, description="Those postings.")
    top_skills: list[Counted] = Field(
        default_factory=list, description="Up to 15; share = count / with_skills_count."
    )
    merged_spellings: dict[str, list[str]] = Field(
        default_factory=dict, description="Canonical skill -> other spellings counted with it."
    )


class ConversionMetrics(BaseModel):
    """Intern searches only: postings that mention a pre-placement offer (PPO) or a
    conversion to a full-time job, found in the posting text by code (analysis/conversion.py).
    """

    basis: SkillBasis = Field(description="Same rule as skills: full-text postings if 20+.")
    analysed_count: int = Field(ge=0, description="Relevant postings checked: the base.")
    mentions: Counted = Field(description="Postings that mention it; share of analysed_count.")


class ChannelMetrics(BaseModel):
    """Where the analysed ads were posted (scout.analysis.channels).

    JSearch names the job board that carried each ad; Adzuna is a job search engine that
    does not, so its ads are counted apart and never called a channel.
    """

    analysed_count: int = Field(ge=0, description="Relevant postings: the search engine's base.")
    named_count: int = Field(ge=0, description="Postings whose job board is named: the base.")
    boards: list[Counted] = Field(
        default_factory=list, description="Each board, largest first; share of named_count."
    )
    search_engine: Counted | None = Field(
        None, description="Postings found through Adzuna; share of analysed_count."
    )


class MetricConfidence(BaseModel):
    level: Confidence
    reason: str


Direction = Literal["harder", "neutral", "easier"]
"""A signal's push on the outlook: its difficulty against the label cut-offs."""


class OutlookSignal(BaseModel):
    """One input to the hiring-outlook score, with its raw value and its weight."""

    name: str
    value: float | None = Field(description="The measured quantity, e.g. a share or a count.")
    difficulty: float | None = Field(
        description="0 easy .. 1 hard, or None when there was no data for this signal."
    )
    weight: float = Field(ge=0, le=1)
    direction: Direction | None = Field(
        None, description="Which way it pushes the outlook; None when not scored."
    )
    explanation: str = Field(description="Chosen by code from the direction, value included.")


class OutlookMetrics(BaseModel):
    score: float | None = Field(description="Weighted difficulty in [0, 1]; None if no signals.")
    label: OutlookLabel | None
    lean: OutlookLean | None = Field(
        None, description="Low confidence only: the side of Competitive the score falls on."
    )
    confidence: MetricConfidence
    signals: list[OutlookSignal]
    cutoffs: str


class Coverage(BaseModel):
    """How many analysed postings carry data for a metric.

    Show, but demote: a metric at or above its floor is reported; under 30% coverage it is
    capped at Low confidence and carries a 'directional' caveat; below the floor it is a
    data gap in the run notes.
    """

    with_data: int = Field(ge=0)
    base: int = Field(ge=0)
    share: float = Field(ge=0, le=1)
    eligible: bool = Field(description="True if the metric may be reported (floor met).")
    demoted: bool = Field(False, description="Reported, but capped at Low: under 30% coverage.")
    caveat: str | None = Field(None, description="e.g. 'directional: based on 7 of 50 postings'.")
    gap_note: str | None = Field(None, description="Run-notes line when not eligible.")


CoverageKey = Literal[
    "pay",
    "skills",
    "seniority",
    "work_mode",
    "posting_age",
    "employer",
    "top_employers",
    "channels",
]


class Comparison(BaseModel):
    """Prior sample identity and counts. The prior run supplies its own evidence file."""

    date: datetime
    run: str
    count: int = Field(ge=0)
    employers: int = Field(ge=0)
    disclosure: float = Field(ge=0, le=1)


class MarketMetrics(BaseModel):
    """The computed fact sheet, including the actual geography of retained postings."""

    location_label: str = ""
    elsewhere_ids: list[str] = Field(default_factory=list)
    unspecified_location_ids: list[str] = Field(default_factory=list)

    previous: Comparison | None = None
    demand: DemandMetrics
    pay: PayMetrics
    skills: SkillMetrics
    confidence: dict[Dimension, MetricConfidence]
    outlook: OutlookMetrics
    coverage: dict[CoverageKey, Coverage] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    conversion: ConversionMetrics | None = Field(
        None, description="Set for intern searches only: PPO or full-time conversion mentions."
    )
    channels: ChannelMetrics | None = Field(
        None, description="Job boards behind the ads; None in runs saved before it existed."
    )

    @property
    def data_gaps(self) -> list[str]:
        return [c.gap_note for c in self.coverage.values() if c.gap_note]
