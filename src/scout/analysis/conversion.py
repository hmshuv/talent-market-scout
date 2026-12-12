"""PPO mentions: how many intern postings promise or mention a full-time job afterwards.

Why: interns in India weigh a pre-placement offer (PPO) as heavily as the stipend, and an ad
that mentions one stands out. It is read in code, never by the model: a whole-word match
for each phrase in analysis/hiring_terms.CONVERSION_TERMS against the posting's title and
text, so every counted posting can be opened and the phrase found. Counted over the same
basis as skills (full-text postings when there are 20+): a snippet that leaves out the
PPO line would otherwise read as an ad without one.
"""

from __future__ import annotations

from collections.abc import Mapping

from scout.analysis.hiring_terms import mentions_conversion
from scout.analysis.skill_stats import skill_basis
from scout.schemas import ConversionMetrics, Counted, Posting, PostingExtraction

MENTION_LABEL = "mention a PPO or full-time conversion"

SNIPPET_ASSUMPTION = (
    "PPO mentions are read from Adzuna's description snippets too, which can cut the line "
    "that mentions one, so the count is a floor."
)


def conversion_metrics(
    extractions: Mapping[str, PostingExtraction], postings: Mapping[str, Posting]
) -> ConversionMetrics:
    """The relevant postings (on the skill basis) whose text mentions a PPO or conversion."""
    basis_ids, basis = skill_basis(extractions, postings)
    checked = [postings[pid] for pid in basis_ids if pid in postings]
    ids = [p.id for p in checked if mentions_conversion(f"{p.title}\n{p.text}")]
    share = len(ids) / len(checked) if checked else 0.0
    return ConversionMetrics(
        basis=basis,
        analysed_count=len(checked),
        mentions=Counted(label=MENTION_LABEL, count=len(ids), share=share, evidence_ids=ids),
    )


def conversion_assumptions(metrics: ConversionMetrics, snippets: int) -> list[str]:
    """The snippet caveat, when snippets are part of the count."""
    return [SNIPPET_ASSUMPTION] if metrics.basis == "all" and snippets else []
