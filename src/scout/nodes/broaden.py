"""broaden node: widen the SearchPlan (more variants, older postings) when too few came back.

Why: thin samples give low-confidence numbers; capped at 2 attempts to bound API usage."""
