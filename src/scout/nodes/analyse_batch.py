"""analyse_batch node: LLM extracts per-posting fields (relevance, skills, seniority) for one batch.

Why: batches of <=50 keep each call within context limits and run in parallel via Send."""
