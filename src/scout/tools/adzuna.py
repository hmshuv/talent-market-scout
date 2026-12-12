"""Adzuna jobs API: raw httpx client and the ``search_jobs`` tool.

Why: isolates the only external data source behind timeouts, retries (429/5xx) and a
24h sqlite cache, and turns final failures into an empty result plus a warning."""
