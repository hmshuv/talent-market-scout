# Synthetic fixtures

These are recorded API responses for "data analyst" in Bangalore (country `in`, last 30 days, page 1).
They serve the tests and a fresh clone's default replay mode. **Every id, employer, URL, description
and salary in them is invented.** Each file has a `synthetic` key that says so.

| File | Source | What it keeps from a real response |
|---|---|---|
| `adzuna/aef7492f86fcec2d.json` | Adzuna | Its shape: posting dates, salary figures and the predicted flag, generic job titles, the employer-count pattern (who posts 2 or 3 ads) and the market total (211). Descriptions name the skills the tests expect in each posting. |
| `jsearch/c0f492556336f6e6.json` | JSearch search-v2 | Its shape: 10 jobs with full descriptions, qualification and responsibility bullets, mixed publishers, and 4 salaries in different periods (year, month). Jobs 1 and 2 duplicate Adzuna postings 8000000009 and 8000000015 to exercise cross-source dedupe: the JSearch copy wins the first (no pay on Adzuna), and Adzuna wins the second (stated pay). |

## Why synthetic

Real responses contain third-party job ads, employer names and apply links. The providers license
them for display, not for redistribution in a public repository. Real recordings go to
`fixtures/live/<source>/`, which is gitignored. Replay reads that folder first, so a local recording
replaces these files on your machine without changing what is committed.

The file name is the hash of the query, so the file is found automatically. Use
`AdzunaQuery(...).key` or `JSearchQuery(...).key` to compute it.
