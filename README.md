# Talent Market Scout

[![CI](https://github.com/hmshuv-adopt/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/hmshuv-adopt/talent-market-scout/actions/workflows/ci.yml)

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed talent market brief: demand, pay, skills and hiring outlook, as JSON and Markdown.
Every figure in the brief is computed in Python from job postings and cites the posting ids behind it.
The LLM only extracts per-posting fields and writes prose around figures it is handed.

## Quick start (replay mode, no job-API keys needed)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/hmshuv-adopt/talent-market-scout.git && cd talent-market-scout
uv sync
cp .env.example .env          # then set GOOGLE_API_KEY and GROQ_API_KEY (both have free tiers)
uv run python -m scout.config # checks .env and names every problem at once
uv run scout "Data Analyst, Bangalore"
```

Keys: [Google AI Studio](https://aistudio.google.com/apikey) and [Groq](https://console.groq.com/keys).
To use only one provider, remove the other's models from `FAST_MODELS` and `QUALITY_MODELS`.

The run asks any clarifying questions, shows the search plan for approval (press Enter to approve),
then writes `runs/<timestamp>_<role>-<city>/`: `brief.md` (for the client), `brief.json`,
`metrics.json` (every computed figure), `evidence.json` (the cited postings) and `transcript.json`
(questions, plan, searches and model calls).

By default every job source runs in **replay** mode: it serves recorded responses and never touches
the network. A fresh clone has small synthetic recordings for "data analyst" in Bangalore only (see
[Data sources and compliance](#data-sources-and-compliance)), so other requests stop with a clear
"no postings" notice until you record real data in live mode.

## Web UI

```bash
uv run streamlit run app/streamlit_app.py
```

The same compiled graph as the CLI, with its pauses as cards: answer the clarifying questions,
approve or edit the search plan, then read the brief: the hiring outlook, four headline figures,
charts, recommendations, and each insight with the postings behind it. The sidebar has example
requests, the API budgets, the model chains and saved runs (`samples/` and `runs/`), and every run
folder can be downloaded. A Graph tab draws the agent's graph.

Live mode is off unless `ALLOW_LIVE_MODE=true`: the free job-API budgets are tiny, and anyone with
the link to a deployed app could spend them. With it off, every search replays recorded responses.

## Configuration

All settings live in `.env`; `.env.example` documents each one.

| Setting | Default | What it does |
|---|---|---|
| `FAST_MODELS`, `QUALITY_MODELS` | Gemini Flash-Lite, Flash, Groq | Ordered model chains: intake, plan and extraction use `fast`; the brief uses `quality`. The next model takes over on an error, invalid output or a used-up quota. |
| `SOURCES` | `adzuna,jsearch` | Job sources every search queries. |
| `ADZUNA_MODE`, `JSEARCH_MODE` | `replay` | `live` may call the API and records each response to `fixtures/live/<source>/`. |
| `ADZUNA_CALL_BUDGET` | 25 | Adzuna calls allowed in total (the free key's limit). |
| `JSEARCH_CALL_BUDGET` | 150 | JSearch requests per calendar month; each 10-posting page is one request. |
| `ADZUNA_MAX_CALLS_PER_RUN`, `JSEARCH_MAX_PAGES_PER_RUN` | 6, 5 | Per-run caps, so one run cannot spend the budget. |
| `ALLOW_LIVE_MODE` | `false` | Lets the web UI switch every source to live mode. Keep it off on a shared deployment. |

`uv run scout-budget` shows each source's calls used and remaining before you start a live run.

## How it works

```
intake -> clarify (pause, max 2 rounds) -> plan -> approve_plan (pause) -> fetch
fetch -> broaden (max 2: last 90 days, then the whole country) -> fetch
fetch -> analyse_batch (50 postings per call, in parallel) -> merge -> compute_metrics
      -> write_brief -> render
```

- **Python computes, the LLM writes.** Counts, medians, quartiles and shares come from postings.
  Confidence levels and the hiring outlook are assigned by code from fixed thresholds.
- **Every insight cites its evidence.** `Insight.evidence_ids` lists the posting ids, and validators
  check that every figure in the prose matches a computed fact.
- **Failures never crash a run.** An API or model failure becomes a note in the brief, and the run
  continues with what it has.

The design rules and every threshold, with the reason for each, are in [CLAUDE.md](CLAUDE.md).

## Data sources and compliance

The agent searches every enabled source and merges the results:

- **Adzuna** ([developer.adzuna.com](https://developer.adzuna.com)): a description snippet, a
  market total and salaries (Adzuna's own estimates, flagged `salary_is_predicted`, are excluded
  from pay figures).
- **JSearch** by OpenWeb Ninja: Google for Jobs listings with the full description, qualification
  and responsibility bullets, the publisher (LinkedIn, Naukri, ...) and a structured salary with
  its period.

An ad listed on both sources is counted once. It is matched by its normalised title, company and city
(fuzzy match of at least 92), and the richer record is kept. The brief shows the split, for example
"60 postings: 50 Adzuna, 10 JSearch, 2 duplicates removed", and the publisher mix.

Compliance choices:

- **Only JSearch's search endpoint is called.** Its estimated-salary and company-salary endpoints are
  off-the-shelf salary products. The assignment rules those out as the core of the analysis, so every
  pay figure in the brief is computed from salaries stated in postings.
- **"Jobs by Adzuna" attribution.** Adzuna's API terms ask for a credit link wherever its data is
  shown. The brief's footer carries it whenever Adzuna data is used.
- **Real API responses are not committed.** Live responses are recorded to `fixtures/live/`, which is
  gitignored. They contain third-party job ads, employer names and links that the providers license
  for display, not for redistribution in a public repository. The tests and a fresh clone's replay
  use small **synthetic** fixtures in `tests/fixtures/`, which have the shape of a real response with
  every id, employer, URL and description invented ([tests/fixtures/README.md](tests/fixtures/README.md)).
  An earlier commit tracked one real Adzuna recording; it is no longer tracked, and the history was
  left as is.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q
```

All tests run offline: HTTP is mocked with respx, or replayed from the synthetic fixtures.

## Known limitations

- **Adzuna descriptions are truncated snippets**, so skills are under-counted on Adzuna postings.
  JSearch's full text and qualification bullets reduce this. Shares are stated over the postings that
  list any skill.
- **Few postings state pay** (in India especially). Pay figures carry their sample size and are marked
  directional when coverage is thin. Adzuna's predicted salaries are excluded by design.
- **Supply is not observable.** The hiring outlook reflects employer demand and competition between
  employers, not how many candidates exist. Every brief says so.
- **Cross-source matching is fuzzy.** A location written as a district ("Richmond Town, Bangalore")
  is not matched to the same ad listed under the city name, so a few duplicates can survive.
- **Free quotas are small.** Adzuna's key allows 25 calls in total and JSearch 150 requests a month.
  Responses are cached, and the guards stop live calls before a budget is exceeded.
- **Countries:** India, the US and the UK only.
