# Talent Market Scout

> Hosted on Render's free plan; the first load after idle can take up to a minute.

[![CI](https://github.com/hmshuv/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/hmshuv/talent-market-scout/actions/workflows/ci.yml)

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed talent market brief: demand, pay, skills and hiring outlook, as JSON and Markdown.
Every figure in the brief is computed in Python from job postings and cites the posting ids behind it.
The LLM only extracts per-posting fields and writes prose around figures it is handed.

<table>
  <tr>
    <td width="50%">
      <a href="https://www.youtube.com/watch?v=VCLqZp0_CCI"><img src="https://img.youtube.com/vi/VCLqZp0_CCI/maxresdefault.jpg" alt="Product launch video"></a>
    </td>
    <td width="50%">
      <a href="https://www.youtube.com/watch?v=cSr_EgtUlmk"><img src="https://img.youtube.com/vi/cSr_EgtUlmk/maxresdefault.jpg" alt="Walkthrough demo video"></a>
    </td>
  </tr>
  <tr>
    <td align="center">▶ <a href="https://www.youtube.com/watch?v=VCLqZp0_CCI">Product launch video</a></td>
    <td align="center">▶ <a href="https://www.youtube.com/watch?v=cSr_EgtUlmk">Walkthrough demo</a></td>
  </tr>
</table>

## Try the workspace without keys

```sh
docker build -t talent-market-scout .
docker run --rm -p 127.0.0.1:8000:8000 talent-market-scout
```

Open [Talent Market Scout](http://127.0.0.1:8000) and choose a sample.
The image contains synthetic data. Local recordings stay private. With model keys,
start a conversation, edit the plan, expand the work timeline and select an
underlined figure for evidence. Refine a completed brief to compare runs.

[Deployment and private recordings](docs/deployment.md) · [Workspace audit](docs/UI-AUDIT.md)

## Quick start (replay mode, no job-API keys needed)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/hmshuv/talent-market-scout.git && cd talent-market-scout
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
(questions, plan, searches and model calls). `trace.json` records the execution.

By default every job source runs in **replay** mode: it serves recorded responses and never touches
the network. A fresh clone has small synthetic recordings for "data analyst" in Bangalore only (see
[Data sources and compliance](#data-sources-and-compliance)), so other requests stop with a clear
"no postings" notice until you record real data in live mode.

## Resume, inspect and repeat a search

The CLI and browser use the same LangGraph graph. SQLite saves progress at each pause.
Press Ctrl-D at a CLI question to leave it pending. Use the thread ID printed above the question.

```bash
uv run scout --user demo "Data Analyst, Bangalore"
uv run scout --user demo --resume THREAD_ID
uv run scout --user demo --memory show
uv run scout --user demo --memory reset
```

Omit `--user` for the local profile. In the browser, open **Memory and resume**. Save the
private recovery key and the paused thread ID before restarting. Restore the key first and
then enter the thread ID. Anyone with the key can use that profile. Keep the database files
private and use persistent storage if the app restarts in a container.

- Save a default with **Remember this** or an explicit statement. Try “I usually hire senior Data
  Analyst, India, WFH, display INR, use JSearch”. Explicit values override previous choices.
  A preferred source can only narrow `SOURCES`. A currency preference adds the matching ISO
  label. Scout has no FX feed and never converts or relabels pay. Clarification answers can
  suggest a meaning for “Engineer”, but you still choose it.
- Reset clears defaults and remembered answers. It leaves checkpoints, cached parses and
  historical reports intact. CLI profile names are local labels, not an authentication system.
- Approve the same search twice to see the previous sample date, posting counts, employer
  counts and pay disclosure. The technical notes identify the prior metrics file. These
  comparisons describe samples. In replay, equal values mean you may be reading the same ads.
- The CLI prints decisions and timing. Download `trace.json` for individual tool arguments,
  result summaries, retries, cache decisions, memory operations and job API credits. Traces
  can include search terms. Keep `runs/` and `.cache/` private.
- Four tools are available inside fetch. A run can execute six calls in total across all
  broadening steps. A single search can fetch multiple pages, each independently budgeted.

## FastAPI and Next.js

With Node 22.18+ and uv, run from the root after configuring the model keys above.

```sh
npm --prefix web ci
npm --prefix web run check
npm --prefix web test
npm --prefix web run build
uv run uvicorn api.main:create_app --factory --no-proxy-headers
```

FastAPI serves the static App Router export. Set `EXPOSE_DOCS=true` to also serve the
[API documentation](http://127.0.0.1:8000/docs); it is off by default so a public deployment
does not publish its route map. `GET /health` answers for health checks without touching a
model or a job source. Keep the browser cookie across requests. Start with `POST /runs`, stream
`GET /runs/{id}/events` and send the pause ID and answer to `POST /runs/{id}/resume`.
Read the result at `GET /runs/{id}`. Browse recordings at `GET /samples`. Inspect
or clear remembered preferences with `GET /prefs` or `DELETE /prefs`. Remove individual
items from **What I remember** or the plan card. One-off replies and refinements
never change defaults. For a region you can select a city or search the whole state.

### City dashboard

The dashboard opens the saved Data Analyst brief for Bangalore when available. **New search**
opens the research thread for clarification and plan approval. A finished brief stays beside
the chat, so a follow-up is one message away: **Open dashboard** widens it to the full page and
**Back to chat** returns. **Run details** reopens the trace. The activity chart partitions the
analysis into non-overlapping age groups relative to the newest posting. Select an age group, skill or pay figure to inspect its ads.

**Compare markets** opens a second saved brief without model or job API calls. Recent brief
identifiers, parsed roles and locations stay in this browser (up to 20). Clear the list under
**Run history**. Preferences and server-side reports are separate.

### Saved sample runs

The gallery reads completed pipeline outputs, including the original model trace.
The bundled example uses synthetic postings. To prepare private recordings, run
`uv run python -m api.gallery` from the repo root with model keys configured.
It forces replay, approves each recorded query and rebuilds any report the current schemas
reject (for example after a brief rule changes); valid reports are skipped. Opening a sample
re-presents its figures (tiles, pay strip, skills chart) with the current code, so a display
change needs no rebuild.
Keep `fixtures/live/reports/` beside the job recordings and out of Git.
A missing report is an error. The gallery never estimates missing figures.

## Streamlit

```bash
uv run streamlit run app/streamlit_app.py
```

The same compiled graph as the CLI, with its pauses as cards: answer the clarifying questions,
approve or edit the search plan, then read the brief: the hiring outlook, four headline figures,
charts, recommendations, and each insight with the postings behind it. The sidebar lists every
recorded search (one click replays it, with no API call), the API budgets, the model chains and
samples and runs from your private browser profile, and every run folder can be downloaded. A Graph tab draws the
agent's graph.

**Replay mode is honest about what it has.** Replay serves only the exact searches that were
recorded. When none of a plan's searches is recorded, the plan card says so before searching and
offers the closest recorded searches (or Cancel); a run that searches anyway stops with "This search
hasn't been recorded, and live mode is off", never "the search ran", and suggests only recorded
searches. Recordings live in `fixtures/live/` (gitignored); a live run records every page it fetches.

**The web app picks saved or live data by itself.** With `ALLOW_LIVE_MODE=true` and a
JSearch key, a search someone already ran opens from its recording, and any other search calls
JSearch live (Adzuna always replays in the web app). There is no switch or login for visitors:
the server decides each run's mode and checks again on every resume, so a budget spent mid-run
moves the run to saved data instead of refusing it. Visitors' live runs are capped in the
job-source client, not the page: each needs a permit from a sqlite ledger (5 runs a day, 1 per
visitor per hour), gets at most 3 JSearch pages, never touches the last 60 JSearch credits, and
never calls Adzuna live. Over a cap, the run uses saved data. Set `OWNER_MODE=true` on your own
machine to lift the caps.

**In the Streamlit app**, live mode is off unless `ALLOW_LIVE_MODE=true`, and then a switch
turns it on, under the same visitor caps.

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
| `ALLOW_LIVE_MODE` | `false` | Live search: the web app searches JSearch live for anything not recorded; Streamlit gets a mode switch. Visitors' runs are capped (see above). |
| `OWNER_MODE` | `false` | `true` lifts the visitor caps. Only on your own machine. |
| `LLM_REQUESTS_PER_MINUTE` | 10 | Request starts per model in any 60s window (free-tier limit). A run makes about 6 calls, so it never waits. |
| `EXPOSE_DOCS`, `LOG_FORMAT` | `false`, `text` | Serve `/docs`; `json` logs one object per line with the run id (the Docker image sets it). |

`uv run scout-budget` shows each source's calls used and remaining before you start a live run.

## How it works

```
intake -> clarify (pause, max 2 rounds) -> plan -> approve_plan (pause) -> fetch
fetch -> broaden (max 2: last 90 days, then the whole country) -> fetch
fetch -> analyse_batch (50 postings per call, in parallel) -> merge -> compute_metrics
      -> write_brief -> render
```

- **Python computes, the LLM writes.** Counts, medians, quartiles and shares come from postings.
  Confidence levels and the hiring outlook are assigned by code from fixed thresholds. An extreme
  label (Favourable, Hard to fill) needs at least Medium outlook confidence; at Low it reads
  "Competitive, leaning hard to fill".
- **Every insight cites its evidence.** `Insight.evidence_ids` lists the posting ids, and validators
  check that every figure in the prose matches a computed fact.
- **Failures never crash a run.** An API or model failure becomes a note in the brief, and the run
  continues with what it has.

### Where to search, and Indian hiring terms

A request needs a role and a country; a city is optional. "Data Analyst, Bangalore" searches one
city, "Python developer, Karnataka" a state, and "AI Engineer remote intern + PPO" answered "India"
searches all of India for remote roles. Intake asks about the place only when no country can be
inferred, and a vague answer ("anywhere", "doesn't matter") searches the whole country with that
assumption written in the run notes, never another question.

- **Country-wide** searches send Adzuna no `where` and JSearch "<title> in <country>".
- **Remote** adds JSearch's `work_from_home=true` and the word "remote" to Adzuna's query.
- **Intern, internship, fresher, trainee and "0-1 years"** make a search intern-level; an intern
  word in a posting's title sets that posting's level, whatever the model read.
- **A PPO (pre-placement offer)** is a wish, not a search keyword. Intern briefs count the
  postings that mention a PPO or full-time conversion, matched as whole words in the text, with
  the posting ids.

`uv run scout-eval-intake` runs only the intake step on the 31 messy requests in
[tests/robustness/requests.yaml](tests/robustness/requests.yaml) and prints each parse, the
questions asked and any mismatch. By default the model is scripted: offline, free, and it checks
the code's half of intake. Live model calls are opt-in and capped, because one unbounded live
pass with three trials spent a whole Gemini daily quota:

```bash
uv run scout-eval-intake --live --repeat 3 --max-calls 130
```

`--max-calls` (default 50) counts every model attempt, fallbacks and repairs included; the eval
stops before a case the cap can't cover and exits nonzero. `uv run scout-quota` shows, without
a model call, which models are ready, which are skipped until a recorded quota reset, and which
have no key.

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

### Speed

A replay run from request to brief (pauses answered at once, 13 Dec 2026, Gemini free tier):
**5.1-5.4s** when the extractions are cached and **13-15s** cold (30 postings extracted in
one 10s call). The brief is written by Flash-Lite: in an A/B on the nine recorded searches it
passed every grounding check first time (2.4-6.1s) while Flash failed all five drafts it
attempted (63-92s each) and then hit its daily quota. A fixed 6s gap between model calls once
made runs take 24-51s; pacing is now a per-minute window, so a run's few calls never wait.

### Production

The API compresses responses (GZip), caches content-hashed build assets for a year, sends a
hash-based Content-Security-Policy (`frame-ancestors 'none'`), `X-Frame-Options`,
`Permissions-Policy` and `nosniff` on every response, and logs JSON with the run id. A React
error boundary keeps a rendering fault in one panel from blanking the page.

## Known limitations

- **Adzuna descriptions are truncated snippets**, so skills are under-counted on Adzuna postings.
  JSearch's full text and qualification bullets reduce this. Shares are stated over the postings that
  list any skill.
- **Few postings state pay** (in India especially). Pay figures carry their sample size and say "treat it
  as a rough guide" when coverage is thin. Adzuna's predicted salaries are excluded by design.
- **Supply is not observable.** The hiring outlook reflects employer demand and competition between
  employers, not how many candidates exist. Every brief says so.
- **Cross-source matching is fuzzy.** The local index resolves “Richmond Town, Bangalore” to Bangalore.
  An unfamiliar district with no city in the text can still leave a duplicate.
- **Busy models pause the run instead of thinning it.** When the models can't analyse more
  than half the ads found, the run says so, lists the ads with links and offers Retry analysis
  (no new job search). With all free tiers spent, only OpenRouter (paid, optional) is left.
- **Free quotas are small.** Adzuna's key allows 25 calls in total and JSearch 150 requests a month.
  Responses are cached, and the guards stop live calls before a budget is exceeded.
- **Countries follow the sources.** Adzuna covers 19 countries (its API's own list); JSearch
  takes any ISO country code, so with it on, any of the 59 countries in
  `src/scout/knowledge/countries.json` can be searched. A country no enabled source covers is
  refused with the reason and the nearest countries that can be searched, never swapped.
  Pay is shown in the country's currency (LPA only for INR); the curated pay floors and
  ceilings in `currencies.json` are hand-set sanity bounds, not market data.
- **A stalled provider costs up to 80s, then the brief comes from templates.** Each model
  attempt is cut at 30s (fast) or 45s (quality) and handed to the next model; a node's model
  calls end within 60s; and model time from approval to the brief is capped at 80s. So the
  worst replay run ends in under 90s, but if every provider stalls the brief is the template
  version, with each attempt listed in its technical notes. Live searches add the job APIs'
  own time on top. A run resumed after a server restart past its 80s has no model time left.
- **GZip, not Brotli.** Brotli would add a dependency for a few kilobytes on a static export.
- **Adzuna's remote matching is a keyword.** Adzuna has no remote filter, so "remote" is added to
  its query and only ads that say it are found. When Adzuna's total is below the postings found
  across sources, it is not used as the market size.
- **Intern pay is stored annual and shown monthly.** Stipends are annualised like any other salary
  for the statistics (with a lower sanity floor, INR 12,000 a year), then shown per month
  ("₹15,000/month"), because an annual figure reads as a salary.
- **Models mangle currency signs when copying a salary quote.** The check ignores currency signs, but
  a quote with a garbled sign in place of the amount's first characters is dropped (3 of 10 stated
  stipends in the first live intern run).
- **Cold parses can vary.** Flash-Lite uses fixed sampling. The versioned local dictionary
  resolves familiar terms first, and the parse cache stabilises repeats. An unfamiliar title or
  place still relies on structured model output. Always review the proposed plan.
