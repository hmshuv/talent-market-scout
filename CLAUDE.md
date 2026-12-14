# CLAUDE.md — Talent Market Scout Agent

Instructions for any AI coding session in this repo. Read fully before writing code.

## What we are building
A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore")
into an evidence-backed talent market brief: demand, pay, skills, hiring outlook.
Data comes from pluggable job sources: the Adzuna jobs API and JSearch (OpenWeb Ninja). Output is a Pydantic `MarketBrief` rendered as JSON + Markdown.

## QUALITY BAR: READ THIS FIRST
**This is not a normal assignment or a demo project. Treat it as a production-grade product that a
senior engineering team will clone, run, review line by line and stress-test live.** It competes
against many other submissions, and the goal is to be the clear best of all of them. "It works" is the
minimum, not the goal. Every file should look like it was written by a senior engineer who cares about
the craft.

What "top notch" means here. Every change must meet all of these:
1. **Correct under failure.** For every external call (Adzuna, LLM), handle timeout, rate limit, empty
   result and malformed output, and have a test for each. No bare `except:`. No swallowed errors without
   a warning in state.
2. **Every number is traceable.** If a figure appears in the brief, a reviewer can find the posting IDs
   that produced it. No hardcoded, estimated or LLM-generated numbers. Ever.
3. **Explainable design.** Every node, state field, threshold and prompt has a one-line "why" in a
   docstring or comment. If a design choice can't be justified in one sentence, it's the wrong choice.
4. **Clean, idiomatic code.** Full type hints, small single-purpose functions (aim for under 40 lines),
   no dead code, no TODOs left behind, no copy-pasted blocks, clear names, `ruff` and `ruff format`
   clean, `mypy` clean on src/.
5. **Tested.** Every module has tests. Graph tests cover: clear path, clarify then resume, vague
   answer, broaden capped at 2, API down, more than 200 postings (batching), no salary data. All tests
   are offline (mocked) and fast. `pytest -q` is green before every commit.
6. **Prompts are engineered, not improvised.** Each prompt lives in `prompts/`, states its role, inputs,
   rules and output schema, includes a short example where it helps, and is tested against at least one
   tricky input.
7. **The output is client-ready.** The Markdown brief should read like something a CSM could forward to
   a client: specific, concise, every insight backed by a number and a count, caveats stated honestly.
8. **Polished developer experience.** A stranger goes from `git clone` to a working run in under 5
   minutes using only the README. Clear error messages, such as "ADZUNA_APP_ID missing, see
   .env.example", and never a stack trace for a config problem.
9. **Honest.** Known limitations are written down, not hidden. Never fake a result to make a test or
   demo pass.

**Before you say any task is done, self-review it against this list and report what you checked.**
If something falls short, fix it before handing back. Choose the robust solution over the quick one,
unless the robust one adds complexity the assignment doesn't reward. A working core beats unfinished
extras, so finish and polish each piece before starting the next.

## Agent design

**agentic inside nodes, deterministic between nodes.**

The model may choose tools inside fetch. Conditional edges alone decide when to clarify,
stop, broaden or fan out. Keep graph routes pure and test them without providers.

- The CLI and app use `durable_graph`. The installed `langgraph-checkpoint-sqlite` 3.2.0
  provides both `SqliteSaver` (.cache/threads.sqlite) and LangGraph `SqliteStore`
  (.cache/memory.sqlite). Use independent connections because Store manages transactions.
  Tests use InMemorySaver except when exercising persistence or the app itself.
- `("prefs", user_id)` learns explicit country, seniority, mode, display currency and source
  preferences only on an explicit default statement or Remember this. Never learn from refinements. Never learn from model-rewritten raw text. Fill
  only missing fields, document defaults in assumptions and never enable a disabled source.
  `("clarifications", user_id)` suggests past answers while keeping the human interrupt.
- `("runs", role_slug, location_slug)` stores dated aggregates keyed by profile and thread,
  with a latest pointer per profile. The previous run folder points to its metrics and IDs.
  Ground dated comparisons in the same FactSheet as ordinary insights. Keep comparisons
  Low confidence because search coverage changes. The first sample has no comparison.
- `src/scout/knowledge/` contains versioned JSON with source metadata. All entries are
  hand-curated. No external labour, salary or public dataset was imported. The title index
  informs planning and prioritises already approved synonyms during broadening. Location
  aliases normalise neighbourhoods before cross-source dedupe. Use the skills file for
  aliases and categories, and the glossary for local hiring terms.
- Intake resolves known fields before the LLM. The cache key covers user, normalised text,
  Q&A, prompt, response schema and knowledge files. Apply mutable memory after cache lookup.
  `scout-eval-intake` is scripted (offline) by default; `--live` calls the fast chain with a
  hard `--max-calls` cap (default 50, every attempt counted by llm.call_budget).
  Flash-Lite 3.5 and Flash 3.8 use fixed sampling. Pin zero only on supported models.
  ChatGroq 1.2.1 maps zero to 1e-8 during validation. Cache hits give stable repeats.
- Fetch binds search_jobs, lookup_location, title_variants and recall_past_run. The three
  read-only tools take no arguments and use the approved plan. Reserve the last slot for
  search. Count executed calls including direct fallback against six steps across the run,
  independently of source request budgets, so a lookup loop cannot spend the search quota.
- Every node emits start and finish events, including interruptions. A journal survives
  restarts and parallel batches. Render or stop publishes trace.json after its final event.
  Record application-level retries, latencies, models, tool arguments and result summaries,
  cache decisions, memory operations and reserved job API credits. Provider-internal HTTP
  retries are opaque. Never log API headers, credentials, entire prompts or raw responses.
- Narration (scout/narrate.py): each event gets a plain sentence (`say`) from code templates
  over its own fields, never a model: the search in words, counts and duplicates, "reading
  postings", "checking every number", a `fallback` only when a backup model answered, and the
  plan's rationale as the agent's reasoning. The web thread shows it live; the trace merges a
  pause and its resume into one row with the answer, and model names, timings, cache stats
  and tool arguments sit behind "Technical details". The logo bars animate the agent's state
  (idle, thinking pulse, searching sweep, done settle; still under reduced motion).

## Non-negotiable design rules
1. **LLM extracts and writes. Python computes.** Every number in the brief (counts, medians,
   percentiles, shares) is computed in Python from postings. The LLM never invents or does arithmetic
   on figures; it only extracts per-posting fields and writes prose around numbers we hand it.
2. **Every insight carries evidence.** `Insight.evidence_ids` lists the Adzuna posting IDs behind it,
   and `posting_count == len(evidence_ids)`. Validators enforce this.
3. **Confidence is assigned by code, not the LLM.** See thresholds below.
4. **Routing decisions live in the graph.** Conditional edge functions are pure, tiny, and read only
   state. No hidden routing inside nodes.
5. **Never crash the run.** Tool/API/LLM failures become notes in state and the run continues
   with what it has. Two kinds: `warnings` are caveats the client must read (posting left out,
   thin sample) and go in the run notes; `tech_notes` say how the run was served (replay
   fixtures, model failovers, cache) and go in a folded "How this brief was made" block at the end of
   brief.md (with the searches and assumptions) and in transcript.json. `searches` lists each search in plain words for the client.
6. **Structured output only.** Use `llm.with_structured_output(Model)`. Never regex-parse free text.
7. **No secrets in git.** Keys live in `.env` (gitignored). Keep `.env.example` current.
8. Do NOT commit the assessment PDF.

## Stack
Python 3.11+, langgraph, langchain-core, langchain-anthropic / langchain-openai / langchain-google-genai
(provider chosen via env), pydantic v2, httpx, tenacity, rapidfuzz, numpy, streamlit, pytest, respx (HTTP mocking).
Dev tooling: ruff (lint and format), mypy, pre-commit, and GitHub Actions CI running ruff, mypy and
pytest on every push. The green CI badge goes in the README.

## Repo layout
```
src/scout/
  config.py          # env loading, model chains per purpose, model factory, constants
  durable.py         # checkpoint and store connections, ownership checks on resume
  memory.py          # preferences, clarification suggestions and snapshots
  trace.py           # custom events and thread journals
  knowledge/         # versioned location, skill, title and glossary data
  model_quota.py     # sqlite ledger of quota-exhausted models and when each resets
  quota_cli.py       # scout-quota: each chain model ready, skipped until a reset, or keyless
  state.py           # ScoutState TypedDict + reducers  (DONE — do not change field names casually)
  schemas.py         # all Pydantic models               (DONE)
  sources/           # job sources behind one JobSource protocol
    base.py          #   SearchQuery, SourceResult, JobSource
    guarded.py       #   shared guards (replay, cache, budget, per-run cap, retries) + paging
    store.py         #   sqlite response cache + call ledger, fixture store
    adzuna.py        #   Adzuna client and source
    jsearch.py       #   JSearch client and source (search endpoint only)
    dedupe.py        #   cross-source duplicates by title, company and city
    search.py        #   @tool search_jobs: every enabled source, merged
    budget.py        #   each source's live-call budget, for the CLI and the UI
    public.py        #   visitor caps on live mode: sqlite permits, pages per run, reserve
    library.py       #   recorded searches, the plan's recording check, closest recordings
  nodes/             # one file per node: intake, clarify, plan, approve_plan, fetch, broaden,
                     #   analyse_batch, merge, analysis_failed, compute_metrics,
                     #   write_brief, render
  analysis/
    salary.py        # normalisation to annual + one currency, median, p25/p75, disclosure rate
    skills.py        # alias map + rapidfuzz canonicalisation, count once per posting
    hiring_terms.py  # intern words, PPO phrases, vague place answers (whole-word, by code)
    conversion.py    # intern searches: postings mentioning a PPO / full-time conversion
    scoring.py       # confidence thresholds, hiring-outlook score
  prompts/           # prompt strings, one module per LLM call
  graph.py           # build_graph(checkpointer, store) -> compiled graph
  studio.py          # LangGraph Studio entry (langgraph.json): same graph, replay only
  diagram.py         # python -m scout.diagram: docs/graph.png + .mmd from the code
  ui/                # the UI's logic, typed and tested without Streamlit
    runner.py        #   step(): stream to the next pause; resume with {interrupt id: value} (CLI too)
    view.py          #   stepper, tiles, chart rows, plan edits, evidence links, graph DOT
    saved.py         #   RunRecord from a run folder or from state
    modes.py         #   replay/live switch, refused unless ALLOW_LIVE_MODE=true
  cli.py             # terminal runner that handles interrupts
  eval_intake.py     # scout-eval-intake: intake on tests/robustness/requests.yaml, --live opt-in
app/streamlit_app.py # web UI: layout only; every figure comes from scout.ui.view or brief/markdown
tests/               # pytest; every source is ALWAYS mocked or replayed in tests
  fixtures/          # small SYNTHETIC fixtures (committed): tests and default replay
fixtures/live/       # real recorded responses (gitignored, never committed)
samples/             # two required sample runs (JSON + MD + questions asked)
docs/WRITEUP.md
```

## Graph (target)
```
START -> intake -> [route_after_intake] -> clarify (interrupt) -> intake   (loop, max 2 rounds)
                                        -> plan
                                        -> stop (StopNotice: understood / missing / 2 examples) -> END
plan -> approve_plan (interrupt: approve / edit) -> fetch
fetch -> [route_after_fetch] -> broaden -> fetch   (max 2: last 90 days, then whole country)
                             -> stop (no source returned a posting, nothing left to broaden)
                             -> fan_out (Send per batch of <=50 postings) -> analyse_batch
analyse_batch -> merge -> [route_after_merge] -> compute_metrics -> write_brief -> render -> END
                       -> analysis_failed (interrupt: retry / stop)   (> half the ads unanalysed)
analysis_failed -> retry: Send the unanalysed ads only -> analyse_batch (no job-API call)
                -> stop: StopNotice analysis_failed (the ads with links, no figures) -> END
```

## Adzuna facts we rely on
- Endpoint: `GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`
  params: app_id, app_key, what, where, results_per_page (max 50), max_days_old, sort_by, content-type=application/json
- Countries: the 19 in Adzuna's swagger enum (`adzuna.COUNTRIES`). Intake maps a place to an
  ISO 3166-1 alpha-2 code from `knowledge/countries.json` (name, aliases, currency, region,
  centroid); `currencies.json` holds each currency's pay sanity bounds and shared sign.
- Fields: id, title, company.display_name, location.display_name, description (TRUNCATED snippet),
  created, salary_min, salary_max, salary_is_predicted ("1" = Adzuna estimate), contract_time,
  contract_type, redirect_url, category.label.
- **Exclude `salary_is_predicted == "1"` from all pay statistics.** Report disclosure share on real salaries only.
- Descriptions are truncated, so skill extraction under-counts. This is a known limitation: say so in README.
- Free quota is small: cache every response in sqlite keyed by full query params (TTL 24h).
- Handle 429/5xx with exponential backoff (tenacity, max 3 tries), 10s timeout. On final failure,
  return an empty result + a warning; never raise into the graph.

## Job sources (src/scout/sources/)
- `SOURCES=adzuna,jsearch`: every search queries each enabled source. Each source has its own
  mode (`ADZUNA_MODE`, `JSEARCH_MODE`: replay by default), budget, per-run cap, sqlite cache and
  retries, all enforced by the shared `GuardedClient`. A source that is down or out of budget
  is a warning; the run continues with the others. A typo in SOURCES or a live source without
  its key is a config error at startup. If no source returns a posting and broadening is used
  up, the run stops with a `no_postings` notice.
- Country coverage (sources/countries.py): each source declares `COUNTRIES` (Adzuna: its
  19-country enum; JSearch: None, any ISO code). A request is searchable only when an enabled
  source covers its country; the plan names the sources skipped ("Adzuna doesn't cover Sweden,
  so only JSearch is searched") and search_all queries only covering sources. If none covers
  it, the reason is said plainly with the 3 nearest searchable countries (by centroid), and
  the run never falls back to another country. Pay uses the country's currency, one per run.
- No silent re-asks (nodes/intake.explain): a question asked again after an unusable answer
  leads with why ("We can't search Sweden with our current sources: ..."), with real options.
  A field no question has asked about carries over between rounds (intake._settled).
- Suggestions (sources/library.closest, stop examples) must share the role family (head noun)
  or the country; with none, say "No similar saved searches." instead of unrelated ones.
- Cross-source dedupe: rapidfuzz `token_sort_ratio` >= 92 on normalised "title company city"
  (city aliases like Bengaluru/Bangalore, legal-form suffixes stripped), only between different
  sources. The richer record is kept: a usable salary first, then more text. "Senior Data
  Analyst" vs "Data Analyst" at one employer scores ~89, so levels stay apart.
- `Posting.source` and `Posting.publisher` are recorded; the brief and run notes show the split
  ("60 postings: 50 Adzuna, 10 JSearch, 2 duplicates removed") and the publisher mix.
- Attribution: whenever Adzuna data is used, the brief footer and the UI show "Jobs by Adzuna"
  linking to adzuna.com (Adzuna's API terms).
- Fixtures: real responses are recorded to `fixtures/live/<source>/` (gitignored: third-party
  content and employer names must not be redistributed). Replay reads them first, then the small
  synthetic fixtures in `tests/fixtures/<source>/`, committed for tests and a fresh clone's replay.

## JSearch facts we rely on
- Endpoint: `GET https://api.openwebninja.com/jsearch/search-v2`, key in the `x-api-key` header.
  Params: `query` ("<title> in <city>"), `country` (from the plan), `date_posted`
  (today/3days/week/month/all: the tightest window covering max_days_old; older postings are
  left out in code), `num_pages=1`, and `cursor` from the previous page for the next one.
- 30s timeout (Adzuna: 10s): the first live page took over 10s and its retry 2.2s, and every
  timed-out attempt spends a credit.
- 10 jobs per page; each page is one request. `JSEARCH_CALL_BUDGET` (150) counts requests per
  calendar month (UTC); `JSEARCH_MAX_PAGES_PER_RUN` (5) caps pages per run.
- Fields mapped: job_id (id `jsearch-` + 10 hex of its sha256: the raw id is ~400 base64
  characters, which the extraction model failed to echo back), job_title, employer_name, job_city/job_state,
  job_description (full text), job_highlights Qualifications + Responsibilities (skills are
  extracted from these too), job_posted_at_timestamp, job_publisher, job_apply_link,
  job_min_salary/job_max_salary with job_salary_period (annualised by period, like Adzuna's
  non-predicted salary; dropped if the period is unknown).
- **Only the search endpoint is ever called. Never call the estimated-salary or company-salary
  endpoints:** they are off-the-shelf salary products, and the assignment forbids those as the
  core. Every pay figure is computed in Python from postings.

## Thresholds (justify in README; tune with evidence)
- Enough postings: >= 30 relevant, deduped postings. Else broaden (max 2 times), then continue + warn.
- Confidence: High = n >= 30 AND (for pay) IQR/median <= 0.5; Medium = 10..29 or wide spread; Low = < 10.
- Batch size for analysis: at most 50 postings and 12,000 tokens per LLM call (EXTRACT_BATCH_TOKENS),
  fanned out with Send. 50 Adzuna snippets are ~9.5K tokens; 47 full-text JSearch ads were ~52K
  and stalled the fallback model twice (Pune, 13 Dec 2026), so long ads go in smaller batches.
- Failed analysis (nodes/merge.analysis_stalled, nodes/analysis_failed.py): more than half the
  fetched ads unanalysed pauses the run ("Found 21 ads but couldn't analyse them right now (the
  AI models are at capacity).", the ads with links). Retry analysis re-sends only those ads on
  the same thread with a fresh model-time budget: no job-API call, cached extractions reused.
  A minority unanalysed continues with the caveat. Never "0 postings were found".
- Skills: shares and confidence are over postings that list any skill ("in 4 of 12 postings that
  list skills"); the level is capped by the top skill's own count (4 → Low).
- Coverage, show but demote (analysis/coverage.py): a metric is reported once it clears a floor:
  pay >= 5 stated salaries; skills >= 5 skill-listing postings AND a top skill in >= 3; any other
  metric >= 5 postings with data. Below the floor it is a run-notes data gap ("work mode not
  stated in 96% of postings (48 of 50)"). Reported with under 30% coverage, it is capped at Low,
  and carries its caveat in plain words ("based on only 7 salaries, so treat it as a rough
  guide"), in the insights and the summary alike. Why: a thin band beats no band if it says how thin it is.
- Skill basis (analysis/skill_stats.py): when >= 20 analysed postings have the full ad text
  (JSearch), skill shares are counted over those only and say so ("from 38 full-text
  postings"); otherwise over every posting, with the snippet caveat. Snippets name a fraction
  of an ad's skills (Bangalore: 9 of 10 JSearch postings listed skills vs 10 of 49 Adzuna
  snippets), so mixing them dilutes every share; under 20, one posting moves a share 5+ points.
- Skills the brief may name: top 8, each in >= 2 postings (one mention is noise, not a signal).
- Lead skills (the ad's 'lead with'): at most 5, each in >= 15% of skill-listing postings
  (facts.lead_skill_options; validator and template enforce it). Skills chart: top 10 asked for
  by 2+ postings, the rest folded under "+N more" (ui/view.skill_chart).
- Metric groups: each fact belongs to one question (volume, freshness, employers, seniority,
  work_mode, pay_disclosure, pay_level, skills). At most one insight per group, and one insight
  may not mix groups; two figures on one question go in one combined insight.
- Ad tips (brief/ad_tips.py), fired by code, each citing its figure and postings: show salary if
  disclosure < 40%; state work mode if > 70% don't; put the level in the title if one level is
  >= 60% of postings stating a level; post soon and refresh weekly if > 50% are under 14 days
  old; split skills into must-haves and nice-to-haves when both tiers have one; post where
  competitors do when >= 10 ads name their board and the top one holds >= 25%. The model may
  reword tips, never add, merge or drop them.
- Summary: 3 sentences (size and pace; the key pay or skills finding with its caveat; what to
  do). The outlook score is internal: brief.json keeps it, brief.md and the prompt never show
  it, and a summary or outlook reason that quotes it is rejected. The label is client-facing.
- Number grounding (brief/grounding.py): a figure in the prose must match a fact figure of the
  same kind within max(0.5, 0.5%). '64 percent', '64 per cent', '64％' and '64\%' are read as
  percentages. Share facts also allow their complement, computed in Python ("21 of 59 dated
  postings (36%)" for 38 of 59 fresh), so a correct "36% are older" passes; per-employer and
  per-skill shares get none.
- Required coverage (brief/required.py): a draft is rejected unless its insights (not the summary)
  state each fact the run supports: relevant postings, the 14-day share, the top employers with
  counts, median pay, the typical pay range (middle half of salaries), the disclosure share, the top 3 skills. A fact below its
  floor is a data gap, not a requirement. Required facts of one group share one insight (median +
  typical range = pay_level), and come before optional groups.
- Top employers: named only if they hold >= 2 postings (top 5 of those); with none, the gap note
  says "no employer posted more than one of the N postings".
  The UI then shows "N employers, none with more than one posting (fragmented hiring)"
  instead of a list of 1s (ui/view.employer_chart).
- Seniority context: a level held by >= 60% of the postings that state a level (and >= 5 state
  one) is exposed as a metric, fires the level tip ("Make the level explicit in the title (e.g.
  'Senior Data Analyst' or 'Data Analyst II'); 71% of postings that state a level are senior (15
  of 21) ...") and adds to the pay caveat "skewed toward senior roles (15 of 21 that state a
  level)". The suggested title never contradicts the tip: it carries the requested level, or a
  note pointing to the tip.
- API totals: Adzuna's count is an Insight with source="api_count", market_total and the query
  cited; posting_count/evidence_ids are the analysed sample ("211 ads listed on Adzuna; 50 analysed").

## Location scope and Indian hiring terms (nodes/intake.py, analysis/hiring_terms.py)
- A request is searchable with a role and a country (`country_code`); a city is optional.
  `location_scope` is city | region | country (intake also reads "remote", which becomes
  country + work_mode remote). Location questions are dropped by code once a country is known.
- A vague place answer ("anywhere", "doesn't matter") is never another question: the whole
  country already named, or India (DEFAULT_COUNTRY) if none, with the assumption in run notes.
- Scope and remote are pinned by code into every search: country scope sends Adzuna no
  `where` and JSearch "<title> in <country>"; remote adds JSearch `work_from_home=true` and
  "remote" to Adzuna's `what`. Broaden skips "widen to the whole country" for a country search.
- The scope comes from the knowledge base, whatever was proposed (plan.known_scope, in plan
  and again in fetch before any search): Texas is a region, so a plan, an edit or a recording
  that says city is corrected, with a `scope` trace event and a technical note.
- Intern, internship, fresher, trainee, "0-1 years" -> seniority intern (by code, from the
  user's words and from posting titles). Intern searches: variants end in "intern", the
  relevance prefilter counts any intern-level title, and pay uses a stipend floor (INR
  12,000/yr) instead of the INR 1 lakh full-time floor. Stipends are stored annual and
  shown monthly (`PayMetrics.period`: "₹15,000/month"), and the brief title keeps the level
  ("Data Analyst Intern").
- PPO / pre-placement offer is a preference, never a search word. Intern runs compute
  `conversion`: postings mentioning a PPO or full-time conversion (whole-word, over full text
  when >= 20 postings have it), a required fact with evidence ids.
- An Adzuna total below the relevant postings found is not used as the market size: it
  measures Adzuna's keyword match (0 for "ai engineer intern remote" with 30 postings found).
- Robustness: tests/robustness/requests.yaml (31 messy requests with expected parse, questions
  and route) is replayed mocked in tests/test_robustness.py and by `scout-eval-intake`, live with --live.

## Hiring outlook (analysis/scoring.py; calibrated on tests/test_outlook_scenarios.py)
Difficulty score in [0, 1], weighted mean over signals with enough data (weights renormalised):
| Signal | Weight | Difficulty curve | Scored when |
|---|---|---|---|
| market_size | 0.30 | 1 − log10(ads/20)/2, clamped: ≤20 ads → 1, 200 → 0.5, ≥2,000 → 0 | Adzuna API count only, otherwise unknown and omitted |
| freshness | 0.35 | share posted in the last 14 days | ≥ 10 dated postings |
| skill_specialisation | 0.20 | 1 − top-3 skill coverage of skill-listing postings | ≥ 30 postings list skills |
| pay_spread | 0.10 | 1 − min(IQR/median ÷ 0.5, 1) (tight band = harder) | ≥ 10 salaries |
| employer_spread | 0.05 | 1 − top-5 employer share | ≥ 10 postings |

Cut-offs: **Favourable < 0.40 ≤ Competitive < 0.60 ≤ Hard to fill.** Outlook confidence: 4–5 signals
scored = High, 3 = Medium, ≤ 2 = Low. Favourable and Hard to fill need at least Medium confidence;
at Low the label is Competitive with a lean ("Competitive, leaning hard to fill": score >= 0.50
leans hard), so two signals never carry an extreme label. Weights were picked (steps of 0.05) to keep all four reference
scenarios furthest from a cut-off (margin ≥ 0.09): common/large/fresh 0.31 Favourable; common/tight
pay/fresh 0.50 Competitive; niche <15 postings 0.70 Hard to fill; niche stale 0.49 Competitive.
Every brief carries the caveat: "We can see how many companies are hiring, not how many people
are looking." Each label (and lean) maps to one fixed, figure-free implication
(brief/plain.IMPLICATIONS: "Hard to fill" -> "Expect a long search: show pay, ..."). Each scored signal has a direction (harder >= 0.60, easier
< 0.40, else neutral: the label cut-offs on one signal) and code picks that direction's sentence
from `EXPLANATIONS`, so the text can't contradict the value. The template reason cites the
signal that most supports the label (the easiest one for Favourable).

## Recruiter views (brief/recruiter.py, brief/plain.py, analysis/channels.py)
Readers are CSMs and client talent teams: plain words, the bottom line first, detail folded.
Every figure below is computed in Python with evidence ids and passes number grounding.
- Plain language: client text never says IQR, quartile, percentile, p25/p75, directional,
  "middle 50%", "relevant postings" or API (validate.JARGON rejects a draft that does). Pay
  spread is "Typical pay range (middle half of salaries)"; confidence reasons are rewritten by
  plain.plain_reason ("6 salaries, IQR/median 0.21" -> "6 salaries, fairly close together").
- Bottom line (MarketBrief.bottom_line): three fixed-template lines: what to offer (or, with no
  reportable pay, how to set it), how hard plus its implication, what to lead the ad with.
- Skill tiers over the brief-nameable skills: must-have >= 50% of skill-listing postings,
  common 20-50%, differentiators < 20% (top 3). Why: half the ads is the point where leaving a
  skill out of the ad stands out; under a fifth it sets a candidate apart rather than qualifies.
- Where competitors advertise: JSearch's job_publisher, shares over ads that name a board;
  Adzuna is counted apart as a search engine that never names one (else every Adzuna-heavy run
  reads "mostly on Adzuna"). "Mostly" only when the top two hold >= half the named ads,
  otherwise "spread across many job boards". Always says it reflects the sources searched.
- Sharing: "Copy for email" (recruiter.email_text, {link} filled by the browser), a print
  stylesheet giving a 1-2 page PDF with attribution (charts dropped: their figures are in the
  tiles and the job-ad section), "Copy job ad starter" (recruiter.ad_starter: placeholders in
  brackets, never invented content). Markdown and JSON stay under "More formats".
- The web plan card shows a one-line summary with Looks good / Edit; fields appear under Edit.
- A run's finished brief stays beside its chat (web/app/model.dashboard) until Open dashboard;
  Back to chat returns. Why: a follow-up should not cost a click. Saved briefs open full.

## Model routing (which purpose each node uses, and why)
Every LLM call names a `purpose`; each purpose has an ordered chain of `provider:model` specs in
.env, tried in turn on an API error or invalid output (each model gets one repair retry):
`FAST_MODELS=google:gemini-3.5-flash-lite,openrouter:deepseek/deepseek-v4.1-flash,groq:openai/gpt-oss-120b`
and `QUALITY_MODELS=google:gemini-3.5-flash-lite,google:gemini-3.8-flash,groq:openai/gpt-oss-120b`.
A model whose provider has no key is skipped (`Settings.keyless`); a chain with no keyed model
is a config error. `scout-quota` lists every model as ready, skipped until a reset, or keyless.

OpenRouter (optional, paid; ChatOpenAI with OpenRouter's base URL, no extra dependency) serves
`deepseek/deepseek-v4.1-flash` with `provider.require_parameters` (only hosts that honour the
JSON schema), `max_tokens` 16K (OpenRouter reserves a request's maximum cost against the
balance: at the 393K default, parallel calls were refused with 402) and reasoning off for
`fast`, low for `quality`. A/B on 13 Dec 2026 (saved postings, 3 runs each, $0.13 in all):
- Extraction, reasoning off: Bangalore 50 of 50 in 11-22s (5 runs), Sweden 10 of 10 in ~8s;
  at effort low it took 19s, 29s, then stalled past 30s. Against Flash-Lite on 44 shared
  Bangalore postings (earlier prompt versions): relevance 0.98, seniority 0.91, work mode and
  stated salary 1.00, skills Jaccard 0.41 (it names different skills; Python still drops any
  the text lacks). Passes as the fast fallback.
- write_brief, reasoning low: Bangalore first try 5 of 5 (8-22s); thin Sweden (6 ads) 0 of 3,
  25-45s (the sample-size rule). Reasoning off: 0 of 3. Fails, so not in QUALITY_MODELS.

| Node | Purpose | First model in the chain |
|---|---|---|
| intake | fast | gemini-3.5-flash-lite |
| plan | fast | gemini-3.5-flash-lite |
| analyse_batch (extraction) | fast | gemini-3.5-flash-lite, 50 postings per call |
| write_brief | quality | gemini-3.5-flash-lite |

Quota ledger (model_quota.py, `.cache/model_quota.sqlite`): a 429 that says when it ends is
recorded: Gemini's daily quota until the next midnight Pacific, otherwise Retry-After or Google's
retryDelay. The model is skipped without a call until then, logged once per run, and listed in
the technical notes. Timeouts and other errors are not recorded: they say nothing about quota.
Groq takes batches in chunks under GROQ_MAX_REQUEST_TOKENS (6000, its free per-minute limit).

Measured on the Gemini free tier with thinking `low` (one call per cell, Adzuna fixture of 50 postings):
- Extraction: Flash took 80.6s @10 and 76.1s @50 (one 503 @25); Flash-Lite took 3.5s @10, 5.6s @25
  and 10.3s @50. Both returned every posting id in order; relevance 49/50 vs 50/50. Lite's skill
  match against Flash@10 was 0.67 to 0.77 (it misses acronyms like LIMS/ERP). The recall rule in the
  extraction prompt and Python skill verification against the posting text address this.
- Intake: Flash took 22-74s per turn and Flash-Lite 1.2-10s, with identical decisions on 4 tricky
  inputs (clear request, ambiguous "Cambridge", remote/senior qualifiers, unsupported country).
  Groq gpt-oss-120b on 13 Dec 2026 (10 calls, the first robustness cases, 20s apart): median
  1.04s, p95 1.49s, 7 of 7 cases parsed as expected; back to back, its free tier refused the
  5th call (tokens per minute). Flash-Lite was out of daily quota, so the paired comparison is
  pending and the chain order is unchanged. Intake's attempt limit is 8s
  (INTAKE_ATTEMPT_TIMEOUT_S): a person waits on it.
- write_brief A/B (13 Dec 2026, 9 recorded searches, same state per pair): Flash-Lite passed every
  check first time in 9 of 9 (2.4-6.1s); Flash failed both attempts in 5 of 5 (the sample-size
  rule), 63-92s each, then ran out of daily quota. Flash-Lite leads the quality chain.
  Stall limits (config.py, enforced on a worker thread in llm.py): each attempt 30s (fast) or
  45s (quality), then the next model, with no SDK retries; each node's model calls end within
  60s; and model time from approval to the brief is capped at 80s, so the worst replay run
  ends in under 90s, in a template brief that lists every attempt. Every model gets one repair
  retry with the validator's problems when its draft breaks a rule (never after a stall).
  Flash's 5 A/B failures hit the sample-size rule, which then misread 'only 19% of postings'
  as a sample-size excuse (fixed 13 Dec 2026); rerun the A/B before reading them as quality.
- Groq is asked for JSON-schema output, not a tool call: gpt-oss-120b invented a 'write_brief'
  tool on real runs, which Groq rejects with a 400.
- Extractions are cached in `.cache/extractions.sqlite`, keyed by (posting id, prompt version,
  model); the version hashes the prompt, schema, role and location. A rerun on the same postings
  makes 0 extraction calls and gives identical figures; the technical notes count the cache hits.

## Web UI (app/streamlit_app.py)
- One compiled graph per process (`st.cache_resource`); each browser session keeps its own thread
  id, pause and state in `session_state`. Pauses render as forms (clarify, approve_plan).
- Web app: no login and no mode switch. The server picks each run's mode (api/service.run_mode):
  live when ALLOW_LIVE_MODE=true, JSearch is enabled with its key and credits are left after
  the reserve, else replay; rechecked on every resume (a live run may drop to saved data, a
  saved-data run never goes live). A live web run serves a real recording first
  (guarded.web_mode, never a synthetic fixture), so only a new search spends a credit.
  Visitor caps (sources/public.py) apply unless OWNER_MODE=true.
- The hosted gallery reads `samples/gallery` (committed by `python -m api.gallery --bake`):
  brief, metrics, trace and posting title/employer/link/age only, never ad text or raw
  responses. /health makes no model or database call (uptime monitors ping it).
- Streamlit: live mode is off unless `ALLOW_LIVE_MODE=true` (default false): a deployed link must not be able
  to spend the job-API budgets. The switch only touches enabled sources.
- Visitor caps (sources/public.py), enforced in GuardedClient because the mode switch is
  process-wide: unless OWNER_MODE=true, a live call needs a permit for its run id from
  `.cache/public_live.sqlite` (PUBLIC_LIVE_MAX_RUNS_PER_DAY=5 per UTC day,
  PUBLIC_LIVE_PER_IP_PER_HOUR=1), only PUBLIC_LIVE_SOURCES go live (Adzuna may not be listed),
  pages per run are capped at PUBLIC_LIVE_MAX_PAGES_PER_RUN=3, and JSEARCH_RESERVED_CREDITS=60
  are never spent. A run without a permit is served recordings, else cache, never a call.
- Replay library (sources/library.py), read from the recordings' own query records: the
  sidebar lists every recorded search; approve_plan's payload says which planned titles are
  recorded and, with none, offers the closest recordings (role, then city, country, level)
  with the plan edits that replay them exactly. A fetch where every source was a replay miss
  sets `nothing_recorded`, and the stop notice says the search was not recorded (reason
  not_recorded), never that it ran. In replay mode, suggestions are recorded searches only.
- The stepper reads the node history (progress events): steps that ran are done, the running
  or paused step is current, steps passed over or after a stop are skipped.
- A run folder holds brief.md, brief.json, metrics.json, evidence.json, transcript.json and trace.json; the UI
  shows a finished run and a saved one through the same `RunRecord`.
- No bare strings at module level in the app script: Streamlit's magic writes them on the page.
- Tests: `tests/test_ui.py` (logic) and `tests/test_streamlit_app.py` (AppTest, scripted models).

## Coding conventions
- Nodes are plain functions `def node(state: ScoutState) -> dict` returning only changed keys.
- Type hints everywhere, small functions, docstring on every node explaining WHY it exists.
- Logging via `logging`, not print (except cli.py).
- Every node reports progress with `scout.progress.report(node, message)` (LangGraph custom stream).
- Each new module gets a test. Run `pytest -q` before every commit.
- Conventional, meaningful commit messages: `feat(graph): add clarify interrupt and resume`.

## Working style for the AI assistant
- Build one node at a time; after each, run it and show me the output.
- After writing any non-trivial piece, explain it to me in 5 bullet points so I can defend it in a live interview.
- Ask before adding a dependency not listed above.
## Conversation workspace

- FastAPI serves the Next.js App Router static export. Keep Streamlit and the CLI on
  the same compiled graph and runner. Keep all numeric projections in Python.
- The browser sends a pause id, never a graph config. SQLite associates events,
  approvals and prior runs with the browser profile. Resume streams after the saved
  cursor. A refinement reads the specifically selected parent from the Store.
- The public image ships only synthetic fixtures and no secrets. Sample previews
  are offline. Real recordings and run files stay out of the build context.
- Keep a single worker with durable SQLite storage for metered use. The web source
  override is request-local. Adzuna always replays. Recheck the live switch on resume.
- Test with pytest, npm --prefix web test, npm --prefix web run check and docker build .
