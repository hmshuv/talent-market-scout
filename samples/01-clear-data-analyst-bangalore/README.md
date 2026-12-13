# Sample: Data Analyst, Bangalore

**Request:** "Data Analyst, Bangalore"

## Questions and answers

None: the request was clear, so it went straight to the search plan.

## Plan

Approved as proposed: 'data analyst', 'business intelligence analyst' in Bangalore (city, IN), posted in the last 30 days.
Plan edits: none.

## Postings

- 109 fetched, 107 distinct (1 returned by more than one search, 1 cross-source duplicate); 87 name the role's key word in their title; 96 are this role on reading the ad.
- Distinct postings by source: 64 Adzuna, 43 JSearch.
- Adzuna lists 201 ads for the query (its own total).
- Searches:
  - 'data analyst' in Bangalore, India, posted in the last 30 days: 76 postings (Adzuna 50, JSearch 26)
  - 'business intelligence analyst' in Bangalore, India, posted in the last 30 days: 33 postings (Adzuna 16, JSearch 17)

## Run

- Job API credits spent: Adzuna 2 call(s), JSearch 5 page(s), fetched live 2026-12-13T09:54:12Z (OWNER_MODE=true; caps 2 Adzuna calls and 5 JSearch pages per run).
- Live run time: 49.1s from request to brief (47.4s after plan approval).
- The live run's analysis was degraded: Gemini Flash-Lite answered 503 (high demand) and Groq hit its tokens-per-minute limit, so 54 of 107 postings went unanalysed. The analysis was re-run from the recorded responses of that live fetch, spending no credits: 22.0s request to brief (20.3s after approval).
- Models used (calls): google:gemini-3.5-flash-lite ×3, groq:openai/gpt-oss-120b ×1.

## Reviewer notes

- Every figure in brief.md matches brief.json and its evidence ids: 66 of 96 = 69% fresh; 6 + 90 = 96 for pay disclosure; 23 of 33 that state a level are senior (70%); the top five employers hold 16 postings (17%).
- Pay comes from 6 stated salaries. It is labelled directional, Low confidence and skewed toward senior roles in the summary, the recommendations and the evidence.
- Relevance is generous: the model kept 96 postings while 87 name the role's key word in their title. Some of the 9 others are Business Analyst or BI Engineer roles. They count toward volume and employers.
- The brief was worded by Groq: Gemini Flash-Lite failed during the re-analysis, so the chain fell back, as the technical notes record.

## Files

- `brief.md`: the client brief; `brief.json`: the same, structured, with evidence ids.
- `transcript.json`: questions asked, approved plan, plan edits, searches, technical notes.

Postings come from the Adzuna and JSearch APIs (Jobs by [Adzuna](https://www.adzuna.com)). Raw responses and full descriptions are not included.
