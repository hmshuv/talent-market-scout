# Sample: Engineer, Texas

**Request:** "Engineer, Texas"

## Questions and answers

- **Which role should we research? Software Engineer · Civil Engineer · Mechanical Engineer · Electrical Engineer** (role) → "Software Engineer"
- **Whole state, or a specific city?** (location) → "Whole state"

## Plan

Approved as proposed: 'software engineer', 'software developer' in Texas (region, US), posted in the last 30 days.
Plan edits: none.

## Postings

- 145 fetched, 145 distinct; 134 name the role's key word in their title; 145 are this role on reading the ad.
- Distinct postings by source: 100 Adzuna, 45 JSearch.
- Adzuna lists 3971 ads for the query (its own total).
- Searches:
  - 'software engineer' in Texas, US, posted in the last 30 days: 77 postings (Adzuna 50, JSearch 27)
  - 'software developer' in Texas, US, posted in the last 30 days: 68 postings (Adzuna 50, JSearch 18)

## Run

- Job API credits spent: Adzuna 2 call(s), JSearch 5 page(s), fetched live 2026-12-13T09:58:14Z (OWNER_MODE=true; caps 2 Adzuna calls and 5 JSearch pages per run).
- Live run time: 48.1s from request to brief (39.0s after plan approval).
- The live run's analysis was degraded: Gemini Flash-Lite answered 503 (high demand) and Groq hit its tokens-per-minute limit, so 118 of 145 postings went unanalysed. The analysis was re-run from the recorded responses of that live fetch, spending no credits: 4.8s request to brief (3.7s after approval).
- Models used (calls): google:gemini-3.5-flash-lite ×3.

## Reviewer notes

- Every figure in brief.md matches brief.json and its evidence ids: 110 of 145 = 76% fresh; 28 of 145 (19%) state pay; 46 of 63 that state a level are senior (73%); the top five employers hold 41 postings (28%).
- Pay comes from 28 stated salaries, widely spread (IQR/median 0.59). Only 19% of ads state pay, so it is Low confidence, skewed toward senior roles and marked as a rough guide. "Based on only 28 salaries" reads oddly at 28; the caveat comes from the 19% coverage, not the count.
- Where competitors advertise: 45 of the 145 ads (all JSearch) name their job board, and the other 100 came through Adzuna (45 + 100 = 145). Indeed (20%) leads, below the 25% channel-tip threshold, so no channel tip fires.
- Relevance is generous: 19 DataAnnotation 'AI Trainer (part-time work from home)' ads were kept as Software Engineer. They make DataAnnotation the top employer and add to volume and freshness. None of them is among the 28 salaries.
- The outlook is Favourable on a score that weighs Adzuna's 3,971 listed ads and a wide pay spread above high freshness. The reason names both directions, and candidate supply is not observable.
- Adzuna can list one ad once per city (two IBM 'Confluent - Staff Software Engineer' ads with different ids). Duplicates are removed only across sources, by design, so such pairs count twice.

## Files

- `brief.md`: the client brief; `brief.json`: the same, structured, with evidence ids.
- `transcript.json`: questions asked, approved plan, plan edits, searches, technical notes.

Postings come from the Adzuna and JSearch APIs (Jobs by [Adzuna](https://www.adzuna.com)). Raw responses and full descriptions are not included.
