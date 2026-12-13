# Serving Talent Market Scout

## Local image

From the repository root, run

```sh
docker build -t talent-market-scout .
docker run --rm -p 127.0.0.1:8000:8000 talent-market-scout
```

Open [the workspace](http://127.0.0.1:8000) and choose **Sample runs**. The image ships the
baked gallery (`samples/gallery`: each sample's brief, metrics, trace and posting links, with
no ad text) and synthetic postings for replay, never raw recordings. Serving the gallery needs
no provider credentials. `uv run python -m api.gallery` builds samples from local recordings;
`--bake` copies the servable ones into `samples/gallery`. Static fonts are fetched at build time.

For private analysis with models, export the model keys in your shell first. This
command passes only those two keys and mounts the local recordings read-only.

```sh
docker run --rm -p 127.0.0.1:8000:8000 -e GOOGLE_API_KEY -e GROQ_API_KEY \
  -v "$PWD/fixtures/live:/srv/scout/fixtures/live:ro" \
  -v scout-cache:/srv/scout/.cache -v scout-runs:/srv/scout/runs talent-market-scout
```

Keep the volumes private. The cache contains checkpoint, event, rate-limit and
memory databases. Browser cookies identify individual histories. Clearing cookies
loses access to those histories. A paused run survives a restart with the same
volumes. A process interrupted during computation reports failure on restart.
Run one Uvicorn worker and one replica. A second instance would need a shared
job queue and shared admission ledger.

## Hosted on Render (free plan)

One Docker container on a [Render free web service](https://render.com/docs/free), built from
`render.yaml`. No user accounts: a search already recorded opens from its recording, and any
other search calls JSearch live within the visitor caps. Free instances sleep after 15 idle
minutes, take up to a minute to wake, and lose their disk at every restart or deploy, which
also resets the visitor-cap ledger and the JSearch call count.

### 1. Sign up with your personal GitHub

1. On github.com, sign out of any work account and sign in as **hmshuv**: Render authorises
   whichever GitHub account the browser is signed in to.
2. Open [dashboard.render.com](https://dashboard.render.com), choose **GitHub** to sign up and
   approve Render's GitHub app for **Only select repositories**: `talent-market-scout`.

### 2. Deploy the blueprint

1. In the dashboard choose **New > Blueprint**, pick `hmshuv/talent-market-scout`, branch
   `main`. Render reads `render.yaml`: one Docker web service, free plan, health check `/health`.
2. Render asks for every `sync: false` value; set them as below, then choose **Apply**.
   The first build takes several minutes. `autoDeploy` is off: later commits go live from
   **Manual Deploy > Deploy latest commit**.

### 3. Environment variables

| Variable | Set to | Why |
|---|---|---|
| `SITE_URL` | `https://<service>.onrender.com` | Absolute link-preview URLs. Redeploy if it changes. |
| `GOOGLE_API_KEY` | your Gemini key | First model in both chains. |
| `GROQ_API_KEY` | your Groq key | Fallback when Gemini is busy or out of quota. |
| `OPENROUTER_API_KEY` | an OpenRouter key with a credit limit | Optional, paid (about a cent a run): reads requests and ads when Gemini is out. Create a separate key for Render with a limit (OpenRouter **Keys > Create**, e.g. $2), since every visitor's search can use it. |
| `JSEARCH_API_KEY` | your OpenWeb Ninja key | Live search for anything not recorded, within the visitor caps. Unset, every search uses saved data. |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | your Adzuna keys | Kept for completeness: the web app always replays Adzuna. |
| `ALLOW_LIVE_MODE` | `true` (preset) | New searches call JSearch live; recorded ones open from their recording. `false` serves saved data only. |
| `LLM_REQUESTS_PER_MINUTE` | `10` (preset) | Pacing under the free model tiers. |
| `LLM_MAX_CONCURRENT_CALLS` | `2` (preset) | Parallel analysis batches cannot burst the free tiers. |
| `FAST_MODELS`, `QUALITY_MODELS` | preset | The model chains; a model whose key is missing is skipped. |

The presets also keep `OWNER_MODE=false` and the visitor caps at 5 live runs a day and 3
JSearch pages a run (the per-address cap is set to 5 too: behind Render's proxy every visitor
shares one address); the last 60 JSearch credits are never spent by
visitors. `ADZUNA_MODE` and `JSEARCH_MODE` stay `replay` for the command line; the web app
picks each run's mode itself. Without model keys the gallery still works and new searches are refused.

### 4. Check it

Open `/health` (`{"status":"ok"}`, no model or database call) and the workspace. The gallery
lists the baked samples (`samples/gallery`: briefs, metrics, traces and posting links; no ad
text or raw responses), so it works after every restart. The header reads **Live data ·
JSearch** when live search is on. Search for something not in the gallery: the run notes list
the JSearch pages it fetched. After the day's 5 live searches, new searches use saved data
and say why; raise `PUBLIC_LIVE_MAX_RUNS_PER_DAY` (and `PUBLIC_LIVE_PER_IP_PER_HOUR` with it)
for a busy review day, at up to 3 credits a run.

The JSearch call ledger lives on the container's disk, which a free instance loses at every
restart: after a restart it starts from zero and cannot know about earlier calls this month.
Check the remaining credits in the OpenWeb Ninja dashboard before a long live session.

### 5. Keep it awake (optional)

A free uptime monitor stops the instance sleeping between visits. In
[UptimeRobot](https://uptimerobot.com) (free plan) choose **New monitor > HTTP(s)**, URL
`https://<service>.onrender.com/health`, interval **10 minutes**, and an email alert contact.
`/health` touches no model or database, so each ping is free. A service awake all month uses
about 744 of the workspace's 750 free instance hours, so keep only this one free service awake.

Never publish the local recordings or copy a local environment file into an image.
The container ignores forwarded addresses. Behind a proxy, visitors can share the
proxy's rate limit. For a private installation allowing JSearch, use persistent
storage, a trusted ingress and one ledger for every consumer of that key. An empty
ledger cannot know about credits used elsewhere. The API admits runs before work
starts, including runs later cancelled. It keeps Adzuna in replay.
