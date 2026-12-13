# Serving Talent Market Scout

## Local image

From the repository root, run

```sh
docker build -t talent-market-scout .
docker run --rm -p 127.0.0.1:8000:8000 talent-market-scout
```

Open [the workspace](http://127.0.0.1:8000) and choose **Samples**. This image ships
only synthetic postings. The gallery reads saved full-pipeline reports and traces.
Serving them needs no provider credentials. Prepare private recordings with
`uv run python -m api.gallery` before mounting the directory. Static fonts are fetched at build time.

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

## Free public preview

Choose a [Render free web service](https://render.com/docs/free) for the keyless
gallery. It supports [Docker](https://render.com/docs/docker), serves HTTPS and
uses the same image as local development. Free instances sleep after 15 idle minutes,
can take about a minute to wake and lose local changes at spin-down. The workspace
shares 750 free instance hours per month. This is suitable for a public sample,
not durable interviews or metered live runs.

`render.yaml` is a Blueprint for exactly this service: Docker, free plan, `/health`,
both sources in replay, live mode and visitor live runs off, model pacing caps on.

1. In the Render dashboard choose **New > Blueprint**, connect GitHub and pick
   `hmshuv/talent-market-scout`, branch `main`. Render reads `render.yaml`.
2. When asked for the `sync: false` values, set `SITE_URL` to the service address
   (`https://talent-market-scout.onrender.com`, or the name Render assigns). Leave
   `GOOGLE_API_KEY` and `GROQ_API_KEY` empty for a keyless gallery that can spend nothing.
   Add them only to allow visitors' replay analyses, which spend model quota.
3. Choose **Apply**. The first build takes several minutes. `autoDeploy` is off, so later
   commits deploy only from **Manual Deploy > Deploy latest commit**.
4. Open `/health` (`{"status":"ok"}`) and `/samples`: `live` and `configured` are false
   without keys. Open the sample and check the evidence links and both downloads.
5. If `SITE_URL` changed after the first build, redeploy so link previews use it.

Never publish the local recordings or copy a local environment file into an image.
The container ignores forwarded addresses. Behind a proxy, visitors can share the
proxy's rate limit. For a private installation allowing JSearch, use persistent
storage, a trusted ingress and one ledger for every consumer of that key. An empty
ledger cannot know about credits used elsewhere. The API admits runs before work
starts, including runs later cancelled. It keeps Adzuna in replay.
