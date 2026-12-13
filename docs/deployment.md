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

1. Connect the reviewed repository revision in Render and create a Web Service.
2. Choose Docker, the root Dockerfile, one Free instance, and health check path
   `/health`. Leave the start command blank. The image reads Render's `PORT`.
3. Set `SITE_URL` to the service's public address (for example
   `https://talent-market-scout.onrender.com`). Render passes it to the build, so link
   previews in chat apps and social posts load the Open Graph image.
4. Keep `ALLOW_LIVE_MODE=false`, `OWNER_MODE=false`, `ADZUNA_MODE=replay` and
   `JSEARCH_MODE=replay`. Do not enter model keys or job keys. Replay blocks job
   calls, but an interactive analysis with keys can still spend model quota.
5. Open `/samples`. Verify both `live` and `configured` are false. Open a sample
   in the browser and check the evidence links and both downloads.

Never publish the local recordings or copy a local environment file into an image.
The container ignores forwarded addresses. Behind a proxy, visitors can share the
proxy's rate limit. For a private installation allowing JSearch, use persistent
storage, a trusted ingress and one ledger for every consumer of that key. An empty
ledger cannot know about credits used elsewhere. The API admits runs before work
starts, including runs later cancelled. It keeps Adzuna in replay.
