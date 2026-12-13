FROM node:22-bookworm-slim AS frontend
# The public address, so link previews get an absolute image URL (docker build --build-arg).
ARG SITE_URL=http://localhost:8000
ENV NEXT_TELEMETRY_DISABLED=1 SITE_URL=$SITE_URL
WORKDIR /web
COPY web/package*.json ./
RUN npm ci --no-audit --no-fund
COPY web/*.mjs web/tsconfig.json ./
COPY web/app/ app/
COPY web/public/ public/
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.12.1 AS uv
FROM python:3.12-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /srv/scout
ENV PATH="/srv/scout/.venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    ALLOW_LIVE_MODE=false OWNER_MODE=false JSEARCH_MODE=replay ADZUNA_MODE=replay \
    PORT=8000 OPENBLAS_NUM_THREADS=1 LOG_FORMAT=json EXPOSE_DOCS=false
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev --no-cache
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache && \
    useradd -m -u 10001 scout && mkdir -p .cache runs fixtures/live && \
    chown -R scout:scout .cache runs fixtures/live
COPY api/ api/
COPY tests/fixtures/ tests/fixtures/
# The baked gallery: briefs, metrics, traces and posting links; no ad text or raw responses.
COPY samples/gallery/ samples/gallery/
COPY --from=frontend /web/out web/out
USER scout
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health', timeout=3)"
# The app logs each request as JSON with its run id, so uvicorn's access log is off.
CMD ["sh","-c","exec uvicorn api.main:create_app --factory --host 0.0.0.0 --port $PORT --no-proxy-headers --no-access-log"]
