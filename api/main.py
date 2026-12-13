"""Single-worker same-origin API. Mount the static export last so it cannot hide API routes."""

import asyncio
import hashlib
import json
import logging
import re
import secrets
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from scout import memory
from scout.config import ConfigError, SourceMode, get_settings, get_ui_settings
from scout.durable import durable_graph
from scout.ui import runner

from . import owner
from .gallery import catalog, entry, load
from .journal import Journal
from .service import admit, check_edits, execute, resume
from .web import (
    cache_control,
    configure_json_logs,
    content_security_policy,
    run_id,
    security_headers,
)

log = logging.getLogger("api")
RUN_PATH = re.compile(r"^/runs/([a-f0-9]{32})(?:/|$)")
"""Requests about one run: their log lines carry its id."""


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    request: str = Field(min_length=1, max_length=800)
    mode: SourceMode = "replay"
    previous: str | None = None
    remember: bool = False


class Passcode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passcode: str = Field(min_length=1, max_length=200)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pause_id: str
    remember: bool = False
    value: list[str] | dict[str, Any] | Literal["approve", "cancel", "retry", "stop"]


def visitor(request: Request) -> str:
    return hashlib.sha256(
        (request.client.host if request.client else "unknown").encode()
    ).hexdigest()


def create_app(root: Path = Path(".cache"), static: Path = Path("web/out")) -> FastAPI:
    """The workspace API and its static export, from one process (see docs/deployment.md)."""
    ui = get_ui_settings()
    if ui.log_format == "json":
        configure_json_logs()
    docs = ui.expose_docs
    app = FastAPI(
        title="Talent Market Scout",
        version="1.0",
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    db = Journal(root / "api.sqlite")
    store = memory.open_store(root / "memory.sqlite")
    headers = security_headers(content_security_policy(static) if static.is_dir() else "")

    @lru_cache(maxsize=1)
    def graph() -> Any:
        return durable_graph(root)

    @app.middleware("http")
    async def session(request: Request, call_next: Any) -> Any:
        if (
            request.method not in {"GET", "HEAD"}
            and request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"detail": "Use the workspace to make this request."}, 403)
        length = request.headers.get("content-length", "0")
        if not length.isdecimal() or len(length) > 6 or int(length) > 16384:
            return JSONResponse({"detail": "Request is too large."}, 413)
        token = request.cookies.get("scout") or secrets.token_hex(32)
        request.state.user = hashlib.sha256(token.encode()).hexdigest()
        request.state.owner = owner.verify(request.cookies.get(owner.COOKIE), ui.owner_token)
        match = RUN_PATH.match(request.url.path)
        run = run_id.set(match.group(1) if match else None)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            if not request.url.path.startswith("/_next/"):
                elapsed = (time.perf_counter() - started) * 1000
                log.info(
                    "%s %s %s %.0fms",
                    request.method,
                    request.url.path,
                    response.status_code,
                    elapsed,
                )
        finally:
            run_id.reset(run)
        if not request.cookies.get("scout") and not request.url.path.startswith("/_next/"):
            response.set_cookie(
                "scout",
                token,
                httponly=True,
                samesite="lax",
                secure=request.url.scheme == "https",
                max_age=2592000,
            )
        response.headers.update(headers)
        response.headers["Cache-Control"] = cache_control(request.url.path)
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        """For the container, the host and an uptime monitor pinging every few minutes: the
        process answers. No model, job source or database call, so it stays cheap and fast."""
        return {"status": "ok"}

    @app.post("/owner")
    def unlock(body: Passcode, request: Request, response: Response) -> dict[str, bool]:
        """Only wrong passcodes count toward the limit; the refusal is the same whether or not
        OWNER_TOKEN is set, so the page never says if an owner exists."""
        attempts = visitor(request) + ":owner"
        db.limit(attempts, owner.ATTEMPTS, owner.WINDOW_S)
        if ui.owner_token is None or not owner.matches(body.passcode, ui.owner_token):
            raise HTTPException(401, owner.WRONG)
        db.forgive(attempts)
        response.set_cookie(
            owner.COOKIE,
            owner.issue(ui.owner_token),
            max_age=owner.TTL_S,
            httponly=True,
            secure=True,
            samesite="strict",
        )
        return {"owner": True}

    @app.delete("/owner")
    def lock(response: Response) -> dict[str, bool]:
        response.delete_cookie(owner.COOKIE, httponly=True, secure=True, samesite="strict")
        return {"owner": False}

    @app.exception_handler(ConfigError)
    async def configuration(request: Request, exc: ConfigError) -> JSONResponse:
        return JSONResponse(
            {"detail": "Check .env.example for model keys or open a sample."},
            503,
        )

    @app.exception_handler(sqlite3.Error)
    async def storage(request: Request, exc: sqlite3.Error) -> JSONResponse:
        return JSONResponse({"detail": "Storage is unavailable. Please try again shortly."}, 503)

    @app.get("/samples")
    def samples(request: Request) -> dict[str, Any]:
        try:
            get_settings()
            configured = True
        except ConfigError:
            configured = False
        return {
            "live": request.state.owner,
            "configured": configured,
            "samples": [entry(s) for s in catalog().values()],
        }

    @app.get("/samples/{key}")
    def sample(key: str, request: Request) -> dict[str, Any]:
        db.limit(visitor(request) + ":sample", 60)
        item = catalog().get(key)
        if not item:
            raise HTTPException(404, "Recording not found.")
        try:
            return load(item)
        except (ValueError, OSError) as exc:
            raise HTTPException(
                422, "This recording cannot be read. Choose another sample."
            ) from exc

    @app.get("/prefs")
    def preferences(request: Request) -> dict[str, Any]:
        return memory.profile(store, request.state.user)

    @app.delete("/prefs")
    def reset(request: Request) -> dict[str, Any]:
        db.limit(visitor(request))
        return memory.profile(store, request.state.user, True)

    @app.delete("/prefs/{space}")
    def remove(
        space: Literal["prefs", "clarifications"], key: str, request: Request
    ) -> dict[str, Any]:
        db.limit(visitor(request))
        memory.forget(store, request.state.user, space, key)
        return memory.profile(store, request.state.user)

    @app.post("/runs", status_code=202)
    def start(body: Start, request: Request, tasks: BackgroundTasks) -> dict[str, str]:
        user, ip, key = request.state.user, visitor(request), uuid4().hex
        db.limit(ip)
        payload = runner.start(body.request)
        payload["remember"] = body.remember and not body.previous
        if body.previous:
            last = db.get(body.previous, user)
            if last["state"] != "complete" or not store.get(("followups", user), body.previous):
                raise HTTPException(409, "Choose a finished brief to refine.")
            payload["parent_run"] = body.previous
        admit(body.mode, request.state.owner)
        compiled = graph()
        db.create(key, user, body.mode, body.request)
        tasks.add_task(execute, compiled, db, key, user, body.mode, payload)
        return {"id": key}

    @app.post("/runs/{key}/recordings")
    def check(key: str, body: Reply, request: Request) -> dict[str, Any]:
        """Validate a draft plan without consuming its interrupt or reserving credits."""
        row = db.get(key, request.state.user)
        if row["pause"] != body.pause_id:
            raise HTTPException(409, "The plan is no longer active.")
        return {
            "recordings": check_edits(
                graph(), key, request.state.user, body.pause_id, body.value, row["mode"]
            )
        }

    @app.post("/runs/{key}/resume", status_code=202)
    def respond(key: str, body: Reply, request: Request, tasks: BackgroundTasks) -> dict[str, Any]:
        user, ip = request.state.user, visitor(request)
        db.limit(ip)
        row = db.get(key, user)
        if row["pause"] != body.pause_id:
            raise HTTPException(409, "That pause is no longer active.")
        if body.value == "cancel":
            db.claim(key, body.pause_id)
            db.publish(key, {"type": "cancelled"})
            return {"id": key, "cancelled": True}
        admit(row["mode"], request.state.owner)
        payload = resume(graph(), key, user, body.pause_id, body.value, row["mode"], body.remember)
        db.claim(key, body.pause_id)
        db.publish(key, {"type": "answer", "value": body.value})
        tasks.add_task(execute, graph(), db, key, user, row["mode"], payload)
        return {"id": key}

    @app.get("/runs/{key}")
    def read(key: str, request: Request) -> dict[str, Any]:
        row = db.get(key, request.state.user)
        # Keep the cursor and job state from the same snapshot, even if a pause arrives now.
        history = [(seq, event) for seq, event in db.since(key) if seq <= row["cursor"]]
        return {
            "id": key,
            "mode": row["mode"],
            "history": [r for _, r in history if r["type"] in ("request", "pause", "answer")],
            "status": row["state"],
            "title": next(
                (e["title"] for _, e in reversed(history) if e["type"] == "parsed"), None
            ),
            "cursor": row["cursor"],
            "partial": next((e for _, e in reversed(history) if e["type"] == "metrics"), None)
            if row["state"] == "running"
            else None,
            "trace": [r for _, r in history if r["type"] == "trace"],
            **(json.loads(row["result"] or "null") or {}),
        }

    @app.get("/runs/{key}/events")
    async def events(key: str, request: Request, after: int = 0) -> StreamingResponse:
        db.get(key, request.state.user)
        offset = request.headers.get("last-event-id", str(after))
        if not offset.isdecimal() or len(offset) > 18:
            raise HTTPException(422, "Invalid event cursor.")

        async def stream() -> Any:
            seq = int(offset)
            idle = 0
            while not await request.is_disconnected():
                batch = await asyncio.to_thread(db.since, key, seq)
                for seq, item in batch:
                    yield f"id: {seq}\ndata: {json.dumps(item)}\n\n"
                if batch and batch[-1][1]["type"] in {"complete", "pause", "failed", "cancelled"}:
                    return
                if (
                    not batch
                    and db.get(key, request.state.user)["state"] != "running"
                    and not db.since(key, seq)
                ):
                    return
                idle += 1
                if idle % 50 == 0:
                    yield ": connected\n\n"
                await asyncio.sleep(0.2)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    if static.is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="workspace")
    return app
