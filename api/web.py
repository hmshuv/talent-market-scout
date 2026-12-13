"""Production HTTP behaviour: security headers, cache policy and structured JSON logs.

Why: the workspace is served to the public from one process. Headers stop it being framed or
sniffed, hashed CSP lets exactly the export's own inline scripts run, built assets are cached
for a year because their names change with their content, and logs are one JSON object per
line with the run id so a failed run can be found in a log search.
"""

import base64
import hashlib
import json
import logging
import re
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

run_id: ContextVar[str | None] = ContextVar("run_id", default=None)
"""The run a log line belongs to: set by the API for a request on /runs/{id} and by the
worker that executes the run, so every line of one run shares it."""

IMMUTABLE = "public, max-age=31536000, immutable"
"""Next's build assets are content-hashed: a changed file gets a new name, so caching the old
name for a year is safe and saves every repeat visit a download."""
SHARED_ASSETS = ("/icon.svg", "/opengraph-image.png")
"""Stable names for link previews and the tab icon: cached for a day, not forever."""
INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.DOTALL)
PERMISSIONS = "camera=(), microphone=(), geolocation=(), payment=(), usb=(), interest-cohort=()"
"""The workspace needs none of these powerful features, so no page or embed may ask."""


def inline_script_hashes(static: Path) -> list[str]:
    """CSP sources for every inline script in the static export. Next inlines its page data
    as scripts; hashing them admits exactly those, where 'unsafe-inline' would admit any."""
    hashes = set()
    for page in static.rglob("*.html"):
        for body in INLINE_SCRIPT.findall(page.read_text(encoding="utf-8")):
            digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
            hashes.add(f"'sha256-{digest}'")
    return sorted(hashes)


def content_security_policy(static: Path) -> str:
    """Same-origin everything. Styles allow inline attributes because charts position marks
    with style attributes computed in Python; scripts never run inline unless hashed."""
    scripts = " ".join(["'self'", *inline_script_hashes(static)])
    return "; ".join(
        [
            "default-src 'self'",
            f"script-src {scripts}",
            "style-src 'self' 'unsafe-inline'",
            "img-src 'self' data:",
            "font-src 'self'",
            "connect-src 'self'",
            "object-src 'none'",
            "base-uri 'self'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ]
    )


def security_headers(policy: str) -> dict[str, str]:
    return {
        "Content-Security-Policy": policy,
        "X-Frame-Options": "DENY",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "same-origin",
        "Permissions-Policy": PERMISSIONS,
    }


def cache_control(path: str) -> str:
    """Immutable for hashed build assets, a day for stable shared assets, and nothing kept
    for pages and API answers, which carry one visitor's runs."""
    if path.startswith("/_next/static/"):
        return IMMUTABLE
    if path in SHARED_ASSETS:
        return "public, max-age=86400"
    return "private, no-store"


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, message, run id and any traceback."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "run_id": run_id.get(),
        }
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def configure_json_logs(level: int = logging.INFO) -> None:
    """Route the root logger, and uvicorn's server log through it, to one JSON handler on
    stderr. uvicorn's access log is left as configured: the app logs each request itself,
    with its run id, and the container turns the access log off."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = True
