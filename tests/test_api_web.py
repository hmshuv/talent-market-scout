"""Production HTTP behaviour: health, headers, cache policy, compression, docs and JSON logs."""

import base64
import hashlib
import json
import logging
from pathlib import Path

import pytest
from api.main import create_app
from api.web import JsonFormatter, cache_control, content_security_policy, run_id
from fastapi.testclient import TestClient

from scout.config import get_ui_settings

PAGE = '<html><script src="/_next/a.js"></script><script>self.__next_f.push([1])</script></html>'


@pytest.fixture
def static(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    (out / "_next" / "static").mkdir(parents=True)
    (out / "index.html").write_text(PAGE)
    (out / "_next" / "static" / "app.js").write_text("x" * 4000)
    return out


@pytest.fixture
def client(static: Path, tmp_path: Path):
    with TestClient(create_app(tmp_path / "cache", static)) as c:
        yield c


def test_health_answers_without_models_or_sources(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_every_response_carries_the_security_headers(client: TestClient) -> None:
    for path in ("/", "/health", "/samples"):
        headers = client.get(path).headers
        assert "frame-ancestors 'none'" in headers["content-security-policy"]
        assert headers["x-frame-options"] == "DENY"
        assert headers["x-content-type-options"] == "nosniff"
        assert "camera=()" in headers["permissions-policy"]


def test_the_policy_admits_exactly_the_exports_inline_scripts(static: Path) -> None:
    digest = base64.b64encode(hashlib.sha256(b"self.__next_f.push([1])").digest()).decode()
    policy = content_security_policy(static)
    assert f"script-src 'self' 'sha256-{digest}'" in policy
    assert "unsafe-inline" not in policy.split("script-src")[1].split(";")[0]


def test_hashed_assets_are_immutable_and_pages_are_not_cached(client: TestClient) -> None:
    asset = client.get("/_next/static/app.js", headers={"accept-encoding": "gzip"})
    assert asset.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert asset.headers["content-encoding"] == "gzip"
    assert client.get("/").headers["cache-control"] == "private, no-store"
    assert cache_control("/opengraph-image.png") == "public, max-age=86400"


def test_docs_are_hidden_unless_exposed(static: Path, tmp_path: Path, monkeypatch) -> None:
    with TestClient(create_app(tmp_path / "a", static)) as hidden:
        assert hidden.get("/openapi.json").status_code == 404
        assert hidden.get("/docs").status_code == 404
    monkeypatch.setenv("EXPOSE_DOCS", "true")
    get_ui_settings.cache_clear()
    with TestClient(create_app(tmp_path / "b", static)) as shown:
        assert shown.get("/openapi.json").json()["info"]["title"] == "Talent Market Scout"
        assert shown.get("/docs").status_code == 200
    get_ui_settings.cache_clear()


def test_json_log_lines_carry_the_run_id() -> None:
    record = logging.LogRecord("api", logging.INFO, __file__, 1, "GET %s", ("/runs",), None)
    token = run_id.set("a" * 32)
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        run_id.reset(token)
    assert line["run_id"] == "a" * 32
    assert (line["level"], line["logger"], line["message"]) == ("INFO", "api", "GET /runs")
    assert json.loads(JsonFormatter().format(record))["run_id"] is None
