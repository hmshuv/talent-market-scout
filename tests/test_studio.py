"""LangGraph Studio entry point and the generated diagram: same graph, replay only, offline."""

import importlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from scout import diagram
from scout.graph import build_graph

ROOT = Path(__file__).parent.parent


def _shape(graph: Any) -> tuple[set[str], set[tuple[str, str, bool]]]:
    drawn = graph.get_graph()
    edges = {(e.source, e.target, e.conditional) for e in drawn.edges}
    return set(drawn.nodes), edges


@pytest.mark.usefixtures("valid_env")
def test_studio_serves_the_apps_graph_in_replay_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """A .env set to live must not reach Studio: the module pins replay before settings load."""
    for name in ("ADZUNA_MODE", "JSEARCH_MODE"):
        monkeypatch.setenv(name, "live")
    for name in ("ALLOW_LIVE_MODE", "OWNER_MODE"):
        monkeypatch.setenv(name, "true")
    from scout import studio

    studio = importlib.reload(studio)
    assert {name: os.environ[name] for name in studio.REPLAY_ONLY} == studio.REPLAY_ONLY
    assert set(studio.REPLAY_ONLY.values()) == {"replay", "false"}
    assert _shape(studio.graph) == _shape(build_graph())
    assert studio.graph.checkpointer is None, "the dev server supplies its own"


def test_langgraph_json_points_at_the_studio_graph_and_holds_no_secrets() -> None:
    config = json.loads((ROOT / "langgraph.json").read_text())
    assert config["graphs"] == {"scout": "./src/scout/studio.py:graph"}
    assert config["env"] == ".env"
    assert not any("KEY" in key or "TOKEN" in key for key in json.dumps(config).split('"'))


@pytest.mark.usefixtures("valid_env")
def test_diagram_writes_mermaid_and_png(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "langchain_core.runnables.graph.Graph.draw_mermaid_png", lambda self: b"\x89PNG"
    )
    assert diagram.draw(tmp_path) == tmp_path / "graph.png"
    text = (tmp_path / "graph.mmd").read_text()
    assert "approve_plan -.-> fetch" in text
    assert "merge -.-> analysis_failed" in text


@pytest.mark.usefixtures("valid_env")
def test_diagram_keeps_the_mermaid_text_when_rendering_is_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(self: object) -> bytes:
        raise ConnectionError("mermaid.ink unreachable")

    monkeypatch.setattr("langchain_core.runnables.graph.Graph.draw_mermaid_png", offline)
    assert diagram.draw(tmp_path) is None
    assert (tmp_path / "graph.mmd").exists()
    assert not (tmp_path / "graph.png").exists()
