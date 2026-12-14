"""python -m scout.diagram: draw docs/graph.png (and docs/graph.mmd) from the compiled graph.

Why: a hand-drawn diagram drifts from the code; this one is generated from build_graph(),
so every node, conditional route and pause point is the one that runs. The Mermaid text is
written first and needs no network; the PNG is rendered by mermaid.ink (LangGraph's default),
so offline the run keeps the text and says the image was not drawn.
"""

import logging
import sys
from pathlib import Path

from scout.graph import build_graph

logger = logging.getLogger(__name__)
DOCS = Path("docs")


def draw(folder: Path = DOCS) -> Path | None:
    """Write graph.mmd, then graph.png when it can be rendered; return the PNG path or None."""
    graph = build_graph().get_graph()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "graph.mmd").write_text(graph.draw_mermaid())
    try:
        png = graph.draw_mermaid_png()
    except Exception as exc:  # rendering is a network call; any failure keeps the text only
        logger.warning("graph.png not drawn (%s); docs/graph.mmd is current", exc)
        return None
    (folder / "graph.png").write_bytes(png)
    return folder / "graph.png"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = draw()
    print(path or DOCS / "graph.mmd")
    sys.exit(0)


if __name__ == "__main__":
    main()
