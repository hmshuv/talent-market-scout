## View the graph in LangGraph Studio

Run `uv run langgraph dev` from the repo root and open the Studio link it prints; it serves the app's own graph (`src/scout/studio.py`) in replay mode, so job sources never go live, and models use the keys in your `.env`.
Start a run with `{"request": {"raw_text": "Software Engineer in Texas"}}`; the clarify and plan-approval pauses appear as interrupts you answer in Studio.
Offline, `uv run python -m scout.diagram` regenerates `docs/graph.png` and `docs/graph.mmd` from the same code.
