"""LangGraph Studio entry point (langgraph.json): the app's graph, for viewing and demos.

Why a separate module: the dev server supplies its own checkpointer and store and refuses a
graph compiled with ours, so this compiles the same nodes and edges (scout_builder) without
them. The app, CLI and tests keep compiling through build_graph(checkpointer, store).

Studio is replay-only: the job sources are pinned to recordings and fixtures before any
settings load. Process variables outrank .env in pydantic-settings, so a .env set to live
cannot make a Studio run spend job-API credits. Model keys still come from .env.
"""

import os

REPLAY_ONLY = {
    "ADZUNA_MODE": "replay",
    "JSEARCH_MODE": "replay",
    "ALLOW_LIVE_MODE": "false",
    "OWNER_MODE": "false",
}
"""Set at import, before get_settings() is first called (it is cached per process)."""
os.environ.update(REPLAY_ONLY)

from pydantic import BaseModel  # noqa: E402

from scout.graph import scout_builder  # noqa: E402  (must follow the replay pin above)
from scout.schemas import HiringRequest  # noqa: E402


class StudioInput(BaseModel):
    """Studio's input form: {"request": {"raw_text": "Data Analyst, Bangalore"}}.

    Why: the state schema would list every internal field in the form; a run starts from the
    request alone. LangGraph does not coerce it, so intake validates the dict it receives.
    """

    request: HiringRequest


graph = scout_builder(input_schema=StudioInput).compile()
