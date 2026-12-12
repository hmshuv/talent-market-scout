"""Switch every job source between replay and live mode from the UI, when allowed.

Why: live mode spends real API calls from tiny free budgets, so the switch is off unless
ALLOW_LIVE_MODE=true (default false). The mode is process-wide (the sources read their
settings from the environment), so on a shared deployment the visitor caps are not enforced
here but per run in the source client (sources/public.py): a visitor's run without a permit
is served recordings, whichever mode the switch shows. Only enabled sources are
switched: a disabled source in live mode without its key would fail to load for no gain.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from scout.config import (
    ConfigError,
    SourceMode,
    SourceName,
    config_problems,
    get_adzuna_settings,
    get_jsearch_settings,
    get_source_settings,
    get_ui_settings,
)
from scout.sources.adzuna import get_adzuna_source
from scout.sources.jsearch import get_jsearch_source

MODE_VARIABLES: dict[SourceName, str] = {"adzuna": "ADZUNA_MODE", "jsearch": "JSEARCH_MODE"}
MODE_READERS: dict[SourceName, Callable[[], SourceMode]] = {
    "adzuna": lambda: get_adzuna_settings().adzuna_mode,
    "jsearch": lambda: get_jsearch_settings().jsearch_mode,
}
LIVE_MODE_OFF = (
    "Live mode is off for this app (ALLOW_LIVE_MODE=false), so every search replays "
    "recorded responses and spends no API calls."
)


def live_mode_allowed() -> bool:
    try:
        return get_ui_settings().allow_live_mode
    except ConfigError:
        return False  # an unreadable switch is an off switch


def current_mode() -> SourceMode:
    """'live' if any enabled source is live (that is what costs calls), else 'replay'.
    Raises ConfigError; the app checks the configuration before calling it."""
    modes = {MODE_READERS[name]() for name in get_source_settings().sources}
    return "live" if "live" in modes else "replay"


def _reload() -> None:
    for cached in (
        get_adzuna_settings,
        get_jsearch_settings,
        get_adzuna_source,
        get_jsearch_source,
    ):
        cached.cache_clear()


def set_mode(mode: SourceMode) -> list[str]:
    """Put every enabled source in mode. Returns the config problems that stopped it (and
    the previous mode is restored), or [] on success. Refuses live mode unless allowed."""
    if mode == "live" and not live_mode_allowed():
        return [LIVE_MODE_OFF]
    variables = [MODE_VARIABLES[name] for name in get_source_settings().sources]
    previous = {name: os.environ.get(name) for name in variables}
    os.environ.update(dict.fromkeys(variables, mode))
    _reload()
    problems = config_problems()
    if problems:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        _reload()
    return problems
