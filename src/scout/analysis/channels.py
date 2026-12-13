"""Where competitors advertise: the job boards that carried the analysed ads.

Why: a client choosing where to post wants to know where rival employers already are. JSearch
names the board that carried each ad (LinkedIn, Naukri, Indeed); Adzuna is a job search engine
that does not, so its ads are counted apart rather than called a channel, which would make
"mostly on Adzuna" the headline of every run. The mix reflects only the sources searched, and
every sentence built on it says so.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from scout.schemas import ChannelMetrics, Counted, Posting

SEARCH_ENGINE = "Adzuna"
"""The source whose ads carry no board name: shown as a search engine, not a channel."""
_DOMAIN_SUFFIX = re.compile(r"(?i)\.(?:com|in|co\.uk|co\.in|net|org)$")


def board_name(publisher: str) -> str:
    """'Naukri.com' -> 'Naukri', ' LinkedIn ' -> 'LinkedIn': one board, one name."""
    return _DOMAIN_SUFFIX.sub("", " ".join(publisher.split()))


def _grouped(pairs: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """Posting ids per board, boards merged ignoring case (first spelling kept)."""
    names: dict[str, str] = {}
    ids: dict[str, list[str]] = {}
    for board, pid in pairs:
        name = names.setdefault(board.casefold(), board)
        ids.setdefault(name, []).append(pid)
    return ids


def _counted(label: str, ids: list[str], base: int) -> Counted:
    return Counted(label=label, count=len(ids), share=len(ids) / base, evidence_ids=ids)


def channel_metrics(postings: Mapping[str, Posting], ids: Iterable[str]) -> ChannelMetrics:
    """The boards behind the analysed (relevant) postings ``ids``, largest first.

    A JSearch posting without a publisher is analysed but has no board: it counts in neither
    base, so no share is stretched over ads whose board is unknown.
    """
    analysed = [postings[pid] for pid in dict.fromkeys(ids) if pid in postings]
    via_engine = [p.id for p in analysed if p.source == SEARCH_ENGINE.lower()]
    named = [
        (board_name(p.publisher), p.id)
        for p in analysed
        if p.source != SEARCH_ENGINE.lower() and p.publisher and p.publisher.strip()
    ]
    boards = _grouped(named)
    ranked = sorted(boards.items(), key=lambda item: (-len(item[1]), item[0].casefold()))
    return ChannelMetrics(
        analysed_count=len(analysed),
        named_count=len(named),
        boards=[_counted(label, pids, len(named)) for label, pids in ranked],
        search_engine=_counted(SEARCH_ENGINE, via_engine, len(analysed)) if via_engine else None,
    )
