"""Ad tips: advice for the client's job ad, each triggered by a fixed rule over the metrics.

Why: Joveo optimises job ads, so a brief should end in actions an ad can take. Each rule
reads computed metrics, cites its figure and the postings behind it, and fires only past a
stated threshold, so the same market always yields the same advice. The write_brief model may
reword a tip but cannot add one (scout.brief.validate checks the tip keys and their figures).
"""

from __future__ import annotations

from scout.analysis.coverage import MIN_POSTINGS_WITH_DATA
from scout.analysis.demand import level_name
from scout.brief.facts import named_boards
from scout.brief.money import percent
from scout.brief.recruiter import skill_tiers
from scout.schemas import AdTip, Counted, MarketMetrics, Seniority

SHOW_SALARY_BELOW = 0.40
"""If fewer than 40% of competing ads state pay, a stated range is a differentiator."""
STATE_WORK_MODE_ABOVE = 0.70
"""If over 70% of ads are silent on work mode, saying it answers a question others leave open."""
LEVEL_IN_TITLE_FROM = 0.60
"""The dominant-seniority threshold (scout.analysis.demand): most ads target one level."""
FRESH_ABOVE = 0.50
"""Over half the ads posted in 14 days means new ads keep arriving and push older ones down."""
FRESH_WINDOW = "last 14 days"
LEVEL_TIP = "tip.level_in_title"
NICE_TO_HAVE = 4
"""Nice-to-haves named in the skills tip: more and the ad reads as a wish list again."""
CHANNEL_TIP_MIN_NAMED = 10
"""Under 10 ads with a named board, one ad moves a board's share by 10 points or more."""
CHANNEL_TIP_SHARE = 0.25
"""A board carrying a quarter of the ads is where a client's candidates are already looking."""
SEARCHED_ONLY = "This reflects the sources we searched, not the whole market."


def _tip(key: str, text: str, ids: list[str]) -> AdTip:
    return AdTip(key=key, text=text, posting_count=len(ids), evidence_ids=ids)


def _show_salary(metrics: MarketMetrics) -> AdTip | None:
    demand, pay = metrics.demand, metrics.pay
    if not demand.relevant_count or pay.disclosure_rate >= SHOW_SALARY_BELOW:
        return None
    disclosed = set(pay.disclosed_ids)
    silent = [pid for pid in demand.evidence_ids if pid not in disclosed]
    share = percent(len(silent) / demand.relevant_count)
    return _tip(
        "tip.show_salary",
        f"Show the salary range in the ad: {share} of competing postings "
        f"({len(silent)} of {demand.relevant_count}) don't, so a stated range stands out.",
        silent,
    )


def _state_work_mode(metrics: MarketMetrics) -> AdTip | None:
    demand = metrics.demand
    silent = next((item for item in demand.work_mode_mix if item.label == "any"), None)
    if silent is None or not demand.relevant_count or silent.share <= STATE_WORK_MODE_ABOVE:
        return None
    return _tip(
        "tip.state_work_mode",
        f"State the work mode (on-site, hybrid or remote): {percent(silent.share)} of competing "
        f"postings ({silent.count} of {demand.relevant_count}) don't say.",
        silent.evidence_ids,
    )


def display_title(title: str, role: str) -> str:
    """'ai engineer intern' or 'Ai Engineer Intern' -> 'AI Engineer Intern'.

    Words the request names keep the request's casing ('AI', not 'Ai': plan variants are
    lower case and models title-case them). Other words are capitalised only in an
    all-lower-case title, so an employer's 'iOS Developer' never becomes 'Ios Developer'.
    """
    cased = {word.casefold(): word for word in role.split()}
    lower = title == title.lower()
    return " ".join(
        cased.get(word.casefold(), word[:1].upper() + word[1:] if lower else word)
        for word in title.split()
    )


def titled(role: str, level: str) -> str:
    """'Data Analyst' at 'senior' -> 'Senior Data Analyst', at 'intern' -> 'Data Analyst
    Intern' (job boards put it last); unchanged if the title already says so."""
    word = level_name(level)
    if word.casefold() in role.casefold():
        return role
    return f"{role} {word}" if level == "intern" else f"{word} {role}"


def _title_examples(role: str, dominant: str, requested: Seniority) -> str:
    """The client's own level when the request gave one, so the tip never suggests a level
    the client is not hiring for; otherwise the market's level and its numbered form."""
    if requested != "any":
        return f"'{titled(role, requested)}'"
    first = f"'{titled(role, dominant)}'"
    return f"{first} or '{role} II'" if dominant == "senior" else first


def _level_in_title(metrics: MarketMetrics, role: str, requested: Seniority) -> AdTip | None:
    top: Counted | None = metrics.demand.dominant_seniority
    stated = sum(i.count for i in metrics.demand.seniority_mix if i.label != "any")
    if top is None or top.share < LEVEL_IN_TITLE_FROM or stated < MIN_POSTINGS_WITH_DATA:
        return None
    examples = _title_examples(role, top.label, requested)
    return _tip(
        LEVEL_TIP,
        f"Make the level explicit in the title (e.g. {examples}); {percent(top.share)} of "
        f"postings that state a level are {top.label} ({top.count} of {stated}), so an ad "
        "without a level competes with them.",
        top.evidence_ids,
    )


def _post_soon(metrics: MarketMetrics) -> AdTip | None:
    demand = metrics.demand
    window = next((c for c in demand.posted_within if c.label == FRESH_WINDOW), None)
    if window is None or demand.dated_count < MIN_POSTINGS_WITH_DATA:
        return None
    if window.share <= FRESH_ABOVE:
        return None
    return _tip(
        "tip.post_soon",
        f"Post soon and refresh the ad weekly: {percent(window.share)} of postings "
        f"({window.count} of {demand.dated_count}) went up in the {FRESH_WINDOW}, so newer ads "
        "quickly push older ones down.",
        window.evidence_ids,
    )


def _split_skills(metrics: MarketMetrics) -> AdTip | None:
    """Must-haves as requirements, the rest as nice-to-haves: fires once a skill is in half
    the ads that list skills and at least one other skill is asked for less often."""
    tiers = skill_tiers(metrics)
    if tiers is None or not tiers.must_have:
        return None
    nice = [*tiers.common, *tiers.differentiators][:NICE_TO_HAVE]
    if not nice:
        return None
    must = _listed([f"{item.label} ({percent(item.share)})" for item in tiers.must_have])
    ids = list(dict.fromkeys(pid for item in tiers.must_have for pid in item.evidence_ids))
    return _tip(
        "tip.split_skills",
        f"List {must} as must-haves and {_listed([item.label for item in nice])} as "
        f"nice-to-haves (shares of the {tiers.base} ads that list skills), so the ad doesn't "
        "read as a wish list.",
        ids,
    )


def _where_to_post(metrics: MarketMetrics) -> AdTip | None:
    """Post where competitors already are: fires when 10+ ads name their board and one
    board carries a quarter of them."""
    channels, coverage = metrics.channels, metrics.coverage.get("channels")
    if channels is None or coverage is None or not coverage.eligible:
        return None
    if channels.named_count < CHANNEL_TIP_MIN_NAMED:
        return None
    boards = [b for b in named_boards(channels) if b.share >= CHANNEL_TIP_SHARE]
    if not boards:
        return None
    names = _listed([b.label for b in boards])
    shares = _listed([percent(b.share) for b in boards])
    counts = _listed([str(b.count) for b in boards])
    verb = "carries" if len(boards) == 1 else "carry"
    ids = list(dict.fromkeys(pid for b in boards for pid in b.evidence_ids))
    return _tip(
        "tip.where_to_post",
        f"Post on {names} first: {'it' if len(boards) == 1 else 'they'} {verb} {shares} of the "
        f"competing ads whose job board we know ({counts} of {channels.named_count}). "
        f"{SEARCHED_ONLY}",
        ids,
    )


def _listed(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def ad_tips(metrics: MarketMetrics, role: str, requested: Seniority = "any") -> list[AdTip]:
    """Every tip whose rule fires, in a fixed order: pay, work mode, title, timing, skills,
    channels.

    ``requested`` is the level the client asked for ('any' if none), so the title tip's
    example matches the title the brief recommends.
    """
    tips = [
        _show_salary(metrics),
        _state_work_mode(metrics),
        _level_in_title(metrics, role, requested),
        _post_soon(metrics),
        _split_skills(metrics),
        _where_to_post(metrics),
    ]
    return [tip for tip in tips if tip is not None]
