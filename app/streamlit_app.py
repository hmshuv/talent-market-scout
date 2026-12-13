"""Web UI: the CLI's compiled graph, its pauses rendered as cards and its brief as a page.

Run: uv run streamlit run app/streamlit_app.py

Why: a hiring manager will not use a terminal. This script only lays things out: the run is
driven by scout.ui.runner (the CLI's code path), every figure on screen comes from
scout.ui.view or the brief.md renderers, and pauses are answered with
Command(resume={interrupt id: value}). The graph is built once per process
(st.cache_resource); each browser session keeps its own thread id in session_state.
Job sources replay recorded responses unless ALLOW_LIVE_MODE=true; even then a visitor's
live run needs a permit (sources/public.py) unless OWNER_MODE=true.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import sqlite3
from pathlib import Path
from typing import Any

import altair as alt
import streamlit as st
from langchain_core.runnables import RunnableConfig

from scout.analysis.scoring import describe_label
from scout.brief.markdown import (
    ADZUNA_ATTRIBUTION,
    bottom_line_lines,
    made_lines,
    recommendation_lines,
    run_notes_lines,
    technical_lines,
)
from scout.brief.money import pay_noun
from scout.brief.plain import plain_reason
from scout.config import ConfigError, SourceMode, config_problems, get_settings
from scout.durable import durable_graph, restore
from scout.memory import profile
from scout.model_quota import get_quota_ledger
from scout.nodes.plan import describe_plan
from scout.nodes.stop import NO_SIMILAR
from scout.schemas import (
    FetchedAd,
    Insight,
    MarketMetrics,
    SearchPlan,
    SearchScope,
    StopNotice,
)
from scout.sources.budget import source_budgets
from scout.sources.library import RecordedSearch, library
from scout.sources.public import admit_live_run
from scout.ui import runner, view
from scout.ui.modes import LIVE_MODE_OFF, current_mode, live_mode_allowed, set_mode
from scout.ui.saved import RunRecord, SavedRunError, from_state, list_runs, load_run

logger = logging.getLogger(__name__)

# Ambiguous on purpose: the agent asks which kind of analyst and which country.
AMBIGUOUS_EXAMPLE = "Analyst, Cambridge"
# Session keys of one run; New run clears them. (No bare strings at module level in this
# script: Streamlit's magic would write them on the page.)
RUN_KEYS = (
    "run_config", "pause", "run_values", "events", "saved_run", "failure",
    "pinned_edits", "cap_refusal",
)  # fmt: skip
SCOPES: list[SearchScope] = ["city", "region", "country"]
SCOPE_NAMES = {"city": "One city", "region": "A state or region", "country": "The whole country"}

st.set_page_config(
    page_title="Talent Market Scout", page_icon=":material/travel_explore:", layout="wide"
)


@st.cache_resource
def get_graph() -> Any:
    """One compiled graph per process; runs are kept apart by their thread ids."""
    return durable_graph()


# ---------------------------------------------------------------------------
# Session and run control
# ---------------------------------------------------------------------------
def reset_run() -> None:
    for key in RUN_KEYS:
        st.session_state.pop(key, None)


def drive(payload: Any) -> None:
    """Run the graph to its next pause or end, showing progress as it arrives."""
    state = st.session_state
    with st.status("Working…", expanded=True) as status:
        try:
            step = runner.step(
                get_graph(), payload, state.run_config, lambda e: status.write(e["message"])
            )
        # The graph turns API and model failures into notes; anything that still escapes
        # is a bug, shown as a message rather than a stack trace, and logged in full.
        except Exception as exc:
            logger.exception("Run failed")
            state.failure = f"The run stopped unexpectedly: {exc}"
            status.update(label="Stopped", state="error")
            return
        status.update(label="Done" if step.pause is None else "Waiting for you", state="complete")
    state.pause, state.run_values = step.pause, step.values
    state.events = [*state.get("events", []), *step.events]
    st.rerun()


def visitor_ip() -> str:
    """The visitor's address for the per-hour cap: the first X-Forwarded-For hop behind a
    proxy, else the socket's. A forged header only moves a visitor between hourly buckets;
    the daily cap still bounds what all visitors together can spend."""
    forwarded = st.context.headers.get("X-Forwarded-For")
    first = forwarded.split(",")[0].strip() if isinstance(forwarded, str) else ""
    address = st.context.ip_address
    return first or (address if isinstance(address, str) and address else "unknown")


def start_run(text: str, edits: dict[str, Any] | None = None) -> None:
    """Start a run; edits pin the plan to a recorded search. A live run needs a permit
    first (a recorded search does not: it replays without a call)."""
    reset_run()
    if not text.strip():
        return
    config = browser_config()
    if edits is None and current_mode() == "live":
        refusal = admit_live_run(config["configurable"]["thread_id"], visitor_ip())
        if refusal is not None:
            st.session_state.cap_refusal = refusal.message
            st.rerun()  # the home screen shows the notice above the form
    st.session_state.request_text = text
    st.session_state.run_config = config
    if edits is not None:
        st.session_state.pinned_edits = edits
    drive(runner.start(text))


def queue_run(text: str, edits: dict[str, Any] | None = None) -> None:
    """Start a run from a button outside the main area: the progress panel belongs there."""
    st.session_state.queued_request = (text, edits)
    st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def mode_switch() -> None:
    allowed = live_mode_allowed()
    modes: dict[str, SourceMode] = {"Replay": "replay", "Live": "live"}
    shown = "Live" if current_mode() == "live" else "Replay"
    choice = st.segmented_control(
        "Job data", options=list(modes), default=shown, disabled=not allowed, key="mode_choice"
    )
    if allowed and choice in modes and modes[choice] != current_mode():
        for problem in set_mode(modes[choice]):
            st.error(problem)
    if not allowed:
        st.caption(LIVE_MODE_OFF)
    elif current_mode() == "live":
        st.caption(":orange[Live: every new search spends API calls from the budgets below.]")
    else:
        st.caption("Replay: recorded responses only, no API calls.")


def budgets() -> None:
    st.markdown("**API budgets**")
    try:
        found = source_budgets()
    except ConfigError as exc:
        st.caption(f"Budgets unavailable: {'; '.join(exc.problems)}")
        return
    for budget in found:
        used = min(budget.used / budget.budget, 1.0) if budget.budget else 1.0
        text = f"{budget.label}: {budget.remaining} of {budget.budget} calls left{budget.period}"
        st.progress(used, text=text)


def models() -> None:
    settings = get_settings()
    skipped = get_quota_ledger().active()
    with st.expander("Models"):
        for purpose in ("fast", "quality"):
            chain = " → ".join(spec.label for spec in settings.chain(purpose))
            st.markdown(f"**{purpose.title()}:** {chain}")
        for label, exhaustion in skipped.items():
            st.caption(f"Skipped: {label}, {exhaustion.describe()}")


def recorded_button(search: RecordedSearch, key: str) -> None:
    pages = f"{search.pages} recorded page{'s' if search.pages > 1 else ''}"
    if st.button(search.request_text, help=pages, width="stretch", key=key):
        queue_run(search.request_text, search.plan_edits())


def examples() -> None:
    st.markdown("**Recorded searches**")
    st.caption("Replay instantly from recorded responses: no API calls.")
    for search in library():
        recorded_button(search, f"recorded-{search.request_text}")
    st.markdown("**Try an unclear request**")
    if st.button(AMBIGUOUS_EXAMPLE, help="The agent asks which role and which country.",
                 width="stretch", key="example-ambiguous"):  # fmt: skip
        queue_run(AMBIGUOUS_EXAMPLE)


def saved_runs() -> None:
    runs = list_runs((Path("samples"), profile_runs()))
    if not runs:
        st.caption("No saved runs yet: finished runs appear here.")
        return
    folder = st.selectbox(
        "Open a sample run",
        runs,
        format_func=lambda p: (
            f"{'samples' if p.parent.name == 'samples' else 'your runs'}/{p.name}"
        ),
    )
    if st.button("Open", width="stretch", disabled=folder is None):
        reset_run()
        st.session_state.saved_run = str(folder)
        st.rerun()


def profile_id() -> str:
    """Only a high-entropy private recovery key unlocks a browser profile."""
    return hashlib.sha256(str(st.session_state.profile_token).encode()).hexdigest()


def profile_runs() -> Path:
    """Private browser transcripts must not appear in other visitors' saved runs."""
    return Path("runs") / profile_id()


def browser_config() -> RunnableConfig:
    return runner.new_run_config(user_id=profile_id(), runs_dir=str(profile_runs()))


def memory_panel() -> None:
    state = st.session_state
    with st.expander("Memory and resume"):
        st.caption("Save this private recovery key to restore your profile after restart.")
        if st.button("Show private recovery key"):
            st.code(state.profile_token)
        key = st.text_input("Restore profile key", type="password")
        if st.button("Restore profile"):
            if len(key) != 43:
                st.error("Enter the saved recovery key.")
            else:
                reset_run()
                state.profile_token = key
                st.rerun()
        try:
            graph = get_graph()
            details = profile(graph.store, profile_id(), st.button("Reset preferences"))
            st.json(details)
            if state.get("pause"):
                st.caption("Paused thread ID")
                st.code(state.run_config["configurable"]["thread_id"])
            thread = st.text_input("Resume thread ID")
            if st.button("Resume paused run"):
                config = browser_config()
                config["configurable"]["thread_id"] = thread
                step = restore(graph, config)
                reset_run()
                state.run_config = config
                state.run_values = step.values
                state.request_text = step.values["request"].raw_text
                state.pause = step.pause
                st.rerun()
        except (ValueError, sqlite3.Error, OSError) as exc:
            st.error(f"Memory unavailable: {exc}")


def sidebar() -> None:
    if "profile_token" not in st.session_state:
        st.session_state.profile_token = secrets.token_urlsafe(32)
    with st.sidebar:
        st.title("Talent Market Scout")
        if st.button("New run", type="primary", width="stretch"):
            reset_run()
            st.rerun()
        mode_switch()
        budgets()
        models()
        st.divider()
        examples()
        st.divider()
        saved_runs()
        memory_panel()


# ---------------------------------------------------------------------------
# Run screens: request, stepper, pauses, stop notice
# ---------------------------------------------------------------------------
def cap_notice(message: str) -> None:
    """A visitor over a live-mode cap: say so kindly, and offer what costs nothing."""
    with st.container(border=True):
        st.info(message, icon=":material/schedule:")
        st.markdown("**Recorded searches you can open now**")
        for search in library():
            recorded_button(search, f"cap-{search.request_text}")


def home() -> None:
    if message := st.session_state.get("cap_refusal"):
        cap_notice(message)
    st.header("Who are you hiring, and where?")
    st.caption(
        "A brief on demand, pay, skills and how hard the role is to fill, from live job "
        "postings. Every figure is computed from postings you can open."
    )
    with st.form("request"):
        text = st.text_input("Role and city", placeholder="e.g. Data Analyst, Bangalore")
        if st.form_submit_button("Research", type="primary"):
            start_run(text)


STEP_BADGES: dict[view.StepState, tuple[str | None, view.BadgeColour]] = {
    "done": (":material/check:", "green"),
    "current": (":material/arrow_forward:", "blue"),
    "todo": (None, "gray"),
    "skipped": (":material/block:", "gray"),
}


def stepper() -> None:
    state = st.session_state
    values = state.get("run_values", {})
    nodes = [event["node"] for event in state.get("events", [])]
    states = view.step_states(values, state.get("pause"), nodes)
    columns = st.columns(len(view.STEPS))
    for column, name, step in zip(columns, view.STEPS, states, strict=True):
        icon, colour = STEP_BADGES[step]
        label = f"{name} (skipped)" if step == "skipped" else name
        column.badge(label, icon=icon, color=colour)


def clarify_card(pause: runner.Pause) -> None:
    questions: list[str] = list(pause.payload.get("questions", []))
    with st.container(border=True):
        st.subheader("A few questions first")
        st.caption(f"Round {pause.payload.get('round')} of {pause.payload.get('max_rounds')}")
        with st.form("clarify"):
            answers = [st.text_input(q, key=f"answer-{i}") for i, q in enumerate(questions)]
            if st.form_submit_button("Answer", type="primary"):
                drive(runner.answer(pause, answers))


def ad_list(ads: list[dict[str, Any]]) -> None:
    """The ads a search found, each linked: shown when they could not be analysed."""
    lines = [view.ad_markdown(FetchedAd.model_validate(ad)) for ad in ads]
    st.markdown("\n".join(f"- {line}" for line in lines))


def analysis_card(pause: runner.Pause) -> None:
    """Ads found, analysis failed: say so, list them, and offer Retry analysis or Stop."""
    with st.container(border=True):
        st.warning(pause.payload["message"], icon=":material/hourglass_empty:")
        st.caption(pause.payload["retry_note"])
        retry, stop_here = st.columns(2)
        if retry.button("Retry analysis", type="primary", key="retry-analysis"):
            drive(runner.answer(pause, "retry"))
        if stop_here.button("Stop", key="stop-analysis"):
            drive(runner.answer(pause, "stop"))
        st.markdown(f"**Ads found ({len(pause.payload['ads'])})**")
        ad_list(pause.payload["ads"])


def recording_warning(pause: runner.Pause) -> None:
    """Replay mode with no recording of any planned search: offer the recorded ones."""
    recordings = pause.payload.get("recordings") or {}
    if not recordings.get("nothing_recorded"):
        return
    st.warning(
        "None of these searches has been recorded, and live mode is off, so this search "
        "would find no data.",
        icon=":material/warning:",
    )
    st.markdown("**Use a recorded search instead**")
    if not recordings["alternatives"]:
        st.markdown(NO_SIMILAR)
    for option in recordings["alternatives"]:
        if st.button(option["text"], key=f"use-{option['text']}"):
            queue_run(option["text"], option["edits"])
    if st.button("Cancel", key="cancel-plan"):
        reset_run()
        st.rerun()


def plan_card(pause: runner.Pause) -> None:
    if (edits := st.session_state.pop("pinned_edits", None)) is not None:
        drive(runner.answer(pause, edits))  # the user picked this recorded search already
        return
    plan = SearchPlan.model_validate(pause.payload["plan"])
    names = {c["code"]: c["name"] for c in pause.payload.get("countries", [])}
    names.setdefault(plan.country_code, plan.country_code.upper())
    countries = list(names)
    with st.container(border=True):
        st.subheader("Proposed search")
        st.write(describe_plan(plan))
        st.caption(f"Why: {plan.rationale}")
        recording_warning(pause)
        with st.form("plan"):
            titles = st.text_input(
                "Job titles, most specific first", ", ".join(plan.title_variants)
            )
            left, right = st.columns(2)
            scope = left.selectbox(
                "Search area", SCOPES, index=SCOPES.index(plan.location_scope),
                format_func=SCOPE_NAMES.__getitem__,
            )  # fmt: skip
            country = right.selectbox(
                "Country", countries, index=countries.index(plan.country_code),
                format_func=names.__getitem__,
            )  # fmt: skip
            location = left.text_input("City or state (not used country-wide)", plan.location)
            remote = right.checkbox("Remote jobs only", plan.remote)
            days = left.number_input("Posted within (days)", 1, 180, plan.max_days_old)
            target = right.number_input("Postings to aim for", 10, 500, plan.target_postings)
            if st.form_submit_button("Approve and search", type="primary"):
                form = {"title_variants": titles, "location": location, "location_scope": scope,
                        "remote": remote, "country_code": country, "max_days_old": int(days),
                        "target_postings": int(target)}  # fmt: skip
                drive(runner.answer(pause, view.plan_changes(plan, form) or "approve"))


def stop_card(notice: StopNotice) -> None:
    with st.container(border=True):
        st.warning(notice.message, icon=":material/info:")
        st.markdown("**What I understood**")
        st.markdown("\n".join(f"- {line}" for line in notice.understood) or "- Nothing yet.")
        if notice.answers:
            st.markdown("**Questions and your answers**")
            st.markdown("\n".join(f"- {qa.question} → *{qa.answer}*" for qa in notice.answers))
        if notice.ads:
            st.markdown(f"**Ads found ({len(notice.ads)})**")
            ad_list([ad.model_dump() for ad in notice.ads])
        st.markdown("**What is still missing**")
        st.markdown("\n".join(f"- {line}" for line in notice.missing))
        st.markdown("**Try a request like**" if notice.example_requests else NO_SIMILAR)
        for example in notice.example_requests:
            if st.button(example, key=f"stop-example-{example}"):
                queue_run(example)
    notes = st.session_state.get("run_values", {}).get("tech_notes", [])
    if notes:
        with st.expander("Technical notes"):
            st.markdown("\n".join(f"- {note}" for note in notes))


# ---------------------------------------------------------------------------
# The brief
# ---------------------------------------------------------------------------
def outlook(record: RunRecord) -> None:
    hiring = record.brief.hiring_outlook
    label = describe_label(hiring.label, hiring.lean)
    colour = view.OUTLOOK_COLOURS.get(hiring.label or "", "gray")
    st.badge(f"Hiring outlook: {label}", color=colour)
    if hiring.implication:
        st.write(hiring.implication)
    st.write(hiring.reason)
    reason = plain_reason(hiring.confidence_reason)
    st.caption(f"Confidence {hiring.confidence}: {reason}. {hiring.caveat}")


def headline(record: RunRecord, metrics: MarketMetrics) -> None:
    shown = view.tiles(metrics, record.brief.run_notes)
    for column, tile in zip(st.columns(len(shown)), shown, strict=True):
        with column.container(border=True):
            st.metric(tile.label, tile.value)
            if tile.confidence:
                st.badge(f"{tile.confidence} confidence", color="gray")
            st.caption(tile.caption)


def bar(rows: view.Rows, x: str, y: str, title: str, x_format: str = "") -> None:
    if not rows:
        return
    axis = alt.Axis(format=x_format) if x_format else alt.Axis()
    chart = (
        alt.Chart({"values": rows}, title=title)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X(f"{x}:Q", axis=axis, title=None),
            y=alt.Y(f"{y}:N", sort=None, title=None),
            tooltip=[alt.Tooltip(f"{k}:N" if k == y else f"{k}:Q") for k in rows[0]],
        )
    )
    st.altair_chart(chart, width="stretch")


def charts(metrics: MarketMetrics) -> None:
    left, right = st.columns(2)
    with left:
        bar(view.skill_rows(metrics), "share", "skill", "Share of postings that list skills", "%")
        employers = view.employer_chart(metrics)
        if employers.note:
            st.caption(employers.note)
        bar(view.employer_rows(metrics), "postings", "employer", "Employers with 2+ postings")
    with right:
        bar(view.freshness_rows(metrics), "share", "window", "Posted within", "%")
        bar(
            view.pay_rows(metrics),
            "pay",
            "figure",
            f"{pay_noun(metrics.pay.period).capitalize()} ({metrics.pay.currency})",
            ",.0f",
        )


def insight_card(insight: Insight, record: RunRecord) -> None:
    with st.container(border=True):
        st.badge(insight.confidence, color=view.CONFIDENCE_COLOURS[insight.confidence])
        st.markdown(f"**{insight.statement}**")
        st.caption(f"{insight.posting_count} ads · {plain_reason(insight.confidence_reason)}")
        links = view.evidence_links(insight.evidence_ids, record.evidence)
        if links:
            with st.expander(f"Evidence ({len(insight.evidence_ids)} ads)"):
                st.markdown("\n".join(f"- {link}" for link in links))


def downloads(record: RunRecord) -> None:
    columns = st.columns(len(record.files) or 1)
    for column, (name, data) in zip(columns, record.files.items(), strict=False):
        column.download_button(name, data, file_name=name, key=f"download-{name}")


def brief_tab(record: RunRecord) -> None:
    st.markdown("\n".join(bottom_line_lines(record.brief)))
    outlook(record)
    st.markdown(record.brief.summary)
    if record.metrics is None:
        st.info("This run was saved without metrics.json, so tiles and charts are not shown.")
    else:
        headline(record, record.metrics)
        charts(record.metrics)
    st.subheader("Recommendations")
    st.markdown("\n".join(recommendation_lines(record.brief)))
    st.subheader("Insights")
    for insight in record.brief.insights:
        insight_card(insight, record)
    st.subheader("Download")
    downloads(record)


def notes_tab(record: RunRecord) -> None:
    notes = record.brief.run_notes
    st.markdown("\n".join(run_notes_lines(notes)))
    with st.expander("How this brief was made"):
        st.markdown("\n".join(made_lines(notes)))
        st.markdown("**Technical details**")
        st.markdown("\n".join(technical_lines(notes.technical)))


def show_brief(record: RunRecord) -> None:
    brief = record.brief
    st.header(f"{brief.role}, {brief.location}")
    st.caption(f"Generated {brief.generated_at:%d %b %Y, %H:%M} UTC")
    tabs = st.tabs(["Brief", "Run notes", "Graph"])
    with tabs[0]:
        brief_tab(record)
    with tabs[1]:
        notes_tab(record)
    with tabs[2]:
        st.caption("Dashed edges are routing decisions; clarify and approve_plan pause for you.")
        st.graphviz_chart(view.graph_dot(get_graph()))
    if record.uses_adzuna:
        st.divider()
        st.markdown(ADZUNA_ATTRIBUTION)


def run_screen() -> None:
    state = st.session_state
    if state.get("failure"):
        st.error(state.failure)
    stepper()
    pause: runner.Pause | None = state.get("pause")
    values: dict[str, Any] = state.get("run_values", {})
    if pause is not None and pause.kind == "clarify":
        clarify_card(pause)
    elif pause is not None and pause.kind == "approve_plan":
        plan_card(pause)
    elif pause is not None and pause.kind == "analysis_failed":
        analysis_card(pause)
    elif "stop_notice" in values:
        stop_card(values["stop_notice"])
    elif values.get("brief") is not None:
        show_brief(from_state(values))


def saved_screen(folder: str) -> None:
    try:
        show_brief(load_run(Path(folder)))
    except SavedRunError as exc:
        st.error(str(exc))


def main() -> None:
    try:
        problems = config_problems()
    except ConfigError as exc:
        problems = exc.problems
    if problems:
        st.error("Configuration problem. Fix these in .env (see .env.example):")
        st.markdown("\n".join(f"- {problem}" for problem in problems))
        st.stop()
    sidebar()
    state = st.session_state
    if queued := state.pop("queued_request", None):
        start_run(*queued)
    if state.get("saved_run"):
        saved_screen(state.saved_run)
    elif state.get("run_config") is not None:
        run_screen()
    else:
        home()


main()
