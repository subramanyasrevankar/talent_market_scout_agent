"""Minimal Streamlit web UI for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import os
import uuid
import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from talent_scout.brief import render_markdown, salary_format
from talent_scout.graph import build_graph

load_dotenv(override=False)

try:
    for _k in ("GROQ_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "MODEL_NAME", "SKILLS_MODEL_NAME"):
        if not os.getenv(_k) and hasattr(st, "secrets") and _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

MAX_RUNS_PER_SESSION = 5


def outlook_badge_color(outlook: str, is_empty: bool = False) -> str:
    """Return badge color token for the hiring outlook card."""
    if is_empty:
        return "gray"
    low = (outlook or "").strip().lower()
    if low == "favourable":
        return "green"
    if low == "competitive":
        return "orange"
    return "red"


def confidence_badge_color(level: str) -> str:
    """Return badge color token for insight confidence."""
    low = (level or "").strip().lower()
    if low == "high":
        return "green"
    if low == "medium":
        return "orange"
    return "red"


def skills_chart_rows(stats: dict, min_count: int = 2) -> list[dict]:
    """Build sorted skill frequency rows for skills found in >= min_count postings."""
    top_skills = stats.get("top_skills") or {}
    total = max(1, int(stats.get("posting_count", 0) or 0))
    if not isinstance(top_skills, dict):
        return []
    rows = []
    for skill, count in top_skills.items():
        c = int(count)
        if c >= min_count:
            rows.append({
                "Skill": skill,
                "Postings": c,
                "Percentage": f"{round((c / total) * 100, 1)}%",
            })
    return rows


def is_empty_result(result: dict | None) -> bool:
    """Return True when the completed graph run analysed 0 postings."""
    if not isinstance(result, dict):
        return False
    stats = result.get("computed_stats") or {}
    return int(stats.get("posting_count", 0) or 0) == 0


st.set_page_config(page_title="Talent Market Scout", layout="wide")
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Talent Market Scout Agent")
st.caption("Evidence-backed hiring market briefs powered by LangGraph and Adzuna.")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:10]}"
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "run_count" not in st.session_state:
    st.session_state.run_count = 0
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.header("Search Request")
    c_ex1, c_ex2, c_ex3 = st.columns(3)
    if c_ex1.button("Data Analyst"):
        st.session_state.ex_role, st.session_state.ex_loc, st.session_state.ex_country = "Data Analyst", "Bangalore", "in"
    if c_ex2.button("Engineer"):
        st.session_state.ex_role, st.session_state.ex_loc, st.session_state.ex_country = "Engineer", "Texas", "us"
    if c_ex3.button("Nurse"):
        st.session_state.ex_role, st.session_state.ex_loc, st.session_state.ex_country = "Nurse", "Chicago", "us"

    with st.form("scout_form"):
        role = st.text_input("Role", value=st.session_state.get("ex_role", ""), placeholder="e.g. Data Analyst")
        location = st.text_input("Location", value=st.session_state.get("ex_loc", ""), placeholder="e.g. Bangalore")
        countries = ["in", "us", "gb", "fr"]
        default_c = st.session_state.get("ex_country", "in")
        country = st.selectbox("Country", countries, index=countries.index(default_c) if default_c in countries else 0)
        details = st.text_input("Optional details", placeholder="e.g. USD remote")
        approve_plan = st.checkbox("Approve search plan before fetching", value=False)
        submitted = st.form_submit_button("Run Scout")

    if st.button("Reset Session"):
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:10]}"
        st.session_state.pending_interrupt = None
        st.session_state.last_result = None
        st.rerun()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

if submitted:
    if st.session_state.run_count >= MAX_RUNS_PER_SESSION:
        st.error(f"Session limit reached ({MAX_RUNS_PER_SESSION} runs). Refresh to start a new session.")
    elif not role.strip() or not location.strip():
        st.warning("Please enter both a role and a location.")
    else:
        st.session_state.run_count += 1
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:10]}"
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        initial = {
            "role": role.strip(),
            "location": location.strip(),
            "details": details.strip(),
            "country": country,
            "approve_plan": approve_plan,
            "questions": [],
            "answers": {},
            "clarification_attempts": 0,
            "assumptions": [],
            "search_queries": [],
            "postings": [],
            "broaden_attempts": 0,
            "fetch_warnings": [],
            "computed_stats": {},
            "trace": [],
        }
        try:
            with st.spinner("Running Talent Market Scout..."):
                res = st.session_state.graph.invoke(initial, config)
            if "__interrupt__" in res:
                st.session_state.pending_interrupt = res["__interrupt__"][0].value
                st.session_state.last_result = None
            else:
                st.session_state.pending_interrupt = None
                st.session_state.last_result = res
        except Exception as exc:
            st.error(f"Run failed ({type(exc).__name__}). Please retry.")

# Pause panel: resume with Command(resume=...) on the same thread_id kept in session_state.
if st.session_state.pending_interrupt is not None:
    payload = st.session_state.pending_interrupt
    st.info(f"Paused on thread_id={st.session_state.thread_id}")
    if isinstance(payload, dict) and payload.get("type") == "plan_approval":
        st.json(payload)
        with st.form("plan_form"):
            days_edit = st.number_input("Date range (days)", min_value=1, max_value=90, value=int(payload.get("days", 30)))
            action = st.radio("Action", ["approve", "edit days", "stop"], horizontal=True)
            if st.form_submit_button("Resume"):
                resume_val = "approve" if action == "approve" else ("stop" if action == "stop" else f"days={int(days_edit)}")
                res = st.session_state.graph.invoke(Command(resume=resume_val), config)
                if "__interrupt__" in res:
                    st.session_state.pending_interrupt = res["__interrupt__"][0].value
                else:
                    st.session_state.pending_interrupt = None
                    st.session_state.last_result = res
                st.rerun()
    else:
        questions = payload.get("questions", []) if isinstance(payload, dict) else []
        if isinstance(payload, dict) and payload.get("message"):
            st.warning(payload["message"])
        with st.form("clarify_form"):
            answers = {f"q{i}": st.text_input(q, key=f"q_{i}") for i, q in enumerate(questions, start=1)}
            if st.form_submit_button("Submit Answers"):
                res = st.session_state.graph.invoke(Command(resume={"answers": answers}), config)
                if "__interrupt__" in res:
                    st.session_state.pending_interrupt = res["__interrupt__"][0].value
                else:
                    st.session_state.pending_interrupt = None
                    st.session_state.last_result = res
                st.rerun()

if st.session_state.last_result and st.session_state.last_result.get("brief"):
    res = st.session_state.last_result
    brief_dict = res["brief"]
    stats = res.get("computed_stats") or {}
    empty = is_empty_result(res)

    tab_brief, tab_ev, tab_post, tab_notes = st.tabs(["Brief", "Evidence", "Postings", "Run notes"])

    with tab_brief:
        if empty:
            st.info("The search returned no postings, so no market conclusion can be drawn. Check role spelling and country.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Postings Analysed", int(stats.get("posting_count", 0)))
            m2.metric("Disclosed Pay", f"{int(stats.get('disclosed_salary_count', 0))} ({round(float(stats.get('disclosure_rate', 0.0)) * 100)}%)")
            m3.metric("Last 30 Days", int(stats.get("postings_last_30_days", 0)))
            m4.metric("Median Pay", salary_format(stats.get("median_annual"), str(stats.get("salary_currency", "USD"))))
        st.write(brief_dict.get("summary", ""))
        outlook = brief_dict.get("hiring_outlook") or {}
        st.markdown(f"**Hiring Outlook:** :{outlook_badge_color(outlook.get('outlook', ''), empty)}[{outlook.get('outlook', '')}] — {outlook.get('reason', '')}")
        for ins in brief_dict.get("insights", []):
            lvl = ins.get("confidence_level") or ins.get("confidence", "Low")
            cnt = ins.get("supporting_posting_count", ins.get("posting_count", 0))
            st.markdown(f"- :{confidence_badge_color(lvl)}[{lvl}] (based on {cnt} postings): {ins.get('finding', '')}")
        c_dl1, c_dl2 = st.columns(2)
        c_dl1.download_button("Download brief.json", data=json.dumps(brief_dict, indent=2), file_name="brief.json", mime="application/json")
        c_dl2.download_button("Download brief.md", data=render_markdown(brief_dict), file_name="brief.md", mime="text/markdown")

    with tab_ev:
        if empty:
            st.info("No postings available for charts.")
        else:
            rows = skills_chart_rows(stats, min_count=2)
            if rows:
                st.caption("Skills found in at least 2 postings.")
                st.bar_chart({r["Skill"]: r["Postings"] for r in rows})
                st.table(rows)
            emps = stats.get("top_employers") or []
            if emps:
                st.subheader("Top Employers")
                st.table(emps[:5])

    with tab_post:
        postings = res.get("postings") or []
        if postings:
            q_filter = st.text_input("Filter postings by title or company", key="postings_filter").strip().lower()
            rows = [
                {
                    "Title": p.get("title", ""),
                    "Company": (p.get("company") or {}).get("display_name", "") if isinstance(p.get("company"), dict) else str(p.get("company") or ""),
                    "Location": (p.get("location") or {}).get("display_name", "") if isinstance(p.get("location"), dict) else str(p.get("location") or ""),
                    "Min": p.get("salary_min"),
                    "Max": p.get("salary_max"),
                    "Predicted": p.get("salary_is_predicted"),
                    "Created": p.get("created", ""),
                }
                for p in postings
            ]
            if q_filter:
                rows = [r for r in rows if q_filter in str(r["Title"]).lower() or q_filter in str(r["Company"]).lower()]
            st.caption(f"Showing {len(rows)} of {len(postings)} postings")
            st.dataframe(rows, use_container_width=True)

    with tab_notes:
        src = res.get("brief_source", "unknown")
        if src != "llm_structured":
            st.warning(f"Brief source: {src}")
        else:
            st.success(f"Brief source: {src}")
        with st.expander("Assumptions and method"):
            for a in (brief_dict.get("run_notes") or {}).get("assumptions", []):
                st.write(f"- {a}")
