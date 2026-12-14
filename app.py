"""Minimal Streamlit UI that handles both pauses.   Run: streamlit run app.py"""
import uuid

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="📊")
st.title("📊 Talent Market Scout")


@st.cache_resource
def get_graph():
    return build_graph(MemorySaver(), InMemoryStore())   # shared so a paused thread can resume


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("result", None)
cfg = {"configurable": {"thread_id": ss.thread_id}}


def advance(value):
    with st.spinner("Working..."):
        ss.result = graph.invoke(value, cfg)


if ss.result is None:
    with st.form("request"):
        role = st.text_input("Role", placeholder="Data Analyst")
        location = st.text_input("Location", placeholder="Bangalore")
        c1, c2, c3 = st.columns(3)
        seniority = c1.text_input("Seniority (optional)")
        remote = c2.selectbox("Work mode (optional)", ["", "remote", "on-site", "hybrid"])
        currency = c3.text_input("Currency (optional)", placeholder="INR")
        approve = st.checkbox("Let me approve the search plan first")
        if st.form_submit_button("Scout the market") and role and location:
            req = {k: v for k, v in dict(role=role, location=location, seniority=seniority,
                                         remote=remote, currency=currency).items() if v}
            advance({"request": req, "user_id": "web-user", "require_plan_approval": approve})
            st.rerun()
else:
    res = ss.result
    if "__interrupt__" in res:
        payload = res["__interrupt__"][0].value
        if payload["type"] == "clarify":
            st.info("I need a few details before searching.")
            with st.form("clarify"):
                answers = [st.text_input(q) for q in payload["questions"]]
                if st.form_submit_button("Continue"):
                    advance(Command(resume=answers))
                    st.rerun()
        else:
            st.info("Review the search plan.")
            plan = payload["plan"]
            with st.form("plan"):
                titles = st.text_input("Title variants", ", ".join(plan["title_variants"]))
                where = st.text_input("Location", plan["where"])
                days = st.number_input("Max days old", 1, 365, plan["max_days_old"])
                if st.form_submit_button("Approve and run"):
                    advance(Command(resume={"action": "edit", "where": where, "max_days_old": int(days),
                                            "title_variants": [t.strip() for t in titles.split(",")]}))
                    st.rerun()
    else:
        st.markdown(res["markdown"])
        st.download_button("Download JSON", res["brief"].model_dump_json(indent=2), "brief.json")
        st.download_button("Download Markdown", res["markdown"], "brief.md")
        if st.button("New request"):
            ss.result, ss.thread_id = None, str(uuid.uuid4())
            st.rerun()
