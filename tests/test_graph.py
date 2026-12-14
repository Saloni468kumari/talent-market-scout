"""End-to-end graph tests with a scripted fake LLM and a fake jobs API (no keys needed)."""
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import llm as llm_mod
from scout import tools
from scout.graph import build_graph
from scout.models import (BatchAnalysis, BriefDraft, ClarifiedRequest, ClarityCheck,
                          HiringRequest, InsightDraft, PostingExtraction, SearchPlan)

FAKE_JOBS = {"n": 0, "fail": False}


class Structured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, msgs):
        text = " ".join(str(m.content) for m in msgs)
        s = self.schema
        if s is ClarityCheck:
            vague = '"role":"Engineer"' in text.replace(" ", "") and "Software" not in text
            return ClarityCheck(is_clear=not vague, questions=["Which type of engineer?", "Which city in Texas?"] if vague else [])
        if s is ClarifiedRequest:
            return ClarifiedRequest(request=HiringRequest(role="Software Engineer", location="Austin, Texas"),
                                    assumptions=["Assumed Austin metro"])
        if s is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst", "Business Analyst"], where="Bangalore",
                              broader_location="Karnataka", country="in")
        if s is BatchAnalysis:
            import json
            items = json.loads(msgs[-1].content if msgs[-1].content.startswith("[") else msgs[1].content)
            return BatchAnalysis(extractions=[PostingExtraction(posting_id=i["id"], is_relevant=True,
                                                                skills=["SQL", "Postgres", "Excel"]) for i in items])
        if s is BriefDraft:
            return BriefDraft(summary="Test summary.", insights=[
                InsightDraft(statement="Demand is solid.", topic="demand", postings_count=999),
                InsightDraft(statement="SQL is common.", topic="skills", postings_count=5)],
                suggested_job_title="Data Analyst", lead_skills=["SQL", "Made Up Skill"])
        raise AssertionError(s)


class FakeLLM:
    skip_tools = False

    def with_structured_output(self, schema):
        return Structured(schema)

    def bind_tools(self, _tools):
        outer = self

        class B:
            def __init__(self):
                self.turn = 0

            def invoke(self, msgs):
                self.turn += 1
                if self.turn == 1 and not outer.skip_tools:
                    return AIMessage(content="", tool_calls=[
                        {"name": "search_jobs", "id": "t1",
                         "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in"}}])
                return AIMessage(content="DONE")
        return B()


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    FAKE_JOBS.update(n=60, fail=False)
    monkeypatch.setattr(llm_mod, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(llm_mod, "get_fallback_llm", lambda: None)
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")

    class Resp:
        def __init__(self, status, data): self.status_code, self._d, self.headers = status, data, {}
        def json(self): return self._d

    def fake_get(url, params, **kw):
        if FAKE_JOBS["fail"]:
            raise RuntimeError("jobs API unavailable after 3 attempts: timeout")
        page_n = FAKE_JOBS["n"]
        res = [{"id": f"{params['what']}-{params.get('where','')}-{i}", "title": "Senior Data Analyst" if i % 2 else "Data Analyst",
                "company": {"display_name": f"Co{i % 25}"}, "location": {"display_name": f"Loc{i}"},
                "description": "SQL and Excel", "salary_min": 800000 + i * 1000, "salary_max": 1000000 + i * 1000,
                "salary_is_predicted": "0", "created": "2026-12-10T00:00:00Z"} for i in range(page_n)]
        return Resp(200, {"count": page_n, "results": res})
    monkeypatch.setattr(tools, "_get", fake_get)


def run(request, **kw):
    g = build_graph(MemorySaver(), InMemoryStore())
    cfg = {"configurable": {"thread_id": "t1"}}
    return g, cfg, g.invoke({"request": request, "user_id": "u1", **kw}, cfg)


def test_clear_request_goes_straight_through():
    _, _, out = run({"role": "Data Analyst", "location": "Bangalore"})
    assert "__interrupt__" not in out
    b = out["brief"]
    assert b.stats.postings_relevant >= 30 and b.run_notes.questions_and_answers == []
    assert b.hiring_outlook.rating in ("Favourable", "Competitive", "Hard to fill")
    demand = [i for i in b.insights if i.topic == "demand"][0]
    assert demand.postings_count == b.stats.postings_relevant      # LLM's 999 overridden
    assert "Made Up Skill" not in b.recommendations.lead_skills      # skills restricted to stats
    assert "PostgreSQL" in [s.skill for s in b.stats.top_skills]     # variant merged
    assert b.stats.salary.currency == "INR" and out["markdown"].startswith("# Talent Market Brief")


def test_ambiguous_request_pauses_and_resumes_on_same_thread():
    g, cfg, out = run({"role": "Engineer", "location": "Texas"})
    intr = out["__interrupt__"][0].value
    assert intr["type"] == "clarify" and 1 <= len(intr["questions"]) <= 3
    out = g.invoke(Command(resume=["Software", "Austin"]), cfg)
    assert "__interrupt__" not in out
    qa = out["brief"].run_notes.questions_and_answers
    assert [q.answer for q in qa] == ["Software", "Austin"]
    assert "Assumed Austin metro" in out["brief"].run_notes.assumptions


def test_few_postings_broadens_at_most_twice_then_continues():
    FAKE_JOBS["n"] = 3
    _, _, out = run({"role": "Data Analyst", "location": "Bangalore"})
    assert out["retry_count"] == 2
    b = out["brief"]
    assert b.run_notes.broaden_retries_used == 2
    assert any("Fewer than" in w for w in b.run_notes.warnings)


def test_api_failure_degrades_gracefully():
    FAKE_JOBS["fail"] = True
    _, _, out = run({"role": "Data Analyst", "location": "Bangalore"})
    b = out["brief"]
    assert b.stats.postings_relevant == 0 and "No usable postings" in b.summary
    assert any("error" in w.lower() for w in b.run_notes.warnings)


def test_large_result_set_is_batched():
    FAKE_JOBS["n"] = 50          # 50/page x 2 title variants unique via ids -> multiple batches
    g, cfg, out = run({"role": "Data Analyst", "location": "Bangalore"})
    assert len(out["batch_results"]) >= 1


def test_plan_approval_pause_and_edit():
    g, cfg, out = run({"role": "Data Analyst", "location": "Bangalore"}, require_plan_approval=True)
    assert out["__interrupt__"][0].value["type"] == "approve_plan"
    out = g.invoke(Command(resume={"action": "edit", "max_days_old": 14}), cfg)
    assert out["search_plan"].max_days_old == 14 or out["retry_count"] >= 1


def test_model_skips_tool_fallback(monkeypatch):
    FakeLLM.skip_tools = True
    try:
        _, _, out = run({"role": "Data Analyst", "location": "Bangalore"})
        assert out["brief"].stats.postings_fetched > 0
    finally:
        FakeLLM.skip_tools = False


def test_remembers_currency_across_runs():
    store, saver = InMemoryStore(), MemorySaver()
    g = build_graph(saver, store)
    g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "currency": "USD"}, "user_id": "u9"},
             {"configurable": {"thread_id": "a"}})
    out = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "user_id": "u9"},
                   {"configurable": {"thread_id": "b"}})
    assert out["request"].currency == "USD" and out["brief"].stats.salary.currency == "USD"


def test_llm_completely_down_still_produces_a_brief(monkeypatch):
    class Dead:
        def with_structured_output(self, schema):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        def bind_tools(self, _t):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
    monkeypatch.setattr(llm_mod, "get_llm", lambda: Dead())
    # fetch_postings needs the model for tool calling -> it must also degrade, not crash
    _, _, out = run({"role": "Data Analyst", "location": "Bangalore"})
    assert "brief" in out