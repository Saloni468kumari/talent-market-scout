"""Graph nodes and routing functions."""
from __future__ import annotations

import json
import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import config, llm as llm_mod, prompts
from .models import (QA, BatchAnalysis, BatchResult, BriefDraft, ClarifiedRequest,
                     ClarityCheck, HiringOutlook, HiringRequest, Insight, MarketBrief,
                     MarketStats, Posting, Recommendations, RunNotes, SalaryBand,
                     SearchPlan)
from .render import to_markdown
from .state import ScoutState
from .stats import (compute_market_stats, confidence_for, hiring_outlook)
from .tools import search_jobs

VAGUE_ROLES = {"engineer", "developer", "manager", "analyst", "consultant", "specialist",
               "associate", "executive", "assistant", "officer", "lead", "designer",
               "scientist", "technician", "coordinator", "administrator", "architect"}
_STOP = {"and", "the", "of", "for", "an", "in", "at", "to", "with"}


# =============================================================================
# Helpers
# =============================================================================
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def dedupe_key(p: Posting) -> tuple[str, str, str]:
    return (_norm(p.title), _norm(p.company), _norm(p.location))


def merge_postings(existing: list[Posting], new: list[Posting]) -> list[Posting]:
    """Append `new` to `existing`, dropping duplicates by id and by (title, company, location)."""
    ids = {p.id for p in existing}
    keys = {dedupe_key(p) for p in existing}
    out = list(existing)
    for p in new:
        k = dedupe_key(p)
        if p.id in ids or k in keys:
            continue
        ids.add(p.id)
        keys.add(k)
        out.append(p)
    return out


def _tokens(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9+#]+", title.lower()) if w not in _STOP and len(w) > 1}


def count_title_relevant(postings: list[Posting], variants: list[str]) -> int:
    """Cheap pre-filter used only for the routing decision (the LLM judges relevance later)."""
    vtoks = [t for t in (_tokens(v) for v in variants) if t]
    return sum(any(v <= _tokens(p.title) for v in vtoks) for p in postings)


def rule_flags(req: HiringRequest) -> list[str]:
    flags = []
    if not req.role.strip():
        flags.append("role is missing")
    elif req.role.strip().lower() in VAGUE_ROLES:
        flags.append(f"role '{req.role}' is too generic")
    if not req.location.strip():
        flags.append("location is missing")
    return flags


def normalise_answers(questions: list[str], answers) -> list[QA]:
    """Accept str | list[str] | dict (by index or question text) from the resume value."""
    def pick(i: int, q: str) -> str:
        if isinstance(answers, dict):
            val = answers.get(q, answers.get(str(i), answers.get(i)))
        elif isinstance(answers, (list, tuple)):
            val = answers[i] if i < len(answers) else None
        else:
            val = answers if i == 0 else None
        return (str(val).strip() if val is not None else "") or "(no answer)"
    return [QA(question=q, answer=pick(i, q)) for i, q in enumerate(questions)]


def _req_json(req: HiringRequest) -> str:
    return req.model_dump_json(exclude_none=True)


# =============================================================================
# Intake & clarification  (pause #1)
# =============================================================================
def intake(state: ScoutState, *, store: Optional[BaseStore] = None) -> dict:
    req = HiringRequest.model_validate(state["request"])
    req = req.model_copy(update={"role": req.role.strip(), "location": req.location.strip()})
    notes, ns = [], ("prefs", state.get("user_id", "default"))
    if store is not None:                                   # long-term memory (stretch goal)
        if req.currency:
            store.put(ns, "currency", {"value": req.currency.upper()})
        else:
            item = store.get(ns, "currency")
            if item:
                req = req.model_copy(update={"currency": item.value["value"]})
                notes.append(f"Applied remembered currency preference: {req.currency}")
    return {"request": req, "retry_count": 0, "clarify_rounds": 0, "postings": [],
            "run_notes": notes}


def check_clarity(state: ScoutState) -> dict:
    req, rounds = state["request"], state.get("clarify_rounds", 0)
    flags = rule_flags(req)
    qa = state.get("clarifications", [])
    try:
        check = llm_mod.structured_call(ClarityCheck, [
            SystemMessage(prompts.CLARITY_SYSTEM),
            HumanMessage(f"Request: {_req_json(req)}\nRule-based flags: {flags}\n"
                         f"Previous Q&A: {[q.model_dump() for q in qa]}")])
    except llm_mod.StructuredOutputError as exc:      # LLM down / quota: use rule-based check only
        check = ClarityCheck(is_clear=not flags, reason=f"LLM clarity check unavailable ({type(exc).__name__}); used rules only")
        note = f"Clarity check fell back to rules only because the LLM failed: {exc}"
        if flags and rounds < config.MAX_CLARIFY_ROUNDS:
            return {"needs_clarification": True, "run_notes": [note],
                    "questions": [f"What specific kind of '{req.role}' do you mean (field or specialisation)?"
                                  if "generic" in " ".join(flags) else
                                  "Could you be more specific about the role and location?"]}
        return {"needs_clarification": False, "questions": [], "run_notes": [note]}
    needs = (not check.is_clear) or bool(flags)
    questions = [q for q in check.questions if q.strip()][:3]
    if needs and not questions:
        questions = [f"What specific kind of '{req.role}' do you mean (field or specialisation)?"
                     if flags else "Could you be more specific about the role and location?"]
    if needs and rounds >= config.MAX_CLARIFY_ROUNDS:       # don't loop forever
        return {"needs_clarification": False, "questions": [],
                "assumptions": [f"Request still ambiguous after {rounds} rounds ({check.reason or flags}); "
                                "proceeded with the best interpretation."]}
    return {"needs_clarification": needs, "questions": questions if needs else []}


def route_after_clarity(state: ScoutState) -> str:          # conditional edge #1
    return "ask_user" if state.get("needs_clarification") else "plan_search"


def ask_user(state: ScoutState) -> dict:
    """PAUSE. Everything before interrupt() re-runs on resume, so it is kept side-effect free."""
    questions = state["questions"]
    answers = interrupt({"type": "clarify", "questions": questions})
    return {"clarifications": normalise_answers(questions, answers),
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}


def merge_answers(state: ScoutState) -> dict:
    latest = state["clarifications"][-len(state["questions"]):]
    try:
        out = llm_mod.structured_call(ClarifiedRequest, [
            SystemMessage(prompts.MERGE_SYSTEM),
            HumanMessage(f"Original request: {_req_json(state['request'])}\n"
                         f"Q&A: {[q.model_dump() for q in latest]}")])
    except llm_mod.StructuredOutputError as exc:      # keep request, record the raw answers
        answers = "; ".join(f"{q.question} -> {q.answer}" for q in latest)
        return {"assumptions": [f"Could not merge answers automatically; proceeded with the original "
                                f"request. User answers: {answers}"],
                "run_notes": [f"Answer merge failed because the LLM failed: {exc}"]}
    return {"request": out.request, "assumptions": out.assumptions}


# =============================================================================
# Planning (optional pause #2)
# =============================================================================
def plan_search(state: ScoutState) -> dict:
    req = state["request"]
    qa = [q.model_dump() for q in state.get("clarifications", [])]
    try:
        plan = llm_mod.structured_call(SearchPlan, [
            SystemMessage(prompts.PLAN_SYSTEM),
            HumanMessage(f"Request: {_req_json(req)}\nClarifications: {qa}")])
    except llm_mod.StructuredOutputError as exc:           # deterministic fallback plan
        plan = SearchPlan(title_variants=[req.role], where=req.location, country="us",
                          assumptions=["Planner failed; defaulted to country 'us'"])
        return {"search_plan": plan, "run_notes": [f"Plan fallback used: {exc}"]}
    plan = plan.model_copy(update={
        "country": plan.country.lower().strip(),
        "title_variants": [t for t in plan.title_variants if t.strip()] or [req.role]})
    return {"search_plan": plan, "assumptions": plan.assumptions}


def route_after_plan(state: ScoutState) -> str:
    return "approve_plan" if state.get("require_plan_approval") else "fetch_postings"


def approve_plan(state: ScoutState) -> dict:
    """PAUSE #2: user approves or edits the plan before any API call is made."""
    plan = state["search_plan"]
    decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    if isinstance(decision, dict) and decision.get("action") == "edit":
        allowed = {"title_variants", "where", "country", "max_days_old", "target_postings"}
        edits = {k: v for k, v in decision.items() if k in allowed and v not in (None, "", [])}
        plan = plan.model_copy(update=edits)
        return {"search_plan": plan, "run_notes": [f"User edited the search plan: {sorted(edits)}"]}
    return {"run_notes": ["User approved the search plan."]}


# =============================================================================
# Fetching with tool calling
# =============================================================================
def fetch_postings(state: ScoutState) -> dict:
    plan = state["search_plan"]
    postings = list(state.get("postings", []))
    msgs = [SystemMessage(prompts.FETCH_SYSTEM),
            HumanMessage(f"Search plan: {plan.model_dump_json()}\n"
                         f"Unique postings collected so far: {len(postings)}")]
    notes: list[str] = []
    calls = 0

    def run_tool(args: dict) -> dict:
        nonlocal postings, calls
        calls += 1
        try:
            res = search_jobs.invoke(args)
        except Exception as exc:                            # bad tool args from the model
            res = {"ok": False, "error": f"invalid tool call: {exc}", "postings": [],
                   "total_available": 0}
        before = len(postings)
        postings = merge_postings(postings, [Posting.model_validate(p) for p in res["postings"]])
        if not res["ok"]:
            notes.append(f"search_jobs error for '{args.get('what')}': {res['error']}")
        return {"ok": res["ok"], "error": res["error"], "returned": len(res["postings"]),
                "new_unique": len(postings) - before, "total_unique_so_far": len(postings),
                "total_available_for_query": res["total_available"]}

    try:
        model = llm_mod.get_llm().bind_tools([search_jobs])
    except Exception as exc:                                 # LLM unavailable: direct searches below
        model = None
        notes.append(f"Fetch error: model unavailable for tool calling: {exc}")

    for _ in range(config.MAX_MODEL_TURNS_PER_FETCH if model else 0):
        try:
            ai = model.invoke(msgs)
        except Exception as exc:                             # quota / network failure mid-loop
            notes.append(f"Fetch error: model call failed, continuing without it: {exc}")
            break
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            if calls >= config.MAX_TOOL_CALLS_PER_FETCH:
                summary = {"ok": False, "error": "tool-call budget used up; reply DONE"}
            else:
                summary = run_tool(tc["args"])
            msgs.append(ToolMessage(content=json.dumps(summary), tool_call_id=tc["id"]))
        if calls >= config.MAX_TOOL_CALLS_PER_FETCH:
            break

    if calls == 0:                                           # model skipped the tool: do it ourselves
        notes.append("Model made no tool calls (or was unavailable); ran one search per title variant directly.")
        for title in plan.title_variants:
            run_tool({"what": title, "where": plan.where, "country": plan.country,
                      "page": 1, "max_days_old": plan.max_days_old})
    notes.append(f"Fetch round: {calls} API calls, {len(postings)} unique postings so far.")
    return {"postings": postings, "run_notes": notes}


def route_after_fetch(state: ScoutState):                    # conditional edge #2
    postings, plan = state["postings"], state["search_plan"]
    relevant = count_title_relevant(postings, plan.title_variants)
    if relevant < config.MIN_POSTINGS and state.get("retry_count", 0) < config.MAX_BROADEN_RETRIES:
        return "broaden_search"
    if not postings:
        return "no_data_brief"
    pool = postings[:config.MAX_POSTINGS_ANALYSED]
    req = state["request"]
    return [Send("analyse_batch", {"batch_id": i // config.BATCH_SIZE,
                                   "postings": pool[i:i + config.BATCH_SIZE],
                                   "role": req.role})
            for i in range(0, len(pool), config.BATCH_SIZE)]


_SENIORITY = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|head of|entry[- ]level)\b", re.I)


def broaden_search(state: ScoutState) -> dict:
    """Retry 1: longer date window, drop seniority words. Retry 2: wider location + longer window."""
    plan, n = state["search_plan"], state.get("retry_count", 0) + 1
    if n == 1:
        titles = list(dict.fromkeys(_SENIORITY.sub("", t).strip() for t in plan.title_variants))
        new = plan.model_copy(update={"title_variants": [t for t in titles if t],
                                      "max_days_old": max(plan.max_days_old, 90)})
        note = "Broadened (retry 1): 90-day window, seniority words removed from titles."
    else:
        new = plan.model_copy(update={"where": plan.broader_location or "", "max_days_old": 180})
        note = (f"Broadened (retry 2): location widened to "
                f"'{plan.broader_location or plan.country.upper() + ' (nationwide)'}', 180-day window.")
    return {"search_plan": new, "retry_count": n, "run_notes": [note]}


# =============================================================================
# Batched analysis (parallel workers via Send)
# =============================================================================
def analyse_batch(batch: dict) -> dict:
    postings: list[Posting] = batch["postings"]
    ids = [p.id for p in postings]
    payload = [{"id": p.id, "title": p.title, "company": p.company,
                "text": p.description[:config.DESC_CHARS]} for p in postings]
    try:
        out = llm_mod.structured_call(BatchAnalysis, [
            SystemMessage(prompts.BATCH_SYSTEM.format(role=batch["role"])),
            HumanMessage(json.dumps(payload))])
        valid = [e for e in out.extractions if e.posting_id in set(ids)]
        return {"batch_results": [BatchResult(batch_id=batch["batch_id"], posting_ids=ids,
                                              extractions=valid)]}
    except llm_mod.StructuredOutputError as exc:
        return {"batch_results": [BatchResult(batch_id=batch["batch_id"], posting_ids=ids,
                                              error=str(exc))],
                "run_notes": [f"Batch {batch['batch_id']} failed analysis and was skipped: {exc}"]}


def compute_stats(state: ScoutState) -> dict:
    plan, req = state["search_plan"], state["request"]
    results = state.get("batch_results", [])
    ok = [b for b in results if not b.error]
    analysed = {pid for b in ok for pid in b.posting_ids}
    stats = compute_market_stats(
        state["postings"], [e for b in ok for e in b.extractions], analysed,
        market_currency=config.COUNTRY_CURRENCY.get(plan.country, "USD"),
        target_currency=req.currency)
    notes = []
    if len(state["postings"]) > config.MAX_POSTINGS_ANALYSED:
        notes.append(f"Only the {config.MAX_POSTINGS_ANALYSED} most recent of "
                     f"{len(state['postings'])} postings were analysed (cost cap).")
    if state.get("retry_count", 0) >= config.MAX_BROADEN_RETRIES and \
            count_title_relevant(state["postings"], plan.title_variants) < config.MIN_POSTINGS:
        notes.append(f"Fewer than {config.MIN_POSTINGS} postings found even after "
                     f"{config.MAX_BROADEN_RETRIES} broadening retries; results are indicative only.")
    if len(ok) < len(results):
        notes.append(f"{len(results) - len(ok)} of {len(results)} analysis batches failed and were excluded.")
    return {"stats": stats, "run_notes": notes}


# =============================================================================
# Brief
# =============================================================================
def _fallback_draft(stats: MarketStats, req: HiringRequest) -> BriefDraft:
    """Template brief used if the LLM cannot produce valid output."""
    s = stats.salary
    ins = [{"statement": f"{stats.postings_relevant} relevant postings from {stats.distinct_employers} "
                         f"employers were found for {req.role} in {req.location}.",
            "topic": "demand", "postings_count": stats.postings_relevant}]
    if s.median:
        ins.append({"statement": f"Median disclosed salary is {s.currency} {s.median:,.0f}/year "
                                 f"(middle 50%: {s.p25:,.0f} to {s.p75:,.0f}); {s.disclosure_rate:.0%} of "
                                 "postings disclose pay.", "topic": "compensation",
                    "postings_count": s.n_with_salary})
    for k in stats.top_skills[:3]:
        ins.append({"statement": f"{k.skill} appears in {k.share:.0%} of relevant postings.",
                    "topic": "skills", "postings_count": k.postings})
    return BriefDraft(summary=f"Found {stats.postings_relevant} relevant postings for {req.role} in "
                              f"{req.location}. (Template summary: the language model was unavailable.)",
                      insights=ins, suggested_job_title=req.role,
                      lead_skills=[k.skill for k in stats.top_skills[:5]])


def _assemble_brief(state: ScoutState, stats: MarketStats, draft: BriefDraft,
                    outlook: tuple[str, str], extra_warnings: list[str]) -> MarketBrief:
    req, s = state["request"], stats.salary
    insights = []
    for d in draft.insights:
        count = {"demand": stats.postings_relevant, "compensation": s.n_with_salary}.get(
            d.topic, min(max(d.postings_count, 0), stats.postings_relevant))   # numbers trace to stats
        if count <= 0 and d.topic != "demand":
            continue
        level, why = confidence_for(count, d.topic, stats)
        insights.append(Insight(statement=d.statement, topic=d.topic, postings_count=count,
                                confidence=level, confidence_reason=why))
    allowed = {k.skill.lower() for k in stats.top_skills}
    lead = [x for x in draft.lead_skills if x.lower() in allowed][:6] or \
           [k.skill for k in stats.top_skills[:5]]
    band = SalaryBand(low=s.p25, high=s.p75, currency=s.currency, period=s.period,
                      basis=f"Middle 50% of {s.n_with_salary} postings with disclosed pay "
                            f"({s.disclosure_rate:.0%} of relevant postings)") \
        if s.p25 is not None and s.n_with_salary >= 3 else None
    rating, reason = outlook
    notes = RunNotes(questions_and_answers=state.get("clarifications", []),
                     postings_fetched=stats.postings_fetched, postings_analysed=stats.postings_analysed,
                     postings_relevant=stats.postings_relevant,
                     broaden_retries_used=state.get("retry_count", 0),
                     assumptions=state.get("assumptions", []),
                     warnings=[n for n in state.get("run_notes", [])
                               if any(w in n.lower() for w in ("error", "failed", "fewer", "only", "fallback", "cap"))]
                              + extra_warnings)
    return MarketBrief(request=req, summary=draft.summary, insights=insights,
                       recommendations=Recommendations(suggested_job_title=draft.suggested_job_title,
                                                       salary_band=band, lead_skills=lead),
                       hiring_outlook=HiringOutlook(rating=rating, reason=reason),
                       stats=stats, run_notes=notes)


def write_brief(state: ScoutState) -> dict:
    stats, req = state["stats"], state["request"]
    outlook = hiring_outlook(stats)
    warnings: list[str] = []
    if stats.postings_relevant == 0:
        return no_data_brief(state)
    try:
        draft = llm_mod.structured_call(BriefDraft, [
            SystemMessage(prompts.BRIEF_SYSTEM),
            HumanMessage(f"Request: {_req_json(req)}\nAssumptions: {state.get('assumptions', [])}\n"
                         f"Stats JSON: {stats.model_dump_json()}\n"
                         f"Hiring outlook (already decided, mention if useful): {outlook}")])
    except llm_mod.StructuredOutputError as exc:
        draft = _fallback_draft(stats, req)
        warnings.append(f"Brief text fell back to a template because the LLM failed: {exc}")
    brief = _assemble_brief(state, stats, draft, outlook, warnings)
    return {"brief": brief, "markdown": to_markdown(brief)}


def no_data_brief(state: ScoutState) -> dict:
    """Graceful end when nothing usable was found (API down, niche role, bad credentials)."""
    req = state["request"]
    stats = state.get("stats") or MarketStats(postings_fetched=len(state.get("postings", [])))
    draft = BriefDraft(
        summary=(f"No usable postings were found for {req.role} in {req.location}, so no market "
                 "conclusions can be drawn. Check the run notes for API errors or try a broader request."),
        insights=[], suggested_job_title=req.role, lead_skills=[])
    brief = _assemble_brief(state, stats, draft, ("Competitive", "No data available; neutral default, not a finding."), [])
    return {"brief": brief, "markdown": to_markdown(brief)}