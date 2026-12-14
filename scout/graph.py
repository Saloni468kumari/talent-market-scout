"""Graph wiring."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name in ("intake", "check_clarity", "ask_user", "merge_answers", "plan_search",
                 "approve_plan", "fetch_postings", "broaden_search", "analyse_batch",
                 "compute_stats", "write_brief", "no_data_brief"):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    # Decision 1: clarify or skip
    g.add_conditional_edges("check_clarity", nodes.route_after_clarity,
                            {"ask_user": "ask_user", "plan_search": "plan_search"})
    g.add_edge("ask_user", "merge_answers")
    g.add_edge("merge_answers", "check_clarity")          # re-check after the answers
    g.add_conditional_edges("plan_search", nodes.route_after_plan,
                            {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"})
    g.add_edge("approve_plan", "fetch_postings")
    # Decision 2: enough postings? broaden (max 2x) / analyse (Send fan-out) / no data
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch,
                            {"broaden_search": "broaden_search", "analyse_batch": "analyse_batch",
                             "no_data_brief": "no_data_brief"})  # Send(...) targets analyse_batch
    g.add_edge("broaden_search", "fetch_postings")
    g.add_edge("analyse_batch", "compute_stats")          # fan-in after all workers finish
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)
    g.add_edge("no_data_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store)
