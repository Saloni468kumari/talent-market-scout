"""CLI runner. Handles the human-in-the-loop pauses in the terminal.

  python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/clear_data_analyst
  python run_cli.py --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas
"""
import argparse
import json
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import build_graph


def handle_interrupt(payload: dict):
    if payload["type"] == "clarify":
        print("\nThe agent needs a few details:")
        return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
    plan = payload["plan"]
    print("\nProposed search plan:\n" + json.dumps(plan, indent=2))
    if input("Approve? [Y/n] ").strip().lower() in ("", "y", "yes"):
        return {"action": "approve"}
    edits = {"action": "edit"}
    if t := input("  Title variants (comma separated, blank = keep): ").strip():
        edits["title_variants"] = [x.strip() for x in t.split(",")]
    if w := input("  Location (blank = keep): ").strip():
        edits["where"] = w
    if d := input("  Max days old (blank = keep): ").strip():
        edits["max_days_old"] = int(d)
    return edits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--seniority")
    ap.add_argument("--remote")
    ap.add_argument("--currency")
    ap.add_argument("--approve-plan", action="store_true", help="enable the 2nd pause")
    ap.add_argument("--out", help="folder to save brief.json / brief.md / questions.json")
    a = ap.parse_args()

    graph = build_graph(MemorySaver(), InMemoryStore())
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}       # same thread_id on every resume
    request = {k: v for k, v in dict(role=a.role, location=a.location, seniority=a.seniority,
                                     remote=a.remote, currency=a.currency).items() if v}
    result = graph.invoke({"request": request, "user_id": "cli-user",
                           "require_plan_approval": a.approve_plan}, cfg)
    while "__interrupt__" in result:
        result = graph.invoke(Command(resume=handle_interrupt(result["__interrupt__"][0].value)), cfg)

    print("\n" + result["markdown"])
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(result["brief"].model_dump_json(indent=2))
        (out / "brief.md").write_text(result["markdown"])
        qa = [q.model_dump() for q in result.get("clarifications", [])]
        (out / "questions.json").write_text(json.dumps(qa, indent=2))
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
