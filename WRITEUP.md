# Talent Market Scout: Write-up

## Architecture
A LangGraph `StateGraph` over a typed `ScoutState`. Nodes: intake -> check_clarity -> (ask_user ->
merge_answers -> check_clarity) -> plan_search -> (approve_plan) -> fetch_postings -> (broaden_search ->
fetch_postings) -> analyse_batch x N -> compute_stats -> write_brief. Both routing decisions
(clarify or skip; enough postings or broaden) are conditional edges, so they are visible in the graph
rather than hidden in node code. State fields have a single owner node; only `clarifications`,
`batch_results`, `assumptions` and `run_notes` use `operator.add` reducers, because parallel `Send`
workers and several nodes append to them.

The main principle: **the LLM extracts, Python counts.** The model judges relevance and lists skills per
posting; medians, quartiles, disclosure rate, skill shares (once per posting, variants merged),
confidence tags, salary band and hiring outlook are deterministic code. The brief writer only sees
the stats JSON, and insight counts are overwritten from stats, so every number traces to postings.
Output is always a Pydantic model (`with_structured_output`), with retry, an optional fallback model
and a template brief as the last resort.

## Human-in-the-loop
`ask_user` calls `interrupt({questions})`. The checkpointer (`MemorySaver`) stores state at that point;
the caller resumes with `Command(resume=answers)` on the same `thread_id`. On resume the node restarts
from its top and `interrupt()` returns the answers, so code before it is side-effect free. `merge_answers`
folds the answers into the request and records assumptions for vague replies; control returns to
`check_clarity`, capped at 2 rounds so a vague user cannot loop the agent. An optional second pause
lets the user approve or edit the search plan before any API call.

## Failure modes (honest)
- Observed in my run (Data Analyst, Bangalore): only 7% of postings (3 of 42) disclosed a
  salary, so the salary band rests on very thin evidence. The agent correctly tagged it
  Low confidence, but the band should not be shared with a client as reliable.
- Of 141 postings fetched, only 42 were relevant; the job API's keyword search is loose
  and returns unrelated roles, so the title filter and LLM relevance step matter a lot.
- Skill shares are low (SQL appeared in only 12% of postings) because Adzuna returns
  truncated descriptions; real skill demand is likely higher.
- The LLM hit a free-tier daily quota during the brief step, so the agent fell back to a
  template summary instead of crashing. This shows the fallback works, but the summary
  quality drops in that case.

## What's next
Live FX rates; a persistent checkpointer (SQLite/Postgres) and store; multiple job sources to reduce
single-API bias; full job descriptions instead of snippets; an evaluation set that compares extracted
skills with hand labels; time-series (postings per week) to show trend, not just a snapshot.
