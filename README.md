# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed **talent market brief**: how many jobs are open, what they pay, which skills employers
want, and how hard the role will be to hire. Data comes from real postings (Adzuna API).

## How it works

```mermaid
flowchart TD
    A[intake] --> B[check_clarity]
    B -- ambiguous --> C["ask_user (interrupt)"]
    C --> D[merge_answers] --> B
    B -- clear --> E[plan_search]
    E -- optional --> F["approve_plan (interrupt)"] --> G
    E --> G[fetch_postings: LLM + search_jobs tool]
    G -- "too few and retries < 2" --> H[broaden_search] --> G
    G -- nothing found --> N[no_data_brief]
    G -- enough, or retries used up --> I["analyse_batch x N (Send, parallel)"]
    I --> J[compute_stats: pure Python] --> K[write_brief: Pydantic] --> Z((END))
    N --> Z
```

| Step | What happens | Who does it |
|---|---|---|
| Clarity check | Rule guard for generic roles + LLM check returns 0-3 questions | graph decision #1 |
| Pause | `interrupt()` shows questions; `Command(resume=answers)` continues on the same `thread_id` | human |
| Plan | Title variants, location, country code, date window, target count | LLM (Pydantic) |
| Fetch | Model decides which `search_jobs` calls to make (tool calling); results deduped | LLM + tool |
| Enough? | Title-relevant postings >= `MIN_POSTINGS` (30), else broaden (max 2x) | graph decision #2 |
| Analyse | Batches of 50 fan out with `Send`; LLM only extracts *relevance + skills* | LLM |
| Stats | Counts, median, quartiles, disclosure rate, skill shares, recency | **Python** |
| Brief | LLM writes summary/insights; code sets confidence, salary band, outlook | LLM + Python |

### Key design decisions
- **Every number is computed in Python**, never by the LLM. The LLM extracts; code counts. The brief
  writer is told to use only the stats JSON, and insight counts are overridden from the stats.
- **Typed state** (`scout/state.py`): each field has one owning node; only lists written by several
  nodes/parallel workers use reducers (`operator.add`).
- **Broadening**: retry 1 = 90-day window and drop seniority words; retry 2 = wider location
  (e.g. city -> state) and 180-day window. Then it continues and says so in the run notes.
- **Salary**: one currency, annual. Adzuna *predicted* salaries are excluded (not employer-disclosed),
  tiny values are treated as hourly (x2080), ambiguous 500-10,000 values are excluded and counted.
- **Confidence tags** (by number of postings behind the insight): **High >= 50**, **Medium 15-49**,
  **Low < 15**. Compensation insights drop one level if the pay spread is wide (IQR/median > 0.6) or
  pay disclosure < 30%. Rationale: below ~15 a single employer can dominate; ~50 is where percentages stabilise.
- **Hiring outlook** is a transparent rule-based proxy (`stats.hiring_outlook`): +1/+2 for volume,
  +1 for 20+ competing employers, +1 for a demanding common skill set, +1 for fresh postings,
  +1 for wide pay spread. >=4 Hard to fill, 2-3 Competitive, <=1 Favourable. Under 10 relevant postings
  it returns a neutral "Competitive" and says the data is too thin.
- **Robustness**: structured-output retries + optional fallback model; template brief if the LLM fails
  entirely; failed batches are excluded and reported; the tool never raises (returns `ok/error`);
  429/5xx/timeouts use exponential backoff; zero results end in a clear "no data" brief.
- **Extras included**: second pause (approve/edit plan), parallel batches with `Send`, retry + fallback
  model, Streamlit UI, long-term memory (`InMemoryStore` remembers your currency across runs).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add Adzuna keys (free: developer.adzuna.com) and an LLM key
```

## Run

```bash
# Clear request: goes straight through
python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/clear_data_analyst

# Ambiguous request: pauses and asks 1-3 questions in the terminal
python run_cli.py --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas

# Also pause to approve/edit the search plan
python run_cli.py --role "Data Analyst" --location "Bangalore" --approve-plan

# Web UI
streamlit run app.py

# Tests (no API keys needed: scripted fake LLM + fake jobs API)
python -m pytest -q
```

Switch provider by changing `LLM_MODEL` (e.g. `openai:gpt-4o`) and installing the matching
`langchain-<provider>` package.

## Project layout
```
scout/state.py    typed graph state          scout/nodes.py   nodes + routing functions
scout/models.py   Pydantic schemas           scout/tools.py   Adzuna @tool (backoff, never raises)
scout/stats.py    deterministic stats        scout/llm.py     structured output + retry + fallback
scout/graph.py    graph wiring               scout/render.py  Markdown brief
run_cli.py / app.py   CLI and Streamlit UI    tests/           stats + end-to-end graph tests
```

## Known limitations
- Adzuna descriptions are **truncated snippets**, so skills mentioned only deep in a posting are missed.
- The hiring outlook measures **demand-side pressure only**; there is no candidate-supply data.
- Salary coverage varies by country (India is often sparse); hourly/monthly detection is heuristic.
- The "enough postings" check uses a title-token match; the LLM relevance filter runs later, so
  a few retries can be triggered or skipped slightly wrongly.
- Currency conversion uses approximate static rates, and is used only if you ask for another currency.
- `MemorySaver` / `InMemoryStore` are in-process: pauses and preferences are lost on restart.
- Postings are capped (`MAX_POSTINGS_ANALYSED=400`) for cost; the brief says when the cap applies.
