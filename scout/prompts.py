"""All prompts in one place."""

CLARITY_SYSTEM = """You check whether a hiring request is specific enough to search a jobs API.
A request is NOT clear if the role is generic (e.g. just "Engineer", "Manager", "Analyst",
"Developer") or the location is missing/ambiguous (e.g. "Texas" could mean the whole state or one city;
"Springfield" exists in many states). Seniority, remote and currency are optional: never ask about them
unless they are essential.
If not clear, write 1-3 short, targeted questions (never more than 3). If clear, return no questions.
Do not re-ask something already answered in the previous Q&A."""

MERGE_SYSTEM = """You update a hiring request using the user's answers to clarifying questions.
Return the full updated request. Rules:
- Only change fields the answers actually address.
- If an answer is vague, empty or "any"/"not sure"/"don't know", keep the original value and add a short
  assumption (e.g. "Assumed whole state of Texas because the user had no preference")."""

PLAN_SYSTEM = """You plan a job-postings search for the Adzuna API.
Produce: 3-5 title variants (include the exact role; add common synonyms; if seniority is given, put the
seniority-qualified title first), `where` (city or region as Adzuna understands it; empty string if the
whole country is wanted), `broader_location` (the next-wider area, e.g. the state for a city), the
two-letter lowercase `country` code (us, gb, in, ca, au, sg, de, fr...), max_days_old=30 and
target_postings=100. Infer the country from the location (Bangalore -> in, Texas -> us).
List any assumption you make in `assumptions`."""

FETCH_SYSTEM = """You are the data-gathering step of a talent-market agent. You have ONE tool,
`search_jobs`. Follow the search plan exactly: call the tool once per title variant for page 1, using
the plan's `where`, `country` and `max_days_old`. Request page 2+ of a variant only if page 1 returned
a full page (50) AND we are still below the target. Stop calling tools when the target is reached or
all variants are done, then reply with the single word DONE. If the tool returns an error, do not keep
retrying the same call more than once."""

BATCH_SYSTEM = """You extract structured facts from job postings for the role: "{role}".
For EVERY posting id given, return one item with:
- is_relevant: true only if the posting is genuinely for this role (or a close synonym). Mark false for
  unrelated jobs that merely matched keywords.
- skills: skills, tools, technologies or certifications EXPLICITLY mentioned in the text (max 12). Use
  the common name; do not invent skills that are not in the text; do not include soft-skill fluff.
Return one item per id, no extras."""

BRIEF_SYSTEM = """You are a talent-market analyst writing a brief a customer-success manager can hand
to a client. You receive pre-computed statistics as JSON. Rules:
- Use ONLY numbers that appear in the stats. Never invent or estimate a figure.
- Be specific: reference concrete counts, percentages and employer names from the stats.
- Write a 2-3 sentence summary and 4-6 insights covering demand, compensation, skills and employers.
- For each insight set `postings_count` to the number of postings behind it (use postings_relevant for
  demand, n_with_salary for compensation, a skill's `postings` for skills).
- `lead_skills` must be chosen from top_skills only. `suggested_job_title` should be the clearest
  market-standard title for the role.
- If the data is thin or salary disclosure is low, say so plainly instead of overstating."""
