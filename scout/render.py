"""Markdown rendering of the brief."""
from .models import MarketBrief


def _money(v, cur):
    return f"{cur} {v:,.0f}" if v is not None else "n/a"


def to_markdown(b: MarketBrief) -> str:
    r, s, rec, n = b.request, b.stats, b.recommendations, b.run_notes
    L = [f"# Talent Market Brief: {r.role}, {r.location}", "",
         f"**Hiring outlook: {b.hiring_outlook.rating}**. {b.hiring_outlook.reason}", "",
         "## Summary", b.summary, "", "## Insights"]
    for i in b.insights:
        L.append(f"- **[{i.confidence}]** {i.statement} _(based on {i.postings_count} postings; "
                 f"{i.confidence_reason})_")
    L += ["", "## Recommendations", f"- **Suggested job title:** {rec.suggested_job_title}"]
    if rec.salary_band:
        sb = rec.salary_band
        L.append(f"- **Salary band ({sb.period}):** {_money(sb.low, sb.currency)} to "
                 f"{_money(sb.high, sb.currency)}. _{sb.basis}_")
    else:
        L.append("- **Salary band:** not enough disclosed salaries to recommend one.")
    L.append("- **Lead the job description with:** " + (", ".join(rec.lead_skills) or "n/a"))

    sal = s.salary
    L += ["", "## Market snapshot", "| Metric | Value |", "|---|---|",
          f"| Postings fetched / analysed / relevant | {s.postings_fetched} / {s.postings_analysed} / {s.postings_relevant} |",
          f"| Distinct employers | {s.distinct_employers} |",
          f"| Posted in last 7 / 14 / 30 days | {s.recency.share_last_7_days:.0%} / "
          f"{s.recency.share_last_14_days:.0%} / {s.recency.share_last_30_days:.0%} |",
          f"| Pay disclosed | {sal.disclosure_rate:.0%} ({sal.n_with_salary} postings) |",
          f"| Median salary ({sal.period}) | {_money(sal.median, sal.currency)} |",
          f"| Middle 50% | {_money(sal.p25, sal.currency)} to {_money(sal.p75, sal.currency)} |", ""]
    if s.top_employers:
        L += ["**Top employers:** " + ", ".join(f"{e.employer} ({e.postings})" for e in s.top_employers[:8]), ""]
    if s.top_skills:
        L += ["**Most requested skills (share of relevant postings):** "
              + ", ".join(f"{k.skill} {k.share:.0%}" for k in s.top_skills[:10]), ""]

    L += ["## Run notes",
          f"- Postings fetched: {n.postings_fetched}; analysed: {n.postings_analysed}; "
          f"relevant: {n.postings_relevant}; broaden retries used: {n.broaden_retries_used}"]
    if n.questions_and_answers:
        L.append("- Clarifying questions and answers:")
        L += [f"  - Q: {qa.question} -> A: {qa.answer}" for qa in n.questions_and_answers]
    else:
        L.append("- No clarifying questions were needed.")
    if n.assumptions:
        L.append("- Assumptions:")
        L += [f"  - {a}" for a in n.assumptions]
    if n.warnings:
        L.append("- Warnings:")
        L += [f"  - {w}" for w in n.warnings]
    L += sal.notes and ["- Salary handling:"] + [f"  - {x}" for x in sal.notes] or []
    return "\n".join(L) + "\n"
