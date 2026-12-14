"""Deterministic statistics. The LLM only extracts (relevance, skills); everything
that is a number in the brief is computed here, so it traces back to postings."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from . import config
from .models import (EmployerCount, MarketStats, Posting, PostingExtraction,
                     RecencyStats, SalaryStats, SkillCount)

# ---------- Skill canonicalisation ---------------------------------------------
_ALIASES = {  # normalised variant -> display name
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "nodejs": "Node.js", "node": "Node.js",
    "reactjs": "React", "react": "React",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "mspowerbi": "Power BI",
    "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel", "advancedexcel": "Excel",
    "py": "Python", "python3": "Python", "python": "Python",
    "sqlserver": "SQL Server", "mssql": "SQL Server", "microsoftsqlserver": "SQL Server",
    "mysql": "MySQL", "gcp": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "googlecloud": "Google Cloud", "aws": "AWS", "amazonwebservices": "AWS",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "gsheets": "Google Sheets", "googlesheets": "Google Sheets",
    "tableau": "Tableau", "sql": "SQL", "r": "R",
}


def _key(skill: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", skill.lower())


def canonical_skill(skill: str) -> tuple[str, str]:
    """Return (merge_key, display_name)."""
    k = _key(skill)
    if k in _ALIASES:
        disp = _ALIASES[k]
        return _key(disp), disp
    return k, skill.strip()


# ---------- Salary -------------------------------------------------------------
_HOURLY_RE = re.compile(r"per hour|/\s*hr|/\s*hour|hourly", re.I)
_MONTHLY_RE = re.compile(r"per month|/\s*month|monthly", re.I)


def normalise_salary(p: Posting) -> tuple[Optional[float], str]:
    """Return (annual_midpoint or None, status) where status is
    ok | hourly | monthly | ambiguous | none."""
    lo, hi = p.salary_min, p.salary_max
    if not lo and not hi:
        return None, "none"
    lo = lo or hi
    hi = hi or lo
    mid = (lo + hi) / 2
    if mid <= 0:
        return None, "none"
    text = p.description or ""
    if _HOURLY_RE.search(text) and mid < 1000:
        return mid * config.HOURS_PER_YEAR, "hourly"
    if _MONTHLY_RE.search(text) and mid < 100_000:
        return mid * 12, "monthly"
    if mid < config.HOURLY_BELOW:
        return mid * config.HOURS_PER_YEAR, "hourly"
    if mid < config.AMBIGUOUS_BELOW:
        return None, "ambiguous"
    return mid, "ok"


def percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _convert(amount: float, src: str, dst: str) -> float:
    return amount / config.FX_PER_USD[src] * config.FX_PER_USD[dst]


def compute_salary(relevant: list[Posting], market_currency: str,
                   target_currency: Optional[str]) -> SalaryStats:
    s = SalaryStats(currency=market_currency)
    values: list[float] = []
    for p in relevant:
        if p.salary_is_predicted:
            s.n_excluded_predicted += 1   # Adzuna's estimate, not employer-disclosed
            continue
        annual, status = normalise_salary(p)
        if status == "ambiguous":
            s.n_excluded_ambiguous += 1
        elif annual:
            if status == "hourly":
                s.n_converted_hourly += 1
            values.append(annual)
    s.n_with_salary = len(values)
    s.disclosure_rate = round(len(values) / len(relevant), 3) if relevant else 0.0

    if (target_currency and target_currency.upper() != market_currency
            and target_currency.upper() in config.FX_PER_USD
            and market_currency in config.FX_PER_USD):
        values = [_convert(v, market_currency, target_currency.upper()) for v in values]
        s.currency = target_currency.upper()
        s.notes.append(f"Converted {market_currency}->{s.currency} with approximate static FX rates.")
    if values:
        s.median = round(statistics.median(values))
        s.p25, s.p75 = round(percentile(values, 0.25)), round(percentile(values, 0.75))
        s.minimum, s.maximum = round(min(values)), round(max(values))
    if s.n_excluded_predicted:
        s.notes.append(f"{s.n_excluded_predicted} postings excluded: salary was an Adzuna estimate.")
    if s.n_excluded_ambiguous:
        s.notes.append(f"{s.n_excluded_ambiguous} postings excluded: salary period ambiguous.")
    if s.n_converted_hourly:
        s.notes.append(f"{s.n_converted_hourly} hourly rates annualised (x{config.HOURS_PER_YEAR}h).")
    return s


# ---------- Recency ------------------------------------------------------------
def _age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max((now - dt).total_seconds() / 86400, 0)
    except ValueError:
        return None


def compute_recency(relevant: list[Posting], now: Optional[datetime] = None) -> RecencyStats:
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.created, now) for p in relevant) if a is not None]
    if not ages:
        return RecencyStats()
    share = lambda d: round(sum(a <= d for a in ages) / len(ages), 3)  # noqa: E731
    return RecencyStats(share_last_7_days=share(7), share_last_14_days=share(14),
                        share_last_30_days=share(30), median_age_days=round(statistics.median(ages), 1))


# ---------- Main ---------------------------------------------------------------
def compute_market_stats(postings: list[Posting], extractions: list[PostingExtraction],
                         analysed_ids: set[str], market_currency: str,
                         target_currency: Optional[str] = None, top_n: int = 10) -> MarketStats:
    by_id = {p.id: p for p in postings}
    seen: set[str] = set()
    relevant: list[Posting] = []
    skill_counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for e in extractions:
        if e.posting_id in seen or e.posting_id not in by_id:
            continue
        seen.add(e.posting_id)
        if not e.is_relevant:
            continue
        relevant.append(by_id[e.posting_id])
        keys = set()                      # a skill counts once per posting
        for raw in e.skills[:12]:
            if not raw.strip():
                continue
            k, disp = canonical_skill(raw)
            if k:
                keys.add(k)
                display.setdefault(k, disp)
        skill_counts.update(keys)

    n = len(relevant)
    employers = Counter(p.company for p in relevant if p.company and p.company != "Unknown")
    return MarketStats(
        postings_fetched=len(postings),
        postings_analysed=len(analysed_ids),
        postings_relevant=n,
        distinct_employers=len(employers),
        top_employers=[EmployerCount(employer=k, postings=v) for k, v in employers.most_common(top_n)],
        recency=compute_recency(relevant),
        salary=compute_salary(relevant, market_currency, target_currency),
        top_skills=[SkillCount(skill=display[k], postings=v, share=round(v / n, 3))
                    for k, v in skill_counts.most_common(top_n)] if n else [],
    )


# ---------- Rubrics: confidence & outlook ---------------------------------------
def confidence_for(count: int, topic: str, stats: MarketStats) -> tuple[str, str]:
    """High >= CONF_HIGH postings, Medium >= CONF_MEDIUM, else Low. Compensation is
    downgraded one level when evidence is mixed (wide spread or low disclosure)."""
    level = "High" if count >= config.CONF_HIGH else "Medium" if count >= config.CONF_MEDIUM else "Low"
    reason = (f"{count} postings (High >= {config.CONF_HIGH}, Medium {config.CONF_MEDIUM}-"
              f"{config.CONF_HIGH - 1}, Low < {config.CONF_MEDIUM})")
    if topic == "compensation" and level != "Low":
        s = stats.salary
        spread = (s.p75 - s.p25) / s.median if s.median and s.p25 is not None else 0
        if spread > 0.6 or s.disclosure_rate < 0.3:
            level = "Medium" if level == "High" else "Low"
            reason += "; downgraded: wide pay spread or low pay disclosure"
    return level, reason


def hiring_outlook(stats: MarketStats) -> tuple[str, str]:
    """Rule-based proxy. Adzuna has no candidate-supply data, so this measures
    demand-side pressure only. One point per signal; >=4 Hard to fill, 2-3 Competitive."""
    n = stats.postings_relevant
    if n < 10:
        return "Competitive", (f"Only {n} relevant postings: too thin to judge, neutral default "
                               "(a niche market can be hard to fill, but this data can't show it).")
    score, reasons = 0, []
    if n >= 100:
        score += 2; reasons.append(f"{n} open postings (high volume)")
    elif n >= config.MIN_POSTINGS:
        score += 1; reasons.append(f"{n} open postings (moderate volume)")
    else:
        reasons.append(f"only {n} open postings")
    if stats.distinct_employers >= 20:
        score += 1; reasons.append(f"{stats.distinct_employers} employers competing")
    top3 = stats.top_skills[:3]
    if len(top3) == 3 and all(s.share >= 0.5 for s in top3):
        score += 1; reasons.append("candidates need a demanding common skill set")
    if stats.recency.share_last_14_days >= 0.6:
        score += 1; reasons.append(f"{round(stats.recency.share_last_14_days*100)}% posted in last 14 days")
    sal = stats.salary
    if sal.n_with_salary >= 10 and sal.median and (sal.p75 - sal.p25) / sal.median >= 0.4:
        score += 1; reasons.append("wide pay spread, pay is a differentiator")
    rating = "Hard to fill" if score >= 4 else "Competitive" if score >= 2 else "Favourable"
    return rating, f"Score {score}/6: " + "; ".join(reasons) + "."
