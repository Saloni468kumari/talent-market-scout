from scout.models import Posting, PostingExtraction
from scout.stats import (canonical_skill, compute_market_stats, confidence_for,
                         hiring_outlook, normalise_salary, percentile)


def P(i, lo=None, hi=None, pred=False, company="Acme", desc=""):
    return Posting(id=str(i), title="Data Analyst", company=company, salary_min=lo,
                   salary_max=hi, salary_is_predicted=pred, description=desc,
                   created="2026-12-10T00:00:00Z")


def test_skill_variants_merge():
    assert canonical_skill("Postgres")[0] == canonical_skill("PostgreSQL")[0]
    assert canonical_skill("MS Excel")[0] == canonical_skill("Excel")[0]
    assert canonical_skill("PowerBI")[0] == canonical_skill("Power BI")[0]


def test_skill_counted_once_per_posting():
    ps = [P(1), P(2)]
    ex = [PostingExtraction(posting_id="1", is_relevant=True, skills=["Postgres", "PostgreSQL", "SQL"]),
          PostingExtraction(posting_id="2", is_relevant=True, skills=["sql"])]
    st = compute_market_stats(ps, ex, {"1", "2"}, "USD")
    counts = {s.skill: s.postings for s in st.top_skills}
    assert counts["PostgreSQL"] == 1 and counts["SQL"] == 2


def test_salary_normalisation_and_predicted_excluded():
    assert normalise_salary(P(1, 30, 40))[1] == "hourly"
    assert normalise_salary(P(1, 5000, 6000))[1] == "ambiguous"
    assert normalise_salary(P(1, 60000, 80000)) == (70000, "ok")
    ps = [P(1, 60000, 80000), P(2, 90000, 110000), P(3, 50000, 50000, pred=True), P(4)]
    ex = [PostingExtraction(posting_id=p.id, is_relevant=True) for p in ps]
    st = compute_market_stats(ps, ex, {p.id for p in ps}, "USD")
    assert st.salary.n_with_salary == 2 and st.salary.n_excluded_predicted == 1
    assert st.salary.disclosure_rate == 0.5 and st.salary.median == 85000


def test_irrelevant_postings_ignored_and_percentile():
    ps = [P(1, 60000, 60000), P(2, 999999, 999999)]
    ex = [PostingExtraction(posting_id="1", is_relevant=True),
          PostingExtraction(posting_id="2", is_relevant=False)]
    st = compute_market_stats(ps, ex, {"1", "2"}, "USD")
    assert st.postings_relevant == 1 and st.salary.median == 60000
    assert percentile([1, 2, 3, 4], 0.5) == 2.5


def test_confidence_thresholds_and_thin_outlook():
    st = compute_market_stats([], [], set(), "USD")
    assert confidence_for(60, "demand", st)[0] == "High"
    assert confidence_for(20, "skills", st)[0] == "Medium"
    assert confidence_for(5, "skills", st)[0] == "Low"
    assert hiring_outlook(st)[0] == "Competitive"   # thin data -> neutral
