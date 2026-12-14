"""Pydantic schemas: LLM structured outputs, domain objects and the final brief."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------- Request & clarification ------------------------------------------
class HiringRequest(BaseModel):
    role: str = Field(description="Job title, e.g. 'Data Analyst'")
    location: str = Field(description="City, region or country")
    seniority: Optional[str] = Field(None, description="e.g. junior, mid, senior")
    remote: Optional[str] = Field(None, description="remote | on-site | hybrid")
    currency: Optional[str] = Field(None, description="ISO code, e.g. INR")


class QA(BaseModel):
    question: str
    answer: str


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if role AND location are specific enough to search")
    questions: list[str] = Field(default_factory=list,
                                 description="1-3 targeted questions if not clear, else empty")
    reason: str = ""


class ClarifiedRequest(BaseModel):
    request: HiringRequest
    assumptions: list[str] = Field(default_factory=list,
                                   description="Assumptions made where answers were vague/missing")


# ---------- Search plan & postings -------------------------------------------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="3-5 job-title variants to search")
    where: str = Field(description="Location string for the jobs API (city or region)")
    broader_location: Optional[str] = Field(
        None, description="Wider area to use if too few results, e.g. the state/region")
    country: str = Field(description="Two-letter country code for Adzuna, lowercase (us, gb, in...)")
    max_days_old: int = 30
    target_postings: int = 100
    assumptions: list[str] = Field(default_factory=list)


class Posting(BaseModel):
    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    created: Optional[str] = None
    url: Optional[str] = None
    contract_time: Optional[str] = None


# ---------- Batch analysis (LLM extraction only; counting is done in Python) --
class PostingExtraction(BaseModel):
    posting_id: str
    is_relevant: bool = Field(description="Is this posting really for the requested role?")
    skills: list[str] = Field(default_factory=list,
                              description="Distinct skills/tools/technologies explicitly mentioned (max 12)")


class BatchAnalysis(BaseModel):
    extractions: list[PostingExtraction]


class BatchResult(BaseModel):
    batch_id: int
    posting_ids: list[str]
    extractions: list[PostingExtraction] = Field(default_factory=list)
    error: Optional[str] = None


# ---------- Stats (deterministic) --------------------------------------------
class SalaryStats(BaseModel):
    n_with_salary: int = 0
    disclosure_rate: float = 0.0
    currency: str = ""
    period: str = "annual"
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    n_excluded_predicted: int = 0
    n_excluded_ambiguous: int = 0
    n_converted_hourly: int = 0
    notes: list[str] = Field(default_factory=list)


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class EmployerCount(BaseModel):
    employer: str
    postings: int


class RecencyStats(BaseModel):
    share_last_7_days: float = 0.0
    share_last_14_days: float = 0.0
    share_last_30_days: float = 0.0
    median_age_days: Optional[float] = None


class MarketStats(BaseModel):
    postings_fetched: int = 0
    postings_analysed: int = 0
    postings_relevant: int = 0
    distinct_employers: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    recency: RecencyStats = Field(default_factory=RecencyStats)
    salary: SalaryStats = Field(default_factory=SalaryStats)
    top_skills: list[SkillCount] = Field(default_factory=list)


# ---------- Brief -------------------------------------------------------------
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]
Topic = Literal["demand", "compensation", "skills", "employers", "other"]


class InsightDraft(BaseModel):
    statement: str = Field(description="One specific finding using ONLY numbers from the stats")
    topic: Topic
    postings_count: int = Field(description="How many postings support this finding")


class BriefDraft(BaseModel):
    """What the LLM writes. Confidence, salary band and outlook are set in code."""
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(description="4-6 insights")
    suggested_job_title: str
    lead_skills: list[str] = Field(description="Up to 6 skills, chosen ONLY from the top_skills list")


class Insight(BaseModel):
    statement: str
    topic: Topic
    postings_count: int
    confidence: Confidence
    confidence_reason: str


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: str = "annual"
    basis: str


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: Optional[SalaryBand] = None
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    postings_relevant: int = 0
    broaden_retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    stats: MarketStats
    run_notes: RunNotes
