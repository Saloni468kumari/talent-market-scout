"""The jobs API exposed as a LangChain tool. Never raises: returns a structured
result with `ok` / `error` so the agent can reason about failures."""
from __future__ import annotations

import os
import time
from typing import Any

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from . import config
from .models import Posting

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
SUPPORTED_COUNTRIES = set(config.COUNTRY_CURRENCY)


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title or keywords, e.g. 'Data Analyst'")
    where: str = Field("", description="City/region. Empty string = whole country")
    country: str = Field(description="Two-letter lowercase country code: us, gb, in, ca, au...")
    page: int = Field(1, ge=1, le=10, description="Page number (50 results per page)")
    max_days_old: int = Field(30, ge=1, le=365, description="Only postings newer than this")


def _get(url: str, params: dict, retries: int = 3, timeout: int = 15) -> requests.Response:
    """GET with exponential backoff on 429 / 5xx / timeouts."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = float(resp.headers.get("Retry-After", 2 ** attempt))
                time.sleep(min(wait, 10))
                last = RuntimeError(f"HTTP {resp.status_code}")
                continue
            return resp
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"jobs API unavailable after {retries} attempts: {last}")


def _parse(raw: dict[str, Any]) -> Posting:
    return Posting(
        id=str(raw.get("id")),
        title=(raw.get("title") or "").strip(),
        company=((raw.get("company") or {}).get("display_name") or "Unknown").strip(),
        location=(raw.get("location") or {}).get("display_name", ""),
        description=raw.get("description") or "",
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        created=raw.get("created"),
        url=raw.get("redirect_url"),
        contract_time=raw.get("contract_time"),
    )


@tool(args_schema=SearchJobsInput)
def search_jobs(what: str, where: str = "", country: str = "us",
                page: int = 1, max_days_old: int = 30) -> dict:
    """Search real job postings (Adzuna). Returns up to 50 postings per page plus the
    total number available. Use one call per title variant; fetch further pages only
    when a page comes back full and more postings are needed."""
    country = country.lower().strip()
    if country not in SUPPORTED_COUNTRIES:
        return {"ok": False, "error": f"Unsupported country code '{country}'", "postings": [],
                "total_available": 0, "retryable": False}
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"ok": False, "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY not set", "postings": [],
                "total_available": 0, "retryable": False}
    params = {"app_id": app_id, "app_key": app_key, "what": what,
              "results_per_page": config.RESULTS_PER_PAGE, "max_days_old": max_days_old,
              "sort_by": "date", "content-type": "application/json"}
    if where:
        params["where"] = where
    try:
        resp = _get(f"{ADZUNA_BASE}/{country}/search/{page}", params)
        if resp.status_code in (401, 403):
            return {"ok": False, "error": "Adzuna rejected the credentials", "postings": [],
                    "total_available": 0, "retryable": False}
        if resp.status_code != 200:
            return {"ok": False, "error": f"HTTP {resp.status_code}", "postings": [],
                    "total_available": 0, "retryable": False}
        data = resp.json()
        postings = [_parse(r).model_dump() for r in data.get("results", [])]
        return {"ok": True, "error": None, "postings": postings,
                "total_available": data.get("count", len(postings)), "retryable": False}
    except Exception as exc:  # network failure, bad JSON, ...
        return {"ok": False, "error": str(exc), "postings": [], "total_available": 0,
                "retryable": True}
