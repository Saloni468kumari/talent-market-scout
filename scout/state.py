"""Graph state. Each field has one owner node (noted below); lists with reducers
are the only fields that several nodes / parallel branches may write to."""
import operator
from typing import Annotated, Optional, TypedDict

from .models import (QA, BatchResult, HiringRequest, MarketBrief, MarketStats,
                     Posting, SearchPlan)


class ScoutState(TypedDict, total=False):
    # ---- inputs -----------------------------------------------------------
    request: HiringRequest                      # intake, merge_answers
    user_id: str                                # caller; keys long-term memory
    require_plan_approval: bool                 # caller; enables the 2nd pause

    # ---- human-in-the-loop (pause #1) ---------------------------------------
    needs_clarification: bool                   # check_clarity -> routing edge
    questions: list[str]                        # check_clarity -> shown to the user
    clarify_rounds: int                         # ask_user
    clarifications: Annotated[list[QA], operator.add]   # ask_user (append-only)

    # ---- planning & fetching ------------------------------------------------
    search_plan: SearchPlan                     # plan_search, approve_plan, broaden_search
    postings: list[Posting]                     # fetch_postings (deduped, replaced each round)
    retry_count: int                            # broaden_search (0..2)

    # ---- analysis (parallel via Send) ---------------------------------------
    batch_results: Annotated[list[BatchResult], operator.add]  # analyse_batch workers
    stats: MarketStats                          # compute_stats (pure Python)

    # ---- output ------------------------------------------------------------
    brief: MarketBrief                          # write_brief / no_data_brief
    markdown: str                               # same nodes
    assumptions: Annotated[list[str], operator.add]   # any node
    run_notes: Annotated[list[str], operator.add]     # any node: events and warnings
