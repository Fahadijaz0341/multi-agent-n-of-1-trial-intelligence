"""tools package — the 4 tool families used by the three specialist agents.

Tool inventory (≥3 tools, ≥2 external APIs, ≥1 custom — assignment requirement):
  literature: pubmed_search (NCBI API), tavily_search (Tavily API)      -> 2 external APIs
  stats:      calculate_nnt, interpret_odds_ratio, interpret_p_value,
              change_score                                              -> custom Python
  data:       get_participant_data (custom CSV lookup),
              search_reports (custom FAISS RAG)                         -> custom Python
"""

from tools.literature_tools import pubmed_search, tavily_search
from tools.stats_tools import (
    calculate_nnt,
    change_score,
    interpret_odds_ratio,
    interpret_p_value,
)
from tools.data_tools import build_report_index, get_participant_data, search_reports

LITERATURE_TOOLS = [pubmed_search, tavily_search]
STATS_TOOLS = [calculate_nnt, interpret_odds_ratio, interpret_p_value, change_score]
REPORT_TOOLS = [get_participant_data, search_reports]

__all__ = [
    "pubmed_search",
    "tavily_search",
    "calculate_nnt",
    "interpret_odds_ratio",
    "interpret_p_value",
    "change_score",
    "get_participant_data",
    "search_reports",
    "build_report_index",
    "LITERATURE_TOOLS",
    "STATS_TOOLS",
    "REPORT_TOOLS",
]
