"""literature_tools.py — external-API tools for the literature_agent.

  * pubmed_search  -> NCBI E-utilities (peer-reviewed clinical literature, no API key)
  * tavily_search  -> Tavily web search (recent / non-academic context, needs TAVILY_API_KEY)

Both tools NEVER raise — on any network/credential failure they return a readable error string
so the agent can recover and tell the user what happened.
"""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager

from langchain_core.tools import tool

# --- PubMed / NCBI E-utilities ----------------------------------------------------------------
from Bio import Entrez

# Be a polite E-utilities client (NCBI asks for a tool name + contact email).
Entrez.tool = "nof1-trial-intelligence"
Entrez.email = os.getenv("NCBI_EMAIL", "nof1-trial-intelligence@example.com")
if os.getenv("NCBI_API_KEY"):
    Entrez.api_key = os.getenv("NCBI_API_KEY")  # optional; raises the rate limit if present


@contextmanager
def _socket_timeout(seconds: float):
    """Temporarily set a default socket timeout (Bio.Entrez has no timeout kwarg)."""
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(old)


def _format_authors(author_list) -> str:
    names = []
    for a in author_list:
        if "LastName" in a:
            last = a.get("LastName", "")
            initials = a.get("Initials", "")
            names.append(f"{last} {initials}".strip())
        elif "CollectiveName" in a:
            names.append(str(a["CollectiveName"]))
        if len(names) >= 2:
            break
    if not names:
        return "n/a"
    suffix = " et al." if len(author_list) > len(names) else ""
    return ", ".join(names) + suffix


@tool
def pubmed_search(query: str, max_results: int = 5) -> str:
    """Search PubMed (NCBI) for peer-reviewed biomedical literature and return a short citation list.

    Use this for clinical-evidence / research questions — e.g. studies on whey or beef protein,
    gut symptoms, bloating, IBS, dietary protein and digestion. Returns, per hit: title,
    first authors, year, journal, PMID, and a one-line abstract snippet. PMIDs let the user
    look up the full paper. Prefer this over web search when the user wants scientific evidence.

    Args:
        query: A focused search phrase, e.g. "whey protein bloating gastrointestinal".
        max_results: How many articles to return (default 5, capped at 10).
    """
    max_results = max(1, min(int(max_results), 10))
    try:
        with _socket_timeout(20):
            handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
            search = Entrez.read(handle)
            handle.close()
            ids = search.get("IdList", [])
            if not ids:
                return f"No PubMed results found for '{query}'. Try broader or different keywords."

            handle = Entrez.efetch(db="pubmed", id=",".join(ids), rettype="abstract", retmode="xml")
            records = Entrez.read(handle)
            handle.close()
    except Exception as exc:  # network, parse, or NCBI-side error — stay graceful
        return f"PubMed search failed ({type(exc).__name__}: {exc}). The NCBI service may be busy; try again."

    lines = [f"PubMed results for '{query}' ({len(records.get('PubmedArticle', []))} shown):"]
    for i, article in enumerate(records.get("PubmedArticle", []), 1):
        try:
            medline = article["MedlineCitation"]
            art = medline["Article"]
            title = str(art.get("ArticleTitle", "Untitled"))
            authors = _format_authors(art.get("AuthorList", []))
            journal = str(art.get("Journal", {}).get("Title", "n/a"))
            pubdate = art.get("Journal", {}).get("JournalIssue", {}).get("PubDate", {})
            year = str(pubdate.get("Year") or pubdate.get("MedlineDate", "n.d."))[:4]
            pmid = str(medline.get("PMID", "n/a"))
            abstract_parts = art.get("Abstract", {}).get("AbstractText", [])
            abstract = " ".join(str(p) for p in abstract_parts).strip()
            snippet = (abstract[:200] + "…") if len(abstract) > 200 else (abstract or "No abstract available.")
            lines.append(
                f"\n{i}. {title}\n   {authors} ({year}). {journal}. PMID: {pmid}\n   {snippet}"
            )
        except Exception:
            continue  # skip a malformed record rather than failing the whole call
    return "\n".join(lines)


# --- Tavily web search ------------------------------------------------------------------------
@tool
def tavily_search(query: str) -> str:
    """Search the live web with Tavily for recent or non-academic context.

    Use this for news, blog posts, product information, or general background that would NOT be
    in PubMed — e.g. "recent news on beef protein and gut health" or current dietary trends.
    Returns the top results as title + snippet + URL. Use pubmed_search instead when the user
    wants peer-reviewed scientific evidence.

    Args:
        query: The web search query.
    """
    if not os.getenv("TAVILY_API_KEY"):
        return ("Web search is unavailable: TAVILY_API_KEY is not set. "
                "I can still search peer-reviewed literature via PubMed if that helps.")
    try:
        from langchain_tavily import TavilySearch

        search = TavilySearch(max_results=5)
        result = search.invoke({"query": query})
    except Exception as exc:
        return f"Tavily web search failed ({type(exc).__name__}: {exc})."

    # TavilySearch returns a dict with a 'results' list (or, in some versions, a bare list).
    results = result.get("results", []) if isinstance(result, dict) else result
    if not results:
        return f"No web results found for '{query}'."

    lines = [f"Web results for '{query}':"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        content = (r.get("content", "") or "").strip().replace("\n", " ")
        snippet = (content[:220] + "…") if len(content) > 220 else content
        lines.append(f"\n{i}. {title}\n   {snippet}\n   {url}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Independent smoke test (hits the network).
    import config  # noqa: F401  (loads .env so TAVILY_API_KEY is available)

    print("=== pubmed_search ===")
    print(pubmed_search.invoke({"query": "whey protein bloating gastrointestinal symptoms", "max_results": 3}))
    print("\n=== tavily_search ===")
    print(tavily_search.invoke({"query": "beef protein gut health 2025"}))
