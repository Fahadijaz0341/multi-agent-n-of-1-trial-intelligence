"""data_tools.py — custom tools for the report_agent.

  * get_participant_data -> exact structured lookup over data/study_47731.csv (pandas)
  * search_reports       -> semantic retrieval over data/reports/*.html via a FAISS index

get_participant_data is deliberately an exact lookup rather than vector search: for tabular rows,
an exact filter beats embeddings. search_reports is the optional RAG layer — if no HTML reports are
present it degrades to a clear "No report corpus loaded" message instead of crashing.
"""

from __future__ import annotations

import html
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from langchain_core.tools import tool

from data_layer import CSV_PATH, REPORTS_DIR, SYMPTOMS, ensure_study_data

# Pretty names for the symptom column stems.
_PRETTY = {
    "gas_bloating": "Gas & Bloating",
    "belly_pain": "Belly Pain",
    "bowel_movements": "Bowel Movements",
}


@lru_cache(maxsize=1)
def _load_df() -> pd.DataFrame:
    """Load (and cache) the study CSV, generating synthetic data first if needed."""
    ensure_study_data(verbose=False)
    return pd.read_csv(CSV_PATH)


@tool
def get_participant_data(participant_id: int) -> str:
    """Look up one participant's Study 47731 record and summarize beef-vs-whey symptom scores.

    Use this for any per-participant question or N-of-1 summary (e.g. "summary for participant 23").
    Returns demographics, crossover order, each symptom scored on both arms (0–10, higher = worse)
    with which arm was worse, and any data-quality flag. Exact lookup — pass the integer participant id.

    Args:
        participant_id: The participant's id (1–102 in the synthetic dataset).
    """
    try:
        df = _load_df()
    except Exception as exc:
        return f"Could not load the study data ({type(exc).__name__}: {exc})."

    row = df[df["participant_id"] == int(participant_id)]
    if row.empty:
        lo, hi = int(df["participant_id"].min()), int(df["participant_id"].max())
        return f"No participant with id {participant_id}. Valid ids are {lo}–{hi}."
    r = row.iloc[0]

    lines = [
        f"Participant {int(r['participant_id'])} — age {int(r['age'])}, sex {r['sex']}, "
        f"crossover order: {r['sequence'].replace('_', ' ')}."
    ]
    for stem in SYMPTOMS:
        beef = float(r[f"{stem}_beef"])
        whey = float(r[f"{stem}_whey"])
        diff = beef - whey
        if abs(diff) < 0.5:
            verdict = "about the same on both arms"
        else:
            worse = "BEEF" if diff > 0 else "WHEY"
            verdict = f"worse on {worse} by {abs(diff):.0f} point(s)"
        lines.append(f"  • {_PRETTY[stem]}: beef={beef:.0f}, whey={whey:.0f} → {verdict}")

    flag_val = r.get("flag", "")
    flag = "" if pd.isna(flag_val) else str(flag_val).strip()
    lines.append(f"  Flag: {flag if flag else 'none'}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# FAISS report index (built once, cached). Uses raw faiss + Google embeddings — no cloud, no
# extra langchain vectorstore dependency. Safe to call when data/reports/ is empty.
# ----------------------------------------------------------------------------------------------
_REPORT_INDEX: dict = {"built": False, "index": None, "chunks": [], "error": None}


def _strip_html(raw: str) -> str:
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(raw)).strip()


def _chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return [c for c in chunks if c.strip()]


def build_report_index(verbose: bool = True) -> None:
    """Build the FAISS index over data/reports/*.html once, caching the result.

    Idempotent: subsequent calls are no-ops. Never raises — failures are stored and surfaced
    by search_reports as a readable message.
    """
    if _REPORT_INDEX["built"]:
        return
    _REPORT_INDEX["built"] = True  # mark attempted so we don't retry on every query

    html_files = sorted(REPORTS_DIR.glob("*.html")) if REPORTS_DIR.exists() else []
    if not html_files:
        if verbose:
            print("[INFO] No HTML reports in data/reports/ — search_reports will report an empty corpus.")
        return

    try:
        import faiss  # local import so the app still starts if faiss is unavailable
        import config

        chunks: list[tuple[str, str]] = []  # (source_filename, chunk_text)
        for path in html_files:
            text = _strip_html(path.read_text(encoding="utf-8", errors="ignore"))
            for chunk in _chunk_text(text):
                chunks.append((path.name, chunk))
        if not chunks:
            _REPORT_INDEX["error"] = "Reports were found but contained no readable text."
            return

        embeddings = config.get_embeddings()
        vectors = np.array(embeddings.embed_documents([c for _, c in chunks]), dtype="float32")
        faiss.normalize_L2(vectors)  # cosine similarity via inner product
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        _REPORT_INDEX.update(index=index, chunks=chunks, error=None)
        if verbose:
            print(f"[INFO] Built FAISS report index: {len(html_files)} file(s), {len(chunks)} chunks.")
    except Exception as exc:
        _REPORT_INDEX["error"] = f"Could not build the report index ({type(exc).__name__}: {exc})."


@tool
def search_reports(query: str) -> str:
    """Semantically search the corpus of per-participant HTML reports (FAISS retrieval).

    Use this when the user asks about narrative report content rather than a single participant's
    numbers (e.g. "what do the reports say about adherence?"). Returns the most relevant snippets
    with their source file. If no report corpus is loaded, says so — it does not fail.

    Args:
        query: What to look for in the reports.
    """
    if not _REPORT_INDEX["built"]:
        build_report_index(verbose=False)
    if _REPORT_INDEX["error"]:
        return _REPORT_INDEX["error"]
    if _REPORT_INDEX["index"] is None or not _REPORT_INDEX["chunks"]:
        return ("No report corpus loaded (data/reports/ is empty). Add per-participant HTML reports "
                "there to enable semantic search. For a single participant's numbers, use the "
                "participant lookup instead.")
    try:
        import faiss
        import config

        embeddings = config.get_embeddings()
        q = np.array([embeddings.embed_query(query)], dtype="float32")
        faiss.normalize_L2(q)
        k = min(4, len(_REPORT_INDEX["chunks"]))
        scores, idxs = _REPORT_INDEX["index"].search(q, k)
    except Exception as exc:
        return f"Report search failed ({type(exc).__name__}: {exc})."

    lines = [f"Top matches for '{query}':"]
    for rank, (score, idx) in enumerate(zip(scores[0], idxs[0]), 1):
        if idx < 0:
            continue
        source, text = _REPORT_INDEX["chunks"][idx]
        snippet = (text[:280] + "…") if len(text) > 280 else text
        lines.append(f"\n{rank}. [{source}] (similarity {score:.2f})\n   {snippet}")
    return "\n".join(lines)


if __name__ == "__main__":
    import config  # noqa: F401  (loads .env for embeddings if reports exist)

    print("=== get_participant_data(23) ===")
    print(get_participant_data.invoke({"participant_id": 23}))
    print("\n=== get_participant_data(999) ===")
    print(get_participant_data.invoke({"participant_id": 999}))
    print("\n=== search_reports (empty corpus expected) ===")
    print(search_reports.invoke({"query": "adherence"}))
