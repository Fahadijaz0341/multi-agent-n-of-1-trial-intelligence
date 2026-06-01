"""config.py — environment loading + model factories for the N-of-1 Trial Intelligence System.

Importing this module loads the project .env and normalizes the LangSmith env vars. It MUST be
imported BEFORE any langchain / langgraph modules, because those libraries read the LANGSMITH_*
variables when their tracer initializes — zero-code tracing depends on them already being present.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# --- Force UTF-8 console output --------------------------------------------------------------
# Tool outputs and startup logs use characters (→ • × …) that the legacy Windows cp1252 console
# cannot encode. Reconfigure stdout/stderr to UTF-8 so prints never crash. (Gradio/Gemini already
# handle UTF-8; this is only for terminal logging.)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

# --- Load .env from this file's directory (robust to the current working directory) ----------
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

# --- LangSmith key normalization -------------------------------------------------------------
# The provided .env ships the LangSmith key under a typo'd name (LANGSMITH_API_KEY_KEY).
# LangSmith's tracer only reads LANGSMITH_API_KEY, so copy the value over if the canonical name
# is unset. After this, tracing activates purely from LANGSMITH_TRACING / LANGSMITH_API_KEY /
# LANGSMITH_PROJECT with no further code.  (Change noted per BUILD_PROMPT §1.)
if not os.getenv("LANGSMITH_API_KEY"):
    _typo_key = os.getenv("LANGSMITH_API_KEY_KEY")
    if _typo_key:
        os.environ["LANGSMITH_API_KEY"] = _typo_key

# --- Model identifiers (override via env if desired) -----------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


def check_environment() -> dict:
    """Validate the environment and print clear warnings for missing keys.

    Never raises. Returns a {feature: bool} map so callers can degrade gracefully
    (e.g. disable the Tavily tool) instead of crashing.
    """
    status: dict[str, bool] = {}

    # Google (LLM + embeddings) — the app's core dependency.
    if GOOGLE_API_KEY:
        status["llm"] = True
        status["embeddings"] = True
    else:
        print("[WARN] GOOGLE_API_KEY is missing — the Gemini LLM and embeddings cannot run. "
              "Add it to .env; the app will start but every query will fail.")
        status["llm"] = False
        status["embeddings"] = False

    # Tavily (one external search tool) — optional, degrade if absent.
    if TAVILY_API_KEY:
        status["tavily"] = True
    else:
        print("[WARN] TAVILY_API_KEY is missing — the tavily_search tool is disabled. "
              "The literature_agent will still have PubMed.")
        status["tavily"] = False

    # LangSmith (bonus tracing) — driven entirely by env vars.
    if os.getenv("LANGSMITH_TRACING", "").lower() == "true":
        if os.getenv("LANGSMITH_API_KEY"):
            status["langsmith"] = True
            print(f"[INFO] LangSmith tracing ON -> project '{os.getenv('LANGSMITH_PROJECT', 'default')}'.")
        else:
            status["langsmith"] = False
            print("[WARN] LANGSMITH_TRACING=true but no LANGSMITH_API_KEY found "
                  "(also checked LANGSMITH_API_KEY_KEY) — tracing disabled.")
    else:
        status["langsmith"] = False

    return status


def get_llm(temperature: float = 0.0):
    """Build the chat LLM.

    Reads GOOGLE_API_KEY explicitly and passes it as api_key= so there is no ambiguity between
    GOOGLE_API_KEY and GEMINI_API_KEY auto-detection (per BUILD_PROMPT §1).
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        api_key=GOOGLE_API_KEY,
        temperature=temperature,
    )


def get_embeddings():
    """Build the Google embeddings model used by the FAISS report index."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    # GoogleGenerativeAIEmbeddings uses the google_api_key kwarg; pass the key explicitly.
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
    )


if __name__ == "__main__":
    print(f"ENV file: {ENV_PATH} (exists={ENV_PATH.exists()})")
    print(f"LLM_MODEL={LLM_MODEL}  EMBEDDING_MODEL={EMBEDDING_MODEL}")
    check_environment()
