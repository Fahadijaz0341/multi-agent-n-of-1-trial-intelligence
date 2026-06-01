"""agents/graph.py — the multi-agent graph: a supervisor over three specialist react agents.

Wiring:
    Supervisor (gemini-2.5-flash) routes each user turn to exactly ONE specialist:
        • literature_agent  -> pubmed_search, tavily_search
        • stats_agent       -> calculate_nnt, interpret_odds_ratio, interpret_p_value, change_score
        • report_agent      -> get_participant_data, search_reports
    The specialist does its work with its tools, hands back to the supervisor, and the supervisor
    writes the final answer. An InMemorySaver checkpointer persists state per thread_id so the
    conversation has memory across turns.

`config` is imported FIRST so the .env (incl. LANGSMITH_* vars) is active before langgraph/langchain
initialize — that is what enables zero-code LangSmith tracing.
"""

from __future__ import annotations

import warnings

import config  # noqa: F401  — MUST be first: loads .env + normalizes LANGSMITH_* before the imports below

from langgraph.checkpoint.memory import InMemorySaver
# NOTE (import adaptation, per BUILD_PROMPT §2): in langgraph 1.x, create_react_agent is deprecated
# in favor of `langchain.agents.create_agent` (slated for removal in V2.0). We deliberately keep the
# langgraph.prebuilt constructor because (a) the assignment specifies it and (b) langgraph-supervisor
# 0.0.31 is built against it — it is fully functional on the installed langgraph 1.2.2. The modern
# create_agent uses a different signature (system_prompt= instead of prompt=) and is not a verified
# drop-in for this supervisor version. Silence the benign deprecation notice so it doesn't clutter
# the app console / Gradio logs.
warnings.filterwarnings("ignore", message=r".*create_react_agent has been moved.*")
from langgraph.prebuilt import create_react_agent  # noqa: E402
from langgraph_supervisor import create_supervisor

from tools import LITERATURE_TOOLS, REPORT_TOOLS, STATS_TOOLS

# --- Specialist prompts (focused, per BUILD_PROMPT §7.1) -------------------------------------
LITERATURE_PROMPT = (
    "You are the literature specialist for Study 47731 (Beef vs Whey protein crossover, gut symptoms). "
    "You research clinical evidence on protein interventions (whey, beef, dairy) and gastrointestinal "
    "symptoms (bloating, gas, belly pain, IBS). "
    "TOOL USE IS MANDATORY: for ANY question about evidence, research, studies, or news you MUST call a tool "
    "BEFORE answering — never answer from your own memory. Use pubmed_search for scientific/clinical evidence "
    "and ALWAYS cite the PMIDs it returns; use tavily_search for recent news or non-academic context and cite "
    "the URLs. Base every claim on the tool results, clearly distinguish peer-reviewed (PubMed) from web "
    "(Tavily) sources, be concise, and never invent citations."
)

STATS_PROMPT = (
    "You are the statistics specialist for Study 47731. Interpret trial statistics for a NON-statistician. "
    "Use your tools (calculate_nnt, interpret_odds_ratio, interpret_p_value, change_score) to translate "
    "numbers into plain English. Always give the plain-English meaning, not just the number. NEVER overclaim: "
    "distinguish statistical from practical significance and note uncertainty. If a needed number is missing, "
    "ask for it rather than guessing."
)

REPORT_PROMPT = (
    "You are the participant-report specialist for Study 47731. Produce clear, plain-language N-of-1 summaries "
    "for a SINGLE participant. Use get_participant_data for their numbers and search_reports for narrative "
    "report context. Avoid jargon. Structure every summary in three short sections with these exact headings: "
    "'What we tested', 'What we saw', and 'What it means'. "
    "IMPORTANT: every per-participant summary or report you produce is a draft awaiting human sign-off, so it "
    "MUST begin with the line 'DRAFT — for human review' on its own first line, before anything else."
)

# --- Supervisor prompt (per BUILD_PROMPT §7.2) -----------------------------------------------
SUPERVISOR_PROMPT = (
    "You are the supervisor of a clinical-trial research team for Study 47731 "
    "(Beef vs Whey crossover, gut symptoms). Route each request to exactly ONE specialist "
    "at a time. Use literature_agent for evidence/research questions, stats_agent for "
    "interpreting numbers (NNT, odds ratios, p-values, change scores), and report_agent for "
    "per-participant N-of-1 summaries. Do not do the work yourself. When the task is complete, "
    "respond to the user directly with the synthesized answer."
)


def build_graph(temperature: float = 0.0):
    """Construct the 3 specialists + supervisor and compile with an InMemorySaver checkpointer."""
    model = config.get_llm(temperature=temperature)

    literature_agent = create_react_agent(
        model=model, tools=LITERATURE_TOOLS, name="literature_agent", prompt=LITERATURE_PROMPT
    )
    stats_agent = create_react_agent(
        model=model, tools=STATS_TOOLS, name="stats_agent", prompt=STATS_PROMPT
    )
    report_agent = create_react_agent(
        model=model, tools=REPORT_TOOLS, name="report_agent", prompt=REPORT_PROMPT
    )

    workflow = create_supervisor(
        agents=[literature_agent, stats_agent, report_agent],
        model=model,
        prompt=SUPERVISOR_PROMPT,
        # full_history surfaces each specialist's tool calls/results in the shared message log,
        # so the UI can show *which tools were called* — not just the final answer.
        output_mode="full_history",
    )

    checkpointer = InMemorySaver()  # thread-based memory across turns
    return workflow.compile(checkpointer=checkpointer)


# --- Turn execution + trace extraction (reused by the Gradio UI) -----------------------------
def _msg_tool_calls(message) -> list:
    return getattr(message, "tool_calls", None) or []


def extract_trace(messages: list) -> list[str]:
    """Turn a list of new messages into human-readable routing/tool events for the UI."""
    events: list[str] = []
    current = "supervisor"
    for m in messages:
        for tc in _msg_tool_calls(m):
            name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
            if name.startswith("transfer_back"):
                current = "supervisor"
            elif name.startswith("transfer_to_"):
                target = name[len("transfer_to_"):]
                events.append(f"🧭 supervisor routed to **{target}**")
                current = target
            elif name:
                events.append(f"🔧 {current} called `{name}`")
    return events


def _content_to_text(content) -> str:
    """Flatten LangChain message content into plain text.

    Gemini may return content either as a plain string or as a list of typed blocks
    (e.g. [{'type': 'text', 'text': '...'}]). Join the text of any blocks so the UI never
    shows a raw Python list/dict repr.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if "text" in block:
                    parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content)


def final_answer(messages: list) -> str:
    """Return the last assistant message that is plain text (no pending tool calls)."""
    for m in reversed(messages):
        content = getattr(m, "content", "")
        if content and not _msg_tool_calls(m) and m.__class__.__name__ == "AIMessage":
            return _content_to_text(content)
    return _content_to_text(getattr(messages[-1], "content", "")) if messages else ""


def run_turn(graph, user_message: str, thread_id: str) -> dict:
    """Run one user turn on the given thread_id and return {answer, trace, is_draft}.

    Memory: every call passes config={"configurable": {"thread_id": ...}}, so the checkpointer
    restores prior turns for this thread before running and saves the new state after.
    """
    cfg = {"configurable": {"thread_id": thread_id}}

    # Scope the trace to just this turn by remembering how many messages already exist.
    try:
        prev = graph.get_state(cfg)
        prev_len = len(prev.values.get("messages", [])) if prev and prev.values else 0
    except Exception:
        prev_len = 0

    try:
        result = graph.invoke({"messages": [{"role": "user", "content": user_message}]}, cfg)
    except Exception as exc:
        return {"answer": _friendly_error(exc), "trace": [], "is_draft": False, "error": True}

    all_messages = result["messages"]
    new_messages = all_messages[prev_len:]

    answer = final_answer(all_messages)
    return {
        "answer": answer,
        "trace": extract_trace(new_messages),
        "is_draft": "DRAFT" in (answer or ""),
        "error": False,
    }


def _friendly_error(exc: Exception) -> str:
    """Convert an exception into a user-facing chat message (never leak a raw traceback)."""
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower():
        return (
            "⚠️ **Gemini rate limit reached.** This project's free-tier key allows only a small number "
            "of requests per day for `gemini-2.5-flash`, and that quota is currently exhausted. "
            "Please wait for the quota to reset (or set a different `LLM_MODEL` / a billed key in `.env`) "
            "and try again. Your conversation history is preserved on this thread."
        )
    if "API key" in msg or "API_KEY" in msg or "PERMISSION_DENIED" in msg:
        return ("⚠️ **The Gemini API key was rejected.** Check `GOOGLE_API_KEY` in your `.env`. "
                "Your conversation history is preserved.")
    return f"⚠️ Something went wrong handling that request ({type(exc).__name__}). Please try again. Details: {msg[:300]}"


if __name__ == "__main__":
    # Live end-to-end smoke test: build the graph and route one stats question.
    config.check_environment()
    graph = build_graph()
    out = run_turn(graph, "Our odds ratio for Gas & Bloating is 3.77 — what does that mean?", "smoke-thread")
    print("\n--- TRACE ---")
    for e in out["trace"]:
        print("  ", e)
    print("\n--- ANSWER ---")
    print(out["answer"])
