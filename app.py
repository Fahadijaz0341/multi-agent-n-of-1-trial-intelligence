"""app.py — Gradio chat UI + graph wiring for the N-of-1 Trial Intelligence System.

Run:  python app.py   (then open the printed local URL)

`config` is imported FIRST so the .env (incl. LANGSMITH_* tracing vars) is loaded before any
langchain / langgraph module initializes — that is what makes zero-code LangSmith tracing work.
"""

import config  # noqa: F401  — MUST be first (loads .env, UTF-8 console, LANGSMITH_* normalization)

import uuid

import gradio as gr

from agents.graph import build_graph, run_turn
from data_layer import ensure_study_data
from tools import build_report_index

# --- Header + example prompts (BUILD_PROMPT §8/§9) -------------------------------------------
HEADER = """
# 🧪 N-of-1 Trial Intelligence — Study 47731
**A multi-agent research assistant for a 100-day Beef vs Whey protein crossover trial (n=102, gut symptoms).**

A **supervisor** routes each question to one of three specialists:
- 📚 **Literature** — PubMed + web (Tavily) evidence on protein & gut symptoms
- 📊 **Stats** — plain-English NNT, odds ratios, p-values, change scores
- 📝 **Report** — per-participant N-of-1 summaries (returned as a **DRAFT** for your approval)

Routing and tool calls are shown above each answer. Memory persists per conversation, so follow-ups
like *"now do the same for participant 50"* just work. *Synthetic data is used if the real CSV is absent.*
"""

EXAMPLE_PROMPTS = [
    "What does the literature say about whey protein and bloating?",
    "Any recent news on beef protein and gut health?",
    "Our odds ratio for Gas & Bloating is 3.77 — what does that mean?",
    "If control event rate is 0.45 and treatment is 0.20, what's the NNT?",
    "Give me a plain-language N-of-1 summary for participant 23.",
    "Now do the same for participant 50.",
    "Compare our bloating finding with existing whey literature.",
]


def _new_thread_id() -> str:
    return str(uuid.uuid4())


def build_ui(graph):
    """Build the Gradio Blocks UI around an already-compiled graph."""

    def respond(message, history, thread_id):
        """Handle a user turn: run the graph, append routing trace + answer, toggle the draft bar."""
        message = (message or "").strip()
        if not message:
            return history, "", gr.update(visible=False), ""

        history = history + [{"role": "user", "content": message}]
        result = run_turn(graph, message, thread_id)

        # Collapsible "routing & tools" block (shows the supervisor + which tools ran).
        trace = result.get("trace") or []
        if trace:
            history.append({
                "role": "assistant",
                "content": "\n".join(f"- {t}" for t in trace),
                "metadata": {"title": "🧭 Routing & tools used"},
            })
        history.append({"role": "assistant", "content": result["answer"]})

        is_draft = bool(result.get("is_draft"))
        draft_text = result["answer"] if is_draft else ""
        return history, "", gr.update(visible=is_draft), draft_text

    def approve(history, draft_text):
        """Human-in-the-loop: finalize the draft report."""
        history = history + [{
            "role": "assistant",
            "content": "✅ **Approved.** The draft above is finalized and recorded as this "
                       "participant's N-of-1 report.",
        }]
        return history, gr.update(visible=False), ""

    def request_changes(history):
        """Human-in-the-loop: ask for revisions (the next message goes back on the same thread)."""
        history = history + [{
            "role": "assistant",
            "content": "✍️ Sure — tell me what to change (e.g. *“make it shorter”* or *“add the bowel "
                       "data”*) and send it. I'll revise the draft using this same conversation.",
        }]
        return history, gr.update(visible=False)

    def new_conversation():
        """Reset to a brand-new thread_id (fresh memory)."""
        return [], _new_thread_id(), gr.update(visible=False), ""

    with gr.Blocks(title="N-of-1 Trial Intelligence — Study 47731") as demo:
        gr.Markdown(HEADER)

        # Per-session state.
        thread_id = gr.State(_new_thread_id())
        pending_draft = gr.State("")

        # Gradio 6: Chatbot uses the OpenAI-style "messages" format by default (list of
        # {"role", "content"} dicts, with optional per-message {"metadata": {"title": ...}}).
        chatbot = gr.Chatbot(height=460, label="Study 47731 Assistant", render_markdown=True)

        with gr.Row():
            msg = gr.Textbox(placeholder="Ask about Study 47731…  (e.g. interpret an odds ratio, "
                                         "or summarize participant 23)",
                            show_label=False, scale=8, autofocus=True)
            send = gr.Button("Send", variant="primary", scale=1, min_width=90)

        # Human-in-the-loop draft approval bar (hidden until a DRAFT is produced).
        with gr.Row(visible=False) as draft_row:
            gr.Markdown("**📝 A participant report DRAFT is ready for human review:**")
            approve_btn = gr.Button("✅ Approve", variant="primary", min_width=120)
            changes_btn = gr.Button("✍️ Request changes", min_width=160)

        with gr.Row():
            new_btn = gr.Button("🔄 New conversation")

        gr.Examples(
            examples=[[p] for p in EXAMPLE_PROMPTS],
            inputs=[msg],
            label="Example prompts — click to load, then press Send",
        )

        # Wiring.
        send_args = dict(fn=respond, inputs=[msg, chatbot, thread_id],
                        outputs=[chatbot, msg, draft_row, pending_draft])
        send.click(**send_args)
        msg.submit(**send_args)

        approve_btn.click(approve, [chatbot, pending_draft], [chatbot, draft_row, pending_draft])
        changes_btn.click(request_changes, [chatbot], [chatbot, draft_row])
        new_btn.click(new_conversation, None, [chatbot, thread_id, draft_row, pending_draft])

        # Fresh thread per browser session (so concurrent users don't share memory).
        demo.load(lambda: _new_thread_id(), None, thread_id)

    return demo


def main():
    print("=" * 70)
    print(" N-of-1 Trial Intelligence — Study 47731 : starting up")
    print("=" * 70)
    config.check_environment()
    ensure_study_data()        # real CSV if present, else synthetic
    build_report_index()       # FAISS over data/reports/ if any exist (graceful if empty)
    graph = build_graph()      # 3 specialists + supervisor + InMemorySaver checkpointer
    print("[INFO] Graph compiled. Launching Gradio UI…")

    demo = build_ui(graph)
    demo.launch(share=False, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
