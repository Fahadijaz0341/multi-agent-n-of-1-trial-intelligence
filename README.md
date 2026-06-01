# 🧪 N-of-1 Trial Intelligence System — Study 47731

A multi-agent clinical-trial research assistant for **Study 47731**, a 100-day **Beef vs Whey**
protein **crossover** N-of-1 trial (n = 102) measuring gut symptoms. A LangGraph **supervisor**
routes each question to one of three specialist agents — **Literature**, **Stats**, or **Report** —
each with its own tools, and answers in a Gradio chat UI with conversation memory and a
human-in-the-loop approval step for participant reports.

> Built with LangChain + LangGraph + `langgraph-supervisor`, Google Gemini, FAISS, PubMed (NCBI),
> and Tavily. Runs end-to-end out of the box on **synthetic data** if the real CSV is absent.

---

## 1. Selected use case

An internal research tool for the health-tech team that ran Study 47731. Instead of one monolithic
prompt, the work is split across specialists that mirror how a real trial team operates:

- a **literature** analyst who finds peer-reviewed and web evidence on protein & gut symptoms,
- a **statistician** who turns trial numbers (NNT, odds ratios, p-values, change scores) into plain English, and
- a **report writer** who produces per-participant N-of-1 summaries for clinician review.

A **supervisor** decides who handles each request and synthesizes the final answer.

---

## 2. Architecture

```mermaid
flowchart TD
    User([User]) --> UI[Gradio Chat UI<br/>thread_id per session]
    UI --> Supervisor{{Supervisor Agent<br/>gemini-2.5-flash-lite<br/>decides who handles it}}

    Supervisor -->|research / literature| Lit[Literature Agent]
    Supervisor -->|stats / interpretation| Stats[Stats Agent]
    Supervisor -->|participant report| Report[Report Agent]

    Lit --> PubMed[(PubMed / NCBI API)]
    Lit --> Tavily[(Tavily Search API)]
    Stats --> Calc[Stats Calculator<br/>custom Python:<br/>NNT, OR, p-value, change score]
    Report --> Lookup[Participant Lookup<br/>custom Python · reads CSV]
    Report --> Retriever[Report Retriever<br/>FAISS over HTML reports]

    Lit -->|result| Supervisor
    Stats -->|result| Supervisor
    Report -->|DRAFT result| HITL{Human-in-the-loop<br/>Approve report?}
    HITL -->|approve| Final([Final Response])
    HITL -->|request changes| Supervisor

    Supervisor -->|FINISH| Final

    Checkpointer[(Checkpointer<br/>InMemorySaver + thread_id)] -. persists .-> Supervisor
```

*(Also in [`workflow_diagram.md`](workflow_diagram.md).)*

---

## 3. Tools used

Four tool families satisfy the requirement of **≥3 tools, ≥2 external APIs, ≥1 custom**:

| Tool | Agent | Type | Purpose |
|------|-------|------|---------|
| `pubmed_search` | Literature | **External API** (NCBI E-utilities) | Peer-reviewed citations (title, authors, year, journal, PMID, abstract snippet). No key required. |
| `tavily_search` | Literature | **External API** (Tavily) | Recent / non-academic web context (title, snippet, URL). |
| `calculate_nnt` | Stats | **Custom Python** | Absolute Risk Reduction + Number Needed to Treat, in plain English. |
| `interpret_odds_ratio` | Stats | **Custom Python** | Translates an odds ratio into direction + magnitude (e.g. OR 3.77 → "~3.8× higher odds"). |
| `interpret_p_value` | Stats | **Custom Python** | Significance at 0.05 with anti-overclaiming caveats. |
| `change_score` | Stats | **Custom Python** | Endpoint − baseline change and its direction. |
| `get_participant_data` | Report | **Custom Python** (CSV/pandas) | Exact per-participant lookup: beef-vs-whey symptom scores + flags. |
| `search_reports` | Report | **Custom Python** (FAISS RAG) | Semantic retrieval over `data/reports/*.html`; degrades gracefully if empty. |

### APIs integrated

- **Google Gemini** (`langchain-google-genai`) — the LLM for the supervisor and all three agents, plus embeddings (`text-embedding-004`) for the FAISS report index.
- **Tavily** (`langchain-tavily`) — live web search.
- **PubMed / NCBI E-utilities** (`biopython` `Bio.Entrez`) — biomedical literature, no API key.

---

## 4. LangGraph workflow explanation

The graph is built in [`agents/graph.py`](agents/graph.py):

1. **Three specialists** are created with `create_react_agent(model, tools, name, prompt)` — each is a
   self-contained ReAct agent (LLM ↔ `ToolNode` loop) with a focused system prompt and only the tools
   it needs.
2. **`create_supervisor([...], model, prompt)`** wraps them. The supervisor is itself an agent whose
   "tools" are **handoff tools** (`transfer_to_literature_agent`, `transfer_to_stats_agent`,
   `transfer_to_report_agent`). When the supervisor decides who should act, it calls the matching
   handoff tool; LangGraph transfers control to that subgraph.
3. The specialist runs its own ReAct loop: the model emits a tool call → the `ToolNode` executes the
   Python tool → the result returns to the model → the model produces a message → control **hands back**
   to the supervisor.
4. The supervisor reads the specialist's result and **writes the final answer** to the user.
5. We compile with `output_mode="full_history"` so every specialist's tool calls and results stay in the
   shared message log — that's what lets the UI display *which agent ran* and *which tools were called*.

Routing happens **one specialist at a time** (never in parallel), exactly as the supervisor prompt instructs.

---

## 5. Conditional tool routing

There are two layers of conditional routing, both driven by the model rather than hard-coded `if`s:

- **Supervisor → specialist.** The supervisor model reads the request and *chooses* a handoff tool.
  "Interpret this odds ratio" → `stats_agent`; "what does the literature say" → `literature_agent`;
  "summarize participant 23" → `report_agent`.
- **Specialist → its tools.** Inside a ReAct agent, the model decides whether a tool is needed and which
  one. If it calls a tool, LangGraph's conditional edge routes to the `ToolNode`, runs the tool, and
  routes the result back to the model; if not, the agent answers directly. When done, the agent hands
  control back to the supervisor.

The UI surfaces this: each answer is preceded by a collapsible **"🧭 Routing & tools used"** block, e.g.
`supervisor routed to stats_agent` → `stats_agent called interpret_odds_ratio`.

---

## 6. Memory implementation

**Checkpointer + `thread_id`.** The compiled graph uses `InMemorySaver()` as a checkpointer. Every
turn is invoked with `config={"configurable": {"thread_id": <session-uuid>}}`. Before a run, the
checkpointer restores that thread's prior state; after the run, it saves the new state. Each Gradio
session gets a fresh `uuid` (and the **🔄 New conversation** button issues a new one), so different
conversations have independent memory.

**Graph state vs. memory (an important distinction):**

- **Graph state** is the data flowing through nodes *during a single run* — the message list and
  intermediate tool results for that one invocation.
- **Memory (the checkpointer)** is that state **persisted across runs** under a `thread_id`, so turn 5
  can see turn 1.

**Why it improves UX:** because the thread is remembered, follow-ups work naturally. Ask
*"Give me a summary for participant 23"*, then *"now do the same for participant 50"* — the supervisor
remembers "the same" means *produce a participant summary* and routes correctly without you repeating
yourself. (Verified working during development.)

---

## 7. Human-in-the-loop (draft → approve)

Per-participant reports are consequential, so the `report_agent` is prompted to label every summary
**`DRAFT — for human review`**. When the app detects a `DRAFT`, an approval bar appears under the chat:

- **✅ Approve** → the draft is finalized and a confirmation is recorded.
- **✍️ Request changes** → you type what to change; because it's the **same `thread_id`**, the feedback
  goes back into the graph and the report agent revises the draft with full context.

This is a pragmatic, demoable HITL gate that lives in the UI on top of the same memory mechanism.
*(A future version could use LangGraph's native `interrupt()` + `Command(resume=...)`.)*

---

## 8. LangSmith tracing (bonus)

Tracing is **zero-code** — it activates purely from environment variables, which is why `config.py`
loads `.env` *before* any langchain/langgraph import. With the keys present you'll see, in the LangSmith
project **`nof1-trial-intelligence`**, the full tree for each turn: the supervisor's routing decision,
each specialist's LLM calls, every tool call with inputs/outputs, and token/latency stats.

> **Note on the provided `.env`:** the LangSmith key ships under a typo'd name
> (`LANGSMITH_API_KEY_KEY`). LangSmith only reads `LANGSMITH_API_KEY`, so `config.py` copies the value
> across automatically — tracing works without you editing the file.

---

## 9. How to run

### Prerequisites
- Python 3.12 (developed on 3.12.9).

### a. Environment variables
A `.env` already exists in the project root. The five variables the system uses:

```dotenv
GOOGLE_API_KEY=...        # Gemini LLM + embeddings
TAVILY_API_KEY=...        # Tavily web search
LANGSMITH_API_KEY=...     # LangSmith tracing (the shipped .env names it LANGSMITH_API_KEY_KEY; handled automatically)
LANGSMITH_TRACING=true    # turns tracing on
LANGSMITH_PROJECT=nof1-trial-intelligence
```

Optional: `LLM_MODEL=gemini-2.5-flash-lite` (already set) chooses the Gemini model. `flash-lite` has the
most generous free-tier limits; swap to `gemini-2.5-flash` for slightly higher quality.

If a key is missing the app **does not crash** — it prints a clear warning and disables just that
feature (e.g. no `TAVILY_API_KEY` → web search off, PubMed still works).

### b. Install
```bash
pip install -r requirements.txt
```

### c. Run
```bash
python app.py
```
Open the printed local URL (default `http://127.0.0.1:7860`). On first run, if `data/study_47731.csv`
is missing, the app generates synthetic data and prints a notice.

### Testing tools independently
Each tool file has a smoke test (run as a module from the project root):
```bash
python -m tools.stats_tools        # offline
python -m tools.data_tools         # offline (CSV lookup + empty-corpus message)
python -m tools.literature_tools   # hits PubMed + Tavily
python data_layer.py               # prints the baked-in signal checks
python -m agents.graph             # live end-to-end: routes one stats question
```

---

## 10. Example prompts

| # | Prompt | Routes to |
|---|--------|-----------|
| 1 | What does the literature say about whey protein and bloating? | Literature (PubMed) |
| 2 | Any recent news on beef protein and gut health? | Literature (Tavily) |
| 3 | Our odds ratio for Gas & Bloating is 3.77 — what does that mean? | Stats |
| 4 | If control event rate is 0.45 and treatment is 0.20, what's the NNT? | Stats |
| 5 | Give me a plain-language N-of-1 summary for participant 23. | Report → **DRAFT** → approve |
| 6 | Now do the same for participant 50. | Report (tests **memory**) |
| 7 | Compare our bloating finding with existing whey literature. | Supervisor across agents |

---

## 11. Data layer & expected CSV columns

The real `data/study_47731.csv` may be absent. On startup the app checks for it and, if missing,
generates a **synthetic but realistic** version (`data_layer.py`, fixed seed `47731`) so the demo runs
end-to-end. Drop the real CSV in `data/` with the same filename and **column names** and nothing else
changes.

**Columns** (one row per participant; crossover, so each symptom appears for both arms, 0–10, higher = worse):

| Column | Meaning |
|--------|---------|
| `participant_id` | 1–102 |
| `age`, `sex` | demographics |
| `sequence` | crossover order (`beef_first` / `whey_first`) |
| `gas_bloating_beef`, `gas_bloating_whey` | Gas & Bloating per arm |
| `belly_pain_beef`, `belly_pain_whey` | Belly Pain per arm |
| `bowel_movements_beef`, `bowel_movements_whey` | Bowel Movements per arm |
| `flag` | sparse data-quality note (e.g. `low_adherence`) or empty |

The synthetic generator deliberately **bakes in the study's known signals** so the stats tools have
something meaningful to interpret (verified at generation time):

- **Gas & Bloating worse on Beef** → odds ratio ≈ **3.67** at the "notable symptom (≥5)" threshold (reflecting the study's OR ≈ 3.77).
- **Belly Pain worse on Beef** → paired difference significant, **p ≈ 0.005** (reflecting p ≈ 0.004).
- **Bowel Movements** → no real arm difference (a realistic null).

> These are **synthetic demo values, clearly labeled as such** — not findings about the real study.

---

## 12. Project structure

```
langgraph-assignment/
├── .env                    # API keys (already present; not overwritten)
├── app.py                  # entry point — Gradio UI + graph wiring
├── config.py               # env loading, LLM + embeddings factories, missing-key warnings
├── data_layer.py           # real-or-synthetic CSV generator (+ paths)
├── data/
│   ├── study_47731.csv     # generated on first run if absent
│   └── reports/            # optional per-participant HTML reports (FAISS corpus)
├── tools/
│   ├── __init__.py         # tool groups
│   ├── literature_tools.py # pubmed_search, tavily_search
│   ├── stats_tools.py      # calculate_nnt, interpret_odds_ratio, interpret_p_value, change_score
│   └── data_tools.py       # get_participant_data, search_reports (FAISS)
├── agents/
│   ├── __init__.py
│   └── graph.py            # 3 react agents + supervisor + checkpointer + per-turn helpers
├── requirements.txt
├── README.md
└── workflow_diagram.md
```

---

## 13. Challenges faced

- **Routing the wrong agent at first.** Vague prompts let the supervisor occasionally do the work
  itself or pick the wrong specialist. Tightening each agent's name + prompt and giving the supervisor
  explicit "use X for Y" rules fixed routing.
- **Making the DRAFT/HITL flow trigger reliably.** The report agent initially treated "summary" and
  "report" as different things and skipped the `DRAFT` label, so the approval bar never showed. The
  prompt now *requires* every per-participant summary to begin with `DRAFT — for human review`.
- **Gemini content arriving as typed blocks.** Gemini sometimes returns message content as a list of
  `{"type": "text", ...}` blocks instead of a string, which dumped a raw Python list into the chat. A
  small flattener (`_content_to_text`) normalizes both shapes.
- **Gemini free-tier rate limits.** Each turn fans out into several model calls, so the free tier throttles
  quickly (HTTP 429). We default to `gemini-2.5-flash-lite` (highest free throughput), make the model
  configurable via `LLM_MODEL`, and turn 429s into a friendly chat message instead of a crash.
- **Library drift on 1.x.** `create_react_agent` is deprecated in langgraph 1.x in favor of
  `langchain.agents.create_agent`, but `langgraph-supervisor` 0.0.31 is built against the
  `langgraph.prebuilt` version — so we keep it (and silence the benign warning), noting the reasoning in
  code. Building the FAISS index only when `data/reports/` is non-empty avoids needless embedding calls.
- **Windows console encoding.** The plain-English tool outputs use `→ • × …`, which the legacy cp1252
  console can't encode. `config.py` reconfigures stdout/stderr to UTF-8.

---

## 14. Future improvements

- **Persistent memory** — swap `InMemorySaver` for a `SqliteSaver`/Postgres checkpointer so conversations survive restarts.
- **Native HITL** — replace the UI-level approval with LangGraph `interrupt()` + `Command(resume=...)`.
- **Real report corpus** — drop the 102 real per-participant HTML reports into `data/reports/` to light up the FAISS RAG tool.
- **Deployment** — host on Hugging Face Spaces.
- **Streaming UI** — token-stream the final answer and show tool calls live as they happen.

---

*Synthetic data is generated automatically when the real CSV is absent; replace
`data/study_47731.csv` with real data (same columns) and everything works unchanged.*
