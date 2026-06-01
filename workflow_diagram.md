# Workflow Diagram — N-of-1 Trial Intelligence System

A **supervisor** receives every user message and routes it to exactly **one** specialist agent at a
time (never in parallel). Each specialist uses its own tools, returns its result to the supervisor,
and the supervisor produces the final answer. An `InMemorySaver` checkpointer keyed by `thread_id`
persists state across turns, giving the conversation memory.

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

**Legend**

- **Supervisor Agent** — routes each turn; uses handoff tools (`transfer_to_<agent>`) under the hood.
- **Literature Agent** → `pubmed_search` (NCBI), `tavily_search` (Tavily) — 2 external APIs.
- **Stats Agent** → `calculate_nnt`, `interpret_odds_ratio`, `interpret_p_value`, `change_score` — custom Python.
- **Report Agent** → `get_participant_data` (CSV lookup), `search_reports` (FAISS RAG) — custom Python.
- **Checkpointer** — `InMemorySaver` persists the message state per `thread_id` so later turns see earlier ones.
- **Human-in-the-loop** — per-participant reports come back labeled `DRAFT` and wait for Approve / Request changes.
