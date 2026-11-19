# ASK IIIT — Intelligent College Assistant Chatbot

<p align="center">
  <img src="https://img.shields.io/badge/LangGraph-Agent-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Gemini-Google%20AI-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/FAISS-VectorStore-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Streamlit-Frontend-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-teal?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge" />
</p>

ASK IIIT is an **agentic RAG (Retrieval-Augmented Generation) chatbot** built for **IIITDM Jabalpur**. It uses a **LangGraph multi-node agent** with query classification, decomposition, and retrieval to answer college-related questions from ingested PDF documents. The system supports **real-time streaming**, **multi-turn conversation threads**, and **persistent memory**.

---

## Table of Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Agent Flow (LangGraph)](#agent-flow-langgraph)
- [How Threads, Persistence & Streaming Work](#how-threads-persistence--streaming-work)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Docker Deployment](#docker-deployment)
- [API Usage](#api-usage)
- [Advanced Retrieval & Evaluation](#advanced-retrieval--evaluation)

---

## Features

- **Agentic RAG** — Multi-node LangGraph agent with intelligent routing
- **Query Classification** — Automatically routes queries to the right pipeline (Simple RAG / Comparative RAG / Conversational)
- **Query Decomposition** — Breaks down complex comparative questions into sub-queries
- **PDF Ingestion** — Ingest college PDFs into a FAISS vector store
- **Advanced Retrieval** — Hybrid dense + BM25 search, Reciprocal Rank Fusion, cross-encoder reranking, multi-query expansion
- **Evaluation Suite** — Retrieval metrics (Hit@k, MRR, nDCG) and LLM-judge answer scoring
- **Multi-Turn Threads** — Each conversation has its own thread with full history
- **Persistent Memory** — Conversations are checkpointed and can be resumed
- **Real-Time Streaming** — Token-by-token response streaming in both UI and API
- **Streamlit UI** — Chat interface with sidebar thread management
- **FastAPI Server** — Production-ready REST API with streaming endpoint
- **Docker Support** — One-command deployment with Docker Compose

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          CLIENT LAYER                              │
│                                                                     │
│   ┌─────────────────────┐         ┌─────────────────────┐          │
│   │   Streamlit UI      │         │   Any HTTP Client   │          │
│   │   (apps/)           │         │   (curl / frontend)  │          │
│   │   Port: 8501        │         │                      │          │
│   └────────┬────────────┘         └──────────┬───────────┘          │
│            │                                  │                      │
└────────────┼──────────────────────────────────┼──────────────────────┘
             │                                  │
             │  Direct Python Import            │  HTTP POST /chat/stream
             │                                  │
┌────────────┼──────────────────────────────────┼──────────────────────┐
│            ▼              SERVER LAYER        ▼                      │
│   ┌─────────────────────────────────────────────────────────┐       │
│   │              FastAPI Server (apps/api)                  │       │
│   │              Port: 8000                                  │       │
│   │              StreamingResponse via astream_events        │       │
│   └──────────────────────┬──────────────────────────────────┘       │
│                          │                                           │
│                          ▼                                           │
│   ┌─────────────────────────────────────────────────────────┐       │
│   │            LangGraph Agent (ask_iiit)                    │       │
│   │                                                          │       │
│   │   ┌──────────┐  ┌──────────┐  ┌───────────────┐        │       │
│   │   │ Query    │→ │ Classify │→ │ Route to      │        │       │
│   │   │ Rewrite  │  │ Query    │  │ Pipeline      │        │       │
│   │   └──────────┘  └──────────┘  └───────┬───────┘        │       │
│   │                                        │                 │       │
│   │              ┌─────────────────────────┼────────┐       │       │
│   │              ▼             ▼            ▼        │       │       │
│   │        Simple RAG   Comparative   Conversational│       │       │
│   │                       RAG                        │       │       │
│   └──────────────────────┬──────────────────────────┘       │
│                          │                                   │
│              ┌───────────┴────────────┐                      │
│              ▼                        ▼                      │
│   ┌──────────────────┐    ┌────────────────────┐            │
│   │  FAISS Vector    │    │  MemorySaver       │            │
│   │  Store           │    │  (Checkpointer)    │            │
│   │  (Retrieval)     │    │  (Persistence)     │            │
│   └──────────────────┘    └────────────────────┘            │
│                                                              │
│   ┌─────────────────────────────────────────────────────┐   │
│   │  Google Gemini API                                  │   │
│   └─────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

---

## Agent Flow (LangGraph)

The agent is a **compiled LangGraph `StateGraph`** with conditional routing. Here's the full execution flow:

```mermaid
flowchart TD
    A([START]) --> B[inject_system_prompt]
    B --> C[rewrite_query]
    C --> D[classify_query]
    D --> E{Router}

    E -->|conversational| F[handle_chat]
    E -->|simple_rag| G[retrieve_docs]
    E -->|comparative_rag| H[decompose_query]

    F --> Z([END])

    G --> I[generate_answer]
    I --> Z

    H --> J[retrieve_multi_docs]
    J --> K[generate_synthesized_answer]
    K --> Z

    style A fill:#00C853,color:#fff
    style Z fill:#FF1744,color:#fff
    style E fill:#FF9100,color:#fff
    style B fill:#2979FF,color:#fff
    style C fill:#2979FF,color:#fff
    style D fill:#2979FF,color:#fff
    style F fill:#AA00FF,color:#fff
    style G fill:#00BFA5,color:#fff
    style I fill:#00BFA5,color:#fff
    style H fill:#FFD600,color:#000
    style J fill:#FFD600,color:#000
    style K fill:#FFD600,color:#000
```

### Node Descriptions

| Node | Purpose |
|---|---|
| **inject_system_prompt** | Adds a system message to set the assistant's persona (runs only once per thread) |
| **rewrite_query** | Rewrites the user's latest question into a standalone query using chat history |
| **classify_query** | Classifies the query into `simple_rag`, `comparative_rag`, or `conversational` |
| **handle_chat** | Answers purely conversational questions from chat history (no retrieval) |
| **retrieve_docs** | Retrieves top-3 relevant document chunks from FAISS for simple queries |
| **generate_answer** | Generates a grounded answer using retrieved context + LLM |
| **decompose_query** | Breaks comparative questions into multiple sub-queries |
| **retrieve_multi_docs** | Retrieves documents for each sub-query and deduplicates results |
| **generate_synthesized_answer** | Synthesizes a comprehensive answer from all retrieved sub-query contexts |

### Three Pipelines

```
Pipeline 1 — SIMPLE RAG
  User Query → Rewrite → Classify → Retrieve Docs → Generate Answer → END

Pipeline 2 — COMPARATIVE RAG
  User Query → Rewrite → Classify → Decompose → Multi-Retrieve → Synthesize Answer → END

Pipeline 3 — CONVERSATIONAL
  User Query → Rewrite → Classify → Handle Chat (history-only) → END
```

---

## How Threads, Persistence & Streaming Work

### 1. Threads (Conversation Isolation)

```mermaid
flowchart LR
    subgraph User Session
        A[Thread abc-123] -->|"Config: thread_id=abc-123"| G[LangGraph Agent]
        B[Thread def-456] -->|"Config: thread_id=def-456"| G
        C[Thread ghi-789] -->|"Config: thread_id=ghi-789"| G
    end

    G --> CS[(Checkpointer Store)]
    CS -->|Load State| G
```

- Every conversation gets a **unique `thread_id`** (UUID).
- The `thread_id` is passed via `config = {"configurable": {"thread_id": "..."}}`
- The LangGraph agent uses this config to **isolate state** between conversations.
- **Streamlit UI** manages threads in the sidebar — users can create new chats and switch between them.
- **FastAPI** accepts an optional `thread_id` in the request body; if omitted, a new thread is created.

### 2. Persistence (Checkpointing)

```mermaid
flowchart TD
    subgraph "Per-Thread State (AgentState)"
        M[messages]
        CTX[context]
        RQ[rewritten_query]
        QT[query_type]
        SQ[sub_queries]
    end

    M --> CP[MemorySaver Checkpointer]
    CTX --> CP
    RQ --> CP
    QT --> CP
    SQ --> CP

    CP -->|"Save after each node"| Store[(In-Memory Store)]
    Store -->|"Restore on next invoke"| CP
```

- The agent is compiled with a **`MemorySaver` checkpointer**: `workflow.compile(checkpointer=checkpointer)`
- After **every node execution**, the entire `AgentState` is saved (messages, context, query type, etc.)
- On the next user message in the **same thread**, the full state is **restored automatically**
- This enables **multi-turn conversations** — the agent remembers previous questions and answers
- The state can be loaded anytime via `chatbot.get_state(config)` (used by the Streamlit sidebar to restore chats)
- **Upgrade path**: The code includes commented-out `RedisSaver` for production-grade persistent storage

### 3. Streaming (Real-Time Token Output)

```mermaid
sequenceDiagram
    participant User
    participant Streamlit/FastAPI
    participant LangGraph Agent
    participant Gemini LLM

    User->>Streamlit/FastAPI: Send query
    Streamlit/FastAPI->>LangGraph Agent: astream_events(input, config)
    LangGraph Agent->>Gemini LLM: Prompt with context

    loop Token-by-Token
        Gemini LLM-->>LangGraph Agent: AIMessageChunk (token)
        LangGraph Agent-->>Streamlit/FastAPI: on_chat_model_stream event
        Streamlit/FastAPI-->>User: Display token
    end

    Gemini LLM-->>LangGraph Agent: Final token
    LangGraph Agent-->>Streamlit/FastAPI: on_chain_end event
    Streamlit/FastAPI-->>User: Complete response
```

- **`astream_events`** is used (not `astream`) — this provides fine-grained event streaming from all internal nodes.
- **Streamlit** filters for `on_chat_model_stream` events from the answer-generating nodes (`generate_answer`, `generate_synthesized_answer`, `handle_chat`) and updates the UI placeholder token-by-token.
- **FastAPI** uses `StreamingResponse` with an async generator that yields each token chunk as `text/plain`.
- A **fallback mechanism** exists in Streamlit: if streaming fails, the final `on_chain_end` output is used instead.

---

## Tech Stack

| Component | Technology |
|---|---|
| **Agent Framework** | LangGraph (StateGraph) |
| **LLM** | Google Gemini |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L12-v2` |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **Checkpointer** | LangGraph MemorySaver (Redis-ready) |
| **Frontend** | Streamlit |
| **Backend API** | FastAPI + Uvicorn |
| **Containerization** | Docker + Docker Compose |
| **Language** | Python 3.11 |

---

## Project Structure

```
ASK_IIIT/
├── ask_iiit/                     # Core Python package
│   ├── agent.py                  #   LangGraph agent — nodes, edges, graph compilation
│   └── rag/                      #   Advanced retrieval pipeline
│       ├── config.py             #     paths + embedding model
│       ├── indexing.py           #     clean → chunk → dedupe → FAISS + chunks.jsonl
│       └── retrieval.py          #     AdvancedRetriever (dense + BM25 + RRF + rerank + multi-query)
├── apps/                         # Entry points
│   ├── streamlit_app.py          #   Streamlit chat UI with threading
│   └── api.py                    #   FastAPI server with streaming
├── evaluation/                   # Evaluation suite
│   ├── metrics.py                #   Hit@k, Recall@k, MRR, nDCG@k
│   ├── llm.py                    #   Groq judge/generator helpers
│   ├── paths.py                  #   eval dir / results dir
│   ├── generate_testset.py       #   synthetic Q/A set with ground-truth chunk ids
│   ├── eval_retrieval.py         #   retrieval ablation study
│   ├── eval_generation.py        #   LLM-as-judge answer quality
│   ├── testset.jsonl             #   generated test questions
│   └── results/                  #   JSON/Markdown outputs (not tracked)
├── scripts/legacy_ingest.py      # Original basic ingestion script
├── notebooks/check.ipynb         # Exploration notebook
├── vectorstore/
│   ├── advanced_index/           #   index used by the agent
│   └── faiss_index2/             #   legacy index (fallback)
├── data/                         # Source PDFs — not tracked
├── Makefile                      # make index | ui | api | testset | eval
├── Dockerfile, docker-compose.yml, .devcontainer/
├── requirements.txt
└── .env                          # GROQ_API_KEY etc. — not tracked
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- [Google Gemini API Key](https://aistudio.google.com/apikey)

### 1. Clone the Repository

```bash
git clone https://github.com/prince-deepak-siddharth/ASK_IIIT.git
cd ASK_IIIT
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key_here
# optional: AGENT_MODEL=openai/gpt-oss-120b   (default Groq model used by the agent)
```

### 5. Ingest PDF Documents

Place your PDF files in the `data/` folder, then run:

```bash
export PYTHONPATH=.            # run everything from the project root
python -m ask_iiit.rag.indexing   # or: make index
```

This builds the hybrid index in `vectorstore/advanced_index/` (FAISS + BM25 chunk store).

### 6. Run the Application

**Streamlit UI:**
```bash
streamlit run apps/streamlit_app.py   # or: make ui
```
Open → `http://localhost:8501`

**FastAPI Server:**
```bash
python apps/api.py   # or: make api
```
Open → `http://localhost:8000/docs` (Swagger UI)

**Streamlit Community Cloud**

Select `apps/streamlit_app.py` as the main file. In the app's secrets settings, add `GROQ_API_KEY` as a top-level key.

---

## Docker Deployment

### Build & Run

```bash
docker compose up --build
```

The app will be available at `http://localhost:8501`.

### Environment Variables

Make sure your `.env` file exists with `GROQ_API_KEY` before building.

---

## API Usage

### POST `/chat/stream`

Stream a chat response token-by-token.

**Request:**
```json
{
  "query": "What are the courses offered at IIITDMJ?",
  "thread_id": "optional-uuid-for-persistence"
}
```

**Response:** `text/plain` streamed tokens.

**Example with curl:**
```bash
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "Tell me about IIITDMJ placements"}' \
  --no-buffer
```

---

## Advanced Retrieval & Evaluation

### Retrieval pipeline (`rag/`)

```
query ─► [multi-query expansion] ─► dense (FAISS, top 20) ┐
                                  └► sparse (BM25, top 20) ┴► RRF fusion ─► cross-encoder rerank ─► top-k
```

| Stage | Detail |
|---|---|
| Indexing | PDF text cleaned, 800-char chunks (120 overlap), document name prepended, exact duplicates removed (770 dropped → 4,239 chunks) |
| Dense | `all-MiniLM-L12-v2` embeddings, normalized, FAISS |
| Sparse | BM25 (`rank-bm25`) over the same chunks |
| Fusion | Reciprocal Rank Fusion (k=60) |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` on the top 20 candidates |
| Multi-query | LLM paraphrases the query; results from all variants are fused (used by the agent) |

Every stage is a flag in `RetrievalConfig`, so each can be ablated.

### Running it

```bash
python -m ask_iiit.rag.indexing                        # build vectorstore/advanced_index
python -m evaluation.generate_testset --n 80    # synthetic Q/A with ground-truth chunks
python -m evaluation.eval_retrieval             # retrieval ablation
python -m evaluation.eval_generation --limit 50 # LLM-judge answer quality
```

Judge / answer models are set with `EVAL_JUDGE_MODEL` (default `openai/gpt-oss-120b`) and `EVAL_GEN_MODEL` (default `openai/gpt-oss-20b`).

### Evaluation results

**Retrieval ablation** — 80 synthetic questions, each with one ground-truth chunk (final k = 5):

| Configuration | MRR | Hit@1 | Hit@3 | Hit@5 | nDCG@5 | Latency / query |
|---|---|---|---|---|---|---|
| Dense only | 0.375 | 0.263 | 0.500 | 0.538 | 0.416 | 11 ms |
| BM25 only | 0.658 | 0.550 | 0.775 | 0.800 | 0.695 | 14 ms |
| Hybrid (RRF) | 0.520 | 0.375 | 0.675 | 0.700 | 0.566 | 33 ms |
| Dense + rerank | 0.517 | 0.450 | 0.588 | 0.613 | 0.542 | 532 ms |
| **Hybrid + rerank (full)** | **0.679** | **0.588** | **0.775** | **0.800** | **0.709** | 594 ms |

**Takeaways**
- The full pipeline gives the best ranking quality (MRR 0.679, Hit@1 0.588). BM25 alone is close, and on Hit@5 it ties the full pipeline at 0.800.
- MiniLM dense-only retrieval had the lowest Hit@5 (0.538). Reranking raised its Hit@1 from 0.263 to 0.450.
- Reranking costs ~0.5 s per query on CPU.

**BGE retrieval benchmark** — nine variants evaluated on 80 development questions and 56 holdout questions, with duplicate questions and shared source pages excluded across splits. Both embedding indexes used the same 4,239 chunks.

| Hybrid configuration | Dev MRR@5 | Dev Hit@5 | Holdout MRR@5 | Holdout Hit@5 | Holdout CPU ms/query |
|---|---|---|---|---|---|
| MiniLM embeddings + MiniLM reranker (baseline) | 0.679 | 80.0% | 0.629 | 71.4% | 603 |
| BGE base embeddings + MiniLM reranker | 0.672 | 80.0% | **0.657** | 76.8% | 632 |
| BGE base embeddings + BGE base reranker | 0.704 | **85.0%** | 0.631 | **78.6%** | — |
| BGE base embeddings + BGE base reranker, BM25 weight 1.5, 2.0, or 3.0, pool 30 | **0.705** | 82.5% | 0.640 | **78.6%** | — |

BGE embeddings with the MiniLM reranker achieved the highest holdout MRR@5. The BGE reranker put a relevant chunk in the top five most often. The three BM25 weights admitted the same candidates and tied. The four BGE reranker variants shared scores during evaluation, with a combined holdout time of 6.66 s/query.

Run the benchmark with `python -m evaluation.eval_improvements` once both embedding indexes are available. [All nine variants and timings](evaluation/results/improvements.md) · [Raw results](evaluation/results/improvements.json)

**Answer quality** — end-to-end (hybrid + rerank retrieval, k=4 → `gpt-oss-20b` answer → `gpt-oss-120b` judge), 50 questions, scores 1–5:

| Metric | Score |
|---|---|
| Faithfulness (answer supported by context) | 4.94 / 5 |
| Answer correctness (vs. reference) | 4.22 / 5 |
| Context relevance | 4.54 / 5 |
| Retrieval Hit@4 | 74% |

Answers are almost never hallucinated (faithfulness 4.94). The weaker spot is retrieval: when the right chunk isn't in the top 4, correctness drops. Raw per-question results are in `evaluation/results/`.

> **Caveat:** the questions are LLM-generated from the chunks, so they share wording with the source text. This favors lexical (BM25) retrieval and likely overstates all scores. Review `evaluation/testset.jsonl` by hand and add real student questions before drawing firm conclusions.

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built for IIITDM Jabalpur
</p>
