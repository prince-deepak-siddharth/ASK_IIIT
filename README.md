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

---

## Features

- **Agentic RAG** — Multi-node LangGraph agent with intelligent routing
- **Query Classification** — Automatically routes queries to the right pipeline (Simple RAG / Comparative RAG / Conversational)
- **Query Decomposition** — Breaks down complex comparative questions into sub-queries
- **PDF Ingestion** — Ingest college PDFs into a FAISS vector store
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
│   │   (app.py)          │         │   (curl / frontend)  │          │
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
│   │              FastAPI Server (main.py)                    │       │
│   │              Port: 8000                                  │       │
│   │              StreamingResponse via astream_events        │       │
│   └──────────────────────┬──────────────────────────────────┘       │
│                          │                                           │
│                          ▼                                           │
│   ┌─────────────────────────────────────────────────────────┐       │
│   │            LangGraph Agent (agent.py)                    │       │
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
├── agent.py              # LangGraph agent — nodes, edges, graph compilation
├── app.py                # Streamlit UI — chat interface with threading
├── main.py               # FastAPI server — REST API with streaming
├── ingest.py             # PDF ingestion — loads PDFs into FAISS vector store
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container image definition
├── docker-compose.yml    # One-command Docker deployment
├── .env                  # Environment variables (GOOGLE_API_KEY, etc.)
├── data/                 # PDF documents to ingest (not tracked in git)
└── vectorstore/          # FAISS index files (not tracked in git)
    └── faiss_index2/
        └── index.faiss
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
GOOGLE_API_KEY=your_google_api_key_here
```

### 5. Ingest PDF Documents

Place your PDF files in the `data/` folder, then run:

```bash
python ingest.py
```

This creates the FAISS vector store in `vectorstore/faiss_index/`.

### 6. Run the Application

**Streamlit UI:**
```bash
streamlit run app.py
```
Open → `http://localhost:8501`

**FastAPI Server:**
```bash
python main.py
```
Open → `http://localhost:8000/docs` (Swagger UI)

---

## Docker Deployment

### Build & Run

```bash
docker compose up --build
```

The app will be available at `http://localhost:8501`.

### Environment Variables

Make sure your `.env` file exists with `GOOGLE_API_KEY` before building.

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

## License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  Built for IIITDM Jabalpur
</p>
