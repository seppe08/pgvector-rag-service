# Production RAG & Evaluation Harness API

[![CI](https://github.com/seppe08/pgvector-rag-service/actions/workflows/ci.yaml/badge.svg)](https://github.com/seppe08/pgvector-rag-service/actions/workflows/ci.yaml)

An asynchronous, production-oriented Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **PostgreSQL (`pgvector` + Full-Text Search)**, **Redis**, and **ARQ**.

Instead of a basic synchronous chatbot wrapper, this project focuses on the backend engineering required to make AI retrieval **fast, non-blocking, and measurable**—including hybrid search with Reciprocal Rank Fusion (RRF), Redis query caching, lifespan model pre-warming, and an automated evaluation harness that tracks **MRR@K**, **Hit Rate@K**, and **p95 query latency**.

---

## Why This Project Exists

Most demo RAG pipelines break silently in production due to three common issues:
1. **Silent Regressions:** Tweaking chunk sizes or search logic without automated evaluation leads to "vibe-check" deployments. The built-in `/v1/evaluate` harness runs a golden dataset and persists quantitative retrieval metrics in PostgreSQL.
2. **Pure Vector Blind Spots:** Semantic vector search struggles with exact acronyms, error codes, and proper nouns, while pure keyword search fails on paraphrased questions. Combining both via **Reciprocal Rank Fusion (RRF)** delivers the best of both worlds.
3. **Blocking I/O & Cold Starts:** Parsing documents and generating embeddings synchronously blocks HTTP workers, while lazy-loading ML models causes massive tail-latency spikes. This service offloads ingestion to **ARQ background workers**, pre-warms the embedding model at startup, and caches frequent queries in **Redis**.

---

## System Architecture

```text
Client ──▶ FastAPI (Async API + Lifespan Model Pre-Warming)
              │
              ├──▶ Redis (Query Cache, 5-min TTL)
              │
              ├──▶ POST /v1/documents ──▶ Redis (ARQ Queue) ──▶ ARQ Worker (Chunk + Embed) ──▶ PostgreSQL (pgvector + tsvector)
              │
              ├──▶ POST /v1/query     ──▶ Hybrid Search (Vector + FTS + RRF) ────────────────▶ PostgreSQL
              │
              └──▶ POST /v1/evaluate  ──▶ Golden Dataset Runner (MRR@K, Hit Rate, p95) ──────▶ PostgreSQL (evaluation_runs)
```

---

## Tech Stack

* **API Framework:** FastAPI (async endpoints, lifespan hooks, Pydantic v2)
* **Database & Search:** PostgreSQL 16, `pgvector` (384-dim cosine similarity), `tsvector` GIN index (Full-Text Search), SQLAlchemy 2.0 (`asyncpg`), Alembic migrations
* **Background Jobs & Caching:** Redis 7, ARQ (`asyncio`-native task queue)
* **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, CPU thread-offloaded via `asyncio.to_thread`)
* **Testing & CI:** `pytest`, `pytest-asyncio`, `httpx`, GitHub Actions, `uv`

---

## Benchmarks

Evaluated against a 12-question golden dataset (`eval_datasets/golden_set.json`) at `top_k=5`:

| Search Mode | MRR@5 | Hit Rate@5 | p95 Latency | Engineering Observation |
| :--- | :---: | :---: | :---: | :--- |
| **FTS (Keyword only)** | `0.1667` | `16.7%` (2/12) | `54.87 ms` | Fails on paraphrased natural-language queries due to strict `AND` matching |
| **Vector (Semantic)** | `0.9583` | `100.0%` (12/12) | `1,615.48 ms` | Exposed a ~1.6s cold-start tail latency spike before lifespan pre-warming |
| **Hybrid (Vector + FTS via RRF)** | `0.9583` | `100.0%` (12/12) | `22.61 ms` | Warm model + Reciprocal Rank Fusion; 11/12 ranked #1, 1/12 ranked #2 |
| **Hybrid + Redis Cache Hit** | `0.9583` | `100.0%` (12/12) | `< 3.0 ms` | Normalized query cache hit with 5-minute TTL |

---

## Project Structure

```text
rag-eval-api/
├── .github/workflows/ci.yml      # Automated pytest CI pipeline
├── alembic/                      # Database migrations (pgvector + tables)
├── app/
│   ├── api/routes/
│   │   ├── documents.py          # Async file upload (202) & status polling
│   │   ├── query.py              # Hybrid search + Redis caching
│   │   └── evaluate.py           # Trigger & inspect evaluation runs
│   ├── core/config.py            # Pydantic BaseSettings
│   ├── db/
│   │   ├── models.py             # SQLAlchemy + pgvector + TSVECTOR models
│   │   └── session.py            # Async engine & session dependency
│   ├── services/
│   │   ├── ingestion.py          # Sliding-window chunker + embedding loader
│   │   ├── retrieval.py          # Vector search, FTS, and RRF fusion
│   │   └── evaluator.py          # MRR@K, Hit Rate@K, and p95 calculator
│   ├── workers/tasks.py          # ARQ background ingestion worker
│   └── main.py                   # FastAPI app + lifespan startup/shutdown
├── eval_datasets/
│   └── golden_set.json           # Ground-truth Q&A evaluation dataset
├── tests/
│   ├── test_api.py               # Mocked API & Redis cache hit/miss tests
│   └── test_services.py          # Unit tests for chunking, RRF, and p95 math
├── docker-compose.yml            # PostgreSQL (pgvector) + Redis
└── pyproject.toml                # Dependencies & pytest configuration
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/v1/documents` | Upload a `.txt` or `.md` file; returns `202 Accepted` and enqueues an ARQ job |
| `GET` | `/v1/documents/{document_id}` | Poll ingestion status (`pending`, `processing`, `completed`, `failed`) and chunk count |
| `POST` | `/v1/query` | Run `hybrid`, `vector`, or `fts` retrieval with Redis caching |
| `POST` | `/v1/evaluate` | Run `golden_set.json` against a chosen mode and persist metrics to PostgreSQL |
| `GET` | `/v1/evaluate` | List historical evaluation runs for regression tracking |
| `GET` | `/v1/evaluate/{run_id}` | Retrieve per-question breakdown for a specific evaluation run |

### Example: Query Request (`POST /v1/query`)

```json
{
  "query": "What happens when sulfur dioxide and nitrogen oxides mix with moisture?",
  "top_k": 5,
  "mode": "hybrid"
}
```

### Example: Trigger Evaluation (`POST /v1/evaluate`)

```json
{
  "mode": "hybrid",
  "top_k": 5
}
```

---

## Quick Start

### Prerequisites
* Docker & Docker Compose
* Python 3.13+ and [`uv`](https://docs.astral.sh/uv/)

### 1. Start PostgreSQL (`pgvector`) and Redis
```bash
docker compose up -d
```

### 2. Install Dependencies & Apply Migrations
```bash
uv sync
uv run alembic upgrade head
```

### 3. Run the ARQ Background Worker (Terminal 1)
```bash
uv run arq app.workers.tasks.WorkerSettings
```

### 4. Run the FastAPI Server (Terminal 2)
```bash
uv run uvicorn app.main:app --reload
```

Open interactive API docs at: **`http://127.0.0.1:8000/docs`**

---

## Running Tests

The test suite mocks Redis and database dependencies so it runs locally or in CI without external services:

```bash
uv run pytest -v
```
