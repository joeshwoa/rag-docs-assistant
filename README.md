# RAG Docs Assistant

[![CI](https://github.com/joeshwoa/rag-docs-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/joeshwoa/rag-docs-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-336791)

A production-shaped **Retrieval-Augmented Generation** platform for company documents in **Arabic and English**.
Upload PDFs, Markdown and text files into isolated projects, process and index them in the background, then ask
questions over a REST API, a web UI or WhatsApp. Every answer cites its sources (file and page).

**At a glance**

- Ask "ما هي مدة استرجاع المنتج؟" or "How many leave days do I get?" and get a short answer with `[S1]` citations that point to the exact file and page.
- An LLM agent decides what to search (tool calling), can search again in the other language, and refuses to guess when the documents do not say.
- One `docker compose up` starts 12 services: API, workers, queue, cache, database, reverse proxy and monitoring.
- 44 automated tests run on every push, including end-to-end tests on a real PostgreSQL + pgvector database.

**Stack:** FastAPI · PostgreSQL + pgvector (or Qdrant) · SQLAlchemy 2 async + Alembic · Celery + RabbitMQ + Redis + Flower ·
OpenAI-compatible LLMs (OpenAI, OpenRouter, Ollama, vLLM) and Cohere · Prometheus + Grafana · nginx · Docker Compose · GitHub Actions

## Highlights

- **Agentic answering with tool calling**: the LLM calls a `search_docs` tool (several times if needed, for example once in
  Arabic and once in English), then answers only from what it retrieved, with `[S1]`-style citations. A simple
  retrieve-then-generate mode and an extractive mode (no LLM) are also available.
- **Hybrid retrieval** on pgvector: vector similarity fused with PostgreSQL full-text ranking (Reciprocal Rank Fusion), so
  exact terms such as codes, numbers and names are found as well as paraphrases. HNSW index created once a collection
  is large enough.
- **Arabic-aware**: normalization for search (diacritics, tatweel, alef/yaa/taa-marbuta forms), per-document language
  detection, Arabic and English prompt templates chosen by the question's language, Arabic-safe file names, Windows-1256 text support.
- **Pluggable backends** behind small interfaces: an LLM factory (OpenAI-compatible, Cohere), an embeddings factory
  (OpenAI-compatible, Cohere, local sentence-transformers, offline hashing for tests) and a vector DB factory (pgvector, Qdrant).
- **Background pipeline**: Celery workers on dedicated queues (`file_processing`, `data_indexing`, `default`), a
  process-then-index workflow, retries, an idempotency table that stops duplicate in-flight jobs, a beat job that cleans
  old records, and Flower for monitoring. Without a broker everything runs inline, so local development needs only Postgres.
- **Streaming answers** over Server-Sent Events: sources arrive first, then tokens, then usage and cost.
- **WhatsApp Cloud API webhook**: verifies Meta's handshake and `X-Hub-Signature-256`, ignores retried deliveries, answers
  in the background and replies with the cited files.
- **Usage and cost tracking**: every question is logged with mode, channel, latency, tokens and estimated cost;
  `/projects/{id}/stats` summarizes it, and Prometheus exports it.
- **Observability**: Prometheus metrics (HTTP by route template, LLM tokens/cost/latency, retrieval latency, answers by mode
  and channel), merged across uvicorn workers, plus a provisioned Grafana dashboard, node and Postgres exporters and RabbitMQ metrics.
- **Security basics**: optional API keys (`X-API-Key`), upload type and size limits streamed in chunks, path-safe storage,
  `/metrics` blocked at nginx, internal dashboards bound to localhost, secrets only in `.env`.
- **Web UI** at `/ui/`: projects, upload, process and index with job progress, streaming chat with sources, stats.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        UI[Web UI /ui]
        API[REST clients]
        WA[WhatsApp users]
    end
    UI & API --> NG[nginx]
    WA -->|Meta webhook| NG
    NG --> FA[FastAPI]

    FA -->|upload| FS[(files volume)]
    FA -->|metadata, chunks, query logs, task records| PG[(PostgreSQL)]
    FA -->|queue job| MQ[[RabbitMQ]]
    MQ --> W[Celery workers]
    W -->|results| RD[(Redis)]
    W --> FS
    W -->|chunks| PG
    W -->|embed| EMB[Embeddings API / local model]
    W -->|vectors| VDB[(pgvector or Qdrant)]

    FA -->|search_docs tool| VDB
    FA <-->|chat + tool calls| LLM[LLM: OpenRouter / OpenAI / Ollama / Cohere]
    FA -->|reply| WAAPI[WhatsApp Cloud API]

    PR[Prometheus] -->|scrape| FA
    PR --> EXP[node / postgres / RabbitMQ exporters]
    GF[Grafana] --> PR
    FL[Flower] --> MQ
```

Code layout:

```
app/
  main.py                 app factory, routers, metrics, static UI
  core/                   config, async DB, container (DI), text utils, loaders, metrics, idempotency
  models/orm.py           SQLAlchemy models: projects, assets, chunks, task_executions, query_logs
  routes/                 base, projects, data, nlp, tasks, webhooks (+ schemas, deps, job dispatch)
  controllers/            projects, data (upload + processing), nlp (indexing, search, agent, streaming)
  stores/llm/             generation + embedding interfaces, providers, factory
  stores/vectordb/        vector DB interface, pgvector + Qdrant providers, factory
  templates/              prompt templates per locale (ar, en) + parser
  worker/                 Celery app, tasks, pipeline shared with the API
  integrations/whatsapp.py
  static/index.html       web UI
migrations/               Alembic
docker/                   Dockerfile, entrypoint, nginx, Prometheus, Grafana provisioning + dashboard
deploy/                   systemd unit and server notes
tests/                    unit + integration (real Postgres/pgvector) + Celery tests
scripts/                  evaluation (hit@k, MRR, answer check), sample PDF generator
docs/openapi.json         OpenAPI spec (import into Postman)
```

## Quick start

```bash
cp .env.example .env          # put your keys and passwords in .env
docker compose up -d --build
open http://localhost:8080/ui/
```

| Service | URL | Notes |
|---|---|---|
| API + web UI (via nginx) | http://localhost:8080 | OpenAPI docs at `/docs` |
| Grafana | http://localhost:3000 | admin / `GRAFANA_PASSWORD`, dashboard "RAG Docs Assistant - Overview" |
| Prometheus | http://localhost:9090 | |
| Flower | http://localhost:5555 | admin / `FLOWER_PASSWORD` |
| RabbitMQ UI | http://localhost:15672 | `RABBITMQ_USER` / `RABBITMQ_PASSWORD` |

Optional profiles: `docker compose --profile qdrant up -d` (then `VECTOR_DB_BACKEND=qdrant`, `QDRANT_URL=http://qdrant:6333`)
and `docker compose --profile ollama up -d` for a local LLM (then `docker compose exec ollama ollama pull qwen2.5:7b-instruct`
and point `GENERATION_BASE_URL` at `http://ollama:11434/v1`).

### Keys and secrets you add to `.env`

| Variable | Needed for |
|---|---|
| `GENERATION_API_KEY` | chat model (OpenRouter by default). Empty: extractive answers only. Not needed for Ollama. |
| `EMBEDDING_API_KEY` | embeddings API. Not needed with `EMBEDDING_BACKEND=local` |
| `COHERE_API_KEY` | only when a Cohere backend is selected |
| `API_KEYS` | the keys clients send as `X-API-Key` |
| `POSTGRES_PASSWORD`, `RABBITMQ_PASSWORD`, `REDIS_PASSWORD`, `FLOWER_PASSWORD`, `GRAFANA_PASSWORD` | infrastructure; required, Compose refuses to start without them (no built-in defaults) |
| `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID` | only for the WhatsApp channel |

`EMBEDDING_DIM` must match the embedding model. Collections are named `collection_{dim}_{project_id}`, so switching models
starts a fresh collection; re-index with `do_reset`.

### Local development without Docker

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
docker compose up -d pgvector              # or any Postgres with pgvector
alembic upgrade head
uvicorn app.main:app --reload              # CELERY_BROKER_URL empty: jobs run inline
```

## API

All routes except health and webhooks need `X-API-Key` when `API_KEYS` is set.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/v1/health` | DB status and active backends |
| POST/GET | `/api/v1/projects` | create / list projects |
| GET/DELETE | `/api/v1/projects/{id}` | get / delete a project (files, chunks and vectors) |
| GET | `/api/v1/projects/{id}/stats` | files, chunks, index size, questions, tokens, cost, latency |
| GET | `/api/v1/projects/{id}/queries` | recent questions with mode, latency and cost |
| POST | `/api/v1/data/upload/{project_id}` | upload files (validated, deduplicated by hash) |
| GET/DELETE | `/api/v1/data/files/{project_id}[/{file_id}]` | list / delete files (removes their vectors) |
| POST | `/api/v1/data/process/{project_id}` | chunk files (`file_id`, `chunk_size`, `overlap_size`, `do_reset`) |
| POST | `/api/v1/data/process-and-push/{project_id}` | chunk and index in one job |
| POST | `/api/v1/nlp/index/push/{project_id}` | embed and push un-indexed chunks |
| GET | `/api/v1/nlp/index/info/{project_id}` | vector count, index, size |
| POST | `/api/v1/nlp/index/search/{project_id}` | semantic/hybrid search |
| POST | `/api/v1/nlp/index/answer/{project_id}` | answer with citations (`mode`: agent, simple, extractive) |
| POST | `/api/v1/nlp/index/answer/{project_id}/stream` | streamed answer (SSE) |
| GET | `/api/v1/tasks/{id}` | background job status and result |
| GET/POST | `/api/v1/webhooks/whatsapp` | Meta verification / incoming messages |

```bash
K="X-API-Key: YOUR_KEY"
curl -H "$K" -F files=@sample_docs/leave_policy.md -F files=@sample_docs/return_policy_ar.md localhost:8080/api/v1/data/upload/1
curl -H "$K" -H 'content-type: application/json' -d '{}' localhost:8080/api/v1/data/process-and-push/1
curl -H "$K" localhost:8080/api/v1/tasks/1
curl -H "$K" -H 'content-type: application/json' -d '{"text": "ما هي مدة استرجاع المنتج؟"}' localhost:8080/api/v1/nlp/index/answer/1
curl -N -H "$K" -H 'content-type: application/json' -d '{"text": "How many leave days?"}' localhost:8080/api/v1/nlp/index/answer/1/stream
```

## Tests and evaluation

```bash
pytest                                     # unit tests (no services needed)
docker compose exec pgvector psql -U rag -d rag -c "CREATE DATABASE rag_test"
TEST_DATABASE_URL=postgresql+asyncpg://rag:PASSWORD@localhost:5432/rag_test pytest   # + integration and Celery tests

python scripts/evaluate.py --url http://localhost:8080 --api-key YOUR_KEY --project 1 --k 3 --answers
```

44 tests cover chunking, Arabic normalization, templates, providers (mocked HTTP), Qdrant (embedded), the agent loop
(forced first search, stable labels across searches, search budget, bad tool arguments), the WhatsApp signature and payloads,
and the full API on real pgvector: upload validation, processing, indexing, hybrid search in both languages, PDF page numbers,
all answer modes, streaming, stats, file and project deletion, project isolation, API keys, metrics and Celery tasks.
The integration tests use an offline hashing embedder and a scripted LLM, so they run without keys; answer quality
with a real model is what `scripts/evaluate.py --answers` measures.

The sample documents describe a fictional company and exist only for the demo.

## Course coverage

This project was built while following the Arabic course
[mini-RAG: From notebooks to production](https://www.youtube.com/playlist?list=PLvLvlVqNQGHCUR2p0b8a0QpVjDUg50wQj)
by Abu Bakr Soliman. Each topic is implemented here in its own way:

| Course topic | Where it lives here |
|---|---|
| Project architecture | layered `routes → controllers → stores/models`, DI container in `app/core/container.py` |
| FastAPI, nested routes, env values | `app/routes/*` with `/api/v1` prefixes, `app/core/config.py` (pydantic-settings) |
| Uploading a file (type/size validation, chunked writes) | `DataController.save_upload` |
| File processing (loaders, chunk size, overlap, reset) | `app/core/loaders.py`, `app/core/text.py`, `DataController.process` |
| Schemes, models and indexes (MongoDB in the course, later moved to Postgres + SQLAlchemy + Alembic; Postgres is used directly here) | `app/models/orm.py` (indexes, unique constraints), `migrations/` |
| Data pipeline enhancements (process all files, skip processed, `do_reset`) | `DataController.process`, `worker/pipeline.py` |
| LLM factory (OpenAI, Cohere) | `app/stores/llm/` |
| Vector DB factory (Qdrant, pgvector) | `app/stores/vectordb/` |
| Semantic search | `NLPController.search`, `/nlp/index/search` |
| Augmented answers and Arabic/English prompt templates | `app/templates/`, `NLPController.answer` |
| Ollama local LLM server | OpenAI-compatible provider + `ollama` Compose profile |
| pgvector (distance methods, index threshold) | `providers/pgvector.py` (`VECTOR_DB_DISTANCE`, `PGVECTOR_INDEX_THRESHOLD`) |
| Deployment: Docker Compose, nginx, Prometheus, Grafana, exporters, systemd, CI/CD | `docker-compose.yml`, `docker/`, `deploy/`, `.github/workflows/` |
| Celery workers, queues, workflow chaining, beat, Flower, idempotency | `app/worker/`, `app/core/idempotency.py` |

Added beyond the course: tool-calling agent with citations, hybrid search with RRF, Arabic normalization, streaming (SSE),
WhatsApp webhook, usage and cost tracking, API keys, web UI, merged multi-worker metrics, evaluation script and CI tests on pgvector.

## Limitations and next steps

- Scanned PDFs need OCR first (they are processed as `empty`).
- Full-text search uses PostgreSQL's `simple` configuration plus Arabic normalization, not stemming.
- The agent's tool calling needs an OpenAI-compatible model with function calling; Cohere runs in simple mode.
- WhatsApp message de-duplication is per API process; use Redis for it when running several API replicas.
- Ideas: cross-encoder re-ranking, conversation memory, OCR, per-project prompts, an Odoo connector as a second agent tool.
