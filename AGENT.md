# Agent Service — Architecture & Operations Guide

> **Last Updated:** July 1, 2026 (async polling — 202 + background task, fixes Vercel 502 timeout)
> **Location**: `backend/agent_service/` (microservice), `backend/app/features/agents/user_agents/` (backend proxy)
> **Related**: [CLAUDE.md](./CLAUDE.md) (overview), [FRONTEND.md](./FRONTEND.md) (UI), [testing_agent.md](./testing_agent.md) (E2E tests)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Agent Service Microservice](#3-agent-service-microservice)
4. [Presentation Agent Pipeline](#4-presentation-agent-pipeline)
5. [LLM Providers](#5-llm-providers)
6. [Backend Proxy Layer](#6-backend-proxy-layer)
7. [Database Schema](#7-database-schema)
8. [Frontend Integration](#8-frontend-integration)
9. [API Endpoints](#9-api-endpoints)
10. [Configuration & Environment Variables](#10-configuration--environment-variables)
11. [Deployment](#11-deployment)
12. [Testing](#12-testing)

---

## 1. Overview

The Agent Service is a **separate microservice** that executes AI agents — specialized pipelines that transform multi-source inputs into structured outputs. Three agents ship today: **Presentation** (slides from videos/URLs/docs), **Flashcard** (study cards), and **Quiz** (interactive assessments).

Key design decisions:
- **Separate microservice** (port 8000) — follows the `reranker-worker` pattern: own Dockerfile, own Railway service, own DB (`agent_db`)
- **Backend acts as thin proxy** — handles auth, quota, file resolution, execution persistence, then delegates to agent-service via HTTP
- **Gemini for video understanding** — full visual + audio analysis via Gemini 2.5 Flash (not just transcript)
- **OpenAI gpt-4o-mini for generation** — outline planning + per-slide parallel generation
- **Output = NanoApp sections** — reuses the existing `SmartCardRenderer` and export pipeline (PPTX/PDF/CSV)

---

## 2. Architecture

```
Frontend (/studio)
    │  POST /api/v1/agents/{slug}/run  (via Next.js rewrite)
    │  Returns 202 immediately with execution_id
    │  Polls GET /api/v1/workflows/executions/{id} for results
    ▼
Backend (FastAPI, port 8001)
    │  Auth → Resolve FILE sources → Create WorkflowExecution(pending)
    │  BackgroundTasks → RemoteAgentClient (httpx) → update execution
    ▼
Agent Service (FastAPI, port 8000)
    ├── PresentationAgent (slides from multi-source inputs)
    ├── FlashcardAgent (study cards from content)
    ├── QuizAgent (interactive assessments from content)
    │   ├── GeminiVideoService (google-genai SDK)
    │   ├── UrlContentExtractor (httpx + BeautifulSoup, SSRF-protected)
    │   └── OpenAI gpt-4o-mini (generation + outline + expansion)
    ├── Own Postgres DB (agent_db — runs, sources, embeddings)
    └── SentenceTransformer (all-MiniLM-L6-v2 for similarity)
```

---

## 3. Agent Service Microservice

**Directory**: `backend/agent_service/`

```
backend/agent_service/
├── Dockerfile                    # python:3.11-slim, gunicorn+uvicorn, 2 workers
├── railway.toml                  # healthcheck /health, 300s timeout
├── requirements.txt              # fastapi, openai, google-genai, groq, httpx, asyncpg, pgvector
├── pytest.ini                    # test config
├── agent_service/
│   ├── app.py                    # FastAPI app, lifespan, all endpoints
│   ├── config.py                 # Env-based config (frozen dataclass)
│   ├── schemas.py                # Pydantic models (Source, AgentRunRequest/Response, AgentInfo)
│   ├── base.py                   # BaseAgent ABC
│   ├── registry.py               # Agent discovery registry (module-level singleton)
│   ├── gemini.py                 # GeminiVideoService (Gemini 2.5 Flash + transcript fallback)
│   ├── url_extractor.py          # URL content extraction (SSRF-protected)
│   ├── repository.py             # Data access layer (runs, sources, embeddings)
│   ├── history.py                # Similarity matching (pgvector cosine distance)
│   ├── db/
│   │   ├── engine.py             # AsyncEngine + session factory, init_db()
│   │   └── models.py             # SQLAlchemy: AgentRun, UserSource, RunSource
│   └── agents/
│       ├── presentation.py       # PresentationAgent
│       ├── flashcard.py          # FlashcardAgent
│       └── quiz.py               # QuizAgent
└── tests/                        # 161 unit tests
    ├── test_app.py               # API endpoints (16)
    ├── test_presentation.py      # Full pipeline with mocked OpenAI (28)
    ├── test_flashcard.py         # Flashcard agent pipeline (14)
    ├── test_quiz.py              # Quiz agent pipeline (14)
    ├── test_gemini.py            # Video understanding (22)
    ├── test_url_extractor.py     # URL extraction + SSRF (23)
    ├── test_repository.py        # DB operations, upsert (12)
    ├── test_history.py           # Similarity matching (9)
    └── test_schemas.py           # Pydantic validation (23)
```

### BaseAgent ABC

Every agent implements:
```python
class BaseAgent(ABC):
    slug: str                          # URL-safe identifier
    display_name: str                  # UI label
    accepted_sources: list[SourceType] # youtube_url, web_url, file, text
    input_fields: list[InputField]     # Dynamic form fields (select, number, text)
    max_sources: int                   # Default 10

    async def run(sources, prompt, options) -> AgentRunResponse
```

### Agent Registry

Module-level singleton populated during `lifespan` startup. Three agents:
- `presentation` → `PresentationAgent`
- `flashcard` → `FlashcardAgent`
- `quiz` → `QuizAgent`

---

## 4. Presentation Agent Pipeline

Five-stage pipeline (4 LLM calls + 1 optional expansion):

```
Sources (YouTube, URL, file, text)
    │
    ▼ Step 1: EXTRACT (parallel asyncio.gather)
    ├── YouTube → GeminiVideoService (Gemini 2.5 Flash, FileData Part)
    ├── Web URL → UrlContentExtractor (fetch + parse HTML)
    ├── File → text passed from backend (already resolved)
    └── Text → raw passthrough
    │
    ▼ Step 2: DATA MAP (1 LLM call, gpt-4o-mini)
    │  Pre-extracts all numbers, stats, quotes, named entities
    │  Classifies content domain (Technology, Finance, etc.)
    │  Prevents empty chart/metric slides by proving data exists
    │
    ▼ Step 3: OUTLINE (1 LLM call, gpt-4o-mini)
    │  Plans slide structure with domain-expert persona
    │  Narrative arc: hook → complexity → resolution
    │  Strict type demotion: no metric/chart without data map proof
    │  Output: JSON array of SlideBriefs [{slide_num, title, type, brief}]
    │
    ▼ Step 4: GENERATE (1 LLM call for ALL slides, gpt-4o-mini)
    │  Single-call mode (default): all slides in one JSON array response
    │  77% fewer tokens vs per-slide mode (2K vs 9K for 10 slides)
    │  Each slide includes: type, title, data, layout_hint, emphasis
    │  Configurable via SLIDE_GENERATION_MODE (single_call | per_slide)
    │  Falls back to per_slide on JSON parse failure
    │
    ▼ Step 5: EXPAND (optional, 1 LLM call, gpt-4o-mini)
    │  Enriches slides with verified external facts (competitors, market data)
    │  Domain-expert persona for accurate enrichment
    │  Attributions: "(external, per Statista)" on every added fact
    │  Strict no-fabrication rules — returns unchanged if unsure
    │  User-configurable via "Expand with External Data" option
    │
    ▼ Result: AgentRunResponse with sections[] + metadata
```

**Slide types**: header, text, list, metric, key_value, table, chart_bar, chart_pie, timeline, alert, checklist

**Visual design fields** (read by SmartCardRenderer):
- `layout_hint` — `hero` (accent gradient, max 1) or `full_width` (standard, all other slides)
- `emphasis` — `primary` (key insights, max 2), `secondary` (default), `subtle` (less critical)

**Options** (dynamic form fields):
- `audience` — General, Executives, Technical, Students, Sales
- `slide_count` — number (default 10, max 30)
- `style` — Professional, Casual, Data-Heavy, Storytelling, Minimal
- `focus` — free text for focus areas
- `expand` — No (default), Yes — enrich slides with external data

**Prompts** (centralized in `agent_service/prompts/presentation.py`):
- `build_data_map_prompt()` — domain classification + data extraction
- `build_outline_prompt()` — narrative arc + strict type demotion
- `build_all_slides_prompt()` — single-call generation with design hints
- `build_slide_prompt()` — per-slide generation (legacy fallback)
- `build_expansion_prompt()` — external data enrichment with no-fake-data rules

---

## 5. LLM Providers

| Purpose | Provider | Model | Used In |
|---------|----------|-------|---------|
| **Video understanding** | Google Gemini | `gemini-2.5-flash` | `GeminiVideoService` — full visual + audio analysis via `FileData` Part |
| **Slide generation** | OpenAI | `gpt-4o-mini` (Railway override) | `PresentationAgent` — data map + outline + single-call slides + expansion |
| **Transcript fallback** | youtube-transcript-api | N/A (SDK) | `_transcript_fallback()` — text-only when Gemini fails |
| **Similarity embeddings** | SentenceTransformers | `all-MiniLM-L6-v2` (384-dim) | `HistoryService` — prompt similarity for "similar runs" |

**Gemini video understanding flow:**
1. If `GEMINI_API_KEY` is set → Gemini 2.5 Flash analyzes the YouTube URL via `Part(file_data=FileData(file_uri=url, mime_type="video/mp4"))` (transcript + visual elements + structure + title). Raw string URLs cause hallucinated content — must use FileData Part.
2. If Gemini fails or key not set → falls back to `youtube-transcript-api` (text-only transcript). Note: YouTube blocks cloud provider IPs — transcript fallback may fail on Railway.

**Note**: The main backend also has a `GeminiProvider` at `backend/app/platform/llm/gemini_provider.py` implementing the `ILLMProvider` protocol — that's for general LLM tasks, separate from the agent-service's video understanding.

---

## 6. Backend Proxy Layer

**Directory**: `backend/app/features/agents/user_agents/`

The backend acts as an API gateway with **async execution** (returns 202, runs agent in background):

1. **Auth** — `get_current_user` dependency verifies JWT
2. **File resolution** — `_resolve_file_sources()` fetches document chunks from PostgreSQL for `FILE` type sources (agent-service is stateless, no main DB access)
3. **Execution recording** — Creates `WorkflowExecution` record (`workflow_name="agent:{slug}"`, status=`pending`) for history/export/share compatibility
4. **Background task** — `_run_agent_background()` runs with isolated `AsyncSessionLocal` session (same pattern as `run_workflow_background`). Calls `RemoteAgentClient` → agent-service, updates execution to `completed` with `structured_data={sections, metadata}` or `failed` with error. Frontend polls `GET /workflows/executions/{id}` for results
5. **Why async** — Vercel rewrite proxy has ~30s timeout. Agent pipeline takes 30-120s (Gemini video + 3-4 OpenAI calls). Synchronous call caused 502 Bad Gateway

### RemoteAgentClient

Mirror of `RemoteRerankerClient` pattern:
- `httpx.AsyncClient` with persistent connection pooling (20 max, 5 keepalive)
- 300s timeout (matching agent-service gunicorn timeout)
- `AgentServiceError` exception with `status_code` + `detail`
- Lazy singleton via `_get_agent_client()` dependency

---

## 7. Database Schema

**Database**: `agent_db` on shared Railway PostgreSQL (alongside `railway` and `nango` databases)

### agent_runs
| Column | Type | Purpose |
|--------|------|---------|
| id | UUID | PK |
| user_id, org_id | String | Tenant isolation |
| agent_slug | String | "presentation" |
| prompt | Text | User's free-form instructions |
| options | JSONB | {audience, slide_count, style, focus} |
| status | String(20) | pending → running → completed/failed |
| sections | JSONB | Output sections [{type, title, data}] |
| run_metadata | JSONB | {sources_processed, slide_count, processing_time_ms} |
| prompt_embedding | Vector(384) | pgvector for semantic similarity |
| created_at, completed_at | Timestamp | Timing |

### user_sources
| Column | Type | Purpose |
|--------|------|---------|
| id | UUID | PK |
| user_id, org_id | String | Ownership |
| type | String | youtube_url, web_url, file, text |
| value | String | URL or text hash |
| label | String | Display name |
| last_used_at | Timestamp | "Recent sources" sort key |
| use_count | Integer | Usage frequency |

Unique constraint: `(user_id, type, value)` — deduplication per user.

### run_sources
Join table: `(run_id FK, source_id FK, position)` — preserves source order.

---

## 8. Frontend Integration

### Components
- **`agent-input-panel.tsx`** — Two-part layout: source picker (top) + options form (bottom) + results
- **`source-picker.tsx`** — Universal multi-source picker (reusable across all agents)
- **`SmartCardRenderer`** — Renders sections (same as NanoApps — no changes needed)

### State (Zustand)
```typescript
agentRunState: {
  phase: 'idle' | 'running' | 'done' | 'error'
  sections: OutputSection[]
  executionId: string
  metadata: Record<string, any>
  errorMsg: string
}
```

### Flow (async polling)
1. User selects agent from grid (NanoApps = Agents)
2. `startAgent(slug)` → view switches to `agent-input`
3. User adds sources, writes prompt, sets options
4. `runAgent(slug)` → `POST /api/v1/agents/{slug}/run` → returns 202 with `execution_id`
5. Frontend polls `GET /api/v1/workflows/executions/{execution_id}` with exponential backoff (`[1s, 1s, 2s, 2s, 3s, 5s]`, max 120 attempts ~8min)
6. On `status=completed`: extracts `sections` from `execution.structuredData` → stored in `agentRunState`
7. `SmartCardRenderer` renders sections inline below the form
8. Export/share via existing `WorkflowExecution` pipeline
9. **Backward compat**: if backend returns sections directly (old 200 response), uses them without polling

### API Client (`lib/agent-api.ts`)
```typescript
agentApi.list()           // GET /api/v1/agents/
agentApi.get(slug)        // GET /api/v1/agents/{slug}
agentApi.run(slug, ...)   // POST /api/v1/agents/{slug}/run
```

---

## 9. API Endpoints

### Agent Service (port 8000, internal)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | DB connectivity + registered agents |
| GET | `/agents/` | List all agents with metadata |
| GET | `/agents/{slug}` | Single agent metadata |
| POST | `/agents/{slug}/run` | Execute agent, persist run, return sections |
| GET | `/agents/runs/{run_id}` | Full run detail with sources |
| GET | `/agents/history` | Paginated user runs (`user_id`, `agent`, `limit`, `offset`) |
| GET | `/agents/history/similar` | Semantic similarity search (`user_id`, `prompt`, `agent`) |
| GET | `/agents/sources/recent` | Recently used sources (`user_id`, `limit`) |

### Backend Proxy (port 8001, public, auth required)

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/v1/agents/` | Proxy → agent-service |
| GET | `/api/v1/agents/{slug}` | Proxy → agent-service |
| POST | `/api/v1/agents/{slug}/run` | 202 Accepted — auth + resolve files + create execution + background task |

---

## 10. Configuration & Environment Variables

### Agent Service (`backend/agent_service/agent_service/config.py`)

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_API_KEY` | "" | GPT-4o-mini for slide generation, data map, expansion |
| `GEMINI_API_KEY` | "" | Gemini 2.5 Flash for video understanding |
| `GROQ_API_KEY` | "" | Groq (legacy, kept for fallback) |
| `OPENAI_MODEL` | "gpt-4o-mini" | Slide generation model |
| `GEMINI_MODEL` | "gemini-2.5-flash" | Gemini model for video analysis |
| `GROQ_MODEL` | "llama-3.3-70b-versatile" | Groq model (if used) |
| `SLIDE_GENERATION_MODE` | "single_call" | `single_call` (1 LLM call for all slides) or `per_slide` (N calls, batched) |
| `AGENT_DATABASE_URL` | local postgres | Async PG connection string |
| `EMBEDDING_MODEL` | "all-MiniLM-L6-v2" | Similarity embedding model |
| `MAX_SOURCES_PER_RUN` | 10 | Source limit per execution |
| `MAX_SLIDE_COUNT` | 30 | Maximum slides per presentation |
| `OPENAI_TIMEOUT` | 90.0 | OpenAI API timeout (seconds) |
| `GEMINI_TIMEOUT` | 120.0 | Gemini API timeout (seconds) |
| `URL_FETCH_TIMEOUT` | 15.0 | URL content extraction timeout |

### Backend Settings (`backend/app/platform/config/settings.py`)

| Variable | Purpose |
|----------|---------|
| `AGENT_SERVICE_URL` | Internal URL for agent-service (`http://agent-service.railway.internal:8000`) |
| `agent_service_timeout` | HTTP timeout for agent-service calls (default 300s) |

---

## 11. Deployment

### Railway Services

| Service | Image | Port | Key Env Vars |
|---------|-------|------|-------------|
| `agent-service` | `ghcr.io/kkharryai-tech/leepi-agent` | 8000 | `OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `AGENT_DATABASE_URL` |

- Railway service ID: `aa9d74fa-c6c2-4967-bd3b-8e99f99879c5`
- GitHub var: `RAILWAY_AGENT_SERVICE_ID`
- Internal DNS: `agent-service.railway.internal:8000`
- Health check: `GET /health` (300s timeout)

### Docker Compose (local dev)

```bash
docker compose up agent-service    # port 9000 → 8000
```

Requires `OPENAI_API_KEY`, `GEMINI_API_KEY` in `.env` or environment.

### CI/CD

- **Build**: `.github/workflows/build-and-push.yml` — `build-agent` job builds `leepi-agent` Docker image → GHCR
- **Deploy**: `.github/workflows/deploy-production.yml` — deploys via Railway GraphQL API
- **Staging**: `docker-compose.staging.yml` overrides image to `ghcr.io/kkharryai-tech/leepi-agent:${IMAGE_TAG}`

### Dockerfile Highlights

- CPU-only PyTorch (smaller image)
- `all-MiniLM-L6-v2` pre-downloaded at build time (~80MB baked in)
- Non-root `appuser` (UID 1000)
- `--preload` for CoW embedding model sharing across 2 gunicorn workers
- `--timeout 300` for slow Gemini video processing

---

## 12. Testing

### Unit Tests (161 tests, `backend/agent_service/tests/`)

```bash
cd backend/agent_service && python -m pytest tests/ -v
```

| File | Tests | Coverage |
|------|-------|----------|
| `test_app.py` | 16 | API endpoints, health, CRUD |
| `test_presentation.py` | 28 | Full pipeline with mocked OpenAI |
| `test_flashcard.py` | 14 | Flashcard agent pipeline |
| `test_quiz.py` | 14 | Quiz agent pipeline |
| `test_gemini.py` | 22 | Video understanding, URL parsing |
| `test_url_extractor.py` | 23 | SSRF protection, HTML parsing |
| `test_repository.py` | 12 | DB operations, upsert |
| `test_history.py` | 9 | Similarity matching, embedding |
| `test_schemas.py` | 23 | Pydantic validation |

### Backend Integration Tests (53 tests, `backend/app/features/agents/user_agents/tests/`)

```bash
cd backend && python -m pytest app/features/agents/user_agents/tests/ -v
```

| File | Tests | Coverage |
|------|-------|----------|
| `test_schemas.py` | 19 | Request/response validation |
| `test_remote_client.py` | 23 | HTTP client, error handling |
| `test_router.py` | 11 | File resolution, client dependency |

### E2E Test

```bash
# Full chain via backend (auth → backend → agent-service → Gemini + OpenAI)
python backend/scripts/test_agent_presentation.py --env prod

# Direct to agent-service (bypass backend, no auth)
python backend/scripts/test_agent_presentation.py --env local --direct
```

3 checks: auth, run_agent (≥3 sections, valid types, 180s timeout), validate_structure.

---

## 13. Lessons Learned (Bugs & Gotchas)

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| **Agent card unclickable** | `startAgent` crashed: `for (const field of agent.input_fields)` — `input_fields` was `undefined` from a cached failed API response | Added `?? []` guard: `agent.input_fields ?? []` |
| **Agents list 308 redirect loop** | `@router.get("/")` at prefix `/api/v1/agents` → FastAPI 307 redirect → Vercel proxy can't follow cross-origin redirect | Changed to `@router.get("")` to match without redirect |
| **Gemini 404 model retired** | `google-generativeai` SDK deprecated, `gemini-2.0-flash` model retired | Migrated to `google-genai` SDK (`genai.Client()`), model `gemini-2.5-flash` |
| **youtube-transcript-api blocked** | Railway cloud IPs blocked by YouTube for transcript API requests | Gemini is primary — processes YouTube URLs directly. Transcript API is fallback only |
| **Gemini quota exceeded** | Free tier API key with limit=0 | Must enable billing on Google AI Studio for production use |
| **502 Bad Gateway on Generate Presentation** | Vercel rewrite proxy has ~30s timeout. Agent pipeline takes 30-120s (Gemini video + 3-4 OpenAI calls). Synchronous `POST /agents/{slug}/run` blocked until completion | Converted to async: backend returns 202 immediately, runs agent in `BackgroundTasks` with isolated `AsyncSessionLocal`. Frontend polls `GET /workflows/executions/{id}` with exponential backoff. Same pattern as workflow execution (`run_workflow_background`) |
| **structured_data not in poll response** | `WorkflowExecutionResponse` schema missing `structured_data` field | Added `structured_data: Optional[dict]` to the Pydantic response model |

**General rules:**
- Always `?? []` when iterating API response arrays in frontend stores
- Test the full click-to-render path in the browser, not just API responses
- FastAPI route paths: use `""` not `"/"` when mounted under a prefix with Vercel proxy
- Check Railway logs (`railway logs --service agent-service`) for the real error, not just HTTP status codes
