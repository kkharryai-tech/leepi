# Leepi.ai

**Multimodal RAG SaaS platform — think "Perplexity meets Notion AI, but for your own documents, audio, and video."**

**Upload anything** — PDFs, Word docs, spreadsheets, images, audio files, video files, URLs, YouTube links. Leepi processes them all:
- Documents get chunked, enriched with NER entities, and embedded
- Images get captioned by GPT-4o vision
- Audio gets transcribed by Whisper
- Video gets audio extracted (ffmpeg) + transcribed + keyframes captioned
- Everything becomes searchable via hybrid RAG (Qdrant vectors + PostgreSQL FTS)

**Chat with your knowledge base** — WebSocket-streamed answers with inline citations, confidence-aware rendering, conversation memory, and 4 auto-selected retrieval strategies (simple, multi-hop, iterative, sub-question). Jina v2 cross-encoder reranking. Semantic cache.

**Automated workflows** — 10 curated workflow templates (healthcare, finance, education, research), natural language generation ("analyze patient records for medication interactions" → full workflow), and quick tools (PDF/Image/Audio to text). LangGraph engine with checkpointing and HITL approval gates.

**Intelligence tools** — Contract analysis, document comparison, summarization, entity extraction, form field extraction, classification (5-tier chain with FastFit ML, 82.2% F1).

**Enterprise-grade** — Multi-tenant isolation, 4 subscription tiers (Free → Business), JWT httpOnly auth, RBAC, SSRF protection, prompt injection detection, Knowledge Graph (PostgreSQL + Neo4j), ~140 configurable RAG settings.

**Stack**: FastAPI + Next.js 15 + PostgreSQL + Qdrant + Groq LLMs + OpenAI embeddings/vision/whisper + Redis + Cloudflare R2 + LangGraph + Neo4j.

**Test coverage**: 481 backend test files, 103 frontend test files, 29 specialized E2E test agents.

> **About this repository:** a source snapshot of Leepi.ai, published to show its architecture and engineering. Production secrets, deploy scripts and internal tooling are excluded, so running it requires your own API keys and services. All rights reserved; the code is not licensed for reuse.

**Live at [leepi.ai](https://leepi.ai)**

---

## Features

### Document Intelligence
- **Multi-format extraction** — PDF (5-tier fallback: DocLing+Tesseract → PyMuPDF → pdfplumber → LlamaParse → VisionOCR), DOCX/PPTX/XLSX (complexity-based smart routing)
- **Multimodal processing** — Images captioned via GPT-4o vision, audio transcribed via OpenAI Whisper, video processed with ffmpeg + Whisper + GPT-4o keyframe captioning. All content embedded and searchable via RAG
- **6-model NER domain chain** — `en_core_web_sm` + 5 domain-specific models (medical, financial, legal, scitech, culture), parallel via ThreadPoolExecutor, ~55 entity types, ~150MB
- **Auto-classification** — 5-tier chain: DB cache → NER enrichment → FastFit ML (~16ms, 82.2% F1) → keyword → LLM fallback, covering 15 categories
- **YAKE keyword extraction** — Hybrid NER + noun chunks + statistical keywords (~5ms), part of enrichment pipeline
- **Medical specialization** — 1,830 curated domain terms, SNOMED CT (~350K concepts), RxNorm (~50K drugs), LOINC (~2K lab codes)

### RAG Pipeline
- **4 retrieval strategies** — Simple, Multi-hop, Iterative, Sub-question — auto-selected by query router (spaCy POS + regex + LLM fallback)
- **Hybrid search** — Qdrant vector search + PostgreSQL full-text search with Jina v2 cross-encoder reranking (dedicated reranker-worker service)
- **Smart K cutoff** — Adaptive reranker z-score gap detection + score floor 0.3, prevents low-quality chunks from reaching the synthesizer
- **Query intelligence** — Spell correction (~10ms), LLM query rewriting, HyDE for complex queries
- **Semantic cache** — Org-isolated, 0.95 similarity threshold, exact-match fast path, O(1) eviction
- **Knowledge Graph** — Dual-store (PostgreSQL + Neo4j), 14 entity types, 3-tier entity resolution, circuit breaker pattern
- **~140 configurable settings** — Retrieval, context building, guardrails, caching, routing, rewriting, strategies, synthesizer

### Chat & Conversation
- **WebSocket streaming** — Token-by-token responses (~1s first token), exponential backoff reconnection
- **Conversation memory** — Sliding window buffer (10 msgs) with LLM query rewriter for follow-ups
- **Confidence-aware UI** — 3-tier rendering: no-results banner, subtle low-confidence footer + suggestions, normal bubble
- **Inline attachments** — Perplexity-style "+" menu for file upload (documents, images, audio, video), URL/YouTube ingestion, source library
- **Auto-report generation** — Multi-query PDF reports from chat sessions
- **Citation system** — Wikipedia-style superscript numbers with hover tooltips (source title, snippet, page)

### Workflow Builder
- **RunPanel UX** — Card click → source selector → generate-and-run → structured results with SmartCardRenderer
- **Natural language generation** — Describe a workflow in plain English → LLM generates the full definition → executes automatically
- **Structured output** — 15 section types including tables, charts (bar/pie/line via recharts), metrics, timelines, quizzes, flashcards
- **LangGraph engine** — StateGraph execution, PostgreSQL checkpointing, resume from checkpoint, HITL approval gates
- **Tri-source registry** — Python workflows (primary) + Custom DB workflows (user-created) + JSON workflows (25 legacy)
- **10 curated templates** — Patient Summary, Invoice Processor, Study Guide, Presentation Generator, Executive Brief, Comparison Analysis, Study Materials, Flashcard Generator, Quiz Generator, Budget Planner

### Intelligence Tools
- Contract Analysis
- Document Comparison (text + semantic diff)
- Document Summarization
- Entity Extraction (multi-model NER)
- Form Field Extraction
- Document Classification

### Security
- **Auth** — JWT httpOnly cookies, magic links, OAuth (Google), auto-refresh
- **Multi-tenancy** — Organization-level isolation on all business data
- **RBAC** — Role hierarchy: Owner > Admin > Member > Viewer
- **Hardened** — Parameterized queries, SSRF protection, prompt injection detection, rate limiting, CORS restriction, audit logging

---

## Tech Stack

### Backend

| Layer | Technology |
|-------|------------|
| API | FastAPI, Pydantic, SQLAlchemy 2.0 (async) |
| Database | PostgreSQL (Railway), Alembic migrations |
| Vector Store | Qdrant Cloud |
| LLM | Groq (llama-3.3-70b-versatile + llama-3.1-8b-instant) |
| Embeddings | OpenAI text-embedding-3-large (1536d) |
| Cache | Redis (Upstash) |
| Storage | Cloudflare R2 |
| Tracing | Langfuse |
| PDF/Office | DocLing+Tesseract → PyMuPDF → pdfplumber → LlamaParse → VisionOCR (5-tier) |
| Vision | OpenAI GPT-4o (image captioning for RAG) |
| Audio/Video | OpenAI Whisper (transcription) + ffmpeg (extraction) |
| Classification | FastFit (~16ms, 82.2% F1 on real docs) |
| Keywords | YAKE hybrid (NER + noun chunks + statistical, ~5ms) |
| NER | 6-model domain chain v5.0 (`en_core_web_sm` + 5 domain models, ~55 entity types, ~150MB) |
| Reranker | Jina v2 cross-encoder (`jinaai/jina-reranker-v2-base-multilingual`, dedicated reranker-worker service) |
| Graph DB | Neo4j Aura Pro (optional) |
| Spell Check | pyspellchecker (120K dictionary + medical terms) |
| Workflow Engine | LangGraph StateGraph |

### Frontend

| Layer | Technology |
|-------|------------|
| Framework | Next.js 15 |
| UI | React 19, TypeScript, Tailwind CSS v4 |
| State | TanStack Query v5 (server) + Zustand v5 (client-only) |
| Charts | Recharts |
| Workflow UI | RunPanel + SmartCardRenderer (15 section types) |
| Forms | React Hook Form + Zod |
| UI Primitives | Radix UI |
| Animations | Framer Motion |
| Fonts | Inter + Patrick Hand (Google Fonts) |
| Analytics | PostHog + GA4 (dual-send, env-var gated) |
| Tests | Vitest + Playwright |

### Infrastructure

| Service | Provider |
|---------|----------|
| Backend hosting | Railway |
| Frontend hosting | Vercel |
| CI/CD | GitHub Actions (4 workflows: quality gate → build → staging → deploy) |
| Container registry | GitHub Container Registry (GHCR) |
| Database | PostgreSQL (Railway) |
| Vector database | Qdrant Cloud |
| Cache | Redis (Upstash) |
| Object storage | Cloudflare R2 |
| Graph database | Neo4j Aura Pro |
| Observability | Langfuse |
| OAuth | Nango (Google Drive, Notion, Slack connectors) |

### Railway Architecture (6 Services)

| Service | Role |
|---------|------|
| `llm` | Backend API (FastAPI + Gunicorn) |
| `celery-worker` | Enrichment, classification, maintenance (NER + FastFit + YAKE + KG) |
| `reranker-worker` | Dedicated Jina v2 cross-encoder reranking |
| `Postgres` | Shared DB (`railway` + `nango` databases) |
| `Redis` | DB 0 Nango, DB 1 Celery broker, DB 2 results |
| `nango-server` | OAuth infrastructure |

---

## Architecture

7 bounded contexts following Domain-Driven Design:

```
1. PLATFORM CORE     │ Config, DB, Cache, Queue, Events, LLM, Vector, Storage
2. IDENTITY          │ Auth, Users, Tenants, Billing (Stripe)
3. SECURITY          │ Rate Limit, Prompt Guard, RBAC, Audit
4. BUSINESS CORE     │ Documents, Search, RAG, Chat
5. OBSERVABILITY     │ Analytics, Evaluation, Feedback, Langfuse
6. FEATURES          │ Intelligence, Templates, Diff, Timeline, Research, Knowledge Graph, Agents, Tools, Sharing
7. INTEGRATIONS      │ Notifications, Connectors (Nango OAuth: Google Drive, Notion, Slack)
```

Every module follows a consistent structure:
```
module/
├── router.py        # FastAPI endpoints
├── service.py       # Business logic (Protocol interface)
├── models.py        # SQLAlchemy models (TenantAwareModel)
├── schemas.py       # Pydantic request/response
├── repository.py    # Data access layer
├── events.py        # Domain events
└── tests/           # 100% coverage required
```

### RAG Pipeline Flow

```
Query → PromptInjectionCheck → SpellCorrect → Rewriter
  → Router (regex+POS→LLM) → Strategy (simple/multi_hop/iterative/sub_question)
  → Retriever (Qdrant + PostgreSQL FTS) → Jina v2 Rerank + Smart K Cutoff
  → ContextBuilder (8K tokens) → Synthesizer (Groq 70B)
  → CitationExtractor → Guardrails → Response
```

---

## Subscription Tiers

| | Free | Starter | Pro | Business |
|---|---|---|---|---|
| Tokens/month | 100K | 1M | 10M | 100M |
| Documents | 10 | Unlimited | Unlimited | Unlimited |
| Storage | 100 MB | Unlimited | Unlimited | Unlimited |
| Queries/day | 15 | 500 | 5,000 | 50,000 |
| Workflows/month | 3 | 50 | 500 | Unlimited |
| Concurrency | 1 | 2 | 5 | 10 |
| Vision captioning | — | 10 images/doc | 50 images/doc | 200 images/doc |
| Audio transcription | — | 30 min | 120 min | 480 min |
| Video processing | — | — | 30 min, 10 keyframes | 120 min, 40 keyframes |

---

## Testing

481 backend test files, 103 frontend test files (Vitest + Playwright).

29 specialized E2E test agents covering chat, research, intelligence, knowledge graph, custom workflows, NL generation, output quality, medical NER, multimodal pipeline, and synthetic golden-result verification.

```bash
# Main verification suite
python3 backend/scripts/testing_agent.py --env local

# Frontend
cd frontend && npm test
```

---

## Development

### Prerequisites
- Python 3.11+
- Node.js 18+
- PostgreSQL, Redis, Qdrant (or Docker Compose)

### Backend
```bash
cd backend
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8001
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Docker (Local Development)
```bash
docker compose up --build
# Backend: http://localhost:8001
# Frontend: http://localhost:3000
```

### Docker (Staging — GHCR Images)
```bash
# Pull pre-built images from GitHub Container Registry
export IMAGE_TAG=<git-sha>  # from a successful build-and-push workflow
make staging-up              # pulls + starts all services

# Run pipeline verification
make staging-test

# Tear down
make staging-down
```

---

## CI/CD Pipeline

Google-style fully automated pipeline — staging (local Docker) → production (Railway). No manual approval gates.

```
PR → Quality Gate (lint + tests, ~90s)
   → merge to main
   ��� Build 3 Docker images → GHCR (parallel, ~10min)
   → Staging Test (docker-compose with GHCR images + smoke tests)
   → Auto-Deploy to Railway
   → Post-Deploy Verification (healthcheck + pipeline verify)
```

| Workflow | File | Trigger |
|----------|------|---------|
| PR Quality Gate | `.github/workflows/pr-quality-gate.yml` | Pull request to `main` |
| Build and Push | `.github/workflows/build-and-push.yml` | Push to `main` |
| Staging Test | `.github/workflows/staging-test.yml` | After build completes |
| Deploy to Production | `.github/workflows/deploy-production.yml` | After staging passes |

**Key principle**: Immutable artifacts — the exact Docker image tested in staging is what deploys to production.

**Makefile targets**: `make lint`, `make test`, `make test-frontend`, `make staging-up`, `make staging-test`, `make staging-down`, `make dev-up`, `make dev-down`

---

## Documentation

| File | Contents |
|------|----------|
| [CLAUDE.md](./CLAUDE.md) | Development rules, architecture, tech stack |
| [FRONTEND.md](./FRONTEND.md) | Frontend onboarding, FE-BE wiring, component guide |
| [RAG.md](./RAG.md) | RAG pipeline internals, strategies, retrieval, reranking |
| [PROJECT_STATUS.md](./PROJECT_STATUS.md) | Implementation status, API endpoints, tier config |
| `git log` | Full commit history |
| [ENHANCEMENTS.md](./ENHANCEMENTS.md) | Planned and in-progress improvements |
| [testing_agent.md](./testing_agent.md) | Test suite documentation |
