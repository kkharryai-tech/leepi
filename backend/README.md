# Leepi.ai - Backend

FastAPI backend for the Leepi.ai multimodal RAG platform.

## Quick Start

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run development server
uvicorn app.main:app --reload --port 8000
```

## Architecture

The backend follows Domain-Driven Design with 7 bounded contexts:

```
app/
├── platform/       # Core infrastructure
│   ├── config/          # Pydantic settings (~140 configurable fields), feature flags
│   ├── database/        # SQLAlchemy async engine, BaseModel, TenantAware/SoftDelete mixins
│   ├── cache/           # Redis/in-memory cache abstraction
│   ├── queue/           # Celery task queue + Beat scheduler
│   ├── events/          # Domain event bus for cross-module communication
│   ├── llm/             # Multi-provider LLM abstraction (Groq, OpenAI)
│   ├── vector/          # Vector store abstraction (Qdrant)
│   ├── storage/         # File storage (Cloudflare R2)
│   ├── export/          # PDF/CSV/Excel/PPTX exports
│   ├── maintenance/     # Nightly purge, retention, VACUUM tasks
│   ├── processing/      # Document processing utilities
│   ├── visual/          # ColPali visual retrieval (Modal GPU)
│   ├── web_search/      # Web search integration
│   ├── images/          # Image processing
│   ├── observability/   # Langfuse tracing
│   ├── logging/         # Structlog configuration
│   ├── health/          # Health check endpoints
│   ├── exceptions/      # Exception hierarchy
│   └── utils/           # Pagination, filtering, responses
│
├── identity/       # User management
│   ├── auth/            # JWT httpOnly cookies, OAuth (Google), magic links, rate limiting
│   ├── users/           # User profiles, preferences
│   ├── tenants/         # Organization management
│   └── billing/         # Stripe subscriptions, tier quotas, usage tracking
│
├── security/       # Protection
│   ├── audit/           # Audit logging
│   └── permissions/     # RBAC (Owner > Admin > Member > Viewer)
│
├── business/       # RAG pipeline
│   ├── documents/       # Upload, extraction, chunking, classification, enrichment
│   ├── search/          # Hybrid search (Qdrant + PostgreSQL FTS)
│   ├── rag/             # RAG engine, strategies, reranking, query routing, semantic cache
│   └── chat/            # WebSocket streaming, conversation memory, sessions
│
├── observability/  # Monitoring
│   ├── analytics/       # Usage tracking, cost estimation
│   ├── evaluation/      # RAGAS benchmarks, quality metrics
│   └── logging/         # Log records, structured logging
│
├── features/       # Advanced features
│   ├── agents/          # AI agent framework
│   ├── intelligence/    # NER, classification, summarization, contract analysis, form extraction
│   ├── knowledge_graph/ # Neo4j + PostgreSQL dual-store KG, entity resolution
│   ├── research/        # Research agent sessions
│   ├── templates/       # Workflow templates (10 curated)
│   ├── tools/           # Quick tools (PDF/Image/Audio to text)
│   ├── diff/            # Document comparison (text + semantic diff)
│   ├── timeline/        # Document audit timeline
│   └── sharing/         # Token-based session/document sharing
│
└── integrations/   # External connections
    ├── connectors/      # Nango OAuth (Google Drive, Notion, Slack)
    └── notifications/   # Email/webhook notifications
```

## RAG Pipeline

```
Query → PromptInjectionCheck → SpellCorrect → Rewriter
  → Router (regex+POS→LLM) → Strategy (simple/multi_hop/iterative/sub_question)
  → Retriever (Qdrant + PostgreSQL FTS) → Jina v2 Rerank + Smart K Cutoff
  → ContextBuilder (8K tokens) → Synthesizer (Groq 70B)
  → CitationExtractor → Guardrails → Response
```

See [RAG.md](../RAG.md) for full pipeline documentation.

## ML Models

| Model | Purpose | Location |
|-------|---------|----------|
| NER 6-model domain chain | Entity extraction (~55 types, ~150MB) | celery-worker |
| FastFit classifier | Document classification (82.2% F1, ~16ms) | celery-worker |
| YAKE hybrid keywords | NER + noun chunks + statistical (~5ms) | celery-worker |
| Jina v2 cross-encoder | Reranking (`jinaai/jina-reranker-v2-base-multilingual`) | reranker-worker |
| spaCy `en_core_web_sm` | Query router POS tagging (~13MB, ~1-3ms) | API worker |
| DocLing + Tesseract | PDF extraction (500MB cached singleton) | API worker |

ML models hosted on HuggingFace (`kkharry/leepi-models`). Railway has no Git LFS — models downloaded at build/runtime.

## Worker Services

### celery-worker
Prefork pool + Beat scheduler. Runs NER, FastFit classification, YAKE keywords, KG enrichment, nightly maintenance.
- Separate `requirements.worker.txt` and `Dockerfile.worker`
- Separate env vars (QDRANT_API_KEY, NEO4J_*, OPENAI_API_KEY, etc.)
- Uses `asyncpg.connect()` per task (not SQLAlchemy async)

### reranker-worker
Dedicated cross-encoder reranking microservice.
- `reranker_service/Dockerfile` — Gunicorn x2 UvicornWorkers with `--preload` (CoW model sharing)
- ~600MB total, `einops` + `trust_remote_code=True` required
- Thread-tuned: `OMP_NUM_THREADS=4`, `CROSS_ENCODER_MAX_LENGTH=512`

## PDF Extraction (5-Tier)

1. **DocLing + Tesseract** — Primary, advanced layout analysis + OCR (feature-flagged)
2. **PyMuPDF** — Fast basic text extraction
3. **pdfplumber** — Good table extraction
4. **LlamaParse** — Paid, 95% accuracy, OCR mode
5. **VisionOCR** — GPT-4o vision fallback for scanned/complex documents

## Database

### Migrations

```bash
cd backend
alembic revision --autogenerate -m "description"
alembic upgrade head
alembic downgrade -1
```

### Models

All business models inherit from `BaseModel` with mixins:
- **TimestampMixin**: `created_at`, `updated_at`
- **SoftDeleteMixin**: `is_deleted`, `deleted_at`
- **TenantAwareMixin**: `org_id`, `created_by_id`

## Configuration

Environment variables (`.env`):

```env
# Database
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/leepi

# JWT
SECRET_KEY=your-secret-key
ACCESS_TOKEN_EXPIRE_MINUTES=30

# LLM
GROQ_API_KEY=your-groq-key
OPENAI_API_KEY=your-openai-key

# Vector Store
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=

# Cache
REDIS_URL=redis://localhost:6379

# Storage
R2_ACCESS_KEY_ID=
R2_SECRET_ACCESS_KEY=
R2_BUCKET_NAME=

# Graph (optional)
NEO4J_URI=
NEO4J_USER=
NEO4J_PASSWORD=
```

See `app/platform/config/settings.py` for all ~140 configurable settings.

## Testing

```bash
pytest                                    # Run all tests
pytest --cov=app --cov-report=html        # With coverage
pytest app/identity/auth/tests/ -v        # Specific module
pytest -k "test_upload" -v                # Pattern match
```

## Docker

```bash
docker compose up --build                 # Core services (Postgres, Qdrant, Redis, MinIO, Backend, Celery)
docker compose --profile visual up        # + ColPali visual embedding
docker compose --profile nango up         # + Nango OAuth
docker compose down -v                    # Stop and clean up
```

## API Documentation

When running, API docs available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## License

Proprietary - Leepi.ai
