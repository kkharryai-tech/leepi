# Leepi.ai — RAG System Architecture

> **Complete technical reference** for the Retrieval-Augmented Generation system, Knowledge Graph, Agent Orchestrator, Chat API, and Research API.

**Last Updated**: April 7, 2026 (Meta-query routing: QueryOrchestrator centralises pre-RAG logic; QueryRouter extended with META complexity type; MetaQueryHandler answers collection queries from PostgreSQL — 0%→83% accuracy, 30x faster)
**Production**: `https://api.example.com`
**Frontend**: `https://leepi.ai`
**Local Docker**: `http://localhost:8001`

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [RAG Pipeline Architecture](#2-rag-pipeline-architecture)
3. [Query Routing & Optimization](#3-query-routing--optimization)
4. [RAG Strategies](#4-rag-strategies)
5. [Search Engines](#5-search-engines)
6. [Reranking](#6-reranking)
7. [Context Building & Synthesis](#7-context-building--synthesis)
8. [Citations & Guardrails](#8-citations--guardrails)
9. [Semantic Cache](#9-semantic-cache)
10. [Conversation Memory](#10-conversation-memory)
11. [Knowledge Graph](#11-knowledge-graph)
12. [Agent Orchestrator](#12-agent-orchestrator)
13. [Chat API](#13-chat-api)
14. [Research API](#14-research-api)
15. [Document Processing Pipeline](#15-document-processing-pipeline)
16. [Authentication & Security](#16-authentication--security)
17. [Environment Variables](#17-environment-variables)
18. [Dependencies](#18-dependencies)
19. [Deployment](#19-deployment)
20. [Testing](#20-testing)

---

## 1. System Overview

Leepi.ai is a RAG SaaS platform with 4 consumer-facing AI systems built on a shared retrieval pipeline:

```
┌──────────────────────────────────────────────────────────────────┐
│                         User Interfaces                          │
│  Chat API (/chat)  │  Research API (/research)  │  Workflows API │
└────────┬───────────┴──────────┬─────────────────┴───────┬────────┘
         │                      │                         │
         ▼                      ▼                         ▼
┌──────────────────────────────────────────────────────────────────┐
│                     RAG Pipeline (shared)                         │
│  Router → Strategy → Retriever → Reranker → Context → Synthesizer│
└────────┬───────────┬──────────┬─────────────────────────────────┘
         │           │          │
    ┌────▼────┐ ┌────▼────┐ ┌──▼──────────┐
    │ Qdrant  │ │ PG FTS  │ │ Knowledge   │
    │ (vector)│ │ (BM25)  │ │ Graph       │
    └─────────┘ └─────────┘ │ (Neo4j+PG)  │
                            └─────────────┘
```

**Tech Stack**:

| Component | Technology | Details |
|-----------|-----------|---------|
| LLM (Synthesis) | Groq `llama-3.3-70b-versatile` | All RAG strategies (unified Mar 12) |
| LLM (Utility) | Groq `llama-3.1-8b-instant` | Rewriting, expansion, HyDE, grounding |
| Embeddings | OpenAI `text-embedding-3-large` | 1536 dimensions via Matryoshka shortening (upgraded from 3-small Mar 20, +5-8% nDCG). Centralized in `settings.openai_embedding_model` + `openai_embedding_dimensions` |
| Vector Store | Qdrant Cloud | `documents` (user data, tenant-scoped, 1536-dim) + `documents_visual` (ColPali patch vectors, 128-dim COSINE) + `ref_global` (reference packs, global). Circuit breaker protected (3 failures → 30s open → half-open probe). **All 10 operations** have tenacity retry (Mar 5 R2 fix) |
| Visual Retrieval | ColPali `vidore/colqwen2-v1.0` | **All-Modal architecture** (Mar 3): ALL visual embedding (page + query) on Modal serverless T4 GPU (`leepi-visual` app, `ColPaliService` class, ~830ms/page warm, ~48s cold start). Railway `visual-service` deleted. 128-dim patch vectors, Qdrant native MaxSim scoring. Feature-flagged: `ENABLE_VISUAL_RETRIEVAL` |
| Full-Text Search | PostgreSQL GIN index | `idx_chunks_fts` on `document_chunks` |
| Reranker (primary) | Cross-Encoder `jinaai/jina-reranker-v2-base-multilingual` | **Dedicated `reranker-worker` Railway service** (HTTP microservice, model loaded once, `trust_remote_code=True`, requires `einops`). `RemoteRerankerClient` via httpx. **Smart K adaptive cutoff** (z-score gap + score floor). 3x faster than previous BGE v2-m3 |
| Reranker (fallback) | Cohere `rerank-english-v3.0` | API-based, async via `run_in_executor`, 6 retries |
| Graph DB | Neo4j Aura Pro | Optional, circuit-breaker protected |
| Cache | Redis (Railway) | Quota, rate limiting, session data |
| Semantic Cache | In-memory (numpy) | org_id-isolated, 0.95 cosine similarity, 24h TTL, O(1) eviction, exact-match fast path |
| PDF Extraction | DocLing+Tesseract OCR → PyMuPDF → pdfplumber → LlamaParse → VisionOCR | 5-tier fallback. DocLing primary with Tesseract OCR for scanned PDFs. VisionOCR (GPT-4o) paid fallback, tier-gated. **Pdfplumber table fallback** (Mar 2): when DocLing detects 0 tables, pdfplumber with `vertical_strategy="text"` detects borderless tables from text alignment. Feature-flagged: `DOCLING_PDFPLUMBER_TABLE_FALLBACK` |
| Office Extraction | DocLing (all modern Office) → legacy fallback | DocLing primary for DOCX/XLSX/PPTX, no ComplexityScanner gate. Falls back to python-docx/openpyxl/python-pptx on failure |
| Vision Captioning | OpenAI GPT-4o (`VisionCaptionService`) | Image descriptions for RAG. Feature-flagged: `ENABLE_VISION_CAPTIONING`. **Auto-converts** unsupported image formats (JBIG2, CCITT, JPEG2000) to PNG via Pillow before GPT-4o API call |
| Audio Transcription | OpenAI Whisper API (`WhisperTranscriptionService`) | .mp3/.wav/.m4a/.ogg/.flac. Feature-flagged: `ENABLE_AUDIO_TRANSCRIPTION` |
| Video Processing | ffmpeg + Whisper + GPT-4o (`VideoProcessor`) | Audio extraction + keyframe captioning. Feature-flagged: `ENABLE_VIDEO_PROCESSING` |
| NER | 6-model domain chain (spaCy) | `en_core_web_sm` (18 core) + 5 domain models (medical/financial/legal/scitech/culture). Parallel via ThreadPoolExecutor. Config: `NER_MODELS=en_core_web_sm,...`. See [GitHub Wiki: NER Benchmark](../../wiki/NER-Benchmark) |
| Keywords | YAKE Hybrid (NER + noun chunks + YAKE_Smart) | ~5ms, pure Python, zero ML models. See [GitHub Wiki: Keyword Benchmark](../../wiki/Keyword-Benchmark) |
| Workflow Engine | LangGraph StateGraph | Feature-flagged, YAML → StateGraph compiler |
| Reports | WeasyPrint + Jinja2 | HTML → PDF |
| Tracing | Langfuse | 14 files instrumented |

---

## 2. RAG Pipeline Architecture

### Complete Request Flow

```
User Query
    │
    ├─0─▶ Prompt Injection Check (~0ms, regex-based)
    │     └─ Blocks HIGH+ threat level: instruction overrides, role manipulation, prompt extraction, jailbreaks
    │
    ├─0a─▶ Query Spell Corrector (~10ms, feature-flagged)
    │      └─ Fixes typos: "connexion" → "connection", "taht" → "that"
    │
    ├─0b─▶ Query Rewriter (always-run, ~100ms)
    │      └─ Fixes typos + resolves pronouns: "tell me more" → "explain RAG pipeline retrieval"
    │
    ├─1─▶ Semantic Cache Check (~1ms)
    │     ├─ Exact-match fast path (dict lookup, no embedding needed)
    │     └─ Hit? → Return cached response (skip everything below)
    │
    ├─3─▶ Query Router (spaCy POS → regex → LLM fallback, ~1-200ms)
    │     ├─ Classify: simple | complex | comparison | vague
    │     ├─ Select strategy: simple | multi_hop | sub_question
    │     └─ Set flags: enable_hyde, enable_expansion
    │
    ├─4─▶ Query Optimizer (conditional)
    │     ├─ HyDE generation (if enable_hyde=True, +200ms)
    │     ├─ Query expansion (if enable_expansion=True, +150ms)
    │     └─ HyDE + expansion run in parallel via asyncio.gather when both enabled
    │
    ├─5─▶ Strategy Execution (varies by strategy)
    │     │
    │     ├─▶ Retriever
    │     │   ├─ Hybrid Search (parallel via asyncio.gather)
    │     │   │   ├─ Semantic: Qdrant cosine similarity
    │     │   │   ├─ BM25: PostgreSQL full-text search (GIN index)
    │     │   │   └─ Visual: ColPali MaxSim (if enabled, PDF docs)
    │     │   ├─ N-way RRF Fusion (semantic=0.42, bm25=0.28, visual=0.30)
    │     │   ├─ Graph Expansion (if enable_graph_rag=True, parallel)
    │     │   └─ Rerank (remote reranker-worker service, Cross-Encoder via HTTP)
    │     │   └─ Smart K adaptive cutoff (z-score gap + score floor)
    │     │
    │     ├─▶ Context Builder
    │     │   ├─ Token counting (tiktoken cl100k_base)
    │     │   ├─ Diversity filtering (0.8 threshold)
    │     │   └─ Truncation to max_tokens (8000 default)
    │     │
    │     └─▶ Synthesizer
    │         ├─ 70B for all strategies (unified Mar 12)
    │         └─ Chat history injection for multi-turn
    │
    ├─6─▶ Citation Extraction
    │     └─ Parse [1], [2] markers → map to source chunks
    │
    ├─7─▶ Guardrails
    │     ├─ Hallucination check (citation coverage + LLM verification)
    │     ├─ Relevance check (keyword overlap)
    │     └─ Toxicity check
    │
    ├─8─▶ Cache Storage (semantic cache)
    │
    └─9─▶ Response (1500-5000ms depending on strategy)
```

### File Layout

```
backend/app/business/rag/
├── service.py              # RAGService — main orchestrator
├── dependencies.py         # DI wiring (singletons + request-scoped)
├── repository.py           # RAGQuery persistence
├── models.py               # RAGQuery, PromptTemplate, RAGConfig, RAGCache
├── schemas.py              # Request/response Pydantic models
├── router.py               # /api/v1/rag endpoints
├── cache/
│   └── semantic_cache.py   # SemanticCache (numpy vectorized, LRU+TTL)
├── optimization/
│   ├── query_router.py           # QueryRouter (spaCy POS → regex → LLM fallback)
│   ├── query_optimizer.py        # QueryOptimizer (HyDE + expansion)
│   ├── query_rewriter.py         # QueryRewriter (always-run, typo + pronoun fix)
│   └── query_spell_corrector.py  # QuerySpellCorrector (pyspellchecker, ~10ms)
├── retrieval/
│   └── retriever.py        # Retriever (hybrid search + graph expansion)
├── pipeline/
│   ├── context_builder.py  # ContextBuilder + AdaptiveContextBuilder
│   ├── synthesizer.py      # Synthesizer (LLM response generation)
│   └── citation_extractor.py  # CitationExtractor + EnhancedCitationExtractor
├── guardrails/
│   ├── base.py             # IGuardrail protocol, GuardrailAction enum
│   ├── hallucination.py    # HallucinationGuardrail
│   ├── relevance.py        # RelevanceGuardrail
│   ├── toxicity.py         # ToxicityGuardrail
│   └── chain.py            # GuardrailChain (sequential execution)
├── strategies/
│   ├── simple.py           # SimpleRAGStrategy
│   ├── multi_hop.py        # MultiHopStrategy
│   ├── iterative.py        # IterativeRAGStrategy
│   └── sub_question.py     # SubQuestionStrategy
└── tests/                  # 317 tests
```

### RAG Service (Orchestrator)

**File**: `backend/app/business/rag/service.py`
**Class**: `RAGService`

**Constructor** (wired via `dependencies.py`):
```python
RAGService(
    db: AsyncSession,
    search_service: ISearchService,
    llm_provider: ILLMProvider,           # 70B (all strategies, unified Mar 12)
    fast_llm_provider: ILLMProvider,      # 8B (rewriting, expansion, HyDE only)
    embedding_provider: ILLMProvider,     # OpenAI embeddings
    semantic_cache: SemanticCache,        # Singleton
    query_router: QueryRouter,
    query_rewriter: QueryRewriter,
    enable_semantic_cache: bool = True,
    semantic_cache_threshold: float = 0.95,
)
```

**Key Methods**:
- `query(request, org_id, user_id) -> RAGResponse` — Full pipeline execution
- `query_stream(request, org_id, user_id) -> AsyncIterator[RAGStreamChunk]` — Streaming version

### DI Wiring

**File**: `backend/app/business/rag/dependencies.py`

**Singletons** (shared across all requests):
- `get_semantic_cache()` → `SemanticCache` (0.95 threshold, 1000 entries, 24h TTL)
- `get_session_history_buffer()` → `SessionHistoryBuffer` (10 msgs, 500 sessions, 30 min TTL)

**Request-scoped**:
- `get_rag_service()` → Fully wired `RAGService`
- `get_retriever()` → `Retriever` with optional graph expansion
- `get_initialized_strategy_factory()` → All 4 strategies registered
- `get_query_router()` → `QueryRouter` (spaCy POS → regex → LLM fallback)
- `get_query_optimizer()` → `QueryOptimizer` (HyDE + expansion)
- `get_query_rewriter()` → `QueryRewriter` (always-run typo + pronoun fix)
- `get_query_spell_corrector()` → `QuerySpellCorrector` (feature-flagged, pyspellchecker)

### RAG API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/rag/query` | Execute RAG query |
| POST | `/api/v1/rag/query/stream` | Stream RAG response (SSE) |
| GET | `/api/v1/rag/queries` | List query history |
| GET | `/api/v1/rag/queries/{id}` | Get query details |
| GET | `/api/v1/rag/templates` | List prompt templates |
| POST | `/api/v1/rag/templates` | Create prompt template |
| GET | `/api/v1/rag/config` | Get RAG configuration |
| PATCH | `/api/v1/rag/config` | Update RAG configuration |
| GET | `/api/v1/rag/stats` | Get RAG statistics |

---

## 3. Query Routing & Optimization

### Query Router

**File**: `backend/app/business/rag/optimization/query_router.py`
**Class**: `QueryRouter`

2-tier hybrid classification: **spaCy POS + structural regex** (~1-3ms) → **LLM fallback** (~200ms, only for low-confidence queries)

**spaCy Model**: `en_core_web_sm` (~13MB). POS tags detect comparative/superlative adjectives (JJR/RBR/JJS/RBS) for comparison queries. Structural regex catches explicit keywords ("vs", "compare", "pros and cons"). Combined approach: **90% comparison detection** on 576-sample Wiki-NFQA benchmark (vs 88% for previous 420MB mpnet+LogReg ML model, 15% for rules-only). Singleton with `threading.Lock` + 300s idle TTL. Shared via CoW with gunicorn `--preload`.

| Complexity | Example | Strategy | HyDE | Expansion |
|-----------|---------|----------|------|-----------|
| **simple** | "What is RAG?" | `simple` | No | No |
| **comparison** | "Is Python faster than Java?" | `sub_question` | No | No |
| **complex** | "How does HyDE improve retrieval?" | `multi_hop` | Yes | Yes |
| **vague** | "tell me about it" | `multi_hop` | Yes | Yes |
| **meta** | "how many docs do I have?" | `simple` | No | No |

**META fast-path** (Apr 7): Before spaCy classification, queries containing `doc_nouns` (document/file/doc/pdf/upload/folder + plurals) with intent signals (possession `my/mine/i have`, count `how many/total`, status `failed/processing`, stats `statistics/storage`, list `list/show`, recent `recently/newest/latest`) are fast-classified as META(0.9) — skipping the LLM entirely. Imperative commands (`upload`, `delete`, `process` etc. as first word) are force-classified as SIMPLE(0.9) to prevent the LLM from misclassifying them as META. Storage-only queries without doc_nouns (`storage usage`, `how much storage am I using`) have a separate fast-path.

**Classification flow** (META fast-path → spaCy → regex → LLM):
0. **META fast-path**: doc_nouns + intent signals → META(0.9) (skips LLM for all common collection queries)
1. spaCy: Short query (≤3 words) → vague. POS scoring (comparative +2, superlative +1, dual entities +1, implicit phrases +1; score ≥2) → comparison
2. Regex: Structural comparison patterns → comparison. Causal indicators ("how did", "why is") → complex. Factual patterns ("what is", "who is") → simple. Pronouns → vague
3. LLM fallback: Queries with confidence < threshold (0.9) → Groq 8B classifies. **HyDE Bug Fix (Mar 26)**: LLM fallback prompt was telling LLM to only enable HyDE for "vague" queries, not "complex." Fixed: prompt updated + multi_hop strategies always get `enable_hyde=True` via override + error fallback fixed

**Configuration**:
- `RAG_AUTO_OPTIMIZE_ENABLED`: bool (default True) — Master switch
- `RAG_QUERY_ROUTER_USE_LLM`: bool (default True) — Enable LLM fallback
- `RAG_ROUTER_CONFIDENCE_THRESHOLD`: float (default 0.9) — Confidence needed to skip LLM
- `RAG_ROUTER_VAGUE_WORD_THRESHOLD`: int (default 3)
- `RAG_ROUTER_SIMPLE_WORD_THRESHOLD`: int (default 10)

### QueryOrchestrator (Apr 7)

**File**: `backend/app/business/chat/query_orchestrator.py`

Central routing hub instantiated once per request in `websocket.py` and `service.py`. Replaces 100+ lines of duplicated pre-RAG logic (injection check ×3, zero-doc ×2, web-search ×2, spell/rewrite ×2).

**Routing priority**:
1. Injection check → raises `ValueError` (blocks malicious queries)
2. Spell correct + rewrite (single pass, result passed to RAGService via `skip_preprocessing=True`)
3. Zero-doc welcome (only when `document_ids` not scoped AND org has 0 completed docs)
4. META query → `handle_meta_query()` → DB answer; if None → fall through to RAG
5. Web search (if `web_search_enabled` + feature flag)
6. Default: RAG (passes `effective_query` + `pre_routing` to skip re-processing in RAGService)

**`RoutingDecision` dataclass**: `kind` (zero_doc/meta_query/web_search/rag), `content` (pre-computed response), `effective_query` (preprocessed), `routing` (QueryRouter result dict).

### MetaQueryHandler (Apr 7)

**File**: `backend/app/business/chat/meta_query_handler.py`

Answers collection-introspection queries directly from PostgreSQL, bypassing Qdrant entirely.

**Supported actions** (LLM-extracted from query):
- `count`: Returns total or filtered doc count (`doc_repo.get_stats()`)
- `list`: Returns document titles with file type + date, page_size=20 (`doc_repo.list()`)
- `stats`: Returns storage overview — total, by_status, by_type, size, chunks
- `recent`: Returns 5 most-recently-uploaded documents

**LLM extraction**: Single Groq 8b-instant call (`max_tokens=120, temperature=0`) extracts `{action, filters}`. Filters: `file_type`, `status`, `created_by` (self/others), `search_term`. Malformed LLM output (action not in valid set) falls back to keyword inference from query text.

**Fallback to RAG**: Returns `None` (→ orchestrator falls through to RAG) when:
- LLM extraction fails
- `list` with filters returns 0 results (ambiguous: "list docs about AI" → may be content query)
- Total docs in org = 0 for count/stats/recent

**False positive guard**: "show the upload process" excluded by `"the" not in lower_tokens` on the list-intent fast-path. Imperative first words (`upload`, `delete`, `process`...) force SIMPLE classification to skip LLM entirely.

**Benchmark results** (Apr 7, local org with 2357 txt docs):
- Baseline: 0/53 meta (0%), 35/35 content (100%), 12,809ms mean latency
- Post-fix: 44/53 meta (83%), 35/35 content (100%), 431ms mean latency (30x faster)
- Remaining 9 failures: test-data limitations (no PDFs/DOCX, all by same user, 3 failed docs outside top-50 by date)

### Metadata Query Filters (NER-based Qdrant Pre-filtering)

**File**: `backend/app/business/rag/optimization/query_router.py` → `extract_metadata_filters()`
**Shared constants**: `backend/app/platform/constants/ner_labels.py`
**Feature flag**: `enable_metadata_query_filters` (default false, **disabled in docker-compose Mar 27** — needs golden benchmark A/B validation before enabling)

When enabled, the query router runs spaCy NER on the user's query to detect organizations, people, dates, and locations, then builds Qdrant payload pre-filters to narrow the search space BEFORE vector similarity.

**Flow**: Query → `en_core_web_sm` NER (~1-3ms) → extract ORG/PERSON/DATE/GPE → normalize via `NER_LABEL_MAP` → build `SearchFilters(metadata={"entities_organization": {"$in": ["TechCrunch"]}})` → pass to `SearchRequest.filters` → Qdrant `FieldCondition(match=MatchAny)`.

**Why this works**: The enrichment pipeline stores entities in Qdrant payloads as `entities_{normalized_type}` (e.g., `entities_organization`). The query-time extractor uses the SAME `NER_LABEL_MAP` from `platform/constants/ner_labels.py` (single source of truth, imported by both sides) to guarantee filter values match stored values.

**Model version sync**: `en_core_web_sm` pinned to v3.7.1 in BOTH `Dockerfile` and `Dockerfile.worker` (exact `.whl` URL). Runtime version guard in `_get_spacy()` warns on mismatch. CI tests assert `SpacyNERAdapter.LABEL_MAP is NER_LABEL_MAP` (identity check, not equality).

**Qdrant payload indexes** (created at startup in `main.py`): `metadata.document_title` (TEXT), `metadata.entities_organization` (KEYWORD), `metadata.entities_person` (KEYWORD), `metadata.entities_date` (KEYWORD), `metadata.meta_keywords` (KEYWORD). These enable indexed filtering instead of full-scan.

**Filterable entity types** (only types that meaningfully narrow search): `organization`, `person`, `date`, `location`. Other types (`cardinal`, `percent`, `quantity`) are too noisy.

**Safety**: If NER finds no entities → empty filter → same behavior as today. If filter is too aggressive (0 results), retriever falls back to unfiltered search.

**Expected impact**: +20-35% MRR on queries referencing specific sources, dates, or people. Comparison_query MRR from 0.011 → ~0.15-0.20, temporal_query from 0.002 → ~0.10-0.25.

### Query Optimizer

**File**: `backend/app/business/rag/optimization/query_optimizer.py`
**Class**: `QueryOptimizer`

**HyDE** (Hypothetical Document Embeddings):
- LLM generates a hypothetical answer to the query
- Search with hypothetical answer embedding (finds similar content, not similar questions)
- Temperature: 0.3 (factual), max tokens: 150
- Impact: +14% context recall on complex queries

**Query Expansion**:
- LLM generates 2 alternative phrasings
- All variants searched in parallel via `asyncio.gather`
- Temperature: 0.7, max tokens: 150
- Impact: +10% recall on synonym-heavy queries

### Query Spell Corrector (pyspellchecker — Complete)

**File**: `backend/app/business/rag/optimization/query_spell_corrector.py`
**Class**: `QuerySpellCorrector`

Pre-processing step that fixes typos before routing:
```
"connexion between ees and tides" → "connection between eels and tides"
"thi docuemnte"                   → "this document"
```

- pyspellchecker-based (pure Python, 120K English dictionary, Levenshtein distance ≤2, native transpositions)
- Domain term protection (custom vocabulary via `add_domain_terms()`)
- Wired into pipeline via DI hub: `get_query_spell_corrector()` in `dependencies.py`
- Feature-flagged: `RAG_SPELL_CORRECTOR_ENABLED` (default: True)
- Configurable: `RAG_SPELL_CORRECTOR_DISTANCE` (default: 2, range 1-3)
- Router fuzzy matching removed — spell corrector handles typos before routing

### Query Rewriter

**File**: `backend/app/business/rag/optimization/query_rewriter.py`
**Class**: `QueryRewriter`

Always-run LLM rewriter that fixes typos + resolves pronouns:
```
User: "What is RAG?"
User: "How does it handle long documents?"
       → Rewritten: "How does RAG handle long documents?"
```

- **Uses fast-tier LLM** (~100ms on Groq 8B)
- **Always runs** (not just for follow-ups): no-history queries get typo-only prompt
- Only last 3 turns included in context (`RAG_REWRITER_MAX_TURNS`)
- Falls back to original query on any failure

---

## 4. RAG Strategies

### Simple Strategy

**File**: `backend/app/business/rag/strategies/simple.py`
**Flow**: Retrieve → Build Context → Generate → Extract Citations

Best for: factual questions, single-hop lookups.

**Confidence**: weighted(retrieval_quality=40%, context_coverage=30%, citation_density=30%)

**Fallback context enrichment**: When the Retriever uses positional fallback (`retrieval_result.is_fallback=True`), simple strategy prepends document metadata (titles + summaries) to the built context so the LLM has document-level awareness even without semantic matches.

### Document-Scoped Fallback (Feb 24)

When a user selects specific documents and asks a vague/meta question (e.g. "what are the documents about?"), the QueryRouter routes to `simple` strategy. If simple finds 0 semantic matches, a two-layer defense activates:

1. **Strategy retry** (`service.py`): `NoRelevantContextError` from simple + `document_ids` present → retry with `multi_hop` (expansion + HyDE enabled). Multi-hop's iterative deepening often finds results that simple misses.

2. **Positional fallback** (`retriever.py`): If multi_hop also returns 0 results, the Retriever fetches the first N chunks per document from PostgreSQL (ordered by `chunk_index`, capped by `top_k`). These are returned with `score=0.1` and `metadata={"retrieval_type": "positional_fallback"}`.

**Document metadata context**: On positional fallback, the Retriever also fetches document titles + summaries via `DocumentRepository.get_metadata_by_ids()` and formats them as a preamble. Simple strategy prepends this to the built context. **Smart Studio (Mar 2)**: `get_metadata_by_ids()` extended with `page_count`, `word_count`, `detected_vertical` columns. Workflow generation (`generate()`) now fetches doc metadata and injects it into the LLM definition generation call — queries and blueprint are grounded in actual document content. Fully wired: `enable_smart_studio` master switch guards all enhancements. LLM prompt schema includes `outline` + `quantity_plan` fields. Design Agent runs as post-generation pass applying layout hints. Stock Image Service fetches section images (Unsplash→Pexels). All 17 settings drive actual code paths (~140 total configurable settings).

**Feature flag**: `rag_document_scoped_fallback` (default: True). When False, both retry and fallback are disabled.

**Streaming**: `query_stream()` detects error chunks from simple strategy and retries with multi_hop's `execute_stream()`.

### Multi-Hop Strategy

**File**: `backend/app/business/rag/strategies/multi_hop.py`
**Flow**:
1. Optimize query (expansion + HyDE)
2. Retrieve chunks (all queries parallel via `asyncio.gather`, wrapped in `asyncio.wait_for(timeout=90)` — Mar 27)
3. Check sufficiency
4. If insufficient: generate follow-up → optimize → retrieve → check
5. Repeat until sufficient or `RAG_MAX_HOPS` (default 3) reached
6. Final synthesis

Best for: complex/vague queries requiring iterative deepening.

**Key optimization**: Within each hop, all search queries run concurrently — cuts hop time from ~20s to ~5s.

**Session isolation** (Phase 4): Each concurrent retrieval task gets its own `AsyncSession` via `get_async_db_context()` to prevent `ResourceClosedError`. Matches the SubQuestionStrategy pattern.

**Early Confidence Stop** (Mar 25): When sufficiency confidence >= `RAG_MULTI_HOP_EARLY_STOP_CONFIDENCE` (default 0.85), stops hopping even if `is_sufficient=False`. Saves 500-1000ms on queries where hop 1 already retrieves most of the answer. Set to 1.0 to disable.

**Reflections** (Mar 25): Tavily-style context summarization between hops. Instead of truncating context at 1000 chars (losing tail chunks), uses a cheap LLM call (8B model, ~$0.00004) to summarize ALL retrieved chunks into a dense ~500 token reflection. The reflection preserves key entities, facts, and gaps — producing better follow-up queries. Feature-flagged via `RAG_MULTI_HOP_USE_REFLECTION` (default false). File: `backend/app/business/rag/pipeline/reflection.py`. Falls back to truncation on error.

**Configuration**:
- `RAG_MAX_HOPS`: int (default 3)
- `RAG_MULTI_HOP_PER_QUERY_TOP_K`: int (default 10, was 5 — increased Mar 26 for better multi-doc retrieval)
- `RAG_MULTI_HOP_FOLLOWUP_TEMPERATURE`: float (default 0.3)
- `RAG_MULTI_HOP_EARLY_STOP_CONFIDENCE`: float (default 0.85) — early stop threshold
- `RAG_MULTI_HOP_USE_REFLECTION`: bool (default false) — use LLM summary instead of truncation
- `RAG_MULTI_HOP_REFLECTION_MAX_TOKENS`: int (default 500) — max tokens for reflection summary

### Iterative Strategy

**File**: `backend/app/business/rag/strategies/iterative.py`
**Flow**:
1. Initial retrieval + generation
2. Analyze response for gaps
3. Generate follow-up queries
4. Retrieve additional context + refine response
5. Repeat until confident

Best for: multi-part questions, synthesis from multiple documents.

### Sub-Question Strategy

**File**: `backend/app/business/rag/strategies/sub_question.py`
**Flow**:
1. Decompose query into 2-4 sub-questions (LLM)
2. Retrieve for each sub-question in parallel (`asyncio.gather`, wrapped in `asyncio.wait_for(timeout=90)` — Mar 27)
3. Merge + deduplicate chunks
4. Build unified context → synthesize answer

Best for: comparison queries ("Compare X and Y", "Pros and cons of Z").

**Note**: Each sub-question gets its own `AsyncSession` to avoid `ResourceClosedError` during concurrent retrieval.

**Multi-doc auto-escalation (Mar 8)**: When a user selects 2+ documents and the router picks SIMPLE, the service auto-escalates to SUB_QUESTION. Simple does a single retrieval pass — bad for cross-document synthesis. SUB_QUESTION decomposes the query and retrieves per sub-question in parallel, naturally covering all selected documents. Applied to both `query()` and `query_stream()` in `service.py`. Logged as `multi_doc_strategy_escalation`.

---

## 5. Search Engines

### Hybrid Search Engine (3-way RRF)

**File**: `backend/app/business/search/engines/hybrid.py`
**Class**: `HybridSearchEngine`

Combines semantic (vector), BM25 (keyword), and visual (ColPali) search using **N-way Reciprocal Rank Fusion (RRF)**.

```
Query
  ├─▶ Semantic (Qdrant)     ──┐
  │   (cosine similarity)      │
  ├─▶ BM25 (PostgreSQL)     ──┼─▶ N-way RRF Fusion ──▶ Top-K Results
  │   (full-text search)       │
  └─▶ Visual (ColPali)      ──┘
      (MaxSim, PDF pages)
```

**RRF Formula**: `score = Σ(weight_i / (k + rank_i))` for each engine i

**Configuration**:
- `HYBRID_SEARCH_SEMANTIC_WEIGHT`: float (default 0.6, renormalized when visual enabled)
- `HYBRID_SEARCH_RRF_K`: int (default 60) — Higher = more equal weighting
- `HYBRID_SEARCH_FETCH_MULTIPLIER`: int (default 3) — Candidates per engine
- `HYBRID_SEARCH_FETCH_K_CAP`: int (default 100) — Max candidates
- `visual_search_weight`: float (default 0.3) — Weight for visual results in N-way RRF
- When visual enabled, weights renormalize: semantic=0.42, bm25=0.28, visual=0.30 (sum to 1.0). **Zero-weight guard** (Mar 3 audit fix): if `total=0` (misconfigured), falls back to 0.5/0.3/0.2 — prevents ZeroDivisionError
- When `visual_engine=None` or `visual_weight=0.0`, behavior is identical to 2-way RRF

**Parallel execution**: All engines run via `asyncio.gather(return_exceptions=True)`. **Graceful degradation**: Any engine failure → remaining engines' results are fused. Visual engine skipped when `visual_weight=0.0` or `visual_engine=None`. Same pattern applied in `get_similar()`.

### Visual Search Engine (ColPali)

**File**: `backend/app/business/search/engines/visual.py`
**Class**: `VisualSearchEngine`

- Model: `vidore/colqwen2-v1.0` (ColQwen2, ILLUIN/ViDoRe, MIT license)
- **All-Modal architecture** (Mar 3): ALL visual embedding (page + query) runs on Modal serverless T4 GPU (`modal_visual/app.py`, `leepi-visual` app, `ColPaliService` class with `@modal.enter()` persistent model loading, ~830ms/page warm, ~48s cold start). Railway `visual-service` deleted — was OOM crashing on every request (~30GB memory on CPU). `ModalVisualClient` in `platform/visual/modal_client.py` — lazy Modal SDK import, `modal.Cls.from_name()` + `.remote.aio()`, `asyncio.wait_for(timeout=MODAL_EMBED_TIMEOUT)`. Cost: ~$10/mo Modal pay-per-use
- Vector store: Qdrant `documents_visual` collection — **multi-vector** schema (`MultiVectorConfig(MAX_SIM)`, named vector `"colpali"`, 128-dim COSINE). One point per page (not per patch). 10-page doc = 10 points (was ~1000)
- Scoring: **Qdrant native MaxSim** — server-side C++ late interaction scoring via single `query_points()` call (~400ms). Page→document aggregation in Python (max page score per doc)
- Patch filtering: Variance-based top-100 per page (drops bottom 25% by variance — background/whitespace). `modal_visual/patch_filter.py` (copy for self-contained Modal app). Empty input edge case returns `(0, D)` shape (not `(0, 0)`)
- Upload pipeline: **Parallel Phase 3** — separate `_create_supervised_task(name="visual_indexing_{doc.id}")` launched alongside Phase 2 enrichment (zero dependency on enrichment steps). PDF pages rendered at 150 DPI (PyMuPDF) → base64 PNG → Modal GPU → patch vectors → `ensure_collection()` safety net → Qdrant multi-vector upsert
- Collection recreation: `RECREATE_VISUAL_COLLECTION=True` at startup → delete + recreate collection (one-shot schema migration flag). `recreate_collection()` uses `collection_exists()` check before delete (prevents silent no-op)
- Feature-flagged: `ENABLE_VISUAL_RETRIEVAL` (default: True)
- Graceful: catches `asyncio.TimeoutError`, `ConnectionError`, `OSError`, `VisualServiceError` — returns empty results (never crashes search)
- **Files**: `platform/visual/modal_client.py` (Modal GPU client + VisualServiceError), `platform/visual/qdrant_visual.py` (multi-vector collection + native MaxSim + recreate_collection + close()), `modal_visual/app.py` (Modal GPU app — embed_pages + embed_query), `modal_visual/patch_filter.py` (variance filtering), `engines/visual.py` (search interface)

#### Audit Remediation (Mar 3) — fixes preserved in Modal app

Key fixes still relevant after all-Modal migration:
1. **Visual vector deletion org_id** (`service.py`): Uses real `org_id` from delete context (was `""`)
2. **Modal timeout/scaledown race** (`app.py`): `timeout=300`, `scaledown_window=600` (2× timeout)
3. **Base64 validation** (`app.py`): Per-page try-except, skip with warning
4. **Image dimension cap** (`app.py`): 4096px max, `thumbnail()` with LANCZOS
5. **Division by zero guard** (`factory.py`): `total=0` → fallback to 0.5/0.3/0.2
6. **QdrantVisualStore close()** (`qdrant_visual.py`): Lifecycle management
7. **Exception narrowing** (`modal_client.py`): Specific exception tuple (no bare `except Exception`)
8. **GPU memory cleanup** (`app.py`): `del batch, embeddings` + `torch.cuda.empty_cache()`
9. **Patch filter empty input** (`patch_filter.py`): Returns `(0, D)` shape

#### All-Modal Migration (Mar 3)

**Problem**: Railway visual-service OOM crashing (~30GB on 1-page PDF). Qdrant collection schema broken (`Not existing vector name error: colpali`). Visual search completely non-functional.

**Solution**: Moved ALL visual embedding (page + query) to Modal serverless T4 GPU. Deleted Railway visual-service entirely.

**Deleted**: `visual-service/` directory (~13 files), `platform/visual/client.py` (HTTP wrapper), `tests/test_client.py`. Removed `VISUAL_SERVICE_URL`, `VISUAL_SERVICE_TIMEOUT` settings. Removed visual-service from `docker-compose.yml`.

**Cost**: ~$10/mo Modal (same as broken Railway). 40x faster. Zero OOM risk.

#### Tests

39 tests GREEN across 2 test suites:
- `backend/app/platform/visual/tests/` — 23 tests (modal_client 10 + qdrant_visual 13)
- `backend/app/business/search/engines/tests/` — 6 tests (visual search engine)

### Semantic Search

**File**: `backend/app/business/search/engines/semantic.py`
**Class**: `SemanticSearchEngine`

- Embedding: OpenAI `text-embedding-3-large` (1536 dimensions via Matryoshka)
- Vector store: Qdrant Cloud, collection `documents`
- Metadata filtering: `org_id`, `document_id`, `collection_id`
- Timeout: 30 seconds (enforced on ALL client instantiations — sync and async)
- All `QdrantClient` / `AsyncQdrantClient` instances MUST set `timeout=30` (default is 5s, causes ReadTimeout on large upserts)
- **Circuit breaker** (`VectorStoreCircuitBreaker` in `platform/vector/circuit_breaker.py`): 3-state FSM (CLOSED → OPEN → HALF_OPEN), wraps ALL 10 Qdrant operations. 3 consecutive failures → circuit opens for 30s → half-open probe. Same pattern as `LLMCircuitBreaker`. Raises `ExternalServiceError("Qdrant", ...)` when open
- **Tenacity retry** on ALL 10 operations (`search`, `upsert`, `delete`, `delete_by_filter`, `get`, `count`, `update_metadata`, `create_collection`, `delete_collection`, `list_collections`): `stop_after_attempt(2)`, exponential backoff (1–5s), retries `TimeoutError` + `ConnectionError` + `OSError` only. Each public method delegates to `_*_impl` with `@retry`. **Mar 5 fix (R2)**: Was only on `search()` + `upsert()` — 8 operations had no retry, causing failures on transient network issues during delete, metadata update, and collection management

### BM25 Search

**File**: `backend/app/business/search/engines/bm25.py`
**Class**: `BM25SearchEngine`

- Uses PostgreSQL full-text search with GIN index (`idx_chunks_fts`)
- Okapi BM25 ranking (k1=1.5, b=0.75)
- Tenant isolation via `org_id` filter

---

## 6. Reranking

**Location**: `backend/app/business/search/reranking/`

### Reranker Architecture

**Production mode**: `remote` — dedicated `reranker-worker` Railway service (FastAPI microservice, `reranker_service/Dockerfile`). Cross-encoder model loaded ONCE at module level (~500MB), shared across 2 gunicorn workers via copy-on-write (~600MB total). Serves rerank requests via HTTP. API workers call via `httpx.AsyncClient` (Railway private network, ~5ms overhead). Frees ~2GB RAM from API workers (was 500MB × 4 workers). Multi-hop strategy fires 3+ parallel rerank calls — 2 workers handle 2 concurrent calls instead of queuing.

**Fallback chain**: Remote → Cohere API → Original scores

| Reranker | Model | Type | Latency | Cost |
|----------|-------|------|---------|------|
| Remote | `jinaai/jina-reranker-v2-base-multilingual` | HTTP microservice | ~0.8s (Railway CPU) | Free |
| Cohere | `rerank-english-v3.0` | API | ~200ms | $0.001/query |

**Microservice** (`backend/reranker_service/app.py`):
- `POST /rerank` — accepts query + chunks + top_n, applies sigmoid normalization, returns sorted results
- `GET /health` — model loaded status
- Gunicorn with `--preload` + 2 UvicornWorker workers. Model loaded at module level (before fork), shared via CoW. CPU-only PyTorch, model pre-downloaded at build time
- `RemoteRerankerClient` (`reranking/remote_client.py`) implements `IReranker` protocol — drop-in replacement via factory
- Error handling: `ConnectError` → `RerankerError("unreachable")`, `TimeoutException` → `RerankerError("timed out")`

**Factory**: `backend/app/business/search/reranking/factory.py` (singleton)

**Configuration**:
- `RERANKER_TYPE`: "remote" | "cohere" | "none" (default "remote")
- `RERANKER_SERVICE_URL`: str (default "", e.g. `http://reranker-worker.railway.internal:8080` — Railway assigns `$PORT=8080`, NOT 8000)
- `RERANKER_SERVICE_TIMEOUT`: float (default 60.0)
- `COHERE_API_KEY`: str (required for Cohere)
- `COHERE_RERANK_MODEL`: str (default "rerank-english-v3.0")
- `CROSS_ENCODER_RERANK_MODEL`: str (default "jinaai/jina-reranker-v2-base-multilingual") — reranker-worker model selection
- `RERANKER_MAX_RETRIES`: int (default 6)

### Smart K: Adaptive Reranker Cutoff (Mar 7)

**Location**: `backend/app/business/search/reranking/smart_k.py`

Replaces static `[:top_k]` cutoff with score-distribution-aware adaptive cutoff. Two methods work together:
1. **Z-score gap detection**: Computes gaps between consecutive sorted scores, z-normalizes them, cuts at first gap exceeding `z_threshold` (default 1.5)
2. **Score floor**: Drops chunks below absolute threshold (default 0.3 for sigmoid scores)

Takes `min(z_cutoff, floor_cutoff)` — whichever says "stop" first, never below `min_k`.

**How it works in the pipeline**:
- When enabled, retriever sends `rag_smart_k_max_candidates` (default 25) chunks to reranker instead of `top_k * fetch_multiplier` (was ~20)
- Cross-encoder scores ALL ~25 chunks with sigmoid calibrated scores (content pre-truncated to 512 chars for scoring — full text preserved in results)
- Smart K analyzes the score distribution and finds the natural cutoff
- Gate 3 (`[:top_k]` in retriever) is skipped — Smart K already decided
- ContextBuilder's token budget (8000 default) acts as the ultimate safety net

**Configuration**:
- `rag_smart_k_enabled`: bool (default True) — feature flag, instant rollback
- `rag_smart_k_min`: int (default 3) — minimum chunks to keep regardless
- `rag_smart_k_max`: int (default 25) — maximum chunks Smart K can keep
- `rag_smart_k_z_threshold`: float (default 1.5) — z-score gap sensitivity
- `rag_smart_k_score_floor`: float (default 0.3) — absolute minimum score. **Mar 9 experiment**: 0.45 tested, caused -15.7% context recall on SQuAD — too aggressive. Reverted to 0.3
- `rag_smart_k_max_candidates`: int (default 25) — chunks sent to reranker. Increased from 15→25 (Mar 9) for broader candidate pool with Jina reranker

**Observability**: `smart_k_computed` structured log with `smart_k`, `total_scored`, `top_score`, `cutoff_score`.

**Tests**: 13 unit tests (`test_smart_k.py`) + 6 integration tests (`test_service_smart_k.py`). 19 total.

### Deferred Reranking (Mar 9)

Multi-hop and sub-question strategies previously reranked each retrieval pass independently, wasting reranker calls on chunks that would later be deduplicated. Deferred reranking collects all unique chunks first, then reranks once.

**How it works**:
- When `rag_deferred_rerank=True` (default), multi-hop and sub-question strategies pass `rerank=False` to the retriever for each sub-query
- After all retrieval passes complete, duplicate chunks are removed
- `retriever.rerank_chunks()` is called once on the deduplicated set — single reranker call instead of N calls
- Simple and iterative strategies are unaffected (single retrieval pass each)

**Performance impact**: For a 3-hop query, reduces reranker calls from 3 to 1 (~60% latency reduction on the reranking step).

**Configuration**:
- `rag_deferred_rerank`: bool (default True) — enables deferred reranking for multi-pass strategies
- `rag_rerank_max_length`: int (default 512) — max token length for chunk text sent to reranker
- `reranker_torch_threads`: int (default 4) — PyTorch inter-op threads for reranker-worker

**Reranker-worker Dockerfile**: Sets `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_NUM_THREADS=4` and `CROSS_ENCODER_MAX_LENGTH=512` environment variables. (Was 256, increased Mar 9 to fix truncation bug where chunk_size=1000 chars exceeded 256 tokens, causing the reranker to score based on incomplete text.)

**Public API**: `SearchService.rerank_results()` (renamed from `_rerank_results()`) and `RAGRetriever.rerank_chunks()` are now public methods callable by strategies.

**Tests**: 7 unit tests (`test_deferred_reranking.py`) + updated `test_service_smart_k.py` references.

---

## 7. Context Building & Synthesis

### Context Builder

**File**: `backend/app/business/rag/pipeline/context_builder.py`

**`ContextBuilder`**: Basic token-aware context assembly
- Token counting: tiktoken `cl100k_base`
- Format: `[Source {n}]\n(From: {title}, Page {page})\n{content}` — title separated from source number to discourage LLM title-based citations
- Max tokens: 4000 (configurable via `RAG_CONTEXT_MAX_TOKENS`)

**`AdaptiveContextBuilder`** (extends `ContextBuilder`):
- Diversity filtering: removes near-duplicate chunks (0.8 threshold)
- Minimum score filtering
- Adjacent chunk detection (chunk_index ± 1)
- **Multi-Document Grouping** (Mar 1): When chunks span 2+ documents, groups by `document_id` with `═══ Document: Title ═══` headers. **Grounded summary line** injected below each header when `doc_auto_summary` present in chunk metadata (truncated to 200 chars). Groups sorted by best chunk score (highest-scoring doc first). Sequential `[Source N]` numbering across groups preserves citation mapping. Per-document token cap (`rag_multi_doc_max_token_share`, default 0.7) prevents one doc from consuming all context. Feature-flagged: `rag_multi_document_grouping` (default: True), `rag_multi_doc_include_summaries` (default: True). All 3 QA prompt templates include multi-document handling instructions (never blend values, attribute by document name, flag conflicts). 28 tests.

### Synthesizer

**File**: `backend/app/business/rag/pipeline/synthesizer.py`
**Class**: `Synthesizer`

- 70B for all RAG strategies (unified Mar 12 — removed fast/smart tier split for synthesis)
- **Vectara-style prompt** (Mar 14): "Do not infer. Do not use your internal knowledge." — 6 lines, benchmarked #1 across 8 variants on 100 samples. Faithfulness +5.2pp SQuAD, +6.7pp custom vs old 35-line prompt. See `backend/app/business/rag/prompts/templates.py`
- Chat history injection between system prompt and user message
- Streaming support via `synthesize_stream()`
- Slow LLM warning threshold: 5000ms

**Configuration**:
- `RAG_SYNTHESIZER_TEMPERATURE`: float (default 0.7)
- `RAG_SYNTHESIZER_MAX_TOKENS`: int (default 1000)
- `RAG_SLOW_LLM_THRESHOLD_MS`: int (default 5000)

---

## 8. Citations & Guardrails

### Citation Extraction

**File**: `backend/app/business/rag/pipeline/citation_extractor.py`

**Pattern**: `\[(\d+)\]` — matches `[1]`, `[2]`, etc. in LLM responses.

**Title Normalization** (Feb 23): Before numeric regex extraction, `_normalize_title_citations()` converts title-based citations (`[Document_Title]`, `[Python_Guide]`, etc.) to numeric `[N]` format using a title→chunk-index map. Handles case-insensitive matching, underscore↔space normalization, and prefix matching for truncated titles. Excludes false positives (`[Figure 1]`, `[Table 2]`, `[OK]`, etc.) via `TITLE_EXCLUSIONS` set + digit-after-word detection.

**Features**:
- Title-to-numeric normalization (safety net for multi-hop LLM divergence)
- Maps markers to source chunks
- Extracts meaningful snippets (max 200 chars)
- Assigns highlight colors (10-color palette)
- Calculates coverage score (citation density)

### Guardrails

**Location**: `backend/app/business/rag/guardrails/`

| Guardrail | What it checks | Action |
|-----------|---------------|--------|
| **Hallucination** | Response grounded in context, citation coverage | WARN or BLOCK |
| **Relevance** | Response addresses query (keyword overlap) | WARN |
| **Toxicity** | Harmful/inappropriate content | BLOCK |

**Chain execution**: Sequential, configurable stop-on-first-failure or run-all.

**Configuration**:
- `RAG_GUARDRAIL_MIN_CITATION_COVERAGE`: float (default 0.3)
- `RAG_GUARDRAIL_MIN_KEYWORD_OVERLAP`: float (default 0.2)
- `RAG_HALLUCINATION_WORDS_PER_CITATION`: int (default 120)

### Query Pipeline Trace Logs

Two structured trace logs per query (on cache miss only):

- **`retrieval_trace`** (in `retriever.py`): Per-step timing for search, two-stage resolution, metadata boost, summary enrichment, finalize. Includes graph chunk count, reranker type, Smart K status, score stats.
- **`rag_pipeline_trace`** (in `service.py`): Per-step timing for prompt guard, spell correction, rewriting, routing, cache check, optimization, strategy execution, guardrails, citations. Includes strategy used, document scope, context tokens, model, finish reason.

Both logs share `correlation_id` via structlog contextvars. On cache hits, neither trace log fires.

---

## 9. Semantic Cache

**File**: `backend/app/business/rag/cache/semantic_cache.py`
**Class**: `SemanticCache`

In-memory singleton with vectorized cosine similarity search. Org_id-isolated to prevent cross-tenant data leaks.

**Architecture**:
- `OrderedDict[str, CacheEntry]` — LRU eviction
- `np.ndarray` — Vectorized embeddings matrix (N × 1536)
- `Dict[str, int]` — Reverse lookup index (`_id_to_index`) for O(1) eviction
- Incremental matrix ops: O(1) append/remove vs O(n) rebuild
- Exact-match fast path: Dict lookup by `cache_id` before computing embeddings (~100ms saved on exact hits)
- Cache key includes `org_id` to prevent cross-tenant data leaks

**Lookup flow**:
1. Exact-match fast path: check `cache.get(cache_id)` (O(1) dict lookup, no embedding needed)
2. If miss: compute `np.dot(query_norm, embeddings_matrix.T)` — vectorized cosine similarity
3. Check document scope matching
4. Return if similarity ≥ threshold (0.95 default)

**Performance**:
- Cache lookup: ~1-2ms
- Full pipeline: ~1500-5000ms
- Expected hit rate: 35-45% after warmup
- Memory: ~1KB per entry (1000 entries ≈ 1MB)

**Configuration**:
- `RAG_SEMANTIC_CACHE_THRESHOLD`: float (default 0.95, range 0.80-1.0)
- `RAG_SEMANTIC_CACHE_MAX_ENTRIES`: int (default 1000)
- `RAG_SEMANTIC_CACHE_TTL_HOURS`: int (default 24)

**Note**: Cache resets on Railway redeploy (in-memory singleton). Consider Redis-backed cache for persistence.

---

## 10. Conversation Memory

### Session History Buffer

**File**: `backend/app/business/chat/history/buffer.py`
**Class**: `SessionHistoryBuffer`

Process-level singleton sliding window buffer.

**Flow**:
1. `get_history(session_id)` — Check buffer first
2. If cold (not in buffer): warm from DB via `message_repo.get_recent()`
3. Return last N messages as `[{"role": "user", "content": "..."}, ...]`
4. `append(session_id, role, content)` — Add to buffer after each message

**Eviction**: LRU by session + deque by messages per session + TTL expiration.

**Scope-change clearing**: When `request.document_ids` differs from `session.document_ids`, `chat/service.py:373` calls `buffer.clear(session_id)`. The `clear()` method sets an empty deque (not pop) to prevent the cold-start path from re-loading stale messages from DB. This fixes cross-document confusion when users switch documents mid-chat (Mar 21 fix — prior `pop()` made `clear()` a no-op since cold-start immediately reloaded all old messages).

**Configuration**:
- `CHAT_HISTORY_BUFFER_MAX_MESSAGES`: int (default 10)
- `CHAT_HISTORY_BUFFER_MAX_SESSIONS`: int (default 500)
- `CHAT_HISTORY_BUFFER_SESSION_TTL`: int (default 1800 seconds = 30 min)

### Query Rewriter Integration

When a user sends a follow-up message, the pipeline:
1. Loads chat history from buffer
2. Passes to `QueryRewriter.rewrite(query, history)`
3. Rewriter resolves pronouns/references using fast-tier LLM
4. Rewritten query enters the RAG pipeline as a standalone search query

---

## 11. Knowledge Graph

### Architecture

Dual-store with PostgreSQL as source of truth and Neo4j Aura Pro for graph traversal.

```
Document Upload
    │
    ├─▶ spaCy NER (~55 entity types)
    │   └─▶ enrichment_metadata.entities_*
    │
    ├─▶ Entity Resolution (3-tier)
    │   ├─ Tier 1: Exact match (case-insensitive hash, ~60% hit)
    │   ├─ Tier 2: Fuzzy match (RapidFuzz Jaro-Winkler, ≥0.85, ~30%)
    │   └─ Tier 3: Embedding match (cosine similarity, ≥0.90, ~10%)
    │
    ├─▶ PostgreSQL (source of truth)
    │   └─ GraphEntity, GraphEdge, GraphEntityDocument tables
    │
    └─▶ Neo4j Aura Pro (graph queries)
        └─ Circuit breaker: 3 failures → skip 60s → probe
```

### File Layout

```
backend/app/features/knowledge_graph/
├── models.py              # GraphEntity, GraphEdge (with pmi_weight), GraphEntityDocument, KGSyncStatus
├── service.py             # KnowledgeGraphService (name_to_id capture, edge delegation)
├── edge_builder.py        # build_cooccurrence_edges() + compute_pmi_scores() (pure functions)
├── router.py              # /api/v1/knowledge-graph endpoints
├── schemas.py             # Pydantic DTOs
├── repository.py          # KnowledgeGraphRepository
├── dependencies.py        # DI wiring + build_kg_service() shared helper
├── graph_store/
│   ├── factory.py         # GraphStoreFactory (circuit breaker)
│   ├── postgres_store.py  # PostgresGraphStore (CRUD + ON CONFLICT upsert + 1-hop fallback)
│   └── neo4j_store.py     # Neo4jGraphStore (Cypher traversal)
├── resolution/
│   ├── resolver.py        # EntityResolver (3-tier chain)
│   ├── exact_matcher.py   # Case-insensitive hash
│   ├── fuzzy_matcher.py   # RapidFuzz Jaro-Winkler
│   ├── embedding_matcher.py  # Cosine similarity
│   └── embedding_adapter.py  # LLMEmbeddingAdapter (bridges OpenAI → embed_batch)
├── retrieval/
│   ├── graph_retriever.py       # GraphRAGRetriever (lazy service construction)
│   ├── query_entity_detector.py # spaCy NER on queries
│   └── result_merger.py         # Merge graph + hybrid results
├── prediction/
│   ├── transe.py              # TransE embedding model (pure numpy, zero deps)
│   ├── service.py             # LinkPredictionService (train-on-demand, doc-scoped)
│   ├── schemas.py             # PredictedLinkResponse, PredictionListResponse
│   └── router.py              # GET /predictions/entities/{id}/predicted-links
├── cache/
│   └── graph_cache.py         # GraphQueryCache (cachetools TTLCache)
└── temporal.py                # compute_freshness_score() (exponential decay)
```

### Link Prediction (TransE) — Internal, Planned for Knowledge Intelligence

Predicts missing entity relationships using TransE knowledge graph embeddings. Pure numpy implementation — zero new dependencies, trains in <5s for <10K triples, fits Railway 4GB image limit. **Status**: Backend complete, no frontend integration. Planned as "Knowledge Gap Analysis" feature in Knowledge Intelligence initiative (see ENHANCEMENTS.md). Forecasting pipeline expansion deferred (Mar 13 — no validated customer demand).

**How it works**: TransE learns entity/relation embeddings where `h + r ≈ t`. Score: `-||h + r - t||` (higher = more plausible). Negative sampling with margin-based loss.

**API**: `GET /api/v1/knowledge-graph/predictions/entities/{id}/predicted-links?relationship_type=CO_OCCURS&direction=tail&top_k=10&document_id=...`

**Document scoping**: When `document_id` is provided, only entities and edges linked to that document are used for training and prediction.

**Adaptive hyperparameters** (`_adaptive_params()`): Scales `dim`, `epochs`, and `n_negatives` to graph size to prevent overfitting small graphs:
- `dim = max(10, min(default_dim, n_entities // 2))` — floor of 10, capped at half the entity count
- `epochs`: reduced to `//3` for <20 triples, `//2` for <100, full for >=100
- `n_negatives = min(5, max(1, n_entities - 2))` — capped at available entities
- `_MIN_TRIPLES = 10` — graphs with <10 triples return empty (insufficient signal)

**Confidence filtering**: Z-score filtering removes junk predictions where the model learned nothing:
- Compute mean/std of all prediction scores
- If std < 1e-6 (flat scores), return empty (model memorized, no discrimination)
- Otherwise, keep only predictions with z-score > 0.5
- Each prediction includes a `confidence` field (z-score value)

**Tests**: 20 tests (6 adaptive params, 2 min triples, 1 confidence filtering, 11 existing).

### Entity Types (Auto-Discovery)

Entity types are **auto-discovered at runtime** — any `entities_*` key in enrichment metadata is captured. No hardcoded type list. The NER pipeline currently produces ~55 normalized types across 6 spaCy models (en_core_web_sm + 5 domain models, parallel ThreadPoolExecutor). Examples:

| Key in enrichment_metadata | KG Type | Source Model |
|---------------------------|---------|--------------|
| `entities_person` | PERSON | en_core_web_sm |
| `entities_organization` | ORGANIZATION | en_core_web_sm |
| `entities_location` | LOCATION | en_core_web_sm |
| `entities_drug` | DRUG | en_ner_bc5cdr_md |
| `entities_disease` | DISEASE | en_ner_bc5cdr_md |
| `entities_protein` | PROTEIN | en_ner_bionlp13cg_md |
| `entities_gene` | GENE | en_ner_bionlp13cg_md |
| `entities_cell` | CELL | en_ner_bionlp13cg_md |
| `entities_anatomy` | ANATOMY | en_ner_bionlp13cg_md |
| ... | ... | ... |

**Implementation**: `_ENTITY_KEY_PREFIX = "entities_"` + `key.removeprefix("entities_").upper()` in `service.py._extract_entities()`. Zero maintenance — any new NER model that writes `entities_*` keys is auto-captured.

### NER Model Routing (Classification-Aware)

When `ENABLE_NER_MODEL_ROUTING=True`, the enrichment worker uses FastFit classification to select only relevant NER models per document, instead of running all 6. Feature-flagged off by default.

**Flow**: `_enrich_document_async()` → inline FastFit classify (sample of first 5 chunks) → `select_ner_models(category, confidence)` → pass `ner_model_names` to `ChunkEnrichmentPipeline`.

**Category → Model Mapping** (`CATEGORY_TO_DOMAIN_MODELS` in `multi_model_ner.py`):

| Category | Domain Models (+ always `en_core_web_sm`) |
|----------|-------------------------------------------|
| medical | medical_md, scitech_md |
| financial, receipt, spreadsheet, form | financial_md |
| legal | legal_md, financial_md |
| contract, invoice | legal_md, financial_md |
| technical | scitech_md |
| report | financial_md, scitech_md |
| presentation | culture_md, scitech_md |
| resume, letter | culture_md |
| email | (core only) |
| other / low confidence | all 6 models (fallback) |

**Settings**: `ENABLE_NER_MODEL_ROUTING` (bool, default False), `NER_ROUTING_CONFIDENCE_THRESHOLD` (float, default 0.7).

**Fallback**: Any classification failure → all models run (graceful degradation). Low confidence (< threshold) or unknown category → all models. `en_core_web_sm` always runs (required for Doc objects / noun chunk keyword extraction).

**Performance**: Medical/legal/contract → 3 models (~40% faster). Financial/technical → 2 models (~50% faster). Email → 1 model (~80% faster).

### Co-occurrence Edge Building + PMI

Microsoft GraphRAG NLP mode — chunk-level co-occurrence with PMI weighting:

```
For each chunk:
  1. Collect all entity IDs present
  2. Generate all pairwise combinations(entities, 2)
  3. Normalize pair order: (min(a,b), max(a,b))
  4. Count co-occurrences per pair across chunks
  5. Track entity frequencies (chunks per entity)

After all chunks:
  6. Compute PMI: log₂(p(x,y) / (p(x) × p(y)))
  7. Filter: min_count threshold + negative PMI removal
  8. Store both weight (raw count) and pmi_weight
```

**Dual PMI strategy**:
- **Index-time PMI**: Stored in `graph_edges.pmi_weight` column (Alembic migration 0010). Used by API/dashboard.
- **Query-time PMI**: Recomputed from current corpus stats by `compute_pmi_scores()` in `edge_builder.py`. Always-fresh for RAG graph expansion.

**PMI formula**: `PMI = log₂(p(x,y) / (p(x) × p(y)))` — rewards surprising co-occurrences, penalizes hub entities that co-occur with everything.

**PostgreSQL upsert**: `add_edges_batch()` uses `ON CONFLICT (org_id, source_entity_id, target_entity_id) DO UPDATE SET weight = weight + excluded.weight` — re-uploading documents accumulates edge weight. Evidence chunk_ids are **appended** (not overwritten) on upsert.

**PMI denominator** (Mar 12): `build_cooccurrence_edges()` accepts `org_total_chunks` for org-level PMI computation (was doc-level, which inflated PMI for small documents). Fallback to doc-level when org count unavailable.

**PMI filtering fix** (Mar 15): Hub entities (e.g., TechCrunch) produced 0 edges due to two compounding issues: `min_count=2` too high for short articles (entities co-occur in only 1 chunk), and PMI granularity mismatch (per-document entity_freq vs org-wide denominator). Fix: `min_count` 2→1, `pmi_floor` 0.5→0.0, new `get_org_entity_frequencies()` queries org-wide mention counts from `GraphEntityDocument.mention_count` for correct PMI computation. `filter_negative_pmi=True` kept as noise guard.

### GraphRAG (Query Expansion)

When `ENABLE_GRAPH_RAG=true`, the retriever:
1. Detects entities in query via `QueryEntityDetector` (spaCy `en_core_web_sm` NER, shared with query router)
2. **Lazily constructs** `KnowledgeGraphService` via `build_kg_service()` + `get_async_db_context()` (session isolation)
3. **Resolves entity names to UUIDs** via `find_entity_by_name()` (exact match → fuzzy same-type candidates)
4. Traverses graph neighborhoods from resolved UUIDs (`depth=2`, `max_results=20`)
5. **Fetches chunk IDs via `graph_entity_documents`** (lexical graph bridge: entity→chunk_ids)
6. Retrieves chunk content and applies `score_discount` (0.9 per hop)
7. Merges with hybrid search results (dedup by `chunk_id`, sorted by score)
8. Runs **in parallel** with hybrid search via `asyncio.gather(return_exceptions=True)` — graph failure is non-fatal (logs warning, continues with search-only), search failure is fatal (re-raised)

**Flow** (Mar 12 rewrite):
```
Query → QueryEntityDetector (spaCy NER) → entity names
  → find_entity_by_name() → UUID resolution (exact → fuzzy same-type)
  → get_neighborhood() → neighbor entity UUIDs (1-2 hops)
  → get_chunks_for_entities() → chunk_ids from graph_entity_documents
  → fetch chunk content → apply score_discount → merge with vector results
```

**Wired in two paths**: RAG pipeline (`rag/dependencies.py`) AND agent retriever (`agents/dependencies.py`). Both pass spaCy `en_core_web_sm` NLP model to `QueryEntityDetector`.

**Document Scoping** (Mar 13): `document_ids` threaded from RAG retriever → `GraphRAGRetriever.retrieve()` → `_retrieve_with_service()`. Single-doc queries scope `get_neighborhood(document_id=...)` to that document. `get_chunks_for_entities(document_ids=...)` filters at PG repository level. PG fallback `get_neighbors()` also supports `document_id` filtering via `GraphEntityDocument` subquery.

**Timeout**: 500ms via `asyncio.wait_for()` — graph expansion is best-effort, never blocks main retrieval. `asyncio.TimeoutError` caught separately with specific log message.

**Neo4j Sync Guard** (Mar 13): `neo4j_entity_sync_ok` flag — if entity sync fails, FOUND_IN and edge sync are skipped (PG data already committed).

**Edge Sync OR Logic Fix** (Mar 15): `list_edges_for_entities()` (`repository.py:424`) changed from AND to OR — edges included if at least one endpoint is in the document's entity set. Previously, the decoupled Celery sync path (`sync_document_to_neo4j` → `list_edges_for_entities()`) required BOTH `source_entity_id` AND `target_entity_id` to be in the document's entity set, silently dropping all cross-document CO_OCCURS edges. This affected 49 documents uploaded via the decoupled path (including all MultiHop-RAG benchmark docs) — they had ZERO CO_OCCURS edges in Neo4j despite having edges in PostgreSQL. Root cause: two code paths exist — Path A (`incremental_update()` Phase 4 with `neo4j_sync=True`) syncs directly from `canonical_map` (correct), while Path B (`sync_document_to_neo4j()` via Celery) reads edges from PG via the buggy AND-logic query. Fix also adds `get_entities_by_ids()` batch loader to resolve external entity endpoints after OR-logic returns edges with one endpoint outside the document's entity set, and `get_document_title()` raw SQL query to load titles from PG (all 658 Neo4j Document nodes had empty titles). `incremental_update()` now accepts `document_title` parameter, and the enrichment task (`_run_kg_sync_pg_only`) loads the title via raw SQL before calling it. Backfill script updated with Phase 0 (title backfill) + Phase 1 (edge re-sync).

### Entity Resolution (3-Tier, Type-Filtered)

| Tier | Method | Threshold | Hit Rate |
|------|--------|-----------|----------|
| 1 | Exact match (case-insensitive hash, **same type only**) | 100% | ~60% |
| 2 | Fuzzy match (RapidFuzz Jaro-Winkler, **same type only**) | ≥0.85 | ~30% |
| 3 | Embedding match (`LLMEmbeddingAdapter` → OpenAI cosine, same type) | ≥0.90 | ~10% |

**Type filtering** (Mar 12): All tiers filter by `entity_type` before matching — "Apple" PERSON never matches "Apple" ORGANIZATION. Resolved entities increment `document_count`/`mention_count` counters.

**`LLMEmbeddingAdapter`** bridges `ILLMProvider.get_embeddings(texts)` → `embed_batch(texts)` interface expected by `EmbeddingMatcher`. Located at `resolution/embedding_adapter.py`. Includes batch size limiting (max 500 per OpenAI API request) and None/empty string filtering to prevent 400 errors on large entity sets.

**Two-Pass Lazy Resolution** (Mar 10): `incremental_update()` uses a two-pass approach instead of eager preload. Pass 1: `resolve_tiers_1_2()` (sync, free — exact+fuzzy) resolves ~90% of entities instantly. Pass 2: `resolve_tier_3_batch()` groups Tier 1+2 failures by `entity_type`, calls `lazy_embed_for_type()` to embed only same-type existing entities (not all 8,406), then matches. `match()` now type-filters existing entities before comparison. Example: 100 new entities, 90 resolve at Tier 1+2 → 10 failures across 3 types → embed ~500 entities per type instead of 8,406. Timeout bumped from 30s → 120s as safety net. `TracedLLMProvider` re-raises 400/401/403 client errors instead of retrying (prevents double API calls on non-transient failures).

### `build_kg_service()` Shared Helper

`dependencies.py:build_kg_service(session)` is the single factory for constructing `KnowledgeGraphService` with all deps wired. Used by 3 callers:
- `get_kg_service()` — API endpoint path (FastAPI `Depends()`)
- `_process_kg_inline()` — document upload path (`documents/service.py`)
- `GraphRAGRetriever.retrieve()` — query-time lazy construction

### KG API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/knowledge-graph/entities` | List entities (paginated, type filter) |
| GET | `/api/v1/knowledge-graph/entities/{id}` | Entity detail + edges + docs |
| POST | `/api/v1/knowledge-graph/entities/merge` | Merge two entities |
| GET | `/api/v1/knowledge-graph/entities/{id}/documents` | Linked documents |
| GET | `/api/v1/knowledge-graph/entities/{id}/neighborhood` | Graph traversal (1-4 hops) |
| POST | `/api/v1/knowledge-graph/build` | 501 — not yet implemented (auto during ingestion) |
| POST | `/api/v1/knowledge-graph/build/{document_id}` | 501 — not yet implemented |
| GET | `/api/v1/knowledge-graph/stats` | Graph statistics |

### KG Configuration

```bash
# Feature flags
ENABLE_KNOWLEDGE_GRAPH=true           # Ingestion + API endpoints (default: True)
ENABLE_GRAPH_RAG=true                 # Query expansion in RAG + agent paths (default: True)

# Neo4j connection
NEO4J_URI=bolt://...
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
NEO4J_DATABASE=neo4j
KG_NEO4J_POOL_SIZE=50
KG_NEO4J_QUERY_TIMEOUT_SECONDS=2
KG_NEO4J_BATCH_SYNC_TIMEOUT_SECONDS=10

# Entity resolution
KG_FUZZY_MATCH_THRESHOLD=0.85        # RapidFuzz Jaro-Winkler
KG_EMBEDDING_MATCH_THRESHOLD=0.90    # Cosine similarity (LLMEmbeddingAdapter → OpenAI)

# Co-occurrence edges
KG_COOCCURRENCE_MIN_COUNT=1          # Min raw co-occurrence count to create edge
KG_PMI_FILTER_NEGATIVE=true          # Filter out edges with negative PMI (noise)
# NOTE: Edge INSERT ON CONFLICT uses cast(literal('[]'), JSONB) for coalesce
# defaults — bare Python [] crashes asyncpg (fixed Apr 3, broken since Mar 13)

# Graph operations
KG_BATCH_SIZE=500                     # PostgreSQL batch insert size
KG_GRAPH_HOP_DEPTH=2                 # Neighborhood traversal depth
KG_GRAPH_MAX_RESULTS=20              # Max entities per traversal
KG_GRAPH_SCORE_DISCOUNT=0.9          # Score decay per hop
KG_GRAPH_EXPANSION_TIMEOUT_MS=500    # Timeout for graph expansion

# Circuit breaker
KG_CIRCUIT_BREAKER_THRESHOLD=3       # Failures before open
KG_CIRCUIT_BREAKER_TIMEOUT_SECONDS=60  # Recovery period

# Cache
KG_CACHE_MAX_ENTRIES=10000
KG_CACHE_TTL_SECONDS=300             # 5 minutes
```

---

## 12. Agent Orchestrator

### Architecture

Tri-source workflow engine with 7 specialized agents (A1-A5, A7, A8), **Python workflows** (primary, new), **Custom DB workflows** (user-created via builder), and **JSON workflows** (legacy, 25 existing), quota enforcement, concurrency control, circuit breaker protection, **LangGraph StateGraph** engine with **PostgreSQL checkpointing**, **token streaming** (WebSocket), **human-in-the-loop** approval gates, **NL→workflow generation** (natural language prompt → LLM → WorkflowDefinition → auto-execute via RunPanel), **RunPanel UX** (source selector + generate-and-run + ResultDisplay with structured sections + Download JSON/TXT/PPTX), **PPTX export** (`PptxGenerator` → section-to-slide conversion, branded Leepi template, feature-flagged), **third-party app connectors** (A8 ConnectorAgent — imports from Google Drive/Notion/Slack via Nango OAuth proxy, or sends messages to Slack; NL generation system prompt includes A8 so LLM can generate workflows with connector steps), and **chat-mirror sidebar layout** (WorkflowSidebar with saved workflows list, WorkflowAiBar with rotating placeholder + DocumentSelectorModal, consolidated data fetching, 7 extracted sub-components). React Flow canvas removed from UI (Feb 20).

**Dual-Mode Workflow Architecture** (Phases 10–14):
- **Python workflows** (primary): `WORKFLOW_META` + `build_graph()` convention. Full programmatic control over LangGraph StateGraph. Discovered at startup by `PythonWorkflowLoader` via `importlib.util.spec_from_file_location`
- **JSON workflows** (legacy): 25 workflows across 5 verticals. Parsed by `WorkflowDefinitionParser`, compiled to StateGraph by `GraphCompiler`
- **WorkflowRegistry**: Unified tri-source lookup (Python > Custom DB > JSON). `get_compiled_graph()` checks Python loader first, then custom DB workflows (via `compile_from_definition_dict()`), falls back to JSON parser. Graph caching, step count resolution, source detection
- **LangGraph engine** (`LangGraphOrchestrator`): Compiles JSON to LangGraph `StateGraph` at startup, same `IWorkflowOrchestrator` Protocol interface
- **Checkpointing** (Phase 11): `AsyncPostgresSaver` (psycopg3 pool) auto-checkpoints after each node. Failed/interrupted workflows resume from last checkpoint via `graph.ainvoke(None, config)`. Daily cleanup scheduler (30-day TTL, preserves HITL-pending)
- **Token Streaming** (Phase 12): `graph.astream_events(version="v2")` → `WorkflowStreamHandler` → WebSocket. Protocol: `connected → step_start → token* → step_complete → done`
- **HITL Approval Gates** (Phase 13): `interrupt()` pauses graph at approval gate nodes. `Command(resume={"approved": bool})` resumes. JSON `type: approval_gate` step config

```
POST /workflows/execute
    │
    ├─▶ Check quota (Redis atomic INCR)
    ├─▶ Check concurrency (asyncio.Semaphore per org)
    ├─▶ WorkflowRegistry lookup (Python > Custom DB > JSON)
    ├─▶ Create WorkflowExecution record
    │
    ├─▶ [Python Workflow — primary path for new workflows]
    │   └─▶ build_graph(registry, branch_engine, circuit_breaker)
    │       └─▶ Returns pre-compiled LangGraph StateGraph
    │
    └─▶ [JSON Workflow — legacy path for 25 existing workflows]
        └─▶ GraphCompiler.compile(definition) → StateGraph
            ├─▶ make_agent_node(A1) → make_agent_node(A7) → ...
            ├─▶ make_approval_gate_node() for HITL steps
            ├─▶ Conditional edges via BranchEngine
            ├─▶ AsyncPostgresSaver checkpointer (per-node persistence)
            ├─▶ graph.ainvoke(state, config={thread_id}) → result dict
            ├─▶ graph.astream_events(version="v2") → WS streaming
            └─▶ interrupt() / Command(resume=) → HITL approval gates
```

### File Layout

```
backend/app/features/agents/
├── models.py              # WorkflowExecution, WorkflowQuotaUsage, CustomWorkflow
├── schemas.py             # Pydantic DTOs + WorkflowMetadata + Custom CRUD schemas
├── router.py              # /api/v1/workflows endpoints (incl. /custom CRUD)
├── service.py             # WorkflowService (uses WorkflowRegistry + CustomWorkflowRepository)
├── repository.py          # WorkflowExecutionRepository + CustomWorkflowRepository
├── dependencies.py        # DI wiring (real deps + WorkflowRegistry singleton + CustomWorkflowRepo)
├── generation_intents.py   # WorkflowIntentRouter (12 intents, keyword classification + word boundary regex)
├── export/
│   ├── __init__.py
│   ├── pptx_generator.py  # PptxGenerator — 15 section types → PowerPoint slides (branded Leepi template)
│   └── tests/
│       ├── __init__.py
│       └── test_pptx_generator.py  # 33 tests
├── quota.py               # WorkflowQuotaManager + ConcurrencyGuard
├── protocols.py           # IAgent interface
├── utils/
│   └── document_readiness.py  # await_documents_ready() — polls doc status before workflow
├── core/
│   ├── base.py            # BaseAgent ABC (retry, prompt guard, circuit breaker)
│   ├── registry.py        # AgentRegistry
│   ├── classifier.py      # A1 DocumentClassifierAgent
│   ├── extractor.py       # A2 StructuredExtractorAgent
│   ├── cross_referencer.py # A3 CrossReferencerAgent
│   ├── checklist.py       # A4 ChecklistEvaluatorAgent
│   ├── generator.py       # A5 OutputGeneratorAgent (markdown + structured_json)
│   ├── structured_output.py # Pydantic models (OutputSection, StructuredOutput) + validation
│   ├── structured_prompt.py # LLM system prompt for structured JSON generation
│   └── retriever.py       # A7 RetrieverAgent
├── ../integrations/connectors/
│   ├── agent.py           # A8 ConnectorAgent (import from / send to 3P apps via Nango)
│   ├── nango_client.py    # Async httpx Nango wrapper (explicit timeouts, proxy API)
│   ├── tool_registry.py   # ConnectorToolRegistry (provider dispatch)
│   ├── providers/         # BaseConnectorProvider ABC + Google Drive, Notion, Slack
│   ├── models.py          # ConnectedAccount (org↔Nango mapping, no tokens)
│   ├── service.py         # ConnectorService orchestrator
│   ├── router.py          # /api/v1/connectors endpoints (RBAC: admin for connect/disconnect)
│   └── quota.py           # ConnectorQuotaManager (Redis, monthly TTL, fail-open)
├── orchestrator/
│   ├── orchestrator.py    # WorkflowOrchestrator (custom state machine)
│   ├── parser.py          # JSON/YAML → WorkflowDefinition (JSON primary)
│   ├── python_loader.py   # PythonWorkflowLoader (discovers Python workflows)
│   ├── workflow_registry.py # WorkflowRegistry (unified Python + JSON lookup)
│   ├── state.py           # WorkflowState (accumulated results + RAG context)
│   ├── circuit_breaker.py # LLMCircuitBreaker (3-state, configurable via settings)
│   ├── branching.py       # BranchEngine (conditional transitions)
│   └── langgraph/         # LangGraph StateGraph engine (Phases 10-14)
│       ├── __init__.py
│       ├── state.py       # LangGraphWorkflowState (TypedDict + reducers)
│       ├── nodes.py       # make_agent_node() — wraps IAgent.execute()
│       ├── edges.py       # make_router_fn() — JSON transitions → LG edges
│       ├── compiler.py    # GraphCompiler — JSON → StateGraph + approval gates
│       ├── executor.py    # LangGraphOrchestrator (uses WorkflowRegistry)
│       ├── checkpointer.py # AsyncPostgresSaver pool + cleanup scheduler
│       ├── resume.py      # Resume from checkpoint + checkpoint history
│       ├── streaming.py   # astream_events → normalized workflow events
│       ├── ws_handler.py  # WebSocket handler for real-time streaming
│       └── hitl.py        # Human-in-the-loop approval gates (interrupt/resume)
├── adapters/
│   └── rag_adapter.py     # AgentRetrieverAdapter (bridges RAG pipeline)
├── workflows/             # JSON workflow definitions (legacy, 25 workflows)
│   ├── healthcare/        # patient_summary, diagnosis_coder, etc. (.json)
│   ├── real_estate/       # contract_review, lease_analyzer, etc. (.json)
│   ├── research/          # literature_review, grant_analyzer, etc. (.json)
│   ├── student/           # essay_outliner, study_guide, etc. (.json)
│   ├── personal/          # budget_planner, tax_prep, etc. (.json)
│   └── prompts/           # 27 Jinja2 templates (.j2)
└── workflows_python/      # Python workflow modules (primary, new workflows)
    └── ecommerce/
        └── order_reconciler.py  # Example: 4-step order reconciliation
```

### The 7 Agents

| Agent | Code | Purpose | Input | Output |
|-------|------|---------|-------|--------|
| **A1 Classifier** | `classifier.py` | Classify document type via 5-tier chain: DB cache → enrichment metadata → FastFit → keyword → LLM | document_id | `{category, confidence}` |
| **A2 Extractor** | `extractor.py` | Extract entities + fields, structure via Groq JSON. Loads up to `AGENT_EXTRACTOR_MAX_CHUNKS` (default 50) per doc, cached in state | document_id, schema | `{entities, form_fields, structured_data}` |
| **A3 CrossReferencer** | `cross_referencer.py` | Cross-reference against external data. Supports `source: "dot_path"` (default, reads from extractor output) and `source: "rag_metadata"` (reads entities from chunk metadata, used by novel workflows) | reference_pack_names | `{matches, discrepancies}` |
| **A4 Checklist** | `checklist.py` | Evaluate compliance checklist | document_id, checklist | `{items, pass_rate}` |
| **A5 Generator** | `generator.py` | Produce formatted output via Jinja2 + LLM. Supports `structured_json` format with 15 typed section components + graceful fallback. Metadata-aware mode: `_aggregate_chunk_metadata()`, `_load_schema_hint()`, `_format_schema_for_prompt()`, `workflow_intent` + `ref_pack_context` variable injection | template, format | `{content, format, structured_sections?}` |
| **A7 Retriever** | `retriever.py` | RAG search (multi-query parallel). **min_score safety net**: when all chunks score below `min_score` after reranking, progressive relaxation: try 50% threshold → top-5 fallback. Default `min_score=0.3` (configurable via `agent_retriever_min_score` setting) | queries, top_k | `{_rag_context}` |
| **A8 Connector** | `integrations/connectors/agent.py` | Import content from or send messages to connected third-party apps (Google Drive, Notion, Slack) via Nango OAuth proxy. Two actions: `import` (fetch content → add to workflow state as `connector_content`) and `send` (render Jinja2 template with state → post to provider, e.g., Slack `chat.postMessage`). Auth handled entirely by Nango — agent never sees tokens | connector, action, query/channel | `{connector_content}` or `{send_result}` |

### Reference Packs (A3 CrossReferencer Data Source)

Agent A3 cross-references extracted data against authoritative external databases stored in a separate Qdrant collection (`ref_global`, 1536-dim OpenAI embeddings, COSINE). Global (not tenant-scoped) — shared across all orgs.

**Ingestion status** (as of Feb 15, 2026):

| Pack | Source | Vectors | Status |
|------|--------|---------|--------|
| **ICD-10** | CMS.gov | 23,467 | Ingested |
| **FDA Drugs** | openFDA API | 12,858 | Ingested |
| **CFR Real Estate** | eCFR (Title 24) | 5,143 | Ingested |
| **NAICS** | Census.gov | 2,122 | Ingested |
| **OpenStax** | openstax.org | 457 | Ingested |
| **State Disclosures** | Curated (50 states) | 51 | Ingested |
| **US Tax Code** | Cornell LII | 38 | Ingested |
| **LOINC** | Regenstrief JSON | 50 | Ingested |
| **RxNorm** | NLM RxNav REST API | 28,752 | Ingested |
| **SNOMED CT** | NLM UMLS (RF2 ZIP) | ~350K est | NOT ingested (needs UMLS auth) |

**Total ingested**: 72,938 vectors across 9 packs. SNOMED CT pending (requires free NLM UMLS account for download).

**Files**:
- `backend/scripts/ingest_ref_packs.py` — CLI ingestion script (`--packs snomed_ct rxnorm loinc --verify`)
- `backend/app/features/agents/reference/pack_store.py` — `RefPackStore` (queries `ref_global`)
- `backend/app/features/agents/reference/collection_setup.py` — Idempotent collection creation
- `backend/app/features/agents/reference/registry_defaults.py` — 10-pack metadata registry
- `backend/app/features/agents/reference/null_store.py` — `NullRefPackStore` (graceful fallback)
- `backend/app/features/agents/reference/fetchers/` — 10 fetcher implementations (all follow `BaseFetcher` ABC)

**DI wiring**: `get_ref_pack_store()` in `dependencies.py` returns singleton `RefPackStore`. Falls back to `NullRefPackStore` if Qdrant connection fails. A3 gets no matches but doesn't crash.

### Document Readiness Wait (Feb 15, 2026)

Before workflows execute, the orchestrator polls document processing status to ensure documents are fully indexed and enriched. This prevents the A1 Classifier from getting empty/partial data.

**File**: `backend/app/features/agents/utils/document_readiness.py`

```python
readiness = await await_documents_ready(
    document_ids=["doc-1", "doc-2"],
    org_id="org-1",
    db_context_factory=get_async_db_context,
    max_wait_seconds=120,   # configurable via settings
    poll_interval_seconds=3.0,
)
# readiness.ready_ids, .failed_ids, .pending_ids, .timed_out, .wait_time_ms
```

- Each poll iteration opens a **fresh DB session** (avoids background task session corruption)
- Documents reaching COMPLETED/FAILED are removed from poll set (early exit when all resolved)
- Graceful degradation: on timeout, workflow proceeds with whatever data is available
- Wired into `service.py:run_execution()` before orchestrator call

**Configuration**:
- `agent_doc_wait_max_seconds`: int (default 120, 0 = skip wait)
- `agent_doc_wait_poll_interval`: float (default 3.0)

### Document Classification — 5-Tier Chain (Feb 15, 2026)

**File**: `backend/app/features/intelligence/service.py:classify_document()`

```
DB cache → Enrichment metadata → FastFit → Keyword matching → LLM fallback
```

| Tier | Method | Latency | Categories | Feature Flag |
|------|--------|---------|------------|-------------|
| 1. DB cache | Prior classification lookup | ~1ms | All 15 | Always on |
| 2. **Enrichment** | NER entity scoring matrix | ~1ms | 9 (medical, financial, legal, contract, invoice, receipt, resume, report, technical) | `ENABLE_ENRICHMENT_CLASSIFICATION` (default: True) |
| 3. **FastFit** | Few-shot token-level contrastive classifier (BAAI/bge-small-en-v1.5, 82.2% F1 on real docs) | ~16ms | All 15 | `ENABLE_FASTFIT_CLASSIFICATION` (enabled on Docker + Railway) |
| 4. Keyword | Substring pattern matching | ~1ms | 6 (medical, invoice, contract, receipt, legal, report) | Always on |
| 5. LLM | Groq LLM classification | ~500ms | All 15 | Always on (fallback) |

**Enrichment Classifier** (`backend/app/features/intelligence/extractors/enrichment_classifier.py`):
- Scores each category against a weighted matrix of entity signals from chunk `metadata_json`
- Entity signals: `weight × min(count, 10)` (capped to prevent skew)
- Boolean signals: `weight × 1.0` if True
- Derived signals: `meta_numerical_density_high` (True when avg density > 0.1)
- Confidence: `top_score / sum_of_all_scores` (normalized)
- Returns `None` if below `min_confidence` (0.35) or `min_entity_count` (3) → falls through to next tier
- `aggregate_chunk_metadata()`: merges metadata across chunks (case-insensitive entity dedup, OR booleans, avg numerics)

**Configuration**:
- `ENABLE_ENRICHMENT_CLASSIFICATION`: bool (default True)
- `ENRICHMENT_CLASSIFIER_MIN_CONFIDENCE`: float (default 0.35)
- `ENRICHMENT_CLASSIFIER_MIN_ENTITIES`: int (default 3)

**FastFit Training** (`backend/scripts/train_fastfit_classifier.py`):
- Trains on 97 real benchmark documents from `benchmark_data/_extracted_cache.json`
- **Trained model**: `backend/models/doc_classifier_fastfit/` (~120MB, hosted on private HuggingFace repo `kkharry/leepi-models/doc_classifier_fastfit/`). Base: `BAAI/bge-small-en-v1.5` (384-dim). 82.2% F1 on real docs (vs SetFit v2: 6.7% F1). 33x faster training (29s vs 948s), 2.5x faster inference (16ms vs 41ms). Dockerfile downloads model files via `curl` with `HF_TOKEN` env var at runtime.

### Natural Language Workflow Generation (Feb 16, 2026)

**File**: `backend/app/features/agents/generation.py`

Users describe what they want in plain English → LLM (Groq 70B) generates a valid `WorkflowDefinition` JSON → auto-executes via the generate-and-run pipeline (RunPanel UX). **Visual builder fully removed** (Feb 20): React Flow (`@xyflow/react`) canvas editor completely deleted — all component files, canvas-only store state/methods, package dependency, and canvas-only backend endpoints (`PATCH /custom/{id}`, `POST /custom/validate`) removed. The ONLY workflow creation path is now NL-LLM generation via the AI prompt bar.

```
POST /api/v1/workflows/generate
{
    "prompt": "Analyze patient records, extract vitals, cross-reference medications...",
    "vertical_hint": "healthcare"   // optional
}
→ { "definition": {...}, "reasoning": "...", "validation": {...} }
```

**Architecture**: `WorkflowGenerationService` — stateless, takes `ILLMProvider`, calls `generate()` with system prompt containing agent types (A1-A5, A7, conditionally A8), verticals, reference packs, section types, and intent-aware few-shot examples. `WorkflowIntentRouter` classifies user prompt into 12 intents (compare/summarize/extract/analyze/study/timeline/general/presentation/report/creative/transcribe/review) and injects intent-specific rules + examples into the system prompt via `{{intent_rules}}` / `{{intent_example}}` placeholders. **A8 ConnectorAgent** docs are **conditionally included** based on `settings.enable_connectors` — when disabled, connector agent table row, pipeline patterns, and rule suffix are stripped from prompts via template placeholders (`{{connector_agent_docs}}`, `{{connector_pipeline_docs}}`, `{{connector_rule_suffix}}`). Post-processing safety net also strips any LLM-generated connector steps from definitions when connectors disabled. Default `min_score` in all prompt examples lowered from 0.5→0.3 (Feb 21). Parses JSON from code fences or raw output. Retries once on parse failure with error feedback. Validates via Pydantic `WorkflowDefinition` schema.

**Frontend flow**: Prompt bar on `/workflows` landing (2-tab layout: Templates | Tools) → "Generate & Run" button → `POST /workflows/generate-and-run` → inline results view with SmartCardRenderer output → "Back" / "Run Again" buttons. 20 backend pre-built workflows hidden from catalog via `HIDDEN_WORKFLOWS` set (10 curated frontend templates visible). Custom workflows served via dedicated sidebar, not mixed into catalog. `cleanDisplayName()` converts `snake_case` → Title Case for consistent card naming. No visual builder — NL-LLM generation is the only workflow creation path.

**Configuration**:
- `enable_workflow_generation`: bool (default True)
- `workflow_generation_max_retries`: int (default 1, 0-3)
- `enable_metadata_aware_generation`: bool (default True) — controls novel workflow pipeline mode
- `agent_retriever_min_score`: float (default 0.3, range 0.0–1.0) — default minimum relevance score for retriever chunk filtering. Chunks scoring below this after reranking are discarded. Safety net: when ALL chunks fall below threshold, progressive relaxation (50% threshold → top-5 fallback) prevents zero-context generation

**Tests**: 17 backend unit tests + 6 frontend tests + 10 retriever safety net tests. E2E agent: `test_agent_nl_workflows.py`.

### Metadata-Aware Novel Workflows — Phase 19 (Feb 17, 2026)

Novel NL-generated workflows now produce rich structured output instead of empty `{"sections": []}`. When `enable_metadata_aware_generation=True` (default), the NL generator uses `METADATA_AWARE_SYSTEM_PROMPT` which constrains pipelines to lean 2-step (retriever→generator) or 3-step (retriever→cross_referencer→generator) architectures.

**Key innovations**:
- **Dynamic discovery**: Ref packs (10) and extraction schemas (30) are auto-discovered at runtime via `_build_ref_pack_list()` and `_build_schema_list()`. Adding a new pack or schema requires zero prompt changes
- **Chunk metadata reuse**: `_aggregate_chunk_metadata()` collects entities, keywords, and boolean flags from pre-computed upload-time NER metadata — no extractor agent needed
- **Cross-referencer `rag_metadata` mode**: New `source: "rag_metadata"` reads entities directly from `_rag_context.chunks[].metadata.entities_{type}` instead of extractor output
- **Schema-guided generation**: `_load_schema_hint()` + `_format_schema_for_prompt()` inject JSON schema field definitions into the generator prompt
- **Workflow intent**: Generator receives the user's original request as `{{ workflow_intent }}` in its Jinja2 prompt
- **Spell correction**: User prompt is spell-corrected via `get_query_spell_corrector()` (~10ms) before NL generation

**Pipeline flow**:
```
User prompt → SpellCorrect → NL Generator (Groq 70B)
  → WorkflowDefinition: { retriever → generator } or { retriever → cross_referencer → generator }
  → Retriever: fetches chunks WITH pre-computed metadata
  → [Cross-referencer: reads entities from chunk metadata → queries ref_global Qdrant]
  → Generator: Jinja2 template with workflow_intent + rag_context + metadata_summary + ref_pack_context + schema_context
  → Structured JSON sections (header, table, key_value, metric, list, text, etc.)
```

**Files**: `generation.py` (+~120 lines), `cross_referencer.py` (+~40 lines), `generator.py` (+~160 lines), `settings.py` (+3 lines)

**E2E verification**: `test_agent_novel_workflows.py` — 3/3 PASS (recipes→43-item shopping list, podcast→5-topic analysis, travel→15-day itinerary with $11,618 budget). 34 new unit tests, 1319 total agent tests.

### Intent-Aware Workflow Generation — Phases 21–22 (Feb 17–18, 2026)

`WorkflowIntentRouter` in `generation_intents.py` classifies user prompts into 12 intent categories, then injects intent-specific rules and examples into the LLM system prompt. Same hybrid pattern as RAG `QueryRouter` — rule-based keyword matching (~0ms) with priority ordering.

**12 Intents** (priority order):
| Intent | Keywords | Recommended Sections | Strategy |
|--------|----------|---------------------|----------|
| `compare` | compare, contrast, difference, vs, pros and cons | table, key_value, metric, chart_bar | Side-by-side comparison |
| `summarize` | summarize, overview, brief, highlights | text, key_value, list, metric | Concise synthesis |
| `extract` | extract, list all, find all, identify, pull out | table, key_value, list | Structured extraction |
| `analyze` | analyze, investigate, deep dive, examine | metric, chart_bar, key_value, table | Deep analysis |
| `study` | flashcard, quiz, study, learn, vocabulary | flashcard, quiz, list, text | Educational materials |
| `timeline` | timeline, chronological, history, milestones | timeline, table, text | Time-based ordering |
| `presentation` | slide, deck, pptx, powerpoint, pitch, keynote | header, text, key_value, list, metric, chart_bar | Slide-style output |
| `report` | report, briefing, whitepaper, audit, evaluation | header, text, table, key_value, metric, citation | Formal document |
| `creative` | write, create, draft, compose, brainstorm, story | header, text, list | Open-ended generation |
| `transcribe` | transcribe, transcript, caption, podcast, meeting notes | header, text, timeline, key_value, list | Audio/video processing |
| `review` | review, critique, feedback, proofread, grade | header, text, checklist, metric, key_value, alert | Content evaluation |
| `general` | (fallback — permissive) | all 15 types available | LLM chooses freely |

**Architecture**: `WorkflowIntentRouter.classify(prompt)` pre-compiles regex patterns for each intent's keywords with `\b` word boundaries (prevents substring collisions like "rate" matching "generate"). Counts matches per intent, returns `WorkflowIntent` dataclass with `name`, `confidence`, `rules` (injected into LLM prompt), `example` (JSON few-shot), `recommended_sections`, `reasoning`.

**Dynamic prompt injection**: `METADATA_AWARE_BASE_PROMPT` contains `{{intent_rules}}` and `{{intent_example}}` placeholders. `WorkflowGenerationService.generate()` classifies the user prompt → replaces placeholders with intent-specific content. This replaced the static 4-example `METADATA_AWARE_SYSTEM_PROMPT`.

**Permissive general fallback** (Phase 22): The `general` intent gives the LLM complete freedom over section type selection — all 15 section types listed as available, rules say "match the output to what was requested." This ensures any prompt the router doesn't specifically recognize still gets context-appropriate output instead of generic analysis.

**Additional fixes in Phase 21**:
1. **Frontend camelCase fix**: `GenerateAndRunResponse` interface used snake_case fields — API client auto-transforms to camelCase. Fixed `executionId`, `customWorkflowId`, `workflowName` in `workflow-api.ts` + `workflow-builder-store.ts` (now slimmed — server state migrated to TanStack Query hooks Feb 23)
2. **Generator config enforcement**: Both `/generate` and `/generate-and-run` endpoints post-process definitions with `setdefault()` — ensures `use_rag_context=true`, `template="metadata_aware"`, `format="structured_json"` on generator steps
3. **FALLBACK_PROMPT Jinja2 fix**: `{data_summary}` (Python format) → `{{ data_summary }}` (Jinja2). Added `data_summary` variable to `_build_variables()`

**Files**: `generation_intents.py` (~450 lines, 12 intents), `generation.py` (refactored prompt), `generator.py` (Jinja2 fix + data_summary), `router.py` (config enforcement + PPTX export endpoint), `workflow-api.ts` (camelCase + `exportPptx()`), `workflow-builder-store.ts` (camelCase)

### PPTX Export — Phase 22 (Feb 18, 2026)

`PptxGenerator` in `export/pptx_generator.py` converts structured JSON sections (from workflow execution results) to PowerPoint slides. Each of the 15 section types has a dedicated handler method. Feature-flagged via `enable_pptx_export` (default: True).

**Section → Slide mapping**:
| Section Type | Slide Layout |
|-------------|-------------|
| `header` | Title slide (large centered text + optional subtitle) |
| `text` | Content slide with body text |
| `key_value` | Two-column layout (key/value pairs) |
| `table` | Table shape (headers + rows) |
| `metric` | Big number centered slide |
| `list` | Bullet point slide |
| `checklist` | Check/cross marks with labels |
| `alert` | Colored warning slide |
| `timeline` | Sequential date/event entries |
| `flashcard` | Q&A pairs |
| `quiz` | Multiple choice questions |
| `citation` | Reference list |
| `chart_bar/pie/line` | python-pptx chart shapes |

**Branded template**: Leepi.ai colors — orange accent `#F97316`, dark background `#1A1A2E`, white text on title bars.

**API endpoint**: `GET /workflows/executions/{execution_id}/export/pptx` → `StreamingResponse` with `application/vnd.openxmlformats-officedocument.presentationml.presentation` content type.

**Frontend**: "Download PPTX" button in `ResultDisplay` component (blob download pattern via `workflowApi.exportPptx()`). Shown when `executionId` exists and sections are present.

### Output Quality Fixes (Feb 16, 2026)

Critical fixes to the structured JSON output pipeline that resolved broken LLM-generated sections across ALL 20+ workflows.

**Root cause**: `extract_json_from_llm_response()` in `structured_output.py` only handled JSON objects (`{...}`), not arrays (`[...]`). Since `_generate_llm_sections()` asks the LLM to return an array of sections, and the LLM typically wraps it in markdown fences (` ```json [...] ``` `), the extraction failed at every stage. All LLM-sourced sections fell through to `_default_data_for_type()`, producing N/A metrics, empty checklists, and placeholder charts.

**Fixes applied**:
1. **`structured_output.py`** — `extract_json_from_llm_response()` now handles `[` in all 3 extraction cases (direct JSON, markdown fences, substring extraction)
2. **`checklist.py`** — Replaced raw `json.loads()` with `extract_json_from_llm_response()` helper (same markdown fence issue caused `evaluator_unavailable` in checklist results)
3. **`generator.py`** — Added `k.replace("_", " ").title()` formatting to key_value labels and table headers (raw dict keys showed `invoice_number` instead of `Invoice Number`)
4. **`data-table-section.tsx`** — Removed `uppercase` CSS class, added `.replace(/_/g, ' ')` fallback for remaining snake_case headers
5. **`builder-landing.tsx`** — Added Download JSON and Download TXT buttons using Blob-based browser download. `_buildTextExport()` helper converts structured sections to human-readable plain text

**E2E verification**: `test_agent_workflow_results.py` — tests all 20 workflows against live Docker backend with real LLM calls. Validates structured section quality (N/A metrics, empty checklists, empty charts, snake_case labels, placeholder alerts, empty content). Generates styled HTML report showing rendered sections per workflow. **Result**: 18/20 PASS (2 minor LLM content gaps in resume_analyzer and lease_analyzer).

### BaseAgent Shared Behavior

All agents inherit from `BaseAgent` which provides:
- **Tenacity retry**: 4 attempts, exponential backoff (1s → 10s), jitter (0-2s)
- **Prompt guard**: Injection detection on queries
- **Circuit breaker**: Records success/failure
- **Step timeout**: `asyncio.wait_for()` per step
- **Retry targets**: `LLMRateLimitError`, `asyncio.TimeoutError`

### JSON Workflow Example (Legacy Path)

```yaml
name: patient_summary
vertical: healthcare
description: Summarize patient records into a structured clinical summary
rag_config:
  enabled: true
  top_k: 15
  rerank: true
  min_score: 0.3
  context_max_tokens: 6000
steps:
  - agent: classifier
    name: classify_record
    transitions:
      - default: retrieve_context
  - agent: retriever
    name: retrieve_context
    config:
      queries:
        - "patient demographics and history"
        - "clinical findings diagnoses medications"
      top_k: 15
      scope: document_ids
    transitions:
      - default: extract_patient_data
  - agent: extractor
    name: extract_patient_data
    config:
      schema: patient_demographics
      use_rag_context: true
    transitions:
      - default: generate_summary
  - agent: generator
    name: generate_summary
    config:
      template: patient_summary
      format: structured_json    # Produces typed sections → SmartCardRenderer
      use_rag_context: true
```

### Python Workflow Example (Primary Path)

```python
# backend/app/features/agents/workflows_python/ecommerce/order_reconciler.py

WORKFLOW_META = {
    "name": "order_reconciler",
    "vertical": "ecommerce",
    "description": "Extract order data from documents and generate a reconciliation report",
    "step_count": 4,
}

def build_graph(registry, branch_engine, circuit_breaker, step_timeout=30, checkpointer=None):
    """Build the order_reconciler LangGraph StateGraph."""
    graph = StateGraph(LangGraphWorkflowState)

    graph.add_node("classify_document", make_agent_node(agent=registry.get("classifier"), ...))
    graph.add_node("extract_order_data", make_agent_node(agent=registry.get("extractor"), ...))
    graph.add_node("cross_reference", make_agent_node(agent=registry.get("cross_referencer"), ...))
    graph.add_node("generate_report", make_agent_node(agent=registry.get("generator"), ...))

    graph.add_edge(START, "classify_document")
    graph.add_edge("classify_document", "extract_order_data")
    graph.add_edge("extract_order_data", "cross_reference")
    graph.add_edge("cross_reference", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile(checkpointer=checkpointer)
```

### Quota & Concurrency

**WorkflowQuotaManager** (Redis):
- Key: `leepi:workflow_quota:{org_id}:{YYYY-MM}`
- Atomic `INCR` + monthly TTL
- **Fail-open**: Allow execution if Redis is down

| Tier | Monthly Limit | Concurrent |
|------|--------------|------------|
| FREE | 3 | 1 |
| STARTER | 50 | 2 |
| PRO | 500 | 5 |
| BUSINESS | Unlimited | 10 |

### Workflow API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/workflows` | List workflows (by vertical) |
| POST | `/api/v1/workflows/execute` | Start execution (202 Accepted) |
| GET | `/api/v1/workflows/executions/{id}` | Get execution detail |
| GET | `/api/v1/workflows/executions` | List executions (paginated) |
| GET | `/api/v1/workflows/quota` | Get remaining quota |
| POST | `/api/v1/workflows/executions/{id}/cancel` | Cancel execution |
| POST | `/api/v1/workflows/triage/{document_id}` | Auto-classify |

### DI Wiring (Phase 7 — Real Dependencies)

**File**: `backend/app/features/agents/dependencies.py`

All dependencies are real (no AsyncMock stubs):
- **LLM**: Groq via `get_llm_provider()` (**singleton cache** by `(provider, mode, model)` — same config returns same `httpx.AsyncClient` for TCP reuse)
- **DB**: PostgreSQL via `AsyncSessionLocal`
- **Search**: Qdrant via `get_search_service()`
- **Cache**: Redis via `get_cache()` (**singleton** — single shared connection pool `max_connections=50`)
- **Intelligence**: Real `IntelligenceService` (with stub fallback)
- **RAG**: Real `AgentRetrieverAdapter` (with stub fallback)
- **Orchestrator**: `WorkflowOrchestrator` (default) or `LangGraphOrchestrator` (if `use_langgraph_engine=True`) — selected by `settings.use_langgraph_engine` flag in `dependencies.py`
- **WorkflowRegistry**: Singleton via `get_workflow_registry()`. Merges `PythonWorkflowLoader` (discovers `workflows_python/`) + `WorkflowDefinitionParser` (parses JSON from `workflows/`) + `CustomWorkflowRepository` (user-created, on-demand via `compile_from_definition_dict()`). Graph dependencies (`set_graph_deps()`) wired lazily in `get_workflow_service()`
- **CustomWorkflowRepository**: Per-request scoped (takes `db` session). CRUD + soft delete for user-created workflow definitions. Wired in `get_workflow_service()`

**Background task isolation**: `run_workflow_background()` creates an isolated `AsyncSession` per execution to prevent session corruption.

### Configuration Settings (Phase 9 — Externalized Knobs)

All orchestrator safety rail knobs are externalized to `settings.py` via the same DI Hub pattern used by the RAG pipeline (40 knobs). Components accept constructor args with defaults; `dependencies.py` reads `get_settings()` and wires.

| Setting | Default | Range | Env Var | Description |
|---------|---------|-------|---------|-------------|
| `agent_circuit_breaker_failure_threshold` | 3 | 1–50 | `AGENT_CIRCUIT_BREAKER_FAILURE_THRESHOLD` | Consecutive LLM failures before opening circuit breaker |
| `agent_circuit_breaker_recovery_seconds` | 60 | 1–600 | `AGENT_CIRCUIT_BREAKER_RECOVERY_SECONDS` | Seconds before probing LLM after circuit breaker opens |
| `agent_workflow_step_timeout` | 30 | 1–300 | `AGENT_WORKFLOW_STEP_TIMEOUT` | Per-step timeout in seconds |
| `agent_workflow_timeout` | 120 | 1–3600 | `AGENT_WORKFLOW_TIMEOUT` | Total workflow timeout in seconds |
| `agent_workflow_max_branch_depth` | 20 | 1–100 | `AGENT_WORKFLOW_MAX_BRANCH_DEPTH` | Maximum branch transitions before aborting |
| `use_langgraph_engine` | False | bool | `USE_LANGGRAPH_ENGINE` | Use LangGraph StateGraph engine instead of custom state machine |

### Structured Completion Logging

The orchestrator emits structured logs at workflow completion/failure with step-level detail:

- **Success**: `workflow_completed workflow_name={name} steps_completed={n} steps_total={total} execution_time_ms={ms} steps=[step1,step2,...]`
- **Failure**: `workflow_failed_summary workflow_name={name} steps_completed={n} steps_total={total} execution_time_ms={ms} steps=[...] error={msg}`

**DB persistence**: `partial_results` (JSON of completed step results on failure) and `result_summary` (compact string like `"3/3 steps: classify, extract, generate"`) are written to `WorkflowExecution` columns on every completion/failure.

**Event bus enrichment**: `workflow_completed` events include `step_names` list and `execution_time_ms` for downstream consumers.

### PostgreSQL Checkpointing (Phase 11)

LangGraph auto-checkpoints after each node via `AsyncPostgresSaver` (psycopg3 connection pool).

- **Singleton pool**: `AsyncConnectionPool(min_size=2, max_size=5)` — tuned for Railway's 100-connection limit
- **Resume**: `graph.ainvoke(None, config={"configurable": {"thread_id": exec_id}})` — None input signals resume from last checkpoint
- **Resumable statuses**: `failed` (retry from last good node), `interrupted` (HITL approval pending)
- **Checkpoint history**: `GET /executions/{id}/checkpoints` — step-by-step audit trail
- **Cleanup scheduler**: Daily asyncio background task, 30-day TTL. Deletes checkpoint_writes, checkpoint_blobs, checkpoints for completed/failed executions older than retention period. Never deletes checkpoints for `interrupted` (HITL-pending) executions. Steady state ~12.5MB vs uncapped growth

### Token Streaming (Phase 12)

Real-time workflow progress via `graph.astream_events(version="v2")` mapped to WebSocket messages.

- **WorkflowStreamHandler**: Iterates `astream_events`, maps to normalized events (`step_start`, `step_complete`, `token`, `done`, `error`)
- **Event filtering**: Only emits events for known step names, filters internal LangGraph machinery (`__start__`, `__end__`, serialization)
- **WebSocket protocol**: `connected → step_start → token* → step_complete → ... → done`
  - `{"type": "connected", "execution_id": "..."}`
  - `{"type": "step_start", "step": "classify"}`
  - `{"type": "token", "content": "The document..."}`
  - `{"type": "step_complete", "step": "classify", "result": {...}}`
  - `{"type": "done", "result": {...}, "execution_time_ms": 1234}`
  - `{"type": "error", "message": "..."}`
- **Client messages**: `{"type": "ping"}` → pong keepalive, `{"type": "cancel"}` → cancel execution

### Human-in-the-Loop Approval Gates (Phase 13)

YAML workflows can include approval gate steps that pause execution for human review.

- **YAML config**: `type: approval_gate` with `config.prompt` and `config.timeout_hours`
- **Mechanism**: `interrupt(payload)` pauses graph, checkpoints state, sets execution status to `interrupted`
- **Resume**: `Command(resume={"approved": bool, "feedback": str})` continues or terminates
- **API endpoints**:
  - `POST /executions/{id}/approve` — submit approval/rejection
  - `GET /executions/{id}/approval-status` — check if awaiting approval
- **Interrupt payload**: `{type: "approval_required", step, prompt, timeout_hours, context: {steps_completed, step_names, results_summary}}`

### LangGraph API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/executions/{id}/resume` | Resume failed/interrupted execution from checkpoint |
| `GET` | `/executions/{id}/checkpoints` | List checkpoint history (audit trail) |
| `POST` | `/executions/{id}/approve` | Submit HITL approval/rejection |
| `GET` | `/executions/{id}/approval-status` | Check if awaiting approval |

### Structured JSON Output (Phase 15)

Generator Agent (A5) supports a `structured_json` output format that produces typed section arrays instead of raw markdown. The frontend `SmartCardRenderer` dispatches each section to a dedicated React component for styled output.

#### Backend Pipeline

```
Generator._execute_impl()  →  detects format == "structured_json"
  → _generate_structured_json(full_prompt, template_name, vertical, use_rag)
      1. System message: STRUCTURED_OUTPUT_SYSTEM_PROMPT (structured_prompt.py)
      2. If use_rag_context: append RAG grounding instruction
      3. User message: rendered Jinja2 template with upstream state
      4. LLM call: self._llm.generate([system_msg, user_msg])
      5. extract_json_from_llm_response(raw_text)  — handles fences, preamble, clean JSON
      6. validate_structured_output(json_str)        — Pydantic (StructuredOutput model)
      7. Success → {content, structured_sections, format: "structured_json", llm_enhanced: True}
      8. Failure → wrap_as_text_section(raw_content) → single text section fallback
```

**Files**:
| File | Lines | Purpose |
|------|-------|---------|
| `core/structured_output.py` | ~230 | `OutputSection` + `StructuredOutput` Pydantic models, `SECTION_TYPES` frozenset, `REQUIRED_DATA_KEYS` dict, `extract_json_from_llm_response()`, `validate_structured_output()`, `wrap_as_text_section()` |
| `core/structured_prompt.py` | ~100 | `STRUCTURED_OUTPUT_SYSTEM_PROMPT` (full schema + section type catalog + examples), `SECTION_TYPE_CATALOG`, `STRUCTURED_OUTPUT_RAG_GROUNDING` |
| `settings.py` | +5 | `ENABLE_STRUCTURED_OUTPUT` feature flag (default: `True`) |

#### 12 Section Types

| Type | Data Shape | Used By |
|------|-----------|---------|
| `header` | `{content, severity?}` | Executive summaries, patient overviews |
| `text` | `{content}` | Narrative paragraphs (rendered with ReactMarkdown + remarkGfm) |
| `key_value` | `{items: [{label, value, highlight?}], columns?}` | Demographics, lease terms, invoice fields |
| `table` | `{headers, rows, highlight_rows?, footer?}` | Medications, expenses, comparables |
| `metric` | `{value, label, unit?, trend?: {direction, delta}}` | Pass rates, totals, compliance scores |
| `list` | `{style: ordered\|unordered\|checklist, items: [{text, icon?}]}` | Diagnoses, recommendations, action items |
| `alert` | `{variant: info\|warning\|success\|error, message, details?}` | Allergy alerts, drug interactions, risk flags |
| `checklist` | `{pass_rate, total, passed, items: [{requirement, passed, category?}]}` | Compliance checks, lease clause review |
| `timeline` | `{events: [{date, title, description?, status?}]}` | Title chain, discharge plan, milestone timeline |
| `flashcard` | `{cards: [{question, answer, topic?}]}` | Study flashcards (interactive flip animation) |
| `quiz` | `{questions: [{question, choices, correct_answer, explanation?}]}` | Quiz sets (MCQ with answer reveal) |
| `citation` | `{entries: [{formatted, style?, raw?}]}` | Bibliography, references, paper citations |

#### Frontend Components

```
frontend/src/components/workflows/
├── smart-card-renderer.tsx       # SECTION_COMPONENTS registry → sorts by order → wraps in error boundary
├── section-error-boundary.tsx    # Per-section React class error boundary
└── sections/
    ├── types.ts                  # SectionProps + 12 per-type data interfaces (HeaderData, TableData, etc.)
    ├── index.ts                  # Barrel export
    ├── header-section.tsx        # Card + CardTitle + optional severity Badge
    ├── text-section.tsx          # Card + ReactMarkdown + remarkGfm + prose styling
    ├── key-value-section.tsx     # CSS grid layout, configurable columns, optional highlight border
    ├── data-table-section.tsx    # Table/TableHeader/TableBody/TableRow/TableCell + row highlighting + footer
    ├── metric-section.tsx        # Large number display + TrendingUp/TrendingDown icons
    ├── list-section.tsx          # Ordered/unordered/checklist + icon mapping (CheckCircle2, XCircle, etc.)
    ├── alert-section.tsx         # 4 color variants with icons (AlertTriangle, Info, CheckCircle2, XCircle)
    ├── checklist-section.tsx     # Progress bar + pass/fail items + pass rate % + color thresholds
    ├── timeline-section.tsx      # Vertical line with dots + date/title/description/status
    ├── flashcard-section.tsx     # Interactive flip cards with useState, prev/next navigation
    ├── quiz-section.tsx          # MCQ choice selection, reveal answer, correct/incorrect indicators
    └── citation-section.tsx      # Hanging indent citations, copy-to-clipboard button, style badge
```

**Integration**: `SmartCardRenderer` is the top-priority render path in both `WorkflowResultCard` and `WorkflowHistoryDetail`. When no structured sections exist, the UI shows only the final generator step's markdown content (not intermediate steps). `workflow-store.ts` extracts `structuredSections` from the generator step in checkpoint state during `pollExecution()`. (Note: As of Feb 23, workflow server state (templates, quota, executions) is migrated to TanStack Query hooks in `hooks/queries/use-workflows.ts` + `hooks/mutations/use-workflow-mutations.ts`. `workflow-store.ts` retains only client state: `selectedVertical`, `executionStatus`, polling.) **Performance (Feb 24)**: 5 recharts-heavy sections (`MetricSection`, `ChecklistSection`, `BarChartSection`, `PieChartSection`, `LineChartSection`) are loaded via `next/dynamic` with `{ ssr: false }` — only fetched when the section type is present in the output. 10 lightweight sections remain static imports.

#### Migrated Workflows

5 pilot workflows set `"format": "structured_json"` in their generator step config:
1. `healthcare/patient_summary.json`
2. `real_estate/lease_analyzer.json`
3. `personal/invoice_processor.json`
4. `research/literature_review.json`
5. `student/study_guide.json`

Remaining 20 workflows use `"format": "markdown"` and render via ReactMarkdown. Fully backward-compatible.

#### Tests (63 new)

- **Backend** (48): `test_structured_output.py` (29 — OutputSection, StructuredOutput, extract/validate/wrap), `test_generator_structured.py` (19 — generation, fallback, RAG, backward compat)
- **Frontend** (15): `smart-card-renderer.test.tsx` (rendering, ordering, unknown types, empty arrays, title/subtitle)

---

## 13. Chat API

**Base Path**: `/api/v1/chat`

**Authentication**: Real JWT auth via `identity.auth.dependencies.get_current_user`. **Mar 5 fix (C1)**: Chat module was the ONLY business module using raw `X-User-Id`/`X-Org-Id` headers instead of JWT — `chat/dependencies.py` now imports real JWT auth. Previously, anyone could access any user's chat sessions by spoofing headers. 34 endpoints affected.

### Core Models

**ChatSession**: title, document_ids, collection_ids, status (active/archived/deleted), message_count, total_tokens_used, is_pinned

**ChatMessage**: session_id, role (user/assistant/system), content, rag_query_id, citations, confidence_score, reasoning, suggested_questions, feedback_rating

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/config` | Chat UI config — confidence thresholds (no auth) |
| POST | `/sessions` | Create chat session |
| GET | `/sessions` | List sessions (paginated) |
| GET | `/sessions/{id}` | Get session |
| PATCH | `/sessions/{id}` | Update session |
| DELETE | `/sessions/{id}` | Soft delete session |
| POST | `/sessions/{id}/messages` | Send message (triggers RAG) |
| GET | `/sessions/{id}/messages` | Get message history |
| POST | `/messages/{id}/feedback` | Submit feedback (±1, rate-limited 10/min) |
| POST | `/sessions/{id}/export` | Export (JSON/markdown/PDF) |
| GET | `/stats` | Chat statistics |
| WS | `/ws/{client_id}` | WebSocket real-time chat (Feb 17: 403 fix; Feb 23: document scoping fix — `document_ids` extracted from payload with session fallback) |

### Message Flow

```
User sends message → POST /sessions/{id}/messages
    │
    ├─▶ Load chat history from SessionHistoryBuffer
    ├─▶ Rewrite query (if history exists)
    ├─▶ Execute RAG pipeline (full flow from Section 2)
    ├─▶ Store message + RAG response
    ├─▶ Append to history buffer
    └─▶ Return MessageResponse (citations, confidence, suggestions)
```

### Inline Attachment → RAG Scoping

Users can attach files/URLs directly in the chat input (Perplexity-style). All 4 paths capture document IDs and scope RAG queries:

1. **Upload file** → `POST /documents/` → `mutateAsync` captures `document_id` in attachment state
2. **Paste URL/YouTube** → `POST /documents/from-url` → `mutateAsync` captures `document_id`
3. **Select from library** → `DocumentSelectorModal` sets `selectedDocumentIds` in chat store
4. **Import from connector** → `ConnectorFilePicker.onImported` merges `documentIds` into `selectedDocumentIds`
5. `attachedDocumentIds` auto-merge into `selectedDocumentIds` immediately via `useEffect` in `useChatOrchestration` — source count badge updates as soon as upload completes (no need to wait for send). Send-time merge in `handleSend` remains as safety net
6. Backend WS handler extracts `document_ids` from payload (with session-level fallback) → passes to `RAGQueryRequest`
7. Attachments clear after message sent (selected docs persist)

**Document scoping fix (Feb 23):** Previously the WS handler ignored `document_ids` entirely (REST path worked). File uploads also used fire-and-forget `mutate` instead of `mutateAsync`, losing the document ID. Connector imports had no `onImported` callback wired. All 3 bugs fixed.

Frontend components: `useFileAttachment` hook, `AttachmentMenu`, `AttachmentChips`, `InlineDropzone`.

### Confidence-Aware Rendering

The chat UI adapts message rendering based on the RAG response's `confidence_score`:

| Tier | Condition | UI |
|------|-----------|-----|
| `no_results` | `score < 0.3` | NoResultsCard — amber card with action buttons (Upload, Web Search, Rephrase) |
| `low` | `0.3 ≤ score < 0.6` | Subtle gray footer ("Answer may have limited source coverage") + SuggestedQuestions pills |
| `normal` | `score ≥ 0.6` | Standard message bubble |

**Citation floor guard (Mar 21)**: `_calculate_confidence()` in both `simple.py` and `sub_question.py` ensures `confidence >= 0.3` when `citation_count > 0`. Responses with citations can never be classified as "no_results" — they matched sources by definition. Frontend `getConfidenceTier()` mirrors this: `no_results` tier requires `sourcesCount === 0` on both REST and WS paths.

**Thresholds** are configurable via `CHAT_CONFIDENCE_NO_RESULTS_THRESHOLD` and `CHAT_CONFIDENCE_LOW_THRESHOLD` env vars in `settings.py`. Frontend fetches via `GET /chat/config` on mount.

**WS streaming gap**: The WebSocket streaming path sets `confidence_score=None` (RAG streaming doesn't compute it). The frontend falls back to pattern matching on the response text + citation count heuristics.

### WebSocket 403 Fix (Feb 17)

**Problem**: ALL WebSocket connections returned HTTP 403 Forbidden. Root cause: `get_llm_provider(**kwargs)` in `backend/app/platform/llm/factory.py` has `**kwargs`. When used via `Depends(get_llm_provider)` on the WS endpoint, FastAPI interprets `**kwargs` as a required query parameter named `kwargs`. WebSocket clients don't send query params, so FastAPI fires `WebSocketRequestValidationError` → close code 1008 (Policy Violation) → uvicorn translates to HTTP 403.

**Fix**: `_get_ws_llm_provider()` wrapper in `backend/app/business/chat/router.py` calls `get_llm_provider()` without `**kwargs`. Changed `Depends(get_llm_provider)` → `Depends(_get_ws_llm_provider)` on the WS endpoint.

**Rule**: NEVER use `**kwargs` in any function passed to `Depends()` for WebSocket endpoints. FastAPI treats `**kwargs` as a required query parameter.

### WebSocket Document Scoping Fix (Feb 23)

**Problem**: The WS handler in `websocket.py` created `RAGQueryRequest` without extracting `document_ids` from the WS payload. The REST path (`service.py`) correctly used `request.document_ids`, but the WS streaming path (primary chat path) had zero document scoping — all queries searched the entire corpus regardless of user selection.

**Fix** (3 lines in `_handle_message`):
1. `payload_doc_ids = payload.get("document_ids")` — extract from WS message
2. `effective_doc_ids = payload_doc_ids or (chat_session.document_ids if chat_session else None) or []` — session fallback
3. `RAGQueryRequest(document_ids=effective_doc_ids if effective_doc_ids else None)` — pass to RAG pipeline (`None` = search everything)

**No-selection case**: When no documents are selected, frontend omits `document_ids` → `payload.get("document_ids")` returns `None` → `effective_doc_ids = []` → `None` passed to RAG → searches everything (correct default).

### Performance Optimizations (Feb 17)

**1. Raw ASGI Logging Middleware**: `RequestLoggingMiddleware` rewritten from Starlette `BaseHTTPMiddleware` to raw ASGI. `BaseHTTPMiddleware.dispatch()` buffers the entire response body via `call_next()` (8-15ms overhead per request). The raw ASGI version uses a `send_wrapper` to capture status + content-length from `http.response.start` without buffering. Also skips health/docs/metrics endpoints and non-HTTP scopes (WebSocket, lifespan passthrough).

**2. Dedup List + Count DB Queries**: 5 sequential list+count pairs across Chat and Research modules merged into single methods returning `Tuple[List[T], int]`. Each pair shared identical WHERE conditions but executed as separate queries (~5-20ms wasted per pair). Now uses `_build_*_conditions()` helpers for DRY condition reuse. Matches existing codebase pattern from `DocumentRepository.list()`.

Affected repos: `ChatSessionRepo`, `ChatMessageRepo`, `ResearchSessionRepo`, `ResearchMessageRepo`, `ResearchReportRepo`. All callers updated to unpack `(items, total)` tuples.

### Feedback System

**Unified binary feedback** via `POST /messages/{id}/feedback`:
- Rating: `1` (thumbs up), `-1` (thumbs down), `0` (retract)
- Optional text feedback (max 1000 chars)
- **4 security barriers**: assistant-role check, session ownership, HTML sanitization, rate limit (10/min)

---

## 14. Research API

**Base Path**: `/api/v1/research`

### Core Models

**ResearchSession**: title, document_ids, web_search_enabled, web_search_weight (0.3 default), status

**ResearchMessage**: query, response, sources (RAG + web), rag_citations, web_results, confidence_score, chart_spec

**ResearchReport**: session_id, format (PDF), summary, file_path (R2), generation_time_ms

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/sessions` | Create research session |
| GET | `/sessions` | List sessions (paginated) |
| GET | `/sessions/{id}` | Get session |
| POST | `/sessions/{id}/query` | Execute research query |
| GET | `/sessions/{id}/messages` | Get message history |
| POST | `/sessions/{id}/charts/request` | Generate chart |
| POST | `/sessions/{id}/report/generate` | Generate PDF report |
| GET | `/sessions/{id}/report/download` | Download PDF |
| POST | `/reports/auto-generate` | Auto-generate report |
| GET | `/reports/report-limits` | Tier-based limits |
| GET | `/stats` | Research statistics |

### Research Query Pipeline

```
POST /sessions/{id}/query
    │
    ├─▶ RAG retrieval from scoped documents
    ├─▶ Web search via DuckDuckGo (if enabled)
    ├─▶ Result fusion (weighted merge, web_search_weight=0.3)
    ├─▶ LLM response generation (with all sources)
    └─▶ Clear source attribution (type, title, url, snippet)
```

### Auto-Report Generation

```
POST /reports/auto-generate
    │
    ├─▶ Create research session
    ├─▶ Generate template queries + LLM queries
    ├─▶ Execute all queries through RAG pipeline
    ├─▶ Produce executive summary
    └─▶ Compile PDF via WeasyPrint (HTML/CSS → PDF)
```

Tier limits enforced via `get_tier_context_async()`.

---

## 15. Document Processing Pipeline

### Upload → Index Flow

```
POST /documents (upload)
    │
    ├─▶ Validate (file type, extension, magic bytes — file_validator.py)
    ├─▶ Validate (file size ≤ tier max_upload_size_mb)
    ├─▶ Validate (total docs < tier max_documents)
    ├─▶ Validate (storage used + file_size ≤ tier storage_limit_bytes)
    ├─▶ Validate (content hash SHA-256 dedup — no exact duplicates within org)
    ├─▶ Daily upload cap check (Redis upload_daily:{org_id}:{date})
    ├─▶ Store file (local / Cloudflare R2)
    ├─▶ Create Document record (status=PENDING, content_hash stored)
    │
    └─▶ Background Task: process()
        ├─▶ PDF extraction (5-tier fallback, OCR-aware routing)
        │   ├─ DocLing+Tesseract OCR (FREE, primary — TesseractOcrOptions, force_full_page_ocr for scanned)
        │   ├─ PyMuPDF (FREE, 90%+ accuracy, text-based PDFs)
        │   ├─ pdfplumber (FREE, good tables)
        │   ├─ LlamaParse ($0.003/page, STARTER+ tiers, supports OCR)
        │   └─ VisionOCR GPT-4o ($0.01/page, STARTER+ tiers, highest quality scanned PDF extraction)
        │
        ├─▶ Office extraction (DOCX/PPTX/XLSX — DocLing primary)
        │   ├─ DocLing (always tried first for modern Office, feature-flagged)
        │   ├─ Fallback on DocLing failure: python-docx / openpyxl / python-pptx
        │   └─ Legacy binary (.doc/.xls/.ppt) + ODF (.odt/.ods/.odp): legacy only
        │
        ├─▶ Audio extraction (AudioProcessor, feature-flagged)
        │   └─ WhisperTranscriptionService → transcript + metadata (duration, language)
        │
        ├─▶ Video extraction (VideoProcessor, feature-flagged)
        │   ├─ ffmpeg → audio track → Whisper transcription
        │   └─ ffmpeg → keyframes → GPT-4o vision captioning
        │
        ├─▶ Quick Tools (Studio > Tools tab — reuses same processors)
        │   ├─ PDF→Text: PDFProcessor with DocLing OCR (same 5-tier fallback as upload)
        │   ├─ Image→Text: ImageProcessor (Tesseract OCR)
        │   └─ Audio→Text: AudioProcessor (Whisper API)
        │
        ├─▶ Per-document page count limit (max_pages_per_document per tier — Free=150, Starter=1000, Pro=5000, Business=unlimited)
        │
        ├─▶ Vision captioning (feature-flagged, after PDF/image extraction)
        │   └─ Images with bytes → Pillow PNG conversion (unsupported formats) → VisionCaptionService (GPT-4o) → captions in ExtractedContent
        │
        ├─▶ get_full_text() merges text + tables (TABLE_START/TABLE_END markers) + vision captions
        │
        ├─▶ Table-preserving format (Feb 23)
        │   ├─ TableContent.as_text → row-linearized key-value ("Header: Value" per line)
        │   ├─ Each row: "--- Row N ---" + header:value pairs (column semantics survive chunking)
        │   ├─ None/empty cells filtered out (not "None" strings)
        │   └─ Tables wrapped with <TABLE_START>/<TABLE_END> markers for chunker detection
        │
        ├─▶ Chunking (V2 two-stage, table-aware)
        │   ├─ Parent chunks: 1200 chars, 200 overlap
        │   ├─ Child chunks: 300 chars, 50 overlap
        │   ├─ Table regions: split at row boundaries (never mid-row)
        │   ├─ Table caption prepended to every chunk for context
        │   ├─ Table chunks tagged chunk_type="table" in metadata + DB
        │   ├─ Section header propagation (Mar 3, feature-flagged: rag_section_header_propagation)
        │   │   ├─ Detects ALL-CAPS (8-120 chars), markdown ##/###, [Section:] tags
        │   │   ├─ Prepends [Section: HEADER] to chunks within each section
        │   │   ├─ Binary search on sorted header positions for O(log n) lookup
        │   │   ├─ Filters: single-word, $-lines, >3 numeric tokens, TABLE regions
        │   │   └─ Self-reinforcing for two-stage: child chunks detect parent [Section:]
        │   └─ Parallel pdfplumber (Mar 3, feature-flagged: DOCLING_PDFPLUMBER_PARALLEL)
        │       ├─ Always runs pdfplumber alongside DocLing for PDFs
        │       ├─ Jaccard dedup on cell sets (threshold 0.5, same-page only)
        │       └─ DocLing tables first, unique pdfplumber tables appended
        │
        ├─▶ TWO-PHASE DEFERRED ENRICHMENT (Feb 27, feature-flagged: ENABLE_DEFERRED_ENRICHMENT)
        │
        │   ══ PHASE 1 (SYNC, 3-5s) — _index_chunks() ══════════════════
        │   ├─ OpenAI embeddings (1536 dims)
        │   ├─ Qdrant upsert (vectors + base metadata)
        │   │   └─ asyncio.wait_for(timeout=QDRANT_UPSERT_TIMEOUT_SECONDS, default 60s)
        │   ├─ PostgreSQL insert (chunks, no enrichment metadata yet)
        │   └─ → Returns IndexResult(point_ids=[...], enrichment_metadata=[])
        │   └─ → Document marked COMPLETED — search available immediately
        │
        │   ══ CELERY DISPATCH (non-blocking, Mar 6) ═══════════════════
        │   └─ classify_document_task.delay(doc_id, org_id, user_id, sample_text)
        │      → FastFit classification on Celery worker (solo pool, zero SIGSEGV)
        │      → Saves to document_classifications table
        │      → Feature-flagged: ENABLE_AUTO_CLASSIFICATION + ENABLE_FASTFIT_CLASSIFICATION
        │
        │   ══ PHASE 2 (BACKGROUND — _run_deferred_enrichment) ══════════
        │   ├─ Isolated DB session via get_async_db_context()
        │   ├─ Supervised task via _create_supervised_task(timeout=600s)
        │   │
        │   ├─ 1. NER Enrichment (6-model domain chain, parallel)
        │   │   ├─ _enrich_chunks(chunks)
        │   │   ├─ YAKE Hybrid keywords (NER entities + noun chunks + YAKE_Smart, ~5ms)
        │   │   └─ sm + 5 domain models (~55 entity types, ~24ms/chunk, 1seq+5par threading)
        │   │
        │   ├─ 2. PG Metadata Update (sa_update + session.flush per chunk)
        │   │
        │   ├─ 3. Qdrant Payload Merge
        │   │   └─ _update_qdrant_payloads() — sync client + asyncio.to_thread()
        │   │      set_payload(key="metadata") merges into nested metadata dict
        │   │      Preserves base fields (document_id, org_id, chunk_index, etc.)
        │   │
        │   └─ 4. Knowledge Graph Sync (PG-only inline + async Neo4j task)
        │       └─ _run_kg_sync_pg_only() → sync_neo4j_for_document.apply_async(countdown=5)
        │          Neo4j sync decoupled: separate Celery task, 3 retries, Beat sweep every 15min
        │          KGSyncStatus table tracks PENDING/SYNCED/FAILED/ABANDONED per document
        │          **Mar 14 fix**: reset_neo4j_store() before each task (event loop rebind)
        │          + connect_with_retry(db_url) in _update_sync_status/_sweep (was missing)
        │
        │   NOTE: FastFit classification on Celery worker (SetFit replaced Mar 11)
        │   _classify_early() and _save_classification() removed from deferred enrichment.
        │   NER uses 6-model domain chain with parallel ThreadPoolExecutor
        │
        │   ══ CELERY WORKER FULL ENRICHMENT (Mar 7 — enrich_document_task) ═══
        │   │   Same pipeline as Phase 2, but runs entirely on Celery worker:
        │   │   load chunks (asyncpg) → 6-model NER chain+YAKE (pipeline.enrich_batch) →
        │   │   PG executemany → Qdrant batch_update_points → KG sync
        │   │
        │   │   DISPATCH TIMING (Mar 8 fix): apply_async() fires AFTER session.commit()
        │   │   (was before → 50% of docs got no enrichment due to race condition).
        │   │   Safety net: self.retry() with jitter on no_chunks (5/10/15s base + 0-50% jitter,
        │   │   max_retries=3). Prevents thundering herd on concurrent uploads.
        │   │
        │   │   DB CONNECTION RETRY (Mar 8): asyncpg.connect() wrapped with tenacity retry
        │   │   (3 attempts, exponential backoff 1→2→10s) via connect_with_retry() in
        │   │   platform/queue/db_connect.py. Handles Railway DNS resolution failures.
        │   │   Applied to all 4 asyncpg.connect() sites (enrichment + maintenance).
        │   │
        │   │   NER batching (Mar 8): spaCy nlp.pipe() replaces per-chunk nlp() calls.
        │   │   Sub-batched (ENRICHMENT_SUB_BATCH_SIZE, default 20). ~2-3x NER speedup.
        │   │   Fallback to per-chunk extract() if adapter lacks extract_batch.
        │   │
        │   │   Per-step structured logging (Mar 7):
        │   │   ├─ enrichment_step_pipeline_completed: chunk_count, entity_count, keyword_count, elapsed_ms
        │   │   ├─ enrichment_step_pg_completed: update_count, elapsed_ms
        │   │   ├─ enrichment_step_qdrant_completed: operation_count, elapsed_ms
        │   │   └─ deferred_enrichment_completed: full breakdown (enrich_ms, pg_update_ms, qdrant_merge_ms, kg_sync_ms, total_ms)
        │   │
        │   │   Celery signal handlers (signals.py, Mar 7):
        │   │   ├─ worker_ready → setup_logging() (was NEVER called — all task logs silently dropped)
        │   │   ├─ task_prerun → bind_context(task_id, task_name, doc_id, org_id)
        │   │   ├─ task_postrun → log completion + clear_context()
        │   │   ├─ task_failure → log error with exception + clear_context()
        │   │   └─ task_retry → log warning with reason + retry count
        │   │
        │   │   YAKE Hybrid keywords: pure Python (yake>=0.4.8), no model download needed.
        │   │   └─ Replaced KeyBERT (33s/doc, 200MB RAM) → YAKE Hybrid (~5ms, ~1MB). Mar 8.
        │
        ├─▶ Document Intelligence (BACKGROUND — asyncio.create_task, non-blocking)
        │   └─ DocumentIntelligenceService: isolated DB session via get_async_db_context()
        │       → improved chunk sampling (first 3 + last 2 full + 20 middle @ 500 chars, 12K cap)
        │       → extractive-constrained LLM (Groq 70B, "ONLY facts that appear verbatim")
        │       → JSON parse → auto_summary + detected_vertical + document_type
        │       → Timeout: document_summary_timeout_seconds=60s (was 30s, increased Mar 7 for Groq cold starts)
        │       → Summary Grounding (SummaryGroundingService, Groq 8B LLM judge)
        │         Verifies claims against source chunks, strips hallucinated numbers/names
        │       → Written to Document model (used by workflows, classification, RAG headers)
        │
        │   ══ LEGACY SYNC PATH (ENABLE_DEFERRED_ENRICHMENT=False) ══════
        │   ├─ Parallel enrichment+embedding via asyncio.gather in _index_chunks
        │   ├─ 6-model domain chain NER (~55 entity types, parallel)
        │   ├─ YAKE Hybrid keywords (NER + noun chunks + YAKE_Smart)
        │   ├─ OpenAI embeddings (1536 dims)
        │   ├─ PG metadata flush + Qdrant upsert + KG inline
        │   ├─ Auto-classification (FastFit, feature-flagged)
        │   │   └─ 5-tier chain: DB cache → Enrichment → FastFit → Keyword → LLM
        │   └─ Returns IndexResult(point_ids=[...], enrichment_metadata=[...])
        │
        └─▶ Structured Logs
            ├─ doc_processing_timing: extraction_ms, chunking_ms, indexing_ms (Phase 1 only when deferred)
            ├─ enrichment_step_pipeline_completed: chunk_count, entity_count, keyword_count, elapsed_ms (Mar 7)
            ├─ enrichment_step_pg_completed: update_count, elapsed_ms (Mar 7)
            ├─ enrichment_step_qdrant_completed: operation_count, elapsed_ms (Mar 7)
            ├─ deferred_enrichment_completed: enrich_ms, pg_update_ms, qdrant_merge_ms, kg_sync_ms, total_ms
            └─ Celery task lifecycle: task_started, task_completed, task_failed, task_retrying (Mar 7, via signals.py)
```

### DocLing + OCR Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `ENABLE_DOCLING_EXTRACTION` | `True` | Feature flag — enables DocLing for PDF + Office |
| `DOCLING_OCR_ENABLED` | `True` | OCR for scanned PDFs/images (Tesseract backend) |
| `DOCLING_TABLE_MODE` | `"fast"` | `"fast"` (heuristic, 0.4-1.7s/table) or `"accurate"` (TableFormer ML, 2-6s/table) |
| `DOCLING_NUM_THREADS` | `4` | Parallel model inference threads for DocLing |
| `DOCLING_OCR_BATCH_SIZE` | `4` | Pages processed per OCR/layout batch |
| `DOCLING_OFFICE_COMPLEXITY_THRESHOLD` | `1` | Score threshold (retained for metrics/logging, no longer gates routing) |
| `CONVERTER_IDLE_TTL` | `300` | Seconds before cached `DocumentConverter` is released from memory (~500MB) |
| `enable_vision_ocr` | `False` | Enable GPT-4o Vision OCR for scanned PDFs (paid fallback) |
| `vision_ocr_max_pages` | `50` | Max pages per document for Vision OCR |
| `vision_ocr_dpi` | `150` | DPI for PDF page rendering (higher = better OCR, more tokens) |

### Deferred Enrichment Configuration (Feb 27)

| Setting | Default | Description |
|---------|---------|-------------|
| `ENABLE_DEFERRED_ENRICHMENT` | `True` | Two-phase pipeline: Phase 1 embed+Qdrant (sync), Phase 2 enrich (background) |
| `DEFERRED_ENRICHMENT_TIMEOUT_SECONDS` | `600` | Max time for background Phase 2 supervised task |
| `KG_INLINE_TIMEOUT_SECONDS` | `30` | Max time for KG `incremental_update()` — prevents Neo4j DNS hang. Result includes per-phase timing: `resolve_ms`, `create_ms`, `links_ms`, `edges_ms`, `total_ms` (Mar 13 fix) |
| `QDRANT_UPSERT_TIMEOUT_SECONDS` | `60` | Max time for `add_with_embeddings()` executor call |
| `NER_MODELS` | `en_core_web_sm,...` | 6-model domain chain (sm + 5 domain). Parallel via ThreadPoolExecutor |
| `document_summary_timeout_seconds` | `60` | Max time for Document Intelligence LLM call (was 30s, increased Mar 7 for Groq cold starts) |

**Key files**:
- `backend/app/business/documents/service.py` — `_index_chunks()` (Phase 1), `IndexResult` dataclass. Phase 2 enrichment dispatched to Celery via `enrich_document_task.apply_async()`
- `backend/app/platform/queue/enrichment_tasks.py` — Celery tasks `classify_document_task` (FastFit) + `enrich_document_task` (NER+YAKE+PG+Qdrant+KG). Per-step structured logging (Mar 7). Lives in `platform.queue` to avoid transitive FastAPI import from `business.documents.__init__.py`
- `backend/app/platform/queue/signals.py` — Celery signal handlers: `worker_ready` (init structlog), `task_prerun` (bind context), `task_postrun`/`task_failure`/`task_retry` (lifecycle logging). **Critical**: without this, Celery worker has ZERO application logs (Mar 7 fix)
- `backend/app/platform/queue/celery_app.py` — Celery app instance, Beat schedule, queue routing, signal handler registration (`import signals`)
- `backend/app/features/intelligence/extractors/pipeline.py` — NER enrichment pipeline, `enrich_batch()` method
- `backend/app/features/intelligence/extractors/multi_model_ner.py` — 6-model parallel NER with ThreadPoolExecutor + DOMAIN_ALLOWED_TYPES
- `backend/app/main.py` — `add_with_embeddings()` timeout wrapper, `faulthandler.dump_traceback_later(timeout=300, repeat=False)` (was 90s/repeat=True, flooding Railway logs — Mar 7 fix). Warmup loads 2 models: DocLing (cached singleton), spaCy `en_core_web_sm` (13MB, query router). NER/FastFit/Cross-Encoder NOT loaded on API (enrichment+classification on celery-worker, reranking on reranker-worker)
- `backend/Dockerfile.worker` — 5 domain NER models + `en_core_web_sm` downloaded at build time via `HF_TOKEN`. YAKE is pure Python (no model download needed)
- `backend/app/platform/config/settings.py` — 5 enrichment settings + `document_summary_timeout_seconds` (30→60s Mar 7)
- `backend/requirements.worker.txt` — Slim deps (~1.4GB). Includes transitive deps: `tenacity`, `fastapi`, `starlette`, `slowapi`, `email-validator`, `PyJWT`, `passlib[bcrypt]`, `bcrypt` (needed by enrichment import chains via KG → auth)

**Celery Worker Environment Variables** (Railway `celery-worker` service — SEPARATE from backend, must be set independently):

| Env Var | Required For | Notes |
|---------|-------------|-------|
| `DATABASE_URL` | PG enrichment updates (asyncpg) | Same as backend |
| `CELERY_BROKER_URL` | Redis broker | `redis://...@redis.railway.internal:6379/1` |
| `CELERY_RESULT_BACKEND` | Redis results | `redis://...@redis.railway.internal:6379/2` |
| `QDRANT_URL` | Qdrant payload merge | Same as backend |
| `QDRANT_API_KEY` | Qdrant auth | Same as backend — **403 if missing** |
| `NEO4J_URI` | KG entity sync | Same as backend |
| `NEO4J_PASSWORD` | KG auth | Same as backend |
| `NEO4J_USERNAME` | KG auth | `neo4j` |
| `NEO4J_DATABASE` | KG database | `neo4j` |
| `OPENAI_API_KEY` | KG embedding resolution | Same as backend |
| `GROQ_API_KEY` | Settings validation | Same as backend |
| `SECRET_KEY` | Settings validation | Same as backend |
| `NER_MODELS` | NER model names (comma-separated) | `en_core_web_sm,en_leepi_medical_md,...` |
| `ENABLE_DEFERRED_ENRICHMENT` | Enrichment feature flag | `true` |
| `ENABLE_KNOWLEDGE_GRAPH` | KG sync flag | `true` |
| `ENABLE_SPACY_NER` | NER extraction | `true` |
| `ENABLE_KEYWORD_EXTRACTION` | YAKE Hybrid keywords | `true` |
| `ENABLE_FASTFIT_CLASSIFICATION` | FastFit classification | `true` |
| `HF_TOKEN` | Build arg — model download | Same as backend |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME` | R2 cleanup in purge | Same as backend |

**CRITICAL**: Setting an env var on the backend does NOT set it on celery-worker. Each Railway service has its own env vars. Missing `QDRANT_API_KEY` causes silent 403 on Qdrant merge. Missing `NEO4J_*` causes KG sync to silently skip.

**Production results** (Railway, 122KB Wikipedia article, 693 chunks):
- Phase 1: embed_ms=1426, qdrant_ms=1440, **total=4.2s to COMPLETED** (was stuck forever)
- Phase 2: enrich_ms=28933, qdrant_merge_ms=15524, kg_sync_ms=31461, total=76.7s (classify moved to Celery)
- KG timeout fired at 30s (Neo4j DNS unreachable) — previously hung indefinitely

**Post-Deployment Bug Fixes (Mar 7)** — 5 bugs found via `verify_pipeline.py --env prod` (Keywords=0, Summary/Vertical null):

| Bug | Severity | Root Cause | Fix |
|-----|----------|-----------|-----|
| Zero worker logging | CRITICAL | `setup_logging()` only called in `main.py` (FastAPI startup), never in Celery worker → all `logger.info()`/`error()` calls silently dropped | New `signals.py` — `worker_ready` signal calls `setup_logging()`, `task_prerun` binds structured context |
| Faulthandler log flood | HIGH | `dump_traceback_later(timeout=90, repeat=True)` dumps ~160 lines of thread stacks every 90s → floods Railway ~500 line log buffer → all app logs invisible | `timeout=300, repeat=False` (one-shot only, `faulthandler.enable()` still catches SIGSEGV) |
| Keywords=0 | HIGH | `all-MiniLM-L6-v2` sentence-transformers model not pre-downloaded in `Dockerfile.worker` → runtime download fails → `KeywordExtractor._load_failed=True` → returns `[]` silently | Added `RUN python -c "SentenceTransformer('all-MiniLM-L6-v2')"` to Dockerfile.worker |
| Intelligence timeout | MEDIUM | `document_summary_timeout_seconds=30` too short for Groq LLM cold starts → `asyncio.TimeoutError` caught silently → Summary/Vertical stay null | Default increased 30→60s |
| No per-step visibility | MEDIUM | Only final `deferred_enrichment_completed` log in enrichment tasks, no step breakdown for diagnosing which step fails | 3 new per-step logs: pipeline, PG, Qdrant — each with timing + counts |
| Enrichment 0/N chunks | CRITICAL | `requirements.worker.txt` missing `tenacity` (needed by `openai_provider.py` via `extractors/__init__.py` import chain) and `fastapi` (needed by `knowledge_graph/dependencies.py` module-level `from fastapi import Depends`). `_load_module_direct()` bypasses target `__init__.py` but loaded module's regular imports still trigger parent package chains. Task catches error silently → writes empty `{}` metadata → Celery status=SUCCESS | Added `tenacity>=8.0.0`, `fastapi>=0.100.0`, `starlette>=0.27.0` to `requirements.worker.txt` |
| KG email-validator | HIGH | `_load_module_direct("dependencies.py")` → auth models → pydantic `EmailStr` → `email-validator` not installed → `ImportError` → partial module load poisons `sys.modules` cache → all subsequent KG sync calls get `AttributeError: no attribute 'build_kg_service'` | Added `email-validator>=2.0.0` to `requirements.worker.txt` |
| KG PyJWT + passlib | HIGH | After email-validator fix, next import in chain fails: `auth/utils.py` → `import jwt` + `from passlib.context import CryptContext` → `ModuleNotFoundError: No module named 'jwt'` | Added `PyJWT>=2.8.0`, `passlib[bcrypt]>=1.7.4`, `bcrypt==3.2.2` to `requirements.worker.txt` |
| `_load_module_direct` cache poisoning | HIGH | Module registered in `sys.modules` BEFORE `exec_module`. If exec fails, partially-loaded module stays cached. Next call returns broken module (cache hit) | Wrap exec in try/except, pop from `sys.modules` on failure. 3 TDD tests |
| Qdrant API key truncated | HIGH | `QDRANT_API_KEY` on celery-worker was 33 chars (truncated) vs 100 chars on backend → 403 Forbidden on all payload merge ops | Fixed via `railway variables set` with correct full key |
| Keywords=0 in verify | LOW | Pipeline stores `meta_keywords`, verify script checked `keywords`/`key_phrases` → never found | Added `meta_keywords` to verify script lookup chain |
| KG event loop mismatch | MEDIUM | After all dep fixes resolved, KG sync fails with `got Future attached to a different loop`. `build_kg_service()` creates Neo4j async driver bound to one event loop, but `_run_kg_sync()` uses `asyncio.run()` which creates a new loop. Driver connection pool is loop-bound | **FIXED (Mar 10)** — replaced `get_async_db_context()` (module-level engine) with task-local `create_async_engine(poolclass=NullPool)` scoped to `asyncio.run()` loop. 7 TDD tests |
| Neo4j sync decoupled bugs (2) | HIGH | 1) `_update_sync_status()` and `_sweep_pending_syncs_async()` called `connect_with_retry()` without `db_url` → `TypeError`. 2) Neo4j `AsyncGraphDatabase.driver()` singleton binds `asyncio.Condition` to parent loop, breaks when `asyncio.run()` creates new loop per Celery task → `RuntimeError: AsyncCondition bound to different event loop`. 1,336 failures on 609-doc upload, only 200/609 synced | **FIXED (Mar 14)** — Pass `db_url` to both call sites. Add `reset_neo4j_store()` to clear singleton before each task. 7 new tests |

**Deployment timeline** (all 4 rounds, Mar 7):
- Round 1 (`bef5230`): +tenacity, +fastapi, +starlette → enrichment pipeline starts working
- Round 2 (`b7bb7c0`): +slowapi, +13 env vars → Qdrant merge + NER + keywords all working
- Round 3 (`bb83aec`): +email-validator, cache poisoning fix, keyword fix → KG import chain progresses
- Round 4 (`03e1b37`): +PyJWT, +passlib, +bcrypt → KG import chain fully resolved, hits event loop bug

**Final production status** (9 PASS, 5 WARN, 1 SKIP → Mar 10 fix: KG sync FIXED): NER (209 entities), YAKE Hybrid keywords, FastFit classification (replaced SetFit Mar 11), PG batch update, Qdrant payload merge — all fully operational. KG sync event loop mismatch fixed (Mar 10) — task-local `create_async_engine(poolclass=NullPool)` replaces module-level engine. Full KG service preserved (3-tier entity resolution, PMI edges, Neo4j sync).

Tests: 9 signal handler tests (`test_signals.py`) + 5+3 per-step/cache tests (`test_enrichment_tasks.py`) = 17 new. 83 total (42 queue + 41 maintenance), all GREEN.

**OCR Routing** (`_route_ocr()` in `pipeline.py`):
- When `characteristics.expected_features["requires_ocr"]` is True, routes to OCR-capable engines only
- Sorted by cost: DocLing ($0) → LlamaParse ($0.003/pg) → VisionOCR ($0.01/pg)
- Falls back to standard routing if no OCR engines available
- Scanned PDF detection: `DocumentClassifier.analyze()` → `text_density < 50` → `requires_ocr=True`

**Vision OCR Tier Limits**:
- FREE: disabled
- STARTER: 10 pages max
- PRO: 50 pages max
- BUSINESS: 200 pages max

**Key files**:
- `backend/app/business/documents/processors/universal_processor.py` — `DoclingEngine`, `VisionOCREngine` adapters
- `backend/app/business/documents/processors/pdf_processor.py` — `_docling_extract_sync()` with `TesseractOcrOptions`, `ThreadedPdfPipelineOptions` (parallel batch processing), `AcceleratorOptions` (multi-thread model inference). **Converter cache (Feb 27)**: `DocumentConverter` (~500MB ML models) cached as module-level singleton — `_get_or_create_converter()` with config-key `(ocr_enabled, table_mode, num_threads)`, `_build_converter()` extracted, `threading.Lock` wraps creation + `convert()` (DocLing NOT thread-safe — GitHub #115, #1191, #1256), 300s idle TTL timer (`_CONVERTER_IDLE_TTL`), `release_docling_converter()` for shutdown. Before: ~97s/14pg (reload every call). After (warm): ~5-10s. **IMPORTANT**: `PdfFormatOption` must be imported from `docling.document_converter` (NOT `docling.datamodel.base_models` — moved in DocLing v2). **Hardening (Feb 24)**: `settings = None` init before try (prevents NameError), `convert()` result validation, per-step timing (`convert_ms`/`export_ms`), 4 bare `except: pass` → logged warnings, pipeline setup exception split (ImportError WARNING / Exception ERROR), `table_mode` default aligned to `"fast"`, page_count fallback chain
- `backend/app/business/documents/processors/office_processor.py` — `OfficeProcessor` (DocLing primary, legacy fallback)
- `backend/app/platform/processing/pipeline.py` — `_route_ocr()`, `can_use_vision_ocr()`
- `backend/app/platform/llm/vision_ocr_service.py` — `VisionOCRService` (GPT-4o page rendering)
- `backend/app/business/documents/processors/complexity_scanner.py` — `ComplexityScanner` (metrics only)

### Two-Stage Retrieval (V2)

1. **Search child chunks** (300 chars) — precise semantic matching
2. **Deduplicate by parent_chunk_id** — keep highest-scoring child per parent
3. **Fetch parent chunks** (1200 chars) from PostgreSQL — complete context
4. **Return parent content** to LLM for synthesis

### Query Performance: Selective Relationship Loading

The `Document` model uses `lazy="selectin"` on all 4 relationships (folder, chunks, collections, tags) for async compatibility. This is correct for processing paths that need full document data, but **catastrophic for list views** — loading 20 documents would trigger 2000+ chunk objects to load.

**Fix (Feb 16)**: List and tree queries explicitly suppress expensive loads via `noload()`:
- `repository.list()` — `noload(Document.chunks)` (chunks never displayed in document list)
- `get_tree_by_owner()` — `noload(DocumentCollection.documents)` (folder counts computed client-side)

**Rule**: Any new query that fetches documents for display-only (not processing) should include `noload(Document.chunks)`.

### Document Storage & Cleanup

**`document_chunks` table** is the largest in the database (~55% of total DB size). Each uploaded document generates 10-1000+ chunks depending on size, stored with:
- `content` (Text) — chunk text, avg ~386 chars
- `metadata_json` (JSON) — NER entities, keywords, enrichment data, avg ~193 chars
- `content_hash` (String 64) — SHA256 for deduplication
- Plus position fields, chunking metadata, embedding references

**Soft-delete problem**: When documents are deleted via the API, the delete flow:
1. Deletes Qdrant vectors
2. Deletes chunks from PostgreSQL
3. Deletes file from R2/S3 (`storage_manager.delete_file()`)
4. Soft-deletes the document row (`is_deleted=true`)

If step 2 or 3 fails (network error, timeout), orphan chunks and R2 files remain. The `bulk_delete()` method now logs these failures (was `except Exception: pass` before Feb 20 fix).

**Purge script** (`backend/scripts/purge_deleted_documents.py`):
- Hard-deletes chunks, classifications, timeline entries, KG links for `is_deleted=true` documents
- Deletes R2/S3 files via `S3Storage.delete_object()`
- Hard-deletes document rows
- Runs `VACUUM ANALYZE` on affected tables
- Supports `--dry-run` for preview
- Batched deletes (500/batch) to avoid long transactions

**PostgreSQL VACUUM**:
- `VACUUM` (automatic, no lock): marks dead tuples as reusable — new data fills gaps before table grows
- `VACUUM FULL` (manual, exclusive lock): rewrites table to new file, physically shrinks on disk. Lock duration: 5-10s for typical table sizes
- Run `VACUUM FULL` after large purge operations to reclaim disk space

**Production stats** (Feb 20, post-purge): 500 active documents, 15,268 chunks, `document_chunks` table 22 MB (data) + indexes.

---

## 16. Authentication & Security

### JWT httpOnly Cookies (Feb 10, 2026)

```
Login → Backend sets httpOnly cookies
    │
    ├─ access_token cookie (httpOnly, Secure, path=/api/v1)
    │   └─ max_age = ACCESS_TOKEN_EXPIRE_MINUTES * 60 (default 30 min)
    │
    └─ refresh_token cookie (httpOnly, Secure, path=/api/v1/auth)
        └─ max_age = REFRESH_TOKEN_EXPIRE_DAYS * 24h (default 7 days)
```

**SameSite policy**:
- Production REST API: Cookies are **first-party** (same-origin via Next.js API proxy — see below)
- Production WebSocket: `SameSite=None; Secure` (direct cross-origin connection to Railway)
- Development (localhost): `SameSite=Lax`

**Next.js API Proxy (Feb 19, 2026)**: Chrome blocks third-party cookies between Vercel (`leepi.ai`) and Railway (different eTLD+1). Fix: `next.config.ts` `rewrites()` proxies all `/api/v1/*` requests through the same origin, making auth cookies first-party. `api.ts` uses `baseURL = '/api/v1'` (same-origin). `NEXT_PUBLIC_API_URL` replaced by `NEXT_PUBLIC_BACKEND_URL` (used for rewrite destination + WebSocket direct connection). WebSocket still connects directly to backend — Next.js rewrites don't support WS upgrade.

**Token extraction** (`backend/app/identity/auth/dependencies.py`):
1. Check `Authorization: Bearer <token>` header first
2. Fallback to `access_token` cookie
3. Mobile/API clients can still use headers — backward compatible

**Frontend**: `withCredentials: true` on all API calls, no Authorization header injection, token removed from Zustand state. REST API calls go through `/api/v1` (same-origin, proxied by Next.js). WebSocket connects directly to `NEXT_PUBLIC_BACKEND_URL`. (Note: As of Feb 23, server state is managed via TanStack Query v5 hooks — Zustand stores retain only client-only state like auth tokens, UI selections, and WS streaming flags.)

### CORS Configuration

```python
allow_origins = settings.effective_cors_origins  # Prod-only origins; dev origins merged at runtime
allow_methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
allow_headers = ["Content-Type", "Authorization", "X-Request-ID", "X-User-Id", "X-Org-Id"]
expose_headers = ["X-Total-Count", "X-Request-ID"]
allow_credentials = True
```

Production origins: `leepi.ai` only. Dev origins (`localhost:3000`, `localhost:5173`) merged only when `environment != "production"`.

### Prompt Injection Detection (Feb 17)

`PromptInjectionDetector` (30+ compiled regex patterns) checks all user queries before LLM processing:
- **RAG**: `query()` and `query_stream()` — blocks before spell correction (Step 0)
- **Chat REST**: `send_message()` — blocks before message creation
- **Chat WebSocket**: `_handle_message()` — returns error via WS, no message stored

Threat levels: NONE < LOW < MEDIUM < HIGH < CRITICAL. Queries at HIGH+ are blocked. Patterns cover: instruction overrides, role manipulation, prompt extraction, jailbreak markers, delimiter confusion, context manipulation. **Mar 5 fix (M4)**: All input text normalized via `unicodedata.normalize("NFKC")` before pattern matching — blocks Cyrillic homoglyph bypass (e.g., "іgnore" with Cyrillic "і" that visually matches Latin "i").

### Per-Account Brute Force Protection (Feb 17)

5 failed login attempts per email → 15-minute lockout via Redis (`login_lockout:{email}` key, 900s TTL). Failure counter (`login_failures:{email}`) resets on successful login. Graceful degradation if Redis unavailable.

### Security Headers Middleware (Feb 17)

`SecurityHeadersMiddleware` adds to all responses: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`. Production adds `Strict-Transport-Security: max-age=63072000; includeSubDomains`.

### OAuth State (Feb 17, extended Feb 26)

OAuth CSRF state tokens stored in Redis (`oauth_state:{token}` key, 600s TTL) instead of in-memory dict. Single-use — deleted on validation. **Feb 26**: State now also stores `callback_uri` — the OAuth callback URL derived from the frontend origin. This is needed because behind the Next.js API proxy, `request.url_for()` returns the Railway backend hostname, not the registered frontend origin. The callback URI is recovered from state during token exchange in `handle_callback()`.

### SQL Injection Protection

All queries use SQLAlchemy ORM. 4 admin debug endpoints (dev/staging only) use `text().bindparams()` for parameterized raw SQL.

### Production Hardening (Feb 17, **expanded Mar 5**)

- API docs (`/docs`, `/redoc`, `/openapi.json`) disabled in production
- Admin debug endpoints excluded from router in production
- JWT `SECRET_KEY` validated at startup — production crashes on insecure default
- Bcrypt rounds: 12 (OWASP 2024+ minimum)
- **Mar 5 additions**: (H2) Health endpoint stripped of infrastructure config. (H4) X-Forwarded-For trusted only from private IPs. (H6) Rate limits on password reset + magic link (5-10/min). (M6) Request body size limit 10MB. (M7) Login rate limiter uses async Redis (was blocking event loop with sync calls). (R2) Qdrant retry on all 10 operations. See CLAUDE.md and ENHANCEMENTS.md for the full 22-fix audit

---

## 17. Environment Variables

### Required

| Variable | Description | Example |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection | `postgresql+asyncpg://user:pass@host/db` |
| `REDIS_URL` | Redis connection | `redis://default:pass@host:6379` |
| `QDRANT_URL` | Qdrant Cloud URL | `https://xxx.qdrant.io:6333` |
| `QDRANT_API_KEY` | Qdrant Cloud API key | `abc123...` |
| `GROQ_API_KEY` | Groq LLM API key | `gsk_...` |
| `OPENAI_API_KEY` | OpenAI API key (embeddings) | `sk-...` |
| `SECRET_KEY` | JWT signing key | Random 64-char string |

### LLM Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `groq` | openai, anthropic, groq |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Smart tier model |
| `GROQ_FAST_MODEL` | `llama-3.1-8b-instant` | Utility model (rewriting, expansion, HyDE — no longer used for synthesis) |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model |
| `OPENAI_EMBEDDING_DIMENSIONS` | `1536` | Matryoshka dimension shortening (must match QDRANT_VECTOR_SIZE) |

### RAG Tuning (42 configurable settings)

| Variable | Default | Range | Description |
|----------|---------|-------|-------------|
| `TOP_K_RESULTS` | 10 | - | Chunks to retrieve |
| `RERANK_TOP_K` | 30 | - | Candidates before reranking |
| `HYBRID_SEARCH_SEMANTIC_WEIGHT` | 0.6 | - | Semantic vs BM25 weight |
| `RAG_CONTEXT_MAX_TOKENS` | 4000 | 500-32000 | Context window size |
| `RAG_SYNTHESIZER_TEMPERATURE` | 0.7 | 0.0-2.0 | LLM temperature |
| `RAG_SYNTHESIZER_MAX_TOKENS` | 1000 | 100-8000 | Max response tokens |
| `RAG_SEMANTIC_CACHE_THRESHOLD` | 0.95 | 0.80-1.0 | Cache similarity threshold |
| `RAG_SEMANTIC_CACHE_TTL_HOURS` | 24 | 1-720 | Cache expiration |
| `RAG_AUTO_OPTIMIZE_ENABLED` | True | - | Enable auto-routing |
| `RAG_MAX_HOPS` | 3 | 1-5 | Max multi-hop iterations |
| `RAG_QUERY_EXPANSION_COUNT` | 2 | 0-5 | Expansion variants |
| `RAG_HYDE_TEMPERATURE` | 0.3 | 0.0-1.0 | HyDE generation temp |
| `RERANKER_TYPE` | remote | remote/cohere/none | Reranker selection |
| `COHERE_API_KEY` | - | - | Cohere API key |

| `RAG_SPELL_CORRECTOR_ENABLED` | True | - | Enable pyspellchecker pre-routing |
| `RAG_SPELL_CORRECTOR_DISTANCE` | 2 | 1-3 | Max edit distance (1=strict, 2=balanced, 3=lenient) |

### Summary Grounding Settings (13 settings)

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_SUMMARY_GROUNDING` | True | LLM judge verifies auto_summary at upload time |
| `GROUNDING_MODEL` | `llama-3.1-8b-instant` | LLM model for grounding judge (fast tier) |
| `GROUNDING_TIMEOUT_SECONDS` | 10.0 | Timeout for LLM grounding judge call (1-120s) |
| `GROUNDING_MAX_SOURCE_CHUNKS` | 20 | Max source chunks sent to grounding judge (1-100) |
| `GROUNDING_MAX_TOKENS` | 300 | Max output tokens for grounding judge (50-2000) |
| `DOC_SUMMARY_MIDDLE_EXCERPT_CHARS` | 500 | Max chars per middle chunk excerpt in sampling |
| `RAG_NLI_GROUNDING_ENABLED` | False | NLI model validates summaries at query time (disabled — too expensive on CPU, ~25s cold load) |
| `RAG_NLI_GROUNDING_MODEL` | `cross-encoder/nli-deberta-v3-xsmall` | NLI cross-encoder model |
| `RAG_NLI_GROUNDING_THRESHOLD` | 0.7 | Entailment score threshold (0.0-1.0) |
| `RAG_MULTI_DOC_INCLUDE_SUMMARIES` | True | Include summary in grouped context headers |
| `RAG_EMBED_DOCUMENT_SUMMARIES` | True | Embed summary as Qdrant vector per document |
| `RAG_SUMMARY_SCORE_DISCOUNT` | 0.8 | Score multiplier for summary chunks (0.1-1.0) |
| `RAG_SUMMARY_MAX_DISPLAY_CHARS` | 200 | Max chars for summary in context headers (50-1000) |

See `backend/app/platform/config/settings.py` for all configurable settings with full validation ranges.

### Visual Retrieval Settings (8 settings)

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_VISUAL_RETRIEVAL` | True | Master switch for visual search path in hybrid engine |
| `MODAL_APP_NAME` | `leepi-visual` | Modal app name for visual embedding |
| `MODAL_FUNCTION_NAME` | `ColPaliService` | Modal class name for visual embedding |
| `MODAL_EMBED_TIMEOUT` | 120 | Timeout for Modal GPU embedding calls (seconds) |
| `visual_search_weight` | 0.3 | Weight for visual results in N-way RRF fusion |
| `visual_patches_per_page` | 100 | Max patch vectors kept per page after variance filtering |
| `visual_qdrant_collection` | `documents_visual` | Qdrant collection name for visual vectors |
| `RECREATE_VISUAL_COLLECTION` | False | One-shot flag to recreate visual collection at startup |

**Modal GPU app settings** (`modal_visual/app.py`):
- GPU: T4, `timeout=300`, `scaledown_window=600` (2× timeout to prevent race condition)
- Image: `debian-slim` + CUDA PyTorch + colpali-engine + transformers
- Container idle: 600s before scale-to-zero
- Methods: `embed_pages()` (page images → patch vectors) + `embed_query()` (text → token vectors)

### Document Classification & Workflow Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_ENRICHMENT_CLASSIFICATION` | True | Enrichment metadata classification tier |
| `ENRICHMENT_CLASSIFIER_MIN_CONFIDENCE` | 0.35 | Min confidence to accept enrichment result |
| `ENRICHMENT_CLASSIFIER_MIN_ENTITIES` | 3 | Min entity count for enrichment tier |
| `AGENT_DOC_WAIT_MAX_SECONDS` | 120 | Max wait for documents before workflow (0 = skip) |
| `AGENT_DOC_WAIT_POLL_INTERVAL` | 3.0 | Seconds between status polls |
| `AGENT_EXTRACTOR_MAX_CHUNKS` | 50 | Max chunks A2 Extractor loads per document (5–500). Production: median=4, avg=50, P90=111. 50 covers 82% of docs fully |
| `AGENT_CHECKLIST_MAX_CHUNKS` | 50 | Max chunks A4 Checklist loads per document (5–500). Shares chunk cache with A2 |
| `ENABLE_WORKFLOW_GENERATION` | True | Enable NL-to-workflow generation endpoint |
| `WORKFLOW_GENERATION_MAX_RETRIES` | 1 | Max LLM retry attempts on JSON parse failure (0-3) |

### Storage

| Variable | Default | Description |
|----------|---------|-------------|
| `STORAGE_BACKEND` | `local` | local, s3 |
| `S3_BUCKET` | - | Cloudflare R2 bucket |
| `S3_ENDPOINT_URL` | - | R2 endpoint URL |
| `S3_ACCESS_KEY` | - | R2 access key |
| `S3_SECRET_KEY` | - | R2 secret key |

### Auth & Security

| Variable | Default | Description |
|----------|---------|-------------|
| `ACCESS_TOKEN_EXPIRE_MINUTES` | 30 | JWT access token TTL |
| `REFRESH_TOKEN_EXPIRE_DAYS` | 7 | Refresh token TTL |
| `RATE_LIMIT_ENABLED` | False | Enable rate limiting |
| `GOOGLE_OAUTH_CLIENT_ID` | (empty) | Google OAuth client ID for sign-in |
| `GOOGLE_OAUTH_CLIENT_SECRET` | (empty) | Google OAuth client secret for sign-in |
| `GITHUB_OAUTH_CLIENT_ID` | (empty) | GitHub OAuth client ID for sign-in |
| `GITHUB_OAUTH_CLIENT_SECRET` | (empty) | GitHub OAuth client secret for sign-in |

### Connectors (Nango)

| Variable | Default | Description |
|----------|---------|-------------|
| `ENABLE_CONNECTORS` | False | Enable third-party app connectors |
| `NANGO_SECRET_KEY` | (empty) | Nango API secret key (from `_nango_environments.secret_key` in Nango DB) |
| `NANGO_BASE_URL` | `http://nango-server:3003` | Nango server URL |
| `ENABLE_GOOGLE_DRIVE_CONNECTOR` | False | Enable Google Drive connector |
| `ENABLE_NOTION_CONNECTOR` | False | Enable Notion connector |
| `ENABLE_SLACK_CONNECTOR` | False | Enable Slack connector |
| `NEXT_PUBLIC_NANGO_URL` | (empty) | Frontend env var (Vercel) — Nango server public URL for OAuth popup |

### Observability

| Variable | Default | Description |
|----------|---------|-------------|
| `LANGFUSE_ENABLED` | False | Enable LLM tracing |
| `LANGFUSE_PUBLIC_KEY` | - | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | - | Langfuse secret key |
| `LOG_LEVEL` | INFO | Logging level |

---

## 18. Dependencies

### Core

```
fastapi==0.115.6          uvicorn[standard]==0.34.0
sqlalchemy>=2.0.0         asyncpg>=0.29.0
alembic>=1.13.0           pydantic-settings>=2.7.0
redis>=5.0.0              httpx>=0.28.0
```

### LLM & AI

```
langchain-core>=0.1.0     langchain-openai>=0.1.0
langchain-groq>=0.1.0     cohere>=5.0.0
spacy>=3.7.0              yake>=0.4.8
pyspellchecker>=0.8.0
```

### Vector & Search

```
qdrant-client>=1.7.0      langchain-qdrant>=0.1.0
```

### Document Processing

```
pymupdf>=1.24.0           pdfplumber>=0.11.0
llama-parse>=0.5.0        python-docx==1.1.2
weasyprint>=62.0          jinja2>=3.1.0
docling[tesserocr]>=2.0.0 # PDF + Office extraction + Tesseract OCR (feature-flagged)
# System package: tesseract-ocr tesseract-ocr-eng (in Dockerfile)
```

### Knowledge Graph

```
neo4j>=5.0.0              rapidfuzz>=3.0.0
cachetools>=5.0.0
```

### Workflow Engine (LangGraph)

```
langgraph>=0.2.0
```

### Research

```
duckduckgo-search>=4.0.0  matplotlib>=3.8.0
```

### Observability

```
langfuse>=2.0.0,<3.0.0    structlog>=24.1.0
```

---

## 19. Deployment

### Docker

**Dockerfile**: `backend/Dockerfile`
**Base**: `python:3.11-slim`
**No heavy ML models downloaded at build time**. NER + FastFit run on `celery-worker` only. spaCy `en_core_web_sm` (13MB) downloaded at build time for query router. DocLing loaded at runtime from pip.

**System deps**: `libpq5`, `libcairo2`, `libpango-1.0-0` (WeasyPrint), `fonts-liberation`, `tesseract-ocr`, `tesseract-ocr-eng`, `ffmpeg`

**Startup command**:
```bash
alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'
```

Migrations run on every deploy before the app starts.

**Middleware stack** (order matters — outermost first):
1. `ServerErrorMiddleware` (Starlette default)
2. `TrailingSlashMiddleware` (raw ASGI, redirects `/path` → `/path/`)
3. `RequestLoggingMiddleware` (raw ASGI Feb 17, correlation ID, latency/size logging, skips health/docs/WS)
4. `SecurityHeadersMiddleware` (X-Content-Type-Options, X-Frame-Options, Referrer-Policy, Permissions-Policy, HSTS in production)
5. `CORSMiddleware` (Starlette)
6. `ExceptionMiddleware` (Starlette default)
7. Router (FastAPI)

### Railway (Production — 6 Services, 2 Volumes)

| Service | Type | Purpose |
|---------|------|---------|
| **llm** | Docker (`backend/Dockerfile`) | FastAPI API — 2 models at startup: DocLing (500MB cached singleton), spaCy `en_core_web_sm` (13MB, query router). spaCy downloaded at build time (~13MB). NER, FastFit, Cross-Encoder NOT loaded (enrichment+classification on celery-worker, reranking on reranker-worker) |
| **celery-worker** | Docker (`backend/Dockerfile.worker`) | Celery prefork pool (4 children) + Beat. Enrichment (6-model domain chain NER parallel + YAKE + PG + Qdrant merge + KG), classification (FastFit), maintenance (retention + purge). ~1.2GB image |
| **reranker-worker** | Docker (`reranker_service/Dockerfile`) | Dedicated cross-encoder reranking (`jinaai/jina-reranker-v2-base-multilingual`). Gunicorn ×2 UvicornWorkers with `--preload` CoW model sharing. ~600MB total |
| **Postgres** | Managed database | Shared: `railway` db (app + Alembic) + `nango` db (OAuth tokens, AES-GCM encrypted) |
| **Redis** | Managed cache | DB 0: Nango, DB 1: Celery broker, DB 2: Celery results. Upstash: backend cache (separate) |
| **nango-server** | Docker (`nangohq/nango-server:hosted`) | Self-hosted Nango OAuth — handles popup, token storage/refresh, API proxying for Google Drive, Notion, Slack |

**External services:**
- **Qdrant**: Qdrant Cloud (vector store)
- **Neo4j**: Neo4j Aura Pro (graph DB, optional)
- **Storage**: Cloudflare R2 (S3-compatible)

**Nango OAuth workflow**: Frontend `nango.auth()` → Nango popup → provider consent → tokens stored AES-GCM encrypted in shared Postgres (`nango` database) → backend calls Nango Proxy API (auto-injects auth headers, auto-refreshes tokens with 15-min buffer) → provider API responses proxied back. Backend never sees or stores OAuth tokens — only stores `ConnectedAccount` mapping (org ↔ Nango connection ID).

**Production OAuth (Feb 26)**: Single Google OAuth client (`Web client - Leepi`) serves both user sign-in and Google Drive connector. Google Drive integration configured via direct DB insert into `_nango_configs` (environment_id=1, prod account). Backend env vars: `ENABLE_CONNECTORS=true`, `NANGO_SECRET_KEY`, `NANGO_BASE_URL`, per-provider flags. Frontend: `NEXT_PUBLIC_NANGO_URL` on Vercel. Google OAuth sign-in: `GOOGLE_OAUTH_CLIENT_ID` + `GOOGLE_OAUTH_CLIENT_SECRET` on Railway backend. **Two production bug fixes**: (1) Frontend `authorizationUrl` camelCase — login/register pages must use `data.authorizationUrl` not `data.authorization_url` (axios auto-transforms). (2) `redirect_uri_mismatch` — `get_oauth_redirect_uri()` derives callback from `redirect_url` origin instead of `request.url_for()` (which returns Railway host behind proxy). Callback URI stored in Redis state, recovered in `handle_callback()` for token exchange.

### Local Docker (Development)

```bash
# Build and run
docker build -t leepi-backend backend/
docker run -p 8001:8000 --env-file .env leepi-backend

# Or via docker-compose (if configured)
docker compose up
```

**Local port**: 8001 (mapped to container 8000)

### CORS Origins

**Production** (`settings.effective_cors_origins` when `environment=production`):
```python
[
    "https://leepi.ai",
]
```

**Development** (additional origins merged at runtime):
```python
[
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]
```

### Registered API Routers

| Prefix | Router | Domain |
|--------|--------|--------|
| `/api/v1/auth` | auth_router | Identity |
| `/api/v1/users` | users_router | Identity |
| `/api/v1/billing` | billing_router | Identity |
| `/api/v1/documents` | documents_router | Business |
| `/api/v1/search` | search_router | Business |
| `/api/v1/rag` | rag_router | Business |
| `/api/v1/chat` | chat_router | Business |
| `/api/v1/intelligence` | intelligence_router | Features |
| `/api/v1/research` | research_router | Features |
| `/api/v1/knowledge-graph` | knowledge_graph_router | Features |
| `/api/v1/workflows` | workflows_router | Features |
| `/api/v1/templates` | templates_router | Features |
| `/api/v1/diff` | diff_router | Features |
| `/api/v1/timeline` | timeline_router | Features |
| `/api/v1/analytics` | analytics_router | Observability |
| `/api/v1/connectors` | connectors_router | Integrations |
| `/api/v1/notifications` | notifications_router | Integrations |
| `/api/v1/tools` | tools_router | Features |
| `/health` | health_router | Platform |

---

## 20. Testing

### Unit Tests

```bash
# Full RAG pipeline tests (317 tests)
python3 -m pytest backend/app/business/rag/tests/ -v

# Search + reranking tests (200 tests)
python3 -m pytest backend/app/business/search/tests/ -v

# Chat tests (213 tests)
python3 -m pytest backend/app/business/chat/tests/ -v

# Knowledge Graph tests (123 tests)
python3 -m pytest backend/app/features/knowledge_graph/tests/ -v

# Agent Orchestrator tests (1452 tests — includes 78 LangGraph tests + 10 document readiness + 2 chunk limit settings + 17 NL generation + 91 intent router + 33 PPTX export)
python3 -m pytest backend/app/features/agents/tests/ -v

# Platform tests (168 tests)
export PATH="/opt/homebrew/opt/python@3.11/libexec/bin:$PATH"
python3 -m pytest backend/app/platform/tests/ -v
```

### E2E Verification Agents

```bash
# Main verification suite (all features)
echo "white" | python3 backend/scripts/testing_agent.py --env local

# Chat E2E (all 4 RAG strategies, negative testing, citations)
python3 backend/scripts/test_agent_chat.py --env local

# Research E2E (sessions, queries, auto-reports, PDF download)
python3 backend/scripts/test_agent_research.py --env local

# Intelligence E2E (entity extraction, contracts, forms, diff)
python3 backend/scripts/test_agent_intelligence.py --env local

# Knowledge Graph E2E (entity pipeline, Neo4j sync, resolution)
python3 backend/scripts/test_agent_kg.py --env local

# Index Verification (Alembic migrations, 99 dropped indexes)
python3 backend/scripts/test_agent_index.py --env prod

# RAGAS RAG Quality Benchmark (200 queries, 5 domains, GPT-4o-mini judge)
python3 backend/scripts/ragas_benchmark.py --env prod
```

### RAGAS Benchmark Results (March 6, 2026 — First Real RAGAS Baseline)

| Metric | 50-sample (custom only) | 200-sample (custom + SQuAD) |
|--------|------------------------|----------------------------|
| **Faithfulness** | **0.843** | 0.784 |
| **Context Precision** | **0.914** | 0.929 |
| **Context Recall** | **0.864** | 0.850 |
| **Factual Correctness** | **0.793** | 0.755 |

**Note**: Mar 5 runs never produced real RAGAS scores — they fell back to heuristic evaluation (keyword_overlap, context_coverage) because the RAGAS library wasn't invoking GPT-4o-mini. March 6 is the **first real RAGAS evaluation** for Leepi.ai.

**50-sample run** (baseline): 50/50 successful, 0 failures, 597s. Avg 9.7s latency, 0.603 confidence, 1.3 citations/query. 84.5% evaluation coverage (31 NaN values due to GPT-4o-mini daily rate limit exhaustion on economics domain — last batch evaluated). Report: `ragas_benchmark_prod_20260306_143603.json`.

**Per-domain (50-sample)**:

| Domain | Faithfulness | Precision | Recall | Correctness |
|--------|-------------|-----------|--------|-------------|
| solar_system | 0.883 | 1.000 | 0.833 | 0.900 |
| world_war_2 | 0.861 | 0.889 | 0.850 | 0.679 |
| human_biology | 0.650 | 0.900 | 0.900 | 0.780 |
| machine_learning | 0.915 | 0.854 | 0.800 | 0.762 |
| economics | 1.000 | — (RPD limit) | 1.000 | 0.917 |

**200-sample run**: 200/200 successful (50 custom + 150 SQuAD v2), 664.7s. Lower scores reflect harder SQuAD factoid questions. Report: `ragas_benchmark_prod_20260306_134039.json`.

**Reliability fixes**: (1) Batched RAGAS evaluation (`batch_size=10`, 3s pause between batches) prevents exhausting GPT-4o-mini rate limits. (2) `ChatOpenAI(request_timeout=60, max_retries=5)` handles 429 retries. (3) `signal.alarm(900)` hard timeout prevents indefinite hangs. (4) Per-batch error isolation — failed batch continues to next instead of aborting. (5) Coverage reporting — logs NaN count so evaluation gaps are visible.

**Credentials**: `test@example.com` / `CHANGE_ME`

### Known Issue

**File**: `backend/app/business/rag/repository.py:12`
```python
from sqlalchemy.orm import Session  # Should be AsyncSession
```
Type hint is wrong (imports sync `Session`) but works at runtime because `AsyncSession` is duck-type compatible. No behavioral impact.

---

## Appendix: Architecture Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Separate embedding provider | OpenAI (not Groq) | Groq doesn't offer embeddings; OpenAI `text-embedding-3-large` @1536d offers best quality/cost for RAG retrieval |
| Dual reranker | Cohere + Cross-Encoder | API reranker is faster but can fail; local fallback ensures availability |
| Qdrant Cloud (not self-hosted) | Managed service | Zero ops overhead, auto-scaling, backups |
| PostgreSQL FTS (not Elasticsearch) | Simplicity | Already have PG; GIN index sufficient for document-scale BM25 |
| In-memory semantic cache | Speed | ~1ms lookup; Redis would add ~5ms network latency |
| Dual-store KG (PG + Neo4j) | Best of both | PG for ACID/source-of-truth, Neo4j for multi-hop graph traversal |
| YAML workflows (not code) | Configurability | Domain experts can define workflows without Python knowledge |
| LangGraph (feature-flagged) | Future-proofing | Streaming, checkpointing, HITL now implemented (Phases 11-13) — without replacing proven custom engine |
| DocLing+Tesseract primary | Extraction quality | 97.9% table accuracy, OCR for scanned PDFs, unified extraction for PDF+Office; Tesseract OCR engine (not default EasyOCR) for reliability |
| VisionOCR (GPT-4o) paid fallback | Highest quality OCR | For scanned PDFs where Tesseract fails; tier-gated (STARTER+), $0.01/page; renders PDF pages as PNG → GPT-4o text extraction |
| DocLing primary for Office | Simplicity | No ComplexityScanner gate — DocLing tries ALL modern Office first, falls back to legacy on failure. Scanner retained for metrics only |
| httpOnly cookies (not localStorage) | XSS protection | Tokens inaccessible to JavaScript; mitigates XSS token theft |
| Groq (not OpenAI for LLM) | Cost | Groq free tier for development; fast inference (~200ms) |
| Two-stage chunking (V2) | Retrieval accuracy | Small child chunks for precise matching, large parent chunks for complete context |
| Debug trace opt-in | Benchmarking | `include_debug=True` exposes 40+ pipeline internals (routing, scores, Smart K, latencies) without affecting normal queries |
