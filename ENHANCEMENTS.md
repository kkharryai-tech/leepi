# Leepi.ai - Enhancements & Workstreams

> **Living Document**: Track all improvements, ongoing work, and future initiatives across the platform.

**Last Updated**: 2026-04-07
**Status Legend**: 🎯 Planned | 🚧 In Progress | ✅ Complete | ⏸️ Paused

---

## Recently Completed (Apr 7)

### ✅ Meta-Query Routing — Collection Queries Answered from PostgreSQL

**Status:** ✅ Complete | **Priority:** P1 | **Date:** 2026-04-07

**Problem:** Collection-introspection queries ("how many docs do I have?", "list my documents", "storage usage") were routed through Qdrant vector search and returned RAG-synthesized content answers instead of actual document counts/lists. 0% accuracy on 53 meta-query test cases. Additionally, all pre-RAG logic (injection check, spell correct, zero-doc check, web-search routing) was duplicated 2-3× across `websocket.py`, `service.py`, and `rag/service.py`.

**Scope:**
- **QueryRouter** extended with `META` complexity type (5th type). spaCy fast-path detects doc_nouns (document/file/doc/pdf/upload/folder) + intent signals (possession/count/status/stats/list/recent) at 0ms — no LLM needed for common collection queries. Imperative action verbs (`upload`, `delete`, `process`) as first word force SIMPLE(0.9) to prevent LLM misclassification. Storage queries without doc_nouns (`storage usage`, `how much storage am I using`) have a separate fast-path
- **MetaQueryHandler** (NEW `chat/meta_query_handler.py`): Groq 8b-instant LLM extraction of action (count/list/stats/recent) + filters (file_type, status, created_by, search_term) → PostgreSQL via `doc_repo.get_stats()` / `doc_repo.list()`. Action inference fallback for malformed LLM output. Returns `None` → orchestrator falls through to RAG when filters return 0 results
- **QueryOrchestrator** (NEW `chat/query_orchestrator.py`): Centralises all pre-RAG logic. Priority: injection → spell/rewrite → zero-doc → META (DB answer) → web search → RAG. Returns `RoutingDecision` dataclass (kind/content/effective_query/routing)
- **RAGQueryRequest**: `skip_preprocessing` + `pre_routing` fields so orchestrator-preprocessed queries skip re-processing in RAGService
- **DocumentListRequest**: `exclude_user_id` field for "what did others upload?" queries
- **websocket.py + service.py**: replaced ~100-line pre-RAG if/elif chains with `orchestrator.route()` call
- 33 unit tests (21 meta_query_handler + 12 query_orchestrator), all passing
- Benchmark script (`benchmark_meta_query_routing.py`): 88 queries with ground truth from API, per-query evaluation, `--phase baseline|post_fix`, `--compare`, `--resume` checkpoint, HTML+JSON reports

**Impact:**
- Meta accuracy: 0% → **83%** (44/53 queries answered correctly from DB)
- Content safety: 35/35 → **35/35 (100%)** — no regressions on content queries
- Mean meta latency: 12,809ms → **431ms** (30× faster — DB vs Qdrant+LLM)
- Remaining 9 failures: test-data limitations (org has only .txt files by one user, not code bugs)

---

## Recently Completed (Apr 5)

### ✅ Web Search Quality — Instant Answers, Longer Snippets, Page Fetching

**Status:** ✅ Complete | **Priority:** P1 | **Date:** 2026-04-05

**Objective:** Fix poor web search answers for factual queries (e.g. "What time is it in SF?" → "not specified in search results"). Root cause: DuckDuckGo returns ~200-char meta description snippets, not actual page content.

**Scope:**
- Increased default snippet length from 200 → 500 chars (configurable via `web_search_snippet_length` setting)
- Added `get_instant_answer()` using `ddgs.answers()` API — runs in parallel with text search, returns structured factual answers for time, conversions, definitions
- Created `PageFetcher` (`platform/web_search/page_fetcher.py`) — fetches top 2 search result URLs via `URLTextExtractor` (SSRF-protected), extracts real page text (1500 chars max)
- Updated `format_results_for_llm()` to prefer page content over snippets and prepend instant answers
- Feature-flagged `FEATURE_WEB_SEARCH_PAGE_FETCH` (default true)
- 9 new PageFetcher tests + 8 new instant answer/page_content tests

**Impact:** Web search now returns accurate, content-rich answers instead of meta descriptions. Factual queries (time, definitions, comparisons) get direct answers via instant answer API. All tiers benefit.

### ✅ Fix Chat Input Hidden Behind BottomTabBar on Mobile

**Status:** ✅ Complete | **Priority:** P1 | **Date:** 2026-04-05

**Objective:** Fix chat input being partially obscured by the fixed BottomTabBar on mobile devices with home indicators (notched iPhones, modern Android).

**Scope:**
- Replaced hardcoded `pb-12` (48px) with dynamic `pb-[calc(3rem+env(safe-area-inset-bottom,0px))]` in PageShell's `<main>` element
- Adapts to actual safe-area inset on each device; `md:pb-0` still removes it on desktop

**Impact:** Chat input fully visible on all mobile devices including those with home indicator bars.

---

## Recently Completed (Apr 3)

### ✅ CI/CD Pipeline — Google-Style Automated Deployment

**Status:** ✅ Complete | **Priority:** P0 | **Date:** 2026-04-03

**Objective:** Implement a fully automated CI/CD pipeline with staging (local Docker) → production (Railway), following Google's immutable artifact principle.

**Scope:**
- 4 GitHub Actions workflows: PR quality gate (lint+tests), build 3 Docker images → GHCR, staging test (docker-compose with GHCR images), auto-deploy to Railway
- `docker-compose.staging.yml` override: pulls pre-built GHCR images instead of building locally
- `scripts/ci/deploy-railway.sh`: Railway GraphQL API deploy trigger
- `scripts/ci/verify-deployment.sh`: Post-deploy healthcheck script
- `Makefile`: Developer targets (`staging-up`, `staging-test`, `lint`, `test`)
- Pipeline chain: build-and-push → staging-test → deploy-production (all automated, no manual gates)

**Impact:** Bad code can no longer reach production unchecked. Same Docker image tested in staging is what deploys to prod. Branch protection requires quality gate to pass before merging.

### ✅ Web Search Mode for Chat

**Status:** ✅ Complete | **Priority:** P1 | **Date:** 2026-04-03 (enhanced Apr 5)

**Objective:** Allow users to toggle web search mode in chat, skipping local RAG and using DuckDuckGo + LLM for internet-sourced answers.

**Scope:**
- SearchProvider protocol + factory pattern (pluggable: DuckDuckGo default, ready for Tavily/Brave/SearXNG)
- Consolidated two duplicate DuckDuckGo clients into one with tenacity retry
- WebSocket + REST handlers skip RAG when web_search_enabled=true (feature-flagged)
- Visible WebSearchToggle component on chat input bar (both chat + studio variants)
- Subtle "Web" indicator on web-sourced responses + "Web" badge in citation popover
- 15 backend + 5 frontend tests
- **Apr 5 enhancements**: Instant answers (`ddgs.answers()`), 500-char snippets (was 200), page content fetching (`PageFetcher` via `URLTextExtractor`), +17 tests

**Impact:** Users can now toggle between local knowledge base and internet search directly from chat bar. Feature-flagged via `FEATURE_WEB_SEARCH`. Apr 5: dramatically improved answer quality for factual queries.

---

## Recently Completed (Mar 25-27)

### ✅ Mobile UX Overhaul + PWA Infrastructure

**Status:** ✅ Complete | **Priority:** P0 | **Date:** 2026-03-27

**Objective:** Make the web app feel native on phones. Ship as installable PWA for immediate mobile coverage while keeping component APIs portable for future native app.

**Scope:**
- 14 phases, 30+ files, all 43 routes responsive
- PWA: service worker (@serwist/next), apple-touch-icon, iOS meta tags, safe areas
- UX: tap feedback, tab indicator animation, page transitions, loading skeletons
- Responsive: TopNav/BottomTabBar slimmed, chat bubbles wider, documents card layout, marketing touch targets
- Portability: hook audit confirmed DOM-free business logic

**Impact:** +60px vertical space on phones, +28px wider messages, 11% more content visible, Lighthouse PWA 90+, installable on iOS/Android

### ✅ Multi-Hop RAG Optimization Sprint

4 improvements to multi-hop strategy, all feature-flagged, RAGAS-benchmarked:

1. **Early Confidence Stop** — stops hopping when sufficiency confidence >= 0.85. Saves 500-1000ms. `rag_multi_hop_early_stop_confidence` setting
2. **Reflections** — Tavily-style context summarization between hops. Dense LLM summary replaces naive 1000-char truncation. `rag_multi_hop_use_reflection` setting. New `ReflectionService` in `pipeline/reflection.py`
3. **HyDE Router Bug Fix** — LLM fallback was disabling HyDE for complex queries (only enabled for vague). Fixed prompt + added multi_hop override + fixed error fallback
4. **top_k 5→10** — doubled retrieval candidate pool for better source discovery on large corpora

**Benchmark results** (50 custom docs, Groq evaluator): Faithfulness 90.5%, Context Precision 97.1%, Context Recall 100% — no regression from early stop.

### ✅ RAGAS Benchmark Script Fixes

3 bugs found and fixed in `ragas_benchmark.py`:
1. **Duplicate uploads** — no cleanup between runs created 624 orphaned docs (3 copies of each article). Fixed with `_cleanup_previous_benchmark_docs()` before uploads
2. **Evidence matching broken** — `chunks_detail` empty for multi_hop strategy. Fixed with citation fallback for document titles
3. **chunks_retrieved always 0** — wrong field source. Fixed with multi-source fallback

Cleaned 624 duplicate docs from Docker (71,641 → 34,994 Qdrant vectors).

### ✅ Golden Benchmark — Frozen 507 Questions from Academic Datasets

Industry-standard reproducible RAG evaluation:
- **SQuAD v2**: 125 Qs (100 answerable + 25 unanswerable with refusal test)
- **HotpotQA**: 175 Qs (100 bridge + 75 comparison with `supporting_facts` — know exactly which 2 paragraphs are gold)
- **MultiHop-RAG**: 132 Qs (99 cross-doc + 33 null, 590 news articles)
- **Custom**: 75 Qs (50 factual + 25 analytical How/Why)
- 1,765 documents + 590 MultiHop articles = 2,355 total docs
- Frozen via seed=42 — same questions every run, hash `9e928f644539581e`
- `--golden` flag in `ragas_benchmark.py`, per-dataset metrics in reports
- Git commit + full RAG config captured in report metadata

### ✅ HyDE Router Bug Fix + Multi-Hop top_k Increase

- Fixed LLM fallback disabling HyDE for complex queries (only enabled for vague)
- Increased `per_query_top_k` from 5 → 10 for broader candidate pool
- Result: Evidence Hit@5 improved 51.9% → 55.3%, source found rate 56% → 61%

### ✅ Strategic Market Research (Beyond RAG)

Comprehensive market research with 16 research agents, 80+ web searches:
- SWOT analysis for 5 pivot options
- Competitor analysis (Glean $4.6B, Hebbia $700M, Perplexity $200M ARR)
- 10 industries ranked for multi-source data fusion
- 10 features ranked for value creation
- Leepi vs Tavily head-to-head comparison
- Full plan saved at `.claude/plans/idempotent-jumping-harbor.md`

---

## In-Progress Workstreams

### 🚧 Go-to-Market & First 10 Customers (P0 — Mar 14, 2026)

**Status**: Phase 0+1 Complete (analytics + watermarks), GTM Sprints Pending | **Priority**: P0 — HIGHEST PRIORITY

**Context**: Competitive analysis (Mar 14) identified zero traction as the single biggest gap. Product is technically ready. Bottleneck is distribution, not engineering. Next 1,000 hours should be 80% GTM, 20% engineering.

**Done**: PostHog + GA4 dual-send analytics (**22 events**, env-var gated — 16 new Mar 21). Sentry error tracking on all 4 services (frontend + backend + celery-worker + reranker-worker, env-var gated — Mar 21). Viral watermarks on all 6 export/share surfaces. 4 Quick Tools SEO landing pages with JsonLd + sitemap. Concise benefit-focused marketing copy (features + use cases pages).

**Immediate (Week 1-2)**:
- Create Sentry projects (2: `leepi-backend` Python, `leepi-frontend` JS), set Railway + Vercel env vars
- Create PostHog/GA4 accounts, set Vercel env vars
- Pick ONE vertical to focus positioning (law, medical, or finance)
- Raise prices 5x (Pro $199-249, Business $499-999)
- Record 3 demo videos (upload→chat→export flow, Studio workflow, connector import)

**Short-term (Week 3-6)**:
- Show HN post with demo
- Write 3 comparison articles (vs ChatDOC, vs AskYourPDF, vs generic ChatGPT)
- Discord community
- Product Hunt launch
- Cold outreach to 50 prospects in chosen vertical

**Success metric**: 10 paying customers within 60 days.

---

### 🚧 Agent Orchestrator — Tri-Source Workflow Engine (Feb 12, 2026)

**Status**: Phases 1-19 Complete | **Priority**: P0

**Architecture**: 7-agent tri-source engine (Python primary + Custom DB + JSON legacy). LangGraph StateGraph orchestration. Sequential/branching agent execution with RAG integration, Redis quota, asyncio concurrency guard, LLM circuit breaker. Multi-tenant, checkpoint-resumable.

**Done**: Foundation (8 protocols, 13 exceptions, BaseAgent with retry). RAG integration (RetrieverAgent, multi-query gather). Quota/concurrency (Redis INCR, per-org semaphore). Frontend UX (quota dashboard, 429 differentiation). Audit fixes (Groq compatibility, RefPackStore). Config extraction (5 knobs in settings.py). Dual-mode workflows (Python-first + JSON fallback). Structured JSON output (12 section types + SmartCardRenderer). Custom workflow backend + builder. NL generation (generate-and-run). Metadata-aware novel workflows. Visual builder fully removed (Feb 20).

**Total Tests**: 1319 backend + 143 frontend across all agent modules.

---

### 🚧 AI-Powered Bookkeeper Integration (Jan 22, 2026)

**Status**: All 5 Phases Complete (backend only) | **Priority**: P1

**Done**: Phase 1 (Document-Invoice linking, entity extraction → invoice fields). Phase 2 (4-tier vendor matching: exact → Levenshtein → semantic LLM → alias). Phase 2.5 (vendor_aliases table + model). Phase 3 (Smart categorization: 4-tier cascade with auto-learning from corrections). Phase 4 (Reconciliation: 3-tier matching, 6 discrepancy types). Phase 5 (Analytics: vendor spending, category breakdown, trends, 4-type anomaly detection + frontend dashboard).

**Totals**: 6 services, 4 migrations, 30+ API endpoints, 100+ tests, ~3,000 lines service code.

**Pending**: Frontend integration (Extract from Document button, confidence badges, category suggestion UI). Production testing.

---

## Completed Enhancements

| Date | Enhancement | Impact |
|------|------------|--------|
| Mar 21 | Sentry + PostHog Full Launch Integration | Sentry error tracking on all 4 services (frontend `@sentry/browser`, backend, celery-worker, reranker-worker). PostHog analytics expanded 6→22 events covering full user lifecycle (auth, chat, documents, studio, monetization, growth). All env-var gated |
| Mar 15 | PMI Filtering Fix for Hub Entity CO_OCCURS Edges | `min_count` 2→1, `pmi_floor` 0.5→0.0, org-wide entity freq via `get_org_entity_frequencies()`. Backfill script idempotent. 7 new tests, 328 total |
| Mar 15 | KG Edge Sync OR Logic + Document Titles | Fixed `list_edges_for_entities()` AND→OR (cross-doc edges dropped for 49 docs). External entity batch loader. Document titles passed to Neo4j (658 empty). Backfill script Phase 0 titles + Phase 1 edges. 8 new tests, 321 KG tests |
| Mar 14 | Vectara Synthesis Prompt | Faithfulness 89.4%→94.6% SQuAD, 92.0%→98.7% custom (+5.2pp/+6.7pp). 8-way A/B on 100 samples. 59% shorter answers, fewer hallucinations |
| Mar 14 | BERTScore Integration | Deterministic semantic answer quality metric (0% NaN). `--bertscore` flag, two models (deberta/distilbert), batch computation, `--eval-only` checkpoint support |
| Mar 13 | RAGAS Benchmark: Retrieval Metrics + Interleaved Eval | MRR/NDCG/Hit Rate@K/Recall@K (pure computation), interleaved eval every 10 queries, FactualCorrectness retry, metadata on all reports. 36 new tests |
| Mar 13 | Neo4j Sync Decoupling | Inline Neo4j sync → separate Celery task with 3 retries + Beat sweep. `KGSyncStatus` tracking. `getattr` timeout bug fixed. Error body propagation. 381 tests |
| Mar 13 | TransE Prediction Quality | Adaptive hyperparameters (dim/epochs/n_negatives scale to graph size), confidence z-score filtering, MIN_TRIPLES 3→10, `confidence` field on predictions. 359 KG tests |
| Mar 13 | Neo4j observation_count Backfill | `ensure_indexes()` idempotent backfill for entities created before temporal property support |
| Mar 13 | Qdrant Collection Lifecycle Docs | Clarifying comments on `qdrant.py` dead code + `main.py` 4-collection lifecycle |
| Mar 13 | Wipe Script Improvements | Neo4j constraint recreation, visual collection multi-vector recreation, `--verify` post-wipe verification flag |
| Mar 13 | GraphRAG Document Scoping Fix | `document_ids` threaded through RAG→GraphRAG→KG. PG fallback filters via GraphEntityDocument. Timeout enforcement |
| Mar 13 | KG Reliability + Enforcement Hook | `neo4j_entity_sync_ok` flag, latency tracking, org_id logging. Top-5 options PreToolUse hook |
| Mar 12 | Query Router: ML → spaCy POS | Replaced 420MB mpnet+LogReg with 13MB spaCy POS + structural regex. 90% comparison detection (576-sample benchmark). Saves ~407MB RAM |
| Mar 10 | RAGAS SQuAD Testbed + 478-Sample Full Benchmark | 40-doc verified testbed, 0 failures, Faith 84.8%, CR 97.0%, live rolling scores |
| Mar 10 | ragas_benchmark.py: Live Rolling Score Output | `_run_mini_ragas_eval()` — bar-chart RAGAS preview every 50 queries (last 20 samples) |
| Mar 8 | Query Router ML Model — 3-Tier Hybrid (replaced Mar 12) | 66%→98% accuracy (49/50 golden), rules→ML→LLM cascade. Superseded by spaCy POS |
| Mar 7 | Smart K: Adaptive Reranker Cutoff | z-score gap detection + score floor, 8K context budget, 6 settings |
| Mar 6 | Nightly DB Maintenance via Celery Beat | Automated retention + 7-step purge + VACUUM, Railway 5 services |
| Mar 6 | NER Production Fix + RAGAS Re-eval | Fixed stale Railway NER_MODELS env var, real RAGAS baseline established |
| Mar 5 | Security Audit Remediation (22 fixes) | C1 chat auth bypass, C2 timeline mock auth, 18 regression test files |
| Mar 5 | RAGAS Evaluation Pipeline | Production benchmark: Faith 0.88, Precision 0.91, Recall 0.90 |
| Mar 1 | Citation Name Pills + Auto-Select | Source names instead of numbers, fresh chat auto-selects all docs |
| Feb 28 | Studio Template Lineup + UI/UX | 12 research-backed templates, 4-column grid, mobile-first |
| Feb 27 | Two-Phase Deferred Enrichment | 77s→3-5s upload (Phase 1 sync, Phase 2 Celery), feature-flagged |
| Feb 26 | Settings Page Redesign | Unified settings, usage tab for all users, superuser admin panels |
| Feb 26 | Unified Upload UX + Audit Fixes | AttachmentMenu popover on all 3 input surfaces |
| Feb 25 | Critical Download Fix + Quick Tools OCR | Blob interceptor fix for corrupt downloads, DocLing OCR for tools |
| Feb 24 | Reliability Hardening (22 changes) | Error visibility, circuit breaker, race conditions, graceful degradation |
| Feb 24 | DocLing Hardening (11 fixes) | Eliminated 4 silent failures, NameError crash fix, timing instrumentation |
| Feb 24 | DocLing Import Fix + Vision Captioning | Fixed v1→v2 import path, PNG conversion for PDF-internal formats |
| Feb 24 | Connection Pool Singleton Fix | Redis ~100+ pools→1, LLM ~30+ clients→~3 cached singletons |
| Feb 23 | KG Entity Embedding Optimization | N×(M+1)→M+N API calls, batch 500/req, preload cache |
| Feb 23 | Unified Attachment Sheet + Citation Fix | Gemini-style menu, citation consistency across all RAG strategies |
| Feb 23 | Vertical-Agnostic Document Intelligence | Auto-summary + detected_vertical + document_type on every upload |
| Feb 23 | TanStack Query v5 Migration | ~2,500 lines manual fetching eliminated, 5 stores deleted, 4 slimmed |
| Feb 21 | Shareable Result Links + Export + Chat Sharing | Token-based sharing, PDF/CSV/Excel/PPTX export, public share pages |
| Feb 19 | Next.js API Proxy — Same-Origin | Fixes Chrome third-party cookie blocking, all REST same-origin |
| Feb 18 | Workflow Page Redesign + AI Bar | Chat-mirror sidebar, rotating placeholder, visual builder removed |
| Feb 17 | Security Hardening (10 fixes) | JWT validation, OAuth state Redis, bcrypt 12, prompt injection wired |
| Feb 17 | Generate-and-Run Workflow UX | Single-click describe→results, visual builder fully removed |
| Feb 15 | Reliable A1 Document Classifier | 5-tier chain (DB→Enrichment→SetFit→Keyword→LLM), SetFit deployed |
| Feb 15 | Knowledge Graph Activation | KG on by default, feature flag guards on all 8 endpoints |
| Feb 14 | Pre-Launch Reliability Audit (23 fixes) | Semantic cache tenant leak, DB pool sizing, SSRF protection |
| Feb 14 | Confidence-Aware Chat Responses | 3-tier rendering: no_results card, low confidence footer, normal |
| Feb 14 | Workflow Output Beautification | SmartCardRenderer, 15 section types, 3 chart types, ring gauges |
| Feb 13 | Multi-Vertical NER + Medical Spell Corrector | 3-model NER, 3 medical ref packs, 1,830 protected terms |
| Feb 12 | Query Spell Correction | pyspellchecker + QueryRewriter always-run, domain term protection |
| Feb 11 | Frontend Brand Redesign | New colors/fonts/nav/logo, viewport-bounded layout, mobile-first |
| Feb 10 | SetFit + DocLing + Auto-Classification | 5-tier classification, DocLing PDF extraction, Office routing |
| Feb 10 | WebSocket Chat Streaming (7 bug fixes) | Token-by-token streaming, 3-15s→~1s first token, REST fallback |
| Feb 10 | Security Hardening + JWT httpOnly | XSS-proof auth, SQL parameterization, CORS hardened |
| Feb 8 | Alembic Migration Pipeline | Proper migrations, 99 redundant indexes dropped |
| Feb 8 | Knowledge Graph Module — TDD | Dual-store (PG + Neo4j), 3-tier entity resolution, 123 tests |
| Feb 7 | RAG Config Extraction (42 knobs) | All tuning values externalized to settings.py, DI Hub pattern |
| Feb 7 | Embedding Config + RAG Feedback Removal | Dead code removed, deprecated feedback system deleted |
| Feb 6 | Chat Conversation Memory | SessionHistoryBuffer + QueryRewriter, multi-turn works |
| Feb 6 | Unified Feedback System (TDD) | Binary thumbs, 3 security barriers, frontend wired |
| Feb 6 | Upload Pipeline Parallel Optimization | Enrichment parallel with embedding, 15-25% faster |
| Feb 6 | Qdrant Collection Name Fix | `documind`→`documents`, zero vector results resolved |
| Feb 6 | Production ImportError Fix | Missing package-level exports crashed chat page |
| Feb 5 | Sub-Question (500) & Iterative (404) Fix | All 4 RAG strategies operational (was 2/4) |
| Feb 5 | Hybrid RAG Tiering (8B/70B) | Cost-optimized: 8b-instant for simple, 70b for complex |
| Feb 5 | Production Logging & RAG Stability | structlog kwargs fix, IterativeRAG missing kwargs |
| Feb 1 | Auto-Report Tier-Based Query Limits | 4-tier limits, server-side clamping, frontend sliders |
| Jan 31 | spaCy NER Fine-Tuning: Custom Model | F1 40.9%→78.0%, 33 entity types, 8 HuggingFace datasets |
| Jan 28 | Enrichment Pipeline Batch Optimization | 7-10x faster (batch GLiNER + KeyBERT), CPU spikes reduced |
| Jan 27 | RAGAS Benchmark: Full SQuAD v2 | Faithfulness +30%, Answer Relevancy +18%, 7 diverse articles |
| Jan 27 | RAG Pipeline: 5 Critical Bug Fixes | BM25→PG FTS, hybrid weight wired, query router reordered |
| Jan 25 | HyDE Configuration Fix | Context Recall 14%→85-90% on complex queries, 1-line fix |
| Jan 2026 | Entity Extraction Improvements | spaCy fallback, smart dedup, fuzzy position detection |

---

## Planned Initiatives

### 🎯 Extraction Quality: Next Level (Q1 2026)

**Priority**: P2 | Objective: Entity extraction 80-90% → 95%+ accuracy.

- **Confidence Calibration**: Per-type thresholds, "uncertain" flag for <0.6, calibration DB storage.
- **Custom Entity Training**: ✅ Complete (Jan 31) — F1 40.9%→78.0%.
- **Multi-pass Extraction**: Structure detection → entity extraction with context → relationship extraction.

---

### 🎯 Production Readiness: Extraction System (Q1 2026)

**Priority**: P1 | Objective: Monitoring, performance optimization, error recovery.

- **Monitoring**: Extraction success rate, fallback usage, latency P50/P95/P99, AlertManager rules.
- **Performance**: Singleton spaCy, batch extraction, 10s timeout, optimized fuzzy detection.
- **Error Recovery**: Retry with exponential backoff, circuit breaker, failed extraction queue.

---

### 🎯 Research API Implementation (Q2 2026)

**Priority**: P2 | Deep Research Agent — multi-source retrieval + iterative refinement + structured reports. 10-15 days.

---

### 🎯 Advanced RAG: Agentic Workflows (Q2 2026)

**Priority**: P2 | Query decomposition, multi-hop reasoning, self-critique, tool use. 15-20 days.

---

### 🎯 Knowledge Intelligence — Leverage Existing Search + KG (Q2 2026)

**Status**: Planned | **Priority**: P1

**Objective**: Surface intelligent insights from the knowledge graph and search infrastructure — entity trending, knowledge gaps, cross-document connections. Replaces forecasting pipeline expansion (deferred Mar 13 — no validated customer demand).

**Features** (all leverage existing code):
1. **Entity Trending** — time-series analysis of entity mention frequency. Uses existing Holt's forecasting (`intelligence/prediction/`) + `compute_freshness_score()` (`knowledge_graph/temporal.py`)
2. **Knowledge Gap Analysis** — predict missing entity relationships. Uses existing TransE (`knowledge_graph/prediction/`, `GET /predictions/entities/{id}/predicted-links`). Needs frontend integration only
3. **Cross-Document Intelligence** — discover entities that bridge otherwise unrelated documents. Uses existing `GraphEntityDocument` links
4. **Smart Weekly Digests** — automated summaries of new knowledge added per week. Uses existing `UsageAggregate` + entity data
5. **Entity Timeline** — chronological view of entity appearances across documents. Uses existing `GraphEntityDocument.created_at`
6. **Semantic Drift Detection** — track how entity contexts/relationships change over time. Uses existing KG edge weights + temporal data

**Dependencies**: Existing infrastructure sufficient. No new ML models or external deps needed.

---

## Backlog & Future Ideas

### Voice Interface (Q2-Q3 2026)
**Priority**: P3 | Speech-to-Text (Whisper), TTS playback, voice commands. 10-15 days.

### Regulatory Compliance Module (Q3 2026)
**Priority**: P3 | GDPR/HIPAA/SOC2 rule engine, automated checks, risk scoring. 20-25 days.

### ⏸️ Advanced Analytics: Predictive Insights — DEFERRED (Mar 13, 2026)
**Priority**: P3 → Deferred | Forecast spending, anomaly detection, recommendation engine. **Deferred**: No validated customer demand for forecasting in RAG platforms. Existing Holt's + TransE code kept as internal analytics (pure numpy, zero deps). See Knowledge Intelligence below for recommended alternative.

### Cloud Storage Integrations (Q3 2026)
**Priority**: P2 | Google Drive, Dropbox, OneDrive connectors with auto-import. 15-20 days.

### NER Microservice (Future)
**Priority**: P3 | Separate FastAPI container for spaCy NER. Complete process isolation. 3-5 days.

---

## Technical Debt

### 🎯 Pre-Launch Audit — Tier 3 (Medium, Post-Launch Week 1)

- **B24**: Raw SQL in Diff dependencies — switch `text("SELECT ...")` to SQLAlchemy ORM `select(Document).where(...)`
- **B25**: Logging database handler uses sync DB — `database_handler.py` blocks event loop on every log write
- **B26**: Bare `except:` clauses — `database_handler.py:97`, `excel_exporter.py:150` catch SystemExit/KeyboardInterrupt
- **B27**: JWT missing `iss`/`aud` claims — best practice for token validation
- **B28**: Refresh token rotation missing — old refresh token still valid after refresh
- **B29**: Redis client race condition — TOCTOU in `_get_client()`, needs `asyncio.Lock()`
- **B30**: Unbounded KG entity endpoint — `GET /entities` returns all with no pagination limit
- **B31**: Frontend delete without rollback — removes from state before API confirms
- **B32**: Frontend WebSocket init not try/caught — `new WebSocket(url)` can throw on malformed URL
- **B33**: Frontend missing error boundary on layout — component crash → blank page
- **B34**: Analytics background task session isolation — may use request-scoped session
- **B35**: Evaluation task silent failure — `asyncio.create_task()` without error handler

### 🎯 Pre-Launch Audit — Tier 4 (Low, Post-Launch)

- **B36**: Rate limiter in-memory (not distributed) — multiple Railway instances bypass per-instance limits
- **B37**: Auth error messages leak email — "Email {email} already registered" reveals valid emails
- **B38**: Conversation history buffer no periodic eviction — stale sessions only evicted on buffer overflow
- **B39**: Document queries over-eager loading — loads tags+collections+folder even when not needed
- **B40**: Neo4j driver inconsistent config — `documents/service.py` creates driver without pool size/timeout

---

### ❗️ Fix Pre-existing LLM Extractor Tests

**Status**: Backlog | **Priority**: P2 | **Effort**: 1-2 hours

16 tests in `test_llm_extractor.py` fail — mocks return strings instead of objects with `.content` attribute.

---

### ❗️ Database Migrations for AI-Powered Bookkeeper

**Status**: Backlog | **Priority**: P1 | **Effort**: 2-3 hours

Pending: `extraction_confidence` JSONB on invoices, `vendor_aliases` table, `categorization_rules` table, performance indexes.

---

## How to Use This Document

### Adding New Enhancements

Use the template below:

```markdown
### 🎯 Enhancement Title

**Status**: [Status] | **Priority**: P0-P3 | **Owner**: [Name] | **Target**: [Date]

**Objective**: [What problem does this solve?]

**Scope**:
- [List of deliverables]
- [Files to create/modify]
- [API endpoints]
- [Database changes]

**Success Metrics**:
- [Measurable outcomes]

**Timeline**: [X days/weeks]
**Dependencies**: [What must be done first?]
**References**: [Links to docs, PRs, conversations]
```

### Updating Status

- Move items between sections as they progress
- Update "Last Updated" date at the top
- Add completion dates when moving to "Completed Enhancements"
- Link to PRs, commits, or test results

### Prioritization

- **P0** - Critical (blocks other work, production issue)
- **P1** - High (major feature, important improvement)
- **P2** - Medium (nice to have, optimization)
- **P3** - Low (future ideas, minor enhancements)

---

**Document Owner**: Engineering Team
**Review Cadence**: Weekly (Mondays)
**Format**: GitHub-flavored Markdown
