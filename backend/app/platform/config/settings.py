"""
Application settings using Pydantic BaseSettings.

All configuration is loaded from environment variables with
sensible defaults. This is the single canonical settings class.
"""

import os
from functools import lru_cache
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Leepi.ai"
    debug: bool = False
    environment: str = Field(
        default="development",
        description="development, staging, production",
    )
    secret_key: str = Field(
        default_factory=lambda: os.urandom(32).hex(),
        description="Secret key for JWT signing. MUST be set explicitly in production.",
    )

    # Gunicorn (production process management)
    GUNICORN_WORKERS: int = Field(
        default=4,
        description="Number of gunicorn worker processes (auto-restart on crash). 4 workers = 4 independent event loops + lock domains.",
    )
    GUNICORN_MAX_REQUESTS: int = Field(
        default=1000,
        description="Recycle worker after N requests (prevents memory leak accumulation)",
    )

    # API
    api_v1_prefix: str = "/api/v1"
    frontend_url: str = Field(
        default="https://leepi.ai",
        description="Frontend base URL for building share links.",
    )
    cors_origins: List[str] = Field(
        default=[
            "https://leepi.ai",
        ]
    )
    # Dev-only origins — merged into cors_origins at runtime when not production
    cors_origins_dev: List[str] = Field(
        default=[
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:3000",
        ]
    )

    # Database
    database_url: str = Field(
        description="Database connection URL",
    )
    database_echo: bool = Field(default=False, description="Echo SQL queries")
    database_pool_size: int = Field(default=12, ge=1, le=100, description="Per-worker pool size. 4 workers × (12+10) = 88 < Postgres max_connections ~100")
    database_max_overflow: int = Field(default=10, ge=0, le=100, description="Per-worker overflow. 4 workers × (12+10) = 88 < Postgres max_connections ~100")
    database_pool_timeout: int = Field(default=30, ge=5, le=120, description="Seconds to wait for a connection from pool before timeout")
    database_pool_recycle: int = Field(default=1800, ge=300, le=7200, description="Seconds before a connection is recycled")

    # Redis
    redis_url: str = Field(
        description="Redis connection URL",
    )
    cache_enabled: bool = True
    cache_default_ttl: int = Field(
        default=3600,
        description="Default cache TTL in seconds",
    )

    # Celery
    celery_broker_url: str = Field(default="redis://localhost:6379/1")
    celery_result_backend: str = Field(default="redis://localhost:6379/2")
    queue_enabled: bool = True
    maintenance_hour_utc: int = Field(
        default=3, ge=0, le=23,
        description="Hour in UTC when nightly maintenance runs (0-23)",
    )

    # LLM Provider
    llm_provider: str = Field(
        default="groq",
        description="openai, anthropic, groq, gemini",
    )

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4-turbo-preview"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_embedding_dimensions: Optional[int] = Field(
        default=1536,
        description="Matryoshka dimension shortening. None = native dims. Must match qdrant_vector_size.",
    )

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-sonnet-20240229"

    # Groq
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    groq_smart_model: str = "llama-3.3-70b-versatile"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_pro_model: str = "gemini-2.5-pro"
    gemini_image_model: str = "imagen-3.0-generate-002"
    gemini_vision_provider: bool = False
    gemini_audio_provider: bool = False

    # LlamaParse (PDF extraction)
    llamaparse_api_key: str = Field(
        default="",
        description="LlamaIndex API key for LlamaParse - get from https://cloud.llamaindex.ai",
    )

    # Embeddings (OpenAI — text-embedding-3-large, multilingual, 1536 dims via Matryoshka)
    # Model configured via openai_embedding_model above

    # Vector Store
    vector_provider: str = Field(
        default="qdrant",
        description="qdrant, pinecone",
    )

    # Qdrant
    qdrant_url: str = Field(
        description="Qdrant connection URL",
    )
    qdrant_api_key: str = Field(
        default="",
        description=(
            "Qdrant Cloud API Key - MUST be set via "
            "QDRANT_API_KEY environment variable"
        ),
    )
    qdrant_collection: str = "documents"
    qdrant_vector_size: int = Field(
        default=1536,
        description="Vector dimension size",
    )
    ref_global_collection: str = Field(
        default="ref_global",
        description="Qdrant collection name for global reference pack vectors",
    )

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_environment: str = ""
    pinecone_index: str = "leepi"

    # Storage
    storage_backend: str = Field(
        default="local",
        description="local, s3",
    )
    storage_path: str = Field(
        default="./uploads",
        description="Local storage path",
    )

    # S3
    s3_bucket: str = ""
    s3_region: str = "us-east-1"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_endpoint_url: Optional[str] = None

    # Security
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # OAuth Providers
    google_oauth_client_id: str = ""
    google_oauth_client_secret: str = ""
    github_oauth_client_id: str = ""
    github_oauth_client_secret: str = ""

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_default: str = "100/minute"
    rate_limit_chat: str = "10/minute"
    rate_limit_upload: str = "100/minute"

    # Document Processing
    max_upload_size_mb: int = 50
    supported_extensions: List[str] = Field(
        default=[
            ".pdf", ".txt", ".xml", ".json", ".docx", ".doc",
            ".pptx", ".xlsx", ".html", ".htm",
            ".png", ".jpg", ".jpeg", ".tiff", ".bmp",
            # Audio
            ".mp3", ".wav", ".m4a", ".ogg", ".flac",
            # Video
            ".mp4", ".webm", ".mov", ".avi",
        ]
    )
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Two-Stage Chunking (V2)
    default_chunking_version: str = "v2"
    default_chunking_strategy: str = "recursive"
    parent_chunk_size: int = 1200
    parent_chunk_overlap: int = 200
    child_chunk_size: int = 300
    child_chunk_overlap: int = 50
    enable_two_stage_retrieval: bool = True

    # Enrichment Feature Flags
    ENABLE_SPACY_NER: bool = True
    SPACY_MODEL: str = "en_core_web_sm"  # Default/fallback spaCy model
    NER_MODELS: str = "en_core_web_sm,en_leepi_medical_md,en_leepi_financial_md,en_leepi_legal_md,en_leepi_scitech_md,en_leepi_culture_md"  # 6-model domain chain (parallel via ThreadPoolExecutor)
    # Startup warmup control: when False, the NER model lazy-loads on first document
    # enrichment. Saves ~70MB idle RAM at the cost of ~2-3s cold-start penalty.
    # When True, model is eagerly warmed at startup.
    WARMUP_ALL_NER_MODELS: bool = False
    ENABLE_KEYWORD_EXTRACTION: bool = True
    ENABLE_DATA_DETECTION: bool = True
    ENRICHMENT_TIMEOUT_MS: int = 500

    # Enrichment Concurrency Control
    MAX_CONCURRENT_ENRICHMENTS: int = 2
    ENRICHMENT_BATCH_SIZE: int = 10
    ENRICHMENT_BATCH_DELAY_MS: int = 50
    ENRICHMENT_SUB_BATCH_SIZE: int = 50
    ENRICHMENT_PIPELINE_IDLE_TTL_SECONDS: int = Field(
        default=300, ge=60,
        description="Seconds of inactivity before releasing enrichment models from RAM (~780MB)",
    )
    # --- Deferred Enrichment (Two-Phase Upload Pipeline) ---
    ENABLE_DEFERRED_ENRICHMENT: bool = True  # Phase 1: embed+Qdrant sync; Phase 2: enrich background
    DEFERRED_ENRICHMENT_TIMEOUT_SECONDS: int = 600  # Max time for Phase 2 background task
    QDRANT_UPSERT_TIMEOUT_SECONDS: int = 60  # Max time for add_with_embeddings executor

    # --- FastFit Document Classification ---
    # Feature-flagged: when False, existing keyword+LLM chain runs unchanged.
    # When True, FastFit runs first (~16ms local inference) and falls through
    # to keyword+LLM only if confidence < threshold.
    ENABLE_FASTFIT_CLASSIFICATION: bool = True
    FASTFIT_MODEL_PATH: str = "models/doc_classifier_fastfit"  # Path to trained FastFit model dir
    FASTFIT_CONFIDENCE_THRESHOLD: float = 0.7  # Below this → keyword+LLM fallback
    FASTFIT_MAX_CHARS: int = 2000  # Max chars sent to FastFit

    # --- DocLing Document Extraction ---
    # Feature-flagged: when False, existing PyMuPDF/pdfplumber/LlamaParse chain unchanged.
    # When True, DocLing becomes the primary PDF extraction engine with
    # automatic fallback to PyMuPDF on failure.
    ENABLE_DOCLING_EXTRACTION: bool = True
    DOCLING_OCR_ENABLED: bool = True  # Enable OCR for scanned PDFs
    DOCLING_TABLE_MODE: str = "fast"  # "fast" (heuristic) or "accurate" (TableFormer ML)
    DOCLING_OFFICE_COMPLEXITY_THRESHOLD: int = 1  # Min complexity triggers for Office → DocLing
    DOCLING_NUM_THREADS: int = 4  # Parallel model inference threads for DocLing
    DOCLING_OCR_BATCH_SIZE: int = 4  # Pages processed per OCR batch
    DOCLING_BATCH_ENABLED: bool = True  # Batched page-range extraction (caps per-doc memory)
    DOCLING_BATCH_PAGE_SIZE: int = 30  # Pages per DocLing batch (10-100)
    DOCLING_PDFPLUMBER_TABLE_FALLBACK: bool = True  # When DocLing finds 0 tables, try pdfplumber text-alignment detection
    DOCLING_PDFPLUMBER_PARALLEL: bool = True  # Always run pdfplumber alongside DocLing for PDFs, merge with dedup

    # --- Auto-Classification on Upload ---
    # When True + ENABLE_FASTFIT_CLASSIFICATION=True, documents are automatically
    # classified during the upload pipeline (inside process(), after indexing).
    ENABLE_AUTO_CLASSIFICATION: bool = True

    # --- NER Model Routing (Classification-Aware) ---
    # When True + ENABLE_FASTFIT_CLASSIFICATION=True, enrichment task classifies
    # the document first, then only runs relevant domain NER models.
    ENABLE_NER_MODEL_ROUTING: bool = False
    NER_ROUTING_CONFIDENCE_THRESHOLD: float = 0.7

    # --- Document Intelligence (LLM summary + vertical + type on upload) ---
    enable_document_summarization: bool = Field(default=True, env="ENABLE_DOCUMENT_SUMMARIZATION")
    document_summary_model: str = Field(default="llama-3.3-70b-versatile", env="DOC_SUMMARY_MODEL")
    document_summary_timeout_seconds: int = Field(default=60, env="DOC_SUMMARY_TIMEOUT")
    document_summary_max_input_chars: int = Field(default=12000, env="DOC_SUMMARY_MAX_INPUT")
    document_summary_middle_excerpt_chars: int = Field(
        default=500,
        description="Max chars per middle chunk excerpt in summary sampling",
    )

    # Summary grounding
    enable_summary_grounding: bool = Field(
        default=True,
        description="LLM judge verifies auto_summary at upload time",
    )
    grounding_model: str = Field(
        default="llama-3.1-8b-instant",
        description="LLM model for summary grounding judge (fast tier)",
    )
    grounding_timeout_seconds: float = Field(
        default=10.0, ge=1.0, le=120.0,
        description="Timeout in seconds for LLM grounding judge call",
    )
    grounding_max_source_chunks: int = Field(
        default=20, ge=1, le=100,
        description="Max source chunks sent to LLM grounding judge",
    )
    grounding_max_tokens: int = Field(
        default=300, ge=50, le=2000,
        description="Max output tokens for LLM grounding judge response",
    )
    rag_nli_grounding_enabled: bool = Field(
        default=False,
        description="NLI model validates summaries at query time (expensive on CPU — prefer LLM judge at upload)",
    )
    rag_nli_grounding_model: str = Field(
        default="cross-encoder/nli-deberta-v3-xsmall",
        description="NLI cross-encoder model for summary grounding",
    )
    rag_nli_grounding_threshold: float = Field(
        default=0.7, ge=0.0, le=1.0,
        description="Entailment score threshold for NLI grounding",
    )

    # Summary in RAG context
    rag_multi_doc_include_summaries: bool = Field(
        default=True,
        description="Include document auto_summary in grouped context headers",
    )
    rag_embed_document_summaries: bool = Field(
        default=True,
        description="Embed auto_summary as searchable Qdrant vector per document",
    )
    rag_summary_score_discount: float = Field(
        default=0.8, ge=0.1, le=1.0,
        description="Score multiplier for summary chunks vs content chunks",
    )
    rag_summary_max_display_chars: int = Field(
        default=200, ge=50, le=1000,
        description="Max chars for summary text in grouped context headers",
    )

    # RAG
    top_k_results: int = 10
    rerank_top_k: int = 30
    hybrid_search_semantic_weight: float = 0.6
    relevance_threshold: float = 0.5
    reranker_type: str = Field(
        default="remote",
        description="Reranker: remote, cohere, or none",
    )
    cohere_rerank_model: str = Field(
        default="rerank-english-v3.0",
        description="Cohere rerank model name",
    )
    cross_encoder_rerank_model: str = Field(
        default="jinaai/jina-reranker-v2-base-multilingual",
        description="Cross-encoder rerank model name (used by reranker-worker service)",
    )
    cohere_api_key: str = Field(
        default="",
        description="Cohere API key for reranking",
    )
    reranker_service_url: str = Field(
        default="",
        description="URL of remote reranker service (Railway internal network). Required when reranker_type=remote",
    )
    reranker_service_timeout: float = Field(
        default=60.0, ge=1.0, le=300.0,
        description="HTTP timeout in seconds for remote reranker service calls",
    )
    agent_service_url: str = Field(
        default="",
        description="URL of agent microservice (Railway internal network). Required for agent endpoints",
    )
    agent_service_timeout: float = Field(
        default=300.0, ge=1.0, le=600.0,
        description="HTTP timeout in seconds for agent service calls (agents can take up to 5min)",
    )

    # Web Search
    web_search_provider: str = Field(
        default="duckduckgo",
        description="Web search provider: duckduckgo (default). Future: tavily, brave, searxng",
    )
    web_search_timeout: int = Field(
        default=10, ge=1, le=60,
        description="Web search request timeout in seconds",
    )
    web_search_max_results: int = Field(
        default=5, ge=1, le=20,
        description="Maximum number of web search results to return",
    )
    web_search_snippet_length: int = Field(
        default=500, ge=100, le=1000,
        description="Maximum snippet length (chars) per web search result sent to LLM",
    )

    # Structured Output (Generator A5 → SmartCardRenderer)
    ENABLE_STRUCTURED_OUTPUT: bool = Field(
        default=True,
        description="Enable structured JSON output from Generator agent (A5). "
        "When False, workflows with format='structured_json' produce markdown instead.",
    )

    # SmartCards in RAG Chat
    ENABLE_RAG_SMART_CARDS: bool = Field(
        default=False,
        description="Enable SmartCard structured output in RAG chat responses. "
        "When enabled, comparison/list/timeline/metric queries get structured "
        "sections alongside the text response.",
    )
    RAG_SMART_CARDS_MAX_TOKENS: int = Field(
        default=1500, ge=500, le=4000,
        description="Max tokens for SmartCards structured output LLM call.",
    )

    # Metadata Boosting
    ENABLE_METADATA_BOOST: bool = True
    METADATA_BOOST_FACTOR: float = 0.05

    # RAG Pipeline Tuning (previously hardcoded)
    rag_context_max_tokens: int = Field(
        default=8000, ge=500, le=32000,
        description="Max tokens for RAG context window",
    )
    rag_context_diversity_threshold: float = Field(
        default=0.8, ge=0.0, le=1.0,
        description="Score threshold for chunk deduplication in adaptive context builder",
    )
    rag_synthesizer_temperature: float = Field(
        default=0.7, ge=0.0, le=2.0,
        description="LLM temperature for RAG synthesis",
    )
    rag_synthesizer_max_tokens: int = Field(
        default=1000, ge=100, le=8000,
        description="Max tokens for LLM response generation",
    )
    rag_semantic_cache_threshold: float = Field(
        default=0.95, ge=0.80, le=1.0,
        description="Cosine similarity threshold for semantic cache hits",
    )
    rag_semantic_cache_max_entries: int = Field(
        default=1000, ge=10, le=50000,
        description="Max entries in semantic cache before LRU eviction",
    )
    rag_semantic_cache_ttl_hours: int = Field(
        default=24, ge=1, le=720,
        description="Semantic cache TTL in hours",
    )
    hybrid_search_rrf_k: int = Field(
        default=60, ge=1, le=200,
        description="RRF constant (higher = more equal weighting between engines)",
    )
    hybrid_search_fetch_multiplier: int = Field(
        default=3, ge=1, le=10,
        description="Multiplier for fetch_k (top_k * this = candidates per engine)",
    )
    rag_query_expansion_count: int = Field(
        default=2, ge=0, le=5,
        description="Number of query expansion variants (0 = disabled)",
    )
    rag_multi_hop_per_query_top_k: int = Field(
        default=5, ge=1, le=20,
        description="Results per search query in multi-hop strategy",
    )
    rag_multi_hop_followup_temperature: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="LLM temperature for multi-hop follow-up query generation",
    )
    rag_guardrail_min_citation_coverage: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="Minimum citation coverage before hallucination warning",
    )
    rag_guardrail_min_keyword_overlap: float = Field(
        default=0.2, ge=0.0, le=1.0,
        description="Minimum keyword overlap for relevance check",
    )
    rag_retriever_fetch_multiplier: int = Field(
        default=2, ge=1, le=5,
        description="Fetch multiplier for reranking (top_k * this = candidates)",
    )

    # Smart K — Adaptive Reranker Cutoff
    rag_smart_k_enabled: bool = Field(
        default=True,
        description="Enable adaptive reranker cutoff based on score distribution",
    )
    rag_smart_k_min: int = Field(
        default=3, ge=1, le=10,
        description="Minimum chunks to keep regardless of scores",
    )
    rag_smart_k_max: int = Field(
        default=25, ge=5, le=50,
        description="Maximum chunks Smart K can keep",
    )
    rag_smart_k_z_threshold: float = Field(
        default=1.5, ge=0.5, le=5.0,
        description="Z-score threshold for gap detection",
    )
    rag_smart_k_score_floor: float = Field(
        default=0.3, ge=0.0, le=0.8,
        description="Absolute minimum reranker score to keep",
    )
    rag_smart_k_max_candidates: int = Field(
        default=25, ge=5, le=100,
        description="Max candidates sent to reranker when Smart K enabled (replaces fetch_multiplier)",
    )

    # ── Relevance Feedback (Qdrant v1.17) ────────────────────────────────
    # Two-pass retrieval: after reranking, feed reranker scores back into
    # Qdrant as relevance signals for a second search pass. Finds chunks
    # that cosine similarity missed but are similar to high-rerank-score results.
    #
    # Flow: Qdrant search → Reranker → split top/bottom → Qdrant feedback query → merge
    # Cost: one extra Qdrant call (~20-50ms). No extra LLM calls.
    # Enable: set RAG_RELEVANCE_FEEDBACK_ENABLED=true on Railway
    # Benchmark: run ragas_benchmark.py --golden with flag on vs off
    rag_relevance_feedback_enabled: bool = False
    rag_relevance_feedback_positive_n: int = Field(
        default=3, ge=1, le=10,
        description="Top-N reranked results used as positive feedback examples",
    )
    rag_relevance_feedback_negative_n: int = Field(
        default=3, ge=1, le=10,
        description="Bottom-N reranked results used as negative feedback examples",
    )
    rag_relevance_feedback_limit: int = Field(
        default=10, ge=1, le=50,
        description="Max additional candidates from relevance feedback pass",
    )

    # ── Metadata Query Filters ──────────────────────────────────────────
    # When enabled, the query router runs spaCy NER on the user's query
    # to detect organizations, people, dates, and locations, then builds
    # Qdrant payload pre-filters to narrow the search space.
    #
    # Example: "What did TechCrunch report in October 2023?"
    #   → NER detects ORG="TechCrunch", DATE="October 2023"
    #   → Qdrant filter: entities_organization ∋ "TechCrunch" AND entities_date ∋ "October 2023"
    #   → Narrows from 2,000+ chunks to ~15 matching chunks before vector search
    #
    # Requires: Qdrant payload indexes on entities_organization, entities_date, etc.
    # These are created automatically at startup in main.py.
    #
    # IMPORTANT: Uses the same en_core_web_sm model and NER_LABEL_MAP as
    # the enrichment pipeline to ensure filter values match Qdrant payloads.
    # See: platform/constants/ner_labels.py for the shared label map.
    enable_metadata_query_filters: bool = Field(
        default=False,
        description=(
            "Enable NER-based metadata pre-filtering at query time. "
            "Extracts orgs, people, dates from the query and builds "
            "Qdrant payload filters to narrow search. Off by default — "
            "enable in docker-compose after verifying with golden benchmark."
        ),
    )

    # Deferred Reranking — rerank once after merge/dedup instead of per-sub-query
    rag_deferred_rerank: bool = Field(
        default=True,
        description="Defer reranking to after merge/dedup in multi-hop and sub-question strategies",
    )

    # RAG Document-Scoped Fallback
    rag_document_scoped_fallback: bool = Field(
        default=True,
        description="Strategy retry + positional chunk fallback when document_ids scoped but vector search returns 0",
    )

    # RAG Multi-Document Grouping
    rag_multi_document_grouping: bool = Field(
        default=True,
        description="Group chunks by document in context when 2+ docs present",
    )
    rag_multi_doc_max_token_share: float = Field(
        default=0.7,
        ge=0.1,
        le=1.0,
        description="Max fraction of token budget any single document can consume (0.1-1.0)",
    )

    # RAG Section Header Propagation
    rag_section_header_propagation: bool = Field(
        default=True,
        description="Prepend detected section headers to chunks so data chunks carry section context for retrieval",
    )
    rag_section_header_max_length: int = Field(
        default=120,
        ge=10,
        le=300,
        description="Max character length for a line to be considered a section header (10-300)",
    )
    rag_section_header_min_length: int = Field(
        default=8,
        ge=3,
        le=50,
        description="Min character length for a line to be considered a section header (3-50)",
    )

    # RAG Multi-Hop & Auto-Optimization
    rag_auto_optimize_enabled: bool = Field(
        default=True,
        description="Enable automatic query routing and strategy selection",
    )
    rag_query_router_use_llm: bool = Field(
        default=True,
        description="Use LLM fallback for query classification",
    )
    rag_max_hops: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum retrieval hops for multi-hop strategy",
    )
    rag_router_confidence_threshold: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for spaCy+structural classification (0.9 = only confident results, rest goes to LLM)",
    )

    # RAG Pipeline Tuning Round 2 (previously hardcoded)
    rag_query_expansion_max_tokens: int = Field(
        default=150, ge=50, le=500,
        description="Max tokens for LLM query expansion generation",
    )
    rag_query_expansion_temperature: float = Field(
        default=0.7, ge=0.0, le=2.0,
        description="LLM temperature for creative query expansion variants",
    )
    rag_hyde_max_tokens: int = Field(
        default=150, ge=50, le=500,
        description="Max tokens for HyDE hypothetical document generation",
    )
    rag_hyde_temperature: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="LLM temperature for HyDE (lower = more factual)",
    )
    rag_router_vague_word_threshold: int = Field(
        default=3, ge=1, le=10,
        description="Queries with word count <= this are classified as vague",
    )
    rag_router_simple_word_threshold: int = Field(
        default=10, ge=3, le=30,
        description="Queries with word count <= this may be classified as simple",
    )
    rag_router_classify_max_tokens: int = Field(
        default=150, ge=50, le=500,
        description="Max tokens for LLM-based query classification",
    )
    rag_rewriter_max_length: int = Field(
        default=500, ge=100, le=2000,
        description="Max allowed length for rewritten query (fallback to original if exceeded)",
    )
    rag_rewriter_max_turns: int = Field(
        default=3, ge=1, le=10,
        description="Max recent conversation turns included in rewrite context",
    )
    rag_rewriter_max_tokens: int = Field(
        default=150, ge=50, le=500,
        description="Max tokens for LLM query rewriting",
    )
    rag_spell_corrector_enabled: bool = Field(
        default=True,
        description="Enable pyspellchecker-based query spell correction before routing",
    )
    rag_spell_corrector_distance: int = Field(
        default=2, ge=1, le=3,
        description="Max edit distance for spell corrections (1=strict, 2=balanced, 3=lenient)",
    )
    rag_spell_corrector_medical_terms: bool = Field(
        default=False,
        description="Load ~4K medical domain terms into spell corrector to protect "
        "drug names, diseases, lab terms from correction. Enable for healthcare deployments.",
    )
    rag_sufficiency_max_tokens: int = Field(
        default=200, ge=50, le=500,
        description="Max tokens for LLM sufficiency evaluation",
    )
    rag_sufficiency_preview_chars: int = Field(
        default=2000, ge=500, le=10000,
        description="Context preview truncation chars for sufficiency check",
    )
    rag_multi_hop_context_preview_chars: int = Field(
        default=1000, ge=200, le=5000,
        description="Context preview truncation chars for follow-up query generation",
    )
    rag_multi_hop_followup_max_tokens: int = Field(
        default=100, ge=50, le=500,
        description="Max tokens for multi-hop follow-up question generation",
    )
    rag_multi_hop_early_stop_confidence: float = Field(
        default=0.85, ge=0.0, le=1.0,
        description="Stop hopping when sufficiency confidence >= this threshold, even if not fully sufficient. Set to 1.0 to disable.",
    )
    rag_multi_hop_use_reflection: bool = Field(
        default=False,
        description="Use LLM summary (reflection) instead of truncation for multi-hop follow-up context. Preserves all key info from retrieved chunks.",
    )
    rag_multi_hop_reflection_max_tokens: int = Field(
        default=500, ge=100, le=2000,
        description="Max tokens for reflection summary in multi-hop follow-ups.",
    )
    rag_sub_question_decompose_max_tokens: int = Field(
        default=300, ge=50, le=1000,
        description="Max tokens for sub-question decomposition LLM call",
    )
    rag_sub_question_confidence_citation_target: float = Field(
        default=3.0, ge=1.0, le=10.0,
        description="Expected citations per 100 tokens for max confidence score",
    )
    rag_hallucination_words_per_citation: int = Field(
        default=120, ge=50, le=500,
        description="Expected word count per citation for hallucination detection",
    )
    rag_hallucination_context_preview_chars: int = Field(
        default=3000, ge=500, le=10000,
        description="Context truncation chars for LLM hallucination verification",
    )
    rag_hallucination_response_preview_chars: int = Field(
        default=1000, ge=200, le=5000,
        description="Response truncation chars for LLM hallucination verification",
    )
    rag_hallucination_verify_max_tokens: int = Field(
        default=200, ge=50, le=500,
        description="Max tokens for LLM hallucination verification response",
    )
    rag_slow_llm_threshold_ms: int = Field(
        default=5000, ge=1000, le=30000,
        description="Threshold in ms for logging slow LLM generation warnings",
    )
    chat_fallback_max_tokens: int = Field(
        default=1024, ge=100, le=4000,
        description="Max tokens for direct LLM calls when RAG is unavailable",
    )
    reranker_max_retries: int = Field(
        default=6, ge=1, le=10,
        description="Max retry attempts for Cohere reranker API calls",
    )
    hybrid_search_fetch_k_cap: int = Field(
        default=100, ge=20, le=500,
        description="Maximum fetch_k cap for hybrid search candidate pool",
    )

    # --- Visual Document Retrieval (ColPali) ---
    ENABLE_VISUAL_RETRIEVAL: bool = Field(
        default=True,
        description="Enable ColPali visual document retrieval (requires visual-service).",
    )
    visual_search_weight: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="Weight for visual results in 3-way RRF (renormalized with text+BM25).",
    )
    visual_patches_per_page: int = Field(
        default=100, ge=10, le=500,
        description="Max ColPali patch vectors per page after variance filtering.",
    )
    visual_qdrant_collection: str = Field(
        default="documents_visual",
        description="Qdrant collection name for ColPali visual embeddings.",
    )
    ENABLE_MODAL_VISUAL: bool = Field(
        default=True,
        description="Use Modal serverless GPU for all visual embedding (page + query).",
    )
    MODAL_APP_NAME: str = Field(
        default="leepi-visual",
        description="Modal app name for visual embedding function.",
    )
    MODAL_FUNCTION_NAME: str = Field(
        default="ColPaliService",
        description="Modal class name for visual embedding (ColPaliService).",
    )
    MODAL_EMBED_TIMEOUT: int = Field(
        default=120, ge=10, le=600,
        description="Timeout in seconds for Modal GPU embedding calls.",
    )
    RECREATE_VISUAL_COLLECTION: bool = Field(
        default=False,
        description="One-shot flag: delete and recreate visual collection on startup.",
    )

    # Chat Conversation Memory
    chat_history_buffer_max_messages: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Max messages per session in the sliding window buffer",
    )
    chat_history_buffer_max_sessions: int = Field(
        default=500,
        ge=10,
        le=5000,
        description="Max concurrent sessions held in memory",
    )
    chat_history_buffer_session_ttl: int = Field(
        default=1800,
        ge=60,
        le=86400,
        description="Session buffer TTL in seconds (default: 30 min)",
    )

    # Chat Confidence Thresholds
    chat_confidence_no_results_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Below this score → NoResultsCard (action buttons, upload prompt)",
    )
    chat_confidence_low_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Below this score → amber low-confidence badge + suggested questions",
    )

    # Knowledge Graph — Feature Flags
    enable_knowledge_graph: bool = Field(
        default=True,
        description="Master switch: KG ingestion + API endpoints",
    )
    enable_graph_rag: bool = Field(
        default=True,
        description="Graph expansion during RAG queries",
    )
    kg_graph_enabled_strategies: str = Field(
        default="simple,multi_hop,iterative,sub_question",
        description="Comma-separated RAG strategies that use graph expansion",
    )

    # Knowledge Graph — Neo4j Connection
    neo4j_uri: str = Field(
        default="",
        description="Neo4j Aura Pro bolt:// URI",
    )
    neo4j_username: str = Field(
        default="neo4j",
        description="Neo4j auth username",
    )
    neo4j_password: str = Field(
        default="",
        description="Neo4j auth password",
    )
    neo4j_database: str = Field(
        default="neo4j",
        description="Neo4j database name",
    )
    kg_neo4j_pool_size: int = Field(
        default=50, ge=1,
        description="Neo4j connection pool size",
    )
    kg_neo4j_query_timeout_seconds: int = Field(
        default=2, ge=1,
        description="Neo4j query timeout",
    )
    kg_neo4j_batch_sync_timeout_seconds: int = Field(
        default=10, ge=1,
        description="Neo4j batch sync timeout (ingestion)",
    )
    kg_neo4j_connection_timeout_seconds: int = Field(
        default=5, ge=1,
        description="Neo4j driver TCP connection timeout (seconds)",
    )
    KG_INLINE_TIMEOUT_SECONDS: int = Field(
        default=120, ge=5,
        description="Max time for KG incremental_update() per document (safety net for lazy Tier 3)",
    )

    # Knowledge Graph — Entity Resolution
    kg_fuzzy_match_threshold: float = Field(
        default=0.85, ge=0.0, le=1.0,
        description="RapidFuzz Jaro-Winkler threshold",
    )
    kg_embedding_match_threshold: float = Field(
        default=0.90, ge=0.0, le=1.0,
        description="Cosine similarity threshold for embedding match",
    )
    kg_embedding_resolution_timeout_seconds: int = Field(
        default=3, ge=1,
        description="Timeout for embedding-tier resolution",
    )

    # Knowledge Graph — Graph Operations
    kg_batch_size: int = Field(
        default=500, ge=1,
        description="PostgreSQL batch insert size",
    )
    kg_graph_hop_depth: int = Field(
        default=2, ge=1, le=4,
        description="Max traversal depth for neighbor lookups",
    )
    kg_graph_max_results: int = Field(
        default=20, ge=1,
        description="Max graph chunks returned per query",
    )
    kg_graph_score_discount: float = Field(
        default=0.9, ge=0.0, le=1.0,
        description="Score multiplier for graph-expanded chunks",
    )
    kg_graph_expansion_timeout_ms: int = Field(
        default=500, ge=100,
        description="Total timeout for graph expansion during RAG",
    )
    kg_full_build_timeout_seconds: int = Field(
        default=300, ge=30,
        description="Timeout for full graph build background task",
    )

    # Knowledge Graph — Caching
    kg_cache_max_entries: int = Field(
        default=10000, ge=100,
        description="TTLCache max entries",
    )
    kg_cache_ttl_seconds: int = Field(
        default=300, ge=30,
        description="TTLCache TTL",
    )

    # Knowledge Graph — Reliability
    kg_circuit_breaker_threshold: int = Field(
        default=1, ge=1,
        description="Neo4j failures before opening circuit",
    )
    kg_circuit_breaker_timeout_seconds: int = Field(
        default=60, ge=10,
        description="Seconds before probing Neo4j again",
    )
    kg_pg_fallback_timeout_ms: int = Field(
        default=500, ge=100,
        description="PostgreSQL fallback query timeout",
    )

    # Knowledge Graph — Entity Filtering
    kg_entity_type_blocklist: str = Field(
        default="CARDINAL,ORDINAL,DATE,CURRENCY,QUANTITY,PERCENT,TIME,MONEY",
        description="Comma-separated entity types to exclude from KG (noise types)",
    )
    kg_entity_min_length: int = Field(
        default=3, ge=1,
        description="Minimum character length for entity names",
    )
    kg_enable_content_filter: bool = Field(
        default=True,
        description="Enable content-based entity name validation (HTML/CSS, numeric, length)",
    )

    # Knowledge Graph — Co-occurrence Edges
    kg_cooccurrence_min_count: int = Field(
        default=1, ge=1,
        description="Minimum raw co-occurrence count to create an edge",
    )
    kg_pmi_filter_negative: bool = Field(
        default=True,
        description="Filter out edges with negative PMI (random co-occurrence noise)",
    )
    kg_edge_min_pmi: float = Field(
        default=0.0, ge=0.0,
        description="Minimum PMI score for an edge to be created",
    )

    # Knowledge Graph — Temporal
    kg_temporal_decay_lambda: float = Field(
        default=0.01, ge=0.0,
        description="Exponential decay lambda for freshness scoring (half-life ~70 days)",
    )

    # Agent Orchestrator — Safety Rails
    agent_circuit_breaker_failure_threshold: int = Field(
        default=3, ge=1, le=50,
        description="Consecutive LLM failures before opening agent circuit breaker",
    )
    agent_circuit_breaker_recovery_seconds: int = Field(
        default=60, ge=1, le=600,
        description="Seconds before probing LLM after circuit breaker opens",
    )
    agent_workflow_step_timeout: int = Field(
        default=90, ge=1, le=300,
        description="Per-step timeout in seconds for agent workflow execution",
    )
    agent_workflow_timeout: int = Field(
        default=300, ge=1, le=3600,
        description="Total workflow timeout in seconds",
    )
    agent_workflow_max_branch_depth: int = Field(
        default=20, ge=1, le=100,
        description="Maximum branch transitions before aborting workflow",
    )
    use_langgraph_engine: bool = Field(
        default=True,
        description="Use LangGraph StateGraph engine instead of custom state machine for workflows",
    )

    # --- Agent Chunk Limits ---
    agent_extractor_max_chunks: int = Field(
        default=50, ge=5, le=500,
        description="Max document chunks loaded by A2 Extractor per document. "
        "Production data: median=4, avg=50, P90=111, P95=152. "
        "Higher values capture more content but increase LLM token usage.",
    )
    agent_checklist_max_chunks: int = Field(
        default=50, ge=5, le=500,
        description="Max document chunks loaded by A4 Checklist per document. "
        "Same pool as extractor chunks — controls how much context "
        "the checklist evaluator sees for compliance checks.",
    )

    # --- Document Processing Wait (for agent workflows) ---
    agent_doc_wait_max_seconds: int = Field(
        default=120, ge=0, le=600,
        description="Max seconds to wait for documents to finish processing before workflow starts. 0=no wait.",
    )
    agent_doc_wait_poll_interval: float = Field(
        default=3.0, ge=0.5, le=30.0,
        description="Seconds between document status checks during wait.",
    )

    # --- Retriever Min Score ---
    agent_retriever_min_score: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="Default minimum relevance score for retriever chunk filtering. "
        "Chunks scoring below this after reranking are discarded. "
        "Lower values retain more chunks (0.3 recommended for Cohere reranker).",
    )

    # --- Enrichment-Based Classification ---
    ENABLE_ENRICHMENT_CLASSIFICATION: bool = Field(
        default=True,
        description="Enable enrichment-based classification using chunk NER metadata (no LLM cost).",
    )
    ENRICHMENT_CLASSIFIER_MIN_CONFIDENCE: float = Field(
        default=0.35, ge=0.0, le=1.0,
        description="Minimum confidence for enrichment classifier to return a result.",
    )
    ENRICHMENT_CLASSIFIER_MIN_ENTITIES: int = Field(
        default=3, ge=0, le=100,
        description="Minimum entity count across chunks to attempt enrichment classification.",
    )

    # --- Multimodal Processing ---
    # Vision captioning: GPT-4o generates rich descriptions of images for RAG embedding
    ENABLE_VISION_CAPTIONING: bool = Field(
        default=False,
        description="Enable GPT-4o vision captioning for images in documents. "
        "Images get rich text descriptions embedded alongside document text.",
    )
    vision_model: str = Field(
        default="gpt-4o",
        description="OpenAI vision model for image captioning",
    )
    vision_max_tokens: int = Field(
        default=300, ge=50, le=1000,
        description="Max tokens per vision caption response",
    )
    vision_max_images_per_document: int = Field(
        default=50, ge=1, le=500,
        description="Max images to caption per document (prevents cost explosion)",
    )

    # Audio transcription: OpenAI Whisper API
    ENABLE_AUDIO_TRANSCRIPTION: bool = Field(
        default=False,
        description="Enable OpenAI Whisper transcription for audio files (.mp3, .wav, .m4a)",
    )
    whisper_model: str = Field(
        default="whisper-1",
        description="OpenAI Whisper model for audio transcription",
    )
    whisper_language: Optional[str] = Field(
        default=None,
        description="Language hint for Whisper (ISO 639-1, e.g. 'en'). None = auto-detect.",
    )
    max_audio_duration_minutes: int = Field(
        default=120, ge=1, le=480,
        description="Max audio duration in minutes (per tier, enforced at upload)",
    )

    # Video processing: ffmpeg + Whisper + GPT-4o keyframe captioning
    ENABLE_VIDEO_PROCESSING: bool = Field(
        default=False,
        description="Enable video processing (audio transcription + keyframe captioning)",
    )
    video_keyframe_interval_seconds: int = Field(
        default=30, ge=5, le=300,
        description="Seconds between keyframe captures from video",
    )
    video_max_keyframes: int = Field(
        default=20, ge=1, le=100,
        description="Max keyframes to extract and caption per video",
    )
    video_max_duration_minutes: int = Field(
        default=60, ge=1, le=480,
        description="Max video duration in minutes",
    )

    # --- Vision OCR (scanned PDF text extraction via GPT-4o) ---
    enable_vision_ocr: bool = Field(
        default=False,
        description="Enable GPT-4o Vision OCR for scanned PDFs (paid fallback after DocLing+Tesseract)",
    )
    vision_ocr_max_pages: int = Field(
        default=50, ge=1, le=500,
        description="Max pages per document for Vision OCR (higher = more cost)",
    )
    vision_ocr_dpi: int = Field(
        default=150, ge=72, le=600,
        description="DPI for PDF page rendering before Vision OCR (higher = better OCR, more tokens)",
    )

    # --- NL Workflow Generation ---
    enable_workflow_generation: bool = Field(
        default=True,
        description="Enable NL-to-workflow generation endpoint (POST /workflows/generate).",
    )
    workflow_generation_max_retries: int = Field(
        default=1, ge=0, le=3,
        description="Max LLM retry attempts on JSON parse failure during workflow generation.",
    )
    enable_metadata_aware_generation: bool = Field(
        default=True,
        description="Use lean retriever→generator (or retriever→cross_referencer→generator) "
        "for NL-generated workflows, leveraging pre-computed chunk metadata.",
    )
    # --- Smart Studio: Quantity-Aware Generation ---
    enable_smart_studio: bool = Field(
        default=True,
        description="Master switch for Smart Studio pipeline (prompt analyzer, doc enrichment, validation).",
    )
    studio_enrich_call1_with_docs: bool = Field(
        default=True,
        description="Inject document metadata (titles, summaries, page counts) into definition generation LLM call.",
    )
    studio_doc_summary_max_chars: int = Field(
        default=200, ge=50, le=1000,
        description="Max chars per document summary injected into Call #1 context.",
    )
    studio_definition_max_tokens: int = Field(
        default=3000, ge=1000, le=8000,
        description="Max output tokens for workflow definition generation Call #1 (was 2000).",
    )
    studio_default_flashcard_per_section: int = Field(
        default=5, ge=1, le=20,
        description="Default cards per flashcard section when no quantity specified.",
    )
    studio_default_quiz_per_section: int = Field(
        default=5, ge=1, le=20,
        description="Default questions per quiz section when no quantity specified.",
    )
    studio_max_output_tokens: int = Field(
        default=8192, ge=2000, le=32000,
        description="Base max tokens for section generation Call #2.",
    )
    studio_max_output_tokens_cap: int = Field(
        default=16384, ge=4000, le=32000,
        description="Absolute cap on dynamic token budget for section generation.",
    )
    enable_studio_validation: bool = Field(
        default=True,
        description="Validate output item counts against quantity targets from prompt analyzer.",
    )
    studio_augment_deficit_threshold: float = Field(
        default=0.3, ge=0.0, le=1.0,
        description="Deficit percentage threshold: <=this triggers targeted augment, >this triggers full retry.",
    )
    studio_max_augment_retries: int = Field(
        default=1, ge=0, le=3,
        description="Max augmentation retry attempts for quantity deficit.",
    )
    enable_studio_chart_validation: bool = Field(
        default=True,
        description="Coerce and validate chart data types (string→number, filter nulls).",
    )
    enable_studio_quality_verification: bool = Field(
        default=True,
        description="Enable 3-layer quality verification (regex + density + LLM judge) on generated sections.",
    )
    studio_quality_min_score: float = Field(
        default=2.5, ge=1.0, le=5.0,
        description="Minimum average quality score (1-5) before retry triggers.",
    )
    enable_design_agent: bool = Field(
        default=False,
        description="Enable design intelligence pass for layout hints (adds ~$0.002/run).",
    )
    enable_section_images: bool = Field(
        default=False,
        description="Fetch stock images for sections via Unsplash/Pexels free APIs.",
    )
    studio_max_images_per_run: int = Field(
        default=3, ge=0, le=10,
        description="Max stock image fetches per generation run.",
    )
    unsplash_access_key: Optional[str] = Field(
        default=None,
        description="Unsplash API access key for stock images (50 req/hr free tier).",
    )
    pexels_api_key: Optional[str] = Field(
        default=None,
        description="Pexels API key for stock images (200 req/hr free tier).",
    )

    enable_pptx_export: bool = Field(
        default=True,
        description="Enable PPTX export endpoint for workflow execution results.",
    )
    enable_pdf_export: bool = Field(
        default=True,
        description="Enable PDF export endpoint for workflow execution results.",
    )
    enable_csv_export: bool = Field(
        default=True,
        description="Enable CSV export endpoint for workflow execution results.",
    )
    enable_workflow_sharing: bool = Field(
        default=True,
        description="Enable shareable public links for workflow execution results.",
    )
    enable_chat_sharing: bool = Field(
        default=True,
        description="Enable shareable public links for chat session conversations.",
    )
    enable_gallery: bool = Field(
        default=True,
        description="Enable public nano-app gallery at /gallery. Gallery-listed shares are browsable by anyone.",
    )
    gallery_rate_limit: str = Field(
        default="100/minute",
        description="Rate limit for public gallery endpoints (prevents scraping).",
    )

    # --- Connectors (Self-Hosted Nango) ---
    enable_connectors: bool = Field(
        default=False,
        description="Enable third-party app connectors (Google Drive, Notion, Slack).",
    )
    nango_secret_key: str = Field(
        default="",
        description="Nango API secret key for self-hosted instance.",
    )
    nango_base_url: str = Field(
        default="http://nango-server:3003",
        description="Self-hosted Nango server URL (internal network).",
    )
    enable_google_drive_connector: bool = Field(
        default=False,
        description="Enable Google Drive connector.",
    )
    enable_notion_connector: bool = Field(
        default=False,
        description="Enable Notion connector.",
    )
    enable_slack_connector: bool = Field(
        default=False,
        description="Enable Slack connector.",
    )
    connector_import_timeout_seconds: int = Field(
        default=60,
        ge=10,
        le=300,
        description="Timeout in seconds for connector import API calls.",
    )
    connector_max_items_per_import: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Max items per single import operation.",
    )

    # Analytics
    cost_per_1m_input_tokens: float = 0.10
    cost_per_1m_output_tokens: float = 0.30

    # Logging
    log_level: str = "INFO"
    log_format: str = Field(
        default="json",
        description="json or console",
    )

    # Langfuse Observability (Tracing)
    langfuse_enabled: bool = Field(
        default=False,
        description="Enable Langfuse tracing for LLM and RAG pipeline observability",
    )
    langfuse_public_key: str = Field(
        default="",
        description="Langfuse public API key (pk-lf-...)",
    )
    langfuse_secret_key: str = Field(
        default="",
        description="Langfuse secret API key (sk-lf-...)",
    )
    langfuse_base_url: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse base URL (cloud or self-hosted)",
    )
    langfuse_sample_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Trace sampling rate (0.0-1.0, 1.0 = trace everything)",
    )

    # Sentry Error Tracking
    sentry_dsn: Optional[str] = Field(
        default=None,
        description="Sentry DSN for error tracking. Disabled when None.",
    )

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        allowed = {"development", "staging", "production"}
        if v not in allowed:
            raise ValueError(f"environment must be one of {allowed}")
        return v

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, v: str) -> str:
        allowed = {"openai", "anthropic", "groq"}
        if v not in allowed:
            raise ValueError(f"llm_provider must be one of {allowed}")
        return v

    @field_validator("vector_provider")
    @classmethod
    def validate_vector_provider(cls, v: str) -> str:
        allowed = {"qdrant", "pinecone"}
        if v not in allowed:
            raise ValueError(f"vector_provider must be one of {allowed}")
        return v

    @field_validator("storage_backend")
    @classmethod
    def validate_storage_backend(cls, v: str) -> str:
        allowed = {"local", "s3"}
        if v not in allowed:
            raise ValueError(f"storage_backend must be one of {allowed}")
        return v

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"

    @property
    def effective_cors_origins(self) -> List[str]:
        """CORS origins with dev localhost merged only in non-production."""
        if self.is_production:
            return self.cors_origins
        return self.cors_origins + self.cors_origins_dev

    def validate_production_secrets(self) -> None:
        """Raise RuntimeError if production is missing required secrets."""
        if self.is_production and self.secret_key == "change-me-in-production":
            raise RuntimeError(
                "FATAL: SECRET_KEY must be set via environment variable in production. "
                "Current value is the insecure default."
            )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
