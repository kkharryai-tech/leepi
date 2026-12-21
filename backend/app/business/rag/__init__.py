"""
RAG (Retrieval-Augmented Generation) module for Leepi.ai.

This module provides the core intelligence layer that:
- Retrieves relevant context from documents via semantic search
- Builds optimized context with token management
- Generates accurate answers with citations via LLM
- Validates responses with multi-layer guardrails
- Tracks queries and provides analytics

Architecture:
- Pipeline: Retriever → ContextBuilder → Synthesizer → CitationExtractor
- Strategies: Simple (basic), Iterative (multi-round refinement)
- Guardrails: Hallucination, Relevance, Toxicity checks
- Templates: QA, Summarization, Extraction prompts

Public exports:
- IRAGService: Protocol for RAG operations
- RAGService: Main implementation
- Schemas: RAGQueryRequest, RAGResponse, Citation, etc.
- Events: RAGQueryStarted, RAGQueryCompleted, etc.
- Exceptions: RAGError, GuardrailBlockedError, etc.
"""

# Service layer
from app.business.rag.service import IRAGService, RAGService

# Request/Response schemas
from app.business.rag.schemas import (
    # Query schemas
    RAGQueryRequest,
    RAGStreamRequest,
    RAGResponse,
    RAGStreamChunk,
    Citation,
    SuggestedQuestion,
    GuardrailResult,
    # History schemas
    RAGQuerySummary,
    RAGQueryHistoryResponse,
    RAGQueryDetailResponse,
    # Template schemas
    PromptTemplateCreateRequest,
    PromptTemplateUpdateRequest,
    PromptTemplateResponse,
    TemplateVariable,
    TemplateType,
    # Config schemas
    RAGConfigUpdateRequest,
    RAGConfigResponse,
    # Stats schemas
    RAGStatsResponse,
    # Enums
    RAGStrategy,
    GuardrailType,
    GuardrailAction,
)

# Domain events
from app.business.rag.events import (
    RAGQueryStarted,
    RAGQueryCompleted,
    RAGQueryFailed,
    RAGGuardrailTriggered,
    RAGTemplateCreated,
    RAGTemplateUpdated,
    RAGTemplateDeleted,
    RAGConfigUpdated,
    RAGResponseCached,
    RAGCacheHit,
)

# Exceptions
from app.business.rag.exceptions import (
    RAGError,
    RetrievalError,
    SynthesisError,
    GuardrailBlockedError,
    NoRelevantContextError,
    ContextTooLargeError,
    TemplateNotFoundError,
    ConfigurationError,
    CacheError,
)

# Note: dependencies and router are NOT imported by default
# to avoid circular imports and SQLAlchemy metadata conflicts.
# Import them explicitly when needed:
#   from app.business.rag.dependencies import get_rag_service
#   from app.business.rag.router import router

__all__ = [
    # Service
    "IRAGService",
    "RAGService",
    # Query schemas
    "RAGQueryRequest",
    "RAGStreamRequest",
    "RAGResponse",
    "RAGStreamChunk",
    "Citation",
    "SuggestedQuestion",
    "GuardrailResult",
    # History schemas
    "RAGQuerySummary",
    "RAGQueryHistoryResponse",
    "RAGQueryDetailResponse",
    # Template schemas
    "PromptTemplateCreateRequest",
    "PromptTemplateUpdateRequest",
    "PromptTemplateResponse",
    "TemplateVariable",
    "TemplateType",
    # Config schemas
    "RAGConfigUpdateRequest",
    "RAGConfigResponse",
    # Stats schemas
    "RAGStatsResponse",
    # Enums
    "RAGStrategy",
    "GuardrailType",
    "GuardrailAction",
    # Events
    "RAGQueryStarted",
    "RAGQueryCompleted",
    "RAGQueryFailed",
    "RAGGuardrailTriggered",
    "RAGTemplateCreated",
    "RAGTemplateUpdated",
    "RAGTemplateDeleted",
    "RAGConfigUpdated",
    "RAGResponseCached",
    "RAGCacheHit",
    # Exceptions
    "RAGError",
    "RetrievalError",
    "SynthesisError",
    "GuardrailBlockedError",
    "NoRelevantContextError",
    "ContextTooLargeError",
    "TemplateNotFoundError",
    "ConfigurationError",
    "CacheError",
]
