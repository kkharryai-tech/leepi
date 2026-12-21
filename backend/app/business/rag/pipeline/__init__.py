"""
RAG pipeline components.

Provides the core components for the RAG pipeline:
- Retriever: Context retrieval from search
- ContextBuilder: Building context from chunks
- Synthesizer: LLM response generation
- CitationExtractor: Citation extraction and formatting
"""

from app.business.rag.pipeline.base import (
    # Data classes
    RetrievedChunk,
    RetrievalResult,
    BuiltContext,
    SynthesisResult,
    ExtractedCitation,
    CitationExtractionResult,
    GuardrailCheckResult,
    PipelineResult,
    PipelineStreamChunk,
    # Protocols
    IRetriever,
    IContextBuilder,
    ISynthesizer,
    ICitationExtractor,
    IGuardrail,
    IRAGPipeline,
)
from app.business.rag.pipeline.retriever import Retriever
from app.business.rag.pipeline.context_builder import (
    ContextBuilder,
    AdaptiveContextBuilder,
)
from app.business.rag.pipeline.synthesizer import (
    Synthesizer,
    MultiModelSynthesizer,
)
from app.business.rag.pipeline.citation_extractor import (
    CitationExtractor,
    EnhancedCitationExtractor,
)

__all__ = [
    # Data classes
    "RetrievedChunk",
    "RetrievalResult",
    "BuiltContext",
    "SynthesisResult",
    "ExtractedCitation",
    "CitationExtractionResult",
    "GuardrailCheckResult",
    "PipelineResult",
    "PipelineStreamChunk",
    # Protocols
    "IRetriever",
    "IContextBuilder",
    "ISynthesizer",
    "ICitationExtractor",
    "IGuardrail",
    "IRAGPipeline",
    # Implementations
    "Retriever",
    "ContextBuilder",
    "AdaptiveContextBuilder",
    "Synthesizer",
    "MultiModelSynthesizer",
    "CitationExtractor",
    "EnhancedCitationExtractor",
]
