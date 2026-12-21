"""
Text chunking strategies for document processing.

This module provides various strategies for splitting documents into
chunks suitable for embedding and retrieval:
- RecursiveChunker: Splits on hierarchical separators
- SemanticChunker: Splits on semantic boundaries
"""

from app.business.documents.chunking.base import (
    IChunker,
    ChunkResult,
)
from app.business.documents.chunking.recursive_chunker import RecursiveChunker
from app.business.documents.chunking.semantic_chunker import SemanticChunker
from app.business.documents.chunking.factory import ChunkerFactory, get_chunker_factory
from app.business.documents.chunking.config import ChunkingVersion, ChunkingConfig
from app.business.documents.chunking.two_stage_chunker import TwoStageChunker, ChunkHierarchy

__all__ = [
    "IChunker",
    "ChunkResult",
    "RecursiveChunker",
    "SemanticChunker",
    "ChunkerFactory",
    "get_chunker_factory",
    "ChunkingVersion",
    "ChunkingConfig",
    "TwoStageChunker",
    "ChunkHierarchy",
]
