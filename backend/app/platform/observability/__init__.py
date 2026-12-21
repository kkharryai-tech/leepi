"""
Observability and tracing package.

This package provides production-grade tracing for LLM and RAG pipeline calls
using Langfuse for debugging latency, quality, and cost.
"""

from app.platform.observability.tracing import (
    init_tracing,
    shutdown_tracing,
    trace_metadata,
)
from app.platform.observability.decorators import traced

__all__ = [
    "init_tracing",
    "shutdown_tracing",
    "trace_metadata",
    "traced",
]
