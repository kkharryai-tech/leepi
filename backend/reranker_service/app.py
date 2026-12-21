"""Reranker microservice — dedicated FastAPI app for cross-encoder reranking.

Loads the cross-encoder model once at module level (before gunicorn forks)
so workers share model memory via copy-on-write. Designed to run as a
separate Railway service with gunicorn --preload.

Usage:
    gunicorn reranker_service.app:app --bind 0.0.0.0:8000 --workers 2 --preload --timeout 120 --worker-class uvicorn.workers.UvicornWorker
"""

import math
import os
import time
from typing import Any

import torch

# Set PyTorch thread count BEFORE model load — Docker containers default to 1
_torch_threads = int(os.environ.get("TORCH_NUM_THREADS", "4"))
torch.set_num_threads(_torch_threads)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

# Config
_model_name = os.environ.get(
    "CROSS_ENCODER_MODEL", "jinaai/jina-reranker-v2-base-multilingual"
)
_max_length = int(os.environ.get("CROSS_ENCODER_MAX_LENGTH", "512"))
_batch_size = int(os.environ.get("CROSS_ENCODER_BATCH_SIZE", "32"))
_rerank_char_limit = int(os.environ.get("RERANK_CHAR_LIMIT", "512"))

# Module-level model load — runs once in gunicorn master before fork.
# Workers share read-only model weights via CoW (copy-on-write).
_model = CrossEncoder(_model_name, max_length=_max_length, trust_remote_code=True)
_model.predict([("warmup query", "warmup document text")], show_progress_bar=False)
print(f"reranker_model_loaded model={_model_name}")

app = FastAPI(
    title="Leepi Reranker Service",
    description="Cross-encoder reranking microservice",
    version="1.0.0",
)

# Sentry error tracking (optional — only when SENTRY_DSN is set)
_sentry_dsn = os.environ.get("SENTRY_DSN")
if _sentry_dsn:
    try:
        import sentry_sdk
        from sentry_sdk.integrations.fastapi import FastApiIntegration
        sentry_sdk.init(
            dsn=_sentry_dsn,
            environment=os.environ.get("ENVIRONMENT", "production"),
            traces_sample_rate=0.1,
            send_default_pii=False,
            server_name="reranker-worker",
            integrations=[FastApiIntegration()],
        )
        print("sentry_initialized_reranker")
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class RerankChunk(BaseModel):
    """Single chunk to be reranked."""

    chunk_id: str = ""
    document_id: str = ""
    content: str = ""
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RerankRequest(BaseModel):
    """Rerank request payload."""

    query: str
    chunks: list[RerankChunk]
    top_n: int = 25


class RerankResultItem(BaseModel):
    """Single reranked result."""

    chunk_id: str
    document_id: str
    content: str
    original_score: float
    rerank_score: float
    original_rank: int
    new_rank: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RerankResponse(BaseModel):
    """Rerank response payload."""

    results: list[RerankResultItem]
    latency_ms: int
    model_name: str
    input_count: int
    output_count: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/rerank", response_model=RerankResponse)
def rerank(request: RerankRequest) -> RerankResponse:
    """Rerank chunks using cross-encoder model.

    Accepts query + chunks, scores each (query, chunk.content) pair,
    applies sigmoid normalization, sorts by score, and returns top_n.
    """
    if not request.chunks:
        return RerankResponse(
            results=[],
            latency_ms=0,
            model_name=_model_name,
            input_count=0,
            output_count=0,
        )

    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.perf_counter()

    # Build (query, content) pairs — truncate content to limit
    pairs = [
        (request.query, chunk.content[:_rerank_char_limit])
        for chunk in request.chunks
    ]

    # Run cross-encoder inference (sync, CPU-bound)
    raw_scores = _model.predict(
        pairs,
        batch_size=_batch_size,
        show_progress_bar=False,
    )

    # Sigmoid normalization (cross-encoder rerankers output logits, not probabilities)
    scores = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]

    # Pair chunks with scores, sort descending
    scored = list(zip(request.chunks, scores, range(len(request.chunks))))
    scored.sort(key=lambda x: x[1], reverse=True)

    # Build response — top_n results
    results = []
    for new_rank, (chunk, score, original_rank) in enumerate(scored[: request.top_n]):
        results.append(
            RerankResultItem(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                content=chunk.content,
                original_score=chunk.score,
                rerank_score=score,
                original_rank=original_rank,
                new_rank=new_rank,
                metadata=chunk.metadata,
            )
        )

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    return RerankResponse(
        results=results,
        latency_ms=latency_ms,
        model_name=_model_name,
        input_count=len(request.chunks),
        output_count=len(results),
    )


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check — returns model status."""
    loaded = _model is not None
    return {
        "status": "ok" if loaded else "loading",
        "model_loaded": loaded,
        "model_name": _model_name,
    }
