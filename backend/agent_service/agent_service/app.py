"""Leepi Agent Service — FastAPI microservice for user-facing AI agents.

Agents: presentation, flashcards, quiz.
Loads the embedding model once at module level (before gunicorn forks)
so workers share model memory via copy-on-write. Designed to run with
gunicorn --preload.

Usage:
    gunicorn agent_service.app:app --bind 0.0.0.0:8000 --workers 2 \
        --preload --timeout 300 --worker-class uvicorn.workers.UvicornWorker
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from agent_service.config import config
from agent_service.schemas import (
    AgentInfo,
    AgentRunRequest,
    AgentRunResponse,
    HealthResponse,
    HistoryResponse,
    RecentSource,
    RecentSourcesResponse,
    RunSummary,
    SimilarRunsResponse,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

# Pre-load embedding model before gunicorn fork (CoW sharing)
from agent_service.history import _get_embedder  # noqa: E402

try:
    _get_embedder()
except Exception as e:
    logger.warning(f"embedding_preload_failed error={e}")

# Sentry (optional)
_sentry_dsn = config.sentry_dsn
if _sentry_dsn:
    try:
        import sentry_sdk
        from sentry_sdk.integrations.fastapi import FastApiIntegration

        sentry_sdk.init(
            dsn=_sentry_dsn,
            environment=config.environment,
            traces_sample_rate=0.1,
            send_default_pii=False,
            server_name="agent-service",
            integrations=[FastApiIntegration()],
        )
        logger.info("sentry_initialized_agent_service")
    except Exception as e:
        logger.warning(f"sentry_init_failed error={e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init DB + register agents. Shutdown: dispose connections."""
    from agent_service.db.engine import dispose_engine, init_db
    from agent_service.gemini import GeminiVideoService
    from agent_service.registry import registry
    from agent_service.url_extractor import UrlContentExtractor

    # Init DB
    await init_db()
    logger.info("database_initialized")

    # Register agents
    gemini = GeminiVideoService()
    url_extractor = UrlContentExtractor()

    from agent_service.agents.flashcard import FlashcardAgent
    from agent_service.agents.presentation import PresentationAgent
    from agent_service.agents.quiz import QuizAgent
    from agent_service.content_extractor import ContentExtractor

    content_extractor = ContentExtractor(gemini=gemini, url_extractor=url_extractor)

    registry.register(PresentationAgent(gemini=gemini, url_extractor=url_extractor))
    registry.register(FlashcardAgent(extractor=content_extractor))
    registry.register(QuizAgent(extractor=content_extractor))
    logger.info(f"agents_registered count={len(registry.slugs())} slugs={registry.slugs()}")

    yield

    # Cleanup
    await url_extractor.close()
    await dispose_engine()
    logger.info("agent_service_shutdown")


app = FastAPI(
    title="Leepi Agent Service",
    description="Microservice for user-facing AI agents",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Health ───


@app.get("/health", response_model=HealthResponse)
async def health():
    from agent_service.registry import registry

    db_status = "unknown"
    try:
        from agent_service.db.engine import get_engine

        async with get_engine().connect() as conn:
            await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        db_status = "connected"
    except Exception:
        db_status = "disconnected"

    return HealthResponse(
        status="ok",
        agents=registry.slugs(),
        db=db_status,
    )


# ─── List Agents ───


@app.get("/agents/", response_model=list[AgentInfo])
async def list_agents():
    from agent_service.registry import registry

    return registry.list_agents()


# ─── History (must be registered BEFORE /agents/{slug} to avoid capture) ───


@app.get("/agents/history", response_model=HistoryResponse)
async def get_history(
    user_id: str = Query(...),
    agent: str | None = Query(None),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    from agent_service.db.engine import get_session
    from agent_service.repository import AgentRepository

    async with get_session() as session:
        repo = AgentRepository(session)
        runs, total = await repo.get_user_runs(
            user_id=user_id,
            agent_slug=agent,
            limit=limit,
            offset=offset,
        )

        return HistoryResponse(
            runs=[
                RunSummary(
                    run_id=run.id,
                    agent_slug=run.agent_slug,
                    prompt=run.prompt,
                    options=run.options or {},
                    sections_count=len(run.sections) if run.sections else 0,
                    sources_count=0,
                    created_at=run.created_at,
                )
                for run in runs
            ],
            total=total,
        )


@app.get("/agents/history/similar", response_model=SimilarRunsResponse)
async def get_similar_runs(
    user_id: str = Query(...),
    prompt: str = Query(..., min_length=3),
    agent: str | None = Query(None),
    limit: int = Query(5, ge=1, le=20),
):
    from agent_service.db.engine import get_session
    from agent_service.history import HistoryService

    async with get_session() as session:
        history = HistoryService(session)
        similar = await history.get_similar_runs(
            user_id=user_id,
            prompt=prompt,
            agent_slug=agent,
            limit=limit,
        )

        return SimilarRunsResponse(
            runs=[
                RunSummary(
                    run_id=r["run_id"],
                    agent_slug=r["agent_slug"],
                    prompt=r["prompt"],
                    options=r["options"],
                    sections_count=r["sections_count"],
                    sources_count=0,
                    created_at=r["created_at"],
                    similarity_score=r["similarity_score"],
                )
                for r in similar
            ]
        )


@app.get("/agents/sources/recent", response_model=RecentSourcesResponse)
async def get_recent_sources(
    user_id: str = Query(...),
    limit: int = Query(10, ge=1, le=50),
):
    from agent_service.db.engine import get_session
    from agent_service.history import HistoryService

    async with get_session() as session:
        history = HistoryService(session)
        sources = await history.get_recent_sources(user_id=user_id, limit=limit)

        return RecentSourcesResponse(
            sources=[
                RecentSource(
                    type=s.type,
                    value=s.value,
                    label=s.label,
                    last_used_at=s.last_used_at,
                    use_count=s.use_count,
                )
                for s in sources
            ]
        )


@app.get("/agents/runs/{run_id}")
async def get_run(run_id: UUID):
    from agent_service.db.engine import get_session
    from agent_service.repository import AgentRepository

    async with get_session() as session:
        repo = AgentRepository(session)
        run = await repo.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        sources = await repo.get_sources_for_run(run_id)

        return {
            "run_id": str(run.id),
            "agent_slug": run.agent_slug,
            "prompt": run.prompt,
            "options": run.options,
            "status": run.status,
            "sections": run.sections,
            "metadata": run.run_metadata,
            "error": run.error,
            "sources": [
                {"type": s.type, "value": s.value, "label": s.label}
                for s in sources
            ],
            "created_at": run.created_at.isoformat(),
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        }


@app.get("/agents/{slug}", response_model=AgentInfo)
async def get_agent(slug: str):
    from agent_service.registry import registry

    agent = registry.get(slug)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{slug}' not found")
    return agent.info


# ─── Run Agent ───


@app.post("/agents/{slug}/run", response_model=AgentRunResponse)
async def run_agent(slug: str, request: AgentRunRequest):
    from agent_service.db.engine import get_session
    from agent_service.history import embed_text
    from agent_service.registry import registry
    from agent_service.repository import AgentRepository

    agent = registry.get(slug)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{slug}' not found")

    # Validate sources
    if len(request.sources) > agent.max_sources:
        raise HTTPException(
            status_code=400,
            detail=f"Too many sources: {len(request.sources)} > {agent.max_sources}",
        )

    async with get_session() as session:
        repo = AgentRepository(session)

        # Create run record
        run = await repo.create_run(
            user_id=request.user_id,
            org_id=request.org_id,
            agent_slug=slug,
            prompt=request.prompt,
            options=request.options,
            sources=request.sources,
        )
        run_id = run.id

        try:
            # Execute agent pipeline
            result = await agent.run(
                sources=request.sources,
                prompt=request.prompt,
                options=request.options,
            )

            # Store results
            await repo.complete_run(
                run_id=run_id,
                sections=result.sections,
                metadata=result.metadata,
            )

            # Embed prompt for similarity search (non-blocking)
            if request.prompt.strip():
                try:
                    embedding = embed_text(request.prompt)
                    await repo.update_embedding(run_id, embedding)
                except Exception as e:
                    logger.warning(f"embedding_failed run_id={run_id} error={e}")

            return AgentRunResponse(
                run_id=run_id,
                sections=result.sections,
                metadata=result.metadata,
            )

        except Exception as e:
            await repo.fail_run(run_id=run_id, error=str(e))
            logger.error(f"agent_run_failed slug={slug} run_id={run_id} error={e}")
            raise HTTPException(status_code=500, detail=str(e))

