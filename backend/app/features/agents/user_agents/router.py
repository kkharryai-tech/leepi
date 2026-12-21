"""User-facing Agents API — thin proxy layer over the agent-service microservice.

Responsibilities:
  1. Authentication (get_current_user)
  2. FILE source resolution — replace document_id with extracted text from DB
  3. Proxy to agent-service (RemoteAgentClient)
  4. Record result in WorkflowExecution for history / export / share compatibility
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.agents.user_agents.remote_client import (
    AgentServiceError,
    RemoteAgentClient,
)
from app.features.agents.user_agents.schemas import (
    AgentSource,
    AgentSourceType,
    RunAgentRequest,
    RunAgentResponse,
)
from app.identity.auth.dependencies import get_current_user
from app.platform.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter(tags=["agents"])


# ─── Shared client singleton ───


_agent_client: RemoteAgentClient | None = None


def _get_agent_client() -> RemoteAgentClient:
    """Return a lazily-initialised RemoteAgentClient singleton."""
    global _agent_client
    if _agent_client is None:
        from app.platform.config.settings import get_settings

        settings = get_settings()
        if not settings.agent_service_url:
            raise HTTPException(
                status_code=503,
                detail="Agent service is not configured (AGENT_SERVICE_URL missing)",
            )
        _agent_client = RemoteAgentClient(
            base_url=settings.agent_service_url,
            timeout=settings.agent_service_timeout,
        )
    return _agent_client


# ─── FILE source resolution ───


async def _resolve_file_sources(
    sources: list[AgentSource],
    org_id: str,
    db: AsyncSession,
) -> list[dict[str, Any]]:
    """Resolve FILE sources: replace document_id value with extracted text.

    Agent-service is stateless — it has no access to the main DB or Qdrant.
    For FILE sources, we fetch all chunks from the DB and concatenate them,
    then pass the text as the source value.
    """
    from app.business.documents.models import Document, DocumentChunk

    resolved: list[dict[str, Any]] = []

    for source in sources:
        if source.type == AgentSourceType.FILE:
            document_id = source.value
            try:
                # Verify the document belongs to this org (tenant isolation)
                doc_result = await db.execute(
                    select(Document).where(
                        Document.id == document_id,
                        Document.org_id == org_id,
                        Document.is_deleted.is_(False),
                    )
                )
                doc = doc_result.scalar_one_or_none()
                if not doc:
                    logger.warning(
                        f"agent_file_source_not_found doc_id={document_id} org_id={org_id}"
                    )
                    continue  # Skip inaccessible documents silently

                # Fetch chunks ordered by index — concat to single text block
                chunks_result = await db.execute(
                    select(DocumentChunk)
                    .where(
                        DocumentChunk.document_id == document_id,
                        DocumentChunk.org_id == org_id,
                    )
                    .order_by(DocumentChunk.chunk_index)
                    .limit(200)  # ~200K chars max per document
                )
                chunks = list(chunks_result.scalars().all())

                if not chunks:
                    logger.warning(
                        f"agent_file_source_no_chunks doc_id={document_id}"
                    )
                    continue

                text = "\n\n".join(c.content for c in chunks if c.content)

                resolved.append({
                    "type": "file",
                    "value": text[:100_000],  # safety cap at 100K chars
                    "label": source.label or doc.title or document_id,
                })

            except Exception as e:
                logger.error(
                    f"agent_file_source_resolution_failed doc_id={document_id} error={e}"
                )
                continue  # Skip failed document; agent handles partial source sets
        else:
            resolved.append({
                "type": source.type.value,
                "value": source.value,
                "label": source.label,
            })

    return resolved


# ─── Background task for async agent execution ───


async def _run_agent_background(
    execution_id: str,
    slug: str,
    user_id: str,
    org_id: str,
    resolved_sources: list[dict],
    prompt: str,
    options: dict,
) -> None:
    """Run agent pipeline in background with isolated DB session.

    Same pattern as run_workflow_background in dependencies.py —
    creates its own AsyncSession so it doesn't share the request session.
    """
    from app.features.agents.repository import WorkflowExecutionRepository
    from app.platform.database.connection import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        repo = WorkflowExecutionRepository(session)
        start_ms = int(time.monotonic() * 1000)
        try:
            client = _get_agent_client()
            result = await client.run_agent(
                slug=slug,
                user_id=user_id,
                org_id=org_id,
                sources=resolved_sources,
                prompt=prompt,
                options=options,
            )
            elapsed = int(time.monotonic() * 1000) - start_ms
            sections = result.get("sections", [])
            metadata = result.get("metadata", {})

            # Update execution with results
            execution = await repo.update_status_by_id(
                execution_id, org_id, "completed",
                steps_completed=1,
                execution_time_ms=elapsed,
            )
            if execution:
                execution.structured_data = {"sections": sections, "metadata": metadata}
            await session.commit()

            logger.info(
                f"agent_bg_completed slug={slug} execution_id={execution_id} "
                f"sections={len(sections)} elapsed_ms={elapsed}"
            )
        except Exception as e:
            logger.error(f"agent_bg_failed slug={slug} execution_id={execution_id} error={e}")
            try:
                await repo.update_status_by_id(
                    execution_id, org_id, "failed", str(e)[:500],
                )
                await session.commit()
            except Exception as inner:
                logger.error(
                    f"agent_bg_status_update_failed execution_id={execution_id} error={inner}"
                )


# ─── Endpoints ───


@router.get("")
async def list_agents(current_user=Depends(get_current_user)):
    """List all available agents and their metadata (input fields, accepted sources)."""
    client = _get_agent_client()
    try:
        return await client.list_agents()
    except AgentServiceError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from e


@router.get("/{slug}")
async def get_agent(slug: str, current_user=Depends(get_current_user)):
    """Get metadata for a single agent."""
    client = _get_agent_client()
    try:
        return await client.get_agent(slug)
    except AgentServiceError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail) from e


@router.post("/{slug}/run", response_model=RunAgentResponse, status_code=202)
async def run_agent(
    slug: str,
    request: RunAgentRequest,
    background_tasks: BackgroundTasks,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Execute an agent with the provided sources and prompt.

    Returns 202 immediately and runs the agent pipeline in background.
    Frontend polls GET /workflows/executions/{id} for results.

    Pipeline:
      1. Resolve FILE sources (fetch text from DocumentChunk table)
      2. Create WorkflowExecution record (status=pending)
      3. Launch background task → agent-service call → persist results
      4. Return execution_id immediately
    """
    from app.features.agents.models import WorkflowExecution
    from app.features.agents.repository import WorkflowExecutionRepository

    org_id = str(current_user.org_id)
    user_id = str(current_user.id)

    # Validate that there is at least one non-empty source
    if not request.sources:
        raise HTTPException(status_code=400, detail="At least one source is required")

    # Step 1: Resolve FILE sources to text (must happen in request scope
    # because we need the request-scoped DB session for tenant-isolated queries)
    resolved_sources = await _resolve_file_sources(request.sources, org_id, db)
    if not resolved_sources:
        raise HTTPException(
            status_code=400,
            detail="No valid sources after resolution. Check document access.",
        )

    # Step 2: Create WorkflowExecution record (status=pending)
    repo = WorkflowExecutionRepository(db)
    execution = WorkflowExecution(
        workflow_name=f"agent:{slug}",
        vertical="agents",
        status="pending",
        input_query=request.prompt or (resolved_sources[0].get("label", "") if resolved_sources else ""),
        org_id=org_id,
        created_by_id=user_id,
        steps_total=1,
        steps_completed=0,
    )
    execution = await repo.create(execution)
    await db.commit()

    # Step 3: Launch background task and return immediately
    background_tasks.add_task(
        _run_agent_background,
        execution_id=str(execution.id),
        slug=slug,
        user_id=user_id,
        org_id=org_id,
        resolved_sources=resolved_sources,
        prompt=request.prompt,
        options=request.options,
    )

    logger.info(
        f"agent_run_accepted slug={slug} execution_id={execution.id}"
    )

    return RunAgentResponse(
        execution_id=execution.id,
        sections=[],
        metadata={},
    )
