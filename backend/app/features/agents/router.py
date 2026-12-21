"""FastAPI router for Agent Orchestrator workflows.

Provides REST API endpoints for:
- Listing available workflows by vertical
- Executing workflows (non-blocking)
- Polling execution status and results
- Quota checking
- Document auto-triage
- Execution cancellation

All endpoints require authentication and filter by org_id.
Background tasks use isolated DB sessions via run_workflow_background().
"""

from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response as RawResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.config.verticals import DEFAULT_VERTICAL
from app.platform.logging import get_logger
from app.platform.database import get_db
from app.features.agents.models import WorkflowExecution
from app.identity.auth.dependencies import get_current_user

from app.features.agents.exceptions import (
    AgentExecutionError,
    WorkflowNotFoundError,
    WorkflowQuotaExceededError,
    WorkflowConcurrencyExceededError,
)
from app.features.agents.schemas import (
    ApprovalRequest,
    CreateCustomWorkflowRequest,
    CreateShareRequest,
    CustomWorkflowResponse,
    CustomWorkflowSlimResponse,
    ExecuteWorkflowRequest,
    GenerateAndRunRequest,
    GenerateWorkflowRequest,
    UpdateSectionRequest,
    WorkflowExecutionResponse,
    WorkflowListResponse,
)

logger = get_logger(__name__)

router = APIRouter(tags=["workflows"])


# ---------------------------------------------------------------------------
# DI factories
# ---------------------------------------------------------------------------

_concurrency_guard = None


def _get_workflow_service(db: AsyncSession = Depends(get_db)):
    """Request-scoped WorkflowService with real dependencies.

    Uses dependencies.py to wire all agents, orchestrator, router,
    repos, and quota manager. DB session is request-scoped.
    """
    from app.features.agents.dependencies import get_workflow_service
    return get_workflow_service(db=db)


def get_concurrency_guard():
    """Dependency — returns singleton WorkflowConcurrencyGuard."""
    global _concurrency_guard
    if _concurrency_guard is None:
        from app.features.agents.quota import WorkflowConcurrencyGuard
        _concurrency_guard = WorkflowConcurrencyGuard()
    return _concurrency_guard


# =============================================================================
# List Workflows
# =============================================================================

@router.get("")
async def list_workflows(
    vertical: Optional[str] = Query(None, description="Filter by vertical"),
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """List available workflows grouped by vertical.

    Includes built-in (Python + JSON) and custom (user-created) workflows.

    Returns:
        Dict mapping vertical names to lists of workflow info dicts.
    """
    org_id = str(current_user.org_id)
    result = await service.list_workflows(vertical=vertical, org_id=org_id)
    logger.info(f"workflows_listed org_id={org_id} vertical={vertical}")
    return result


# =============================================================================
# Execute Workflow
# =============================================================================

@router.post("/execute", status_code=status.HTTP_202_ACCEPTED)
async def execute_workflow(
    request: ExecuteWorkflowRequest,
    background_tasks: BackgroundTasks,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
    guard=Depends(get_concurrency_guard),
) -> dict[str, Any]:
    """Start a workflow execution (non-blocking).

    Checks concurrency limit before creating execution record.
    Creates a pending execution record and launches background processing
    with an isolated DB session (not the request session).
    Releases concurrency slot when background task completes.

    Returns:
        Dict with execution_id, status, and optional cached flag.
    """
    org_id = str(current_user.org_id)
    user_id = str(current_user.id)
    tier = getattr(current_user, "subscription_tier", "free")
    if hasattr(tier, "value"):
        tier = tier.value

    # Check concurrency limit before starting
    acquired = await guard.try_acquire(org_id, tier)
    if not acquired:
        logger.warning(f"workflow_concurrency_exceeded org_id={org_id} tier={tier}")
        return JSONResponse(
            status_code=402,
            content={
                "detail": "You've reached the concurrent workflow limit on your plan. "
                "Upgrade for more parallel executions.",
                "error_code": "TIER_LIMIT",
                "required_tier": "pro" if tier in ("free", "starter") else "business",
                "feature": "workflow_concurrency",
            },
        )

    try:
        result = await service.start_execution(
            workflow_name=request.workflow_name or "",
            query=request.query,
            document_ids=request.document_ids,
            org_id=org_id,
            user_id=user_id,
            idempotency_key=request.idempotency_key,
            tier=tier,
        )

        # Launch background execution with isolated session
        if not result.get("cached"):
            async def _run_and_release(exec_id: str, o_id: str, t: str):
                try:
                    from app.features.agents.dependencies import (
                        run_workflow_background,
                    )
                    await run_workflow_background(exec_id, o_id, t)
                finally:
                    guard.release(o_id)

            background_tasks.add_task(
                _run_and_release,
                exec_id=str(result["execution_id"]),
                o_id=org_id,
                t=tier,
            )
        else:
            # Cached result — release slot immediately
            guard.release(org_id)

        return {
            "execution_id": str(result["execution_id"]),
            "status": result["status"],
            "cached": result.get("cached", False),
        }
    except WorkflowNotFoundError as e:
        guard.release(org_id)
        logger.exception(f"execute_workflow_not_found org_id={org_id} error={e}")
        raise HTTPException(status_code=404, detail="Workflow not found")
    except WorkflowQuotaExceededError as e:
        guard.release(org_id)
        logger.warning(f"execute_workflow_quota_exceeded org_id={org_id} error={e}")
        return JSONResponse(
            status_code=402,
            content={
                "detail": "Monthly workflow quota exceeded. "
                "Upgrade your plan for more workflow runs.",
                "error_code": "TIER_LIMIT",
                "required_tier": "starter" if tier == "free" else "pro",
                "feature": "workflow_quota",
            },
        )
    except AgentExecutionError as e:
        guard.release(org_id)
        logger.exception(f"execute_workflow_agent_error org_id={org_id} error={e}")
        raise HTTPException(status_code=400, detail="Workflow execution failed")
    except Exception:
        guard.release(org_id)
        raise


# =============================================================================
# Get Execution Detail
# =============================================================================

@router.get("/executions/{execution_id}")
async def get_execution(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Get execution detail by ID.

    Returns:
        Execution record with status, progress, and results.
    """
    org_id = str(current_user.org_id)
    execution = await service.get_execution(execution_id, org_id)

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    return WorkflowExecutionResponse.model_validate(execution).model_dump()


# =============================================================================
# Nano-App: Edit Section
# =============================================================================


@router.patch("/executions/{execution_id}/sections/{section_id}")
async def update_section(
    execution_id: str,
    section_id: str,
    request: UpdateSectionRequest,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Update a single section's data in a nano-app execution.

    Enables interactive editing of generated sections (tables, checklists,
    kanban cards, etc.) without re-running the entire workflow.

    Returns:
        Confirmation with execution_id, section_id, and updated data.
    """
    from app.features.agents.repository import WorkflowExecutionRepository

    org_id = str(current_user.org_id)
    repo = WorkflowExecutionRepository(db)

    try:
        result = await repo.update_section(
            execution_id=execution_id,
            org_id=org_id,
            section_id=section_id,
            data=request.data,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # #1: Reject edits on running/pending executions
    if result == "STATUS_NOT_EDITABLE":
        raise HTTPException(status_code=409, detail="Cannot edit sections while execution is running")

    if not result:
        raise HTTPException(status_code=404, detail="Execution or section not found")

    # #9: Commit with error handling
    try:
        await db.commit()
    except Exception as e:
        await db.rollback()
        logger.error(f"section_update_commit_failed execution_id={execution_id} error={e}")
        raise HTTPException(status_code=500, detail="Failed to save changes")

    # #10: Return updated data so frontend can sync
    return {"ok": True, "execution_id": execution_id, "section_id": section_id,
            "updated_data": request.data}


# =============================================================================
# Export Execution as PPTX
# =============================================================================

@router.get("/executions/{execution_id}/export/pptx")
async def export_execution_pptx(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> StreamingResponse:
    """Export workflow execution results as a PPTX slide deck.

    Converts structured JSON sections into a branded PowerPoint presentation.
    Requires the execution to be completed with structured_json output.

    Returns:
        StreamingResponse with PPTX file.
    """
    from app.platform.config import get_settings

    settings = get_settings()
    if not settings.enable_pptx_export:
        raise HTTPException(status_code=404, detail="PPTX export is not enabled")

    org_id = str(current_user.org_id)
    execution = await service.get_execution(execution_id, org_id)

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    if execution.status != "completed":
        raise HTTPException(status_code=400, detail="Execution is not completed")

    from app.features.agents.export.section_extractor import extract_raw_sections
    from app.features.agents.export.pptx_generator import PptxGenerator

    sections = extract_raw_sections(execution)
    if not sections:
        raise HTTPException(
            status_code=400,
            detail="No structured sections available for export",
        )

    generator = PptxGenerator()
    pptx_buf = generator.generate(sections)

    workflow_name = getattr(execution, "workflow_name", "workflow")
    filename = f"{workflow_name}_export.pptx"

    logger.info(
        f"pptx_export_success execution_id={execution_id} "
        f"sections={len(sections)} org_id={org_id}"
    )

    return RawResponse(
        content=pptx_buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =============================================================================
# PDF Export
# =============================================================================


@router.get("/executions/{execution_id}/export/pdf")
async def export_execution_pdf(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> StreamingResponse:
    """Export workflow execution results as a branded PDF.

    Returns:
        StreamingResponse with PDF file.
    """
    from app.platform.config import get_settings

    settings = get_settings()
    if not settings.enable_pdf_export:
        raise HTTPException(status_code=404, detail="PDF export is not enabled")

    org_id = str(current_user.org_id)
    execution = await service.get_execution(execution_id, org_id)

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")
    if execution.status != "completed":
        raise HTTPException(status_code=400, detail="Execution is not completed")

    from app.features.agents.export.section_extractor import extract_sections_from_execution
    from app.platform.export import PdfExporter

    sections = extract_sections_from_execution(execution)
    if not sections:
        raise HTTPException(status_code=400, detail="No structured sections available for export")

    workflow_name = getattr(execution, "workflow_name", "workflow")
    pdf_buf = PdfExporter().generate(sections, title=workflow_name)
    filename = f"{workflow_name}_export.pdf"

    logger.info(f"pdf_export_success execution_id={execution_id} sections={len(sections)} org_id={org_id}")

    return RawResponse(
        content=pdf_buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =============================================================================
# CSV Export
# =============================================================================


@router.get("/executions/{execution_id}/export/csv")
async def export_execution_csv(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> StreamingResponse:
    """Export workflow execution results as a CSV file.

    Returns:
        StreamingResponse with CSV file.
    """
    from app.platform.config import get_settings

    settings = get_settings()
    if not settings.enable_csv_export:
        raise HTTPException(status_code=404, detail="CSV export is not enabled")

    org_id = str(current_user.org_id)
    execution = await service.get_execution(execution_id, org_id)

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")
    if execution.status != "completed":
        raise HTTPException(status_code=400, detail="Execution is not completed")

    from app.features.agents.export.section_extractor import extract_sections_from_execution
    from app.platform.export import CsvExporter

    sections = extract_sections_from_execution(execution)
    if not sections:
        raise HTTPException(status_code=400, detail="No structured sections available for export")

    workflow_name = getattr(execution, "workflow_name", "workflow")
    csv_buf = CsvExporter().generate_from_sections(sections)
    filename = f"{workflow_name}_export.csv"

    logger.info(f"csv_export_success execution_id={execution_id} sections={len(sections)} org_id={org_id}")

    return StreamingResponse(
        csv_buf,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# =============================================================================
# Sharing — Authenticated Endpoints
# =============================================================================


@router.post("/executions/{execution_id}/share", status_code=status.HTTP_201_CREATED)
async def create_execution_share(
    execution_id: str,
    body: CreateShareRequest = None,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Create a shareable public link for a workflow execution result.

    Idempotent — returns existing share if one is already active.

    Returns:
        ShareResponse with token and URL.
    """
    from app.platform.config import get_settings
    from app.features.agents.schemas import CreateShareRequest, ShareResponse
    from app.features.agents.repository import ExecutionShareRepository
    from app.features.agents.models import ExecutionShare
    import secrets

    settings = get_settings()
    if not settings.enable_workflow_sharing:
        raise HTTPException(status_code=404, detail="Workflow sharing is not enabled")

    if body is None:
        body = CreateShareRequest()

    org_id = str(current_user.org_id)
    execution = await service.get_execution(execution_id, org_id)

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")
    if execution.status != "completed":
        raise HTTPException(status_code=400, detail="Only completed executions can be shared")

    share_repo = ExecutionShareRepository(db)

    # Idempotent: return existing share if active
    existing = await share_repo.get_by_execution(execution_id, org_id)
    if existing:
        share_url = _build_share_url(existing.share_token)
        return ShareResponse(
            share_token=existing.share_token,
            share_url=share_url,
            expires_at=existing.expires_at,
            access_count=existing.access_count,
            created_at=existing.created_at,
        ).model_dump(mode="json")

    # Create new share
    from datetime import datetime, timedelta, timezone

    token = secrets.token_urlsafe(24)
    expires_at = None
    if body.expires_in_hours:
        expires_at = datetime.now(timezone.utc) + timedelta(hours=body.expires_in_hours)

    share = ExecutionShare(
        share_token=token,
        execution_id=execution_id,
        org_id=org_id,
        created_by_id=str(current_user.id),
        expires_at=expires_at,
        is_gallery_listed=body.list_in_gallery,
        gallery_title=body.gallery_title,
        creator_display_name=body.creator_display_name,
    )
    await share_repo.create(share)
    await db.commit()

    share_url = _build_share_url(token)
    logger.info(f"execution_share_created execution_id={execution_id} token={token[:8]}... org_id={org_id}")

    return ShareResponse(
        share_token=token,
        share_url=share_url,
        expires_at=expires_at,
        access_count=0,
        created_at=share.created_at,
    ).model_dump(mode="json")


@router.delete("/executions/{execution_id}/share", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_execution_share(
    execution_id: str,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    """Revoke the shareable link for a workflow execution.

    Returns:
        204 No Content on success, 404 if no active share found.
    """
    from app.platform.config import get_settings
    from app.features.agents.repository import ExecutionShareRepository

    settings = get_settings()
    if not settings.enable_workflow_sharing:
        raise HTTPException(status_code=404, detail="Workflow sharing is not enabled")

    org_id = str(current_user.org_id)
    share_repo = ExecutionShareRepository(db)
    revoked = await share_repo.revoke(execution_id, org_id)
    await db.commit()

    if not revoked:
        raise HTTPException(status_code=404, detail="No active share found for this execution")

    logger.info(f"execution_share_revoked execution_id={execution_id} org_id={org_id}")


@router.get("/executions/share-statuses")
async def get_share_statuses(
    ids: str = Query(..., description="Comma-separated execution IDs"),
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Get share status for multiple executions (batch).

    Args:
        ids: Comma-separated execution IDs.

    Returns:
        Dict mapping execution_id to ShareStatusResponse (null if not shared).
    """
    from app.platform.config import get_settings
    from app.features.agents.repository import ExecutionShareRepository
    from app.features.agents.schemas import ShareStatusResponse

    settings = get_settings()
    if not settings.enable_workflow_sharing:
        raise HTTPException(status_code=404, detail="Workflow sharing is not enabled")

    org_id = str(current_user.org_id)
    execution_ids = [eid.strip() for eid in ids.split(",") if eid.strip()][:50]

    share_repo = ExecutionShareRepository(db)
    shares = await share_repo.get_by_execution_ids(execution_ids, org_id)

    share_map = {s.execution_id: s for s in shares}
    result = {}
    for eid in execution_ids:
        share = share_map.get(eid)
        if share:
            result[eid] = ShareStatusResponse(
                is_shared=True,
                share_token=share.share_token,
                share_url=_build_share_url(share.share_token),
                access_count=share.access_count,
            ).model_dump()
        else:
            result[eid] = None

    return result


def _build_share_url(token: str) -> str:
    """Build the frontend share URL from a token.

    Args:
        token: Share token.

    Returns:
        Full URL (e.g., https://leepi.ai/share/{token}).
    """
    from app.platform.config import get_settings
    settings = get_settings()
    frontend_url = getattr(settings, "frontend_url", "https://leepi.ai")
    return f"{frontend_url}/share/{token}"


# =============================================================================
# Public Shared Endpoints (no auth)
# =============================================================================

public_router = APIRouter(tags=["shared-workflows"])


@public_router.get("/shared/{token}")
async def get_shared_execution(
    token: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """View a shared workflow execution result (public — no auth required).

    The share token IS the authorization.

    Returns:
        SharedExecutionResponse with sections for SmartCardRenderer.
    """
    from app.platform.config import get_settings
    from app.features.agents.repository import ExecutionShareRepository
    from app.features.agents.schemas import SharedExecutionResponse
    from app.features.agents.export.section_extractor import extract_raw_sections
    from datetime import datetime, timezone

    settings = get_settings()
    if not settings.enable_workflow_sharing:
        raise HTTPException(status_code=404, detail="Sharing is not available")

    share_repo = ExecutionShareRepository(db)
    share = await share_repo.get_by_token(token)

    if not share:
        raise HTTPException(status_code=404, detail="Share link not found or has been revoked")

    # Check expiry
    if share.expires_at and datetime.now(timezone.utc) > share.expires_at:
        raise HTTPException(status_code=410, detail="Share link has expired")

    # Increment access count
    await share_repo.increment_access_count(share.id)

    # Load execution (bypass org filter — token IS the auth)
    stmt = select(WorkflowExecution).where(
        WorkflowExecution.id == share.execution_id,
        WorkflowExecution.is_deleted == False,  # noqa: E712
    )
    result = await db.execute(stmt)
    execution = result.scalar_one_or_none()

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    await db.commit()

    sections = extract_raw_sections(execution)

    data = SharedExecutionResponse(
        workflow_name=execution.workflow_name,
        vertical=execution.vertical,
        status=execution.status,
        input_query=execution.input_query or "",
        sections=sections,
        execution_time_ms=execution.execution_time_ms,
        created_at=execution.created_at,
        share_token=token,
    ).model_dump(mode="json")
    return JSONResponse(
        content=data,
        headers={
            "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
            "Vary": "Accept-Encoding",
        },
    )


@public_router.get("/shared/{token}/export/pptx")
async def export_shared_pptx(
    token: str,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Export shared execution as PPTX (public — no auth)."""
    execution, share_token = await _get_shared_execution(token, db)
    from app.features.agents.export.section_extractor import extract_raw_sections
    from app.features.agents.export.pptx_generator import PptxGenerator

    sections = extract_raw_sections(execution)
    if not sections:
        raise HTTPException(status_code=400, detail="No sections available")

    pptx_buf = PptxGenerator().generate(sections)
    filename = f"{execution.workflow_name}_shared.pptx"
    return RawResponse(
        content=pptx_buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@public_router.get("/shared/{token}/export/pdf")
async def export_shared_pdf(
    token: str,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Export shared execution as PDF (public — no auth)."""
    execution, share_token = await _get_shared_execution(token, db)
    from app.features.agents.export.section_extractor import extract_sections_from_execution
    from app.platform.export import PdfExporter

    sections = extract_sections_from_execution(execution)
    if not sections:
        raise HTTPException(status_code=400, detail="No sections available")

    pdf_buf = PdfExporter().generate(sections, title=execution.workflow_name)
    filename = f"{execution.workflow_name}_shared.pdf"
    return RawResponse(
        content=pdf_buf.getvalue(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@public_router.get("/shared/{token}/export/csv")
async def export_shared_csv(
    token: str,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Export shared execution as CSV (public — no auth)."""
    execution, share_token = await _get_shared_execution(token, db)
    from app.features.agents.export.section_extractor import extract_sections_from_execution
    from app.platform.export import CsvExporter

    sections = extract_sections_from_execution(execution)
    if not sections:
        raise HTTPException(status_code=400, detail="No sections available")

    csv_buf = CsvExporter().generate_from_sections(sections)
    filename = f"{execution.workflow_name}_shared.csv"
    return StreamingResponse(
        csv_buf,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


async def _get_shared_execution(token: str, db: AsyncSession):
    """Validate share token and load execution (shared helper).

    Args:
        token: Share token string.
        db: Database session.

    Returns:
        Tuple of (WorkflowExecution, share_token).

    Raises:
        HTTPException: On invalid/expired/revoked token.
    """
    from app.platform.config import get_settings
    from app.features.agents.repository import ExecutionShareRepository
    from datetime import datetime, timezone

    settings = get_settings()
    if not settings.enable_workflow_sharing:
        raise HTTPException(status_code=404, detail="Sharing is not available")

    share_repo = ExecutionShareRepository(db)
    share = await share_repo.get_by_token(token)

    if not share:
        raise HTTPException(status_code=404, detail="Share link not found or has been revoked")

    if share.expires_at and datetime.now(timezone.utc) > share.expires_at:
        raise HTTPException(status_code=410, detail="Share link has expired")

    stmt = select(WorkflowExecution).where(
        WorkflowExecution.id == share.execution_id,
        WorkflowExecution.is_deleted == False,  # noqa: E712
    )
    result = await db.execute(stmt)
    execution = result.scalar_one_or_none()

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    return execution, token


# =============================================================================
# Public Gallery
# =============================================================================


@public_router.get("/shared/gallery")
async def list_gallery(
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
    sort: str = Query("trending", pattern="^(trending|newest)$"),
    vertical: Optional[str] = Query(None, max_length=50),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Browse public nano-app gallery (no auth required).

    Returns gallery-listed shares with safe public fields only.
    No org_id, document_ids, or input_query in response.
    """
    from app.platform.config import get_settings
    from app.features.agents.repository import ExecutionShareRepository
    from app.features.agents.schemas import GalleryItemResponse, GalleryListResponse
    from app.features.agents.export.section_extractor import extract_raw_sections

    settings = get_settings()
    if not settings.enable_gallery:
        raise HTTPException(status_code=404, detail="Gallery is not available")

    share_repo = ExecutionShareRepository(db)

    try:
        rows = await share_repo.list_gallery(offset, limit, vertical, sort)
        total = await share_repo.count_gallery(vertical)
    except Exception as e:
        logger.error(f"gallery_list_error error={e}")
        raise HTTPException(status_code=500, detail="Gallery temporarily unavailable")

    items = []
    for share, execution in rows:
        # Extract section types from structured_data without full deserialization
        section_types: list[str] = []
        try:
            raw_data = execution.structured_data or {}
            raw_sections = raw_data.get("sections", [])
            section_types = list(dict.fromkeys(
                s.get("type", "text") for s in raw_sections if isinstance(s, dict)
            ))
        except (TypeError, AttributeError):
            pass

        items.append(GalleryItemResponse(
            share_token=share.share_token,
            title=share.gallery_title or execution.workflow_name or "Untitled",
            vertical=execution.vertical,
            section_types=section_types,
            access_count=share.access_count,
            creator_display_name=share.creator_display_name,
            created_at=share.created_at,
        ))

    logger.info(
        f"gallery_list_served offset={offset} limit={limit} sort={sort} "
        f"vertical={vertical} total={total} returned={len(items)}"
    )

    data = GalleryListResponse(
        items=items, total=total, offset=offset, limit=limit,
    ).model_dump(mode="json")

    return JSONResponse(
        content=data,
        headers={
            "Cache-Control": "public, max-age=300, stale-while-revalidate=3600",
            "Vary": "Accept-Encoding",
        },
    )


@public_router.get("/shared/gallery/verticals")
async def list_gallery_verticals(
    db: AsyncSession = Depends(get_db),
) -> list[str]:
    """List distinct verticals in the gallery (no auth required)."""
    from app.platform.config import get_settings
    from app.features.agents.repository import ExecutionShareRepository

    settings = get_settings()
    if not settings.enable_gallery:
        raise HTTPException(status_code=404, detail="Gallery is not available")

    share_repo = ExecutionShareRepository(db)

    try:
        verticals = await share_repo.get_gallery_verticals()
    except Exception as e:
        logger.error(f"gallery_verticals_error error={e}")
        verticals = []

    logger.debug(f"gallery_verticals_served count={len(verticals)}")

    return JSONResponse(
        content=verticals,
        headers={
            "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
        },
    )


@public_router.get("/shared/{token}/embed")
async def get_shared_execution_embed(
    token: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """View shared execution for iframe embedding (no auth, allows framing)."""
    from app.features.agents.repository import ExecutionShareRepository
    from app.features.agents.schemas import SharedExecutionResponse
    from app.features.agents.export.section_extractor import extract_raw_sections
    from datetime import datetime, timezone

    share_repo = ExecutionShareRepository(db)
    share = await share_repo.get_by_token(token)

    if not share:
        raise HTTPException(status_code=404, detail="Share not found")

    if share.expires_at and datetime.now(timezone.utc) > share.expires_at:
        raise HTTPException(status_code=410, detail="Share link has expired")

    await share_repo.increment_access_count(share.id)
    logger.info(f"embed_view token={token[:8]}...")

    stmt = select(WorkflowExecution).where(
        WorkflowExecution.id == share.execution_id,
        WorkflowExecution.is_deleted == False,  # noqa: E712
    )
    result = await db.execute(stmt)
    execution = result.scalar_one_or_none()

    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    await db.commit()

    sections = extract_raw_sections(execution)
    data = SharedExecutionResponse(
        workflow_name=execution.workflow_name,
        vertical=execution.vertical,
        status=execution.status,
        input_query=execution.input_query or "",
        sections=sections,
        execution_time_ms=execution.execution_time_ms,
        created_at=execution.created_at,
        share_token=token,
    ).model_dump(mode="json")

    return JSONResponse(
        content=data,
        headers={
            "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
            "X-Frame-Options": "ALLOWALL",
            "Content-Security-Policy": "frame-ancestors *",
        },
    )


# =============================================================================
# Gallery Toggle (Authenticated)
# =============================================================================


@router.patch("/executions/{execution_id}/share/gallery")
async def update_gallery_listing(
    execution_id: str,
    body: dict,
    current_user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Toggle gallery listing for a shared execution. Validates org_id ownership."""
    from app.features.agents.repository import ExecutionShareRepository

    org_id = str(current_user.org_id)
    share_repo = ExecutionShareRepository(db)

    is_listed = bool(body.get("is_gallery_listed", False))
    title = body.get("gallery_title")
    display_name = body.get("creator_display_name")

    if title and len(title) > 200:
        raise HTTPException(status_code=400, detail="Gallery title must be 200 chars or fewer")
    if display_name and len(display_name) > 100:
        raise HTTPException(status_code=400, detail="Display name must be 100 chars or fewer")

    updated = await share_repo.update_gallery_listing(
        execution_id=execution_id,
        org_id=org_id,
        is_listed=is_listed,
        title=title,
        display_name=display_name,
    )

    if not updated:
        logger.warning(f"gallery_listing_not_found execution_id={execution_id} org_id={org_id}")
        raise HTTPException(status_code=404, detail="Share not found or not owned by your organization")

    await db.commit()

    logger.info(
        f"gallery_listing_updated execution_id={execution_id} "
        f"listed={is_listed} org_id={org_id}"
    )

    return {
        "is_gallery_listed": updated.is_gallery_listed,
        "gallery_title": updated.gallery_title,
        "creator_display_name": updated.creator_display_name,
    }


# =============================================================================
# List Executions (History)
# =============================================================================

@router.get("/executions")
async def list_executions(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Page size"),
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """List workflow executions for the current organization (paginated).

    Returns:
        Dict with items list and total count.
    """
    org_id = str(current_user.org_id)
    offset = (page - 1) * page_size

    items, total = await service.list_executions(
        org_id, offset=offset, limit=page_size
    )

    return {
        "items": [
            WorkflowExecutionResponse.model_validate(item).model_dump()
            for item in items
        ],
        "total": total,
    }


# =============================================================================
# Quota
# =============================================================================

@router.get("/quota")
async def get_quota(
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Get remaining workflow quota for the current organization.

    Returns:
        Dict with remaining count and tier limit.
    """
    org_id = str(current_user.org_id)
    tier = getattr(current_user, "subscription_tier", "free")
    if hasattr(tier, "value"):
        tier = tier.value
    return await service.get_quota(org_id, tier=tier)


# =============================================================================
# Cancel Execution
# =============================================================================

@router.post("/executions/{execution_id}/cancel")
async def cancel_execution(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, bool]:
    """Cancel a running workflow execution.

    Returns:
        Dict with cancelled boolean.
    """
    org_id = str(current_user.org_id)
    cancelled = await service.cancel_execution(execution_id, org_id)
    return {"cancelled": cancelled}


# =============================================================================
# Resume Execution (LangGraph checkpoint)
# =============================================================================

@router.post("/executions/{execution_id}/resume")
async def resume_execution(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Resume a failed or interrupted workflow execution from checkpoint.

    Requires LangGraph engine with checkpointer enabled. Resumes from the
    last successful node checkpoint — does not re-run completed steps.

    Returns:
        Result dict with status, steps_completed, execution_time_ms.
    """
    org_id = str(current_user.org_id)

    try:
        return await service.resume_execution(execution_id, org_id)
    except ValueError as e:
        logger.exception(f"resume_execution_failed execution_id={execution_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to resume execution")


# =============================================================================
# Checkpoint History
# =============================================================================

@router.get("/executions/{execution_id}/checkpoints")
async def get_checkpoint_history(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Get checkpoint history for a workflow execution.

    Returns step-by-step checkpoint entries for debugging and audit.

    Returns:
        Dict with execution_id and checkpoints list.
    """
    org_id = str(current_user.org_id)

    try:
        history = await service.get_checkpoint_history(execution_id, org_id)
        return {
            "execution_id": execution_id,
            "checkpoints": history,
        }
    except ValueError as e:
        logger.exception(f"get_checkpoint_history_failed execution_id={execution_id} error={e}")
        raise HTTPException(status_code=404, detail="Execution not found")


# =============================================================================
# Approval (HITL)
# =============================================================================

@router.post("/executions/{execution_id}/approve")
async def submit_approval(
    execution_id: str,
    request: ApprovalRequest,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Submit human approval or rejection for an interrupted workflow.

    The workflow must be in 'interrupted' status (paused at an approval gate).
    Approving continues execution; rejecting terminates it.

    Returns:
        Result dict with status, steps_completed, execution_time_ms.
    """
    org_id = str(current_user.org_id)

    try:
        return await service.submit_approval(
            execution_id=execution_id,
            org_id=org_id,
            approved=request.approved,
            feedback=request.feedback or "",
        )
    except ValueError as e:
        logger.exception(f"submit_approval_failed execution_id={execution_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to submit approval")


@router.get("/executions/{execution_id}/approval-status")
async def get_approval_status(
    execution_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Check if a workflow execution is awaiting human approval.

    Returns the approval prompt and step name if the execution is interrupted
    at an approval gate. Returns 404 if not found or not awaiting approval.

    Returns:
        Dict with execution_id, status, prompt, step_name, timeout_hours.
    """
    org_id = str(current_user.org_id)

    execution = await service.get_execution(execution_id, org_id)
    if not execution:
        raise HTTPException(status_code=404, detail="Execution not found")

    if execution.status != "interrupted":
        raise HTTPException(
            status_code=400,
            detail="Execution is not awaiting approval",
        )

    return {
        "execution_id": execution_id,
        "status": execution.status,
        "prompt": getattr(execution, "approval_prompt", "Review required"),
        "step_name": getattr(execution, "approval_step", "unknown"),
        "timeout_hours": getattr(execution, "approval_timeout_hours", 24),
    }


# =============================================================================
# Document Triage
# =============================================================================

@router.post("/triage/{document_id}")
async def triage_document(
    document_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Auto-triage a document using the classifier agent.

    Returns:
        Classification result with type, confidence, vertical.
    """
    org_id = str(current_user.org_id)

    try:
        return await service.triage_document(document_id, org_id)
    except ValueError as e:
        logger.exception(f"triage_document_failed document_id={document_id} error={e}")
        raise HTTPException(status_code=404, detail="Document not found")


# =============================================================================
# NL Workflow Generation
# =============================================================================


def _create_generation_service():
    """Create a WorkflowGenerationService with smart LLM provider.

    Returns:
        Configured WorkflowGenerationService instance.
    """
    from app.platform.llm.factory import get_smart_llm_provider
    from app.platform.config import get_settings
    from app.features.agents.generation import WorkflowGenerationService

    settings = get_settings()
    llm = get_smart_llm_provider()
    return WorkflowGenerationService(
        llm_provider=llm,
        max_retries=settings.workflow_generation_max_retries,
    )


@router.post("/generate", status_code=status.HTTP_200_OK)
async def generate_workflow(
    request: GenerateWorkflowRequest,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict:
    """Generate a workflow definition from a natural language prompt.

    Uses Groq 70B to convert a user's description into a valid
    WorkflowDefinition JSON with appropriate agents and configs.

    Returns:
        Dict with definition, reasoning, and validation result.
    """
    from app.platform.config import get_settings

    settings = get_settings()
    if not settings.enable_workflow_generation:
        raise HTTPException(
            status_code=404,
            detail="Workflow generation is not enabled",
        )

    org_id = str(current_user.org_id)
    logger.info(f"workflow_generation_requested org_id={org_id} prompt_len={len(request.prompt)}")

    gen_service = _create_generation_service()
    result = await gen_service.generate(
        prompt=request.prompt,
        vertical_hint=request.vertical_hint,
    )

    if result.error:
        logger.error(f"workflow_generation_failed org_id={org_id} error={result.error}")
        raise HTTPException(
            status_code=500,
            detail="Workflow generation failed",
        )

    # Ensure generator step always has metadata-aware config
    if result.definition:
        for step in result.definition.get("steps", []):
            if step.get("agent") == "generator":
                cfg = step.setdefault("config", {})
                cfg.setdefault("use_rag_context", True)
                cfg.setdefault("template", "metadata_aware")
                cfg.setdefault("format", "structured_json")
                cfg.setdefault("workflow_intent", request.prompt)

    logger.info(
        f"workflow_generation_success org_id={org_id} "
        f"name={result.definition.get('name', 'unknown') if result.definition else 'none'} "
        f"valid={result.validation.get('valid', False)}"
    )

    return {
        "definition": result.definition,
        "reasoning": result.reasoning,
        "validation": result.validation,
    }


# =============================================================================
# Generate-and-Run (Phase 20b — Single-Click NL → Results)
# =============================================================================

@router.post("/generate-and-run", status_code=status.HTTP_202_ACCEPTED)
async def generate_and_run(
    request: GenerateAndRunRequest,
    background_tasks: BackgroundTasks,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
    guard=Depends(get_concurrency_guard),
) -> dict[str, Any]:
    """Generate a workflow from NL prompt, auto-save, and execute in one step.

    Combines /generate + /custom (save) + /execute into a single endpoint.
    The generated workflow is auto-saved as a custom workflow, then executed
    as a background task. Results are polled via GET /executions/{id}.

    Returns:
        Dict with definition, reasoning, validation, execution_id,
        custom_workflow_id, and workflow_name.
    """
    from app.platform.config import get_settings
    import time
    import uuid

    settings = get_settings()
    if not settings.enable_workflow_generation:
        raise HTTPException(
            status_code=404,
            detail="Workflow generation is not enabled",
        )

    org_id = str(current_user.org_id)
    user_id = str(current_user.id)
    tier = getattr(current_user, "subscription_tier", "free")
    if hasattr(tier, "value"):
        tier = tier.value

    # Check concurrency limit
    acquired = await guard.try_acquire(org_id, tier)
    if not acquired:
        logger.warning(f"generate_and_run_concurrency_exceeded org_id={org_id} tier={tier}")
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent workflows",
        )

    guard_released_to_bg = False
    try:
        # Step 1: Generate workflow definition from NL prompt
        logger.info(f"generate_and_run_started org_id={org_id} prompt_len={len(request.prompt)}")
        gen_service = _create_generation_service()
        gen_result = await gen_service.generate(
            prompt=request.prompt,
            vertical_hint=request.vertical_hint,
            document_ids=request.document_ids,
            org_id=org_id,
        )

        if gen_result.error or not gen_result.definition:
            logger.error(f"generate_and_run_generation_failed org_id={org_id} error={gen_result.error}")
            raise HTTPException(
                status_code=500,
                detail="Workflow generation failed",
            )

        definition = gen_result.definition
        wf_name = definition.get("name", "generated_workflow")[:80]
        vertical = definition.get("vertical", DEFAULT_VERTICAL)
        description = definition.get("description", "")

        # Ensure definition has required fields for WorkflowDefinition validation
        definition.setdefault("name", wf_name)
        definition.setdefault("vertical", vertical)
        if "steps" not in definition or not definition["steps"]:
            definition["steps"] = gen_result.definition.get("steps", [
                {"name": "retrieve", "agent": "retriever", "config": {}},
                {"name": "generate", "agent": "generator", "config": {}},
            ])

        # Ensure generator step always has metadata-aware config
        # (LLM may omit these despite being instructed to include them)
        for step in definition.get("steps", []):
            if step.get("agent") == "generator":
                cfg = step.setdefault("config", {})
                cfg.setdefault("use_rag_context", True)
                cfg.setdefault("template", "metadata_aware")
                cfg.setdefault("format", "structured_json")
                cfg.setdefault("workflow_intent", request.prompt)

        # Step 2: Auto-save — always unique name via UUID suffix
        custom_workflow = None
        save_name = f"{wf_name}_{uuid.uuid4().hex[:8]}"
        try:
            custom_workflow = await service.create_custom_workflow(
                org_id=org_id,
                user_id=user_id,
                name=save_name,
                vertical=vertical,
                description=description,
                definition=definition,
            )
        except ValueError as ve:
            logger.error(f"generate_and_run_save_failed org_id={org_id} name={save_name} error={ve}")
            raise HTTPException(
                status_code=500,
                detail="Failed to save generated workflow",
            )

        custom_workflow_id = None
        if custom_workflow:
            custom_workflow_id = str(
                custom_workflow.get("id") if isinstance(custom_workflow, dict)
                else getattr(custom_workflow, "id", None)
            )

        # Step 3: Start execution with user's prompt as the query
        exec_result = await service.start_execution(
            workflow_name=save_name,
            query=request.prompt,
            document_ids=request.document_ids,
            org_id=org_id,
            user_id=user_id,
            tier=tier,
            custom_workflow_id=custom_workflow_id,
        )

        execution_id = str(exec_result["execution_id"])

        # Step 4: Launch background task
        async def _run_and_release(exec_id: str, o_id: str, t: str):
            try:
                from app.features.agents.dependencies import (
                    run_workflow_background,
                )
                await run_workflow_background(exec_id, o_id, t)
            finally:
                guard.release(o_id)

        background_tasks.add_task(
            _run_and_release,
            exec_id=execution_id,
            o_id=org_id,
            t=tier,
        )
        guard_released_to_bg = True

        logger.info(
            f"generate_and_run_success org_id={org_id} "
            f"workflow={save_name} execution_id={execution_id}"
        )

        return {
            "definition": definition,
            "reasoning": gen_result.reasoning,
            "validation": gen_result.validation,
            "execution_id": execution_id,
            "custom_workflow_id": custom_workflow_id,
            "workflow_name": save_name,
        }

    except WorkflowQuotaExceededError:
        raise HTTPException(status_code=429, detail="Workflow quota exceeded")
    finally:
        if not guard_released_to_bg:
            guard.release(org_id)


# =============================================================================
# Custom Workflows (Phase 16 — Visual Builder Backend)
# =============================================================================

@router.post("/custom", status_code=status.HTTP_201_CREATED)
async def create_custom_workflow(
    request: CreateCustomWorkflowRequest,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Create a custom workflow from the visual builder.

    Validates the definition against WorkflowDefinition schema,
    checks name uniqueness per org, and persists to DB.

    Returns:
        Created CustomWorkflowResponse.
    """
    org_id = str(current_user.org_id)
    user_id = str(current_user.id)

    try:
        workflow = await service.create_custom_workflow(
            org_id=org_id,
            user_id=user_id,
            name=request.name,
            vertical=request.vertical,
            description=request.description,
            definition=request.definition,
        )
        return CustomWorkflowResponse.model_validate(workflow).model_dump()
    except ValueError as e:
        if "already exists" in str(e):
            logger.exception(f"create_custom_workflow_conflict org_id={org_id} error={e}")
            raise HTTPException(status_code=409, detail="Workflow name already exists")
        logger.exception(f"create_custom_workflow_failed org_id={org_id} error={e}")
        raise HTTPException(status_code=400, detail="Failed to create custom workflow")


@router.get("/custom")
async def list_custom_workflows(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Page size"),
    vertical: Optional[str] = Query(None, description="Filter by vertical"),
    slim: bool = Query(False, description="Return slim response without definition"),
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """List custom workflows for the current organization (paginated).

    Args:
        slim: When True, returns CustomWorkflowSlimResponse (no definition,
              adds step_count). Reduces payload ~95% for sidebar/list views.

    Returns:
        Dict with items list, total count, offset, limit.
    """
    org_id = str(current_user.org_id)
    offset = (page - 1) * page_size

    items, total = await service.list_custom_workflows(
        org_id, offset=offset, limit=page_size, vertical=vertical
    )

    if slim:
        items_data = []
        for item in items:
            slim_item = CustomWorkflowSlimResponse(
                id=str(item.id),
                name=item.name,
                description=item.description,
                vertical=item.vertical,
                step_count=len((item.definition or {}).get("steps", [])),
                is_published=item.is_published,
                created_at=item.created_at,
                updated_at=item.updated_at,
            )
            items_data.append(slim_item.model_dump())
    else:
        items_data = [
            CustomWorkflowResponse.model_validate(item).model_dump()
            for item in items
        ]

    return {
        "items": items_data,
        "total": total,
        "offset": offset,
        "limit": page_size,
    }


@router.get("/custom/{workflow_id}")
async def get_custom_workflow(
    workflow_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Get a custom workflow by ID.

    Returns:
        CustomWorkflowResponse.
    """
    org_id = str(current_user.org_id)
    workflow = await service.get_custom_workflow(workflow_id, org_id)

    if not workflow:
        raise HTTPException(status_code=404, detail="Custom workflow not found")

    return CustomWorkflowResponse.model_validate(workflow).model_dump()


@router.get("/custom/{workflow_id}/latest-execution")
async def get_latest_execution(
    workflow_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> dict[str, Any]:
    """Get the latest completed execution for a custom workflow.

    Returns:
        Dict with execution data or None.
    """
    org_id = str(current_user.org_id)
    execution = await service.get_latest_execution_for_custom_workflow(
        workflow_id, org_id
    )
    if not execution:
        return {"execution": None}
    return {
        "execution": WorkflowExecutionResponse.model_validate(execution).model_dump()
    }


@router.delete("/custom/{workflow_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_custom_workflow(
    workflow_id: str,
    current_user=Depends(get_current_user),
    service=Depends(_get_workflow_service),
) -> None:
    """Soft-delete a custom workflow.

    Returns:
        204 No Content on success, 404 if not found.
    """
    org_id = str(current_user.org_id)
    user_id = str(current_user.id)

    deleted = await service.delete_custom_workflow(workflow_id, org_id, user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Custom workflow not found")


