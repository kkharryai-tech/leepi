"""
Research module API router.

REST API endpoints for research sessions, queries, messages, and statistics.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status, Depends
from fastapi.responses import JSONResponse

from app.platform.logging import get_logger
from app.identity.auth.dependencies import get_current_user
from app.identity.users.schemas import UserResponse

from app.features.research.schemas import (
    CreateResearchSessionRequest,
    UpdateResearchSessionRequest,
    ResearchSessionResponse,
    ResearchSessionListResponse,
    ExecuteResearchQueryRequest,
    ResearchResponse,
    ResearchMessageListResponse,
    ResearchStatsResponse,
    ChartSpecRequest,
    ChartResponse,
    GenerateReportRequest,
    ReportResponse,
    ReportLimitsResponse,
    SaveQAPairsResponse,
    AutoGenerateReportRequest,
)
from app.features.research.dependencies import ResearchServiceDep
from app.features.research.exceptions import (
    ResearchSessionNotFoundError,
    ResearchMessageNotFoundError,
    WebSearchError,
    ChartRenderError,
    ReportGenerationError,
)

logger = get_logger(__name__)

# Create router
router = APIRouter(prefix="/api/v1/research", tags=["research"])


# =============================================================================
# Session Endpoints
# =============================================================================


@router.post(
    "/sessions",
    response_model=ResearchSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_session(
    request: CreateResearchSessionRequest,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Create a new research session.

    Creates a session with optional document/collection scoping and web search settings.
    """
    try:
        return await service.create_session(request, current_user.org_id, current_user.id)
    except Exception as e:
        logger.error(f"Failed to create research session: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create session",
        )


@router.get("/sessions", response_model=ResearchSessionListResponse)
async def list_sessions(
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: Optional[str] = None,
):
    """
    List research sessions for the current user.

    Supports pagination and status filtering (active, completed, archived).
    """
    try:
        return await service.list_sessions(current_user.org_id, current_user.id, page, page_size, status)
    except Exception as e:
        logger.error(f"Failed to list research sessions: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list sessions",
        )


@router.get("/sessions/{session_id}", response_model=ResearchSessionResponse)
async def get_session(
    session_id: str,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """Get a research session by ID."""
    try:
        session = await service.get_session(session_id, current_user.org_id)
        if not session:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found",
            )
        return session
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get research session: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get session",
        )


@router.patch("/sessions/{session_id}", response_model=ResearchSessionResponse)
async def update_session(
    session_id: str,
    request: UpdateResearchSessionRequest,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """Update a research session."""
    try:
        return await service.update_session(session_id, request, current_user.org_id)
    except ResearchSessionNotFoundError as e:
        logger.exception(f"research_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found",
        )
    except Exception as e:
        logger.error(f"Failed to update research session: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update session",
        )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: str,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """Delete a research session (soft delete)."""
    try:
        result = await service.delete_session(session_id, current_user.org_id)
        if not result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found",
            )
        return JSONResponse(status_code=status.HTTP_204_NO_CONTENT, content=None)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete research session: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete session",
        )


# =============================================================================
# Query Endpoints
# =============================================================================


@router.post("/sessions/{session_id}/query", response_model=ResearchResponse)
async def execute_query(
    session_id: str,
    request: ExecuteResearchQueryRequest,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Execute a research query with RAG + optional web search.

    Pipeline:
    1. Retrieves relevant chunks from documents (RAG)
    2. Executes web search via DuckDuckGo (if enabled)
    3. Fuses RAG + web results with weighting
    4. Generates response via LLM
    5. Returns response with clear source attribution
    """
    try:
        return await service.execute_query(session_id, request, current_user.org_id, current_user.id)
    except ResearchSessionNotFoundError as e:
        logger.exception(f"research_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found",
        )
    except WebSearchError as e:
        logger.warning(f"Web search failed: {str(e)}")
        # Continue without web results - don't fail the query
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Query execution failed",
        )
    except Exception as e:
        logger.error(f"Failed to execute research query: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to execute query",
        )


@router.get("/sessions/{session_id}/messages", response_model=ResearchMessageListResponse)
async def get_messages(
    session_id: str,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=100),
):
    """
    Get message history for a research session.

    Returns paginated list of messages in chronological order.
    """
    try:
        # Import here to avoid circular dependency
        from app.features.research.repository import ResearchMessageRepository
        from app.platform.database.connection import get_db

        # Get org_id from current user
        org_id = current_user.org_id

        # Get DB session
        async for db in get_db():
            message_repo = ResearchMessageRepository(db)

            # Single DB pass — list_by_session returns (messages, total) tuple.
            # Previously called count_by_session separately, wasting a round-trip.
            messages, total = await message_repo.list_by_session(
                session_id=session_id,
                org_id=org_id,
                page=page,
                page_size=page_size,
                order="asc",  # Chronological order
            )

            from app.features.research.schemas import ResearchMessageResponse

            return ResearchMessageListResponse(
                messages=[ResearchMessageResponse.model_validate(m) for m in messages],
                total=total,
                page=page,
                page_size=page_size,
            )

    except Exception as e:
        logger.error(f"Failed to get research messages: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get messages",
        )


# =============================================================================
# Statistics Endpoints
# =============================================================================


@router.get("/stats", response_model=ResearchStatsResponse)
async def get_stats(
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Get research statistics for the current user.

    Returns aggregated stats: sessions, messages, tokens, web searches, reports.
    """
    try:
        return await service.get_stats(current_user.org_id, current_user.id)
    except Exception as e:
        logger.error(f"Failed to get research stats: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get stats",
        )


# =============================================================================
# Chart Endpoints
# =============================================================================


@router.post("/sessions/{session_id}/charts/request", response_model=ChartResponse)
async def request_chart(
    session_id: str,
    request: ChartSpecRequest,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Request a chart for a research message.

    Renders a static chart (bar, line, pie, scatter) based on the provided specification
    and embeds it in the research message.
    """
    try:
        return await service.request_chart(session_id, request, current_user.org_id, current_user.id)
    except ResearchSessionNotFoundError as e:
        logger.exception(f"research_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found",
        )
    except ResearchMessageNotFoundError as e:
        logger.exception(f"research_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research message not found",
        )
    except ChartRenderError as e:
        logger.error(f"Chart rendering failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chart rendering failed",
        )
    except Exception as e:
        logger.error(f"Failed to request chart: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to request chart",
        )


# =============================================================================
# Report Endpoints
# =============================================================================


@router.post("/sessions/{session_id}/report/generate", response_model=ReportResponse)
async def generate_report(
    session_id: str,
    request: GenerateReportRequest,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Generate a PDF report for a research session.

    Creates a comprehensive PDF with:
    - Cover page with session metadata
    - Executive summary (optional)
    - Q&A pairs with sources
    - Embedded charts
    - Full citations list
    """
    try:
        return await service.generate_report(session_id, request, current_user.org_id, current_user.id)
    except ResearchSessionNotFoundError as e:
        logger.exception(f"research_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found",
        )
    except ReportGenerationError as e:
        logger.error(f"Report generation failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Report generation failed",
        )
    except Exception as e:
        logger.error(f"Failed to generate report: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate report",
        )


@router.get("/sessions/{session_id}/report/download")
async def download_report(
    session_id: str,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Download the generated PDF report for a session.

    Returns the PDF file as a downloadable attachment.
    """
    try:
        # Get session to check if report exists
        session = await service.get_session(session_id, current_user.org_id)
        if not session:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found",
            )

        if not session.report_file_path:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No report has been generated for this session",
            )

        # Check if file exists
        from pathlib import Path
        report_path = Path(session.report_file_path).resolve()

        # Path traversal protection: verify within /tmp
        if not str(report_path).startswith("/tmp/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid report path",
            )

        if not report_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Report file not found",
            )

        # Return file
        from fastapi.responses import FileResponse
        return FileResponse(
            path=str(report_path),
            filename=f"research_report_{session_id[:8]}.pdf",
            media_type="application/pdf",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to download report: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to download report",
        )


@router.get("/reports/report-limits", response_model=ReportLimitsResponse)
async def get_report_limits(
    current_user: UserResponse = Depends(get_current_user),
):
    """Get tier-based report generation limits for the current user's organization."""
    from app.platform.database.connection import get_db
    from app.identity.billing.dependencies import get_tier_context_async

    REPORT_TIER_DISPLAY = {
        "free": "Free",
        "starter": "Pro",
        "pro": "Premium",
        "business": "Enterprise",
    }

    try:
        async for db in get_db():
            tier_ctx = await get_tier_context_async(current_user.org_id, db)

        return ReportLimitsResponse(
            tier=REPORT_TIER_DISPLAY.get(tier_ctx.tier_value, tier_ctx.tier_value),
            max_template_queries=tier_ctx.quotas.get("max_report_template_queries", 2),
            max_llm_queries=tier_ctx.quotas.get("max_report_llm_queries", 2),
            max_custom_queries=tier_ctx.quotas.get("max_report_custom_queries", 1),
            web_search_allowed=tier_ctx.quotas.get("report_web_search", False),
        )
    except Exception as e:
        logger.error(f"Failed to get report limits: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get report limits",
        )


@router.post("/reports/auto-generate", response_model=ReportResponse)
async def auto_generate_report(
    request: AutoGenerateReportRequest,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Auto-generate a report from selected documents.

    Creates a research session, generates queries, runs them through the RAG pipeline,
    produces an executive summary, and compiles everything into a downloadable PDF.
    """
    # Enforce tier-based limits using central billing module
    from app.platform.database.connection import get_db
    from app.identity.billing.dependencies import get_tier_context_async

    try:
        async for db in get_db():
            tier_ctx = await get_tier_context_async(current_user.org_id, db)

        max_template = tier_ctx.quotas.get("max_report_template_queries", 2)
        max_llm = tier_ctx.quotas.get("max_report_llm_queries", 2)
        max_custom = tier_ctx.quotas.get("max_report_custom_queries", 1)
        web_allowed = tier_ctx.quotas.get("report_web_search", False)

        # Clamp values to tier limits
        request.num_template_queries = min(request.num_template_queries, max_template)
        request.num_llm_queries = min(request.num_llm_queries, max_llm)
        if not web_allowed:
            request.web_search_enabled = False
        if request.custom_queries and len(request.custom_queries) > max_custom:
            request.custom_queries = request.custom_queries[:max_custom]

    except Exception as e:
        logger.warning(f"Failed to enforce tier limits, using defaults: {str(e)}")

    try:
        return await service.auto_generate_report(request, current_user.org_id, current_user.id)
    except ReportGenerationError as e:
        logger.error(f"Auto-report generation failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Auto-report generation failed",
        )
    except Exception as e:
        logger.error(f"Failed to auto-generate report: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to auto-generate report",
        )


# =============================================================================
# Vector DB Persistence Endpoints
# =============================================================================


@router.post("/sessions/{session_id}/save-qa", response_model=SaveQAPairsResponse)
async def save_qa_pairs(
    session_id: str,
    service: ResearchServiceDep,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Save Q&A pairs from research session to vector database.

    Extracts user-assistant message pairs and stores them in Qdrant
    for future semantic search and retrieval across sessions.
    """
    try:
        return await service.save_qa_pairs(session_id, current_user.org_id, current_user.id)
    except ResearchSessionNotFoundError as e:
        logger.exception(f"research_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found",
        )
    except Exception as e:
        logger.error(f"Failed to save Q&A pairs: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save Q&A pairs",
        )
