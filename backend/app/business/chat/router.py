"""
REST API router for the chat module.

FastAPI router with endpoints aligned to APP_VISION.md.
Uses standard dependency injection pattern with Depends().
All endpoints are async for non-blocking I/O.
"""

from typing import Optional
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.security.rate_limiter import limiter

from app.business.chat.schemas import (
    CreateSessionRequest,
    SendMessageRequest,
    UpdateSessionRequest,
    MessageFeedbackRequest,
    ExportSessionRequest,
    SessionResponse,
    SessionListResponse,
    MessageResponse,
    MessageListResponse,
    SessionExportResponse,
    ChatStatsResponse,
    ChatConfigResponse,
)
from app.business.chat.service import IChatService
from app.business.chat.dependencies import (
    get_chat_service,
    get_current_user,
    CurrentUser,
    ChatServiceDep,
    UserContextDep,
    ChatReportServiceDep,
    get_session_repository,
    get_message_repository,
    get_connection_repository,
)
from app.business.chat.reports.schemas import (
    ChatGenerateReportRequest,
    ChatAutoReportRequest,
    ChatChartRequest,
    ChatReportResponse,
    ChatReportLimitsResponse,
)
from app.features.research.exceptions import ReportGenerationError
from app.platform.database.connection import get_db as get_async_db
from app.business.chat.websocket import ChatWebSocketHandler
from app.platform.events import event_bus
from app.platform.database.connection import AsyncSessionLocal
from app.business.search.dependencies import get_search_service
from app.platform.llm import get_llm_provider
from app.platform.cache import get_cache
from app.platform.logging import get_logger

logger = get_logger(__name__)

def get_event_bus():
    yield event_bus


router = APIRouter(tags=["chat"])


# =============================================================================
# Config Endpoint
# =============================================================================


@router.get(
    "/config",
    response_model=ChatConfigResponse,
    summary="Get chat UI configuration",
    description="Returns confidence thresholds and other chat UI settings.",
)
async def get_chat_config():
    """Return public chat config (no auth required — static settings)."""
    from app.platform.config import get_settings
    settings = get_settings()
    return ChatConfigResponse(
        confidence_no_results_threshold=settings.chat_confidence_no_results_threshold,
        confidence_low_threshold=settings.chat_confidence_low_threshold,
    )


# =============================================================================
# Session Endpoints
# =============================================================================


@router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new chat session",
    description="Create a new chat session with optional document/collection context.",
)
async def create_session(
    request: CreateSessionRequest,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Create a new chat session."""
    session = await service.create_session(user.org_id, user.user_id, request)
    return SessionResponse.model_validate(session)


@router.get(
    "/sessions",
    response_model=SessionListResponse,
    summary="List chat sessions",
    description="List chat sessions for the current user with pagination.",
)
async def list_sessions(
    service: ChatServiceDep,
    user: UserContextDep,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    status_filter: Optional[str] = Query(None, description="Filter by status"),
):
    """List chat sessions for the current user."""
    return await service.list_sessions(
        org_id=user.org_id,
        user_id=user.user_id,
        page=page,
        page_size=page_size,
        status=status_filter,
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionResponse,
    summary="Get chat session",
    description="Get a specific chat session by ID.",
)
async def get_session(
    session_id: str,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Get a chat session by ID."""
    session = await service.get_session(session_id, user.org_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found",
        )
    return SessionResponse.model_validate(session)


@router.patch(
    "/sessions/{session_id}",
    response_model=SessionResponse,
    summary="Update chat session",
    description="Update session title, documents, or settings.",
)
async def update_session(
    session_id: str,
    request: UpdateSessionRequest,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Update a chat session."""
    try:
        session = await service.update_session(
            session_id, user.org_id, user.user_id, request
        )
        return SessionResponse.model_validate(session)
    except ValueError as e:
        logger.warning(f"chat_session_update_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found",
        )


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete chat session",
    description="Soft-delete a chat session.",
)
async def delete_session(
    session_id: str,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Delete a chat session."""
    result = await service.delete_session(session_id, user.org_id, user.user_id)
    if not result:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found",
        )
    return None


# =============================================================================
# Message Endpoints
# =============================================================================


@router.post(
    "/sessions/{session_id}/messages",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Send a message",
    description="Send a user message in a chat session.",
)
async def send_message(
    session_id: str,
    request: SendMessageRequest,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Send a message in a chat session."""
    try:
        return await service.send_message(
            session_id, user.org_id, user.user_id, request
        )
    except ValueError as e:
        logger.warning(f"chat_send_message_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found",
        )


@router.get(
    "/sessions/{session_id}/messages",
    response_model=MessageListResponse,
    summary="Get message history",
    description="Get message history for a session with pagination.",
)
async def get_messages(
    session_id: str,
    service: ChatServiceDep,
    user: UserContextDep,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=100, description="Items per page"),
):
    """Get message history for a session."""
    return await service.get_messages(
        session_id, user.org_id, page, page_size
    )


# =============================================================================
# Feedback Endpoint
# =============================================================================


@router.post(
    "/messages/{message_id}/feedback",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Submit feedback on a message",
    description="Submit a binary rating (1=positive, -1=negative, 0=retract) on an assistant message.",
)
@limiter.limit("10/minute")
async def submit_feedback(
    request: Request,
    message_id: str,
    feedback: MessageFeedbackRequest,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Submit feedback on a message."""
    try:
        await service.submit_feedback(
            message_id, user.org_id, user.user_id, feedback
        )
        return None
    except ValueError as e:
        error_msg = str(e)
        if "not found" in error_msg:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=error_msg,
            )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=error_msg,
        )


# =============================================================================
# Export Endpoint
# =============================================================================


@router.post(
    "/sessions/{session_id}/export",
    response_model=SessionExportResponse,
    summary="Export chat session",
    description="Export a chat session to JSON, Markdown, or PDF format.",
)
async def export_session(
    session_id: str,
    request: ExportSessionRequest,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Export a chat session."""
    try:
        return await service.export_session(
            session_id, user.org_id, request
        )
    except ValueError as e:
        logger.warning(f"chat_export_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found",
        )


# =============================================================================
# Stats Endpoint
# =============================================================================


@router.get(
    "/stats",
    response_model=ChatStatsResponse,
    summary="Get chat statistics",
    description="Get chat usage statistics for the current user.",
)
async def get_stats(
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Get chat statistics for the current user."""
    return await service.get_stats(user.org_id, user.user_id)


# =============================================================================
# Report & Chart Endpoints (merged from Research module)
#
# These endpoints bring report generation, chart rendering, and tier-based
# limits into the Chat domain. The frontend calls THESE endpoints (not the
# /research/ ones) after the merge. This is one of the most important
# consolidations in the product — one entry point for all doc interaction.
#
# Architecture:
#   Router -> ChatReportService -> ReportGenerator (shared utility)
#                                -> ChartRenderer (shared utility)
#                                -> get_tier_context_async (billing)
# =============================================================================


@router.post(
    "/sessions/{session_id}/report/generate",
    response_model=ChatReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate PDF report from chat session",
    description="Compiles all Q&A pairs from the session into a formatted PDF report "
    "with cover page, citations, and optional charts.",
)
async def generate_report(
    session_id: str,
    request: ChatGenerateReportRequest,
    report_service: ChatReportServiceDep,
    user: UserContextDep,
    db: AsyncSession = Depends(get_async_db),
):
    """Generate PDF report from a chat session."""
    try:
        return await report_service.generate_session_report(
            session_id, user.org_id, request, db
        )
    except ValueError as e:
        logger.warning(f"chat_report_session_not_found error={e}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chat session not found")
    except ReportGenerationError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Report generation failed",
        )


@router.get(
    "/sessions/{session_id}/report/download",
    summary="Download generated PDF report",
    description="Returns the PDF file for a previously generated report. "
    "Call generate first, then download.",
)
async def download_report(
    session_id: str,
    service: ChatServiceDep,
    user: UserContextDep,
):
    """Download PDF report for a chat session."""
    session = await service.get_session(session_id, user.org_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )

    # Report path stored in settings_json by generate_session_report()
    settings = session.settings_json or {}
    file_path = settings.get("report_file_path")

    if not file_path or not Path(file_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No report found for this session",
        )

    # Path traversal protection: resolve symlinks and verify within /tmp
    resolved = Path(file_path).resolve()
    if not str(resolved).startswith("/tmp/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid report path",
        )

    return FileResponse(
        path=str(resolved),
        media_type="application/pdf",
        filename=f"chat_report_{session_id[:8]}.pdf",
    )


@router.post(
    "/sessions/{session_id}/charts/request",
    status_code=status.HTTP_201_CREATED,
    summary="Render a chart from message data",
    description="Renders a bar/line/pie/scatter chart server-side via matplotlib "
    "and returns the chart image path.",
)
async def request_chart(
    session_id: str,
    request: ChatChartRequest,
    report_service: ChatReportServiceDep,
    user: UserContextDep,
):
    """Request a chart rendered from data."""
    try:
        # ChartRenderer methods are synchronous — no await needed
        return report_service.request_chart(user.org_id, request)
    except ValueError as e:
        logger.warning(f"chat_chart_request_failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid chart request"
        )


@router.post(
    "/reports/auto-generate",
    response_model=ChatReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Auto-generate report from documents",
    description="Creates a new chat session, generates template + LLM queries, "
    "executes each through RAG, compiles executive summary, and "
    "produces a downloadable PDF report.",
)
async def auto_generate_report(
    request: ChatAutoReportRequest,
    report_service: ChatReportServiceDep,
    chat_service: ChatServiceDep,
    user: UserContextDep,
    db: AsyncSession = Depends(get_async_db),
):
    """Auto-generate a complete report from selected documents."""
    try:
        return await report_service.auto_generate_report(
            org_id=user.org_id,
            user_id=user.user_id,
            request=request,
            chat_service=chat_service,
            db=db,
        )
    except ValueError as e:
        logger.warning(f"chat_auto_report_invalid error={e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid report request"
        )
    except ReportGenerationError as e:
        logger.exception(f"Report generation failed error={e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Report generation failed",
        )


@router.get(
    "/reports/report-limits",
    response_model=ChatReportLimitsResponse,
    summary="Get tier-based report limits",
    description="Returns the maximum number of template/LLM/custom queries "
    "and whether web search is allowed for the user's tier.",
)
async def get_report_limits(
    report_service: ChatReportServiceDep,
    user: UserContextDep,
    db: AsyncSession = Depends(get_async_db),
):
    """Get report generation limits for the current user's tier."""
    return await report_service.get_report_limits(user.org_id, db)


# =============================================================================
# Session Sharing Endpoints (Authenticated)
# =============================================================================


@router.post(
    "/sessions/{session_id}/share",
    status_code=status.HTTP_201_CREATED,
    summary="Create a shareable link for a chat session",
)
async def create_chat_share(
    session_id: str,
    user: UserContextDep,
    db: AsyncSession = Depends(get_async_db),
):
    """Create a public share link for a chat session.

    Returns the existing share if one is already active (idempotent).
    No quota consumed — sharing is a metadata operation.
    """
    import secrets
    from datetime import datetime, timedelta

    from app.platform.config import get_settings
    from app.business.chat.models import ChatSessionShare
    from app.business.chat.repository import ChatSessionShareRepository, ChatSessionRepository
    from app.business.chat.schemas import ChatShareResponse

    settings = get_settings()
    if not settings.enable_chat_sharing:
        raise HTTPException(status_code=404, detail="Chat sharing is not enabled")

    session_repo = ChatSessionRepository(db)
    session = await session_repo.get_by_id(session_id, user.org_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    share_repo = ChatSessionShareRepository(db)

    # Idempotent: return existing active share
    existing = await share_repo.get_by_session(session_id, user.org_id)
    if existing:
        share_url = f"{settings.frontend_url}/share/chat/{existing.share_token}"
        return ChatShareResponse(
            share_token=existing.share_token,
            share_url=share_url,
            expires_at=existing.expires_at,
            access_count=existing.access_count,
            created_at=existing.created_at,
        )

    # Create new share
    token = secrets.token_urlsafe(24)
    share = ChatSessionShare(
        share_token=token,
        session_id=session_id,
        org_id=user.org_id,
        created_by_id=user.user_id,
    )
    share = await share_repo.create(share)
    await db.commit()

    share_url = f"{settings.frontend_url}/share/chat/{token}"
    return ChatShareResponse(
        share_token=token,
        share_url=share_url,
        expires_at=share.expires_at,
        access_count=0,
        created_at=share.created_at,
    )


@router.delete(
    "/sessions/{session_id}/share",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke a chat session share link",
)
async def revoke_chat_share(
    session_id: str,
    user: UserContextDep,
    db: AsyncSession = Depends(get_async_db),
):
    """Revoke (deactivate) the share link for a chat session."""
    from app.platform.config import get_settings
    from app.business.chat.repository import ChatSessionShareRepository

    settings = get_settings()
    if not settings.enable_chat_sharing:
        raise HTTPException(status_code=404, detail="Chat sharing is not enabled")

    share_repo = ChatSessionShareRepository(db)
    revoked = await share_repo.revoke(session_id, user.org_id)
    if not revoked:
        raise HTTPException(status_code=404, detail="No active share found for this session")
    await db.commit()


# =============================================================================
# Public Chat Share Router (No Auth)
# =============================================================================

public_chat_router = APIRouter(tags=["shared-chat"])


@public_chat_router.get(
    "/shared/{token}",
    summary="View a shared chat session (public)",
)
async def get_shared_chat_session(
    token: str,
    db: AsyncSession = Depends(get_async_db),
):
    """View a shared chat session without authentication.

    The token IS the authorization. Returns messages up to the shared_at
    timestamp (snapshot semantics). No org_id, user_id, or attachments leaked.
    """
    from datetime import datetime

    from app.platform.config import get_settings
    from app.business.chat.models import ChatMessage
    from app.business.chat.repository import ChatSessionShareRepository, ChatSessionRepository, ChatMessageRepository
    from app.business.chat.schemas import SharedChatSessionResponse, SharedChatMessage

    settings = get_settings()
    if not settings.enable_chat_sharing:
        raise HTTPException(status_code=404, detail="Chat sharing is not enabled")

    share_repo = ChatSessionShareRepository(db)
    share = await share_repo.get_by_token(token)
    if not share:
        raise HTTPException(status_code=404, detail="Share link not found or has been revoked")

    # Check expiry
    if share.expires_at and datetime.utcnow() > share.expires_at.replace(tzinfo=None):
        raise HTTPException(status_code=410, detail="Share link has expired")

    # Increment access count (atomic)
    await share_repo.increment_access_count(share.id)

    # Load session (bypass org filter — token IS the auth)
    from sqlalchemy import select as sa_select
    from app.business.chat.models import ChatSession

    session_result = await db.execute(
        sa_select(ChatSession).where(
            ChatSession.id == share.session_id,
            ChatSession.is_deleted == False,  # noqa: E712
        )
    )
    chat_session = session_result.scalar_one_or_none()
    if not chat_session:
        raise HTTPException(status_code=404, detail="Session no longer exists")

    # Load messages up to shared_at (snapshot semantics)
    msg_result = await db.execute(
        sa_select(ChatMessage).where(
            ChatMessage.session_id == share.session_id,
            ChatMessage.created_at <= share.shared_at,
        ).order_by(ChatMessage.created_at.asc())
    )
    messages = list(msg_result.scalars().all())

    await db.commit()

    # Build public response — no org_id, user_id, attachments, feedback
    shared_messages = [
        SharedChatMessage(
            role=msg.role,
            content=msg.content,
            citations=msg.citations or [],
            suggested_questions=msg.suggested_questions or [],
            created_at=msg.created_at,
        )
        for msg in messages
    ]

    data = SharedChatSessionResponse(
        title=chat_session.title,
        messages=shared_messages,
        message_count=len(shared_messages),
        created_at=chat_session.created_at,
        share_token=token,
    )
    return JSONResponse(
        content=data.model_dump(mode="json"),
        headers={
            "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
            "Vary": "Accept-Encoding",
        },
    )


# =============================================================================
# WebSocket Endpoint
# =============================================================================


@router.websocket("/ws/{client_id}")
async def chat_websocket(
    websocket: WebSocket,
    client_id: str,
    search_service=Depends(get_search_service),
    llm_provider=Depends(get_llm_provider),
    event_bus=Depends(get_event_bus),
    cache=Depends(get_cache),
):
    """WebSocket endpoint for real-time chat.

    Authenticates via httpOnly access_token cookie (same JWT as REST endpoints).
    Extracts user_id (sub) and org_id from the JWT payload.
    Rejects with close code 4001 if cookie is missing or token is invalid/expired.
    """
    from app.identity.auth.utils import decode_access_token
    from app.platform.exceptions import AuthenticationError
    from app.platform.logging import get_logger

    ws_logger = get_logger(__name__)

    # Extract JWT from cookie on WebSocket upgrade
    cookies = websocket.cookies
    access_token = cookies.get("access_token")

    if not access_token:
        await websocket.accept()
        await websocket.close(code=4001, reason="Authentication required")
        return

    try:
        payload = decode_access_token(access_token)
        user_id = payload.get("sub")
        org_id = payload.get("org_id")
        if not user_id or not org_id:
            await websocket.accept()
            await websocket.close(code=4001, reason="Invalid token: missing user or org")
            return
    except AuthenticationError:
        await websocket.accept()
        await websocket.close(code=4001, reason="Token expired or invalid")
        return
    except Exception:
        await websocket.accept()
        await websocket.close(code=4001, reason="Authentication failed")
        return

    handler = ChatWebSocketHandler(
        session_factory=AsyncSessionLocal,
        search_service=search_service,
        llm_provider=llm_provider,
        event_bus=event_bus,
        cache=cache,
    )

    connection_id: Optional[str] = None
    try:
        connection_id = await handler.connect(websocket, org_id, user_id)
        while True:
            try:
                data = await websocket.receive_json()
            except ValueError:
                await websocket.send_json({"type": "error", "payload": {"message": "Invalid JSON message"}})
                continue
            if not isinstance(data, dict):
                await websocket.send_json({"type": "error", "payload": {"message": "Message must be a JSON object"}})
                continue
            await handler.handle_message(websocket, connection_id, data)
    except WebSocketDisconnect:
        pass  # Normal close — cleanup in finally
    except Exception as e:
        ws_logger.exception(f"ws_connection_error error={type(e).__name__}: {e}")
    finally:
        if connection_id:
            await handler.disconnect(connection_id, org_id, user_id)

