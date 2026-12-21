"""
Dependency injection for chat module.

Provides FastAPI dependencies for injecting services and repositories.
Following the same pattern as documents/dependencies.py.
"""

from typing import Annotated

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events import event_bus
from app.identity.auth.dependencies import get_current_user as get_auth_user
from app.identity.users.models import User
from app.identity.tenants.models import Organization, Membership

from app.business.chat.repository import (
    IChatSessionRepository,
    IChatMessageRepository,
    IActiveConnectionRepository,
    ChatSessionRepository,
    ChatMessageRepository,
    ActiveConnectionRepository,
)
from app.business.chat.service import ChatService, IChatService


# =============================================================================
# Repository Dependencies
# =============================================================================

def get_session_repository(
    db: AsyncSession = Depends(get_db),
) -> IChatSessionRepository:
    """Get the chat session repository."""
    return ChatSessionRepository(db)


def get_message_repository(
    db: AsyncSession = Depends(get_db),
) -> IChatMessageRepository:
    """Get the chat message repository."""
    return ChatMessageRepository(db)


def get_connection_repository(
    db: AsyncSession = Depends(get_db),
) -> IActiveConnectionRepository:
    """Get the active connection repository."""
    return ActiveConnectionRepository(db)


# =============================================================================
# Service Dependencies
# =============================================================================

from app.business.rag.dependencies import get_rag_service, get_session_history_buffer
from app.business.rag.service import IRAGService

async def get_chat_service(
    session_repo: IChatSessionRepository = Depends(get_session_repository),
    message_repo: IChatMessageRepository = Depends(get_message_repository),
    connection_repo: IActiveConnectionRepository = Depends(get_connection_repository),
    rag_service: IRAGService = Depends(get_rag_service),
) -> IChatService:
    """Get the chat service with all dependencies injected."""
    from app.platform.config import get_settings
    settings = get_settings()

    return ChatService(
        session_repo=session_repo,
        message_repo=message_repo,
        connection_repo=connection_repo,
        event_bus=event_bus,
        rag_service=rag_service,
        history_buffer=get_session_history_buffer(),
        fallback_max_tokens=settings.chat_fallback_max_tokens,
    )


# =============================================================================
# User Context Dependencies
# =============================================================================

class CurrentUser:
    """
    Dependency for getting current user context.

    Provides user_id and org_id for the current request.
    """

    def __init__(self, user_id: str, org_id: str):
        self.user_id = user_id
        self.org_id = org_id


async def get_current_user(
    user: User = Depends(get_auth_user),
    db: AsyncSession = Depends(get_db),
) -> CurrentUser:
    """Get the current user context from JWT auth."""
    org_id = user.current_org_id

    if not org_id:
        result = await db.execute(
            select(Organization.id)
            .join(Membership, Membership.org_id == Organization.id)
            .where(Membership.user_id == user.id)
            .limit(1)
        )
        org_id = result.scalar_one_or_none()

    if not org_id:
        from fastapi import HTTPException, status
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User has no organization membership",
        )

    return CurrentUser(user_id=str(user.id), org_id=str(org_id))


# =============================================================================
# Type Aliases for Cleaner Signatures
# =============================================================================

ChatServiceDep = Annotated[IChatService, Depends(get_chat_service)]
UserContextDep = Annotated[CurrentUser, Depends(get_current_user)]


# =============================================================================
# Report Service Dependencies (merged from Research module)
#
# ChatReportService is stateless (wraps ReportGenerator + ChartRenderer),
# so a fresh instance per request is fine — no connection pooling needed.
# =============================================================================

from app.business.chat.reports.service import ChatReportService


def get_chat_report_service() -> ChatReportService:
    """Dependency injection for ChatReportService."""
    return ChatReportService()


ChatReportServiceDep = Annotated[ChatReportService, Depends(get_chat_report_service)]
