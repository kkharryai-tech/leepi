"""
FastAPI dependencies for the Search module.

Provides dependency injection for search-related services and authentication.
"""

from typing import Annotated, Optional

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.config import get_settings
from app.business.search.repository import (
    SearchHistoryRepository,
    SavedSearchRepository,
)
from app.business.search.service import SearchService
from app.business.search.engines.factory import (
    SearchEngineFactory,
    get_search_engine_factory,
)
from app.business.search.reranking.factory import (
    RerankerFactory,
    get_reranker_factory,
)
from app.business.documents.repository import DocumentCollectionRepository
from app.features.sharing.repository import FolderShareRepository


async def get_search_history_repository(
    db: AsyncSession = Depends(get_db),
) -> SearchHistoryRepository:
    """Get search history repository instance."""
    return SearchHistoryRepository(db)


async def get_saved_search_repository(
    db: AsyncSession = Depends(get_db),
) -> SavedSearchRepository:
    """Get saved search repository instance."""
    return SavedSearchRepository(db)


async def get_document_collection_repository(
    db: AsyncSession = Depends(get_db),
) -> DocumentCollectionRepository:
    """Get document collection repository instance for folder access control."""
    return DocumentCollectionRepository(db)


async def get_folder_share_repository(
    db: AsyncSession = Depends(get_db),
) -> FolderShareRepository:
    """Get folder share repository instance for shared folder access."""
    return FolderShareRepository(db)


def get_search_service(
    history_repo: SearchHistoryRepository = Depends(get_search_history_repository),
    saved_search_repo: SavedSearchRepository = Depends(get_saved_search_repository),
    collection_repo: DocumentCollectionRepository = Depends(get_document_collection_repository),
    share_repo: FolderShareRepository = Depends(get_folder_share_repository),
) -> SearchService:
    """
    Get search service instance with injected dependencies.

    The service is configured with:
    - Search history repository
    - Saved search repository
    - Search engine factory
    - Reranker factory
    - Cache settings from configuration
    - Document collection repository (for folder access control)
    - Folder share repository (for shared folder access)
    """
    settings = get_settings()

    return SearchService(
        history_repo=history_repo,
        saved_search_repo=saved_search_repo,
        engine_factory=get_search_engine_factory(),
        reranker_factory=get_reranker_factory(),
        cache_enabled=settings.cache_enabled,
        cache_ttl_seconds=settings.cache_default_ttl,
        collection_repo=collection_repo,
        share_repo=share_repo,
    )


# Type aliases for cleaner dependency injection
SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]


# Authentication dependencies
# These would typically come from the identity module

async def get_current_user_id(
    x_user_id: Optional[str] = Header(None, alias="X-User-ID"),
    authorization: Optional[str] = Header(None),
) -> str:
    """
    Get the current user ID from request headers.

    In a real implementation, this would decode and validate a JWT token.
    For now, we use a header-based approach for simplicity.
    """
    if x_user_id:
        return x_user_id

    # In production, decode JWT from Authorization header
    if authorization and authorization.startswith("Bearer "):
        # Placeholder: would decode JWT and extract user_id
        pass

    # For development/testing, use a default
    return "anonymous"


async def get_current_org_id(
    x_org_id: Optional[str] = Header(None, alias="X-Org-ID"),
    authorization: Optional[str] = Header(None),
) -> str:
    """
    Get the current organization ID from request headers.

    In a real implementation, this would be extracted from JWT claims
    or determined from user context.
    """
    if x_org_id:
        return x_org_id

    # In production, extract from JWT or user context
    if authorization and authorization.startswith("Bearer "):
        # Placeholder: would decode JWT and extract org_id
        pass

    # For development/testing, use a default
    return "default-org"


# Authenticated user context
class UserContext:
    """User context for authenticated requests."""

    def __init__(self, user_id: str, org_id: str):
        self.user_id = user_id
        self.org_id = org_id


async def get_user_context(
    user_id: str = Depends(get_current_user_id),
    org_id: str = Depends(get_current_org_id),
) -> UserContext:
    """Get authenticated user context."""
    if not user_id or user_id == "anonymous":
        # In production, raise auth error
        # raise HTTPException(
        #     status_code=status.HTTP_401_UNAUTHORIZED,
        #     detail="Authentication required",
        # )
        pass

    return UserContext(user_id=user_id, org_id=org_id)


UserContextDep = Annotated[UserContext, Depends(get_user_context)]


# Optional authentication for public endpoints
async def get_optional_user_context(
    user_id: str = Depends(get_current_user_id),
    org_id: str = Depends(get_current_org_id),
) -> Optional[UserContext]:
    """Get user context if authenticated, None otherwise."""
    if user_id and user_id != "anonymous":
        return UserContext(user_id=user_id, org_id=org_id)
    return None


OptionalUserContextDep = Annotated[Optional[UserContext], Depends(get_optional_user_context)]
