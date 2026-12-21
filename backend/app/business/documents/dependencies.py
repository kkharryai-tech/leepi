"""
Dependency injection for documents module.

Provides FastAPI dependencies for injecting services and repositories.
"""

from typing import Optional
from functools import lru_cache
from uuid import uuid4

from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events import event_bus
from app.platform.storage.local import LocalStorage
from app.platform.config import get_settings

from app.identity.auth.dependencies import get_current_user as get_auth_user
from app.identity.users.models import User
from app.identity.tenants.models import Organization, Membership, Team, MembershipRole, SubscriptionTier

from app.business.documents.repository import (
    DocumentRepository,
    DocumentChunkRepository,
    DocumentCollectionRepository,
    DocumentTagRepository,
)
from app.business.documents.storage import DocumentStorageManager
from app.business.documents.processors import ProcessorFactory
from app.business.documents.chunking import ChunkerFactory
from app.business.documents.service import DocumentService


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
        # Fallback: find any organization the user belongs to
        result = await db.execute(
            select(Organization.id)
            .join(Membership, Membership.org_id == Organization.id)
            .where(Membership.user_id == user.id)
            .limit(1)
        )
        org_id = result.scalar_one_or_none()

    # If still no org, auto-create a Personal Workspace
    if not org_id:
        new_org_id = str(uuid4())
        # Use email prefix for name/slug
        name_part = user.email.split('@')[0]
        org_name = f"{name_part}'s Workspace"
        slug = f"{name_part}-{str(uuid4())[:8]}"

        # Create Organization
        new_org = Organization(
            id=new_org_id,
            name=org_name,
            slug=slug,
            is_personal=True,
            owner_id=user.id,
            subscription_tier=SubscriptionTier.FREE.value,
            settings={}
        )
        db.add(new_org)

        # Create Default Team
        new_team = Team(
            id=str(uuid4()),
            org_id=new_org_id,
            name="General",
            description="Default team",
            is_default=True,
            created_by_id=user.id
        )
        db.add(new_team)

        # Create Owner Membership
        new_membership = Membership(
            id=str(uuid4()),
            user_id=user.id,
            org_id=new_org_id,
            team_id=new_team.id,
            role=MembershipRole.OWNER.value
        )
        db.add(new_membership)

        # Update user's current_org_id
        # We fetch the user from this session to ensure attachment
        user_db = await db.get(User, user.id)
        if user_db:
            user_db.current_org_id = new_org_id
            db.add(user_db)

        await db.commit()
        org_id = new_org_id

    return CurrentUser(user_id=user.id, org_id=org_id)


async def get_processor_factory(
    db: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(get_current_user),
) -> ProcessorFactory:
    """
    Get the processor factory with user-specific configuration.

    Fetches the user's organization subscription tier to enable intelligent
    PDF routing (e.g., LlamaParse for paid tiers, pdfplumber for free tier).
    """
    from app.identity.billing.dependencies import get_tier_context_async
    
    tier_ctx = await get_tier_context_async(current_user.org_id, db)

    from app.business.documents.processors.factory import get_cached_processor_factory
    return get_cached_processor_factory(user_tier=tier_ctx.tier_value, org_id=current_user.org_id)


@lru_cache()
def get_chunker_factory() -> ChunkerFactory:
    """Get the chunker factory (singleton)."""
    return ChunkerFactory()


def get_storage_backend():
    """Get the storage backend based on configuration."""
    from app.platform.storage.factory import get_storage_backend as get_backend
    return get_backend()


def get_storage_manager(
    storage_backend=Depends(get_storage_backend),
) -> DocumentStorageManager:
    """Get the document storage manager."""
    return DocumentStorageManager(
        storage_backend=storage_backend,
        base_path="documents",
    )


def get_document_repository(
    db: AsyncSession = Depends(get_db),
) -> DocumentRepository:
    """Get the document repository."""
    return DocumentRepository(db)


def get_chunk_repository(
    db: AsyncSession = Depends(get_db),
) -> DocumentChunkRepository:
    """Get the chunk repository."""
    return DocumentChunkRepository(db)


def get_collection_repository(
    db: AsyncSession = Depends(get_db),
) -> DocumentCollectionRepository:
    """Get the collection repository."""
    return DocumentCollectionRepository(db)


def get_tag_repository(
    db: AsyncSession = Depends(get_db),
) -> DocumentTagRepository:
    """Get the tag repository."""
    return DocumentTagRepository(db)


def get_document_service(
    document_repo: DocumentRepository = Depends(get_document_repository),
    chunk_repo: DocumentChunkRepository = Depends(get_chunk_repository),
    collection_repo: DocumentCollectionRepository = Depends(get_collection_repository),
    tag_repo: DocumentTagRepository = Depends(get_tag_repository),
    storage_manager: DocumentStorageManager = Depends(get_storage_manager),
    processor_factory: ProcessorFactory = Depends(get_processor_factory),
    chunker_factory: ChunkerFactory = Depends(get_chunker_factory),
) -> DocumentService:
    """Get the document service with all dependencies injected."""
    return DocumentService(
        document_repo=document_repo,
        chunk_repo=chunk_repo,
        collection_repo=collection_repo,
        tag_repo=tag_repo,
        storage_manager=storage_manager,
        processor_factory=processor_factory,
        chunker_factory=chunker_factory,
        event_bus=event_bus,
    )

