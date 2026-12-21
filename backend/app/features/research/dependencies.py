"""
Dependency injection for research module.

Provides FastAPI dependencies for injecting services and repositories.
Following the same pattern as business/chat/dependencies.py.
"""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.events import event_bus
from app.platform.llm import get_llm_provider as _get_llm_provider, ILLMProvider
from app.business.rag.dependencies import get_rag_service

from app.features.research.service import ResearchService, IResearchService


# =============================================================================
# Service Dependencies
# =============================================================================


def get_llm_provider_dep() -> ILLMProvider:
    """Wrapper for get_llm_provider to work with FastAPI Depends."""
    return _get_llm_provider()


async def get_research_service(
    db: AsyncSession = Depends(get_db),
    llm_provider: ILLMProvider = Depends(get_llm_provider_dep),
    rag_service = Depends(get_rag_service),
) -> IResearchService:
    """Get the research service with all dependencies injected."""
    return ResearchService(
        db=db,
        llm_provider=llm_provider,
        event_bus=event_bus,
        rag_service=rag_service,
    )


# =============================================================================
# Type Aliases for Cleaner Signatures
# =============================================================================

ResearchServiceDep = Annotated[IResearchService, Depends(get_research_service)]
