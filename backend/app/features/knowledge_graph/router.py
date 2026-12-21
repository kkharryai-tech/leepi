"""FastAPI router for Knowledge Graph API.

Provides REST endpoints for entity CRUD, graph queries, and build operations.
All endpoints require authentication and filter by org_id.
"""

from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query

from app.features.knowledge_graph.dependencies import (
    get_kg_service,
    require_kg_enabled,
)
from app.features.knowledge_graph.exceptions import NodeNotFoundError
from app.features.knowledge_graph.schemas import (
    BuildGraphRequest,
    EntityDetailResponse,
    EntityListRequest,
    EntityResponse,
    GraphStatsResponse,
    MergeEntitiesRequest,
    NeighborhoodResponse,
)
from app.features.knowledge_graph.service import KnowledgeGraphService
from app.identity.auth.current_user import CurrentUser, get_current_user
from app.platform.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.get("/entities")
async def list_entities(
    entity_type: Optional[str] = Query(None),
    document_id: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """List entities with pagination and optional type/document filter.

    Args:
        entity_type: Optional entity type filter.
        document_id: Optional document filter — only entities linked to this doc.
        page: Page number.
        page_size: Items per page.
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Paginated entity list.
    """
    return await service.list_entities(
        org_id=current_user.org_id,
        entity_type=entity_type,
        document_id=document_id,
        page=page,
        page_size=page_size,
    )


@router.get("/entities/{entity_id}")
async def get_entity(
    entity_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Get entity detail by ID.

    Args:
        entity_id: Entity UUID.
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Entity detail with edges and documents.
    """
    try:
        return await service.get_entity(entity_id, current_user.org_id)
    except NodeNotFoundError:
        raise HTTPException(status_code=404, detail="Entity not found")


@router.post("/entities/merge")
async def merge_entities(
    request: MergeEntitiesRequest,
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Merge two entities into one.

    Args:
        request: Merge request with source and target IDs.
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Merged entity detail.
    """
    # TODO: Implement merge in service
    raise HTTPException(status_code=501, detail="Not implemented yet")


@router.get("/entities/{entity_id}/documents")
async def get_entity_documents(
    entity_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Get documents linked to an entity.

    Args:
        entity_id: Entity UUID.
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Document list for the entity.
    """
    try:
        entity = await service.get_entity(entity_id, current_user.org_id)
        return {"entity_id": entity_id, "document_ids": entity.get("document_ids", [])}
    except NodeNotFoundError:
        raise HTTPException(status_code=404, detail="Entity not found")


@router.get("/entities/{entity_id}/neighborhood")
async def get_neighborhood(
    entity_id: str,
    depth: int = Query(2, ge=1, le=4),
    max_results: int = Query(20, ge=1, le=100),
    document_id: Optional[str] = Query(
        None, description="Scope neighborhood to a specific document"
    ),
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Get entity neighborhood via graph traversal.

    Args:
        entity_id: Starting entity UUID.
        depth: Hop depth (1-4).
        max_results: Maximum results.
        document_id: Optional document ID to scope to.
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Neighborhood with entities and edges.
    """
    neighbors = await service.get_neighborhood(
        entity_id,
        current_user.org_id,
        depth=depth,
        max_results=max_results,
        document_id=document_id,
    )
    return {"entity_id": entity_id, "neighbors": neighbors, "hop_depth": depth}


@router.post("/build", status_code=501)
async def build_graph(
    request: BuildGraphRequest = None,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Trigger full knowledge graph build (async).

    Note: KG entities are built automatically during document ingestion.
    Manual full-rebuild is not yet implemented.
    """
    return {
        "status": "not_implemented",
        "message": "Manual graph build is not yet available. Knowledge graph entities are built automatically during document ingestion.",
        "org_id": current_user.org_id,
    }


@router.post("/build/{document_id}", status_code=501)
async def build_document_graph(
    document_id: str,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Trigger incremental graph update for a single document.

    Note: KG entities are built automatically during document ingestion.
    Manual per-document rebuild is not yet implemented.
    """
    return {
        "status": "not_implemented",
        "message": f"Manual graph build for document {document_id} is not yet available. Entities are built automatically during ingestion.",
        "document_id": document_id,
    }


@router.get("/sync-status/{document_id}")
async def get_sync_status(
    document_id: str,
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Get Neo4j sync status for a document.

    Args:
        document_id: Document UUID.
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Sync status record or 404.
    """
    result = await service.get_sync_status(document_id, current_user.org_id)
    if result is None:
        raise HTTPException(status_code=404, detail="No sync status found for document")
    return result


@router.get("/stats")
async def get_stats(
    current_user: CurrentUser = Depends(get_current_user),
    service: KnowledgeGraphService = Depends(get_kg_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Get knowledge graph statistics.

    Args:
        current_user: Authenticated user.
        service: Knowledge graph service.

    Returns:
        Graph statistics with entity/edge counts.
    """
    return await service.get_stats(current_user.org_id)
