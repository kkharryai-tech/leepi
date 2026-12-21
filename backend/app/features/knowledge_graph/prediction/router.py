"""FastAPI router for KG link prediction API.

Provides endpoint for predicting missing entity links using TransE embeddings.
Supports org-wide and document-scoped predictions.
"""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.knowledge_graph.dependencies import require_kg_enabled
from app.features.knowledge_graph.prediction.service import (
    LinkPredictionService,
)
from app.features.knowledge_graph.repository import KnowledgeGraphRepository
from app.identity.auth.current_user import CurrentUser, get_current_user
from app.platform.database.connection import get_db
from app.platform.logging import get_logger

logger = get_logger(__name__)

prediction_router = APIRouter()


async def get_prediction_service(
    db: AsyncSession = Depends(get_db),
) -> LinkPredictionService:
    """Build LinkPredictionService with repository from session."""
    repository = KnowledgeGraphRepository(db)
    return LinkPredictionService(repository=repository)


@prediction_router.get("/entities/{entity_id}/predicted-links")
async def predict_links(
    entity_id: str,
    relationship_type: str = Query(..., description="Relation type to predict along"),
    direction: str = Query("tail", description="Predict tail (entity,rel,?) or head (?,rel,entity)"),
    top_k: int = Query(10, ge=1, le=50, description="Number of predictions"),
    document_id: Optional[str] = Query(None, description="Scope prediction to a specific document"),
    current_user: CurrentUser = Depends(get_current_user),
    service: LinkPredictionService = Depends(get_prediction_service),
    _kg_guard: None = Depends(require_kg_enabled),
) -> dict:
    """Predict missing links for an entity using TransE embeddings.

    Args:
        entity_id: Entity UUID.
        relationship_type: Relation type to predict along.
        direction: "tail" or "head".
        top_k: Number of predictions to return.
        document_id: Optional document ID to scope predictions.
        current_user: Authenticated user.
        service: Link prediction service.

    Returns:
        Prediction results with scores and training stats.
    """
    return await service.predict_links(
        entity_id=entity_id,
        org_id=current_user.org_id,
        relationship_type=relationship_type,
        direction=direction,
        top_k=top_k,
        document_id=document_id,
    )
