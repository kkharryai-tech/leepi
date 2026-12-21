"""Pydantic DTOs for KG link prediction API."""

from typing import Optional

from pydantic import BaseModel, Field


class PredictedLinkResponse(BaseModel):
    """A single predicted link between entities.

    Attributes:
        entity_id: Predicted entity UUID.
        entity_name: Predicted entity canonical name.
        entity_type: Predicted entity type.
        score: TransE embedding score (higher = more plausible).
        relationship_type: Predicted relationship type.
    """

    entity_id: str
    entity_name: str
    entity_type: str
    score: float
    relationship_type: str
    confidence: float = Field(0.0, description="Z-score confidence (higher = more confident)")


class PredictionListResponse(BaseModel):
    """Response for link prediction endpoint.

    Attributes:
        entity_id: Source entity UUID.
        entity_name: Source entity canonical name.
        direction: Prediction direction (tail or head).
        predictions: Ranked list of predicted links.
        model_trained: Whether the model was trained for this request.
        training_stats: TransE training statistics.
    """

    entity_id: str
    entity_name: str
    direction: str = "tail"
    predictions: list[PredictedLinkResponse]
    model_trained: bool
    training_stats: Optional[dict] = None


class TrainingStatusResponse(BaseModel):
    """Response for prediction model training status.

    Attributes:
        org_id: Organization ID.
        is_trained: Whether a model exists for this org.
        n_entities: Number of entities in model.
        n_relations: Number of relation types in model.
        n_triples: Number of training triples.
        last_trained: ISO timestamp of last training.
    """

    org_id: str
    is_trained: bool
    n_entities: int = 0
    n_relations: int = 0
    n_triples: int = 0
    last_trained: Optional[str] = None
