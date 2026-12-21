"""Link prediction service — trains TransE on KG triples, serves predictions.

Loads entity/edge data from PG, trains lightweight TransE embeddings,
and predicts missing links. Supports org-wide and document-scoped prediction.
"""

from typing import Optional

from app.features.knowledge_graph.prediction.transe import TransEModel
from app.features.knowledge_graph.repository import KnowledgeGraphRepository
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Minimum triples needed for meaningful training.
# 10 is the floor — below this, TransE embeddings have too few gradient updates
# to learn any structure, and predictions are essentially random.
_MIN_TRIPLES = 10


class LinkPredictionService:
    """Predicts missing KG links using TransE embeddings.

    Attributes:
        _repository: KG repository for loading entities/edges.
        _dim: Embedding dimension for TransE.
        _epochs: Training epochs.
    """

    def __init__(
        self,
        repository: KnowledgeGraphRepository,
        dim: int = 50,
        epochs: int = 100,
    ) -> None:
        self._repository = repository
        self._dim = dim
        self._epochs = epochs

    def _adaptive_params(
        self, n_entities: int, n_triples: int
    ) -> tuple[int, int, int]:
        """Scale dim, epochs, n_negatives to graph size to prevent overfitting.

        Small graphs with few entities/triples need smaller embedding dimensions
        and fewer training epochs. A 50-dim embedding on 10 entities has 500+
        parameters per entity — massively overparameterized for 15 training
        samples. This method reduces capacity to match data size.

        Args:
            n_entities: Number of unique entities in the graph.
            n_triples: Number of training triples (edges).

        Returns:
            (dim, epochs, n_negatives) tuple scaled to graph size.
        """
        # Dimension: cap at half entity count so we don't have more parameters
        # than data points. Floor of 10 to maintain minimum representational
        # capacity. Ceiling from self._dim (default 50).
        dim = max(10, min(self._dim, n_entities // 2))

        # Epochs: fewer for small graphs to avoid memorization.
        # < 20 triples: 1/3 epochs (high overfit risk)
        # 20-99 triples: 1/2 epochs (moderate)
        # 100+: full epochs (enough data to generalize)
        if n_triples < 20:
            epochs = max(30, self._epochs // 3)
        elif n_triples < 100:
            epochs = max(50, self._epochs // 2)
        else:
            epochs = self._epochs

        # Negative samples: can't corrupt with entities that don't exist.
        # Cap at entity_count - 2 (exclude head and tail themselves).
        n_negatives = min(5, max(1, n_entities - 2))

        return dim, epochs, n_negatives

    async def _load_triples(
        self,
        org_id: str,
        document_id: Optional[str] = None,
    ) -> list[tuple[str, str, str]]:
        """Load (source_name, relation_type, target_name) triples from PG.

        Args:
            org_id: Organization ID.
            document_id: Optional document scope.

        Returns:
            List of named triples for TransE training.
        """
        if document_id:
            entities = await self._repository.list_entities_for_document(
                document_id, org_id
            )
            entity_ids = [str(e.id) for e in entities]
            edges = await self._repository.list_edges_for_entities(
                entity_ids, org_id
            )
        else:
            entities = await self._repository.list_all_entities(org_id)
            edges = await self._repository.list_all_edges(org_id)

        # Build ID → name lookup
        id_to_name: dict[str, str] = {
            str(e.id): e.canonical_name for e in entities
        }
        # Build ID → type lookup (for enriching predictions)
        self._id_to_type: dict[str, str] = {
            str(e.id): e.entity_type for e in entities
        }
        # Build name → ID reverse lookup
        self._name_to_id: dict[str, str] = {
            e.canonical_name: str(e.id) for e in entities
        }

        triples = []
        for edge in edges:
            src = id_to_name.get(str(edge.source_entity_id))
            tgt = id_to_name.get(str(edge.target_entity_id))
            if src and tgt:
                triples.append((src, edge.relationship_type, tgt))

        return triples

    async def predict_links(
        self,
        entity_id: str,
        org_id: str,
        relationship_type: str,
        direction: str = "tail",
        top_k: int = 10,
        document_id: Optional[str] = None,
    ) -> dict:
        """Predict missing links for an entity.

        Args:
            entity_id: Source entity UUID.
            org_id: Organization ID.
            relationship_type: Relation to predict along.
            direction: "tail" predicts (entity, rel, ?) or "head" predicts (?, rel, entity).
            top_k: Number of predictions.
            document_id: Optional document scope.

        Returns:
            Prediction result dict with entity info, predictions, and training stats.
        """
        # Validate entity exists
        entity = await self._repository.get_entity_by_id(entity_id, org_id)
        if not entity:
            return {
                "entity_id": entity_id,
                "entity_name": "",
                "direction": direction,
                "predictions": [],
                "model_trained": False,
                "training_stats": None,
            }

        entity_name = entity.canonical_name

        # Load triples
        triples = await self._load_triples(org_id, document_id=document_id)

        if len(triples) < _MIN_TRIPLES:
            logger.info(
                f"prediction_skip_insufficient_triples "
                f"n_triples={len(triples)} min={_MIN_TRIPLES} org_id={org_id}"
            )
            return {
                "entity_id": entity_id,
                "entity_name": entity_name,
                "direction": direction,
                "predictions": [],
                "model_trained": False,
                "training_stats": None,
            }

        # Count unique entities for adaptive hyperparameter scaling
        entities_in_graph: set[str] = set()
        for h, _, t in triples:
            entities_in_graph.add(h)
            entities_in_graph.add(t)

        dim, epochs, n_negatives = self._adaptive_params(
            len(entities_in_graph), len(triples)
        )

        # Train TransE with graph-size-adapted hyperparameters
        model = TransEModel(dim=dim, seed=42)
        stats = model.train(triples, epochs=epochs, n_negatives=n_negatives)

        # Find known connections to exclude
        exclude_known: set[str] = set()
        for src, rel, tgt in triples:
            if direction == "tail" and src == entity_name and rel == relationship_type:
                exclude_known.add(tgt)
            elif direction == "head" and tgt == entity_name and rel == relationship_type:
                exclude_known.add(src)

        # Predict
        if direction == "tail":
            raw_predictions = model.predict_tails(
                entity_name, relationship_type,
                top_k=top_k, exclude_known=exclude_known,
            )
        else:
            raw_predictions = model.predict_heads(
                relationship_type, entity_name,
                top_k=top_k, exclude_known=exclude_known,
            )

        # Enrich predictions with entity IDs and types
        predictions = []
        for pred in raw_predictions:
            pred_name = pred["entity_id"]  # TransE returns name as entity_id
            pred_real_id = self._name_to_id.get(pred_name, "")
            pred_type = self._id_to_type.get(pred_real_id, "UNKNOWN")
            predictions.append({
                "entity_id": pred_real_id,
                "entity_name": pred_name,
                "entity_type": pred_type,
                "score": pred["score"],
                "relationship_type": relationship_type,
            })

        # Confidence filtering: compute z-score for each prediction.
        # A flat score distribution (std ≈ 0) means the model learned nothing
        # meaningful — all entities scored equally, so predictions are random.
        # We keep only predictions with z-score > 0.5 (above-average confidence).
        if predictions:
            scores = [p["score"] for p in predictions]
            mean_s = sum(scores) / len(scores)
            std_s = (sum((s - mean_s) ** 2 for s in scores) / len(scores)) ** 0.5

            if std_s > 1e-6:
                for p in predictions:
                    p["confidence"] = round((p["score"] - mean_s) / std_s, 4)
                predictions = [p for p in predictions if p["confidence"] > 0.5]
            else:
                # All scores identical — model learned nothing useful
                predictions = []

        logger.info(
            f"prediction_complete entity={entity_name} "
            f"relation={relationship_type} direction={direction} "
            f"predictions={len(predictions)} org_id={org_id}"
        )

        return {
            "entity_id": entity_id,
            "entity_name": entity_name,
            "direction": direction,
            "predictions": predictions,
            "model_trained": True,
            "training_stats": stats,
        }
