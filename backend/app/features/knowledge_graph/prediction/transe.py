"""TransE link prediction — lightweight numpy implementation.

Learns entity/relation embeddings: h + r ≈ t.
Score: -||h + r - t|| (higher is better).
Trains in <5s on CPU for <10K triples. Zero external deps beyond numpy.
"""

import numpy as np
from typing import Optional


class TransEModel:
    """TransE knowledge graph embedding model.

    Attributes:
        dim: Embedding dimension.
        entity_embeddings: Entity embedding matrix (n_entities × dim).
        relation_embeddings: Relation embedding matrix (n_relations × dim).
        entity_to_idx: Entity ID → index mapping.
        relation_to_idx: Relation type → index mapping.
        idx_to_entity: Index → entity ID mapping.
    """

    def __init__(self, dim: int = 50, seed: int = 42) -> None:
        self.dim = dim
        self._rng = np.random.RandomState(seed)
        self.entity_embeddings: Optional[np.ndarray] = None
        self.relation_embeddings: Optional[np.ndarray] = None
        self.entity_to_idx: dict[str, int] = {}
        self.relation_to_idx: dict[str, int] = {}
        self.idx_to_entity: dict[int, str] = {}
        self._trained = False

    @property
    def is_trained(self) -> bool:
        return self._trained

    def train(
        self,
        triples: list[tuple[str, str, str]],
        epochs: int = 100,
        lr: float = 0.01,
        margin: float = 1.0,
        n_negatives: int = 5,
    ) -> dict:
        """Train TransE on (head, relation, tail) triples.

        Args:
            triples: List of (head_id, relation_type, tail_id) tuples.
            epochs: Training epochs.
            lr: Learning rate.
            margin: Margin for margin-based loss.
            n_negatives: Negative samples per positive.

        Returns:
            Training stats dict.
        """
        if not triples:
            return {"epochs": 0, "loss": 0.0, "n_entities": 0, "n_triples": 0}

        # Build index mappings
        entities = set()
        relations = set()
        for h, r, t in triples:
            entities.add(h)
            entities.add(t)
            relations.add(r)

        self.entity_to_idx = {e: i for i, e in enumerate(sorted(entities))}
        self.idx_to_entity = {i: e for e, i in self.entity_to_idx.items()}
        self.relation_to_idx = {r: i for i, r in enumerate(sorted(relations))}

        n_ent = len(self.entity_to_idx)
        n_rel = len(self.relation_to_idx)

        # Initialize embeddings (uniform, then normalize)
        self.entity_embeddings = self._rng.uniform(
            -6.0 / np.sqrt(self.dim),
            6.0 / np.sqrt(self.dim),
            (n_ent, self.dim),
        )
        self.relation_embeddings = self._rng.uniform(
            -6.0 / np.sqrt(self.dim),
            6.0 / np.sqrt(self.dim),
            (n_rel, self.dim),
        )
        # Normalize relation embeddings
        norms = np.linalg.norm(self.relation_embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self.relation_embeddings /= norms

        # Convert triples to index arrays
        h_idx = np.array([self.entity_to_idx[h] for h, _, _ in triples])
        r_idx = np.array([self.relation_to_idx[r] for _, r, _ in triples])
        t_idx = np.array([self.entity_to_idx[t] for _, _, t in triples])

        final_loss = 0.0
        for epoch in range(epochs):
            epoch_loss = 0.0

            for i in range(len(triples)):
                h_emb = self.entity_embeddings[h_idx[i]]
                r_emb = self.relation_embeddings[r_idx[i]]
                t_emb = self.entity_embeddings[t_idx[i]]

                # Positive score: ||h + r - t||
                pos_score = np.linalg.norm(h_emb + r_emb - t_emb)

                # Negative sampling: corrupt head or tail
                for _ in range(n_negatives):
                    if self._rng.random() < 0.5:
                        neg_idx = self._rng.randint(0, n_ent)
                        neg_emb = self.entity_embeddings[neg_idx]
                        neg_score = np.linalg.norm(neg_emb + r_emb - t_emb)
                    else:
                        neg_idx = self._rng.randint(0, n_ent)
                        neg_emb = self.entity_embeddings[neg_idx]
                        neg_score = np.linalg.norm(h_emb + r_emb - neg_emb)

                    # Margin-based loss: max(0, margin + pos - neg)
                    loss = max(0.0, margin + pos_score - neg_score)
                    if loss > 0:
                        epoch_loss += loss

                        # SGD update (gradient of ||x|| = x/||x||)
                        pos_diff = h_emb + r_emb - t_emb
                        pos_norm = max(np.linalg.norm(pos_diff), 1e-8)
                        pos_grad = pos_diff / pos_norm

                        # Update positive triple embeddings
                        self.entity_embeddings[h_idx[i]] -= lr * pos_grad
                        self.entity_embeddings[t_idx[i]] += lr * pos_grad
                        self.relation_embeddings[r_idx[i]] -= lr * pos_grad

                        # Update negative sample
                        neg_diff = (
                            (self.entity_embeddings[neg_idx] + r_emb - t_emb)
                            if self._rng.random() < 0.5
                            else (h_emb + r_emb - self.entity_embeddings[neg_idx])
                        )
                        neg_norm = max(np.linalg.norm(neg_diff), 1e-8)
                        neg_grad = neg_diff / neg_norm
                        self.entity_embeddings[neg_idx] += lr * neg_grad

            # Normalize entity embeddings after each epoch
            norms = np.linalg.norm(
                self.entity_embeddings, axis=1, keepdims=True
            )
            norms = np.maximum(norms, 1e-8)
            self.entity_embeddings /= norms

            final_loss = epoch_loss / max(len(triples), 1)

        self._trained = True
        return {
            "epochs": epochs,
            "loss": round(float(final_loss), 4),
            "n_entities": n_ent,
            "n_relations": n_rel,
            "n_triples": len(triples),
        }

    def score(self, head_id: str, relation: str, tail_id: str) -> float:
        """Score a single triple (higher = more plausible).

        Args:
            head_id: Head entity ID.
            relation: Relation type.
            tail_id: Tail entity ID.

        Returns:
            Score (negative L2 distance, higher is better).
        """
        if not self._trained:
            return 0.0
        h_idx = self.entity_to_idx.get(head_id)
        r_idx = self.relation_to_idx.get(relation)
        t_idx = self.entity_to_idx.get(tail_id)
        if h_idx is None or r_idx is None or t_idx is None:
            return float("-inf")

        h = self.entity_embeddings[h_idx]
        r = self.relation_embeddings[r_idx]
        t = self.entity_embeddings[t_idx]
        return -float(np.linalg.norm(h + r - t))

    def predict_tails(
        self,
        head_id: str,
        relation: str,
        top_k: int = 10,
        exclude_known: set[str] | None = None,
    ) -> list[dict]:
        """Predict most plausible tail entities for (head, relation, ?).

        Args:
            head_id: Head entity ID.
            relation: Relation type.
            top_k: Number of predictions to return.
            exclude_known: Entity IDs to exclude (e.g., already-connected).

        Returns:
            List of {entity_id, score} dicts, sorted by score descending.
        """
        if not self._trained:
            return []
        h_idx = self.entity_to_idx.get(head_id)
        r_idx = self.relation_to_idx.get(relation)
        if h_idx is None or r_idx is None:
            return []

        h = self.entity_embeddings[h_idx]
        r = self.relation_embeddings[r_idx]

        # Score all tail candidates: -||h + r - t_i||
        diffs = self.entity_embeddings - (h + r)
        scores = -np.linalg.norm(diffs, axis=1)

        # Exclude known entities
        exclude_idxs = set()
        exclude_idxs.add(h_idx)  # Don't predict self
        if exclude_known:
            for eid in exclude_known:
                idx = self.entity_to_idx.get(eid)
                if idx is not None:
                    exclude_idxs.add(idx)

        # Sort by score descending
        ranked = np.argsort(scores)[::-1]
        results = []
        for idx in ranked:
            if idx in exclude_idxs:
                continue
            results.append({
                "entity_id": self.idx_to_entity[idx],
                "score": round(float(scores[idx]), 4),
            })
            if len(results) >= top_k:
                break

        return results

    def predict_heads(
        self,
        relation: str,
        tail_id: str,
        top_k: int = 10,
        exclude_known: set[str] | None = None,
    ) -> list[dict]:
        """Predict most plausible head entities for (?, relation, tail).

        Args:
            relation: Relation type.
            tail_id: Tail entity ID.
            top_k: Number of predictions to return.
            exclude_known: Entity IDs to exclude.

        Returns:
            List of {entity_id, score} dicts, sorted by score descending.
        """
        if not self._trained:
            return []
        r_idx = self.relation_to_idx.get(relation)
        t_idx = self.entity_to_idx.get(tail_id)
        if r_idx is None or t_idx is None:
            return []

        r = self.relation_embeddings[r_idx]
        t = self.entity_embeddings[t_idx]

        # Score all head candidates: -||h_i + r - t||
        diffs = self.entity_embeddings + r - t
        scores = -np.linalg.norm(diffs, axis=1)

        exclude_idxs = set()
        exclude_idxs.add(t_idx)
        if exclude_known:
            for eid in exclude_known:
                idx = self.entity_to_idx.get(eid)
                if idx is not None:
                    exclude_idxs.add(idx)

        ranked = np.argsort(scores)[::-1]
        results = []
        for idx in ranked:
            if idx in exclude_idxs:
                continue
            results.append({
                "entity_id": self.idx_to_entity[idx],
                "score": round(float(scores[idx]), 4),
            })
            if len(results) >= top_k:
                break

        return results
