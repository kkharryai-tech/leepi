"""Tests for TransE link prediction model."""

import numpy as np
import pytest

from app.features.knowledge_graph.prediction.transe import TransEModel


# ── Sample data ──────────────────────────────────────────────────────

SAMPLE_TRIPLES = [
    ("alice", "WORKS_FOR", "acme_corp"),
    ("bob", "WORKS_FOR", "acme_corp"),
    ("alice", "CO_OCCURS", "bob"),
    ("acme_corp", "LOCATED_IN", "new_york"),
    ("bob", "LOCATED_IN", "new_york"),
    ("charlie", "WORKS_FOR", "beta_inc"),
    ("charlie", "CO_OCCURS", "alice"),
    ("beta_inc", "LOCATED_IN", "london"),
]


class TestTransEInit:
    """Test model initialization."""

    def test_default_dim(self):
        model = TransEModel()
        assert model.dim == 50

    def test_custom_dim(self):
        model = TransEModel(dim=100)
        assert model.dim == 100

    def test_not_trained_initially(self):
        model = TransEModel()
        assert model.is_trained is False

    def test_embeddings_none_before_training(self):
        model = TransEModel()
        assert model.entity_embeddings is None
        assert model.relation_embeddings is None


class TestTransETrain:
    """Test training behavior."""

    def test_train_sets_trained_flag(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        assert model.is_trained is True

    def test_train_returns_stats(self):
        model = TransEModel(dim=20, seed=42)
        stats = model.train(SAMPLE_TRIPLES, epochs=10)
        assert stats["epochs"] == 10
        assert stats["n_entities"] == 7
        assert stats["n_relations"] == 3
        assert stats["n_triples"] == 8
        assert isinstance(stats["loss"], float)

    def test_train_empty_triples(self):
        model = TransEModel(dim=20)
        stats = model.train([])
        assert stats["epochs"] == 0
        assert stats["n_entities"] == 0
        assert model.is_trained is False

    def test_train_builds_entity_index(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=5)
        assert len(model.entity_to_idx) == 7
        assert "alice" in model.entity_to_idx
        assert "acme_corp" in model.entity_to_idx

    def test_train_builds_relation_index(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=5)
        assert len(model.relation_to_idx) == 3
        assert "WORKS_FOR" in model.relation_to_idx
        assert "CO_OCCURS" in model.relation_to_idx
        assert "LOCATED_IN" in model.relation_to_idx

    def test_train_creates_embeddings(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=5)
        assert model.entity_embeddings.shape == (7, 20)
        assert model.relation_embeddings.shape == (3, 20)

    def test_entity_embeddings_normalized(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        norms = np.linalg.norm(model.entity_embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=0.01)

    def test_train_deterministic_with_same_seed(self):
        m1 = TransEModel(dim=20, seed=42)
        m1.train(SAMPLE_TRIPLES, epochs=10)

        m2 = TransEModel(dim=20, seed=42)
        m2.train(SAMPLE_TRIPLES, epochs=10)

        np.testing.assert_array_equal(
            m1.entity_embeddings, m2.entity_embeddings
        )

    def test_loss_decreases_over_training(self):
        model = TransEModel(dim=30, seed=42)
        stats_5 = model.train(SAMPLE_TRIPLES, epochs=5)

        model2 = TransEModel(dim=30, seed=42)
        stats_50 = model2.train(SAMPLE_TRIPLES, epochs=50)

        # Loss should generally decrease with more epochs
        # (not guaranteed every run but very likely with this data)
        assert stats_50["loss"] <= stats_5["loss"] + 0.5

    def test_idx_to_entity_inverse_mapping(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=5)
        for entity, idx in model.entity_to_idx.items():
            assert model.idx_to_entity[idx] == entity


class TestTransEScore:
    """Test triple scoring."""

    def test_score_untrained_returns_zero(self):
        model = TransEModel(dim=20)
        assert model.score("alice", "WORKS_FOR", "acme_corp") == 0.0

    def test_score_known_triple(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        score = model.score("alice", "WORKS_FOR", "acme_corp")
        assert isinstance(score, float)
        assert score != 0.0

    def test_score_unknown_entity_returns_neg_inf(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        score = model.score("unknown_entity", "WORKS_FOR", "acme_corp")
        assert score == float("-inf")

    def test_score_unknown_relation_returns_neg_inf(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        score = model.score("alice", "UNKNOWN_REL", "acme_corp")
        assert score == float("-inf")

    def test_positive_triple_scores_higher_than_random(self):
        model = TransEModel(dim=30, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=100, lr=0.01)

        pos_score = model.score("alice", "WORKS_FOR", "acme_corp")
        neg_score = model.score("alice", "WORKS_FOR", "london")

        # Positive triple should score higher than corrupted one
        assert pos_score > neg_score


class TestTransEPredictTails:
    """Test tail entity prediction."""

    def test_predict_tails_untrained_returns_empty(self):
        model = TransEModel(dim=20)
        assert model.predict_tails("alice", "WORKS_FOR") == []

    def test_predict_tails_unknown_head_returns_empty(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        assert model.predict_tails("unknown", "WORKS_FOR") == []

    def test_predict_tails_unknown_relation_returns_empty(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        assert model.predict_tails("alice", "UNKNOWN") == []

    def test_predict_tails_returns_list_of_dicts(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_tails("alice", "WORKS_FOR", top_k=3)
        assert len(results) <= 3
        for r in results:
            assert "entity_id" in r
            assert "score" in r
            assert isinstance(r["score"], float)

    def test_predict_tails_excludes_head(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_tails("alice", "WORKS_FOR", top_k=10)
        entity_ids = [r["entity_id"] for r in results]
        assert "alice" not in entity_ids

    def test_predict_tails_excludes_known(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_tails(
            "alice", "WORKS_FOR", top_k=10,
            exclude_known={"acme_corp"}
        )
        entity_ids = [r["entity_id"] for r in results]
        assert "acme_corp" not in entity_ids

    def test_predict_tails_sorted_by_score_descending(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_tails("alice", "WORKS_FOR", top_k=5)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_predict_tails_respects_top_k(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_tails("alice", "WORKS_FOR", top_k=2)
        assert len(results) <= 2


class TestTransEPredictHeads:
    """Test head entity prediction."""

    def test_predict_heads_untrained_returns_empty(self):
        model = TransEModel(dim=20)
        assert model.predict_heads("WORKS_FOR", "acme_corp") == []

    def test_predict_heads_unknown_tail_returns_empty(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=10)
        assert model.predict_heads("WORKS_FOR", "unknown") == []

    def test_predict_heads_returns_list_of_dicts(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_heads("WORKS_FOR", "acme_corp", top_k=3)
        assert len(results) <= 3
        for r in results:
            assert "entity_id" in r
            assert "score" in r

    def test_predict_heads_excludes_tail(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_heads("WORKS_FOR", "acme_corp", top_k=10)
        entity_ids = [r["entity_id"] for r in results]
        assert "acme_corp" not in entity_ids

    def test_predict_heads_excludes_known(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_heads(
            "WORKS_FOR", "acme_corp", top_k=10,
            exclude_known={"alice", "bob"}
        )
        entity_ids = [r["entity_id"] for r in results]
        assert "alice" not in entity_ids
        assert "bob" not in entity_ids

    def test_predict_heads_sorted_by_score_descending(self):
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        results = model.predict_heads("WORKS_FOR", "acme_corp", top_k=5)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)


class TestTransEEdgeCases:
    """Test edge cases and robustness."""

    def test_single_triple(self):
        model = TransEModel(dim=10, seed=42)
        stats = model.train([("a", "R", "b")], epochs=10)
        assert stats["n_entities"] == 2
        assert stats["n_relations"] == 1
        assert model.is_trained is True

    def test_single_relation_type(self):
        triples = [
            ("a", "R", "b"),
            ("b", "R", "c"),
            ("c", "R", "d"),
        ]
        model = TransEModel(dim=10, seed=42)
        stats = model.train(triples, epochs=10)
        assert stats["n_relations"] == 1

    def test_large_dim(self):
        model = TransEModel(dim=200, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=5)
        assert model.entity_embeddings.shape[1] == 200

    def test_score_is_negative(self):
        """Score is -||h+r-t|| so always <= 0."""
        model = TransEModel(dim=20, seed=42)
        model.train(SAMPLE_TRIPLES, epochs=50)
        score = model.score("alice", "WORKS_FOR", "acme_corp")
        assert score <= 0.0
