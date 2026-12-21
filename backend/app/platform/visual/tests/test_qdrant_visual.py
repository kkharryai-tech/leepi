"""Tests for QdrantVisualStore — multi-vector schema with native MaxSim."""

import pytest
from unittest.mock import MagicMock, patch, call

from app.platform.visual.qdrant_visual import QdrantVisualStore, VISUAL_VECTOR_DIM


class TestQdrantVisualStore:
    """Tests for Qdrant visual collection management."""

    def setup_method(self):
        self.store = QdrantVisualStore(collection_name="test_visual")
        self.store._client = None

    def test_ensure_collection_creates_if_not_exists(self):
        """ensure_collection creates collection when it doesn't exist."""
        mock_client = MagicMock()
        mock_collections = MagicMock()
        mock_collections.collections = []
        mock_client.get_collections.return_value = mock_collections
        self.store._client = mock_client

        self.store.ensure_collection()

        mock_client.create_collection.assert_called_once()
        assert mock_client.create_payload_index.call_count == 3  # org_id, document_id, page_number

    def test_ensure_collection_creates_multivector_schema(self):
        """ensure_collection creates collection with MultiVectorConfig(MAX_SIM)."""
        from qdrant_client.models import MultiVectorComparator

        mock_client = MagicMock()
        mock_collections = MagicMock()
        mock_collections.collections = []
        mock_client.get_collections.return_value = mock_collections
        self.store._client = mock_client

        self.store.ensure_collection()

        mock_client.create_collection.assert_called_once()
        call_kwargs = mock_client.create_collection.call_args.kwargs
        vectors_config = call_kwargs["vectors_config"]

        # Must be a named vector config with "colpali" key
        assert "colpali" in vectors_config, "Expected named vector config with 'colpali' key"
        colpali_config = vectors_config["colpali"]

        # Must have multi-vector config with MAX_SIM comparator
        assert colpali_config.size == VISUAL_VECTOR_DIM
        assert colpali_config.multivector_config is not None, "Expected MultiVectorConfig"
        assert colpali_config.multivector_config.comparator == MultiVectorComparator.MAX_SIM

    def test_ensure_collection_idempotent(self):
        """ensure_collection is a no-op when collection already exists."""
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.name = "test_visual"
        mock_collections = MagicMock()
        mock_collections.collections = [mock_collection]
        mock_client.get_collections.return_value = mock_collections
        self.store._client = mock_client

        self.store.ensure_collection()

        mock_client.create_collection.assert_not_called()

    def test_upsert_patches_empty(self):
        """Empty patches list returns 0."""
        result = self.store.upsert_patches(patches=[], document_id="doc-1", org_id="org-1")
        assert result == 0

    def test_upsert_patches_groups_by_page(self):
        """100 patches for 2 pages → 2 multi-vector points (one per page)."""
        mock_client = MagicMock()
        self.store._client = mock_client

        # 60 patches on page 0, 40 patches on page 1
        patches = []
        for i in range(60):
            patches.append({"page_number": 0, "patch_index": i, "vector": [0.1] * 128})
        for i in range(40):
            patches.append({"page_number": 1, "patch_index": i, "vector": [0.2] * 128})

        result = self.store.upsert_patches(
            patches=patches, document_id="doc-1", org_id="org-1"
        )

        # Should create exactly 2 points (1 per page), not 100
        assert result == 2
        mock_client.upsert.assert_called_once()
        call_kwargs = mock_client.upsert.call_args.kwargs
        points = call_kwargs["points"]
        assert len(points) == 2

        # Each point should have a multi-vector (list of lists) under "colpali" key
        for point in points:
            assert "colpali" in point.vector, "Expected named vector with 'colpali' key"
            vectors = point.vector["colpali"]
            assert isinstance(vectors, list)
            assert all(isinstance(v, list) and len(v) == 128 for v in vectors)

        # Page 0 should have 60 vectors, page 1 should have 40 vectors
        page_0_point = next(p for p in points if p.payload["page_number"] == 0)
        page_1_point = next(p for p in points if p.payload["page_number"] == 1)
        assert len(page_0_point.vector["colpali"]) == 60
        assert len(page_1_point.vector["colpali"]) == 40

        # Payload should have org_id, document_id, page_number
        assert page_0_point.payload["org_id"] == "org-1"
        assert page_0_point.payload["document_id"] == "doc-1"
        assert page_0_point.payload["page_number"] == 0

    def test_upsert_patches_single_page(self):
        """Patches from a single page → 1 multi-vector point."""
        mock_client = MagicMock()
        self.store._client = mock_client

        patches = [
            {"page_number": 0, "patch_index": 0, "vector": [0.1] * 128},
            {"page_number": 0, "patch_index": 1, "vector": [0.2] * 128},
        ]
        result = self.store.upsert_patches(
            patches=patches, document_id="doc-1", org_id="org-1"
        )

        assert result == 1  # 1 point (not 2)
        mock_client.upsert.assert_called_once()
        points = mock_client.upsert.call_args.kwargs["points"]
        assert len(points) == 1
        assert len(points[0].vector["colpali"]) == 2  # 2 vectors in the multi-vector

    def test_delete_document(self):
        """delete_document calls client.delete with correct filter."""
        mock_client = MagicMock()
        self.store._client = mock_client

        self.store.delete_document(document_id="doc-1", org_id="org-1")

        mock_client.delete.assert_called_once()
        call_args = mock_client.delete.call_args
        assert call_args.kwargs["collection_name"] == "test_visual"

    def test_search_maxsim_single_query_call(self):
        """MaxSim search makes exactly ONE query_points call (not N per token)."""
        mock_client = MagicMock()

        # Mock a response with 2 page results
        hit_1 = MagicMock(
            payload={"document_id": "doc-A", "page_number": 0, "org_id": "org-1"},
            score=0.85,
        )
        hit_2 = MagicMock(
            payload={"document_id": "doc-A", "page_number": 1, "org_id": "org-1"},
            score=0.72,
        )
        mock_response = MagicMock()
        mock_response.points = [hit_1, hit_2]
        mock_client.query_points.return_value = mock_response
        self.store._client = mock_client

        # 5 query token vectors — should still be ONE call (not 5)
        query_vectors = [[0.1] * 128 for _ in range(5)]
        results = self.store.search_maxsim(
            query_vectors=query_vectors,
            org_id="org-1",
            top_k=10,
        )

        # Exactly ONE query_points call
        assert mock_client.query_points.call_count == 1

        # Verify the multi-vector query was passed correctly
        call_kwargs = mock_client.query_points.call_args.kwargs
        assert call_kwargs["collection_name"] == "test_visual"
        assert call_kwargs["using"] == "colpali"

    def test_search_maxsim_aggregates_pages_to_documents(self):
        """3 pages from 2 documents → 2 document results with max page score."""
        mock_client = MagicMock()

        # doc-A has 2 pages (scores 0.85, 0.72), doc-B has 1 page (score 0.90)
        hit_b = MagicMock(
            payload={"document_id": "doc-B", "page_number": 0, "org_id": "org-1"},
            score=0.90,
        )
        hit_a_p0 = MagicMock(
            payload={"document_id": "doc-A", "page_number": 0, "org_id": "org-1"},
            score=0.85,
        )
        hit_a_p1 = MagicMock(
            payload={"document_id": "doc-A", "page_number": 1, "org_id": "org-1"},
            score=0.72,
        )
        mock_response = MagicMock()
        mock_response.points = [hit_b, hit_a_p0, hit_a_p1]
        mock_client.query_points.return_value = mock_response
        self.store._client = mock_client

        results = self.store.search_maxsim(
            query_vectors=[[0.1] * 128],
            org_id="org-1",
            top_k=10,
        )

        # 2 documents, not 3 pages
        assert len(results) == 2

        # doc-B first (score 0.90 > doc-A's max 0.85)
        assert results[0]["document_id"] == "doc-B"
        assert abs(results[0]["score"] - 0.90) < 0.01

        # doc-A second (max page score = 0.85, not average)
        assert results[1]["document_id"] == "doc-A"
        assert abs(results[1]["score"] - 0.85) < 0.01

        # Page numbers collected for each document
        assert 0 in results[0]["page_numbers"]
        assert set(results[1]["page_numbers"]) == {0, 1}

    def test_search_maxsim_empty_results(self):
        """Empty results from Qdrant returns empty list."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response
        self.store._client = mock_client

        results = self.store.search_maxsim(
            query_vectors=[[0.1] * 128],
            org_id="org-1",
            top_k=10,
        )
        assert results == []

    def test_search_maxsim_respects_document_ids_filter(self):
        """document_ids filter is passed to query_filter."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.points = []
        mock_client.query_points.return_value = mock_response
        self.store._client = mock_client

        self.store.search_maxsim(
            query_vectors=[[0.1] * 128],
            org_id="org-1",
            top_k=10,
            document_ids=["doc-1", "doc-2"],
        )

        call_kwargs = mock_client.query_points.call_args.kwargs
        query_filter = call_kwargs["query_filter"]
        # Filter should have 2 conditions: org_id + document_id
        assert len(query_filter.must) == 2

    def test_visual_vector_dim(self):
        """Visual vector dimension is 128."""
        assert VISUAL_VECTOR_DIM == 128

    def test_recreate_collection_deletes_then_creates(self):
        """recreate_collection deletes existing, then creates with multi-vector schema."""
        from qdrant_client.models import MultiVectorComparator

        mock_client = MagicMock()
        # ensure_collection needs get_collections to show empty (so it creates)
        mock_collections = MagicMock()
        mock_collections.collections = []
        mock_client.get_collections.return_value = mock_collections
        self.store._client = mock_client

        self.store.recreate_collection()

        # delete_collection called first
        mock_client.delete_collection.assert_called_once_with("test_visual")
        # then create_collection with multi-vector schema
        mock_client.create_collection.assert_called_once()
        call_kwargs = mock_client.create_collection.call_args.kwargs
        colpali_config = call_kwargs["vectors_config"]["colpali"]
        assert colpali_config.multivector_config.comparator == MultiVectorComparator.MAX_SIM

    def test_recreate_collection_succeeds_when_collection_missing(self):
        """recreate_collection still creates even if delete_collection raises."""
        mock_client = MagicMock()
        mock_client.delete_collection.side_effect = Exception("Collection not found")
        mock_collections = MagicMock()
        mock_collections.collections = []
        mock_client.get_collections.return_value = mock_collections
        self.store._client = mock_client

        self.store.recreate_collection()

        # delete raised but create still called
        mock_client.delete_collection.assert_called_once()
        mock_client.create_collection.assert_called_once()
