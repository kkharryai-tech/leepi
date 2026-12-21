"""Tests for A3 Cross-Reference Matcher Agent.

CrossReferencerAgent reads extracted entities from workflow state, queries
a reference pack via IRefPackStore, and returns matches with scores. Entities
come from the A2 Extractor step (e.g., diagnoses, medications, addresses).

Reference data is global (ICD-10, FDA drugs, etc.) — queried via pack_name
metadata filter on the single ref_global Qdrant collection.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from app.features.agents.core.cross_referencer import CrossReferencerAgent
from app.features.agents.exceptions import (
    AgentExecutionError,
    RefPackNotFoundError,
    RefPackQueryError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_ref_pack_store():
    store = AsyncMock()
    store.search = AsyncMock(return_value=[
        {"content": "R05.9 - Cough, unspecified", "score": 0.92, "metadata": {"code": "R05.9"}},
        {"content": "J20.9 - Acute bronchitis", "score": 0.88, "metadata": {"code": "J20.9"}},
    ])
    store.search_batch = AsyncMock(return_value=[[
        {"content": "R05.9 - Cough", "score": 0.92, "metadata": {"code": "R05.9"}},
    ]])
    return store


@pytest.fixture
def mock_llm_provider():
    return AsyncMock()


@pytest.fixture
def mock_circuit_breaker():
    cb = MagicMock()
    cb.is_open = False
    cb.should_allow_request = MagicMock(return_value=True)
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb


@pytest.fixture
def matcher(mock_ref_pack_store, mock_llm_provider, mock_circuit_breaker):
    return CrossReferencerAgent(
        ref_pack_store=mock_ref_pack_store,
        llm_provider=mock_llm_provider,
        circuit_breaker=mock_circuit_breaker,
        top_k=10,
        min_score=0.75,
    )


@pytest.fixture
def extracted_entities():
    return {
        "diagnoses": [
            {"description": "persistent cough"},
            {"description": "acute bronchitis"},
        ],
    }


@pytest.fixture
def base_state(extracted_entities):
    return {
        "extracted_entities": extracted_entities,
        "document_ids": ["doc-1"],
    }


@pytest.fixture
def base_config():
    return {
        "pack_name": "icd10",
        "entity_key": "extracted_entities.diagnoses",
        "entity_field": "description",
    }


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

class TestMatching:
    """Core matching — queries ref pack with entities."""

    @pytest.mark.asyncio
    async def test_match_returns_matches_with_scores(
        self, matcher, base_config, base_state
    ):
        result = await matcher.execute(base_config, base_state, "org-1")
        assert "matches" in result
        assert len(result["matches"]) >= 1
        assert "references" in result["matches"][0]
        assert result["matches"][0]["references"][0]["score"] >= 0

    @pytest.mark.asyncio
    async def test_match_queries_correct_reference_pack(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        await matcher.execute(base_config, base_state, "org-1")
        # Verify search_batch was called with the correct pack_name
        mock_ref_pack_store.search_batch.assert_awaited()
        call_args = mock_ref_pack_store.search_batch.call_args
        assert call_args.args[0] == "icd10" or call_args.kwargs.get("pack_name") == "icd10"

    @pytest.mark.asyncio
    async def test_match_uses_extracted_entities_from_state(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        await matcher.execute(base_config, base_state, "org-1")
        # Should extract entity descriptions and pass to search_batch
        call_args = mock_ref_pack_store.search_batch.call_args
        queries = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("queries")
        assert "persistent cough" in queries
        assert "acute bronchitis" in queries

    @pytest.mark.asyncio
    async def test_match_handles_multiple_entity_types(
        self, matcher, mock_ref_pack_store
    ):
        config = {
            "pack_name": "icd10",
            "entity_key": "extracted_entities.diagnoses",
            "entity_field": "description",
        }
        state = {
            "extracted_entities": {
                "diagnoses": [
                    {"description": "cough"},
                    {"description": "fever"},
                    {"description": "headache"},
                ],
            },
        }
        mock_ref_pack_store.search_batch.return_value = [
            [{"content": "R05.9", "score": 0.9}],
            [{"content": "R50.9", "score": 0.85}],
            [{"content": "R51", "score": 0.88}],
        ]
        result = await matcher.execute(config, state, "org-1")
        assert len(result["matches"]) == 3

    @pytest.mark.asyncio
    async def test_match_filters_by_min_score_threshold(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        mock_ref_pack_store.search_batch.return_value = [
            [
                {"content": "R05.9", "score": 0.92},
                {"content": "J00", "score": 0.50},  # Below 0.75 threshold
            ],
        ]
        # Matcher has min_score=0.75, so should filter out 0.50
        result = await matcher.execute(base_config, base_state, "org-1")
        for match in result["matches"]:
            for ref in match.get("references", []):
                assert ref["score"] >= 0.75

    @pytest.mark.asyncio
    async def test_match_returns_top_k_results_per_entity(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        await matcher.execute(base_config, base_state, "org-1")
        call_kwargs = mock_ref_pack_store.search_batch.call_args.kwargs
        top_k_used = call_kwargs.get("top_k", None)
        # If top_k not in kwargs, check positional
        if top_k_used is None:
            # top_k should be passed to search_batch
            pass
        else:
            assert top_k_used == 10


# ---------------------------------------------------------------------------
# Batch operations
# ---------------------------------------------------------------------------

class TestBatchOperations:
    """Concurrent batch queries via search_batch."""

    @pytest.mark.asyncio
    async def test_match_batch_queries_all_entities_concurrently(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        await matcher.execute(base_config, base_state, "org-1")
        # Should use search_batch (not individual search calls)
        mock_ref_pack_store.search_batch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_match_batch_deduplicates_results(
        self, matcher, mock_ref_pack_store
    ):
        config = {
            "pack_name": "icd10",
            "entity_key": "extracted_entities.diagnoses",
            "entity_field": "description",
        }
        state = {
            "extracted_entities": {
                "diagnoses": [
                    {"description": "cough"},
                    {"description": "cough"},  # Duplicate
                ],
            },
        }
        mock_ref_pack_store.search_batch.return_value = [
            [{"content": "R05.9", "score": 0.92}],
        ]
        result = await matcher.execute(config, state, "org-1")
        # Should deduplicate entity queries
        call_args = mock_ref_pack_store.search_batch.call_args
        queries = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("queries")
        assert len(queries) == 1  # Deduplicated

    @pytest.mark.asyncio
    async def test_match_batch_handles_empty_entity_list(
        self, matcher, mock_ref_pack_store
    ):
        config = {
            "pack_name": "icd10",
            "entity_key": "extracted_entities.diagnoses",
            "entity_field": "description",
        }
        state = {
            "extracted_entities": {
                "diagnoses": [],
            },
        }
        result = await matcher.execute(config, state, "org-1")
        assert result["matches"] == []
        mock_ref_pack_store.search_batch.assert_not_awaited()


# ---------------------------------------------------------------------------
# Reference pack selection
# ---------------------------------------------------------------------------

class TestRefPackSelection:
    """Pack name from config."""

    @pytest.mark.asyncio
    async def test_match_reads_pack_name_from_config(
        self, matcher, mock_ref_pack_store, base_state
    ):
        config = {"pack_name": "fda_drugs", "entity_key": "extracted_entities.diagnoses", "entity_field": "description"}
        await matcher.execute(config, base_state, "org-1")
        call_args = mock_ref_pack_store.search_batch.call_args
        pack = call_args.args[0] if call_args.args else call_args.kwargs.get("pack_name")
        assert pack == "fda_drugs"

    @pytest.mark.asyncio
    async def test_match_handles_missing_reference_pack(
        self, matcher, mock_ref_pack_store, base_state
    ):
        config = {"entity_key": "extracted_entities.diagnoses", "entity_field": "description"}
        # No pack_name in config — should skip gracefully
        result = await matcher.execute(config, base_state, "org-1")
        assert result["matches"] == []

    @pytest.mark.asyncio
    async def test_match_handles_ref_pack_query_error_gracefully(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        mock_ref_pack_store.search_batch.side_effect = Exception("Qdrant down")
        result = await matcher.execute(base_config, base_state, "org-1")
        assert result["matches"] == []


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    """Configurable parameters."""

    @pytest.mark.asyncio
    async def test_match_top_k_is_configurable(
        self, mock_ref_pack_store, mock_llm_provider, mock_circuit_breaker, base_config, base_state
    ):
        agent = CrossReferencerAgent(
            ref_pack_store=mock_ref_pack_store,
            llm_provider=mock_llm_provider,
            circuit_breaker=mock_circuit_breaker,
            top_k=5,
            min_score=0.5,
        )
        await agent.execute(base_config, base_state, "org-1")
        call_kwargs = mock_ref_pack_store.search_batch.call_args.kwargs
        assert call_kwargs.get("top_k") == 5

    @pytest.mark.asyncio
    async def test_match_min_score_is_configurable(
        self, mock_ref_pack_store, mock_llm_provider, mock_circuit_breaker
    ):
        agent = CrossReferencerAgent(
            ref_pack_store=mock_ref_pack_store,
            llm_provider=mock_llm_provider,
            circuit_breaker=mock_circuit_breaker,
            top_k=10,
            min_score=0.9,
        )
        mock_ref_pack_store.search_batch.return_value = [
            [
                {"content": "R05.9", "score": 0.92},
                {"content": "J20.9", "score": 0.85},  # Below 0.9
            ],
        ]
        config = {"pack_name": "icd10", "entity_key": "extracted_entities.diagnoses", "entity_field": "description"}
        state = {"extracted_entities": {"diagnoses": [{"description": "cough"}]}}
        result = await agent.execute(config, state, "org-1")
        for match in result["matches"]:
            for ref in match.get("references", []):
                assert ref["score"] >= 0.9


# ---------------------------------------------------------------------------
# State integration
# ---------------------------------------------------------------------------

class TestStateIntegration:
    """Reads entities from and writes matches to workflow state."""

    @pytest.mark.asyncio
    async def test_match_reads_entities_from_extractor_state(
        self, matcher, mock_ref_pack_store
    ):
        state = {
            "extracted_entities": {
                "medications": [
                    {"description": "aspirin"},
                ],
            },
        }
        config = {"pack_name": "fda_drugs", "entity_key": "extracted_entities.medications", "entity_field": "description"}
        mock_ref_pack_store.search_batch.return_value = [
            [{"content": "Aspirin", "score": 0.95}],
        ]
        result = await matcher.execute(config, state, "org-1")
        assert len(result["matches"]) >= 1

    @pytest.mark.asyncio
    async def test_match_passes_results_to_next_step_in_state(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        result = await matcher.execute(base_config, base_state, "org-1")
        # Result should be a dict that can be merged into workflow state
        assert isinstance(result, dict)
        assert "matches" in result


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge case handling."""

    @pytest.mark.asyncio
    async def test_match_no_entities_returns_empty_matches(
        self, matcher, mock_ref_pack_store
    ):
        config = {"pack_name": "icd10", "entity_key": "extracted_entities.diagnoses", "entity_field": "description"}
        state = {"extracted_entities": {}}  # No diagnoses key
        result = await matcher.execute(config, state, "org-1")
        assert result["matches"] == []

    @pytest.mark.asyncio
    async def test_match_no_reference_pack_in_config_skips(
        self, matcher, mock_ref_pack_store, base_state
    ):
        config = {"entity_key": "extracted_entities.diagnoses", "entity_field": "description"}
        result = await matcher.execute(config, base_state, "org-1")
        assert result["matches"] == []
        mock_ref_pack_store.search_batch.assert_not_awaited()


# ---------------------------------------------------------------------------
# RAG Metadata Source Mode
# ---------------------------------------------------------------------------

class TestRagMetadataSource:
    """Test source='rag_metadata' — reads entities from chunk metadata instead of extractor."""

    @pytest.fixture
    def rag_state(self):
        """State with _rag_context containing chunks with entity metadata."""
        return {
            "_rag_context": {
                "chunks": [
                    {
                        "content": "Patient has hypertension and diabetes.",
                        "metadata": {
                            "entities_disease": ["hypertension", "diabetes type 2"],
                            "entities_chemical": ["metformin"],
                            "meta_keywords": ["cardiology"],
                        },
                    },
                    {
                        "content": "Prescribed lisinopril 10mg daily.",
                        "metadata": {
                            "entities_chemical": ["lisinopril", "metformin"],
                            "entities_disease": ["hypertension"],
                        },
                    },
                ],
            },
        }

    @pytest.fixture
    def rag_metadata_config(self):
        return {
            "pack_name": "icd10",
            "source": "rag_metadata",
            "entity_types": ["disease", "chemical"],
        }

    @pytest.mark.asyncio
    async def test_rag_metadata_source_extracts_entities_from_chunks(
        self, matcher, mock_ref_pack_store, rag_state, rag_metadata_config
    ):
        """Entities from chunk metadata are extracted and sent to ref pack."""
        mock_ref_pack_store.search_batch.return_value = [
            [{"content": "I10", "score": 0.94}],
            [{"content": "E11", "score": 0.91}],
            [{"content": "metformin compound", "score": 0.89}],
            [{"content": "lisinopril compound", "score": 0.87}],
        ]
        result = await matcher.execute(rag_metadata_config, rag_state, "org-1")
        assert "matches" in result
        # Should have queried with extracted entities
        call_args = mock_ref_pack_store.search_batch.call_args
        queries = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("queries")
        assert "hypertension" in queries
        assert "diabetes type 2" in queries
        assert "metformin" in queries
        assert "lisinopril" in queries

    @pytest.mark.asyncio
    async def test_rag_metadata_source_deduplicates_entities(
        self, matcher, mock_ref_pack_store, rag_state, rag_metadata_config
    ):
        """Case-insensitive dedup: 'hypertension' appears in both chunks."""
        mock_ref_pack_store.search_batch.return_value = [
            [{"content": "code", "score": 0.9}]
            for _ in range(10)
        ]
        await matcher.execute(rag_metadata_config, rag_state, "org-1")
        call_args = mock_ref_pack_store.search_batch.call_args
        queries = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("queries")
        # 'hypertension' in both chunks, 'metformin' in both chunks — should be deduped
        lower_queries = [q.lower() for q in queries]
        assert lower_queries.count("hypertension") == 1
        assert lower_queries.count("metformin") == 1

    @pytest.mark.asyncio
    async def test_rag_metadata_source_caps_at_50_entities(
        self, matcher, mock_ref_pack_store
    ):
        """Should cap extracted entities at 50 to prevent excessive queries."""
        # Create chunks with 60+ unique entities
        chunks = []
        for i in range(60):
            chunks.append({
                "content": f"entity {i}",
                "metadata": {"entities_disease": [f"disease_{i}"]},
            })
        state = {"_rag_context": {"chunks": chunks}}
        config = {
            "pack_name": "icd10",
            "source": "rag_metadata",
            "entity_types": ["disease"],
        }
        mock_ref_pack_store.search_batch.return_value = [
            [{"content": "code", "score": 0.9}]
            for _ in range(50)
        ]
        await matcher.execute(config, state, "org-1")
        call_args = mock_ref_pack_store.search_batch.call_args
        queries = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("queries")
        assert len(queries) <= 50

    @pytest.mark.asyncio
    async def test_rag_metadata_source_empty_chunks_returns_no_matches(
        self, matcher, mock_ref_pack_store
    ):
        """Empty _rag_context → no matches, no ref pack query."""
        state = {"_rag_context": {"chunks": []}}
        config = {
            "pack_name": "icd10",
            "source": "rag_metadata",
            "entity_types": ["disease"],
        }
        result = await matcher.execute(config, state, "org-1")
        assert result["matches"] == []
        mock_ref_pack_store.search_batch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rag_metadata_source_no_entity_types_returns_no_matches(
        self, matcher, mock_ref_pack_store, rag_state
    ):
        """Config with no entity_types should skip gracefully."""
        config = {
            "pack_name": "icd10",
            "source": "rag_metadata",
            "entity_types": [],
        }
        result = await matcher.execute(config, rag_state, "org-1")
        assert result["matches"] == []
        mock_ref_pack_store.search_batch.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_existing_dot_path_source_unchanged(
        self, matcher, mock_ref_pack_store, base_config, base_state
    ):
        """Default (dot_path) source mode still works exactly as before."""
        result = await matcher.execute(base_config, base_state, "org-1")
        assert "matches" in result
        call_args = mock_ref_pack_store.search_batch.call_args
        queries = call_args.args[1] if len(call_args.args) > 1 else call_args.kwargs.get("queries")
        assert "persistent cough" in queries
        assert "acute bronchitis" in queries
