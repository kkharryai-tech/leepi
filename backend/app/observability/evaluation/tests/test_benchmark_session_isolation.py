"""Tests for benchmark session isolation in _run_benchmark_evaluation.

Validates that each RAG query uses its own database session so the eval
session stays clean for storing results — preventing the 'prepared' state
corruption that occurs when hundreds of RAG queries share one session.

Session flow in _run_benchmark_evaluation (service.py):
  - Line 674: get_async_db_context() → eval session (call #1)
  - Line 734: get_async_db_context() → RAG session (calls #2..N+1)
  - Line 849: eval session.commit() after storing results
"""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from typing import AsyncGenerator
from contextlib import asynccontextmanager

import pytest


# Patch target: lazy import at service.py:665 pulls from source module.
# Patching "app.observability.evaluation.service.get_async_db_context" fails
# because the name is never a module-level attribute — it's bound inside the
# function body via `from ... import ...`.
PATCH_DB_CONTEXT = "app.platform.database.connection.get_async_db_context"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_session_tracking_context_manager():
    """Create a get_async_db_context mock that tracks all sessions created.

    Returns:
        Tuple of (mock_context_manager_fn, all_sessions_list) where:
        - all_sessions[0] = eval session (first call, line 674)
        - all_sessions[1:] = RAG sessions (subsequent calls, line 734)
    """
    all_sessions = []

    @asynccontextmanager
    async def mock_get_async_db_context() -> AsyncGenerator:
        session = AsyncMock()
        session.commit = AsyncMock()
        session.rollback = AsyncMock()
        session.flush = AsyncMock()
        all_sessions.append(session)
        yield session

    return mock_get_async_db_context, all_sessions


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_rag_response():
    """Simulated RAG query response."""
    response = MagicMock()
    response.response = "Test answer for the question"
    response.retrieved_contexts = ["Context paragraph 1", "Context paragraph 2"]
    citation = MagicMock()
    citation.text = "Citation text"
    response.citations = [citation]
    return response


@pytest.fixture
def ground_truth_samples():
    """Small set of ground truth samples for testing."""
    return [
        {
            "question": f"Test question {i}?",
            "ground_truth": f"Ground truth answer {i}",
            "contexts": [f"Reference context {i}"],
        }
        for i in range(5)
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBenchmarkSessionIsolation:
    """Verify RAG queries use separate sessions from the eval session."""

    def _run_with_patches(self, mock_ctx_fn, mock_rag_response, ground_truth_samples):
        """Build the nested patch context for _run_benchmark_evaluation.

        Returns an async function that runs the benchmark and a mocks dict.
        """
        mock_repo = AsyncMock()
        mock_run = MagicMock()
        mock_run.id = "test-run-id"
        mock_repo.get_run = AsyncMock(return_value=mock_run)
        mock_repo.add_result = AsyncMock()
        mock_repo.update_run = AsyncMock()

        mock_loader = MagicMock()
        mock_loader.load_combined = MagicMock(return_value=ground_truth_samples)

        mock_scores = [
            {
                "faithfulness": 0.8,
                "answer_relevancy": 0.9,
                "context_precision": 0.7,
                "context_recall": 0.6,
            }
            for _ in ground_truth_samples
        ]

        return mock_repo, mock_loader, mock_scores

    @pytest.mark.asyncio
    async def test_each_rag_query_gets_own_session(
        self, mock_rag_response, ground_truth_samples
    ):
        """get_async_db_context must be called N+1 times: 1 eval + N RAG.

        This proves each RAG query creates a fresh session, preventing
        corruption from RAG's internal commits/flushes accumulating.
        """
        mock_ctx_fn, all_sessions = make_session_tracking_context_manager()
        mock_repo, mock_loader, mock_scores = self._run_with_patches(
            mock_ctx_fn, mock_rag_response, ground_truth_samples
        )

        with patch(PATCH_DB_CONTEXT, side_effect=mock_ctx_fn):
            from app.observability.evaluation.service import EvaluationService

            service = EvaluationService(
                session=AsyncMock(),  # constructor session — unused by this method
                organization_id="test-org",
                user_id="test-user",
            )

            with patch("app.observability.evaluation.service.EvaluationRepository") as MockRepo, \
                 patch("app.business.rag.service.RAGService") as MockRAG, \
                 patch("app.business.search.service.SearchService"), \
                 patch("app.business.search.repository.SearchHistoryRepository"), \
                 patch("app.business.search.repository.SavedSearchRepository"), \
                 patch("app.platform.llm.get_llm_provider", return_value=MagicMock()), \
                 patch("app.platform.cache.get_cache", return_value=MagicMock()), \
                 patch("app.business.search.engines.factory.get_search_engine_factory", return_value=MagicMock()), \
                 patch("app.business.search.reranking.factory.get_reranker_factory", return_value=MagicMock()), \
                 patch("app.business.rag.dependencies.get_semantic_cache", return_value=MagicMock()), \
                 patch("app.platform.events.event_bus", MagicMock()), \
                 patch("app.platform.config.get_settings", return_value=MagicMock(cache_enabled=False, cache_default_ttl=300)), \
                 patch("app.observability.evaluation.dataset_loader.UnifiedDatasetLoader") as MockLoader:

                MockRepo.return_value = mock_repo
                MockLoader.return_value = mock_loader
                MockRAG.return_value.query = AsyncMock(return_value=mock_rag_response)
                service._evaluate_with_ragas = AsyncMock(return_value=mock_scores)

                await service._run_benchmark_evaluation(
                    run_id="test-run-id",
                    dataset_sources=["squad_v2"],
                    samples_per_source=5,
                )

        # 1 eval session (line 674) + N RAG sessions (line 734)
        expected = len(ground_truth_samples) + 1
        assert len(all_sessions) == expected, (
            f"Expected {expected} sessions (1 eval + {len(ground_truth_samples)} RAG), "
            f"got {len(all_sessions)}. "
            "Each RAG query must get its own session to prevent corruption."
        )

    @pytest.mark.asyncio
    async def test_eval_session_not_reused_for_rag_queries(
        self, mock_rag_response, ground_truth_samples
    ):
        """The eval session (call #1) must be a different object from all RAG sessions.

        Reusing the eval session for RAG queries is the root cause of the
        'prepared' state corruption after hundreds of queries.
        """
        mock_ctx_fn, all_sessions = make_session_tracking_context_manager()
        mock_repo, mock_loader, mock_scores = self._run_with_patches(
            mock_ctx_fn, mock_rag_response, ground_truth_samples
        )

        with patch(PATCH_DB_CONTEXT, side_effect=mock_ctx_fn):
            from app.observability.evaluation.service import EvaluationService

            service = EvaluationService(
                session=AsyncMock(),
                organization_id="test-org",
                user_id="test-user",
            )

            with patch("app.observability.evaluation.service.EvaluationRepository") as MockRepo, \
                 patch("app.business.rag.service.RAGService") as MockRAG, \
                 patch("app.business.search.service.SearchService"), \
                 patch("app.business.search.repository.SearchHistoryRepository"), \
                 patch("app.business.search.repository.SavedSearchRepository"), \
                 patch("app.platform.llm.get_llm_provider", return_value=MagicMock()), \
                 patch("app.platform.cache.get_cache", return_value=MagicMock()), \
                 patch("app.business.search.engines.factory.get_search_engine_factory", return_value=MagicMock()), \
                 patch("app.business.search.reranking.factory.get_reranker_factory", return_value=MagicMock()), \
                 patch("app.business.rag.dependencies.get_semantic_cache", return_value=MagicMock()), \
                 patch("app.platform.events.event_bus", MagicMock()), \
                 patch("app.platform.config.get_settings", return_value=MagicMock(cache_enabled=False, cache_default_ttl=300)), \
                 patch("app.observability.evaluation.dataset_loader.UnifiedDatasetLoader") as MockLoader:

                MockRepo.return_value = mock_repo
                MockLoader.return_value = mock_loader
                MockRAG.return_value.query = AsyncMock(return_value=mock_rag_response)
                service._evaluate_with_ragas = AsyncMock(return_value=mock_scores)

                await service._run_benchmark_evaluation(
                    run_id="test-run-id",
                    dataset_sources=["squad_v2"],
                    samples_per_source=5,
                )

        # all_sessions[0] = eval session, all_sessions[1:] = RAG sessions
        eval_session = all_sessions[0]
        rag_sessions = all_sessions[1:]

        assert len(rag_sessions) == len(ground_truth_samples), (
            f"Expected {len(ground_truth_samples)} RAG sessions, got {len(rag_sessions)}"
        )
        for i, rag_session in enumerate(rag_sessions):
            assert rag_session is not eval_session, (
                f"RAG query {i+1} reused the eval session! "
                "This will cause 'prepared' state corruption after many queries."
            )

    @pytest.mark.asyncio
    async def test_results_stored_and_eval_session_committed(
        self, mock_rag_response, ground_truth_samples
    ):
        """Results must be stored via the eval session after all RAG queries.

        The eval session (get_async_db_context call #1, line 674) must still
        be usable for add_result/update_run/commit after N RAG queries ran
        on their own separate sessions.
        """
        mock_ctx_fn, all_sessions = make_session_tracking_context_manager()
        mock_repo, mock_loader, mock_scores = self._run_with_patches(
            mock_ctx_fn, mock_rag_response, ground_truth_samples
        )

        with patch(PATCH_DB_CONTEXT, side_effect=mock_ctx_fn):
            from app.observability.evaluation.service import EvaluationService

            service = EvaluationService(
                session=AsyncMock(),
                organization_id="test-org",
                user_id="test-user",
            )

            with patch("app.observability.evaluation.service.EvaluationRepository") as MockRepo, \
                 patch("app.business.rag.service.RAGService") as MockRAG, \
                 patch("app.business.search.service.SearchService"), \
                 patch("app.business.search.repository.SearchHistoryRepository"), \
                 patch("app.business.search.repository.SavedSearchRepository"), \
                 patch("app.platform.llm.get_llm_provider", return_value=MagicMock()), \
                 patch("app.platform.cache.get_cache", return_value=MagicMock()), \
                 patch("app.business.search.engines.factory.get_search_engine_factory", return_value=MagicMock()), \
                 patch("app.business.search.reranking.factory.get_reranker_factory", return_value=MagicMock()), \
                 patch("app.business.rag.dependencies.get_semantic_cache", return_value=MagicMock()), \
                 patch("app.platform.events.event_bus", MagicMock()), \
                 patch("app.platform.config.get_settings", return_value=MagicMock(cache_enabled=False, cache_default_ttl=300)), \
                 patch("app.observability.evaluation.dataset_loader.UnifiedDatasetLoader") as MockLoader:

                MockRepo.return_value = mock_repo
                MockLoader.return_value = mock_loader
                MockRAG.return_value.query = AsyncMock(return_value=mock_rag_response)
                service._evaluate_with_ragas = AsyncMock(return_value=mock_scores)

                await service._run_benchmark_evaluation(
                    run_id="test-run-id",
                    dataset_sources=["squad_v2"],
                    samples_per_source=5,
                )

        # add_result called once per sample (line 806)
        assert mock_repo.add_result.call_count == len(ground_truth_samples), (
            f"Expected {len(ground_truth_samples)} results stored, "
            f"got {mock_repo.add_result.call_count}"
        )

        # update_run called once with status="completed" (line 840)
        mock_repo.update_run.assert_called()
        update_call = mock_repo.update_run.call_args
        assert update_call.kwargs.get("status") == "completed", (
            f"Run should be updated to 'completed', got: {update_call.kwargs}"
        )

        # Eval session (first one created) must have been committed (line 849)
        eval_session = all_sessions[0]
        eval_session.commit.assert_called()
