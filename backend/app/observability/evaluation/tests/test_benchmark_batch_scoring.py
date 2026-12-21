"""Tests for batch RAGAS scoring in _run_benchmark_evaluation.

Validates that RAGAS evaluation is called per-batch (not once for all),
results are stored incrementally, and metrics are updated after each batch.

The batch_size is controlled by BENCHMARK_BATCH_SIZE constant in service.py.
"""

from unittest.mock import AsyncMock, MagicMock, patch, call
from typing import AsyncGenerator
from contextlib import asynccontextmanager

import pytest


# Patch target for get_async_db_context (lazy import at service.py:665)
PATCH_DB_CONTEXT = "app.platform.database.connection.get_async_db_context"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_session_tracking_context_manager():
    """Create a get_async_db_context mock that tracks all sessions."""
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


def make_ground_truth(n: int):
    """Create n ground truth samples."""
    return [
        {
            "question": f"Test question {i}?",
            "ground_truth": f"Ground truth answer {i}",
            "contexts": [f"Reference context {i}"],
        }
        for i in range(n)
    ]


def make_batch_scores(n: int, base_faith=0.8, base_rel=0.9, base_prec=0.7, base_rec=0.6):
    """Create n score dicts for a RAGAS batch."""
    return [
        {
            "faithfulness": base_faith,
            "answer_relevancy": base_rel,
            "context_precision": base_prec,
            "context_recall": base_rec,
        }
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_rag_response():
    """Simulated RAG query response."""
    response = MagicMock()
    response.response = "Test answer"
    response.retrieved_contexts = ["Context 1", "Context 2"]
    citation = MagicMock()
    citation.text = "Citation text"
    response.citations = [citation]
    return response


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBenchmarkBatchScoring:
    """Verify RAGAS scoring happens per-batch, not monolithically."""

    async def _run_benchmark(
        self,
        n_samples: int,
        batch_size: int,
        mock_rag_response,
        score_factory=None,
    ):
        """Run _run_benchmark_evaluation with mocked dependencies.

        Args:
            n_samples: Number of ground truth samples.
            batch_size: Override BENCHMARK_BATCH_SIZE.
            mock_rag_response: Mock RAG response fixture.
            score_factory: Optional callable(batch_size) -> scores list.

        Returns:
            Dict with mock objects for assertions:
            - repo: mock EvaluationRepository
            - eval_session: the eval session (first get_async_db_context call)
            - evaluate_calls: list of args passed to _evaluate_with_ragas
            - all_sessions: list of all sessions created
        """
        mock_ctx_fn, all_sessions = make_session_tracking_context_manager()
        ground_truth = make_ground_truth(n_samples)

        # Track _evaluate_with_ragas calls
        evaluate_calls = []

        async def mock_evaluate_with_ragas(qa_pairs):
            n = len(qa_pairs)
            evaluate_calls.append(qa_pairs)
            if score_factory:
                return score_factory(n)
            return make_batch_scores(n)

        mock_repo = AsyncMock()
        mock_run = MagicMock()
        mock_run.id = "test-run-id"
        mock_repo.get_run = AsyncMock(return_value=mock_run)
        mock_repo.add_result = AsyncMock()
        mock_repo.update_run = AsyncMock()

        mock_loader = MagicMock()
        mock_loader.load_combined = MagicMock(return_value=ground_truth)

        with patch(PATCH_DB_CONTEXT, side_effect=mock_ctx_fn), \
             patch("app.observability.evaluation.service.BENCHMARK_BATCH_SIZE", batch_size), \
             patch("app.observability.evaluation.service.EvaluationRepository") as MockRepo, \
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

            from app.observability.evaluation.service import EvaluationService

            service = EvaluationService(
                session=AsyncMock(),
                organization_id="test-org",
                user_id="test-user",
            )
            service._evaluate_with_ragas = mock_evaluate_with_ragas

            await service._run_benchmark_evaluation(
                run_id="test-run-id",
                dataset_sources=["squad_v2"],
                samples_per_source=n_samples,
            )

        return {
            "repo": mock_repo,
            "eval_session": all_sessions[0],  # first session = eval
            "evaluate_calls": evaluate_calls,
            "all_sessions": all_sessions,
        }

    @pytest.mark.asyncio
    async def test_ragas_called_per_batch_not_once(self, mock_rag_response):
        """With 10 samples and batch_size=3, RAGAS should be called 4 times (3+3+3+1).

        Currently (before implementation), RAGAS is called once with all 10.
        This test will FAIL until batch scoring is implemented.
        """
        result = await self._run_benchmark(
            n_samples=10, batch_size=3, mock_rag_response=mock_rag_response
        )

        # 10 / 3 = 3 full batches + 1 partial = 4 calls
        assert len(result["evaluate_calls"]) == 4, (
            f"Expected 4 RAGAS batch calls (10 samples / batch_size=3), "
            f"got {len(result['evaluate_calls'])}. "
            "RAGAS must be called per-batch, not once for all samples."
        )

        # Verify batch sizes: 3, 3, 3, 1
        batch_sizes = [len(c) for c in result["evaluate_calls"]]
        assert batch_sizes == [3, 3, 3, 1], (
            f"Expected batch sizes [3, 3, 3, 1], got {batch_sizes}"
        )

    @pytest.mark.asyncio
    async def test_intermediate_metrics_updated_after_each_batch(self, mock_rag_response):
        """update_run must be called after each batch with running averages.

        With 10 samples and batch_size=5, expect 2 intermediate updates
        (one per batch) plus 1 final update with status=completed.
        """
        result = await self._run_benchmark(
            n_samples=10, batch_size=5, mock_rag_response=mock_rag_response
        )

        repo = result["repo"]
        # At minimum, update_run should be called >1 time
        # (batch updates + final completed update)
        assert repo.update_run.call_count >= 3, (
            f"Expected at least 3 update_run calls (2 batch updates + 1 final), "
            f"got {repo.update_run.call_count}. "
            "Intermediate metrics must be updated after each batch."
        )

        # The final call should set status="completed"
        final_call = repo.update_run.call_args_list[-1]
        assert final_call.kwargs.get("status") == "completed", (
            f"Last update_run call should set status='completed', "
            f"got kwargs: {final_call.kwargs}"
        )

    @pytest.mark.asyncio
    async def test_results_stored_incrementally(self, mock_rag_response):
        """add_result must be called after each batch, not all at the end.

        With 10 samples and batch_size=5:
        - After batch 1: 5 add_result calls + commit
        - After batch 2: 10 total add_result calls + commit
        """
        result = await self._run_benchmark(
            n_samples=10, batch_size=5, mock_rag_response=mock_rag_response
        )

        repo = result["repo"]
        eval_session = result["eval_session"]

        # Total add_result calls = 10 (all samples scored and stored)
        assert repo.add_result.call_count == 10, (
            f"Expected 10 add_result calls, got {repo.add_result.call_count}"
        )

        # Eval session should be committed after EACH batch (not just once)
        # 2 batches = at least 2 commits (plus possibly 1 final)
        assert eval_session.commit.call_count >= 2, (
            f"Expected at least 2 commits (one per batch), "
            f"got {eval_session.commit.call_count}. "
            "Each batch must be committed to persist results incrementally."
        )

    @pytest.mark.asyncio
    async def test_partial_batch_at_end(self, mock_rag_response):
        """7 samples with batch_size=5: batch 1 = 5, batch 2 = 2.

        Both batches must be scored and stored.
        """
        result = await self._run_benchmark(
            n_samples=7, batch_size=5, mock_rag_response=mock_rag_response
        )

        # 2 RAGAS calls: batch of 5 + batch of 2
        assert len(result["evaluate_calls"]) == 2, (
            f"Expected 2 RAGAS calls (5 + 2), got {len(result['evaluate_calls'])}"
        )

        batch_sizes = [len(c) for c in result["evaluate_calls"]]
        assert batch_sizes == [5, 2], (
            f"Expected batch sizes [5, 2], got {batch_sizes}"
        )

        # All 7 results stored
        assert result["repo"].add_result.call_count == 7
