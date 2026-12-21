"""
TDD tests for Celery enrichment tasks.

Two tasks:
1. classify_document_task — FastFit classification (Mar 11, replaced SetFit)
2. enrich_document_task — Full enrichment pipeline: NER + YAKE Hybrid + PG + Qdrant + KG (new)

Both run on Celery worker (prefork pool, 4 children).
Tests mock all external deps — no real models, DB, or Qdrant needed.
DB writes use asyncpg direct connection (not SQLAlchemy async engine).
"""

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call
from uuid import uuid4


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def doc_id():
    return str(uuid4())


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def sample_text():
    return "Patient diagnosed with type 2 diabetes. Treatment plan includes metformin."


@pytest.fixture
def mock_settings():
    """Settings with classification enabled."""
    s = MagicMock()
    s.ENABLE_AUTO_CLASSIFICATION = True
    s.ENABLE_FASTFIT_CLASSIFICATION = True
    s.FASTFIT_CONFIDENCE_THRESHOLD = 0.7
    s.FASTFIT_MAX_CHARS = 2000
    s.database_url = "postgresql://user:pass@localhost:5432/testdb"
    return s


@pytest.fixture
def mock_settings_disabled():
    """Settings with classification disabled."""
    s = MagicMock()
    s.ENABLE_AUTO_CLASSIFICATION = False
    s.ENABLE_FASTFIT_CLASSIFICATION = False
    return s


@pytest.fixture
def mock_classifier():
    """Mock FastFit classifier with configurable results."""
    classifier = MagicMock()
    return classifier


@pytest.fixture
def mock_fastfit_module(mock_classifier):
    """Mock module returned by _load_module_direct for fastfit_classifier."""
    mod = MagicMock()
    mod.get_fastfit_classifier.return_value = mock_classifier
    return mod


@pytest.fixture
def mock_asyncpg_conn():
    """Mock asyncpg connection."""
    conn = AsyncMock()
    conn.execute = AsyncMock()
    conn.close = AsyncMock()
    return conn


# ---------------------------------------------------------------------------
# TestClassifyDocumentTask — Celery task wiring
# ---------------------------------------------------------------------------
class TestClassifyDocumentTask:
    """Tests for classify_document_task Celery task."""

    def test_task_is_registered_with_correct_name(self):
        """Task is registered as 'enrichment.classify_document' in Celery."""
        from app.platform.queue.enrichment_tasks import classify_document_task
        assert classify_document_task.name == "enrichment.classify_document"

    def test_task_routes_to_enrichment_queue(self):
        """Task is configured for the 'enrichment' queue."""
        from app.platform.queue.enrichment_tasks import classify_document_task
        assert classify_document_task.queue == "enrichment"

    def test_task_has_retry_config(self):
        """Task has max_retries=2 and retry delay."""
        from app.platform.queue.enrichment_tasks import classify_document_task
        assert classify_document_task.max_retries == 2
        assert classify_document_task.default_retry_delay == 30

    def test_task_ignores_result(self):
        """Task has ignore_result=True (API worker doesn't need result backend)."""
        from app.platform.queue.enrichment_tasks import classify_document_task
        assert classify_document_task.ignore_result is True


# ---------------------------------------------------------------------------
# TestClassifyDocumentAsync — Core async classification logic
# ---------------------------------------------------------------------------
class TestClassifyDocumentAsync:
    """Tests for _classify_document_async (the async bridge called by the task)."""

    @pytest.mark.asyncio
    async def test_classify_success(self, doc_id, org_id, user_id, sample_text,
                                     mock_settings, mock_classifier, mock_fastfit_module,
                                     mock_asyncpg_conn):
        """Successful classification: FastFit runs, result saved to DB."""
        from app.platform.queue.enrichment_tasks import _classify_document_async

        mock_classify_result = MagicMock()
        mock_classify_result.category = "medical"
        mock_classify_result.confidence = 0.92
        mock_classifier.classify.return_value = mock_classify_result

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_settings),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_fastfit_module),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_asyncpg_conn)

            result = await _classify_document_async(doc_id, org_id, user_id, sample_text)

        assert result["status"] == "classified"
        assert result["category"] == "medical"
        assert result["confidence"] == 0.92
        mock_classifier.classify.assert_called_once_with(sample_text)
        mock_asyncpg_conn.execute.assert_called_once()
        mock_asyncpg_conn.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_classify_disabled(self, doc_id, org_id, user_id, sample_text, mock_settings_disabled):
        """Returns status='disabled' when feature flags are off."""
        from app.platform.queue.enrichment_tasks import _classify_document_async

        with patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_settings_disabled):
            result = await _classify_document_async(doc_id, org_id, user_id, sample_text)

        assert result["status"] == "disabled"

    @pytest.mark.asyncio
    async def test_classify_model_unavailable(self, doc_id, org_id, user_id, sample_text, mock_settings):
        """Returns status='model_unavailable' when FastFit classifier returns None."""
        from app.platform.queue.enrichment_tasks import _classify_document_async

        mock_mod = MagicMock()
        mock_mod.get_fastfit_classifier.return_value = None

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_settings),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_mod),
        ):
            result = await _classify_document_async(doc_id, org_id, user_id, sample_text)

        assert result["status"] == "model_unavailable"

    @pytest.mark.asyncio
    async def test_classify_low_confidence_still_saves(self, doc_id, org_id, user_id, sample_text,
                                                        mock_settings, mock_classifier, mock_fastfit_module,
                                                        mock_asyncpg_conn):
        """Low confidence results are still saved — confidence field tells consumers reliability."""
        from app.platform.queue.enrichment_tasks import _classify_document_async

        mock_classify_result = MagicMock()
        mock_classify_result.category = "other"
        mock_classify_result.confidence = 0.20
        mock_classifier.classify.return_value = mock_classify_result

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_settings),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_fastfit_module),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_asyncpg_conn)
            result = await _classify_document_async(doc_id, org_id, user_id, sample_text)

        assert result["status"] == "classified"
        assert result["confidence"] == 0.20
        mock_asyncpg_conn.execute.assert_called_once()

    @pytest.mark.asyncio
    async def test_classify_db_error_propagates(self, doc_id, org_id, user_id, sample_text,
                                                 mock_settings, mock_classifier, mock_fastfit_module,
                                                 mock_asyncpg_conn):
        """DB write error propagates (Celery will handle retry)."""
        from app.platform.queue.enrichment_tasks import _classify_document_async

        mock_classify_result = MagicMock()
        mock_classify_result.category = "financial"
        mock_classify_result.confidence = 0.88
        mock_classifier.classify.return_value = mock_classify_result

        mock_asyncpg_conn.execute.side_effect = Exception("DB connection lost")

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_settings),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_fastfit_module),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_asyncpg_conn)

            with pytest.raises(Exception, match="DB connection lost"):
                await _classify_document_async(doc_id, org_id, user_id, sample_text)

        # Connection should be closed even on error (finally block)
        mock_asyncpg_conn.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_classify_saves_correct_sql_params(self, doc_id, org_id, user_id, sample_text,
                                                      mock_settings, mock_classifier, mock_fastfit_module,
                                                      mock_asyncpg_conn):
        """Verify the exact SQL parameters passed to asyncpg conn.execute()."""
        from app.platform.queue.enrichment_tasks import _classify_document_async

        mock_classify_result = MagicMock()
        mock_classify_result.category = "legal"
        mock_classify_result.confidence = 0.85
        mock_classifier.classify.return_value = mock_classify_result

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_settings),
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_fastfit_module),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_asyncpg_conn)

            await _classify_document_async(doc_id, org_id, user_id, sample_text)

        # asyncpg uses positional args: conn.execute(sql, $1, $2, ...)
        call_args = mock_asyncpg_conn.execute.call_args
        args = call_args[0]  # positional args
        sql = args[0]
        # args[1] = uuid (generated), args[2] = org_id, args[3] = user_id, ...
        assert "INSERT INTO document_classifications" in sql
        assert args[2] == org_id  # $2 = org_id
        assert args[3] == user_id  # $3 = user_id
        assert args[4] == doc_id  # $4 = doc_id
        assert args[5] == "legal"  # $5 = category
        assert args[6] == 0.85  # $6 = confidence
        assert args[7] == "fastfit_auto"  # $7 = classifier_type
        assert "Auto-classified" in args[8]  # $8 = reasoning


# ---------------------------------------------------------------------------
# Enrichment task fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def point_ids():
    """Qdrant point IDs from Phase 1."""
    return [str(uuid4()) for _ in range(3)]


@pytest.fixture
def mock_enrichment_settings():
    """Settings with enrichment enabled."""
    s = MagicMock()
    s.ENABLE_DEFERRED_ENRICHMENT = True
    s.enable_knowledge_graph = True
    s.database_url = "postgresql://user:pass@localhost:5432/testdb"
    s.qdrant_url = "https://qdrant.example.com"
    s.qdrant_api_key = "test-api-key"
    s.qdrant_collection = "documents"
    s.ENABLE_SPACY_NER = True
    s.ENABLE_KEYWORD_EXTRACTION = True
    s.ENABLE_DATA_DETECTION = True
    s.NER_MODELS = "en_leepi_ner"
    s.SPACY_MODEL = "en_leepi_ner"
    s.ENRICHMENT_SUB_BATCH_SIZE = 20
    return s


@pytest.fixture
def mock_enrichment_settings_disabled():
    """Settings with enrichment disabled."""
    s = MagicMock()
    s.ENABLE_DEFERRED_ENRICHMENT = False
    return s


@pytest.fixture
def mock_chunk_rows():
    """Simulated asyncpg rows for document chunks."""
    return [
        {"id": str(uuid4()), "content": "Apple Inc reported Q3 revenue of $81.4 billion.", "chunk_index": 0},
        {"id": str(uuid4()), "content": "CEO Tim Cook announced new product lineup.", "chunk_index": 1},
        {"id": str(uuid4()), "content": "Operating margin improved to 30.1% year-over-year.", "chunk_index": 2},
    ]


@pytest.fixture
def mock_enrichment_metadata():
    """Enrichment metadata returned by pipeline.enrich_batch()."""
    return [
        {"entity_count": 3, "entities_organization": ["Apple Inc"], "entities_money": ["$81.4 billion"], "meta_keywords": ["revenue", "Q3"], "has_organizations": True, "has_money": True},
        {"entity_count": 2, "entities_person": ["Tim Cook"], "entities_organization": ["Apple"], "meta_keywords": ["CEO", "product"], "has_people": True, "has_organizations": True},
        {"entity_count": 1, "entities_money": ["30.1%"], "meta_keywords": ["margin", "operating"], "has_money": True, "meta_has_percentages": True},
    ]


@pytest.fixture
def mock_pipeline(mock_enrichment_metadata):
    """Mock ChunkEnrichmentPipeline."""
    pipeline = MagicMock()
    pipeline.enrich_batch.return_value = mock_enrichment_metadata
    return pipeline


@pytest.fixture
def mock_pipeline_module(mock_pipeline):
    """Mock module for pipeline direct loading."""
    mod = MagicMock()
    mod.ChunkEnrichmentPipeline.return_value = mock_pipeline
    return mod


@pytest.fixture
def mock_qdrant_client():
    """Mock sync QdrantClient for payload merge."""
    client = MagicMock()
    client.batch_update_points = MagicMock()
    return client


# ---------------------------------------------------------------------------
# TestEnrichDocumentTask — Celery task wiring
# ---------------------------------------------------------------------------
class TestEnrichDocumentTask:
    """Tests for enrich_document_task Celery task registration."""

    def test_task_is_registered_with_correct_name(self):
        """Task is registered as 'enrichment.enrich_document' in Celery."""
        from app.platform.queue.enrichment_tasks import enrich_document_task
        assert enrich_document_task.name == "enrichment.enrich_document"

    def test_task_routes_to_enrichment_queue(self):
        """Task is configured for the 'enrichment' queue."""
        from app.platform.queue.enrichment_tasks import enrich_document_task
        assert enrich_document_task.queue == "enrichment"

    def test_task_has_retry_config(self):
        """Task has max_retries=3 and 60s retry delay."""
        from app.platform.queue.enrichment_tasks import enrich_document_task
        assert enrich_document_task.max_retries == 3
        assert enrich_document_task.default_retry_delay == 60

    def test_task_ignores_result(self):
        """Task has ignore_result=True (fire-and-forget from API worker)."""
        from app.platform.queue.enrichment_tasks import enrich_document_task
        assert enrich_document_task.ignore_result is True

    def test_task_has_time_limits(self):
        """Task has soft (5 min) and hard (10 min) time limits."""
        from app.platform.queue.enrichment_tasks import enrich_document_task
        assert enrich_document_task.soft_time_limit == 300
        assert enrich_document_task.time_limit == 600


# ---------------------------------------------------------------------------
# TestEnrichDocumentAsync — Core enrichment logic
# ---------------------------------------------------------------------------
class TestEnrichDocumentAsync:
    """Tests for _enrich_document_async (the async bridge called by the task)."""

    @pytest.mark.asyncio
    async def test_enrich_success(self, doc_id, org_id, point_ids,
                                   mock_enrichment_settings, mock_chunk_rows,
                                   mock_enrichment_metadata, mock_pipeline_module,
                                   mock_qdrant_client):
        """Full enrichment: load chunks → NER+YAKE → PG update → Qdrant merge → KG."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock) as mock_kg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            result = await _enrich_document_async(doc_id, org_id, point_ids)

        assert result["status"] == "enriched"
        assert result["chunk_count"] == 3
        # Pipeline called with chunk texts
        mock_pipeline_module.ChunkEnrichmentPipeline.return_value.enrich_batch.assert_called_once()
        # PG batch update (executemany, not N individual calls)
        mock_conn.executemany.assert_called_once()
        # Qdrant batch update
        mock_qdrant_client.batch_update_points.assert_called_once()
        # Connection closed
        mock_conn.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_enrich_disabled(self, doc_id, org_id, point_ids,
                                    mock_enrichment_settings_disabled):
        """Returns status='disabled' when ENABLE_DEFERRED_ENRICHMENT is False."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        with patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings_disabled):
            result = await _enrich_document_async(doc_id, org_id, point_ids)

        assert result["status"] == "disabled"

    @pytest.mark.asyncio
    async def test_enrich_no_chunks_retries_with_jitter(self, doc_id, org_id, point_ids,
                                                         mock_enrichment_settings):
        """No chunks on first attempt → self.retry() with jitter countdown."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])  # No chunks
        mock_conn.close = AsyncMock()

        mock_task = MagicMock()
        mock_task.request.retries = 0
        mock_task.max_retries = 3
        mock_task.retry = MagicMock(side_effect=Exception("retry"))

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks.random") as mock_random,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)
            mock_random.uniform.return_value = 1.5  # Known jitter

            with pytest.raises(Exception, match="retry"):
                await _enrich_document_async(doc_id, org_id, point_ids, task_self=mock_task)

        # countdown = base_delay(5) + jitter(1.5) = 6.5
        mock_task.retry.assert_called_once()
        call_kwargs = mock_task.retry.call_args[1]
        assert call_kwargs["countdown"] == 6.5
        mock_conn.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_enrich_no_chunks_exhausted_retries(self, doc_id, org_id, point_ids,
                                                       mock_enrichment_settings):
        """After max retries exhausted, returns no_chunks without retry."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])
        mock_conn.close = AsyncMock()

        mock_task = MagicMock()
        mock_task.request.retries = 3
        mock_task.max_retries = 3

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            result = await _enrich_document_async(doc_id, org_id, point_ids, task_self=mock_task)

        assert result["status"] == "no_chunks"
        mock_task.retry.assert_not_called()
        mock_conn.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_enrich_no_chunks_second_retry_higher_countdown(self, doc_id, org_id, point_ids,
                                                                    mock_enrichment_settings):
        """Second retry uses higher base delay (10s) + jitter."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])
        mock_conn.close = AsyncMock()

        mock_task = MagicMock()
        mock_task.request.retries = 1  # Second attempt
        mock_task.max_retries = 3
        mock_task.retry = MagicMock(side_effect=Exception("retry"))

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks.random") as mock_random,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)
            mock_random.uniform.return_value = 3.0  # Known jitter

            with pytest.raises(Exception, match="retry"):
                await _enrich_document_async(doc_id, org_id, point_ids, task_self=mock_task)

        # countdown = base_delay(10) + jitter(3.0) = 13.0
        call_kwargs = mock_task.retry.call_args[1]
        assert call_kwargs["countdown"] == 13.0

    @pytest.mark.asyncio
    async def test_enrich_no_task_self_returns_no_chunks(self, doc_id, org_id, point_ids,
                                                          mock_enrichment_settings):
        """When task_self=None (direct call), returns no_chunks without retry."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            result = await _enrich_document_async(doc_id, org_id, point_ids)

        assert result["status"] == "no_chunks"
        mock_conn.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_enrich_pg_batch_update(self, doc_id, org_id, point_ids,
                                           mock_enrichment_settings, mock_chunk_rows,
                                           mock_enrichment_metadata, mock_pipeline_module,
                                           mock_qdrant_client):
        """PG update uses executemany (1 call) not N individual UPDATEs."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        # executemany called exactly once with UPDATE SQL and list of (metadata, chunk_id) tuples
        mock_conn.executemany.assert_called_once()
        call_args = mock_conn.executemany.call_args[0]
        sql = call_args[0]
        params = call_args[1]
        assert "UPDATE document_chunks" in sql
        assert "SET metadata_json" in sql
        assert len(params) == 3  # 3 chunks

    @pytest.mark.asyncio
    async def test_enrich_qdrant_batch_merge(self, doc_id, org_id, point_ids,
                                              mock_enrichment_settings, mock_chunk_rows,
                                              mock_enrichment_metadata, mock_pipeline_module,
                                              mock_qdrant_client):
        """Qdrant uses batch_update_points (1 call) not N individual set_payload calls."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        # batch_update_points called once with collection name and operations list
        mock_qdrant_client.batch_update_points.assert_called_once()

    @pytest.mark.asyncio
    async def test_enrich_ner_failure_graceful(self, doc_id, org_id, point_ids,
                                                mock_enrichment_settings, mock_chunk_rows,
                                                mock_qdrant_client):
        """NER failure → empty metadata, still updates PG and Qdrant with empty dicts."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        # Pipeline that raises on enrich_batch
        failing_pipeline = MagicMock()
        failing_pipeline.enrich_batch.side_effect = Exception("spaCy model not found")
        failing_mod = MagicMock()
        failing_mod.ChunkEnrichmentPipeline.return_value = failing_pipeline

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=failing_mod),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            result = await _enrich_document_async(doc_id, org_id, point_ids)

        # Should still return enriched with empty metadata, not crash
        assert result["status"] == "enriched"
        assert result["enrichment_failed"] is True

    @pytest.mark.asyncio
    async def test_enrich_kg_timeout(self, doc_id, org_id, point_ids,
                                      mock_enrichment_settings, mock_chunk_rows,
                                      mock_enrichment_metadata, mock_pipeline_module,
                                      mock_qdrant_client):
        """KG sync timeout → logged warning, enrichment still succeeds."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock,
                  side_effect=asyncio.TimeoutError("KG sync timed out")),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            result = await _enrich_document_async(doc_id, org_id, point_ids)

        # Enrichment succeeds despite KG timeout
        assert result["status"] == "enriched"
        # PG and Qdrant were still updated
        mock_conn.executemany.assert_called_once()
        mock_qdrant_client.batch_update_points.assert_called_once()

    @pytest.mark.asyncio
    async def test_enrich_db_error_propagates(self, doc_id, org_id, point_ids,
                                               mock_enrichment_settings):
        """DB connection error propagates (Celery will retry)."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
        ):
            mock_asyncpg.connect = AsyncMock(side_effect=Exception("Connection refused"))

            with pytest.raises(Exception, match="Connection refused"):
                await _enrich_document_async(doc_id, org_id, point_ids)

    @pytest.mark.asyncio
    async def test_enrich_tenant_isolation(self, doc_id, org_id, point_ids,
                                            mock_enrichment_settings, mock_chunk_rows,
                                            mock_enrichment_metadata, mock_pipeline_module,
                                            mock_qdrant_client):
        """Chunk SELECT is scoped to document_id AND org_id (tenant isolation)."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        # Verify fetch was called with doc_id AND org_id
        fetch_call = mock_conn.fetch.call_args
        sql = fetch_call[0][0]
        assert "document_id" in sql
        assert "org_id" in sql
        # Both IDs passed as params
        assert doc_id in fetch_call[0]
        assert org_id in fetch_call[0]

    @pytest.mark.asyncio
    async def test_enrich_conn_closed_on_error(self, doc_id, org_id, point_ids,
                                                mock_enrichment_settings, mock_chunk_rows,
                                                mock_pipeline_module):
        """Connection is closed even when enrichment fails (finally block)."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock(side_effect=Exception("PG write failed"))
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=MagicMock()),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            with pytest.raises(Exception, match="PG write failed"):
                await _enrich_document_async(doc_id, org_id, point_ids)

        mock_conn.close.assert_called_once()


# ---------------------------------------------------------------------------
# TestEnrichmentStepLogging — Per-step timing + logging
# ---------------------------------------------------------------------------
class TestEnrichmentStepLogging:
    """Tests for per-step structured logging in _enrich_document_async.

    After Bug 1 fix (Celery worker logging), each enrichment step should
    emit a structured log with step name, timing, and relevant counts.
    """

    @pytest.mark.asyncio
    async def test_enrich_logs_pipeline_step(self, doc_id, org_id, point_ids,
                                               mock_enrichment_settings, mock_chunk_rows,
                                               mock_enrichment_metadata, mock_pipeline_module,
                                               mock_qdrant_client):
        """Enrichment pipeline step logs completion with chunk count and timing."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        # Should have per-step logs (enrichment_step_*) plus final completion log
        all_info_calls = [str(c) for c in mock_logger.info.call_args_list]
        all_logs = " ".join(all_info_calls)
        assert "enrichment_step_pipeline_completed" in all_logs

    @pytest.mark.asyncio
    async def test_enrich_logs_pg_step(self, doc_id, org_id, point_ids,
                                        mock_enrichment_settings, mock_chunk_rows,
                                        mock_enrichment_metadata, mock_pipeline_module,
                                        mock_qdrant_client):
        """PG update step logs completion with update count and timing."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        all_info_calls = [str(c) for c in mock_logger.info.call_args_list]
        all_logs = " ".join(all_info_calls)
        assert "enrichment_step_pg_completed" in all_logs

    @pytest.mark.asyncio
    async def test_enrich_logs_qdrant_step(self, doc_id, org_id, point_ids,
                                            mock_enrichment_settings, mock_chunk_rows,
                                            mock_enrichment_metadata, mock_pipeline_module,
                                            mock_qdrant_client):
        """Qdrant merge step logs completion with operation count and timing."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        all_info_calls = [str(c) for c in mock_logger.info.call_args_list]
        all_logs = " ".join(all_info_calls)
        assert "enrichment_step_qdrant_completed" in all_logs

    @pytest.mark.asyncio
    async def test_enrich_logs_total_with_step_breakdown(self, doc_id, org_id, point_ids,
                                                          mock_enrichment_settings, mock_chunk_rows,
                                                          mock_enrichment_metadata, mock_pipeline_module,
                                                          mock_qdrant_client):
        """Final completion log includes all per-step timings and chunk count."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_module),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        # Final log should have deferred_enrichment_completed with all timing fields
        all_info_calls = [str(c) for c in mock_logger.info.call_args_list]
        all_logs = " ".join(all_info_calls)
        assert "deferred_enrichment_completed" in all_logs
        assert "enrich_ms=" in all_logs
        assert "pg_update_ms=" in all_logs
        assert "qdrant_merge_ms=" in all_logs
        assert "chunk_count=" in all_logs

    @pytest.mark.asyncio
    async def test_enrich_pipeline_failure_logs_error(self, doc_id, org_id, point_ids,
                                                       mock_enrichment_settings, mock_chunk_rows,
                                                       mock_qdrant_client):
        """Pipeline failure logs enrichment_pipeline_failed with error details."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        failing_pipeline = MagicMock()
        failing_pipeline.enrich_batch.side_effect = Exception("spaCy model crash")
        failing_mod = MagicMock()
        failing_mod.ChunkEnrichmentPipeline.return_value = failing_pipeline

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=mock_enrichment_settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=failing_mod),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
            patch("app.platform.queue.enrichment_tasks._run_kg_sync", new_callable=AsyncMock),
            patch("app.platform.queue.enrichment_tasks.logger") as mock_logger,
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)

            await _enrich_document_async(doc_id, org_id, point_ids)

        all_error_calls = [str(c) for c in mock_logger.error.call_args_list]
        all_errors = " ".join(all_error_calls)
        assert "enrichment_pipeline_failed" in all_errors


# ---------------------------------------------------------------------------
# _update_sync_status — SQL type consistency tests
# ---------------------------------------------------------------------------


class TestUpdateSyncStatusSQL:
    """Tests for _update_sync_status raw SQL correctness.

    Bug: Parameter $2 (doc_id) used with inconsistent types — as text in
    SELECT but compared via ::text cast in WHERE. asyncpg deduces conflicting
    types and raises 'inconsistent types deduced for parameter $2'.
    Fix: explicit $2::text in both SELECT and WHERE clauses.
    """

    @pytest.mark.asyncio
    async def test_update_sync_status_sql_uses_consistent_text_cast(self):
        """$2 must be cast to ::text in both SELECT and WHERE clauses."""
        from app.platform.queue.enrichment_tasks import _update_sync_status

        mock_conn = AsyncMock()
        mock_conn.execute = AsyncMock()
        mock_conn.close = AsyncMock()

        with patch("app.platform.queue.enrichment_tasks.connect_with_retry",
                    return_value=mock_conn):
            with patch("app.platform.queue.enrichment_tasks._get_db_url",
                        return_value="postgresql://x:x@localhost/x"):
                await _update_sync_status("test-doc-id", "SYNCED")

        # Capture the SQL that was executed
        sql_arg = mock_conn.execute.call_args[0][0]

        # Both the SELECT and WHERE must use $2::text for type consistency
        # SELECT $1, $2::text, org_id, ...
        # FROM documents WHERE id::text = $2::text
        assert "$2::text" in sql_arg, (
            f"SQL must use $2::text for type consistency. Got: {sql_arg[:300]}"
        )
        # Count occurrences — should appear in both SELECT and WHERE
        occurrences = sql_arg.count("$2::text")
        assert occurrences >= 2, (
            f"$2::text should appear at least twice (SELECT + WHERE). "
            f"Found {occurrences} in: {sql_arg[:300]}"
        )

    def test_worker_requirements_includes_aiofiles(self):
        """requirements.worker.txt must include aiofiles.

        Without it, the celery-worker fails with 'No module named aiofiles'
        when the enrichment import chain hits text_processor.py.
        """
        import pathlib
        worker_req = pathlib.Path(__file__).resolve().parents[4] / "requirements.worker.txt"
        contents = worker_req.read_text()
        assert "aiofiles" in contents, (
            f"requirements.worker.txt is missing aiofiles. "
            f"Celery worker will fail on import. Contents: {contents[:200]}"
        )

    @pytest.mark.asyncio
    async def test_update_sync_status_swallows_exceptions(self):
        """_update_sync_status must not raise — it logs and returns."""
        from app.platform.queue.enrichment_tasks import _update_sync_status

        with patch("app.platform.queue.enrichment_tasks.connect_with_retry",
                    side_effect=Exception("connection refused")):
            with patch("app.platform.queue.enrichment_tasks._get_db_url",
                        return_value="postgresql://x:x@localhost/x"):
                # Should not raise
                await _update_sync_status("test-doc-id", "FAILED", "some error")


# ---------------------------------------------------------------------------
# _load_module_direct — Cache poisoning fix tests
# ---------------------------------------------------------------------------


class TestLoadModuleDirect:
    """Tests for _load_module_direct cache safety.

    Bug: If exec_module fails (e.g., missing dep), the partially-loaded module
    stays in sys.modules. Subsequent calls return the broken module from cache.
    """

    def test_failed_exec_does_not_poison_sys_modules(self, tmp_path):
        """Module that fails during exec must NOT remain in sys.modules."""
        import sys

        bad_module = tmp_path / "bad_module.py"
        bad_module.write_text("raise ImportError('missing dep')\n")

        mod_name = "_test_bad_module_direct"
        sys.modules.pop(mod_name, None)

        with patch("app.platform.queue.enrichment_tasks._APP_DIR", str(tmp_path)):
            from app.platform.queue.enrichment_tasks import _load_module_direct

            with pytest.raises(ImportError, match="missing dep"):
                _load_module_direct(mod_name, "bad_module.py")

        assert mod_name not in sys.modules, (
            "_load_module_direct left a failed module in sys.modules — "
            "subsequent calls will get a broken cached module"
        )

    def test_successful_load_is_cached(self, tmp_path):
        """Successfully loaded module should be cached in sys.modules."""
        import sys

        good_module = tmp_path / "good_module.py"
        good_module.write_text("MY_VALUE = 42\n")

        mod_name = "_test_good_module_direct"
        sys.modules.pop(mod_name, None)

        with patch("app.platform.queue.enrichment_tasks._APP_DIR", str(tmp_path)):
            from app.platform.queue.enrichment_tasks import _load_module_direct

            mod = _load_module_direct(mod_name, "good_module.py")

        assert mod.MY_VALUE == 42
        assert mod_name in sys.modules

        sys.modules.pop(mod_name, None)

    def test_retry_after_failure_loads_fresh(self, tmp_path):
        """After a failed load, a retry with a fixed module should succeed."""
        import sys

        mod_file = tmp_path / "retry_module.py"
        mod_name = "_test_retry_module_direct"
        sys.modules.pop(mod_name, None)

        with patch("app.platform.queue.enrichment_tasks._APP_DIR", str(tmp_path)):
            from app.platform.queue.enrichment_tasks import _load_module_direct

            # First attempt: module fails
            mod_file.write_text("raise RuntimeError('broken')\n")
            with pytest.raises(RuntimeError, match="broken"):
                _load_module_direct(mod_name, "retry_module.py")

            # Second attempt: module is fixed
            mod_file.write_text("FIXED = True\n")
            mod = _load_module_direct(mod_name, "retry_module.py")
            assert mod.FIXED is True

        sys.modules.pop(mod_name, None)


# ---------------------------------------------------------------------------
# TestEnrichmentNERRouting — Classification-aware NER model routing
# ---------------------------------------------------------------------------


class TestEnrichmentNERRouting:
    """Tests for NER model routing based on FastFit classification.

    When ENABLE_NER_MODEL_ROUTING=True, the enrichment task classifies
    the document first and passes selected NER models to the pipeline.
    """

    @pytest.mark.asyncio
    async def test_routing_enabled_passes_selected_models(
        self, doc_id, org_id, point_ids, mock_chunk_rows,
        mock_enrichment_metadata, mock_qdrant_client,
    ):
        """When routing enabled + FastFit classifies, pipeline gets ner_model_names."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        settings = MagicMock()
        settings.ENABLE_DEFERRED_ENRICHMENT = True
        settings.ENABLE_NER_MODEL_ROUTING = True
        settings.NER_ROUTING_CONFIDENCE_THRESHOLD = 0.7
        settings.NER_MODELS = "en_core_web_sm,en_leepi_medical_md,en_leepi_financial_md,en_leepi_legal_md,en_leepi_scitech_md,en_leepi_culture_md"
        settings.FASTFIT_MAX_CHARS = 2000
        settings.enable_knowledge_graph = False
        settings.qdrant_collection = "documents"

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        # Mock FastFit classifier returning "medical" with high confidence
        mock_classifier = MagicMock()
        mock_classify_result = MagicMock()
        mock_classify_result.category = "medical"
        mock_classify_result.confidence = 0.92
        mock_classifier.classify.return_value = mock_classify_result

        mock_fastfit_mod = MagicMock()
        mock_fastfit_mod.get_fastfit_classifier.return_value = mock_classifier

        # Mock multi_model_ner module with real select_ner_models
        from app.features.intelligence.extractors.multi_model_ner import select_ner_models, CATEGORY_TO_DOMAIN_MODELS
        mock_ner_mod = MagicMock()
        mock_ner_mod.select_ner_models = select_ner_models
        mock_ner_mod.CATEGORY_TO_DOMAIN_MODELS = CATEGORY_TO_DOMAIN_MODELS

        # Mock pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.enrich_batch.return_value = mock_enrichment_metadata
        mock_pipeline_mod = MagicMock()
        mock_pipeline_mod.ChunkEnrichmentPipeline.return_value = mock_pipeline

        def _load_side_effect(mod_name, rel_path):
            if "fastfit" in rel_path:
                return mock_fastfit_mod
            if "multi_model_ner" in rel_path:
                return mock_ner_mod
            if "pipeline" in rel_path:
                return mock_pipeline_mod
            return MagicMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", side_effect=_load_side_effect),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)
            await _enrich_document_async(doc_id, org_id, point_ids)

        # Pipeline should have been created with selected models (not all 6)
        create_call = mock_pipeline_mod.ChunkEnrichmentPipeline.call_args
        ner_model_names = create_call[1].get("ner_model_names")
        assert ner_model_names is not None
        assert "en_core_web_sm" in ner_model_names
        assert "en_leepi_medical_md" in ner_model_names
        assert len(ner_model_names) < 6

    @pytest.mark.asyncio
    async def test_routing_disabled_passes_none(
        self, doc_id, org_id, point_ids, mock_chunk_rows,
        mock_enrichment_metadata, mock_qdrant_client,
    ):
        """When ENABLE_NER_MODEL_ROUTING=False, pipeline gets ner_model_names=None."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        settings = MagicMock()
        settings.ENABLE_DEFERRED_ENRICHMENT = True
        settings.ENABLE_NER_MODEL_ROUTING = False
        settings.enable_knowledge_graph = False
        settings.qdrant_collection = "documents"

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        mock_pipeline = MagicMock()
        mock_pipeline.enrich_batch.return_value = mock_enrichment_metadata
        mock_pipeline_mod = MagicMock()
        mock_pipeline_mod.ChunkEnrichmentPipeline.return_value = mock_pipeline

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", return_value=mock_pipeline_mod),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)
            await _enrich_document_async(doc_id, org_id, point_ids)

        # Pipeline created with ner_model_names=None (default, all models)
        create_call = mock_pipeline_mod.ChunkEnrichmentPipeline.call_args
        ner_model_names = create_call[1].get("ner_model_names")
        assert ner_model_names is None

    @pytest.mark.asyncio
    async def test_routing_classifier_fails_falls_back(
        self, doc_id, org_id, point_ids, mock_chunk_rows,
        mock_enrichment_metadata, mock_qdrant_client,
    ):
        """If FastFit raises during routing, falls back to ner_model_names=None."""
        from app.platform.queue.enrichment_tasks import _enrich_document_async

        settings = MagicMock()
        settings.ENABLE_DEFERRED_ENRICHMENT = True
        settings.ENABLE_NER_MODEL_ROUTING = True
        settings.NER_ROUTING_CONFIDENCE_THRESHOLD = 0.7
        settings.NER_MODELS = "en_core_web_sm,en_leepi_medical_md"
        settings.FASTFIT_MAX_CHARS = 2000
        settings.enable_knowledge_graph = False
        settings.qdrant_collection = "documents"

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=mock_chunk_rows)
        mock_conn.executemany = AsyncMock()
        mock_conn.close = AsyncMock()

        # FastFit module that crashes on get_fastfit_classifier
        mock_fastfit_mod = MagicMock()
        mock_fastfit_mod.get_fastfit_classifier.side_effect = RuntimeError("FastFit broken")

        mock_pipeline = MagicMock()
        mock_pipeline.enrich_batch.return_value = mock_enrichment_metadata
        mock_pipeline_mod = MagicMock()
        mock_pipeline_mod.ChunkEnrichmentPipeline.return_value = mock_pipeline

        def _load_side_effect(mod_name, rel_path):
            if "fastfit" in rel_path:
                return mock_fastfit_mod
            if "pipeline" in rel_path:
                return mock_pipeline_mod
            return MagicMock()

        with (
            patch("app.platform.queue.enrichment_tasks.get_settings", return_value=settings),
            patch("app.platform.queue.enrichment_tasks.asyncpg") as mock_asyncpg,
            patch("app.platform.queue.enrichment_tasks._load_module_direct", side_effect=_load_side_effect),
            patch("app.platform.queue.enrichment_tasks._get_qdrant_client", return_value=mock_qdrant_client),
        ):
            mock_asyncpg.connect = AsyncMock(return_value=mock_conn)
            await _enrich_document_async(doc_id, org_id, point_ids)

        # Should fall back to None (all models) despite classifier failure
        create_call = mock_pipeline_mod.ChunkEnrichmentPipeline.call_args
        ner_model_names = create_call[1].get("ner_model_names")
        assert ner_model_names is None
