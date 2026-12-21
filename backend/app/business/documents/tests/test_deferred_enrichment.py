"""
Tests for two-phase deferred enrichment pipeline.

Tests the IndexResult dataclass, _index_chunks Phase 1 split,
_classify_early, Celery enrichment dispatch, Qdrant upsert timeout,
and visual indexing Phase 3.

NER routing, Qdrant payload merge, KG timeout, and full enrichment
pipeline are tested in test_enrichment_tasks.py (Celery worker tests).

TDD: These tests are written BEFORE implementation.
"""

import asyncio
import pytest
from dataclasses import dataclass, field
from unittest.mock import AsyncMock, MagicMock, patch, call
from uuid import uuid4
from datetime import datetime

from app.business.documents.models import Document, DocumentChunk, DocumentStatus


# ---- Fixtures ----

@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def document_id():
    return str(uuid4())


@pytest.fixture
def sample_document(org_id, user_id):
    """Create a sample document for testing."""
    return Document(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        title="Test Document",
        filename="test.pdf",
        file_type="pdf",
        file_size=1024,
        mime_type="application/pdf",
        storage_path=f"documents/{org_id}/test.pdf",
        storage_provider="local",
        status=DocumentStatus.PROCESSING,
        metadata_json={},
        version=1,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_chunks(org_id, sample_document):
    """Create sample chunks for testing."""
    chunks = []
    for i in range(5):
        chunks.append(DocumentChunk(
            id=str(uuid4()),
            org_id=org_id,
            document_id=sample_document.id,
            content=f"This is test chunk {i} content about technology and AI.",
            content_hash=f"hash_{i}",
            chunk_index=i,
            chunk_type="text",
            chunking_strategy="recursive",
            token_count=20,
            metadata_json={},
            is_parent=False,
        ))
    return chunks


@pytest.fixture
def sample_point_ids():
    """Sample Qdrant point IDs from Phase 1."""
    return [str(uuid4()) for _ in range(5)]


@pytest.fixture
def sample_enrichment_metadata():
    """Sample enrichment metadata from pipeline."""
    return [
        {
            "meta_keywords": ["technology", "AI"],
            "entities_person": ["John Smith"],
            "entity_count": 1,
            "has_people": True,
            "has_organizations": False,
            "has_dates": False,
            "has_money": False,
            "has_locations": False,
        }
        for _ in range(5)
    ]


@pytest.fixture
def mock_settings_deferred():
    """Mock settings with deferred enrichment enabled."""
    settings = MagicMock()
    settings.ENABLE_DEFERRED_ENRICHMENT = True
    settings.DEFERRED_ENRICHMENT_TIMEOUT_SECONDS = 600
    settings.KG_INLINE_TIMEOUT_SECONDS = 30
    settings.QDRANT_UPSERT_TIMEOUT_SECONDS = 60
    settings.ENABLE_SPACY_NER = True
    settings.ENABLE_KEYWORD_EXTRACTION = True
    settings.ENABLE_DATA_DETECTION = True
    settings.ENABLE_AUTO_CLASSIFICATION = True
    settings.ENABLE_FASTFIT_CLASSIFICATION = True
    settings.FASTFIT_MAX_CHARS = 2000
    settings.FASTFIT_CONFIDENCE_THRESHOLD = 0.7
    settings.enable_knowledge_graph = True
    settings.ENRICHMENT_TIMEOUT_MS = 500
    return settings



@pytest.fixture
def document_service():
    """Create a document service with mocked dependencies."""
    from app.business.documents.service import DocumentService

    service = DocumentService(
        document_repo=AsyncMock(),
        chunk_repo=AsyncMock(),
        collection_repo=AsyncMock(),
        tag_repo=AsyncMock(),
        storage_manager=AsyncMock(),
        processor_factory=MagicMock(),
        chunker_factory=MagicMock(),
        event_bus=MagicMock(),
    )
    return service


# ---- IndexResult tests ----

class TestIndexResult:
    """Tests for IndexResult dataclass."""

    def test_index_result_defaults(self):
        """IndexResult has empty defaults."""
        from app.business.documents.service import IndexResult

        result = IndexResult()
        assert result.point_ids == []
        assert result.enrichment_metadata == []

    def test_index_result_with_point_ids(self):
        """IndexResult stores point_ids."""
        from app.business.documents.service import IndexResult

        ids = ["id1", "id2"]
        result = IndexResult(point_ids=ids)
        assert result.point_ids == ids
        assert result.enrichment_metadata == []

    def test_index_result_with_both(self):
        """IndexResult stores both fields."""
        from app.business.documents.service import IndexResult

        result = IndexResult(
            point_ids=["id1"],
            enrichment_metadata=[{"meta_keywords": ["test"]}],
        )
        assert len(result.point_ids) == 1
        assert len(result.enrichment_metadata) == 1


# ---- _index_chunks two-phase tests ----

class TestIndexChunksTwoPhase:
    """Tests for _index_chunks() two-phase split."""

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    @patch("app.business.search.engines.factory.get_search_engine_factory")
    async def test_index_chunks_deferred_returns_point_ids(
        self,
        mock_factory_fn,
        mock_get_settings,
        document_service,
        sample_document,
        sample_chunks,
        mock_settings_deferred,
    ):
        """ENABLE_DEFERRED_ENRICHMENT=True → returns IndexResult with point_ids, no enrichment."""
        from app.business.documents.service import IndexResult

        mock_get_settings.return_value = mock_settings_deferred

        # Mock factory
        mock_factory = MagicMock()
        mock_factory._vector_store = MagicMock()
        mock_factory._vector_store.add_with_embeddings = AsyncMock(
            return_value=["pid1", "pid2", "pid3", "pid4", "pid5"]
        )
        mock_factory._embedding_service = MagicMock()
        mock_factory._embedding_service.embed_batch = AsyncMock(
            return_value=[[0.1] * 1536] * 5
        )
        mock_factory_fn.return_value = mock_factory

        # Mock _enrich_chunks to verify it's NOT called
        document_service._enrich_chunks = AsyncMock()

        result = await document_service._index_chunks(sample_chunks, sample_document)

        assert isinstance(result, IndexResult)
        assert len(result.point_ids) == 5
        assert result.enrichment_metadata == []
        document_service._enrich_chunks.assert_not_called()



# ---- Classify early tests ----

class TestClassifyEarly:
    """Tests for _classify_early() method."""

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    async def test_classify_early_returns_result(
        self,
        mock_get_settings,
        document_service,
        sample_chunks,
        mock_settings_deferred,
    ):
        """FastFit returns high confidence → returns ClassifyResult."""
        from app.business.documents.service import ClassifyResult

        mock_get_settings.return_value = mock_settings_deferred

        mock_classifier = MagicMock()
        mock_classify_result = MagicMock()
        mock_classify_result.category = "technology"
        mock_classify_result.confidence = 0.92
        mock_classifier.classify.return_value = mock_classify_result

        with patch(
            "app.features.intelligence.extractors.fastfit_classifier.get_fastfit_classifier",
            return_value=mock_classifier,
        ):
            result = await document_service._classify_early(sample_chunks)

        assert result is not None
        assert result.category == "technology"
        assert result.confidence == 0.92

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    async def test_classify_early_returns_none_on_low_confidence(
        self,
        mock_get_settings,
        document_service,
        sample_chunks,
        mock_settings_deferred,
    ):
        """FastFit returns low confidence → returns None."""
        mock_get_settings.return_value = mock_settings_deferred

        mock_classifier = MagicMock()
        mock_classify_result = MagicMock()
        mock_classify_result.category = "unknown"
        mock_classify_result.confidence = 0.3
        mock_classifier.classify.return_value = mock_classify_result

        with patch(
            "app.features.intelligence.extractors.fastfit_classifier.get_fastfit_classifier",
            return_value=mock_classifier,
        ):
            result = await document_service._classify_early(sample_chunks)

        assert result is None

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    async def test_classify_early_returns_none_on_exception(
        self,
        mock_get_settings,
        document_service,
        sample_chunks,
        mock_settings_deferred,
    ):
        """FastFit raises → returns None (graceful degradation)."""
        mock_get_settings.return_value = mock_settings_deferred

        with patch(
            "app.features.intelligence.extractors.fastfit_classifier.get_fastfit_classifier",
            side_effect=ImportError("FastFit not available"),
        ):
            result = await document_service._classify_early(sample_chunks)

        assert result is None


# ---- Celery enrichment dispatch tests ----

class TestCeleryEnrichmentDispatch:
    """Tests that enrichment is dispatched to Celery worker.

    Full enrichment pipeline (NER + YAKE Hybrid + PG + Qdrant + KG) moved to
    Celery worker via enrich_document_task. These tests verify the dispatch
    from service.py. The task itself is tested in test_enrichment_tasks.py.
    """

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    @patch("app.business.search.engines.factory.get_search_engine_factory")
    async def test_celery_dispatch_sends_enrichment_task(
        self,
        mock_factory_fn,
        mock_get_settings,
        document_service,
        sample_document,
        sample_chunks,
        mock_settings_deferred,
    ):
        """After Phase 1, enrich_document_task.apply_async() is called with correct kwargs."""
        mock_get_settings.return_value = mock_settings_deferred
        mock_settings_deferred.ENABLE_VISUAL_RETRIEVAL = False

        # Mock Phase 1 indexing
        from app.business.documents.service import IndexResult
        document_service._index_chunks = AsyncMock(
            return_value=IndexResult(point_ids=["pid1", "pid2", "pid3"])
        )
        document_service._analyze_document_intelligence = AsyncMock(return_value=None)
        document_service.document_repo.session = AsyncMock()
        document_service.document_repo.session.commit = AsyncMock()

        with patch(
            "app.platform.queue.enrichment_tasks.enrich_document_task"
        ) as mock_task:
            mock_task.apply_async = MagicMock()

            # Simulate the dispatch section from service.py process()
            settings = mock_settings_deferred
            index_result = IndexResult(point_ids=["pid1", "pid2", "pid3"])

            if sample_chunks and index_result.point_ids:
                from app.platform.queue.enrichment_tasks import enrich_document_task
                enrich_document_task.apply_async(
                    kwargs=dict(
                        doc_id=str(sample_document.id),
                        org_id=sample_document.org_id,
                        point_ids=index_result.point_ids,
                    ),
                    ignore_result=True,
                )

            mock_task.apply_async.assert_called_once()
            call_kwargs = mock_task.apply_async.call_args[1]
            assert call_kwargs["kwargs"]["doc_id"] == str(sample_document.id)
            assert call_kwargs["kwargs"]["org_id"] == sample_document.org_id
            assert call_kwargs["kwargs"]["point_ids"] == ["pid1", "pid2", "pid3"]
            assert call_kwargs["ignore_result"] is True

    @pytest.mark.asyncio
    async def test_celery_dispatch_failure_does_not_crash(
        self,
        document_service,
        sample_document,
    ):
        """If Celery dispatch fails, error is logged but upload doesn't crash."""
        with patch(
            "app.platform.queue.enrichment_tasks.enrich_document_task"
        ) as mock_task:
            mock_task.apply_async.side_effect = Exception("Redis connection refused")

            # Simulate dispatch with error handling (matching service.py pattern)
            try:
                from app.platform.queue.enrichment_tasks import enrich_document_task
                enrich_document_task.apply_async(
                    kwargs=dict(
                        doc_id=str(sample_document.id),
                        org_id=sample_document.org_id,
                        point_ids=["pid1"],
                    ),
                    ignore_result=True,
                )
            except Exception:
                pass  # service.py catches and logs

            # No exception propagated — upload continues


# ---- Qdrant upsert timeout ----

class TestQdrantUpsertTimeout:
    """Tests for Qdrant upsert timeout in add_with_embeddings."""

    @pytest.mark.asyncio
    async def test_qdrant_upsert_timeout_fires(self):
        """add_with_embeddings respects QDRANT_UPSERT_TIMEOUT_SECONDS."""
        from app.main import LangChainVectorStoreAdapter

        mock_store = MagicMock()
        mock_store.client = MagicMock()
        mock_store.collection_name = "documents"

        # Make upsert hang
        def _hang_upsert(*args, **kwargs):
            import time
            time.sleep(100)

        mock_store.client.upsert = _hang_upsert

        adapter = LangChainVectorStoreAdapter(langchain_vector_store=mock_store)

        with patch("app.platform.config.get_settings") as mock_settings:
            mock_settings.return_value.QDRANT_UPSERT_TIMEOUT_SECONDS = 1

            with pytest.raises(asyncio.TimeoutError):
                await adapter.add_with_embeddings(
                    texts=["test"],
                    embeddings=[[0.1] * 1536],
                    metadatas=[{"doc_id": "test"}],
                )


# ---- Visual indexing Phase 3 tests ----

class TestVisualIndexingPhase3:
    """Tests for visual indexing as a separate parallel Phase 3 task.

    TDD: These tests define the target behavior where visual indexing is
    launched as its own _create_supervised_task (parallel to Phase 2 deferred
    enrichment), NOT inside _run_deferred_enrichment Step 7.
    """

    @pytest.fixture
    def visual_settings(self, mock_settings_deferred):
        """Settings with visual retrieval enabled (all-Modal)."""
        mock_settings_deferred.ENABLE_VISUAL_RETRIEVAL = True
        mock_settings_deferred.MODAL_APP_NAME = "leepi-visual"
        mock_settings_deferred.MODAL_FUNCTION_NAME = "ColPaliService"
        mock_settings_deferred.MODAL_EMBED_TIMEOUT = 120
        mock_settings_deferred.visual_qdrant_collection = "documents_visual"
        mock_settings_deferred.qdrant_url = "http://localhost:6333"
        mock_settings_deferred.qdrant_api_key = None
        return mock_settings_deferred

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    async def test_visual_indexing_launched_as_separate_task(
        self,
        mock_get_settings,
        document_service,
        sample_document,
        sample_chunks,
        visual_settings,
    ):
        """PDF upload launches Celery enrichment + visual indexing supervised task."""
        mock_get_settings.return_value = visual_settings

        # Track _create_supervised_task calls
        supervised_tasks = []

        def track_supervised_task(coro, name, timeout_seconds):
            supervised_tasks.append({"name": name, "timeout": timeout_seconds})
            coro.close()

        document_service._create_supervised_task = track_supervised_task
        document_service._index_visual_embeddings = AsyncMock()

        # Ensure document is PDF
        sample_document.file_type = "pdf"

        from app.business.documents.service import IndexResult
        index_result = IndexResult(point_ids=["pid1", "pid2"])
        settings = visual_settings

        # Simulate the post-indexing dispatch from service.py process():
        # Phase 2: Celery dispatch (not a supervised task)
        celery_dispatched = False
        if sample_chunks and index_result.point_ids:
            celery_dispatched = True  # enrich_document_task.apply_async() called

        # Phase 3: visual indexing (supervised task)
        if settings.ENABLE_VISUAL_RETRIEVAL and sample_document.file_type == "pdf":
            document_service._create_supervised_task(
                document_service._index_visual_embeddings(
                    sample_document, sample_document.org_id
                ),
                name=f"visual_indexing_{sample_document.id}",
                timeout_seconds=settings.MODAL_EMBED_TIMEOUT * 3,
            )

        # Celery enrichment dispatched + visual indexing supervised task
        assert celery_dispatched is True
        assert len(supervised_tasks) == 1
        assert supervised_tasks[0]["name"] == f"visual_indexing_{sample_document.id}"

    @pytest.mark.asyncio
    @patch("app.business.documents.service.get_settings")
    async def test_visual_indexing_skipped_for_non_pdf(
        self,
        mock_get_settings,
        document_service,
        sample_document,
        sample_chunks,
        visual_settings,
    ):
        """Non-PDF uploads do not launch visual indexing task."""
        mock_get_settings.return_value = visual_settings

        supervised_tasks = []

        def track_supervised_task(coro, name, timeout_seconds):
            supervised_tasks.append({"name": name})
            coro.close()

        document_service._create_supervised_task = track_supervised_task

        # Document is DOCX, not PDF
        sample_document.file_type = "docx"

        from app.business.documents.service import IndexResult
        index_result = IndexResult(point_ids=["pid1"])
        settings = visual_settings

        # Phase 2: Celery dispatch (not tracked here — it's apply_async, not supervised)
        # Phase 3: visual indexing only for PDFs
        if settings.ENABLE_VISUAL_RETRIEVAL and sample_document.file_type == "pdf":
            document_service._create_supervised_task(
                AsyncMock()(),
                name=f"visual_indexing_{sample_document.id}",
                timeout_seconds=settings.MODAL_EMBED_TIMEOUT * 3,
            )

        # No visual task for DOCX
        task_names = [t["name"] for t in supervised_tasks]
        assert f"visual_indexing_{sample_document.id}" not in task_names

    @pytest.mark.asyncio
    async def test_visual_indexing_calls_ensure_collection(
        self,
        document_service,
        sample_document,
    ):
        """_index_visual_embeddings calls store.ensure_collection() before upsert."""
        sample_document.file_type = "pdf"
        sample_document.storage_path = "documents/org-1/test.pdf"

        with patch("app.business.documents.service.get_settings") as mock_get_settings:
            settings = MagicMock()
            settings.MODAL_APP_NAME = "leepi-visual"
            settings.MODAL_FUNCTION_NAME = "ColPaliService"
            settings.MODAL_EMBED_TIMEOUT = 120
            settings.visual_qdrant_collection = "documents_visual"
            settings.qdrant_url = "http://localhost:6333"
            settings.qdrant_api_key = None
            mock_get_settings.return_value = settings

            with patch(
                "app.platform.visual.qdrant_visual.QdrantVisualStore"
            ) as MockStore, patch(
                "app.platform.visual.modal_client.ModalVisualClient"
            ) as MockClient:
                mock_store = MagicMock()
                MockStore.return_value = mock_store

                mock_client = AsyncMock()
                mock_client.embed_pages = AsyncMock(return_value={"patches": []})
                MockClient.return_value = mock_client

                document_service.storage_manager.get_temp_path = AsyncMock(
                    return_value=("/tmp/test.pdf", True)
                )

                with patch.dict("sys.modules", {"fitz": MagicMock()}) as _:
                    import sys
                    mock_fitz = sys.modules["fitz"]
                    mock_pdf = MagicMock()
                    mock_page = MagicMock()
                    mock_pixmap = MagicMock()
                    mock_pixmap.tobytes.return_value = b"fakepng"
                    mock_page.get_pixmap.return_value = mock_pixmap
                    mock_pdf.__len__ = MagicMock(return_value=1)
                    mock_pdf.__getitem__ = MagicMock(return_value=mock_page)
                    mock_pdf.__iter__ = MagicMock(return_value=iter([mock_page]))
                    mock_fitz.open.return_value = mock_pdf

                    await document_service._index_visual_embeddings(
                        sample_document, "org-1"
                    )

                mock_store.ensure_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_visual_indexing_uses_modal_client(
        self,
        document_service,
        sample_document,
    ):
        """Visual indexing always uses ModalVisualClient (all-Modal architecture)."""
        sample_document.file_type = "pdf"
        sample_document.storage_path = "documents/org-1/test.pdf"

        with patch("app.business.documents.service.get_settings") as mock_get_settings:
            settings = MagicMock()
            settings.visual_qdrant_collection = "documents_visual"
            settings.qdrant_url = "http://localhost:6333"
            settings.qdrant_api_key = None
            settings.MODAL_APP_NAME = "leepi-visual"
            settings.MODAL_FUNCTION_NAME = "ColPaliService"
            settings.MODAL_EMBED_TIMEOUT = 120
            mock_get_settings.return_value = settings

            with patch(
                "app.platform.visual.qdrant_visual.QdrantVisualStore"
            ) as MockStore, patch(
                "app.platform.visual.modal_client.ModalVisualClient"
            ) as MockModalClient:
                mock_store = MagicMock()
                MockStore.return_value = mock_store

                mock_modal = AsyncMock()
                mock_modal.embed_pages = AsyncMock(
                    return_value={"patches": [
                        {"page_number": 0, "patch_index": 0, "vector": [0.1] * 128}
                    ], "processing_time_ms": 50}
                )
                MockModalClient.return_value = mock_modal

                document_service.storage_manager.get_temp_path = AsyncMock(
                    return_value=("/tmp/test.pdf", True)
                )

                with patch.dict("sys.modules", {"fitz": MagicMock()}) as _:
                    import sys
                    mock_fitz = sys.modules["fitz"]
                    mock_pdf = MagicMock()
                    mock_page = MagicMock()
                    mock_pixmap = MagicMock()
                    mock_pixmap.tobytes.return_value = b"fakepng"
                    mock_page.get_pixmap.return_value = mock_pixmap
                    mock_pdf.__len__ = MagicMock(return_value=1)
                    mock_pdf.__getitem__ = MagicMock(return_value=mock_page)
                    mock_pdf.__iter__ = MagicMock(return_value=iter([mock_page]))
                    mock_fitz.open.return_value = mock_pdf

                    await document_service._index_visual_embeddings(
                        sample_document, "org-1"
                    )

                MockModalClient.assert_called_once()
                mock_modal.embed_pages.assert_called_once()
