"""
Tests for URL and YouTube ingestion into the document pipeline.

Validates that URLs and YouTube links are correctly detected, extracted,
saved to storage, and create Document records with proper source_type
and source_url fields.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import uuid4

from app.business.documents.models import Document, DocumentStatus, DocumentCollection
from app.business.documents.schemas import DocumentStatsResponse
from app.platform.storage.protocol import StorageFile


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def document_service(
    org_id,
):
    """Create a DocumentService with fully mocked dependencies."""
    from app.business.documents.service import DocumentService

    doc_repo = AsyncMock()
    chunk_repo = AsyncMock()
    collection_repo = AsyncMock()
    tag_repo = AsyncMock()
    storage_manager = AsyncMock()
    processor_factory = MagicMock()
    chunker_factory = MagicMock()
    event_bus = MagicMock()

    # Default: save_bytes returns a (path, StorageFile) tuple
    storage_manager.save_bytes = AsyncMock(return_value=(
        f"documents/{org_id}/2026/02/url_example_com.txt",
        MagicMock(size=1234),
    ))

    # Default: create returns the document passed in
    doc_repo.create = AsyncMock(side_effect=lambda doc: doc)
    doc_repo.update = AsyncMock()
    doc_repo.session = AsyncMock()

    # Default: stats allow upload (quota not reached)
    doc_repo.get_stats = AsyncMock(return_value={
        "total_documents": 5,
        "total_chunks": 100,
        "total_size_bytes": 1024 * 1024,
        "by_status": {},
        "by_file_type": {},
        "processing_queue_size": 0,
        "avg_chunks_per_document": 20,
    })

    # Default folder
    default_folder = MagicMock(spec=DocumentCollection)
    default_folder.id = str(uuid4())
    collection_repo.get_by_id = AsyncMock(return_value=None)
    collection_repo.add_documents = AsyncMock()

    service = DocumentService(
        document_repo=doc_repo,
        chunk_repo=chunk_repo,
        collection_repo=collection_repo,
        tag_repo=tag_repo,
        storage_manager=storage_manager,
        processor_factory=processor_factory,
        chunker_factory=chunker_factory,
        event_bus=event_bus,
    )

    # Mock the internal default folder helper
    service._get_or_create_default_folder = AsyncMock(return_value=default_folder)

    return service


# ---------------------------------------------------------------------------
# YouTube detection tests
# ---------------------------------------------------------------------------

class TestYouTubeDetection:
    """Tests for YouTube URL pattern matching."""

    def test_detects_youtube_watch_url(self):
        from app.features.agents.extractors.youtube_extractor import YOUTUBE_PATTERNS
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert any(p.search(url) for p in YOUTUBE_PATTERNS)

    def test_detects_youtube_short_url(self):
        from app.features.agents.extractors.youtube_extractor import YOUTUBE_PATTERNS
        url = "https://youtu.be/dQw4w9WgXcQ"
        assert any(p.search(url) for p in YOUTUBE_PATTERNS)

    def test_detects_youtube_embed_url(self):
        from app.features.agents.extractors.youtube_extractor import YOUTUBE_PATTERNS
        url = "https://www.youtube.com/embed/dQw4w9WgXcQ"
        assert any(p.search(url) for p in YOUTUBE_PATTERNS)

    def test_does_not_match_regular_url(self):
        from app.features.agents.extractors.youtube_extractor import YOUTUBE_PATTERNS
        url = "https://en.wikipedia.org/wiki/Cat"
        assert not any(p.search(url) for p in YOUTUBE_PATTERNS)


# ---------------------------------------------------------------------------
# Service ingest_url() tests
# ---------------------------------------------------------------------------

class TestIngestUrl:
    """Tests for DocumentService.ingest_url()."""

    @pytest.mark.asyncio
    async def test_ingest_web_url_creates_document_with_source_type_url(
        self, document_service, org_id, user_id,
    ):
        """Web URL creates Document with source_type='url'."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Extracted web content here.")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier, patch(
            "httpx.AsyncClient"
        ) as mock_client_cls:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            # Mock the async context manager for httpx.AsyncClient
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            doc = await document_service.ingest_url(
                url="https://example.com/article",
                user_id=user_id,
                org_id=org_id,
            )

            assert doc.source_type == "url"
            assert doc.source_url == "https://example.com/article"
            assert doc.file_type == "txt"
            assert doc.mime_type == "text/plain"
            assert doc.status == DocumentStatus.PENDING

    @pytest.mark.asyncio
    async def test_ingest_youtube_url_creates_document_with_source_type_youtube(
        self, document_service, org_id, user_id,
    ):
        """YouTube URL creates Document with source_type='youtube'."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Hello, this is the transcript.")

        with patch(
            "app.features.agents.extractors.youtube_extractor.YouTubeTranscriptExtractor",
            return_value=mock_extractor,
        ), patch(
            "youtube_transcript_api.YouTubeTranscriptApi"
        ), patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )

            doc = await document_service.ingest_url(
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                user_id=user_id,
                org_id=org_id,
            )

            assert doc.source_type == "youtube"
            assert doc.source_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    @pytest.mark.asyncio
    async def test_ingest_url_saves_content_as_txt(
        self, document_service, org_id, user_id,
    ):
        """Extracted text is saved via storage_manager.save_bytes."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Page content.")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            await document_service.ingest_url(
                url="https://example.com",
                user_id=user_id,
                org_id=org_id,
            )

            document_service.storage_manager.save_bytes.assert_awaited_once()
            call_args = document_service.storage_manager.save_bytes.call_args
            # Content should be UTF-8 encoded text
            assert isinstance(call_args.kwargs.get("content") or call_args[0][0], bytes)

    @pytest.mark.asyncio
    async def test_ingest_url_enforces_document_quota(
        self, document_service, org_id, user_id,
    ):
        """Raises ValidationError when document quota is exceeded."""
        from app.platform.exceptions import ValidationError

        with patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 5, "max_upload_size_mb": 50}
            )
            # Stats show we're at the limit
            document_service.document_repo.get_stats = AsyncMock(return_value={
                "total_documents": 5,
                "total_chunks": 100,
                "total_size_bytes": 1024 * 1024,
                "by_status": {},
                "by_file_type": {},
                "processing_queue_size": 0,
                "avg_chunks_per_document": 20,
            })

            with pytest.raises(ValidationError):
                await document_service.ingest_url(
                    url="https://example.com",
                    user_id=user_id,
                    org_id=org_id,
                )

    @pytest.mark.asyncio
    async def test_ingest_url_uses_provided_title(
        self, document_service, org_id, user_id,
    ):
        """User-provided title is used when given."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Content")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            doc = await document_service.ingest_url(
                url="https://example.com/long-article",
                user_id=user_id,
                org_id=org_id,
                title="My Custom Title",
            )

            assert doc.title == "My Custom Title"

    @pytest.mark.asyncio
    async def test_ingest_url_auto_generates_title(
        self, document_service, org_id, user_id,
    ):
        """Title is auto-generated from URL when not provided."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Content")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            doc = await document_service.ingest_url(
                url="https://example.com/my-article",
                user_id=user_id,
                org_id=org_id,
            )

            # Title should be derived from URL, not None
            assert doc.title is not None
            assert len(doc.title) > 0

    @pytest.mark.asyncio
    async def test_ingest_url_handles_extraction_failure(
        self, document_service, org_id, user_id,
    ):
        """Raises ProcessingError when URL extraction fails."""
        from app.platform.exceptions import ProcessingError

        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(side_effect=Exception("Connection refused"))

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(ProcessingError):
                await document_service.ingest_url(
                    url="https://unreachable.example.com",
                    user_id=user_id,
                    org_id=org_id,
                )

    @pytest.mark.asyncio
    async def test_ingest_url_sends_user_agent_header(
        self, document_service, org_id, user_id,
    ):
        """httpx.AsyncClient is created with a browser-like User-Agent header."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Page content.")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            await document_service.ingest_url(
                url="https://en.wikipedia.org/wiki/Python",
                user_id=user_id,
                org_id=org_id,
            )

            # Verify httpx.AsyncClient was called with headers containing User-Agent
            call_kwargs = mock_client_cls.call_args.kwargs
            headers = call_kwargs.get("headers", {})
            assert "User-Agent" in headers, "httpx.AsyncClient must include User-Agent header"
            assert "Mozilla" in headers["User-Agent"], "User-Agent should be a browser-like string"

    @pytest.mark.asyncio
    async def test_ingest_url_403_returns_friendly_error(
        self, document_service, org_id, user_id,
    ):
        """403 response produces user-friendly 'blocked access' message, not raw exception."""
        from app.platform.exceptions import ProcessingError
        import httpx

        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(
            side_effect=Exception("url_non_success_status code=403 url=https://example.com")
        )

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(ProcessingError, match="blocked access"):
                await document_service.ingest_url(
                    url="https://example.com",
                    user_id=user_id,
                    org_id=org_id,
                )

    @pytest.mark.asyncio
    async def test_ingest_url_404_returns_friendly_error(
        self, document_service, org_id, user_id,
    ):
        """404 response produces 'Page not found' message."""
        from app.platform.exceptions import ProcessingError

        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(
            side_effect=Exception("url_non_success_status code=404 url=https://example.com/missing")
        )

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(ProcessingError, match="Page not found"):
                await document_service.ingest_url(
                    url="https://example.com/missing",
                    user_id=user_id,
                    org_id=org_id,
                )

    @pytest.mark.asyncio
    async def test_ingest_url_timeout_returns_friendly_error(
        self, document_service, org_id, user_id,
    ):
        """Timeout produces 'took too long' message."""
        from app.platform.exceptions import ProcessingError
        import httpx

        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(
            side_effect=httpx.TimeoutException("Connection timed out")
        )

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(ProcessingError, match="took too long"):
                await document_service.ingest_url(
                    url="https://slow-site.example.com",
                    user_id=user_id,
                    org_id=org_id,
                )

    @pytest.mark.asyncio
    async def test_ingest_url_empty_content_returns_friendly_error(
        self, document_service, org_id, user_id,
    ):
        """Empty extraction produces 'No readable text' message."""
        from app.platform.exceptions import ProcessingError

        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="   ")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(ProcessingError, match="No readable text"):
                await document_service.ingest_url(
                    url="https://empty-page.example.com",
                    user_id=user_id,
                    org_id=org_id,
                )

    @pytest.mark.asyncio
    async def test_ingest_url_no_raw_exception_leaked(
        self, document_service, org_id, user_id,
    ):
        """Error messages never contain Python tracebacks or raw exception details."""
        from app.platform.exceptions import ProcessingError

        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(
            side_effect=Exception("ConnectionRefusedError: [Errno 111] Connection refused to host=10.0.0.1")
        )

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            with pytest.raises(ProcessingError) as exc_info:
                await document_service.ingest_url(
                    url="https://broken.example.com",
                    user_id=user_id,
                    org_id=org_id,
                )

            error_msg = str(exc_info.value)
            # Should NOT contain raw exception details
            assert "ConnectionRefusedError" not in error_msg
            assert "Errno" not in error_msg
            assert "Traceback" not in error_msg
            assert "10.0.0.1" not in error_msg

    @pytest.mark.asyncio
    async def test_ingest_url_emits_document_uploaded_event(
        self, document_service, org_id, user_id,
    ):
        """DocumentUploaded event is emitted after ingestion."""
        mock_extractor = AsyncMock()
        mock_extractor.extract = AsyncMock(return_value="Content")

        with patch(
            "app.features.agents.extractors.url_extractor.URLTextExtractor",
            return_value=mock_extractor,
        ), patch(
            "httpx.AsyncClient"
        ) as mock_client_cls, patch(
            "app.identity.billing.dependencies.get_tier_context_async"
        ) as mock_tier:
            mock_tier.return_value = MagicMock(
                quotas={"max_documents": 100, "max_upload_size_mb": 50}
            )
            mock_client = AsyncMock()
            mock_client_cls.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

            await document_service.ingest_url(
                url="https://example.com",
                user_id=user_id,
                org_id=org_id,
            )

            document_service.event_bus.publish.assert_called_once()
