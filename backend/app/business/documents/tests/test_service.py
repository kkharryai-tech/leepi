"""
Tests for document service.

Tests business logic with mocked dependencies.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from uuid import uuid4
from io import BytesIO

from fastapi import UploadFile

from app.platform.exceptions import NotFoundError, ValidationError, ConflictError
from app.platform.exceptions.base import TierLimitError
from app.business.documents.service import DocumentService
from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
)
from app.business.documents.schemas import (
    DocumentUploadRequest,
    DocumentUpdateRequest,
    DocumentListRequest,
    ChunkingConfigRequest,
    ReprocessRequest,
    CollectionCreateRequest,
    TagCreateRequest,
)
from app.business.documents.processors import ExtractedContent
from app.business.documents.chunking import ChunkResult
from app.business.documents.events import (
    DocumentUploaded,
    DocumentProcessed,
    DocumentDeleted,
    CollectionCreated,
    FolderCreated,
    TagCreated,
)


class TestDocumentServiceUpload:
    """Tests for document upload functionality."""

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_success(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        mock_storage_manager,
        mock_tag_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test successful document upload."""
        # Mock tier context to avoid DB access through mock session
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.FREE,
            quotas=TIER_QUOTAS[SubscriptionTier.FREE],
        )

        # Setup mocks
        file_content = b"Test file content"
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.txt"
        mock_file.content_type = "text/plain"
        mock_file.read = AsyncMock(return_value=file_content)

        mock_storage_manager.save_bytes = AsyncMock(
            return_value=("documents/test.txt", MagicMock(size=len(file_content)))
        )

        created_doc = Document(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            title="test",
            filename="test.txt",
            file_type="txt",
            file_size=len(file_content),
            mime_type="text/plain",
            storage_path="documents/test.txt",
            status=DocumentStatus.PENDING,
        )
        mock_document_repo.create = AsyncMock(return_value=created_doc)

        # Mock get_stats for quota check inside upload()
        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0,
            "total_chunks": 0,
            "total_size_bytes": 0,
            "by_status": {},
            "by_file_type": {},
            "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        # Content hash dedup — no existing duplicate
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        # Empty tags list
        request = DocumentUploadRequest(title="Test Document")

        # Execute
        result = await document_service.upload(
            file=mock_file,
            request=request,
            user_id=user_id,
            org_id=org_id,
        )

        # Verify
        assert result.id == created_doc.id
        assert result.title == "Test Document" or result.title == "test"
        mock_document_repo.create.assert_called_once()
        mock_storage_manager.save_bytes.assert_called_once()
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_upload_unsupported_file_type(
        self,
        document_service,
        org_id,
        user_id,
    ):
        """Test upload with unsupported file type."""
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.exe"
        mock_file.read = AsyncMock(return_value=b"content")

        request = DocumentUploadRequest()

        with pytest.raises(ValidationError) as exc_info:
            await document_service.upload(
                file=mock_file,
                request=request,
                user_id=user_id,
                org_id=org_id,
            )

        assert "Unsupported file type" in str(exc_info.value)


class TestDocumentServiceGet:
    """Tests for document retrieval functionality."""

    @pytest.mark.asyncio
    async def test_get_existing_document(
        self,
        document_service,
        mock_document_repo,
        sample_document,
        org_id,
    ):
        """Test getting an existing document."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)

        result = await document_service.get(sample_document.id, org_id)

        assert result.id == sample_document.id
        mock_document_repo.get_by_id.assert_called_once_with(
            sample_document.id, org_id
        )

    @pytest.mark.asyncio
    async def test_get_nonexistent_document(
        self,
        document_service,
        mock_document_repo,
        org_id,
    ):
        """Test getting a nonexistent document."""
        mock_document_repo.get_by_id = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await document_service.get("nonexistent-id", org_id)


class TestDocumentServiceList:
    """Tests for document listing functionality."""

    @pytest.mark.asyncio
    async def test_list_documents(
        self,
        document_service,
        mock_document_repo,
        sample_document,
        org_id,
    ):
        """Test listing documents."""
        mock_document_repo.list = AsyncMock(return_value=([sample_document], 1))

        filters = DocumentListRequest(page=1, page_size=20)
        documents, total = await document_service.list(org_id, filters)

        assert len(documents) == 1
        assert total == 1
        mock_document_repo.list.assert_called_once()


class TestDocumentServiceUpdate:
    """Tests for document update functionality."""

    @pytest.mark.asyncio
    async def test_update_document_title(
        self,
        document_service,
        mock_document_repo,
        sample_document,
        org_id,
        user_id,
    ):
        """Test updating document title."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.update = AsyncMock(return_value=sample_document)

        request = DocumentUpdateRequest(title="New Title")
        result = await document_service.update(
            document_id=sample_document.id,
            request=request,
            user_id=user_id,
            org_id=org_id,
        )

        assert result.title == "New Title"
        mock_document_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_nonexistent_document(
        self,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """Test updating a nonexistent document."""
        mock_document_repo.get_by_id = AsyncMock(return_value=None)

        request = DocumentUpdateRequest(title="New Title")

        with pytest.raises(NotFoundError):
            await document_service.update(
                document_id="nonexistent-id",
                request=request,
                user_id=user_id,
                org_id=org_id,
            )


class TestDocumentServiceDelete:
    """Tests for document deletion functionality."""

    @pytest.mark.asyncio
    async def test_delete_document(
        self,
        document_service,
        mock_document_repo,
        mock_event_bus,
        sample_document,
        org_id,
        user_id,
    ):
        """Test deleting a document."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.soft_delete = AsyncMock(return_value=True)

        await document_service.delete(
            document_id=sample_document.id,
            user_id=user_id,
            org_id=org_id,
        )

        mock_document_repo.soft_delete.assert_called_once_with(
            sample_document.id, org_id, user_id
        )
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_delete_nonexistent_document(
        self,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """Test deleting a nonexistent document."""
        mock_document_repo.get_by_id = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await document_service.delete(
                document_id="nonexistent-id",
                user_id=user_id,
                org_id=org_id,
            )

    @pytest.mark.asyncio
    async def test_bulk_delete(
        self,
        document_service,
        mock_document_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test bulk deleting documents."""
        mock_document_repo.bulk_soft_delete = AsyncMock(return_value=3)

        document_ids = ["doc-1", "doc-2", "doc-3"]
        result = await document_service.bulk_delete(
            document_ids=document_ids,
            user_id=user_id,
            org_id=org_id,
        )

        assert result == 3
        mock_document_repo.bulk_soft_delete.assert_called_once()


class TestDocumentServiceProcess:
    """Tests for document processing functionality."""

    @pytest.mark.asyncio
    async def test_process_document(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_storage_manager,
        mock_processor_factory,
        mock_chunker_factory,
        mock_event_bus,
        sample_document,
        sample_extracted_content,
        org_id,
    ):
        """Test processing a document."""
        from pathlib import Path
        import tempfile

        # Setup mocks
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.update = AsyncMock(return_value=sample_document)

        # Create temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"Test content")
            temp_path = Path(f.name)

        mock_storage_manager.get_temp_path = AsyncMock(return_value=(temp_path, True))

        # Mock processor
        mock_processor = AsyncMock()
        mock_processor.extract = AsyncMock(return_value=sample_extracted_content)
        mock_processor_factory.get_processor = MagicMock(return_value=mock_processor)

        mock_chunk_repo.delete_by_document = AsyncMock(return_value=0)
        mock_chunk_repo.create_many = AsyncMock(return_value=[])

        # Execute
        await document_service.process(
            document_id=sample_document.id,
            org_id=org_id,
        )

        # Verify extraction and chunk storage
        mock_processor.extract.assert_called_once()
        mock_chunk_repo.delete_by_document.assert_called_once()
        mock_document_repo.update.assert_called()

        # Cleanup - only if file still exists (service may have deleted it)
        if temp_path.exists():
            temp_path.unlink()


class TestDocumentServiceCollections:
    """Tests for collection management functionality."""

    @pytest.mark.asyncio
    async def test_create_collection(
        self,
        document_service,
        mock_collection_repo,
        mock_event_bus,
        sample_collection,
        org_id,
        user_id,
    ):
        """Test creating a collection sets hierarchy fields."""
        mock_collection_repo.get_by_name = AsyncMock(return_value=None)
        mock_collection_repo.create = AsyncMock(return_value=sample_collection)

        request = CollectionCreateRequest(
            name="Test Collection",
            description="A test collection",
        )

        result = await document_service.create_collection(
            request=request,
            user_id=user_id,
            org_id=org_id,
        )

        assert result.name == sample_collection.name
        assert result.depth == 0
        assert result.path == ""
        mock_collection_repo.create.assert_called_once()
        # Verify FolderCreated event is published
        mock_event_bus.publish.assert_called()
        event = mock_event_bus.publish.call_args[0][0]
        assert isinstance(event, FolderCreated)

    @pytest.mark.asyncio
    async def test_create_collection_with_parent(
        self,
        document_service,
        mock_collection_repo,
        mock_event_bus,
        sample_collection,
        org_id,
        user_id,
    ):
        """Test creating a nested collection with parent_id."""
        # Parent folder
        parent = DocumentCollection(
            id="parent-id-123",
            org_id=org_id,
            created_by_id=user_id,
            owner_id=user_id,
            name="Parent Folder",
            path="",
            depth=0,
            folder_type="custom",
            created_at=sample_collection.created_at,
            updated_at=sample_collection.updated_at,
        )

        # Child folder (returned by create)
        child = DocumentCollection(
            id="child-id-456",
            org_id=org_id,
            created_by_id=user_id,
            owner_id=user_id,
            name="Child Folder",
            parent_id="parent-id-123",
            path="parent-id-123",
            depth=1,
            folder_type="custom",
            created_at=sample_collection.created_at,
            updated_at=sample_collection.updated_at,
        )

        mock_collection_repo.get_by_name = AsyncMock(return_value=None)
        mock_collection_repo.get_by_id = AsyncMock(return_value=parent)
        mock_collection_repo.create = AsyncMock(return_value=child)

        request = CollectionCreateRequest(
            name="Child Folder",
            parent_id="parent-id-123",
        )

        result = await document_service.create_collection(
            request=request,
            user_id=user_id,
            org_id=org_id,
        )

        assert result.parent_id == "parent-id-123"
        assert result.depth == 1
        assert result.path == "parent-id-123"

        # Verify the created collection passed to repo has correct hierarchy
        created_arg = mock_collection_repo.create.call_args[0][0]
        assert created_arg.parent_id == "parent-id-123"
        assert created_arg.depth == 1
        assert created_arg.path == "parent-id-123"

    @pytest.mark.asyncio
    async def test_create_collection_with_invalid_parent(
        self,
        document_service,
        mock_collection_repo,
        org_id,
        user_id,
    ):
        """Test creating a collection with non-existent parent_id raises NotFoundError."""
        mock_collection_repo.get_by_name = AsyncMock(return_value=None)
        mock_collection_repo.get_by_id = AsyncMock(return_value=None)

        request = CollectionCreateRequest(
            name="Orphan Folder",
            parent_id="non-existent-parent",
        )

        with pytest.raises(NotFoundError):
            await document_service.create_collection(
                request=request,
                user_id=user_id,
                org_id=org_id,
            )

    @pytest.mark.asyncio
    async def test_create_collection_duplicate_name(
        self,
        document_service,
        mock_collection_repo,
        sample_collection,
        org_id,
        user_id,
    ):
        """Test creating a collection with duplicate name."""
        mock_collection_repo.get_by_name = AsyncMock(return_value=sample_collection)

        request = CollectionCreateRequest(name="Test Collection")

        with pytest.raises(ConflictError):
            await document_service.create_collection(
                request=request,
                user_id=user_id,
                org_id=org_id,
            )

    @pytest.mark.asyncio
    async def test_list_collections(
        self,
        document_service,
        mock_collection_repo,
        sample_collection,
        org_id,
    ):
        """Test listing collections."""
        mock_collection_repo.list = AsyncMock(return_value=([sample_collection], 1))

        collections, total = await document_service.list_collections(org_id)

        assert len(collections) == 1
        assert total == 1


class TestDocumentServiceTags:
    """Tests for tag management functionality."""

    @pytest.mark.asyncio
    async def test_create_tag(
        self,
        document_service,
        mock_tag_repo,
        mock_event_bus,
        sample_tag,
        org_id,
        user_id,
    ):
        """Test creating a tag."""
        mock_tag_repo.get_by_name = AsyncMock(return_value=None)
        mock_tag_repo.create = AsyncMock(return_value=sample_tag)

        request = TagCreateRequest(name="test-tag")

        result = await document_service.create_tag(
            request=request,
            user_id=user_id,
            org_id=org_id,
        )

        assert result.name == sample_tag.name
        mock_tag_repo.create.assert_called_once()
        mock_event_bus.publish.assert_called()

    @pytest.mark.asyncio
    async def test_create_tag_duplicate_name(
        self,
        document_service,
        mock_tag_repo,
        sample_tag,
        org_id,
        user_id,
    ):
        """Test creating a tag with duplicate name."""
        mock_tag_repo.get_by_name = AsyncMock(return_value=sample_tag)

        request = TagCreateRequest(name="test-tag")

        with pytest.raises(ConflictError):
            await document_service.create_tag(
                request=request,
                user_id=user_id,
                org_id=org_id,
            )

    @pytest.mark.asyncio
    async def test_list_tags(
        self,
        document_service,
        mock_tag_repo,
        sample_tag,
        org_id,
    ):
        """Test listing tags."""
        mock_tag_repo.list = AsyncMock(return_value=[sample_tag])

        tags = await document_service.list_tags(org_id)

        assert len(tags) == 1


class TestDocumentServiceReprocess:
    """Tests for document reprocessing functionality."""

    @pytest.mark.asyncio
    async def test_reprocess_expires_session_before_processing(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_event_bus,
        processed_document,
        org_id,
        user_id,
    ):
        """Test that reprocess expires session objects before calling process.

        This prevents 'Instance has been deleted' errors when process()
        tries to delete chunks that were loaded into the session earlier.
        """
        mock_document_repo.get_by_id = AsyncMock(return_value=processed_document)
        mock_chunk_repo.count_by_document = AsyncMock(return_value=2)

        # Track that expire_all is called before process
        call_order = []
        mock_document_repo.session.expire_all = MagicMock(
            side_effect=lambda: call_order.append("expire_all")
        )

        # Mock process to track call order
        original_process = document_service.process
        document_service.process = AsyncMock(
            side_effect=lambda *a, **kw: call_order.append("process")
        )

        request = ReprocessRequest(force=True)
        await document_service.reprocess(
            document_id=processed_document.id,
            request=request,
            user_id=user_id,
            org_id=org_id,
        )

        # expire_all must be called before process
        assert call_order == ["expire_all", "process"]

        # Restore
        document_service.process = original_process

    @pytest.mark.asyncio
    async def test_reprocess_not_forced_raises_on_completed(
        self,
        document_service,
        mock_document_repo,
        processed_document,
        org_id,
        user_id,
    ):
        """Test that reprocessing a completed document without force raises."""
        mock_document_repo.get_by_id = AsyncMock(return_value=processed_document)

        request = ReprocessRequest(force=False)
        with pytest.raises(ValidationError, match="already processed"):
            await document_service.reprocess(
                document_id=processed_document.id,
                request=request,
                user_id=user_id,
                org_id=org_id,
            )

    @pytest.mark.asyncio
    async def test_reprocess_not_found(
        self,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """Test that reprocessing a non-existent document raises NotFoundError."""
        mock_document_repo.get_by_id = AsyncMock(return_value=None)

        request = ReprocessRequest(force=True)
        with pytest.raises(NotFoundError):
            await document_service.reprocess(
                document_id="nonexistent",
                request=request,
                user_id=user_id,
                org_id=org_id,
            )


class TestDocumentServiceStats:
    """Tests for statistics functionality."""

    @pytest.mark.asyncio
    async def test_get_stats(
        self,
        document_service,
        mock_document_repo,
        org_id,
    ):
        """Test getting document statistics."""
        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 100,
            "total_chunks": 1000,
            "total_size_bytes": 1024 * 1024,
            "by_status": {"completed": 80, "pending": 20},
            "by_file_type": {"pdf": 50, "txt": 50},
            "processing_queue_size": 5,
            "avg_chunks_per_document": 10.0,
        })

        result = await document_service.get_stats(org_id)

        assert result.total_documents == 100
        assert result.total_chunks == 1000
        assert result.processing_queue_size == 5


class TestDocumentServiceAudioVideoTierEnforcement:
    """Tests for audio/video upload tier enforcement.

    Quotas `enable_audio_transcription` and `enable_video_processing` must be
    checked at the upload boundary to prevent free users from uploading media.
    """

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_audio_blocked_on_free_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        mock_storage_manager,
        org_id,
        user_id,
    ):
        """FREE tier users cannot upload audio files."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.FREE,
            quotas=TIER_QUOTAS[SubscriptionTier.FREE],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "interview.mp3"
        mock_file.content_type = "audio/mpeg"
        mock_file.read = AsyncMock(return_value=b"\xff\xfb\x90\x00" + b"\x00" * 100)

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        request = DocumentUploadRequest()

        with pytest.raises(TierLimitError, match="Audio uploads require the Starter plan"):
            await document_service.upload(
                file=mock_file, request=request,
                user_id=user_id, org_id=org_id,
            )

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_audio_allowed_on_starter_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        mock_storage_manager,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """STARTER tier users can upload audio files."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.STARTER,
            quotas=TIER_QUOTAS[SubscriptionTier.STARTER],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "interview.mp3"
        mock_file.content_type = "audio/mpeg"
        mock_file.read = AsyncMock(return_value=b"\xff\xfb\x90\x00" + b"\x00" * 100)

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)
        mock_document_repo.create = AsyncMock(side_effect=lambda doc: doc)

        mock_storage_manager.save_bytes = AsyncMock(
            return_value=("documents/interview.mp3", MagicMock(size=104))
        )

        request = DocumentUploadRequest()

        # Should NOT raise — audio allowed on Starter
        result = await document_service.upload(
            file=mock_file, request=request,
            user_id=user_id, org_id=org_id,
        )
        assert result is not None

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_video_blocked_on_free_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """FREE tier users cannot upload video files."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.FREE,
            quotas=TIER_QUOTAS[SubscriptionTier.FREE],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "lecture.mp4"
        mock_file.content_type = "video/mp4"
        # MP4 ftyp magic bytes
        mock_file.read = AsyncMock(
            return_value=b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100
        )

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        request = DocumentUploadRequest()

        with pytest.raises(TierLimitError, match="Video uploads require the Pro plan"):
            await document_service.upload(
                file=mock_file, request=request,
                user_id=user_id, org_id=org_id,
            )

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_video_blocked_on_starter_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """STARTER tier users cannot upload video files (requires PRO+)."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.STARTER,
            quotas=TIER_QUOTAS[SubscriptionTier.STARTER],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "lecture.mp4"
        mock_file.content_type = "video/mp4"
        mock_file.read = AsyncMock(
            return_value=b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100
        )

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        request = DocumentUploadRequest()

        with pytest.raises(TierLimitError, match="Video uploads require the Pro plan"):
            await document_service.upload(
                file=mock_file, request=request,
                user_id=user_id, org_id=org_id,
            )

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_video_allowed_on_pro_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        mock_storage_manager,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """PRO tier users can upload video files."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.PRO,
            quotas=TIER_QUOTAS[SubscriptionTier.PRO],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "lecture.mp4"
        mock_file.content_type = "video/mp4"
        mock_file.read = AsyncMock(
            return_value=b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100
        )

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)
        mock_document_repo.create = AsyncMock(side_effect=lambda doc: doc)

        mock_storage_manager.save_bytes = AsyncMock(
            return_value=("documents/lecture.mp4", MagicMock(size=108))
        )

        request = DocumentUploadRequest()

        # Should NOT raise — video allowed on Pro
        result = await document_service.upload(
            file=mock_file, request=request,
            user_id=user_id, org_id=org_id,
        )
        assert result is not None

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_image_blocked_on_free_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """FREE tier users cannot upload image files (requires vision captioning)."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.FREE,
            quotas=TIER_QUOTAS[SubscriptionTier.FREE],
        )

        # Minimal 1x1 PNG file (valid magic bytes)
        png_magic = (
            b"\x89PNG\r\n\x1a\n"  # PNG signature
            b"\x00\x00\x00\rIHDR"  # IHDR chunk
            b"\x00\x00\x00\x01\x00\x00\x00\x01"  # 1x1
            b"\x08\x02\x00\x00\x00"  # 8-bit RGB
            b"\x90wS\xde"  # CRC
        )
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "screenshot.png"
        mock_file.content_type = "image/png"
        mock_file.read = AsyncMock(return_value=png_magic + b"\x00" * 50)

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        request = DocumentUploadRequest()

        with pytest.raises(TierLimitError, match="Image uploads require the Starter plan") as exc_info:
            await document_service.upload(
                file=mock_file, request=request,
                user_id=user_id, org_id=org_id,
            )
        assert exc_info.value.details["required_tier"] == "starter"
        assert exc_info.value.details["feature"] == "vision_captioning"

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_image_allowed_on_starter_tier(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        mock_storage_manager,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """STARTER tier users can upload image files."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.STARTER,
            quotas=TIER_QUOTAS[SubscriptionTier.STARTER],
        )

        png_magic = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00"
            b"\x90wS\xde"
        )
        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "screenshot.png"
        mock_file.content_type = "image/png"
        mock_file.read = AsyncMock(return_value=png_magic + b"\x00" * 50)

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)
        mock_document_repo.create = AsyncMock(side_effect=lambda doc: doc)

        mock_storage_manager.save_bytes = AsyncMock(
            return_value=("documents/screenshot.png", MagicMock(size=83))
        )

        request = DocumentUploadRequest()

        # Should NOT raise — images allowed on Starter
        result = await document_service.upload(
            file=mock_file, request=request,
            user_id=user_id, org_id=org_id,
        )
        assert result is not None

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_document_limit_raises_tier_limit_error(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """Hitting the document limit raises TierLimitError with upgrade info."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.FREE,
            quotas=TIER_QUOTAS[SubscriptionTier.FREE],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.txt"
        mock_file.content_type = "text/plain"
        mock_file.read = AsyncMock(return_value=b"Hello world")

        # At the document limit
        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 10, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        request = DocumentUploadRequest()

        with pytest.raises(TierLimitError, match="10-document limit") as exc_info:
            await document_service.upload(
                file=mock_file, request=request,
                user_id=user_id, org_id=org_id,
            )
        assert exc_info.value.details["required_tier"] == "starter"
        assert exc_info.value.details["feature"] == "unlimited_documents"


class TestDocumentServiceStorageFailure:
    """Tests for storage failure error handling."""

    @pytest.mark.asyncio
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_storage_failure_returns_processing_error(
        self,
        mock_tier_ctx,
        document_service,
        mock_document_repo,
        mock_storage_manager,
        org_id,
        user_id,
    ):
        """Storage save failure raises ProcessingError with user-friendly message."""
        from app.platform.exceptions import ProcessingError
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.FREE,
            quotas=TIER_QUOTAS[SubscriptionTier.FREE],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test.txt"
        mock_file.content_type = "text/plain"
        mock_file.read = AsyncMock(return_value=b"Test content")

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 0, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)

        # Simulate storage failure
        mock_storage_manager.save_bytes = AsyncMock(
            side_effect=Exception("S3 bucket connection timeout")
        )

        request = DocumentUploadRequest()

        with pytest.raises(ProcessingError, match="Failed to save file"):
            await document_service.upload(
                file=mock_file, request=request,
                user_id=user_id, org_id=org_id,
            )


class TestMoveDocumentToFolder:
    """Tests for move_document_to_folder."""

    @pytest.mark.asyncio
    async def test_move_document_to_folder_success(
        self,
        document_service,
        mock_document_repo,
        mock_collection_repo,
        mock_chunk_repo,
        mock_event_bus,
        sample_document,
        sample_collection,
        org_id,
        user_id,
    ):
        """Move document to a valid folder updates folder_id."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_collection_repo.get_by_id = AsyncMock(return_value=sample_collection)
        mock_document_repo.update = AsyncMock(return_value=sample_document)
        mock_chunk_repo.get_by_document = AsyncMock(return_value=([], 0))

        result = await document_service.move_document_to_folder(
            document_id=sample_document.id,
            new_folder_id=sample_collection.id,
            user_id=user_id,
            org_id=org_id,
        )

        assert result is not None
        assert sample_document.folder_id == sample_collection.id
        mock_document_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_move_document_to_root_sets_folder_id_null(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_event_bus,
        sample_document,
        org_id,
        user_id,
    ):
        """Move document to root (folder_id=None) sets folder_id=NULL."""
        sample_document.folder_id = "old-folder-id"
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.update = AsyncMock(return_value=sample_document)
        mock_chunk_repo.get_by_document = AsyncMock(return_value=([], 0))

        result = await document_service.move_document_to_folder(
            document_id=sample_document.id,
            new_folder_id=None,
            user_id=user_id,
            org_id=org_id,
        )

        assert result is not None
        assert sample_document.folder_id is None
        mock_document_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_move_document_not_found_raises(
        self,
        document_service,
        mock_document_repo,
        org_id,
        user_id,
    ):
        """Move non-existent document raises NotFoundError."""
        mock_document_repo.get_by_id = AsyncMock(return_value=None)

        with pytest.raises(NotFoundError):
            await document_service.move_document_to_folder(
                document_id="nonexistent",
                new_folder_id="some-folder",
                user_id=user_id,
                org_id=org_id,
            )


class TestBulkMoveDocuments:
    """Tests for bulk_move_documents."""

    @pytest.mark.asyncio
    async def test_bulk_move_documents_updates_folder_id_for_all(
        self,
        document_service,
        mock_document_repo,
        mock_collection_repo,
        mock_chunk_repo,
        mock_event_bus,
        sample_collection,
        org_id,
        user_id,
    ):
        """Bulk move updates folder_id for all provided document IDs."""
        doc1 = MagicMock(id="doc-1", folder_id=None, org_id=org_id)
        doc2 = MagicMock(id="doc-2", folder_id=None, org_id=org_id)
        mock_document_repo.get_by_id = AsyncMock(side_effect=[doc1, doc2])
        mock_collection_repo.get_by_id = AsyncMock(return_value=sample_collection)
        mock_document_repo.update = AsyncMock(side_effect=lambda d: d)
        mock_chunk_repo.get_by_document = AsyncMock(return_value=([], 0))

        count = await document_service.bulk_move_documents(
            document_ids=["doc-1", "doc-2"],
            folder_id=sample_collection.id,
            user_id=user_id,
            org_id=org_id,
        )

        assert count == 2
        assert doc1.folder_id == sample_collection.id
        assert doc2.folder_id == sample_collection.id

    @pytest.mark.asyncio
    async def test_bulk_move_documents_to_null_removes_from_folder(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Bulk move to null folder_id removes docs from folder."""
        doc1 = MagicMock(id="doc-1", folder_id="old-folder", org_id=org_id)
        mock_document_repo.get_by_id = AsyncMock(return_value=doc1)
        mock_document_repo.update = AsyncMock(side_effect=lambda d: d)
        mock_chunk_repo.get_by_document = AsyncMock(return_value=([], 0))

        count = await document_service.bulk_move_documents(
            document_ids=["doc-1"],
            folder_id=None,
            user_id=user_id,
            org_id=org_id,
        )

        assert count == 1
        assert doc1.folder_id is None

    @pytest.mark.asyncio
    async def test_bulk_move_documents_validates_org_isolation(
        self,
        document_service,
        mock_document_repo,
        mock_collection_repo,
        mock_chunk_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Bulk move skips docs that don't exist (org isolation)."""
        mock_document_repo.get_by_id = AsyncMock(return_value=None)  # not found = wrong org
        mock_collection_repo.get_by_id = AsyncMock(return_value=MagicMock())

        count = await document_service.bulk_move_documents(
            document_ids=["doc-1", "doc-2"],
            folder_id="some-folder",
            user_id=user_id,
            org_id=org_id,
        )

        assert count == 0


class TestDocumentQuotaCounter:
    """Tests that document upload increments and delete decrements the quota counter."""

    @pytest.mark.asyncio
    @patch("app.identity.billing.repository.UsageQuotaRepository")
    @patch("app.identity.billing.dependencies.get_tier_context_async")
    async def test_upload_increments_document_count(
        self,
        mock_tier_ctx,
        mock_quota_repo_cls,
        document_service,
        mock_document_repo,
        mock_collection_repo,
        mock_storage_manager,
        mock_chunk_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Successful upload should increment documents_count in usage_quotas."""
        from app.identity.billing.quotas.limits import TIER_QUOTAS
        from app.identity.tenants.models import SubscriptionTier

        mock_tier_ctx.return_value = MagicMock(
            tier=SubscriptionTier.BUSINESS,
            quotas=TIER_QUOTAS[SubscriptionTier.BUSINESS],
        )

        mock_file = MagicMock(spec=UploadFile)
        mock_file.filename = "test_quota.txt"
        mock_file.content_type = "text/plain"
        mock_file.read = AsyncMock(return_value=b"Test content for quota tracking")

        mock_document_repo.get_stats = AsyncMock(return_value={
            "total_documents": 5, "total_chunks": 0, "total_size_bytes": 0,
            "by_status": {}, "by_file_type": {}, "processing_queue_size": 0,
            "avg_chunks_per_document": 0.0,
        })
        mock_document_repo.get_by_content_hash = AsyncMock(return_value=None)
        mock_document_repo.create = AsyncMock(return_value=MagicMock(
            id="test-doc-id", folder_id=None, title="test_quota",
        ))
        mock_document_repo.update = AsyncMock()
        mock_collection_repo.get_by_name = AsyncMock(return_value=MagicMock(id="default-folder"))
        mock_collection_repo.add_documents = AsyncMock()
        mock_storage_manager.save_document = AsyncMock(return_value=MagicMock(
            path="test/path", size=30,
        ))
        mock_storage_manager.save_bytes = AsyncMock(return_value=(
            "test/path/test_quota.txt",
            MagicMock(path="test/path/test_quota.txt", size=30),
        ))

        mock_quota_repo = AsyncMock()
        mock_quota_repo.increment_documents = AsyncMock()
        mock_quota_repo_cls.return_value = mock_quota_repo

        request = DocumentUploadRequest()
        await document_service.upload(
            file=mock_file, request=request,
            user_id=user_id, org_id=org_id,
        )

        mock_quota_repo.increment_documents.assert_called_once_with(org_id, 1)

    @pytest.mark.asyncio
    @patch("app.identity.billing.repository.UsageQuotaRepository")
    async def test_delete_decrements_document_count(
        self,
        mock_quota_repo_cls,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_storage_manager,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Successful delete should decrement documents_count in usage_quotas."""
        mock_document = MagicMock(
            id="doc-to-delete", filename="test.txt",
            is_processed=True, storage_path="test/path",
        )
        mock_document_repo.get_by_id = AsyncMock(return_value=mock_document)
        mock_document_repo.soft_delete = AsyncMock(return_value=True)
        mock_chunk_repo.delete_by_document = AsyncMock()
        mock_storage_manager.delete_file = AsyncMock()

        mock_quota_repo = AsyncMock()
        mock_quota_repo.increment_documents = AsyncMock()
        mock_quota_repo_cls.return_value = mock_quota_repo

        await document_service.delete(
            document_id="doc-to-delete",
            user_id=user_id,
            org_id=org_id,
        )

        mock_quota_repo.increment_documents.assert_called_once_with(org_id, -1)
