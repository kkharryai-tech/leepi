"""
Repository layer for documents module.

Provides data access methods for document-related models.
All database operations are isolated here for testability.
"""

from datetime import datetime
from typing import Optional, List, Tuple, Protocol, Dict, Any
from uuid import uuid4
from sqlalchemy import select, update, delete, func, and_, or_, desc, asc
from sqlalchemy.orm import selectinload, joinedload, noload
from sqlalchemy.ext.asyncio import AsyncSession

from app.business.documents.models import (
    Document,
    DocumentChunk,
    DocumentCollection,
    DocumentTag,
    DocumentStatus,
    document_collection_members,
    document_tag_associations,
)
from app.business.documents.schemas import (
    DocumentListRequest,
    SortByEnum,
    SortOrderEnum,
)


# ============================================================================
# Repository Protocols (Interfaces)
# ============================================================================


class IDocumentRepository(Protocol):
    """Protocol for document repository operations."""

    async def create(self, document: Document) -> Document:
        """Create a new document."""
        ...

    async def get_by_id(
        self,
        document_id: str,
        org_id: str,
        include_deleted: bool = False,
    ) -> Optional[Document]:
        """Get document by ID."""
        ...

    async def list(
        self,
        org_id: str,
        filters: DocumentListRequest,
    ) -> Tuple[List[Document], int]:
        """List documents with filters and pagination."""
        ...

    async def update(self, document: Document) -> Document:
        """Update a document."""
        ...

    async def soft_delete(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a document."""
        ...

    async def bulk_soft_delete(
        self,
        document_ids: List[str],
        org_id: str,
        user_id: str,
    ) -> int:
        """Soft delete multiple documents."""
        ...

    async def bulk_soft_delete_all(
        self,
        org_id: str,
        user_id: str,
    ) -> int:
        """Soft delete all documents for an organization."""
        ...

    async def get_stats(self, org_id: str) -> Dict[str, Any]:
        """Get document statistics for an organization."""
        ...

    async def count_by_status(self, org_id: str, status: str) -> int:
        """Count documents by status."""
        ...

    async def get_by_content_hash(self, org_id: str, content_hash: str) -> Optional[Document]:
        """Find a non-deleted document with the same content hash."""
        ...


class IDocumentChunkRepository(Protocol):
    """Protocol for document chunk repository operations."""

    async def create_many(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Create multiple chunks."""
        ...

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentChunk], int]:
        """Get chunks for a document with pagination."""
        ...

    async def delete_by_document(self, document_id: str, org_id: str = "") -> int:
        """Delete all chunks for a document."""
        ...

    async def count_by_document(self, document_id: str, org_id: str = "") -> int:
        """Count chunks for a document."""
        ...

    async def update_embedding(
        self,
        chunk_id: str,
        embedding_id: str,
        embedding_model: str,
    ) -> None:
        """Update chunk embedding reference."""
        ...


class IDocumentCollectionRepository(Protocol):
    """Protocol for document collection repository operations."""

    async def create(self, collection: DocumentCollection) -> DocumentCollection:
        """Create a new collection."""
        ...

    async def get_by_id(
        self,
        collection_id: str,
        org_id: str,
    ) -> Optional[DocumentCollection]:
        """Get collection by ID."""
        ...

    async def get_by_name(
        self,
        name: str,
        org_id: str,
    ) -> Optional[DocumentCollection]:
        """Get collection by name."""
        ...

    async def list(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentCollection], int]:
        """List collections for an organization."""
        ...

    async def update(self, collection: DocumentCollection) -> DocumentCollection:
        """Update a collection."""
        ...

    async def soft_delete(
        self,
        collection_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a collection."""
        ...

    async def add_documents(
        self,
        collection_id: str,
        document_ids: List[str],
        user_id: str,
    ) -> int:
        """Add documents to a collection."""
        ...

    async def remove_documents(
        self,
        collection_id: str,
        document_ids: List[str],
    ) -> int:
        """Remove documents from a collection."""
        ...

    # Folder Hierarchy Methods

    async def get_by_type_and_owner(
        self,
        folder_type: str,
        owner_id: str,
        org_id: str,
    ) -> Optional[DocumentCollection]:
        """Get collection by type and owner."""
        ...

    async def get_tree_by_owner(
        self,
        owner_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """Get root folders owned by user with children eager-loaded."""
        ...

    async def get_children(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """Get direct child folders."""
        ...

    async def get_descendants(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """Get all descendants of a folder."""
        ...

    async def get_folders_by_owner(
        self,
        owner_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """Get all folders owned by a user (not just root folders)."""
        ...


class IDocumentTagRepository(Protocol):
    """Protocol for document tag repository operations."""

    async def create(self, tag: DocumentTag) -> DocumentTag:
        """Create a new tag."""
        ...

    async def get_by_id(
        self,
        tag_id: str,
        org_id: str,
    ) -> Optional[DocumentTag]:
        """Get tag by ID."""
        ...

    async def get_by_name(
        self,
        name: str,
        org_id: str,
    ) -> Optional[DocumentTag]:
        """Get tag by name."""
        ...

    async def get_or_create(
        self,
        name: str,
        org_id: str,
        created_by_id: Optional[str] = None,
    ) -> Tuple[DocumentTag, bool]:
        """Get existing tag or create new one. Returns (tag, created)."""
        ...

    async def list(self, org_id: str) -> List[DocumentTag]:
        """List all tags for an organization."""
        ...

    async def delete(self, tag_id: str, org_id: str) -> bool:
        """Delete a tag."""
        ...

    async def add_to_document(
        self,
        tag_id: str,
        document_id: str,
    ) -> bool:
        """Add a tag to a document."""
        ...

    async def remove_from_document(
        self,
        tag_id: str,
        document_id: str,
    ) -> bool:
        """Remove a tag from a document."""
        ...


# ============================================================================
# Repository Implementations
# ============================================================================


class DocumentRepository:
    """SQLAlchemy implementation of document repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, document: Document) -> Document:
        """Create a new document."""
        self.session.add(document)
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def get_by_id(
        self,
        document_id: str,
        org_id: str,
        include_deleted: bool = False,
    ) -> Optional[Document]:
        """Get document by ID with optional soft-deleted documents."""
        conditions = [
            Document.id == document_id,
            Document.org_id == org_id,
        ]
        if not include_deleted:
            conditions.append(Document.is_deleted == False)

        result = await self.session.execute(
            select(Document)
            .options(
                selectinload(Document.tags),
                selectinload(Document.collections),
                selectinload(Document.folder),  # Eager load folder for Qdrant metadata
            )
            .where(and_(*conditions))
        )
        return result.scalar_one_or_none()

    async def count_by_ids_and_org(
        self,
        document_ids: list,
        org_id: str,
    ) -> int:
        """Count documents matching the given IDs within an organization.

        Used by agent orchestrator to validate document ownership before
        running workflows. Excludes soft-deleted documents.

        Args:
            document_ids: List of document IDs to check.
            org_id: Organization ID for tenant isolation.

        Returns:
            Number of matching, non-deleted documents.
        """
        if not document_ids:
            return 0

        stmt = select(func.count(Document.id)).where(
            Document.id.in_(document_ids),
            Document.org_id == org_id,
            Document.is_deleted == False,  # noqa: E712
        )
        result = await self.session.execute(stmt)
        return result.scalar_one()

    async def get_metadata_by_ids(
        self,
        document_ids: list,
        org_id: str,
    ) -> List[Dict[str, Any]]:
        """Get lightweight metadata for documents by IDs.

        Returns id, title, auto_summary, document_type, file_type for
        each matching document. Used by RAG positional fallback to inject
        document context when vector search returns 0 results.

        Args:
            document_ids: List of document IDs to fetch.
            org_id: Organization ID for tenant isolation.

        Returns:
            List of dicts with document metadata.
        """
        if not document_ids:
            return []

        stmt = select(
            Document.id,
            Document.title,
            Document.auto_summary,
            Document.document_type,
            Document.file_type,
            Document.page_count,
            Document.word_count,
            Document.detected_vertical,
        ).where(
            Document.id.in_(document_ids),
            Document.org_id == org_id,
            Document.is_deleted == False,  # noqa: E712
        )
        result = await self.session.execute(stmt)
        return [dict(row._mapping) for row in result.all()]

    async def list(
        self,
        org_id: str,
        filters: DocumentListRequest,
    ) -> Tuple[List[Document], int]:
        """List documents with filters and pagination."""
        # Base query conditions
        conditions = [
            Document.org_id == org_id,
            Document.is_deleted == False,
        ]

        # Apply filters
        if filters.status:
            conditions.append(Document.status == filters.status.value)

        if filters.file_type:
            conditions.append(Document.file_type == filters.file_type)

        if filters.search:
            search_term = f"%{filters.search}%"
            conditions.append(Document.title.ilike(search_term))

        if filters.exclude_user_id:
            conditions.append(Document.created_by_id != filters.exclude_user_id)

        # Build base query
        base_query = select(Document).where(and_(*conditions))

        # Filter by collection
        if filters.collection_id:
            base_query = base_query.join(
                document_collection_members,
                Document.id == document_collection_members.c.document_id,
            ).where(
                document_collection_members.c.collection_id == filters.collection_id
            )

        # Filter by tag
        if filters.tag:
            base_query = base_query.join(
                document_tag_associations,
                Document.id == document_tag_associations.c.document_id,
            ).join(
                DocumentTag,
                document_tag_associations.c.tag_id == DocumentTag.id,
            ).where(
                DocumentTag.name == filters.tag
            )

        # Get total count
        count_query = select(func.count()).select_from(base_query.subquery())
        total_result = await self.session.execute(count_query)
        total = total_result.scalar() or 0

        # Apply sorting
        sort_column = {
            SortByEnum.CREATED_AT: Document.created_at,
            SortByEnum.UPDATED_AT: Document.updated_at,
            SortByEnum.TITLE: Document.title,
            SortByEnum.FILE_SIZE: Document.file_size,
        }.get(filters.sort_by, Document.created_at)

        if filters.sort_order == SortOrderEnum.DESC:
            base_query = base_query.order_by(desc(sort_column))
        else:
            base_query = base_query.order_by(asc(sort_column))

        # Apply pagination
        offset = (filters.page - 1) * filters.page_size
        base_query = base_query.offset(offset).limit(filters.page_size)

        # Load only relationships needed for list view.
        # - folder: needed for breadcrumb display and folderId mapping
        # - tags/collections: NOT displayed in the document list UI — suppressed
        #   with noload() to eliminate 2 extra SQL queries per page load.
        #   The Pydantic DocumentResponse schema defaults these to [] when
        #   the ORM doesn't populate them (Field(default_factory=list)).
        # - chunks: can be 100+ per doc, never shown in list view
        base_query = base_query.options(
            noload(Document.tags),
            noload(Document.collections),
            selectinload(Document.folder),
            noload(Document.chunks),
        )

        # Execute query
        result = await self.session.execute(base_query)
        documents = list(result.scalars().unique().all())

        return documents, total

    async def update(self, document: Document) -> Document:
        """Update a document."""
        await self.session.flush()
        await self.session.refresh(document)
        return document

    async def soft_delete(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a document."""
        result = await self.session.execute(
            update(Document)
            .where(
                and_(
                    Document.id == document_id,
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
            .values(
                is_deleted=True,
                deleted_at=datetime.utcnow(),
                deleted_by_id=user_id,
            )
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def bulk_soft_delete(
        self,
        document_ids: List[str],
        org_id: str,
        user_id: str,
    ) -> int:
        """Soft delete multiple documents."""
        result = await self.session.execute(
            update(Document)
            .where(
                and_(
                    Document.id.in_(document_ids),
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
            .values(
                is_deleted=True,
                deleted_at=datetime.utcnow(),
                deleted_by_id=user_id,
            )
        )
        return result.rowcount  # type: ignore[attr-defined]

    async def bulk_soft_delete_all(
        self,
        org_id: str,
        user_id: str,
    ) -> int:
        """Soft delete all documents for an organization."""
        result = await self.session.execute(
            update(Document)
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
            .values(
                is_deleted=True,
                deleted_at=datetime.utcnow(),
                deleted_by_id=user_id,
            )
        )
        return result.rowcount  # type: ignore[attr-defined]

    async def get_by_content_hash(self, org_id: str, content_hash: str) -> Optional[Document]:
        """
        Find a non-deleted document with the same content hash in the org.

        Args:
            org_id: Organization ID
            content_hash: SHA-256 hex digest

        Returns:
            Matching Document or None
        """
        result = await self.session.execute(
            select(Document)
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.content_hash == content_hash,
                    Document.is_deleted == False,
                )
            )
            .limit(1)
        )
        return result.scalars().first()

    async def get_stats(self, org_id: str) -> Dict[str, Any]:
        """Get document statistics for an organization."""
        # Total documents
        total_result = await self.session.execute(
            select(func.count())
            .select_from(Document)
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
        )
        total_documents = total_result.scalar() or 0

        # Total size
        size_result = await self.session.execute(
            select(func.coalesce(func.sum(Document.file_size), 0))
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
        )
        total_size = size_result.scalar() or 0

        # Count by status
        status_result = await self.session.execute(
            select(Document.status, func.count())
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
            .group_by(Document.status)
        )
        by_status = dict(status_result.all())

        # Count by file type
        type_result = await self.session.execute(
            select(Document.file_type, func.count())
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
            .group_by(Document.file_type)
        )
        by_file_type = dict(type_result.all())

        # Total chunks
        chunks_result = await self.session.execute(
            select(func.count())
            .select_from(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.is_deleted == False,
                )
            )
        )
        total_chunks = chunks_result.scalar() or 0

        # Processing queue (pending documents)
        queue_size = by_status.get(DocumentStatus.PENDING, 0)

        # Average chunks per document
        avg_chunks = total_chunks / total_documents if total_documents > 0 else 0

        return {
            "total_documents": total_documents,
            "total_chunks": total_chunks,
            "total_size_bytes": total_size,
            "by_status": by_status,
            "by_file_type": by_file_type,
            "processing_queue_size": queue_size,
            "avg_chunks_per_document": avg_chunks,
        }

    async def count_by_status(self, org_id: str, status: str) -> int:
        """Count documents by status."""
        result = await self.session.execute(
            select(func.count())
            .select_from(Document)
            .where(
                and_(
                    Document.org_id == org_id,
                    Document.status == status,
                    Document.is_deleted == False,
                )
            )
        )
        return result.scalar() or 0


class DocumentChunkRepository:
    """SQLAlchemy implementation of document chunk repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_many(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Create multiple chunks."""
        self.session.add_all(chunks)
        await self.session.flush()  # Flush to get IDs assigned
        return chunks

    async def get_by_document(
        self,
        document_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentChunk], int]:
        """Get chunks for a document with pagination."""
        # Get total count
        count_result = await self.session.execute(
            select(func.count())
            .select_from(DocumentChunk)
            .where(
                and_(
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.org_id == org_id,
                )
            )
        )
        total = count_result.scalar() or 0

        # Get paginated chunks
        offset = (page - 1) * page_size
        result = await self.session.execute(
            select(DocumentChunk)
            .where(
                and_(
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.org_id == org_id,
                )
            )
            .order_by(DocumentChunk.chunk_index)
            .offset(offset)
            .limit(page_size)
        )
        chunks = list(result.scalars().all())

        return chunks, total

    async def get_top_chunks_by_documents(
        self,
        document_ids: list,
        org_id: str,
        max_total: int = 10,
    ) -> List[DocumentChunk]:
        """Get first chunks from multiple documents ordered by chunk_index.

        Used by RAG positional fallback when vector search returns 0 results
        for document-scoped queries. Fetches the earliest chunks (by index)
        across all specified documents.

        Args:
            document_ids: List of document IDs to fetch chunks from.
            org_id: Organization ID for tenant isolation.
            max_total: Maximum total chunks to return.

        Returns:
            List of DocumentChunk objects ordered by document_id, chunk_index.
        """
        if not document_ids:
            return []

        stmt = (
            select(DocumentChunk)
            .where(
                DocumentChunk.document_id.in_(document_ids),
                DocumentChunk.org_id == org_id,
            )
            .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
            .limit(max_total)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def delete_by_document(self, document_id: str, org_id: str = "") -> int:
        """Delete all chunks for a document, scoped to org_id."""
        conditions = [DocumentChunk.document_id == document_id]
        if org_id:
            conditions.append(DocumentChunk.org_id == org_id)
        result = await self.session.execute(
            delete(DocumentChunk).where(and_(*conditions))
        )
        return result.rowcount  # type: ignore[attr-defined]

    async def get_content_for_document(
        self,
        document_id: str,
        org_id: str,
        max_chunks: int = 50,
    ) -> str:
        """
        Get concatenated content for a document efficiently.
        
        Single query, no count overhead. Returns combined text content
        from chunks ordered by chunk_index.
        
        Args:
            document_id: Document UUID
            org_id: Organization UUID
            max_chunks: Maximum chunks to fetch (default 50)
            
        Returns:
            Concatenated content string, or empty string if no chunks found
        """
        result = await self.session.execute(
            select(DocumentChunk.content)
            .where(
                and_(
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.org_id == org_id,
                )
            )
            .order_by(DocumentChunk.chunk_index)
            .limit(max_chunks)
        )
        contents = result.scalars().all()
        return "\n\n".join(contents)

    async def count_by_document(self, document_id: str, org_id: str = "") -> int:
        """Count chunks for a document, scoped to org_id."""
        conditions = [DocumentChunk.document_id == document_id]
        if org_id:
            conditions.append(DocumentChunk.org_id == org_id)
        result = await self.session.execute(
            select(func.count())
            .select_from(DocumentChunk)
            .where(and_(*conditions))
        )
        return result.scalar() or 0

    async def update_embedding(
        self,
        chunk_id: str,
        embedding_id: str,
        embedding_model: str,
        org_id: str = "",
    ) -> None:
        """Update chunk embedding reference, scoped to org_id."""
        conditions = [DocumentChunk.id == chunk_id]
        if org_id:
            conditions.append(DocumentChunk.org_id == org_id)
        await self.session.execute(
            update(DocumentChunk)
            .where(and_(*conditions))
            .values(
                embedding_id=embedding_id,
                embedding_model=embedding_model,
            )
        )


class DocumentCollectionRepository:
    """SQLAlchemy implementation of document collection repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, collection: DocumentCollection) -> DocumentCollection:
        """Create a new collection."""
        self.session.add(collection)
        await self.session.flush()
        await self.session.refresh(collection)
        return collection

    async def get_by_id(
        self,
        collection_id: str,
        org_id: str,
    ) -> Optional[DocumentCollection]:
        """Get collection by ID."""
        result = await self.session.execute(
            select(DocumentCollection).where(
                and_(
                    DocumentCollection.id == collection_id,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_by_name(
        self,
        name: str,
        org_id: str,
    ) -> Optional[DocumentCollection]:
        """Get collection by name."""
        result = await self.session.execute(
            select(DocumentCollection).where(
                and_(
                    DocumentCollection.name == name,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            )
        )
        return result.scalar_one_or_none()

    async def list(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[DocumentCollection], int]:
        """List collections for an organization."""
        # Get total count
        count_result = await self.session.execute(
            select(func.count())
            .select_from(DocumentCollection)
            .where(
                and_(
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            )
        )
        total = count_result.scalar() or 0

        # Get paginated collections
        offset = (page - 1) * page_size
        result = await self.session.execute(
            select(DocumentCollection)
            .where(
                and_(
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            )
            .order_by(DocumentCollection.name)
            .offset(offset)
            .limit(page_size)
        )
        collections = list(result.scalars().all())

        return collections, total

    async def update(self, collection: DocumentCollection) -> DocumentCollection:
        """Update a collection."""
        await self.session.flush()
        await self.session.refresh(collection)
        return collection

    async def soft_delete(
        self,
        collection_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Soft delete a collection."""
        result = await self.session.execute(
            update(DocumentCollection)
            .where(
                and_(
                    DocumentCollection.id == collection_id,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            )
            .values(
                is_deleted=True,
                deleted_at=datetime.utcnow(),
                deleted_by_id=user_id,
            )
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def add_documents(
        self,
        collection_id: str,
        document_ids: List[str],
        user_id: str,
    ) -> int:
        """Add documents to a collection."""
        if not document_ids:
            return 0

        from sqlalchemy.dialects.postgresql import insert as pg_insert

        values = [
            {
                "id": str(uuid4()),
                "document_id": doc_id,
                "collection_id": collection_id,
                "added_by_id": user_id,
            }
            for doc_id in document_ids
        ]
        stmt = pg_insert(document_collection_members).values(values)
        stmt = stmt.on_conflict_do_nothing(
            constraint="uq_doc_collection",
        )
        result = await self.session.execute(stmt)
        await self.session.flush()
        return result.rowcount  # type: ignore[union-attr]

    async def remove_documents(
        self,
        collection_id: str,
        document_ids: List[str],
    ) -> int:
        """Remove documents from a collection."""
        result = await self.session.execute(
            delete(document_collection_members).where(
                and_(
                    document_collection_members.c.collection_id == collection_id,
                    document_collection_members.c.document_id.in_(document_ids),
                )
            )
        )
        return result.rowcount  # type: ignore[attr-defined]

    # =========================================================================
    # Folder Hierarchy Methods
    # =========================================================================

    async def get_by_type_and_owner(
        self,
        folder_type: str,
        owner_id: str,
        org_id: str,
    ) -> Optional[DocumentCollection]:
        """Get collection by type and owner."""
        result = await self.session.execute(
            select(DocumentCollection).where(
                and_(
                    DocumentCollection.folder_type == folder_type,
                    DocumentCollection.owner_id == owner_id,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_tree_by_owner(
        self,
        owner_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """
        Get root folders owned by user with children eager-loaded.

        Returns only root folders (parent_id IS NULL) with
        children relationship populated.
        """
        result = await self.session.execute(
            select(DocumentCollection)
            .options(
                selectinload(DocumentCollection.children),
                noload(DocumentCollection.documents),  # counts computed client-side
            )
            .where(
                and_(
                    DocumentCollection.owner_id == owner_id,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.parent_id.is_(None),
                    DocumentCollection.is_deleted == False,
                )
            )
            .order_by(DocumentCollection.name)
        )
        return list(result.scalars().all())

    async def get_children(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """Get direct child folders."""
        result = await self.session.execute(
            select(DocumentCollection).where(
                and_(
                    DocumentCollection.parent_id == folder_id,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            ).order_by(DocumentCollection.name)
        )
        return list(result.scalars().all())

    async def get_descendants(
        self,
        folder_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """
        Get all descendants of a folder.

        Uses materialized path to find all folders whose path
        contains the folder_id.
        """
        # Find all folders whose path contains this folder_id
        result = await self.session.execute(
            select(DocumentCollection).where(
                and_(
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                    or_(
                        DocumentCollection.path.contains(f"/{folder_id}/"),
                        DocumentCollection.path.contains(f"/{folder_id}"),
                        DocumentCollection.path.startswith(f"{folder_id}/"),
                        DocumentCollection.path == folder_id,
                    ),
                    # Exclude the folder itself
                    DocumentCollection.id != folder_id,
                )
            ).order_by(DocumentCollection.depth, DocumentCollection.name)
        )
        return list(result.scalars().all())

    async def get_folders_by_owner(
        self,
        owner_id: str,
        org_id: str,
    ) -> List[DocumentCollection]:
        """
        Get all folders owned by a user.

        Returns all folders where owner_id matches, not just root folders.
        Used for search access control.
        """
        result = await self.session.execute(
            select(DocumentCollection).where(
                and_(
                    DocumentCollection.owner_id == owner_id,
                    DocumentCollection.org_id == org_id,
                    DocumentCollection.is_deleted == False,
                )
            ).order_by(DocumentCollection.name)
        )
        return list(result.scalars().all())


class DocumentTagRepository:
    """SQLAlchemy implementation of document tag repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, tag: DocumentTag) -> DocumentTag:
        """Create a new tag."""
        self.session.add(tag)
        await self.session.flush()
        await self.session.refresh(tag)
        return tag

    async def get_by_id(
        self,
        tag_id: str,
        org_id: str,
    ) -> Optional[DocumentTag]:
        """Get tag by ID."""
        result = await self.session.execute(
            select(DocumentTag).where(
                and_(
                    DocumentTag.id == tag_id,
                    DocumentTag.org_id == org_id,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_by_name(
        self,
        name: str,
        org_id: str,
    ) -> Optional[DocumentTag]:
        """Get tag by name."""
        result = await self.session.execute(
            select(DocumentTag).where(
                and_(
                    DocumentTag.name == name,
                    DocumentTag.org_id == org_id,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_or_create(
        self,
        name: str,
        org_id: str,
        created_by_id: Optional[str] = None,
    ) -> Tuple[DocumentTag, bool]:
        """Get existing tag or create new one. Returns (tag, created)."""
        existing = await self.get_by_name(name, org_id)
        if existing:
            return existing, False

        tag = DocumentTag(
            name=name,
            org_id=org_id,
            created_by_id=created_by_id,
        )
        created_tag = await self.create(tag)
        return created_tag, True

    async def list(self, org_id: str) -> List[DocumentTag]:
        """List all tags for an organization."""
        result = await self.session.execute(
            select(DocumentTag)
            .where(DocumentTag.org_id == org_id)
            .order_by(DocumentTag.name)
        )
        return list(result.scalars().all())

    async def delete(self, tag_id: str, org_id: str) -> bool:
        """Delete a tag."""
        # First remove all associations
        await self.session.execute(
            delete(document_tag_associations).where(
                document_tag_associations.c.tag_id == tag_id
            )
        )

        # Then delete the tag
        result = await self.session.execute(
            delete(DocumentTag).where(
                and_(
                    DocumentTag.id == tag_id,
                    DocumentTag.org_id == org_id,
                )
            )
        )
        return result.rowcount > 0  # type: ignore[attr-defined]

    async def add_to_document(
        self,
        tag_id: str,
        document_id: str,
    ) -> bool:
        """Add a tag to a document."""
        try:
            await self.session.execute(
                document_tag_associations.insert().values(
                    document_id=document_id,
                    tag_id=tag_id,
                )
            )
            await self.session.flush()
            return True
        except Exception:
            return False

    async def remove_from_document(
        self,
        tag_id: str,
        document_id: str,
    ) -> bool:
        """Remove a tag from a document."""
        result = await self.session.execute(
            delete(document_tag_associations).where(
                and_(
                    document_tag_associations.c.tag_id == tag_id,
                    document_tag_associations.c.document_id == document_id,
                )
            )
        )
        return result.rowcount > 0  # type: ignore[attr-defined]
