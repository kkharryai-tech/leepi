"""
Regression tests: Database indexes required for document chunk queries.

R1: Positional fallback queries need (document_id, chunk_index) index.
PostgreSQL creates an implicit B-tree index for UniqueConstraint, so no
separate Index() is needed — but the constraint MUST exist and have
correct column order.
"""

from sqlalchemy import UniqueConstraint, Index

from app.business.documents.models import DocumentChunk


class TestDocumentChunkIndexRegression:
    """R1: document_chunks must have indexes for positional fallback."""

    def test_unique_constraint_provides_positional_index(self):
        """UniqueConstraint(document_id, chunk_index) = implicit B-tree index.

        PostgreSQL automatically creates a B-tree index for every UNIQUE
        constraint. This index serves the positional fallback query:
            WHERE document_id IN (...) ORDER BY document_id, chunk_index
        """
        table_args = DocumentChunk.__table_args__
        unique_constraints = [
            arg for arg in table_args if isinstance(arg, UniqueConstraint)
        ]
        constraint_names = [c.name for c in unique_constraints]
        assert "uq_chunk_document_index" in constraint_names, \
            "Missing UniqueConstraint 'uq_chunk_document_index' — positional fallback needs (document_id, chunk_index) index"

    def test_unique_constraint_column_order(self):
        """Index must be (document_id, chunk_index) — order matters for prefix scans.

        PostgreSQL B-tree indexes serve queries on leading columns.
        document_id MUST be first so WHERE document_id=X can use index.
        """
        table = DocumentChunk.__table__
        constraint = None
        for c in table.constraints:
            if getattr(c, "name", None) == "uq_chunk_document_index":
                constraint = c
                break

        assert constraint is not None, "uq_chunk_document_index not found in table constraints"

        col_names = [col.name for col in constraint.columns]
        assert col_names == ["document_id", "chunk_index"], \
            f"Column order must be [document_id, chunk_index], got {col_names}"

    def test_org_embedding_index_exists(self):
        """idx_chunks_org_embedding covers org-scoped embedding lookups."""
        table_args = DocumentChunk.__table_args__
        index_names = [
            arg.name for arg in table_args if isinstance(arg, Index)
        ]
        assert "idx_chunks_org_embedding" in index_names, \
            "Missing idx_chunks_org_embedding — org-scoped embedding lookups need (org_id, embedding_id) index"

    def test_parent_chunk_index_exists(self):
        """idx_chunks_parent covers parent-child chunk hierarchy lookups."""
        table_args = DocumentChunk.__table_args__
        index_names = [
            arg.name for arg in table_args if isinstance(arg, Index)
        ]
        assert "idx_chunks_parent" in index_names, \
            "Missing idx_chunks_parent — parent chunk lookups need (parent_chunk_id) index"
