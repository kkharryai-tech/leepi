"""
Tests for filter builder.
"""

import pytest
from datetime import datetime, timedelta

from app.business.search.filters.builder import (
    FilterBuilder,
    SearchFilter,
)
from app.business.search.filters.metadata import (
    MetadataFilter,
    MetadataOperator,
)
from app.business.search.filters.date_range import DateRangeFilter
from app.business.search.schemas import SearchFilters


class TestSearchFilter:
    """Tests for SearchFilter."""

    def test_empty_filter_matches_all(self):
        """Test that empty filter matches everything."""
        filter = SearchFilter()
        metadata = {"document_id": "doc1", "tags": ["important"]}

        assert filter.matches(metadata) is True

    def test_metadata_filter(self):
        """Test metadata filtering."""
        metadata_filter = MetadataFilter()
        metadata_filter.equals("department", "engineering")

        filter = SearchFilter(metadata_filter=metadata_filter)

        assert filter.matches({"department": "engineering"}) is True
        assert filter.matches({"department": "sales"}) is False

    def test_date_range_filter(self):
        """Test date range filtering."""
        now = datetime.utcnow()
        yesterday = now - timedelta(days=1)

        date_filter = DateRangeFilter(
            field="created_at",
            start_date=yesterday,
            end_date=now,
        )

        filter = SearchFilter(date_range_filter=date_filter)

        # Within range
        assert filter.matches({"created_at": now - timedelta(hours=1)}) is True
        # Outside range
        assert filter.matches({"created_at": now - timedelta(days=2)}) is False

    def test_document_ids_filter(self):
        """Test document ID filtering."""
        filter = SearchFilter(document_ids=["doc1", "doc2"])

        assert filter.matches({"document_id": "doc1"}) is True
        assert filter.matches({"document_id": "doc3"}) is False

    def test_collection_ids_filter(self):
        """Test collection ID filtering."""
        filter = SearchFilter(collection_ids=["col1", "col2"])

        assert filter.matches({"collection_id": "col1"}) is True
        assert filter.matches({"collection_id": "col3"}) is False

    def test_file_types_filter(self):
        """Test file type filtering."""
        filter = SearchFilter(file_types=["pdf", "docx"])

        assert filter.matches({"file_type": "pdf"}) is True
        assert filter.matches({"document_type": "docx"}) is True
        assert filter.matches({"file_type": "txt"}) is False

    def test_tags_filter(self):
        """Test tags filtering (any match)."""
        filter = SearchFilter(tags=["important", "reviewed"])

        # Has one of the tags
        assert filter.matches({"tags": ["important"]}) is True
        # Has both tags
        assert filter.matches({"tags": ["important", "reviewed"]}) is True
        # Has none of the tags
        assert filter.matches({"tags": ["archived"]}) is False

    def test_combined_filters(self):
        """Test multiple filters combined."""
        metadata_filter = MetadataFilter()
        metadata_filter.equals("status", "active")

        filter = SearchFilter(
            metadata_filter=metadata_filter,
            document_ids=["doc1", "doc2"],
            file_types=["pdf"],
        )

        # Matches all
        assert filter.matches({
            "document_id": "doc1",
            "file_type": "pdf",
            "status": "active",
        }) is True

        # Fails document_id
        assert filter.matches({
            "document_id": "doc3",
            "file_type": "pdf",
            "status": "active",
        }) is False

        # Fails metadata
        assert filter.matches({
            "document_id": "doc1",
            "file_type": "pdf",
            "status": "inactive",
        }) is False

    def test_to_vector_store_filter(self):
        """Test converting to vector store filter format."""
        filter = SearchFilter(
            document_ids=["doc1"],
            file_types=["pdf"],
        )

        vs_filter = filter.to_vector_store_filter("org1")

        assert vs_filter["metadata.org_id"] == "org1"
        assert vs_filter["metadata.document_id"] == {"$in": ["doc1"]}
        assert vs_filter["metadata.file_type"] == {"$in": ["pdf"]}

    def test_to_dict_and_from_dict(self):
        """Test serialization round-trip."""
        filter = SearchFilter(
            document_ids=["doc1"],
            file_types=["pdf"],
            tags=["important"],
        )

        data = filter.to_dict()
        restored = SearchFilter.from_dict(data)

        assert restored.document_ids == filter.document_ids
        assert restored.file_types == filter.file_types
        assert restored.tags == filter.tags


class TestFilterBuilder:
    """Tests for FilterBuilder."""

    def test_basic_equals(self):
        """Test basic equals condition."""
        filter = (
            FilterBuilder()
            .where_equals("status", "active")
            .build()
        )

        assert filter.matches({"status": "active"}) is True
        assert filter.matches({"status": "inactive"}) is False

    def test_not_equals(self):
        """Test not equals condition."""
        filter = (
            FilterBuilder()
            .where_not_equals("status", "deleted")
            .build()
        )

        assert filter.matches({"status": "active"}) is True
        assert filter.matches({"status": "deleted"}) is False

    def test_where_in(self):
        """Test 'in list' condition."""
        filter = (
            FilterBuilder()
            .where_in("status", ["active", "pending"])
            .build()
        )

        assert filter.matches({"status": "active"}) is True
        assert filter.matches({"status": "pending"}) is True
        assert filter.matches({"status": "deleted"}) is False

    def test_where_contains(self):
        """Test contains condition."""
        filter = (
            FilterBuilder()
            .where_contains("title", "Guide")
            .build()
        )

        assert filter.matches({"title": "User Guide"}) is True
        assert filter.matches({"title": "Manual"}) is False

    def test_comparison_operators(self):
        """Test comparison operators."""
        filter = (
            FilterBuilder()
            .where_greater_than("page_count", 10)
            .where_less_than("page_count", 100)
            .build()
        )

        assert filter.matches({"page_count": 50}) is True
        assert filter.matches({"page_count": 5}) is False
        assert filter.matches({"page_count": 150}) is False

    def test_date_range(self):
        """Test date range builder."""
        now = datetime.utcnow()
        yesterday = now - timedelta(days=1)

        filter = (
            FilterBuilder()
            .with_date_range(start_date=yesterday, end_date=now)
            .build()
        )

        assert filter.matches({"created_at": now - timedelta(hours=1)}) is True
        assert filter.matches({"created_at": now - timedelta(days=2)}) is False

    def test_from_last_days(self):
        """Test last N days shorthand."""
        filter = FilterBuilder().from_last_days(7).build()

        now = datetime.utcnow()
        assert filter.matches({"created_at": now - timedelta(days=3)}) is True
        assert filter.matches({"created_at": now - timedelta(days=10)}) is False

    def test_in_documents(self):
        """Test document ID filter."""
        filter = (
            FilterBuilder()
            .in_documents(["doc1", "doc2"])
            .build()
        )

        assert filter.document_ids == ["doc1", "doc2"]

    def test_in_collections(self):
        """Test collection ID filter."""
        filter = (
            FilterBuilder()
            .in_collections(["col1", "col2"])
            .build()
        )

        assert filter.collection_ids == ["col1", "col2"]

    def test_with_file_types(self):
        """Test file type filter."""
        filter = (
            FilterBuilder()
            .with_file_types(["pdf", "docx"])
            .build()
        )

        assert filter.file_types == ["pdf", "docx"]

    def test_with_tags(self):
        """Test tags filter."""
        filter = (
            FilterBuilder()
            .with_tags(["important", "reviewed"])
            .build()
        )

        assert filter.tags == ["important", "reviewed"]

    def test_chaining(self):
        """Test method chaining."""
        filter = (
            FilterBuilder()
            .where_equals("status", "active")
            .where_greater_than("score", 0.5)
            .in_documents(["doc1"])
            .with_file_types(["pdf"])
            .with_tags(["important"])
            .from_last_days(30)
            .build()
        )

        assert filter.metadata_filter is not None
        assert filter.date_range_filter is not None
        assert filter.document_ids == ["doc1"]
        assert filter.file_types == ["pdf"]
        assert filter.tags == ["important"]

    def test_from_search_filters(self):
        """Test creating from SearchFilters schema."""
        schema = SearchFilters(
            file_types=["pdf", "docx"],
            tags=["important"],
            date_from=datetime.utcnow() - timedelta(days=7),
            date_to=datetime.utcnow(),
            metadata={"department": "engineering"},
        )

        filter = FilterBuilder.from_search_filters(schema)

        assert filter.file_types == ["pdf", "docx"]
        assert filter.tags == ["important"]
        assert filter.date_range_filter is not None
        assert filter.metadata_filter is not None
