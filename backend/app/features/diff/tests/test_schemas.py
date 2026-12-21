"""
Tests for Diff schemas.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from pydantic import ValidationError

from app.features.diff.schemas import (
    DiffType,
    DiffFormat,
    DiffOptions,
    TextDiffRequest,
    TextDiffResponse,
    SemanticDiffRequest,
    SemanticDiffResponse,
    DocumentDiffRequest,
    DocumentDiffResponse,
    DiffChange,
    DiffStatistics,
    DiffHistoryItem,
    DiffHistoryResponse,
)


class TestDiffEnums:
    """Tests for Diff enum types."""

    def test_diff_type_values(self):
        """Test DiffType enum values."""
        assert DiffType.TEXT == "text"
        assert DiffType.SEMANTIC == "semantic"
        assert DiffType.STRUCTURED == "structured"

    def test_diff_format_values(self):
        """Test DiffFormat enum values."""
        assert DiffFormat.UNIFIED == "unified"
        assert DiffFormat.SIDE_BY_SIDE == "side_by_side"
        assert DiffFormat.HTML == "html"
        assert DiffFormat.JSON == "json"


class TestDiffOptions:
    """Tests for DiffOptions schema."""

    def test_default_options(self):
        """Test DiffOptions with default values."""
        options = DiffOptions()

        assert options.ignore_whitespace == False
        assert options.ignore_case == False
        assert options.context_lines == 3
        assert options.output_format == DiffFormat.UNIFIED

    def test_custom_options(self):
        """Test DiffOptions with custom values."""
        options = DiffOptions(
            ignore_whitespace=True,
            ignore_case=True,
            context_lines=5,
            output_format=DiffFormat.HTML,
        )

        assert options.ignore_whitespace == True
        assert options.ignore_case == True
        assert options.context_lines == 5
        assert options.output_format == DiffFormat.HTML

    def test_context_lines_validation(self):
        """Test context_lines validation (must be >= 0)."""
        with pytest.raises(ValidationError):
            DiffOptions(context_lines=-1)


class TestTextDiffRequest:
    """Tests for TextDiffRequest schema."""

    def test_valid_request(self):
        """Test valid TextDiffRequest."""
        request = TextDiffRequest(
            original="Hello World",
            modified="Hello Universe",
        )

        assert request.original == "Hello World"
        assert request.modified == "Hello Universe"

    def test_request_with_options(self):
        """Test TextDiffRequest with options."""
        request = TextDiffRequest(
            original="Hello",
            modified="World",
            options=DiffOptions(ignore_whitespace=True),
        )

        assert request.options.ignore_whitespace == True

    def test_empty_original_allowed(self):
        """Test that empty original text is allowed."""
        request = TextDiffRequest(
            original="",
            modified="New content",
        )

        assert request.original == ""

    def test_empty_modified_allowed(self):
        """Test that empty modified text is allowed."""
        request = TextDiffRequest(
            original="Old content",
            modified="",
        )

        assert request.modified == ""


class TestTextDiffResponse:
    """Tests for TextDiffResponse schema."""

    def test_valid_response(self):
        """Test valid TextDiffResponse."""
        response = TextDiffResponse(
            diff_id=str(uuid4()),
            diff_type=DiffType.TEXT,
            diff_output="--- original\n+++ modified\n",
            statistics=DiffStatistics(
                additions=1,
                deletions=1,
                modifications=1,
                total_changes=3,
            ),
        )

        assert response.diff_type == DiffType.TEXT
        assert response.statistics.additions == 1


class TestSemanticDiffRequest:
    """Tests for SemanticDiffRequest schema."""

    def test_valid_request(self):
        """Test valid SemanticDiffRequest."""
        request = SemanticDiffRequest(
            original="The quick brown fox.",
            modified="A fast brown fox.",
        )

        assert request.original == "The quick brown fox."
        assert request.similarity_threshold == 0.7  # default

    def test_custom_threshold(self):
        """Test SemanticDiffRequest with custom threshold."""
        request = SemanticDiffRequest(
            original="Hello",
            modified="World",
            similarity_threshold=0.9,
        )

        assert request.similarity_threshold == 0.9

    def test_threshold_validation_min(self):
        """Test threshold must be >= 0."""
        with pytest.raises(ValidationError):
            SemanticDiffRequest(
                original="Hello",
                modified="World",
                similarity_threshold=-0.1,
            )

    def test_threshold_validation_max(self):
        """Test threshold must be <= 1."""
        with pytest.raises(ValidationError):
            SemanticDiffRequest(
                original="Hello",
                modified="World",
                similarity_threshold=1.5,
            )


class TestSemanticDiffResponse:
    """Tests for SemanticDiffResponse schema."""

    def test_valid_response(self):
        """Test valid SemanticDiffResponse."""
        response = SemanticDiffResponse(
            diff_id=str(uuid4()),
            diff_type=DiffType.SEMANTIC,
            similarity_score=0.85,
            semantic_changes=[],
        )

        assert response.similarity_score == 0.85


class TestDocumentDiffRequest:
    """Tests for DocumentDiffRequest schema."""

    def test_valid_request(self):
        """Test valid DocumentDiffRequest."""
        doc_id_1 = str(uuid4())
        doc_id_2 = str(uuid4())

        request = DocumentDiffRequest(
            original_document_id=doc_id_1,
            modified_document_id=doc_id_2,
        )

        assert request.original_document_id == doc_id_1
        assert request.modified_document_id == doc_id_2

    def test_request_with_diff_type(self):
        """Test DocumentDiffRequest with specific diff type."""
        request = DocumentDiffRequest(
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
            diff_type=DiffType.SEMANTIC,
        )

        assert request.diff_type == DiffType.SEMANTIC


class TestDiffChange:
    """Tests for DiffChange schema."""

    def test_addition_change(self):
        """Test DiffChange for addition."""
        change = DiffChange(
            change_type="addition",
            line_number=5,
            content="New line content",
        )

        assert change.change_type == "addition"
        assert change.line_number == 5

    def test_deletion_change(self):
        """Test DiffChange for deletion."""
        change = DiffChange(
            change_type="deletion",
            line_number=3,
            content="Removed line",
        )

        assert change.change_type == "deletion"

    def test_modification_change(self):
        """Test DiffChange for modification."""
        change = DiffChange(
            change_type="modification",
            line_number=10,
            original_content="Old text",
            modified_content="New text",
        )

        assert change.change_type == "modification"
        assert change.original_content == "Old text"
        assert change.modified_content == "New text"


class TestDiffStatistics:
    """Tests for DiffStatistics schema."""

    def test_basic_statistics(self):
        """Test DiffStatistics creation."""
        stats = DiffStatistics(
            additions=10,
            deletions=5,
            modifications=3,
            total_changes=18,
        )

        assert stats.additions == 10
        assert stats.deletions == 5
        assert stats.modifications == 3
        assert stats.total_changes == 18

    def test_default_values(self):
        """Test DiffStatistics default values."""
        stats = DiffStatistics()

        assert stats.additions == 0
        assert stats.deletions == 0
        assert stats.modifications == 0
        assert stats.total_changes == 0


class TestDiffHistoryResponse:
    """Tests for DiffHistoryResponse schema."""

    def test_empty_history(self):
        """Test empty history response."""
        response = DiffHistoryResponse(
            items=[],
            total=0,
            page=1,
            page_size=20,
        )

        assert len(response.items) == 0
        assert response.total == 0

    def test_history_with_items(self):
        """Test history with items."""
        items = [
            DiffHistoryItem(
                id=str(uuid4()),
                diff_type=DiffType.TEXT,
                source_type="raw",
                additions=5,
                deletions=3,
                similarity_score=0.8,
                created_at=datetime.utcnow(),
            )
        ]

        response = DiffHistoryResponse(
            items=items,
            total=1,
            page=1,
            page_size=20,
        )

        assert len(response.items) == 1
        assert response.items[0].diff_type == DiffType.TEXT
