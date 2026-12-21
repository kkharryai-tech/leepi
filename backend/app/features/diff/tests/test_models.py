"""
Tests for Diff models.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.diff.models import DiffResult, DiffSession


class TestDiffResult:
    """Tests for DiffResult model."""

    def test_diff_result_creation(self, org_id: str, user_id: str):
        """Test creating a DiffResult with required fields."""
        diff = DiffResult(
            org_id=org_id,
            created_by_id=user_id,
            diff_type="text",
            source_type="raw",
            original_text="Hello",
            modified_text="World",
        )

        assert diff.org_id == org_id
        assert diff.created_by_id == user_id
        assert diff.diff_type == "text"
        assert diff.source_type == "raw"
        assert diff.original_text == "Hello"
        assert diff.modified_text == "World"

    def test_diff_result_with_documents(self, org_id: str, user_id: str):
        """Test DiffResult with document references."""
        doc_id_1 = str(uuid4())
        doc_id_2 = str(uuid4())

        diff = DiffResult(
            org_id=org_id,
            created_by_id=user_id,
            diff_type="text",
            source_type="document",
            original_document_id=doc_id_1,
            modified_document_id=doc_id_2,
        )

        assert diff.source_type == "document"
        assert diff.original_document_id == doc_id_1
        assert diff.modified_document_id == doc_id_2

    def test_diff_result_with_versions(self, org_id: str, user_id: str):
        """Test DiffResult with version references."""
        doc_id = str(uuid4())

        diff = DiffResult(
            org_id=org_id,
            created_by_id=user_id,
            diff_type="text",
            source_type="version",
            original_document_id=doc_id,
            modified_document_id=doc_id,
            original_version=1,
            modified_version=2,
        )

        assert diff.source_type == "version"
        assert diff.original_version == 1
        assert diff.modified_version == 2

    def test_diff_result_statistics(self, sample_diff_result: DiffResult):
        """Test DiffResult statistics fields."""
        assert sample_diff_result.additions == 1
        assert sample_diff_result.deletions == 1
        assert sample_diff_result.modifications == 1
        assert sample_diff_result.similarity_score == 0.8

    def test_diff_result_diff_output(self, sample_diff_result: DiffResult):
        """Test DiffResult diff output storage."""
        assert sample_diff_result.diff_output is not None
        assert "Hello World" in sample_diff_result.diff_output
        assert "Hello Universe" in sample_diff_result.diff_output

    def test_diff_result_options_storage(self, sample_diff_result: DiffResult):
        """Test DiffResult options JSON storage."""
        assert sample_diff_result.options is not None
        assert sample_diff_result.options.get("ignore_whitespace") == False

    def test_diff_result_has_id(self, sample_diff_result: DiffResult):
        """Test DiffResult has an ID assigned."""
        assert sample_diff_result.id is not None
        assert len(sample_diff_result.id) == 36  # UUID format

    def test_diff_result_timestamps(self, sample_diff_result: DiffResult):
        """Test DiffResult has timestamps."""
        assert sample_diff_result.created_at is not None
        assert isinstance(sample_diff_result.created_at, datetime)


class TestDiffSession:
    """Tests for DiffSession model."""

    def test_diff_session_creation(self, org_id: str, user_id: str):
        """Test creating a DiffSession."""
        session = DiffSession(
            org_id=org_id,
            created_by_id=user_id,
            name="My Diff Session",
        )

        assert session.org_id == org_id
        assert session.created_by_id == user_id
        assert session.name == "My Diff Session"

    def test_diff_session_with_documents(self, sample_diff_session: DiffSession):
        """Test DiffSession with document list."""
        assert sample_diff_session.document_ids is not None
        assert len(sample_diff_session.document_ids) == 2

    def test_diff_session_description(self, sample_diff_session: DiffSession):
        """Test DiffSession description field."""
        assert sample_diff_session.description == "Testing diff comparison"
