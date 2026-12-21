"""
Tests for Diff domain events.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.diff.events import (
    DiffCreated,
    DocumentsCompared,
    VersionsCompared,
    DiffSessionCreated,
    DiffSessionUpdated,
    DiffSessionDeleted,
    DiffHistoryCleared,
)


class TestDiffCreatedEvent:
    """Tests for DiffCreated event."""

    def test_event_type(self):
        """Event has correct type."""
        event = DiffCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            diff_type="text",
            source_type="raw",
        )

        assert event.event_type == "diff.created"

    def test_event_with_statistics(self):
        """Event includes statistics."""
        event = DiffCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            diff_type="text",
            source_type="raw",
            additions=5,
            deletions=3,
            modifications=2,
            similarity_score=0.8,
        )

        assert event.additions == 5
        assert event.deletions == 3
        assert event.modifications == 2
        assert event.similarity_score == 0.8

    def test_event_org_id(self):
        """Event has org_id."""
        org_id = str(uuid4())
        event = DiffCreated(
            org_id=org_id,
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            diff_type="text",
            source_type="raw",
        )

        assert event.org_id == org_id


class TestDocumentsComparedEvent:
    """Tests for DocumentsCompared event."""

    def test_event_type(self):
        """Event has correct type."""
        event = DocumentsCompared(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
            diff_type="text",
        )

        assert event.event_type == "diff.documents_compared"

    def test_event_document_ids(self):
        """Event includes document IDs."""
        orig_id = str(uuid4())
        mod_id = str(uuid4())

        event = DocumentsCompared(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            original_document_id=orig_id,
            modified_document_id=mod_id,
            diff_type="text",
            similarity_score=0.9,
            changes_count=10,
        )

        assert event.original_document_id == orig_id
        assert event.modified_document_id == mod_id
        assert event.similarity_score == 0.9
        assert event.changes_count == 10


class TestVersionsComparedEvent:
    """Tests for VersionsCompared event."""

    def test_event_type(self):
        """Event has correct type."""
        event = VersionsCompared(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            document_id=str(uuid4()),
            version_1=1,
            version_2=2,
            diff_type="text",
        )

        assert event.event_type == "diff.versions_compared"

    def test_event_versions(self):
        """Event includes version numbers."""
        event = VersionsCompared(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            diff_id=str(uuid4()),
            document_id=str(uuid4()),
            version_1=1,
            version_2=3,
            diff_type="text",
            changes_count=15,
        )

        assert event.version_1 == 1
        assert event.version_2 == 3
        assert event.changes_count == 15


class TestDiffSessionEvents:
    """Tests for diff session events."""

    def test_session_created_event(self):
        """DiffSessionCreated event type."""
        event = DiffSessionCreated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            session_id=str(uuid4()),
            name="Test Session",
            document_count=3,
        )

        assert event.event_type == "diff.session_created"
        assert event.name == "Test Session"
        assert event.document_count == 3

    def test_session_updated_event(self):
        """DiffSessionUpdated event type."""
        event = DiffSessionUpdated(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            session_id=str(uuid4()),
            changes={"name": "New Name"},
        )

        assert event.event_type == "diff.session_updated"
        assert event.changes == {"name": "New Name"}

    def test_session_deleted_event(self):
        """DiffSessionDeleted event type."""
        event = DiffSessionDeleted(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            session_id=str(uuid4()),
            name="Deleted Session",
        )

        assert event.event_type == "diff.session_deleted"


class TestDiffHistoryClearedEvent:
    """Tests for DiffHistoryCleared event."""

    def test_event_type(self):
        """Event has correct type."""
        event = DiffHistoryCleared(
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            deleted_count=10,
        )

        assert event.event_type == "diff.history_cleared"
        assert event.deleted_count == 10
