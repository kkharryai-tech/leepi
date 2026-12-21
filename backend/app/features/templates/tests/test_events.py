"""
Tests for template domain events.

TDD: These tests verify that domain events are properly structured and emitted.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.templates.events import (
    TemplateCreated,
    TemplateUpdated,
    TemplateDeleted,
    TemplateRendered,
    TemplateVersionCreated,
    TemplateShared,
    TemplateCloned,
    TemplateVersionRestored,
    CategoryCreated,
    CategoryDeleted,
)


class TestTemplateCreatedEvent:
    """Tests for TemplateCreated event."""

    def test_template_created_event_structure(self):
        """Test TemplateCreated event has correct structure."""
        event = TemplateCreated(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            name="Test Template",
            category_id=str(uuid4()),
            has_variables=True,
            variable_count=3,
        )

        assert event.template_id is not None
        assert event.name == "Test Template"
        assert event.has_variables is True
        assert event.variable_count == 3

    def test_template_created_event_type(self):
        """Test TemplateCreated event type."""
        event = TemplateCreated(
            template_id=str(uuid4()),
            name="Test",
        )

        assert event.event_type == "template.created"

    def test_template_created_event_payload(self):
        """Test TemplateCreated event can be serialized."""
        event = TemplateCreated(
            template_id="test-id",
            name="Test Template",
            org_id="org-1",
        )

        payload = event.to_dict()

        assert payload["template_id"] == "test-id"
        assert payload["name"] == "Test Template"
        assert payload["event_type"] == "template.created"


class TestTemplateUpdatedEvent:
    """Tests for TemplateUpdated event."""

    def test_template_updated_event_emitted(self):
        """Test TemplateUpdated event structure."""
        event = TemplateUpdated(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            changes={"name": {"old": "Old Name", "new": "New Name"}},
            new_version=2,
            content_changed=False,
        )

        assert event.changes is not None
        assert event.new_version == 2
        assert event.content_changed is False

    def test_template_updated_event_type(self):
        """Test TemplateUpdated event type."""
        event = TemplateUpdated(template_id=str(uuid4()))

        assert event.event_type == "template.updated"


class TestTemplateDeletedEvent:
    """Tests for TemplateDeleted event."""

    def test_template_deleted_event_emitted(self):
        """Test TemplateDeleted event structure."""
        event = TemplateDeleted(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            name="Deleted Template",
        )

        assert event.template_id is not None
        assert event.name == "Deleted Template"

    def test_template_deleted_event_type(self):
        """Test TemplateDeleted event type."""
        event = TemplateDeleted(template_id=str(uuid4()))

        assert event.event_type == "template.deleted"


class TestTemplateRenderedEvent:
    """Tests for TemplateRendered event."""

    def test_template_rendered_event_emitted(self):
        """Test TemplateRendered event structure."""
        event = TemplateRendered(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            variables_used=["name", "company"],
            render_time_ms=15,
            success=True,
        )

        assert event.variables_used == ["name", "company"]
        assert event.render_time_ms == 15
        assert event.success is True

    def test_template_rendered_event_with_error(self):
        """Test TemplateRendered event with error."""
        event = TemplateRendered(
            template_id=str(uuid4()),
            variables_used=[],
            render_time_ms=5,
            success=False,
            error_message="Missing variable: name",
        )

        assert event.success is False
        assert event.error_message == "Missing variable: name"

    def test_template_rendered_event_type(self):
        """Test TemplateRendered event type."""
        event = TemplateRendered(template_id=str(uuid4()))

        assert event.event_type == "template.rendered"


class TestTemplateVersionCreatedEvent:
    """Tests for TemplateVersionCreated event."""

    def test_template_version_created_event(self):
        """Test TemplateVersionCreated event structure."""
        event = TemplateVersionCreated(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            version_number=3,
            change_summary="Updated greeting text",
        )

        assert event.version_number == 3
        assert event.change_summary == "Updated greeting text"

    def test_template_version_created_event_type(self):
        """Test TemplateVersionCreated event type."""
        event = TemplateVersionCreated(template_id=str(uuid4()), version_number=1)

        assert event.event_type == "template.version_created"


class TestTemplateSharedEvent:
    """Tests for TemplateShared event."""

    def test_template_shared_event_publish(self):
        """Test TemplateShared event for publishing."""
        event = TemplateShared(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            is_public=True,
        )

        assert event.is_public is True

    def test_template_shared_event_unpublish(self):
        """Test TemplateShared event for unpublishing."""
        event = TemplateShared(
            template_id=str(uuid4()),
            is_public=False,
        )

        assert event.is_public is False

    def test_template_shared_event_type(self):
        """Test TemplateShared event type."""
        event = TemplateShared(template_id=str(uuid4()), is_public=True)

        assert event.event_type == "template.shared"


class TestTemplateClonedEvent:
    """Tests for TemplateCloned event."""

    def test_template_cloned_event(self):
        """Test TemplateCloned event structure."""
        source_id = str(uuid4())
        new_id = str(uuid4())

        event = TemplateCloned(
            source_template_id=source_id,
            new_template_id=new_id,
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            source_org_id=str(uuid4()),
        )

        assert event.source_template_id == source_id
        assert event.new_template_id == new_id
        assert event.source_org_id is not None

    def test_template_cloned_event_type(self):
        """Test TemplateCloned event type."""
        event = TemplateCloned(
            source_template_id=str(uuid4()),
            new_template_id=str(uuid4()),
        )

        assert event.event_type == "template.cloned"


class TestTemplateVersionRestoredEvent:
    """Tests for TemplateVersionRestored event."""

    def test_template_version_restored_event(self):
        """Test TemplateVersionRestored event structure."""
        event = TemplateVersionRestored(
            template_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            restored_version=2,
            new_version=5,
        )

        assert event.restored_version == 2
        assert event.new_version == 5

    def test_template_version_restored_event_type(self):
        """Test TemplateVersionRestored event type."""
        event = TemplateVersionRestored(
            template_id=str(uuid4()),
            restored_version=1,
            new_version=3,
        )

        assert event.event_type == "template.version_restored"


class TestCategoryEvents:
    """Tests for category events."""

    def test_category_created_event(self):
        """Test CategoryCreated event structure."""
        event = CategoryCreated(
            category_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            name="Email Templates",
        )

        assert event.name == "Email Templates"
        assert event.event_type == "template.category_created"

    def test_category_deleted_event(self):
        """Test CategoryDeleted event structure."""
        event = CategoryDeleted(
            category_id=str(uuid4()),
            org_id=str(uuid4()),
            user_id=str(uuid4()),
            name="Old Category",
        )

        assert event.name == "Old Category"
        assert event.event_type == "template.category_deleted"


class TestEventSerialization:
    """Tests for event serialization."""

    def test_event_to_dict(self):
        """Test events can be serialized to dictionary."""
        event = TemplateCreated(
            template_id="tmpl-123",
            org_id="org-456",
            user_id="user-789",
            name="Test Template",
            has_variables=True,
            variable_count=2,
        )

        data = event.to_dict()

        assert isinstance(data, dict)
        assert data["template_id"] == "tmpl-123"
        assert data["org_id"] == "org-456"
        assert data["name"] == "Test Template"
        assert "timestamp" in data
        assert "event_id" in data

    def test_event_timestamp(self):
        """Test events have timestamp."""
        event = TemplateCreated(template_id=str(uuid4()), name="Test")

        assert event.timestamp is not None
        assert isinstance(event.timestamp, datetime)

    def test_event_unique_id(self):
        """Test events have unique IDs."""
        event1 = TemplateCreated(template_id=str(uuid4()), name="Test1")
        event2 = TemplateCreated(template_id=str(uuid4()), name="Test2")

        assert event1.event_id != event2.event_id
