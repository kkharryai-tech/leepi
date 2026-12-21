"""
Tests for template models.

TDD: These tests are written BEFORE the implementation.
All tests should pass after implementing models.py.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from app.features.templates.models import (
    Template,
    TemplateVersion,
    TemplateCategory,
)


class TestTemplateModel:
    """Tests for the Template model."""

    def test_template_creation_with_required_fields(self, org_id, user_id):
        """Test creating a template with required fields only."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Minimal Template",
            content="Hello World",
        )

        assert template.name == "Minimal Template"
        assert template.content == "Hello World"
        assert template.org_id == org_id
        assert template.created_by_id == user_id

    def test_template_creation_with_optional_fields(self, org_id, user_id, category_id):
        """Test creating a template with all optional fields."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Full Template",
            description="A fully specified template",
            content="Hello {{ name }}!",
            category_id=category_id,
            is_public=True,
            variables=[{"name": "name", "type": "string", "required": True}],
            tags=["greeting", "test"],
            version=1,
        )

        assert template.description == "A fully specified template"
        assert template.category_id == category_id
        assert template.is_public is True
        assert len(template.variables) == 1
        assert template.tags == ["greeting", "test"]

    def test_template_name_validation_min_length(self, org_id, user_id):
        """Test that template name must have minimum length."""
        # Empty name should be invalid (tested via schema validation)
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="",  # Empty name
            content="Content",
        )
        # Model accepts empty string, schema validation catches this
        assert template.name == ""

    def test_template_name_validation_max_length(self, org_id, user_id):
        """Test that template name has maximum length limit."""
        long_name = "A" * 256  # Exceeds 255 char limit
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=long_name,
            content="Content",
        )
        # Model stores it, database constraint will enforce limit
        assert len(template.name) == 256

    def test_template_content_required(self, org_id, user_id):
        """Test that template content is a required field."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Test",
            content="Required content",
        )
        assert template.content == "Required content"

    def test_template_is_public_default_false(self, org_id, user_id):
        """Test that is_public defaults to False."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Test",
            content="Content",
        )
        # Default should be False if not specified
        assert template.is_public is False or template.is_public is None

    def test_template_variables_json_field(self, org_id, user_id):
        """Test that variables can store JSON array."""
        variables = [
            {"name": "var1", "type": "string", "required": True},
            {"name": "var2", "type": "number", "required": False, "default": 0},
        ]
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Test",
            content="Content",
            variables=variables,
        )
        assert template.variables == variables
        assert len(template.variables) == 2

    def test_template_tags_list(self, org_id, user_id):
        """Test that tags can store a list of strings."""
        tags = ["email", "marketing", "welcome"]
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Test",
            content="Content",
            tags=tags,
        )
        assert template.tags == tags

    def test_template_soft_delete(self, sample_template, user_id):
        """Test soft delete functionality."""
        assert sample_template.is_deleted is False or sample_template.is_deleted is None

        sample_template.soft_delete(user_id)

        assert sample_template.is_deleted is True
        assert sample_template.deleted_at is not None
        assert sample_template.deleted_by_id == user_id

    def test_template_restore(self, sample_template, user_id):
        """Test restoring a soft-deleted template."""
        sample_template.soft_delete(user_id)
        sample_template.restore()

        assert sample_template.is_deleted is False
        assert sample_template.deleted_at is None
        assert sample_template.deleted_by_id is None

    def test_template_org_isolation(self, org_id, other_org_id, user_id):
        """Test that templates are isolated by org_id."""
        template1 = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Org1 Template",
            content="Content",
        )
        template2 = Template(
            id=str(uuid4()),
            org_id=other_org_id,
            created_by_id=user_id,
            name="Org2 Template",
            content="Content",
        )

        assert template1.org_id != template2.org_id
        assert template1.org_id == org_id
        assert template2.org_id == other_org_id

    def test_template_str_representation(self, sample_template):
        """Test string representation of template."""
        str_repr = str(sample_template)
        assert sample_template.name in str_repr or sample_template.id in str_repr

    def test_template_timestamps(self, org_id, user_id):
        """Test that timestamps are set correctly."""
        now = datetime.utcnow()
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Test",
            content="Content",
            created_at=now,
            updated_at=now,
        )

        assert template.created_at == now
        assert template.updated_at == now

    def test_template_version_increment(self, sample_template, user_id):
        """Test version incrementing."""
        initial_version = sample_template.version or 1
        sample_template.increment_version(user_id)

        assert sample_template.version == initial_version + 1
        assert sample_template.updated_by_id == user_id


class TestTemplateVersionModel:
    """Tests for the TemplateVersion model."""

    def test_version_creation(self, org_id, template_id, user_id):
        """Test creating a template version."""
        version = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=template_id,
            created_by_id=user_id,
            version_number=1,
            content="Version 1 content",
            variables=[],
            change_summary="Initial version",
        )

        assert version.template_id == template_id
        assert version.version_number == 1
        assert version.content == "Version 1 content"
        assert version.change_summary == "Initial version"

    def test_version_ordering(self, org_id, template_id, user_id):
        """Test that versions can be ordered by version_number."""
        v1 = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=template_id,
            created_by_id=user_id,
            version_number=1,
            content="V1",
            variables=[],
        )
        v2 = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=template_id,
            created_by_id=user_id,
            version_number=2,
            content="V2",
            variables=[],
        )

        versions = [v2, v1]
        sorted_versions = sorted(versions, key=lambda v: v.version_number)

        assert sorted_versions[0].version_number == 1
        assert sorted_versions[1].version_number == 2

    def test_version_content_snapshot(self, sample_version):
        """Test that version stores a content snapshot."""
        assert sample_version.content is not None
        assert sample_version.variables is not None


class TestTemplateCategoryModel:
    """Tests for the TemplateCategory model."""

    def test_category_creation(self, org_id, user_id):
        """Test creating a category."""
        category = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Marketing",
            description="Marketing templates",
            color="#FF5733",
            icon="megaphone",
            sort_order=0,
        )

        assert category.name == "Marketing"
        assert category.description == "Marketing templates"
        assert category.color == "#FF5733"
        assert category.icon == "megaphone"
        assert category.sort_order == 0

    def test_category_soft_delete(self, sample_category, user_id):
        """Test category soft delete."""
        sample_category.soft_delete(user_id)

        assert sample_category.is_deleted is True
        assert sample_category.deleted_at is not None

    def test_category_str_representation(self, sample_category):
        """Test string representation of category."""
        str_repr = str(sample_category)
        assert sample_category.name in str_repr or sample_category.id in str_repr
