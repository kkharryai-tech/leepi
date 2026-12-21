"""
Tests for template repository.

TDD: These tests are written BEFORE the implementation.
All tests should pass after implementing repository.py.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import MagicMock, patch
from sqlalchemy.orm import Session

from app.features.templates.models import (
    Template,
    TemplateVersion,
    TemplateCategory,
)
from app.features.templates.schemas import (
    TemplateListRequest,
    SortByEnum,
    SortOrderEnum,
)
from app.features.templates.repository import (
    ITemplateRepository,
    TemplateRepository,
    ITemplateVersionRepository,
    TemplateVersionRepository,
    ITemplateCategoryRepository,
    TemplateCategoryRepository,
)


class TestTemplateRepository:
    """Tests for TemplateRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        return MagicMock(spec=Session)

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return TemplateRepository(mock_session)

    def test_create_template(self, repository, mock_session, sample_template):
        """Test creating a template."""
        mock_session.add = MagicMock()
        mock_session.commit = MagicMock()
        mock_session.refresh = MagicMock()

        result = repository.create(sample_template)

        mock_session.add.assert_called_once_with(sample_template)
        mock_session.commit.assert_called_once()
        assert result == sample_template

    def test_get_template_by_id(self, repository, mock_session, org_id, template_id):
        """Test getting a template by ID."""
        expected_template = Template(
            id=template_id,
            org_id=org_id,
            name="Test",
            content="Content",
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = expected_template

        result = repository.get_by_id(template_id, org_id)

        assert result == expected_template

    def test_get_template_not_found(self, repository, mock_session, org_id):
        """Test getting a non-existent template."""
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = None

        result = repository.get_by_id(str(uuid4()), org_id)

        assert result is None

    def test_get_template_wrong_org(self, repository, mock_session, org_id, other_org_id):
        """Test that template is not returned for wrong org."""
        template_id = str(uuid4())

        # Template exists but for different org
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = None  # Won't match due to org filter

        result = repository.get_by_id(template_id, other_org_id)

        assert result is None

    def test_list_templates_paginated(self, repository, mock_session, org_id):
        """Test listing templates with pagination."""
        templates = [
            Template(id=str(uuid4()), org_id=org_id, name=f"Template {i}", content="Content")
            for i in range(5)
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = templates
        mock_query.count.return_value = 10

        filters = TemplateListRequest(page=1, page_size=5)
        result, total = repository.list(org_id, filters)

        assert len(result) == 5
        assert total == 10

    def test_list_templates_filtered_by_category(
        self, repository, mock_session, org_id, category_id
    ):
        """Test filtering templates by category."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Template",
                content="Content",
                category_id=category_id,
            )
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = templates
        mock_query.count.return_value = 1

        filters = TemplateListRequest(category_id=category_id)
        result, total = repository.list(org_id, filters)

        assert len(result) == 1
        assert result[0].category_id == category_id

    def test_list_templates_filtered_by_tags(self, repository, mock_session, org_id):
        """Test filtering templates by tags."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Template",
                content="Content",
                tags=["email", "marketing"],
            )
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = templates
        mock_query.count.return_value = 1

        filters = TemplateListRequest(tags=["email"])
        result, total = repository.list(org_id, filters)

        assert len(result) == 1

    def test_list_templates_search_by_name(self, repository, mock_session, org_id):
        """Test searching templates by name."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Welcome Email",
                content="Content",
            )
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = templates
        mock_query.count.return_value = 1

        filters = TemplateListRequest(search="Welcome")
        result, total = repository.list(org_id, filters)

        assert len(result) == 1
        assert "Welcome" in result[0].name

    def test_list_templates_search_by_content(self, repository, mock_session, org_id):
        """Test searching templates by content."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Template",
                content="Hello {{ name }}, welcome to our platform!",
            )
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = templates
        mock_query.count.return_value = 1

        filters = TemplateListRequest(search="welcome")
        result, total = repository.list(org_id, filters)

        assert len(result) == 1

    def test_update_template(self, repository, mock_session, sample_template):
        """Test updating a template."""
        mock_session.commit = MagicMock()
        mock_session.refresh = MagicMock()

        sample_template.name = "Updated Name"
        result = repository.update(sample_template)

        mock_session.commit.assert_called_once()
        assert result.name == "Updated Name"

    def test_update_template_partial(self, repository, mock_session, sample_template):
        """Test partial update of a template."""
        mock_session.commit = MagicMock()
        mock_session.refresh = MagicMock()

        original_content = sample_template.content
        sample_template.name = "New Name"  # Only update name
        result = repository.update(sample_template)

        assert result.name == "New Name"
        assert result.content == original_content

    def test_delete_template_soft(self, repository, mock_session, org_id, user_id):
        """Test soft deleting a template."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            name="Template",
            content="Content",
            is_deleted=False,
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = template
        mock_session.commit = MagicMock()

        result = repository.soft_delete(template.id, org_id, user_id)

        assert result is True

    def test_delete_template_not_found(self, repository, mock_session, org_id, user_id):
        """Test deleting a non-existent template."""
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = None

        result = repository.soft_delete(str(uuid4()), org_id, user_id)

        assert result is False

    def test_list_public_templates(self, repository, mock_session):
        """Test listing public templates from library."""
        public_templates = [
            Template(
                id=str(uuid4()),
                org_id=str(uuid4()),
                name="Public Template",
                content="Content",
                is_public=True,
            )
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = public_templates
        mock_query.count.return_value = 1

        result, total = repository.list_public(page=1, page_size=20)

        assert len(result) == 1
        assert result[0].is_public is True

    def test_list_templates_by_creator(self, repository, mock_session, org_id, user_id):
        """Test listing templates by creator."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                created_by_id=user_id,
                name="My Template",
                content="Content",
            )
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.options.return_value = mock_query
        mock_query.offset.return_value = mock_query
        mock_query.limit.return_value = mock_query
        mock_query.all.return_value = templates
        mock_query.count.return_value = 1

        filters = TemplateListRequest(created_by_id=user_id)
        result, total = repository.list(org_id, filters)

        assert len(result) == 1
        assert result[0].created_by_id == user_id

    def test_count_templates(self, repository, mock_session, org_id):
        """Test counting templates for an org."""
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.count.return_value = 15

        result = repository.count(org_id)

        assert result == 15

    def test_bulk_delete_templates(self, repository, mock_session, org_id, user_id):
        """Test bulk soft deleting templates."""
        template_ids = [str(uuid4()) for _ in range(3)]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.update.return_value = 3
        mock_session.commit = MagicMock()

        result = repository.bulk_soft_delete(template_ids, org_id, user_id)

        assert result == 3

    def test_get_by_name(self, repository, mock_session, org_id):
        """Test getting a template by name."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            name="Unique Name",
            content="Content",
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = template

        result = repository.get_by_name("Unique Name", org_id)

        assert result == template
        assert result.name == "Unique Name"


class TestTemplateVersionRepository:
    """Tests for TemplateVersionRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        return MagicMock(spec=Session)

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return TemplateVersionRepository(mock_session)

    def test_create_version(self, repository, mock_session, sample_version):
        """Test creating a template version."""
        mock_session.add = MagicMock()
        mock_session.commit = MagicMock()
        mock_session.refresh = MagicMock()

        result = repository.create(sample_version)

        mock_session.add.assert_called_once()
        assert result == sample_version

    def test_get_versions(self, repository, mock_session, template_id, org_id):
        """Test getting all versions for a template."""
        versions = [
            TemplateVersion(
                id=str(uuid4()),
                org_id=org_id,
                template_id=template_id,
                version_number=i,
                content=f"Content v{i}",
                variables=[],
            )
            for i in range(1, 4)
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.all.return_value = versions

        result = repository.get_versions(template_id, org_id)

        assert len(result) == 3

    def test_get_specific_version(self, repository, mock_session, template_id, org_id):
        """Test getting a specific version."""
        version = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=template_id,
            version_number=2,
            content="Content v2",
            variables=[],
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = version

        result = repository.get_version(template_id, 2, org_id)

        assert result == version
        assert result.version_number == 2

    def test_get_latest_version_number(self, repository, mock_session, template_id, org_id):
        """Test getting the latest version number."""
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.scalar.return_value = 5

        result = repository.get_latest_version_number(template_id, org_id)

        assert result == 5


class TestTemplateCategoryRepository:
    """Tests for TemplateCategoryRepository."""

    @pytest.fixture
    def mock_session(self):
        """Create a mock database session."""
        return MagicMock(spec=Session)

    @pytest.fixture
    def repository(self, mock_session):
        """Create repository with mock session."""
        return TemplateCategoryRepository(mock_session)

    def test_create_category(self, repository, mock_session, sample_category):
        """Test creating a category."""
        mock_session.add = MagicMock()
        mock_session.commit = MagicMock()
        mock_session.refresh = MagicMock()

        result = repository.create(sample_category)

        mock_session.add.assert_called_once()
        assert result == sample_category

    def test_get_categories(self, repository, mock_session, org_id):
        """Test getting all categories for an org."""
        categories = [
            TemplateCategory(
                id=str(uuid4()),
                org_id=org_id,
                name=f"Category {i}",
                color="#000000",
            )
            for i in range(3)
        ]

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.order_by.return_value = mock_query
        mock_query.all.return_value = categories

        result = repository.list(org_id)

        assert len(result) == 3

    def test_delete_category(self, repository, mock_session, org_id, user_id):
        """Test deleting a category."""
        category = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            name="To Delete",
            color="#000000",
            is_deleted=False,
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = category
        mock_session.commit = MagicMock()

        result = repository.soft_delete(category.id, org_id, user_id)

        assert result is True

    def test_get_category_by_id(self, repository, mock_session, org_id, category_id):
        """Test getting a category by ID."""
        category = TemplateCategory(
            id=category_id,
            org_id=org_id,
            name="Test Category",
            color="#FF5733",
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = category

        result = repository.get_by_id(category_id, org_id)

        assert result == category

    def test_get_category_by_name(self, repository, mock_session, org_id):
        """Test getting a category by name."""
        category = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            name="Email Templates",
            color="#4CAF50",
        )

        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.first.return_value = category

        result = repository.get_by_name("Email Templates", org_id)

        assert result == category
        assert result.name == "Email Templates"

    def test_count_templates_in_category(self, repository, mock_session, org_id, category_id):
        """Test counting templates in a category."""
        mock_query = MagicMock()
        mock_session.query.return_value = mock_query
        mock_query.filter.return_value = mock_query
        mock_query.count.return_value = 7

        result = repository.count_templates(category_id, org_id)

        assert result == 7
