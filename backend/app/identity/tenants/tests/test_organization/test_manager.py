"""
Tests for organization manager.
"""

import pytest
from unittest.mock import AsyncMock, Mock

from app.identity.tenants.organization.manager import (
    OrganizationManager,
    generate_slug,
    validate_org_name,
    validate_slug,
)
from app.identity.tenants.models import Organization, SubscriptionTier


class TestGenerateSlug:
    """Tests for generate_slug function."""

    def test_converts_to_lowercase(self):
        """Test that slug is converted to lowercase."""
        assert generate_slug("My Organization") == "my-organization"

    def test_replaces_spaces_with_hyphens(self):
        """Test that spaces are replaced with hyphens."""
        assert generate_slug("my organization") == "my-organization"

    def test_replaces_underscores_with_hyphens(self):
        """Test that underscores are replaced with hyphens."""
        assert generate_slug("my_organization") == "my-organization"

    def test_removes_special_characters(self):
        """Test that special characters are removed."""
        assert generate_slug("my@org!name#123") == "myorgname123"

    def test_removes_consecutive_hyphens(self):
        """Test that consecutive hyphens are collapsed."""
        assert generate_slug("my--org--name") == "my-org-name"

    def test_removes_leading_trailing_hyphens(self):
        """Test that leading/trailing hyphens are removed."""
        assert generate_slug("-my-org-") == "my-org"

    def test_limits_length(self):
        """Test that slug is limited to 50 characters."""
        long_name = "a" * 100
        assert len(generate_slug(long_name)) == 50

    def test_handles_empty_string(self):
        """Test handling empty string."""
        assert generate_slug("") == ""

    def test_handles_only_special_chars(self):
        """Test handling string with only special characters."""
        assert generate_slug("@#$%") == ""


class TestValidateOrgName:
    """Tests for validate_org_name function."""

    def test_valid_name(self):
        """Test valid organization name."""
        is_valid, error = validate_org_name("My Organization")
        assert is_valid is True
        assert error is None

    def test_empty_name_invalid(self):
        """Test that empty name is invalid."""
        is_valid, error = validate_org_name("")
        assert is_valid is False
        assert "required" in error.lower()

    def test_too_short_name_invalid(self):
        """Test that single character name is invalid."""
        is_valid, error = validate_org_name("A")
        assert is_valid is False
        assert "2 characters" in error.lower()

    def test_too_long_name_invalid(self):
        """Test that name over 100 chars is invalid."""
        is_valid, error = validate_org_name("A" * 101)
        assert is_valid is False
        assert "100 characters" in error.lower()

    def test_valid_with_special_chars(self):
        """Test valid name with allowed special characters."""
        is_valid, error = validate_org_name("O'Brien & Co.")
        assert is_valid is True

    def test_invalid_special_chars(self):
        """Test invalid name with disallowed characters."""
        is_valid, error = validate_org_name("My@Org#Name")
        assert is_valid is False
        assert "invalid characters" in error.lower()


class TestValidateSlug:
    """Tests for validate_slug function."""

    def test_valid_slug(self):
        """Test valid slug."""
        is_valid, error = validate_slug("my-organization")
        assert is_valid is True
        assert error is None

    def test_empty_slug_invalid(self):
        """Test that empty slug is invalid."""
        is_valid, error = validate_slug("")
        assert is_valid is False

    def test_too_short_slug_invalid(self):
        """Test that single character slug is invalid."""
        is_valid, error = validate_slug("a")
        assert is_valid is False

    def test_too_long_slug_invalid(self):
        """Test that slug over 50 chars is invalid."""
        is_valid, error = validate_slug("a" * 51)
        assert is_valid is False

    def test_uppercase_invalid(self):
        """Test that uppercase letters are invalid."""
        is_valid, error = validate_slug("My-Org")
        assert is_valid is False
        assert "lowercase" in error.lower()

    def test_leading_hyphen_invalid(self):
        """Test that leading hyphen is invalid."""
        is_valid, error = validate_slug("-my-org")
        assert is_valid is False

    def test_trailing_hyphen_invalid(self):
        """Test that trailing hyphen is invalid."""
        is_valid, error = validate_slug("my-org-")
        assert is_valid is False

    def test_consecutive_hyphens_invalid(self):
        """Test that consecutive hyphens are invalid."""
        is_valid, error = validate_slug("my--org")
        assert is_valid is False


class TestOrganizationManager:
    """Tests for OrganizationManager class."""

    @pytest.fixture
    def mock_repository(self):
        """Create mock repository."""
        repo = Mock()
        repo.create = AsyncMock()
        repo.get_by_id = AsyncMock()
        repo.get_by_slug = AsyncMock()
        repo.update = AsyncMock()
        repo.soft_delete = AsyncMock()
        repo.restore = AsyncMock()
        repo.slug_exists = AsyncMock(return_value=False)
        repo.list_by_owner_id = AsyncMock()
        return repo

    @pytest.fixture
    def manager(self, mock_repository):
        """Create manager with mock repository."""
        return OrganizationManager(repository=mock_repository)

    @pytest.mark.asyncio
    async def test_create_organization(self, manager, mock_repository):
        """Test creating an organization."""
        mock_org = Mock(spec=Organization)
        mock_repository.create.return_value = mock_org

        result = await manager.create(
            name="Test Org",
            owner_id="user-123",
        )

        assert result == mock_org
        mock_repository.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_create_with_custom_slug(self, manager, mock_repository):
        """Test creating organization with custom slug."""
        mock_org = Mock(spec=Organization)
        mock_repository.create.return_value = mock_org

        await manager.create(
            name="Test Org",
            owner_id="user-123",
            slug="custom-slug",
        )

        mock_repository.create.assert_awaited_once()
        created_org = mock_repository.create.call_args[0][0]
        assert created_org.slug == "custom-slug"

    @pytest.mark.asyncio
    async def test_create_rejects_reserved_slug(self, manager):
        """Test that reserved slugs are rejected."""
        with pytest.raises(ValueError) as exc_info:
            await manager.create(
                name="Admin",
                owner_id="user-123",
                slug="admin",
            )
        assert "reserved" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_rejects_invalid_name(self, manager):
        """Test that invalid names are rejected."""
        with pytest.raises(ValueError) as exc_info:
            await manager.create(
                name="A",  # Too short
                owner_id="user-123",
            )
        assert "2 characters" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_create_generates_unique_slug(self, manager, mock_repository):
        """Test that duplicate slugs get numbered suffix."""
        mock_repository.slug_exists.side_effect = [True, True, False]
        mock_org = Mock(spec=Organization)
        mock_repository.create.return_value = mock_org

        await manager.create(
            name="Test Org",
            owner_id="user-123",
        )

        created_org = mock_repository.create.call_args[0][0]
        assert created_org.slug == "test-org-2"

    @pytest.mark.asyncio
    async def test_get_by_id(self, manager, mock_repository):
        """Test getting organization by ID."""
        mock_org = Mock(spec=Organization)
        mock_repository.get_by_id.return_value = mock_org

        result = await manager.get_by_id("org-123")

        assert result == mock_org
        mock_repository.get_by_id.assert_awaited_once_with("org-123")

    @pytest.mark.asyncio
    async def test_get_by_slug(self, manager, mock_repository):
        """Test getting organization by slug."""
        mock_org = Mock(spec=Organization)
        mock_repository.get_by_slug.return_value = mock_org

        result = await manager.get_by_slug("test-org")

        assert result == mock_org
        mock_repository.get_by_slug.assert_awaited_once_with("test-org")

    @pytest.mark.asyncio
    async def test_update_organization(self, manager, mock_repository):
        """Test updating organization."""
        mock_org = Mock(spec=Organization)
        mock_org.id = "org-123"
        mock_repository.get_by_id.return_value = mock_org
        mock_repository.update.return_value = mock_org

        result = await manager.update("org-123", {"name": "New Name"})

        assert result == mock_org
        assert mock_org.name == "New Name"
        mock_repository.update.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_update_not_found(self, manager, mock_repository):
        """Test updating non-existent organization."""
        mock_repository.get_by_id.return_value = None

        result = await manager.update("org-123", {"name": "New Name"})

        assert result is None

    @pytest.mark.asyncio
    async def test_update_validates_name(self, manager, mock_repository):
        """Test that update validates new name."""
        mock_org = Mock(spec=Organization)
        mock_repository.get_by_id.return_value = mock_org

        with pytest.raises(ValueError):
            await manager.update("org-123", {"name": "A"})  # Too short

    @pytest.mark.asyncio
    async def test_delete_organization(self, manager, mock_repository):
        """Test soft deleting organization."""
        mock_org = Mock(spec=Organization)
        mock_repository.get_by_id.return_value = mock_org
        mock_repository.soft_delete.return_value = mock_org

        result = await manager.delete("org-123", "user-123")

        assert result == mock_org
        mock_repository.soft_delete.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_delete_not_found(self, manager, mock_repository):
        """Test deleting non-existent organization."""
        mock_repository.get_by_id.return_value = None

        result = await manager.delete("org-123", "user-123")

        assert result is None

    @pytest.mark.asyncio
    async def test_check_slug_available(self, manager, mock_repository):
        """Test checking slug availability."""
        mock_repository.slug_exists.return_value = False

        result = await manager.check_slug_available("my-org")

        assert result is True

    @pytest.mark.asyncio
    async def test_check_slug_taken(self, manager, mock_repository):
        """Test checking taken slug."""
        mock_repository.slug_exists.return_value = True

        result = await manager.check_slug_available("existing-org")

        assert result is False

    @pytest.mark.asyncio
    async def test_check_reserved_slug_unavailable(self, manager, mock_repository):
        """Test that reserved slugs are unavailable."""
        result = await manager.check_slug_available("admin")

        assert result is False
        mock_repository.slug_exists.assert_not_awaited()

    def test_get_tier_limits_free(self, manager):
        """Test getting limits for free tier."""
        limits = manager.get_tier_limits(SubscriptionTier.FREE)

        assert limits["max_members"] == 5
        assert limits["max_teams"] == 1
        assert limits["max_documents"] == 100

    def test_get_tier_limits_business(self, manager):
        """Test getting limits for business tier."""
        limits = manager.get_tier_limits(SubscriptionTier.BUSINESS)

        assert limits["max_members"] == -1  # Unlimited
        assert limits["max_teams"] == -1
        assert limits["max_documents"] == -1
