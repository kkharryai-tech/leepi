"""
Organization manager for handling organization-specific business logic.

Provides higher-level operations for organization management including
branding, settings, and validation logic.
"""

from typing import Any, Dict, List, Optional, Protocol, Tuple
from uuid import uuid4
import re

from app.identity.tenants.models import Organization, SubscriptionTier
from app.identity.tenants.repository import IOrganizationRepository
from app.platform.utils.pagination import PaginationParams


class IOrganizationManager(Protocol):
    """Protocol defining the organization manager interface."""

    async def create(
        self,
        name: str,
        owner_id: str,
        slug: Optional[str] = None,
        logo_url: Optional[str] = None,
        is_personal: bool = False,
        subscription_tier: SubscriptionTier = SubscriptionTier.FREE,
    ) -> Organization:
        """Create a new organization."""
        ...

    async def get_by_id(self, org_id: str) -> Optional[Organization]:
        """Get organization by ID."""
        ...

    async def get_by_slug(self, slug: str) -> Optional[Organization]:
        """Get organization by slug."""
        ...

    async def update(
        self, org_id: str, updates: Dict[str, Any]
    ) -> Optional[Organization]:
        """Update organization fields."""
        ...

    async def delete(self, org_id: str, deleted_by: str) -> Optional[Organization]:
        """Soft delete an organization."""
        ...

    async def restore(self, org_id: str) -> Optional[Organization]:
        """Restore a soft-deleted organization."""
        ...

    async def list_by_owner(
        self, owner_id: str, pagination: PaginationParams
    ) -> Tuple[List[Organization], int]:
        """List organizations owned by a user."""
        ...


def generate_slug(name: str) -> str:
    """
    Generate a URL-safe slug from a name.

    Args:
        name: The name to convert to a slug

    Returns:
        A lowercase, hyphenated slug
    """
    # Convert to lowercase
    slug = name.lower()
    # Replace spaces and underscores with hyphens
    slug = re.sub(r"[\s_]+", "-", slug)
    # Remove non-alphanumeric characters except hyphens
    slug = re.sub(r"[^a-z0-9-]", "", slug)
    # Replace multiple consecutive hyphens with single hyphen
    slug = re.sub(r"-+", "-", slug)
    # Remove leading/trailing hyphens
    slug = slug.strip("-")
    # Limit length
    slug = slug[:50]
    return slug


def validate_org_name(name: str) -> Tuple[bool, Optional[str]]:
    """
    Validate an organization name.

    Args:
        name: The name to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not name:
        return False, "Organization name is required"

    if len(name) < 2:
        return False, "Organization name must be at least 2 characters"

    if len(name) > 100:
        return False, "Organization name cannot exceed 100 characters"

    # Check for valid characters
    if not re.match(r"^[\w\s\-'&.]+$", name):
        return (
            False,
            "Organization name contains invalid characters",
        )

    return True, None


def validate_slug(slug: str) -> Tuple[bool, Optional[str]]:
    """
    Validate a slug.

    Args:
        slug: The slug to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not slug:
        return False, "Slug is required"

    if len(slug) < 2:
        return False, "Slug must be at least 2 characters"

    if len(slug) > 50:
        return False, "Slug cannot exceed 50 characters"

    # Must be lowercase alphanumeric with hyphens
    if not re.match(r"^[a-z0-9-]+$", slug):
        return (
            False,
            "Slug can only contain lowercase letters, numbers, and hyphens",
        )

    # Cannot start or end with hyphen
    if slug.startswith("-") or slug.endswith("-"):
        return False, "Slug cannot start or end with a hyphen"

    # Cannot have consecutive hyphens
    if "--" in slug:
        return False, "Slug cannot contain consecutive hyphens"

    return True, None


class OrganizationManager:
    """
    Manager for organization operations.

    Provides business logic for creating, updating, and managing
    organizations with validation and slug generation.
    """

    # Reserved slugs that cannot be used
    RESERVED_SLUGS = frozenset(
        {
            "admin",
            "api",
            "app",
            "auth",
            "billing",
            "dashboard",
            "docs",
            "help",
            "login",
            "logout",
            "new",
            "null",
            "register",
            "settings",
            "signup",
            "support",
            "undefined",
            "www",
        }
    )

    def __init__(self, repository: IOrganizationRepository):
        """
        Initialize the manager.

        Args:
            repository: Organization repository for data access
        """
        self.repository = repository

    async def create(
        self,
        name: str,
        owner_id: str,
        slug: Optional[str] = None,
        logo_url: Optional[str] = None,
        is_personal: bool = False,
        subscription_tier: SubscriptionTier = SubscriptionTier.FREE,
    ) -> Organization:
        """
        Create a new organization.

        Args:
            name: Organization name
            owner_id: ID of the user who will own the organization
            slug: Optional custom slug (will be generated if not provided)
            logo_url: Optional logo URL
            is_personal: Whether this is a personal organization
            subscription_tier: Subscription tier (defaults to FREE)

        Returns:
            The created organization

        Raises:
            ValueError: If validation fails
        """
        # Validate name
        is_valid, error = validate_org_name(name)
        if not is_valid:
            raise ValueError(error)

        # Generate or validate slug
        if slug:
            is_valid, error = validate_slug(slug)
            if not is_valid:
                raise ValueError(error)
        else:
            slug = generate_slug(name)

        # Check reserved slugs
        if slug in self.RESERVED_SLUGS:
            raise ValueError(f"The slug '{slug}' is reserved and cannot be used")

        # Ensure slug is unique
        slug = await self._ensure_unique_slug(slug)

        organization = Organization(
            id=str(uuid4()),
            name=name,
            slug=slug,
            logo_url=logo_url,
            settings={},
            subscription_tier=subscription_tier.value,
            is_personal=is_personal,
            owner_id=owner_id,
        )

        return await self.repository.create(organization)

    async def get_by_id(self, org_id: str) -> Optional[Organization]:
        """Get organization by ID."""
        return await self.repository.get_by_id(org_id)

    async def get_by_slug(self, slug: str) -> Optional[Organization]:
        """Get organization by slug."""
        return await self.repository.get_by_slug(slug)

    async def update(
        self, org_id: str, updates: Dict[str, Any]
    ) -> Optional[Organization]:
        """
        Update organization fields.

        Args:
            org_id: Organization ID
            updates: Dictionary of fields to update

        Returns:
            Updated organization or None if not found

        Raises:
            ValueError: If validation fails
        """
        organization = await self.repository.get_by_id(org_id)
        if not organization:
            return None

        # Validate name if being updated
        if "name" in updates:
            is_valid, error = validate_org_name(updates["name"])
            if not is_valid:
                raise ValueError(error)

        # Validate slug if being updated
        if "slug" in updates:
            new_slug = updates["slug"]
            is_valid, error = validate_slug(new_slug)
            if not is_valid:
                raise ValueError(error)

            if new_slug in self.RESERVED_SLUGS:
                raise ValueError(f"The slug '{new_slug}' is reserved")

            # Check uniqueness (excluding current org)
            existing = await self.repository.get_by_slug(new_slug)
            if existing and existing.id != org_id:
                raise ValueError(f"The slug '{new_slug}' is already in use")

        # Apply updates
        for field, value in updates.items():
            if hasattr(organization, field):
                setattr(organization, field, value)

        return await self.repository.update(organization)

    async def delete(self, org_id: str, deleted_by: str) -> Optional[Organization]:
        """
        Soft delete an organization.

        Args:
            org_id: Organization ID
            deleted_by: ID of user performing the deletion

        Returns:
            Deleted organization or None if not found
        """
        organization = await self.repository.get_by_id(org_id)
        if not organization:
            return None

        return await self.repository.soft_delete(organization, deleted_by)

    async def restore(self, org_id: str) -> Optional[Organization]:
        """
        Restore a soft-deleted organization.

        Args:
            org_id: Organization ID

        Returns:
            Restored organization or None if not found
        """
        organization = await self.repository.get_by_id(org_id, include_deleted=True)
        if not organization:
            return None

        return await self.repository.restore(organization)

    async def list_by_owner(
        self, owner_id: str, pagination: PaginationParams
    ) -> Tuple[List[Organization], int]:
        """
        List organizations owned by a user.

        Args:
            owner_id: User ID
            pagination: Pagination parameters

        Returns:
            Tuple of (organizations, total_count)
        """
        return await self.repository.list_by_owner_id(owner_id, pagination)

    async def check_slug_available(self, slug: str) -> bool:
        """
        Check if a slug is available.

        Args:
            slug: Slug to check

        Returns:
            True if available, False if taken or reserved
        """
        if slug in self.RESERVED_SLUGS:
            return False
        return not await self.repository.slug_exists(slug)

    async def _ensure_unique_slug(self, base_slug: str) -> str:
        """
        Ensure a slug is unique by appending numbers if necessary.

        Args:
            base_slug: Base slug to make unique

        Returns:
            Unique slug
        """
        slug = base_slug
        counter = 1

        while await self.repository.slug_exists(slug):
            slug = f"{base_slug}-{counter}"
            counter += 1
            if counter > 100:
                # Fallback to UUID suffix
                slug = f"{base_slug}-{str(uuid4())[:8]}"
                break

        return slug

    def get_tier_limits(self, tier: SubscriptionTier) -> Dict[str, Any]:
        """
        Get the limits for a subscription tier.

        Args:
            tier: Subscription tier

        Returns:
            Dictionary of limits for the tier
        """
        limits = {
            SubscriptionTier.FREE: {
                "max_members": 5,
                "max_teams": 1,
                "max_documents": 100,
                "max_storage_mb": 500,
                "max_queries_per_day": 50,
            },
            SubscriptionTier.STARTER: {
                "max_members": 10,
                "max_teams": 5,
                "max_documents": 1000,
                "max_storage_mb": 5000,
                "max_queries_per_day": 500,
            },
            SubscriptionTier.PRO: {
                "max_members": 50,
                "max_teams": 20,
                "max_documents": 10000,
                "max_storage_mb": 50000,
                "max_queries_per_day": 5000,
            },
            SubscriptionTier.BUSINESS: {
                "max_members": -1,  # Unlimited
                "max_teams": -1,  # Unlimited
                "max_documents": -1,  # Unlimited
                "max_storage_mb": -1,  # Unlimited
                "max_queries_per_day": -1,  # Unlimited
            },
        }
        return limits.get(tier, limits[SubscriptionTier.FREE])
