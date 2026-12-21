"""
Shared CurrentUser dependency for request context.

=============================================================================
PURPOSE
=============================================================================
This module provides the canonical implementation of user context resolution
for all authenticated API endpoints. It ensures every request has a valid
user_id and org_id, creating a Personal Workspace if needed.

=============================================================================
USAGE
=============================================================================
Import this in any module that needs user context:

    from app.identity.auth.current_user import CurrentUser, get_current_user

Then use as a FastAPI dependency:

    @router.get("/my-endpoint")
    async def my_endpoint(current_user: CurrentUser = Depends(get_current_user)):
        org_id = current_user.org_id
        user_id = current_user.user_id

=============================================================================
HISTORY
=============================================================================
- Feb 2026: Consolidated from duplicate implementations in:
  - app/business/documents/dependencies.py
  - app/business/rag/dependencies.py
  This eliminates ~160 lines of duplicate code and ensures consistent behavior.

=============================================================================
"""

from uuid import uuid4

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.logging import get_logger
from app.identity.auth.dependencies import get_current_user as get_auth_user
from app.identity.users.models import User
from app.identity.tenants.models import (
    Organization,
    Membership,
    Team,
    MembershipRole,
    SubscriptionTier,
)

# Module-level logger for tracing user context resolution
logger = get_logger(__name__)


class CurrentUser:
    """
    Immutable container for the current request's user context.
    
    Attributes:
        user_id (str): The authenticated user's unique identifier (UUID).
        org_id (str): The organization the user is currently operating within.
    
    Notes:
        - This is NOT a database model, just a simple data container.
        - Created fresh for each request by get_current_user().
        - Both fields are guaranteed to be non-None after construction.
    """

    def __init__(self, user_id: str, org_id: str):
        self.user_id = user_id
        self.org_id = org_id

    def __repr__(self) -> str:
        """Debug representation for logging."""
        return f"CurrentUser(user_id={self.user_id[:8]}..., org_id={self.org_id[:8]}...)"


async def get_current_user(
    user: User = Depends(get_auth_user),
    db: AsyncSession = Depends(get_db),
) -> CurrentUser:
    """
    Resolve the current user context from JWT authentication.
    
    This is a FastAPI dependency that:
    1. Gets the authenticated user from JWT token (via get_auth_user)
    2. Determines which organization they're operating in
    3. Auto-creates a Personal Workspace if they have no organization
    
    Args:
        user: The authenticated User model (from JWT dependency).
        db: The async database session for this request.
    
    Returns:
        CurrentUser: Container with user_id and org_id guaranteed to be set.
    
    Side Effects:
        - May CREATE a new Organization, Team, and Membership if user has none.
        - May UPDATE user.current_org_id if workspace was auto-created.
        - Commits transaction if workspace is created.
    
    Database Calls:
        - Best case (user has org): 0 additional queries
        - Fallback case (no current_org): 1 SELECT query
        - Worst case (new user, no org): 1 SELECT + 4 INSERTs + 1 UPDATE + COMMIT
    """
    # -------------------------------------------------------------------------
    # Step 1: Try to use the user's currently selected organization
    # -------------------------------------------------------------------------
    org_id = user.current_org_id
    
    if org_id:
        # Fast path: user has an active organization, no DB calls needed
        logger.debug(
            "User has current_org_id set",
            user_id=user.id,
            org_id=org_id,
        )
        return CurrentUser(user_id=user.id, org_id=org_id)

    # -------------------------------------------------------------------------
    # Step 2: Fallback — find any organization the user belongs to
    # -------------------------------------------------------------------------
    # This handles cases where current_org_id is NULL but user has memberships
    logger.debug(
        "No current_org_id, searching for existing membership",
        user_id=user.id,
    )
    
    result = await db.execute(
        select(Organization.id)
        .join(Membership, Membership.org_id == Organization.id)
        .where(Membership.user_id == user.id)
        .limit(1)
    )
    org_id = result.scalar_one_or_none()

    if org_id:
        # Found an existing membership, use that org
        logger.info(
            "Found existing organization membership",
            user_id=user.id,
            org_id=org_id,
        )
        return CurrentUser(user_id=user.id, org_id=org_id)

    # -------------------------------------------------------------------------
    # Step 3: Auto-create a Personal Workspace for new users
    # -------------------------------------------------------------------------
    # If we get here, the user has no organization at all.
    # This typically happens on first login after registration.
    logger.info(
        "No organization found, creating Personal Workspace",
        user_id=user.id,
        user_email=user.email,
    )
    
    new_org_id = str(uuid4())
    
    # Generate user-friendly names from email
    # e.g., "harry@example.com" → "harry's Workspace", "harry-abc123"
    name_part = user.email.split('@')[0]
    org_name = f"{name_part}'s Workspace"
    slug = f"{name_part}-{str(uuid4())[:8]}"  # Add random suffix for uniqueness

    # Create the Organization record
    new_org = Organization(
        id=new_org_id,
        name=org_name,
        slug=slug,
        is_personal=True,           # Marks this as an auto-created workspace
        owner_id=user.id,           # User owns this workspace
        subscription_tier=SubscriptionTier.FREE.value,  # Start on free tier
        settings={}
    )
    db.add(new_org)
    logger.debug("Created Organization", org_id=new_org_id, org_name=org_name)

    # Create the default "General" team within the organization
    new_team = Team(
        id=str(uuid4()),
        org_id=new_org_id,
        name="General",
        description="Default team",
        is_default=True,            # Marks this as the default team
        created_by_id=user.id
    )
    db.add(new_team)
    logger.debug("Created default Team", team_id=new_team.id)

    # Create the owner membership linking user to org and team
    new_membership = Membership(
        id=str(uuid4()),
        user_id=user.id,
        org_id=new_org_id,
        team_id=new_team.id,
        role=MembershipRole.OWNER.value  # User is owner of their workspace
    )
    db.add(new_membership)
    logger.debug("Created owner Membership", membership_id=new_membership.id)

    # Update the user's current_org_id to point to the new workspace
    # We re-fetch the user from this session to ensure it's attached
    user_db = await db.get(User, user.id)
    if user_db:
        user_db.current_org_id = new_org_id
        db.add(user_db)
        logger.debug("Updated user.current_org_id", user_id=user.id)

    # Commit all the changes in a single transaction
    await db.commit()
    
    logger.info(
        "Personal Workspace created successfully",
        user_id=user.id,
        org_id=new_org_id,
        org_name=org_name,
    )
    
    return CurrentUser(user_id=user.id, org_id=new_org_id)

