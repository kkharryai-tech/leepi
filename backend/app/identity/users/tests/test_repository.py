"""
Tests for user repository layer.

Tests data access operations for User, UserProfile, and UserPreferences.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.platform.utils.pagination import PaginationParams
from app.identity.users.models import User, UserProfile, UserPreferences
from app.identity.users.repository import (
    UserRepository,
    UserProfileRepository,
    UserPreferencesRepository,
)


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def user_repo(db_session):
    """Create UserRepository instance."""
    return UserRepository(db_session)


@pytest.fixture
def profile_repo(db_session):
    """Create UserProfileRepository instance."""
    return UserProfileRepository(db_session)


@pytest.fixture
def preferences_repo(db_session):
    """Create UserPreferencesRepository instance."""
    return UserPreferencesRepository(db_session)


@pytest.fixture
def sample_user(db_session):
    """Create a sample user for testing."""
    user = User(
        id=str(uuid4()),
        email="test@example.com",
        hashed_password="hashed_password",
        is_active=True,
        is_verified=False,
    )
    db_session.add(user)
    db_session.commit()
    return user


class TestUserRepository:
    """Tests for UserRepository."""

    @pytest.mark.asyncio
    async def test_create_user(self, user_repo, db_session):
        """Test creating a user in database."""
        user = User(
            id=str(uuid4()),
            email="new@example.com",
            hashed_password="hashed",
        )

        created_user = await user_repo.create(user)

        assert created_user.id is not None
        assert created_user.email == "new@example.com"

        # Verify in database
        db_user = db_session.query(User).filter_by(id=created_user.id).first()
        assert db_user is not None
        assert db_user.email == "new@example.com"

    @pytest.mark.asyncio
    async def test_get_by_id(self, user_repo, sample_user):
        """Test getting user by ID."""
        user = await user_repo.get_by_id(sample_user.id)

        assert user is not None
        assert user.id == sample_user.id
        assert user.email == sample_user.email

    @pytest.mark.asyncio
    async def test_get_by_id_not_found(self, user_repo):
        """Test getting non-existent user returns None."""
        user = await user_repo.get_by_id("non-existent-id")

        assert user is None

    @pytest.mark.asyncio
    async def test_get_by_id_excludes_deleted(self, user_repo, sample_user, db_session):
        """Test get_by_id excludes soft-deleted users by default."""
        sample_user.soft_delete()
        db_session.commit()

        user = await user_repo.get_by_id(sample_user.id)

        assert user is None

    @pytest.mark.asyncio
    async def test_get_by_id_include_deleted(self, user_repo, sample_user, db_session):
        """Test get_by_id can include deleted users."""
        sample_user.soft_delete()
        db_session.commit()

        user = await user_repo.get_by_id(sample_user.id, include_deleted=True)

        assert user is not None
        assert user.is_deleted is True

    @pytest.mark.asyncio
    async def test_get_by_email(self, user_repo, sample_user):
        """Test getting user by email."""
        user = await user_repo.get_by_email("test@example.com")

        assert user is not None
        assert user.email == sample_user.email

    @pytest.mark.asyncio
    async def test_get_by_email_case_insensitive(self, user_repo, sample_user):
        """Test email lookup is case-insensitive."""
        user = await user_repo.get_by_email("TEST@EXAMPLE.COM")

        assert user is not None
        assert user.id == sample_user.id

    @pytest.mark.asyncio
    async def test_get_by_email_not_found(self, user_repo):
        """Test getting non-existent email returns None."""
        user = await user_repo.get_by_email("nonexistent@example.com")

        assert user is None

    @pytest.mark.asyncio
    async def test_get_by_email_excludes_deleted(self, user_repo, sample_user, db_session):
        """Test get_by_email excludes deleted users."""
        sample_user.soft_delete()
        db_session.commit()

        user = await user_repo.get_by_email("test@example.com")

        assert user is None

    @pytest.mark.asyncio
    async def test_update(self, user_repo, sample_user, db_session):
        """Test updating user."""
        sample_user.email = "updated@example.com"
        sample_user.is_verified = True

        updated_user = await user_repo.update(sample_user)

        assert updated_user.email == "updated@example.com"
        assert updated_user.is_verified is True

        # Verify in database
        db_session.refresh(sample_user)
        assert sample_user.email == "updated@example.com"

    @pytest.mark.asyncio
    async def test_soft_delete(self, user_repo, sample_user, db_session):
        """Test soft deleting user."""
        deleted_user = await user_repo.soft_delete(sample_user)

        assert deleted_user.is_deleted is True
        assert deleted_user.deleted_at is not None

        # User should still exist in database
        db_user = db_session.query(User).filter_by(id=sample_user.id).first()
        assert db_user is not None
        assert db_user.is_deleted is True

    @pytest.mark.asyncio
    async def test_soft_delete_with_user_id(self, user_repo, sample_user):
        """Test soft delete records who deleted."""
        admin_id = str(uuid4())

        deleted_user = await user_repo.soft_delete(sample_user, admin_id)

        assert deleted_user.deleted_by_id == admin_id

    @pytest.mark.asyncio
    async def test_list_users_paginated(self, user_repo, db_session):
        """Test listing users with pagination."""
        # Create 25 users
        for i in range(25):
            user = User(
                id=str(uuid4()),
                email=f"user{i}@example.com",
            )
            db_session.add(user)
        db_session.commit()

        pagination = PaginationParams(page=1, per_page=10)
        users, total = await user_repo.list_users(pagination)

        assert total == 25
        assert len(users) == 10

    @pytest.mark.asyncio
    async def test_list_users_page_2(self, user_repo, db_session):
        """Test listing users page 2."""
        # Create 25 users
        for i in range(25):
            user = User(
                id=str(uuid4()),
                email=f"user{i}@example.com",
            )
            db_session.add(user)
        db_session.commit()

        pagination = PaginationParams(page=2, per_page=10)
        users, total = await user_repo.list_users(pagination)

        assert total == 25
        assert len(users) == 10

    @pytest.mark.asyncio
    async def test_list_users_excludes_deleted(self, user_repo, sample_user, db_session):
        """Test listing excludes soft-deleted users."""
        sample_user.soft_delete()
        db_session.commit()

        pagination = PaginationParams(page=1, per_page=10)
        users, total = await user_repo.list_users(pagination)

        assert total == 0
        assert len(users) == 0

    @pytest.mark.asyncio
    async def test_list_users_with_search(self, user_repo, db_session):
        """Test listing users with search filter."""
        # Create users with different emails
        for email in ["john@example.com", "jane@example.com", "bob@test.com"]:
            user = User(id=str(uuid4()), email=email)
            db_session.add(user)
        db_session.commit()

        pagination = PaginationParams(page=1, per_page=10)
        users, total = await user_repo.list_users(pagination, search="example")

        assert total == 2
        assert all("example" in u.email for u in users)

    @pytest.mark.asyncio
    async def test_exists_by_email(self, user_repo, sample_user):
        """Test checking email existence."""
        exists = await user_repo.exists_by_email("test@example.com")

        assert exists is True

    @pytest.mark.asyncio
    async def test_exists_by_email_not_found(self, user_repo):
        """Test exists returns False for non-existent email."""
        exists = await user_repo.exists_by_email("nonexistent@example.com")

        assert exists is False

    @pytest.mark.asyncio
    async def test_exists_by_email_excludes_deleted(self, user_repo, sample_user, db_session):
        """Test exists excludes deleted users."""
        sample_user.soft_delete()
        db_session.commit()

        exists = await user_repo.exists_by_email("test@example.com")

        assert exists is False

    @pytest.mark.asyncio
    async def test_count_active_users(self, user_repo, db_session):
        """Test counting active users."""
        # Create active and inactive users
        for i in range(3):
            user = User(
                id=str(uuid4()),
                email=f"active{i}@example.com",
                is_active=True,
            )
            db_session.add(user)

        for i in range(2):
            user = User(
                id=str(uuid4()),
                email=f"inactive{i}@example.com",
                is_active=False,
            )
            db_session.add(user)
        db_session.commit()

        count = await user_repo.count_active_users()

        assert count == 3


class TestUserProfileRepository:
    """Tests for UserProfileRepository."""

    @pytest.mark.asyncio
    async def test_create_profile(self, profile_repo, sample_user, db_session):
        """Test creating a profile."""
        profile = UserProfile(
            id=str(uuid4()),
            user_id=sample_user.id,
            display_name="Test User",
        )

        created_profile = await profile_repo.create(profile)

        assert created_profile.id is not None
        assert created_profile.user_id == sample_user.id

        # Verify in database
        db_profile = db_session.query(UserProfile).filter_by(id=created_profile.id).first()
        assert db_profile is not None

    @pytest.mark.asyncio
    async def test_get_by_user_id(self, profile_repo, sample_user, db_session):
        """Test getting profile by user_id."""
        profile = UserProfile(
            id=str(uuid4()),
            user_id=sample_user.id,
            display_name="Test User",
        )
        db_session.add(profile)
        db_session.commit()

        found_profile = await profile_repo.get_by_user_id(sample_user.id)

        assert found_profile is not None
        assert found_profile.display_name == "Test User"

    @pytest.mark.asyncio
    async def test_get_by_user_id_not_found(self, profile_repo):
        """Test getting non-existent profile returns None."""
        profile = await profile_repo.get_by_user_id("non-existent-id")

        assert profile is None

    @pytest.mark.asyncio
    async def test_update(self, profile_repo, sample_user, db_session):
        """Test updating profile."""
        profile = UserProfile(
            id=str(uuid4()),
            user_id=sample_user.id,
            display_name="Old Name",
        )
        db_session.add(profile)
        db_session.commit()

        profile.display_name = "New Name"
        profile.bio = "Updated bio"

        updated_profile = await profile_repo.update(profile)

        assert updated_profile.display_name == "New Name"
        assert updated_profile.bio == "Updated bio"

    @pytest.mark.asyncio
    async def test_delete_by_user_id(self, profile_repo, sample_user, db_session):
        """Test deleting profile by user_id."""
        profile = UserProfile(
            id=str(uuid4()),
            user_id=sample_user.id,
        )
        db_session.add(profile)
        db_session.commit()

        result = await profile_repo.delete_by_user_id(sample_user.id)

        assert result is True

        # Verify deleted
        db_profile = db_session.query(UserProfile).filter_by(user_id=sample_user.id).first()
        assert db_profile is None

    @pytest.mark.asyncio
    async def test_delete_by_user_id_not_found(self, profile_repo):
        """Test deleting non-existent profile returns False."""
        result = await profile_repo.delete_by_user_id("non-existent-id")

        assert result is False


class TestUserPreferencesRepository:
    """Tests for UserPreferencesRepository."""

    @pytest.mark.asyncio
    async def test_create_preferences(self, preferences_repo, sample_user, db_session):
        """Test creating preferences."""
        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=sample_user.id,
            theme="dark",
        )

        created_prefs = await preferences_repo.create(preferences)

        assert created_prefs.id is not None
        assert created_prefs.theme == "dark"

        # Verify in database
        db_prefs = db_session.query(UserPreferences).filter_by(id=created_prefs.id).first()
        assert db_prefs is not None

    @pytest.mark.asyncio
    async def test_get_by_user_id(self, preferences_repo, sample_user, db_session):
        """Test getting preferences by user_id."""
        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=sample_user.id,
            theme="light",
            email_notifications=False,
        )
        db_session.add(preferences)
        db_session.commit()

        found_prefs = await preferences_repo.get_by_user_id(sample_user.id)

        assert found_prefs is not None
        assert found_prefs.theme == "light"
        assert found_prefs.email_notifications is False

    @pytest.mark.asyncio
    async def test_get_by_user_id_not_found(self, preferences_repo):
        """Test getting non-existent preferences returns None."""
        preferences = await preferences_repo.get_by_user_id("non-existent-id")

        assert preferences is None

    @pytest.mark.asyncio
    async def test_update(self, preferences_repo, sample_user, db_session):
        """Test updating preferences."""
        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=sample_user.id,
            theme="light",
        )
        db_session.add(preferences)
        db_session.commit()

        preferences.theme = "dark"
        preferences.sidebar_collapsed = True

        updated_prefs = await preferences_repo.update(preferences)

        assert updated_prefs.theme == "dark"
        assert updated_prefs.sidebar_collapsed is True

    @pytest.mark.asyncio
    async def test_delete_by_user_id(self, preferences_repo, sample_user, db_session):
        """Test deleting preferences by user_id."""
        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=sample_user.id,
        )
        db_session.add(preferences)
        db_session.commit()

        result = await preferences_repo.delete_by_user_id(sample_user.id)

        assert result is True

        # Verify deleted
        db_prefs = db_session.query(UserPreferences).filter_by(user_id=sample_user.id).first()
        assert db_prefs is None

    @pytest.mark.asyncio
    async def test_delete_by_user_id_not_found(self, preferences_repo):
        """Test deleting non-existent preferences returns False."""
        result = await preferences_repo.delete_by_user_id("non-existent-id")

        assert result is False
