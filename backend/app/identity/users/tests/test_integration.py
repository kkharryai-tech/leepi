"""
Integration tests for user module.

End-to-end tests that exercise the full stack from router through
service, repository, and database.
"""

import pytest
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.platform.database.connection import Base
# FIX: get_current_admin_user_id was removed from users/router.py. Admin
# endpoints now use CurrentSuperuser = Annotated[User, Depends(get_current_superuser)].
from app.identity.users.router import router, get_user_service
from app.identity.auth.dependencies import get_current_user_id, get_current_superuser
from app.identity.users.service import UserService
from app.identity.users.repository import (
    UserRepository,
    UserProfileRepository,
    UserPreferencesRepository,
)
from app.identity.users.models import User, UserProfile, UserPreferences
from app.identity.users.schemas import UserCreate


@pytest.fixture(scope="function")
def db_engine():
    """Create test database engine with thread safety for SQLite.

    Uses file-based SQLite for TestClient compatibility.
    In-memory SQLite doesn't share data across threads/connections.
    """
    import os
    import tempfile

    # Create temporary file for database
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()

    # Cleanup temp file
    try:
        os.unlink(db_path)
    except OSError:
        pass


@pytest.fixture(scope="function")
def db_session(db_engine):
    """Create test database session."""
    SessionLocal = sessionmaker(bind=db_engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture
def user_service(db_session):
    """Create UserService with real repositories."""
    return UserService(
        user_repo=UserRepository(db_session),
        profile_repo=UserProfileRepository(db_session),
        preferences_repo=UserPreferencesRepository(db_session),
    )


@pytest.fixture
def app(db_session, user_service):
    """Create test FastAPI application."""
    from app.platform.database import get_db

    app = FastAPI()
    app.include_router(router)

    # Override get_db to return the test session
    def get_test_db():
        try:
            yield db_session
        finally:
            pass  # Don't close, let fixture handle it

    app.dependency_overrides[get_db] = get_test_db
    app.dependency_overrides[get_user_service] = lambda: user_service

    return app


@pytest.fixture
def authenticated_app(app, db_session):
    """Create app with authenticated user."""
    # Create a test user
    user = User(
        id=str(uuid4()),
        email="testuser@example.com",
        hashed_password="hashed",
        is_active=True,
    )
    db_session.add(user)

    profile = UserProfile(
        id=str(uuid4()),
        user_id=user.id,
        display_name="Test User",
        timezone="UTC",
        language="en",
    )
    db_session.add(profile)

    preferences = UserPreferences(
        id=str(uuid4()),
        user_id=user.id,
        theme="system",
    )
    db_session.add(preferences)

    db_session.commit()

    # Store ID as string to avoid lazy loading issues
    user_id = user.id

    async def get_test_user_id():
        return user_id

    app.dependency_overrides[get_current_user_id] = get_test_user_id

    return app, user


@pytest.fixture
def admin_app(app, db_session):
    """Create app with admin user."""
    # Create an admin user
    admin = User(
        id=str(uuid4()),
        email="admin@example.com",
        hashed_password="hashed",
        is_active=True,
        is_superuser=True,
    )
    db_session.add(admin)

    profile = UserProfile(
        id=str(uuid4()),
        user_id=admin.id,
        display_name="Admin User",
        timezone="UTC",
        language="en",
    )
    db_session.add(profile)

    preferences = UserPreferences(
        id=str(uuid4()),
        user_id=admin.id,
        theme="system",
    )
    db_session.add(preferences)

    db_session.commit()

    # Store ID as string to avoid lazy loading issues
    admin_id = admin.id

    async def get_admin_id():
        return admin_id

    # Override get_current_superuser to return the admin User object directly.
    # CurrentSuperuser = Annotated[User, Depends(get_current_superuser)] needs
    # a User object, not just an ID.
    async def get_admin_superuser():
        return admin

    app.dependency_overrides[get_current_user_id] = get_admin_id
    app.dependency_overrides[get_current_superuser] = get_admin_superuser

    return app, admin


class TestUserIntegration:
    """End-to-end user flow tests."""

    @pytest.mark.asyncio
    async def test_full_user_lifecycle(self, user_service, db_session):
        """Test create -> update -> delete user flow."""
        # Create user
        user_data = UserCreate(
            email="lifecycle@example.com",
            password="Password123",
            display_name="Lifecycle User",
        )
        user = await user_service.create_user(user_data)

        assert user.id is not None
        assert user.email == "lifecycle@example.com"

        # Verify user in database
        db_user = db_session.query(User).filter_by(id=user.id).first()
        assert db_user is not None

        # Update user
        from app.identity.users.schemas import UserUpdate
        update_data = UserUpdate(is_verified=True)
        updated_user = await user_service.update_user(user.id, update_data)

        assert updated_user.is_verified is True

        # Delete user
        deleted_user = await user_service.delete_user(user.id)

        assert deleted_user.is_deleted is True
        assert deleted_user.deleted_at is not None

        # Verify soft-deleted in database
        db_user = db_session.query(User).filter_by(id=user.id).first()
        assert db_user is not None
        assert db_user.is_deleted is True

    @pytest.mark.asyncio
    async def test_profile_and_preferences_created_with_user(self, user_service, db_session):
        """Test profile and preferences auto-created."""
        user_data = UserCreate(
            email="withprofile@example.com",
            password="Password123",
            display_name="With Profile",
        )
        user = await user_service.create_user(user_data)

        # Verify profile created
        profile = await user_service.get_profile(user.id)
        assert profile is not None
        assert profile.display_name == "With Profile"
        assert profile.timezone == "UTC"
        assert profile.language == "en"

        # Verify preferences created
        preferences = await user_service.get_preferences(user.id)
        assert preferences is not None
        assert preferences.theme == "system"
        assert preferences.email_notifications is True

    @pytest.mark.asyncio
    async def test_update_profile_and_preferences(self, user_service, db_session):
        """Test updating profile and preferences."""
        # Create user
        user_data = UserCreate(
            email="updateprefs@example.com",
            password="Password123",
        )
        user = await user_service.create_user(user_data)

        # Update profile
        from app.identity.users.schemas import UserProfileUpdate
        profile_data = UserProfileUpdate(
            display_name="Updated Name",
            bio="Updated bio",
            timezone="America/New_York",
        )
        profile = await user_service.update_profile(user.id, profile_data)

        assert profile.display_name == "Updated Name"
        assert profile.bio == "Updated bio"
        assert profile.timezone == "America/New_York"

        # Update preferences
        from app.identity.users.schemas import UserPreferencesUpdate, ThemePreference
        prefs_data = UserPreferencesUpdate(
            theme=ThemePreference.DARK,
            email_notifications=False,
            sidebar_collapsed=True,
        )
        preferences = await user_service.update_preferences(user.id, prefs_data)

        assert preferences.theme == "dark"
        assert preferences.email_notifications is False
        assert preferences.sidebar_collapsed is True

    @pytest.mark.asyncio
    async def test_soft_delete_hides_user(self, user_service, db_session):
        """Test soft deleted user is not returned in queries."""
        # Create user
        user_data = UserCreate(
            email="softdelete@example.com",
            password="Password123",
        )
        user = await user_service.create_user(user_data)
        user_id = user.id

        # Delete user
        await user_service.delete_user(user_id)

        # User should not be found via normal get
        from app.platform.exceptions import NotFoundError
        with pytest.raises(NotFoundError):
            await user_service.get_user_by_id(user_id)

        # User should not be found via email
        found_user = await user_service.get_user_by_email("softdelete@example.com")
        assert found_user is None

    @pytest.mark.asyncio
    async def test_multi_tenant_isolation(self, user_service, db_session):
        """Test users from different contexts are isolated."""
        # Create two users with different contexts
        user1_data = UserCreate(
            email="user1@org1.com",
            password="Password123",
        )
        user1 = await user_service.create_user(user1_data, org_id="org-1")

        user2_data = UserCreate(
            email="user2@org2.com",
            password="Password123",
        )
        user2 = await user_service.create_user(user2_data, org_id="org-2")

        # Both users should exist
        assert user1.id != user2.id

        # Users should be retrievable individually
        found_user1 = await user_service.get_user_by_id(user1.id)
        found_user2 = await user_service.get_user_by_id(user2.id)

        assert found_user1.email == "user1@org1.com"
        assert found_user2.email == "user2@org2.com"


class TestApiIntegration:
    """API integration tests with real database."""

    def test_get_current_user_with_profile_and_preferences(self, authenticated_app):
        """Test GET /users/me returns complete user data."""
        app, user = authenticated_app

        client = TestClient(app)
        response = client.get("/api/v1/users/me")

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "testuser@example.com"
        assert data["profile"] is not None
        assert data["profile"]["display_name"] == "Test User"
        assert data["preferences"] is not None
        assert data["preferences"]["theme"] == "system"

    def test_update_current_user(self, authenticated_app, db_session):
        """Test PATCH /users/me updates user."""
        app, user = authenticated_app

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me",
            json={"is_verified": True},
        )

        assert response.status_code == 200

        # Verify in database
        db_session.refresh(user)
        assert user.is_verified is True

    def test_update_profile(self, authenticated_app, db_session):
        """Test PATCH /users/me/profile updates profile."""
        app, user = authenticated_app

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/profile",
            json={
                "display_name": "New Display Name",
                "bio": "New bio text",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["display_name"] == "New Display Name"
        assert data["bio"] == "New bio text"

        # Verify in database
        profile = db_session.query(UserProfile).filter_by(user_id=user.id).first()
        assert profile.display_name == "New Display Name"

    def test_update_preferences(self, authenticated_app, db_session):
        """Test PATCH /users/me/preferences updates preferences."""
        app, user = authenticated_app

        client = TestClient(app)
        response = client.patch(
            "/api/v1/users/me/preferences",
            json={
                "theme": "dark",
                "email_notifications": False,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["theme"] == "dark"
        assert data["email_notifications"] is False

        # Verify in database
        prefs = db_session.query(UserPreferences).filter_by(user_id=user.id).first()
        assert prefs.theme == "dark"
        assert prefs.email_notifications is False

    def test_delete_current_user(self, authenticated_app, db_session):
        """Test DELETE /users/me soft deletes user."""
        app, user = authenticated_app
        user_id = user.id

        client = TestClient(app)
        response = client.delete("/api/v1/users/me")

        assert response.status_code == 204

        # Verify soft-deleted in database
        db_session.refresh(user)
        assert user.is_deleted is True

    def test_admin_list_users(self, admin_app, db_session):
        """Test admin can list all users."""
        app, admin = admin_app

        # Create additional users
        for i in range(5):
            user = User(
                id=str(uuid4()),
                email=f"user{i}@example.com",
            )
            db_session.add(user)
        db_session.commit()

        client = TestClient(app)
        response = client.get("/api/v1/users?page=1&per_page=10")

        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 5

    def test_admin_get_user_by_id(self, admin_app, db_session):
        """Test admin can get any user by ID."""
        app, admin = admin_app

        # Create target user
        target_user = User(
            id=str(uuid4()),
            email="target@example.com",
        )
        db_session.add(target_user)
        db_session.commit()

        client = TestClient(app)
        response = client.get(f"/api/v1/users/{target_user.id}")

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "target@example.com"

    def test_admin_update_user(self, admin_app, db_session):
        """Test admin can update any user."""
        app, admin = admin_app

        # Create target user
        target_user = User(
            id=str(uuid4()),
            email="toupdate@example.com",
            is_active=True,
            is_superuser=False,
        )
        db_session.add(target_user)
        db_session.commit()

        client = TestClient(app)
        response = client.patch(
            f"/api/v1/users/{target_user.id}",
            json={"is_superuser": True},
        )

        assert response.status_code == 200

        # Verify in database
        db_session.refresh(target_user)
        assert target_user.is_superuser is True

    def test_admin_delete_user(self, admin_app, db_session):
        """Test admin can delete any user."""
        app, admin = admin_app

        # Create target user
        target_user = User(
            id=str(uuid4()),
            email="todelete@example.com",
        )
        db_session.add(target_user)
        db_session.commit()
        target_id = target_user.id

        client = TestClient(app)
        response = client.delete(f"/api/v1/users/{target_id}")

        assert response.status_code == 204

        # Verify soft-deleted in database
        db_session.refresh(target_user)
        assert target_user.is_deleted is True


class TestPasswordIntegration:
    """Integration tests for password operations."""

    @pytest.mark.asyncio
    async def test_password_change_flow(self, user_service, db_session):
        """Test full password change flow."""
        from app.identity.users.service import hash_password, verify_password

        # Create user with known password
        user_data = UserCreate(
            email="password@example.com",
            password="OldPassword123",
        )
        user = await user_service.create_user(user_data)

        # Change password
        await user_service.change_password(
            user.id,
            "OldPassword123",
            "NewPassword456",
        )

        # Verify new password works
        db_user = db_session.query(User).filter_by(id=user.id).first()
        assert verify_password("NewPassword456", db_user.hashed_password) is True
        assert verify_password("OldPassword123", db_user.hashed_password) is False


class TestEmailNormalization:
    """Tests for email handling."""

    @pytest.mark.asyncio
    async def test_email_normalized_on_create(self, user_service, db_session):
        """Test email is normalized to lowercase on creation."""
        user_data = UserCreate(
            email="UPPERCASE@EXAMPLE.COM",
            password="Password123",
        )
        user = await user_service.create_user(user_data)

        assert user.email == "uppercase@example.com"

    @pytest.mark.asyncio
    async def test_email_lookup_case_insensitive(self, user_service, db_session):
        """Test email lookup is case-insensitive."""
        user_data = UserCreate(
            email="test@example.com",
            password="Password123",
        )
        user = await user_service.create_user(user_data)

        # Should find user with different case
        found_user = await user_service.get_user_by_email("TEST@EXAMPLE.COM")
        assert found_user is not None
        assert found_user.id == user.id

    @pytest.mark.asyncio
    async def test_duplicate_email_check_case_insensitive(self, user_service, db_session):
        """Test duplicate email check is case-insensitive."""
        user_data1 = UserCreate(
            email="unique@example.com",
            password="Password123",
        )
        await user_service.create_user(user_data1)

        # Try to create with same email different case
        user_data2 = UserCreate(
            email="UNIQUE@EXAMPLE.COM",
            password="Password123",
        )

        from app.platform.exceptions import ConflictError
        with pytest.raises(ConflictError):
            await user_service.create_user(user_data2)
