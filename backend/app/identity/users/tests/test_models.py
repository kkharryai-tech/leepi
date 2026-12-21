"""
Tests for user SQLAlchemy models.

Tests User, UserProfile, and UserPreferences models.
"""

import pytest
from datetime import datetime
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.platform.database.connection import Base
from app.identity.users.models import User, UserProfile, UserPreferences


@pytest.fixture(scope="function")
def db_session():
    """Create a test database session."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


class TestUserModel:
    """Tests for User model."""

    def test_user_creation(self, db_session):
        """Test creating a user with required fields."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
            hashed_password="hashed_password_here",
        )

        db_session.add(user)
        db_session.commit()

        assert user.id is not None
        assert user.email == "test@example.com"
        assert user.hashed_password == "hashed_password_here"

    def test_user_default_values(self, db_session):
        """Test user default values are set correctly."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )

        db_session.add(user)
        db_session.commit()

        assert user.is_active is True
        assert user.is_verified is False
        assert user.is_superuser is False
        assert user.is_deleted is False
        assert user.deleted_at is None
        assert user.auth_provider == "email"

    def test_user_email_unique_constraint(self, db_session):
        """Test email uniqueness is enforced."""
        user1 = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user1)
        db_session.commit()

        user2 = User(
            id=str(uuid4()),
            email="test@example.com",  # Same email
        )
        db_session.add(user2)

        with pytest.raises(Exception):  # IntegrityError
            db_session.commit()

    def test_user_soft_delete(self, db_session):
        """Test soft delete sets is_deleted and deleted_at."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        assert user.is_deleted is False
        assert user.deleted_at is None

        user.soft_delete()

        assert user.is_deleted is True
        assert user.deleted_at is not None
        assert isinstance(user.deleted_at, datetime)

    def test_user_soft_delete_with_user_id(self, db_session):
        """Test soft delete records who deleted the user."""
        admin_id = str(uuid4())
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        user.soft_delete(admin_id)

        assert user.deleted_by_id == admin_id

    def test_user_restore(self, db_session):
        """Test restoring a soft-deleted user."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        user.soft_delete(str(uuid4()))
        assert user.is_deleted is True

        user.restore()

        assert user.is_deleted is False
        assert user.deleted_at is None
        assert user.deleted_by_id is None

    def test_user_timestamps(self, db_session):
        """Test user has created_at and updated_at timestamps."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        assert user.created_at is not None

    def test_user_to_dict(self, db_session):
        """Test user serialization excludes password."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
            hashed_password="secret_hash",
        )
        db_session.add(user)
        db_session.commit()

        data = user.to_dict()

        assert "email" in data
        assert "hashed_password" not in data
        assert data["email"] == "test@example.com"

    def test_user_to_dict_include_sensitive(self, db_session):
        """Test user serialization can include password when requested."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
            hashed_password="secret_hash",
        )
        db_session.add(user)
        db_session.commit()

        data = user.to_dict(include_sensitive=True)

        assert "hashed_password" in data
        assert data["hashed_password"] == "secret_hash"

    def test_user_nullable_password_for_oauth(self, db_session):
        """Test user can have null password for OAuth users."""
        user = User(
            id=str(uuid4()),
            email="oauth@example.com",
            hashed_password=None,
            auth_provider="google",
        )
        db_session.add(user)
        db_session.commit()

        assert user.hashed_password is None
        assert user.auth_provider == "google"

    def test_user_repr(self, db_session):
        """Test user string representation."""
        user_id = str(uuid4())
        user = User(
            id=user_id,
            email="test@example.com",
        )

        repr_str = repr(user)

        assert user_id in repr_str
        assert "test@example.com" in repr_str


class TestUserProfileModel:
    """Tests for UserProfile model."""

    def test_profile_creation(self, db_session):
        """Test creating a profile."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            display_name="Test User",
        )
        db_session.add(profile)
        db_session.commit()

        assert profile.id is not None
        assert profile.user_id == user.id
        assert profile.display_name == "Test User"

    def test_profile_user_relationship(self, db_session):
        """Test profile has user relationship."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
        )
        db_session.add(profile)
        db_session.commit()

        # Refresh to load relationship
        db_session.refresh(profile)

        assert profile.user is not None
        assert profile.user.id == user.id

    def test_profile_default_timezone(self, db_session):
        """Test default timezone is UTC."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
        )
        db_session.add(profile)
        db_session.commit()

        assert profile.timezone == "UTC"

    def test_profile_default_language(self, db_session):
        """Test default language is en."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
        )
        db_session.add(profile)
        db_session.commit()

        assert profile.language == "en"

    def test_profile_display_name_nullable(self, db_session):
        """Test display_name is nullable."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            display_name=None,
        )
        db_session.add(profile)
        db_session.commit()

        assert profile.display_name is None

    def test_profile_bio_nullable(self, db_session):
        """Test bio is nullable."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            bio=None,
        )
        db_session.add(profile)
        db_session.commit()

        assert profile.bio is None

    def test_profile_avatar_url_nullable(self, db_session):
        """Test avatar_url is nullable."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            avatar_url=None,
        )
        db_session.add(profile)
        db_session.commit()

        assert profile.avatar_url is None

    def test_profile_to_dict(self, db_session):
        """Test profile serialization."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            display_name="Test User",
            bio="My bio",
        )
        db_session.add(profile)
        db_session.commit()

        data = profile.to_dict()

        assert data["display_name"] == "Test User"
        assert data["bio"] == "My bio"
        assert data["user_id"] == user.id

    def test_profile_repr(self, db_session):
        """Test profile string representation."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile_id = str(uuid4())
        profile = UserProfile(
            id=profile_id,
            user_id=user.id,
        )

        repr_str = repr(profile)

        assert profile_id in repr_str
        assert user.id in repr_str


class TestUserPreferencesModel:
    """Tests for UserPreferences model."""

    def test_preferences_creation(self, db_session):
        """Test creating preferences."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
            theme="dark",
        )
        db_session.add(preferences)
        db_session.commit()

        assert preferences.id is not None
        assert preferences.user_id == user.id
        assert preferences.theme == "dark"

    def test_preferences_defaults(self, db_session):
        """Test all default values are set correctly."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
        )
        db_session.add(preferences)
        db_session.commit()

        assert preferences.theme == "system"
        assert preferences.email_notifications is True
        assert preferences.keyboard_shortcuts_enabled is True
        assert preferences.sidebar_collapsed is False
        assert preferences.default_llm_provider is None

    def test_preferences_theme_values(self, db_session):
        """Test theme accepts valid values."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        for theme in ["light", "dark", "system"]:
            preferences = UserPreferences(
                id=str(uuid4()),
                user_id=user.id,
                theme=theme,
            )
            db_session.add(preferences)
            db_session.commit()

            assert preferences.theme == theme

            # Clean up for next iteration
            db_session.delete(preferences)
            db_session.commit()

    def test_preferences_valid_themes_constant(self):
        """Test VALID_THEMES constant contains expected values."""
        assert "light" in UserPreferences.VALID_THEMES
        assert "dark" in UserPreferences.VALID_THEMES
        assert "system" in UserPreferences.VALID_THEMES
        assert len(UserPreferences.VALID_THEMES) == 3

    def test_preferences_user_relationship(self, db_session):
        """Test preferences has user relationship."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
        )
        db_session.add(preferences)
        db_session.commit()

        db_session.refresh(preferences)

        assert preferences.user is not None
        assert preferences.user.id == user.id

    def test_preferences_to_dict(self, db_session):
        """Test preferences serialization."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
            theme="dark",
            email_notifications=False,
        )
        db_session.add(preferences)
        db_session.commit()

        data = preferences.to_dict()

        assert data["theme"] == "dark"
        assert data["email_notifications"] is False
        assert data["user_id"] == user.id

    def test_preferences_repr(self, db_session):
        """Test preferences string representation."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        prefs_id = str(uuid4())
        preferences = UserPreferences(
            id=prefs_id,
            user_id=user.id,
        )

        repr_str = repr(preferences)

        assert prefs_id in repr_str
        assert user.id in repr_str


class TestUserRelationships:
    """Tests for User model relationships."""

    def test_user_profile_relationship(self, db_session):
        """Test user has one-to-one profile relationship."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            display_name="Test User",
        )
        db_session.add(profile)
        db_session.commit()

        db_session.refresh(user)

        assert user.profile is not None
        assert user.profile.display_name == "Test User"

    def test_user_preferences_relationship(self, db_session):
        """Test user has one-to-one preferences relationship."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
            theme="dark",
        )
        db_session.add(preferences)
        db_session.commit()

        db_session.refresh(user)

        assert user.preferences is not None
        assert user.preferences.theme == "dark"

    def test_user_cascade_delete(self, db_session):
        """Test deleting user cascades to profile and preferences."""
        user = User(
            id=str(uuid4()),
            email="test@example.com",
        )
        db_session.add(user)
        db_session.commit()

        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
        )
        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
        )
        db_session.add(profile)
        db_session.add(preferences)
        db_session.commit()

        profile_id = profile.id
        prefs_id = preferences.id

        # Delete user
        db_session.delete(user)
        db_session.commit()

        # Profile and preferences should be deleted
        assert db_session.query(UserProfile).filter_by(id=profile_id).first() is None
        assert db_session.query(UserPreferences).filter_by(id=prefs_id).first() is None
