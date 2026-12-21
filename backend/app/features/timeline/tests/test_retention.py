"""
Tests for retention policy.
"""

import pytest
from datetime import datetime, timedelta
from uuid import uuid4

from app.features.timeline.models import DocumentVersion, VersionType
from app.features.timeline.retention.policy import (
    CountBasedRetention,
    TimeBasedRetention,
    HybridRetention,
    RetentionPolicyFactory,
)


@pytest.fixture
def create_version():
    """Factory to create test versions."""
    def _create(
        version_number: int,
        days_old: int = 0,
        is_current: bool = False,
    ) -> DocumentVersion:
        return DocumentVersion(
            id=str(uuid4()),
            org_id="org-1",
            created_by_id="user-1",
            document_id="doc-1",
            version_number=version_number,
            version_type=VersionType.AUTO,
            content=f"Content v{version_number}",
            content_hash=f"hash{version_number}",
            is_current=is_current,
            created_at=datetime.utcnow() - timedelta(days=days_old),
        )
    return _create


class TestCountBasedRetention:
    """Tests for count-based retention policy."""

    def test_should_retain_current_version(self, create_version):
        """Always retains current version."""
        policy = CountBasedRetention(keep_count=3)
        version = create_version(10, is_current=True)

        assert policy.should_retain(version, 10) is True

    def test_should_retain_within_count(self, create_version):
        """Retains versions within keep_count."""
        policy = CountBasedRetention(keep_count=5)
        version = create_version(8, is_current=False)

        # Version 8 is 2 versions behind current (10), within keep_count=5
        assert policy.should_retain(version, 10) is True

    def test_should_not_retain_beyond_count(self, create_version):
        """Does not retain versions beyond keep_count."""
        policy = CountBasedRetention(keep_count=3)
        version = create_version(5, is_current=False)

        # Version 5 is 5 versions behind current (10), beyond keep_count=3
        assert policy.should_retain(version, 10) is False

    def test_get_versions_to_delete(self, create_version):
        """Gets correct versions to delete."""
        policy = CountBasedRetention(keep_count=3)
        versions = [
            create_version(1, is_current=False),  # Delete
            create_version(2, is_current=False),  # Delete
            create_version(3, is_current=False),  # Keep
            create_version(4, is_current=False),  # Keep
            create_version(5, is_current=True),   # Keep (current)
        ]

        to_delete = policy.get_versions_to_delete(versions, 5)

        assert len(to_delete) == 2
        deleted_numbers = [v.version_number for v in to_delete]
        assert 1 in deleted_numbers
        assert 2 in deleted_numbers

    def test_minimum_keep_count(self):
        """Enforces minimum keep_count of 1."""
        policy = CountBasedRetention(keep_count=0)
        assert policy.keep_count == 1

        policy = CountBasedRetention(keep_count=-5)
        assert policy.keep_count == 1


class TestTimeBasedRetention:
    """Tests for time-based retention policy."""

    def test_should_retain_current_version(self, create_version):
        """Always retains current version."""
        policy = TimeBasedRetention(max_age_days=30)
        version = create_version(1, days_old=100, is_current=True)

        assert policy.should_retain(version, 10) is True

    def test_should_retain_recent_version(self, create_version):
        """Retains versions within max_age_days."""
        policy = TimeBasedRetention(max_age_days=30)
        version = create_version(5, days_old=15, is_current=False)

        assert policy.should_retain(version, 10) is True

    def test_should_not_retain_old_version(self, create_version):
        """Does not retain versions older than max_age_days."""
        policy = TimeBasedRetention(max_age_days=30)
        version = create_version(1, days_old=60, is_current=False)

        assert policy.should_retain(version, 10) is False

    def test_get_versions_to_delete(self, create_version):
        """Gets correct versions to delete based on age."""
        policy = TimeBasedRetention(max_age_days=30)
        versions = [
            create_version(1, days_old=60, is_current=False),  # Delete
            create_version(2, days_old=45, is_current=False),  # Delete
            create_version(3, days_old=20, is_current=False),  # Keep
            create_version(4, days_old=5, is_current=False),   # Keep
            create_version(5, days_old=0, is_current=True),    # Keep
        ]

        to_delete = policy.get_versions_to_delete(versions, 5)

        assert len(to_delete) == 2
        deleted_numbers = [v.version_number for v in to_delete]
        assert 1 in deleted_numbers
        assert 2 in deleted_numbers

    def test_minimum_max_age_days(self):
        """Enforces minimum max_age_days of 1."""
        policy = TimeBasedRetention(max_age_days=0)
        assert policy.max_age_days == 1


class TestHybridRetention:
    """Tests for hybrid retention policy."""

    def test_should_retain_if_within_count(self, create_version):
        """Retains if within count even if old."""
        policy = HybridRetention(keep_count=5, max_age_days=30)
        # Old version but within keep_count
        version = create_version(8, days_old=60, is_current=False)

        # Version 8 is 2 behind current (10), within keep_count=5
        assert policy.should_retain(version, 10) is True

    def test_should_retain_if_recent(self, create_version):
        """Retains if recent even if beyond count."""
        policy = HybridRetention(keep_count=3, max_age_days=30)
        # Recent version but beyond keep_count
        version = create_version(5, days_old=10, is_current=False)

        # Version 5 is 5 behind current (10), beyond keep_count=3, but recent
        assert policy.should_retain(version, 10) is True

    def test_should_not_retain_if_fails_both(self, create_version):
        """Does not retain if fails both policies."""
        policy = HybridRetention(keep_count=3, max_age_days=30)
        # Old version AND beyond keep_count
        version = create_version(5, days_old=60, is_current=False)

        assert policy.should_retain(version, 10) is False

    def test_get_versions_to_delete(self, create_version):
        """Gets versions that fail both policies."""
        policy = HybridRetention(keep_count=3, max_age_days=30)
        versions = [
            create_version(1, days_old=60, is_current=False),  # Delete (old AND beyond count)
            create_version(2, days_old=45, is_current=False),  # Delete (old AND beyond count)
            create_version(3, days_old=10, is_current=False),  # Keep (recent)
            create_version(4, days_old=60, is_current=False),  # Keep (within count)
            create_version(5, days_old=0, is_current=True),    # Keep (current)
        ]

        to_delete = policy.get_versions_to_delete(versions, 5)

        assert len(to_delete) == 2


class TestRetentionPolicyFactory:
    """Tests for retention policy factory."""

    def test_create_count_policy(self):
        """Creates count-based policy."""
        policy = RetentionPolicyFactory.create("count", keep_count=5)
        assert isinstance(policy, CountBasedRetention)
        assert policy.keep_count == 5

    def test_create_time_policy(self):
        """Creates time-based policy."""
        policy = RetentionPolicyFactory.create("time", max_age_days=60)
        assert isinstance(policy, TimeBasedRetention)
        assert policy.max_age_days == 60

    def test_create_hybrid_policy(self):
        """Creates hybrid policy."""
        policy = RetentionPolicyFactory.create("hybrid", keep_count=5, max_age_days=60)
        assert isinstance(policy, HybridRetention)

    def test_unknown_policy_type(self):
        """Raises error for unknown policy type."""
        with pytest.raises(ValueError):
            RetentionPolicyFactory.create("unknown")
