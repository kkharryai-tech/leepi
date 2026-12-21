"""
Retention policies for managing version history.
"""

from typing import List, Protocol
from datetime import datetime, timedelta
from abc import abstractmethod

from app.features.timeline.models import DocumentVersion


class RetentionPolicy(Protocol):
    """Protocol for retention policies."""

    @abstractmethod
    def should_retain(self, version: DocumentVersion, current_version_number: int) -> bool:
        """Determine if a version should be retained."""
        ...

    @abstractmethod
    def get_versions_to_delete(
        self,
        versions: List[DocumentVersion],
        current_version_number: int,
    ) -> List[DocumentVersion]:
        """Get list of versions that should be deleted."""
        ...


class CountBasedRetention:
    """
    Retention policy based on version count.

    Keeps the N most recent versions.
    """

    def __init__(self, keep_count: int = 10):
        """
        Initialize count-based retention.

        Args:
            keep_count: Number of versions to keep (minimum 1)
        """
        self.keep_count = max(1, keep_count)

    def should_retain(self, version: DocumentVersion, current_version_number: int) -> bool:
        """Check if version should be retained based on count."""
        # Always retain current version
        if version.is_current:
            return True

        # Retain if within keep_count of current
        version_age = current_version_number - version.version_number
        return version_age < self.keep_count

    def get_versions_to_delete(
        self,
        versions: List[DocumentVersion],
        current_version_number: int,
    ) -> List[DocumentVersion]:
        """Get versions to delete based on count."""
        # Sort by version number descending
        sorted_versions = sorted(
            versions,
            key=lambda v: v.version_number,
            reverse=True,
        )

        # Keep the most recent keep_count versions
        to_delete = []
        retained = 0

        for version in sorted_versions:
            # Always keep current version
            if version.is_current:
                continue

            if retained < self.keep_count - 1:  # -1 because current is always kept
                retained += 1
            else:
                to_delete.append(version)

        return to_delete


class TimeBasedRetention:
    """
    Retention policy based on age.

    Keeps versions newer than a specified age.
    """

    def __init__(self, max_age_days: int = 90):
        """
        Initialize time-based retention.

        Args:
            max_age_days: Maximum age in days (minimum 1)
        """
        self.max_age_days = max(1, max_age_days)

    def should_retain(self, version: DocumentVersion, current_version_number: int) -> bool:
        """Check if version should be retained based on age."""
        # Always retain current version
        if version.is_current:
            return True

        # Calculate age
        if not version.created_at:
            return True  # Keep if no creation date

        age = datetime.utcnow() - version.created_at
        return age.days <= self.max_age_days

    def get_versions_to_delete(
        self,
        versions: List[DocumentVersion],
        current_version_number: int,
    ) -> List[DocumentVersion]:
        """Get versions to delete based on age."""
        cutoff_date = datetime.utcnow() - timedelta(days=self.max_age_days)

        to_delete = []
        for version in versions:
            # Never delete current version
            if version.is_current:
                continue

            # Delete if older than cutoff
            if version.created_at and version.created_at < cutoff_date:
                to_delete.append(version)

        return to_delete


class HybridRetention:
    """
    Hybrid retention policy combining count and time-based rules.

    Keeps versions that satisfy either:
    - Within the keep_count most recent versions, OR
    - Newer than max_age_days
    """

    def __init__(self, keep_count: int = 10, max_age_days: int = 90):
        """
        Initialize hybrid retention.

        Args:
            keep_count: Minimum number of versions to keep
            max_age_days: Maximum age in days
        """
        self.count_policy = CountBasedRetention(keep_count)
        self.time_policy = TimeBasedRetention(max_age_days)

    def should_retain(self, version: DocumentVersion, current_version_number: int) -> bool:
        """Check if version should be retained (count OR time)."""
        return (
            self.count_policy.should_retain(version, current_version_number)
            or self.time_policy.should_retain(version, current_version_number)
        )

    def get_versions_to_delete(
        self,
        versions: List[DocumentVersion],
        current_version_number: int,
    ) -> List[DocumentVersion]:
        """Get versions to delete (must fail BOTH policies)."""
        to_delete = []

        for version in versions:
            # Only delete if fails both policies
            if not self.should_retain(version, current_version_number):
                to_delete.append(version)

        return to_delete


class RetentionPolicyFactory:
    """Factory for creating retention policies."""

    @staticmethod
    def create(
        policy_type: str,
        **kwargs,
    ) -> RetentionPolicy:
        """
        Create a retention policy.

        Args:
            policy_type: Type of policy ("count", "time", or "hybrid")
            **kwargs: Policy-specific parameters

        Returns:
            Retention policy instance
        """
        if policy_type == "count":
            return CountBasedRetention(
                keep_count=kwargs.get("keep_count", 10)
            )
        elif policy_type == "time":
            return TimeBasedRetention(
                max_age_days=kwargs.get("max_age_days", 90)
            )
        elif policy_type == "hybrid":
            return HybridRetention(
                keep_count=kwargs.get("keep_count", 10),
                max_age_days=kwargs.get("max_age_days", 90),
            )
        else:
            raise ValueError(f"Unknown policy type: {policy_type}")
