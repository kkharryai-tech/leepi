"""Tests for WorkflowConcurrencyGuard — asyncio.Semaphore per org.

RED phase: All tests written first.
Verifies per-org semaphore creation, acquire/release, tier-based limits,
active count tracking, and timeout behavior.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock

from app.features.agents.quota import WorkflowConcurrencyGuard


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def guard():
    """WorkflowConcurrencyGuard with default settings."""
    return WorkflowConcurrencyGuard()


# ---------------------------------------------------------------------------
# Per-org semaphore creation
# ---------------------------------------------------------------------------

class TestSemaphoreCreation:
    """Verify semaphores are created per-org with tier-based limits."""

    def test_creates_semaphore_for_new_org(self, guard):
        """First access for an org should create a semaphore."""
        sem = guard._get_or_create_semaphore("org-1", "free")
        assert isinstance(sem, asyncio.Semaphore)

    def test_returns_same_semaphore_for_same_org(self, guard):
        """Same org should reuse the same semaphore."""
        sem1 = guard._get_or_create_semaphore("org-1", "free")
        sem2 = guard._get_or_create_semaphore("org-1", "free")
        assert sem1 is sem2

    def test_different_orgs_get_different_semaphores(self, guard):
        """Different orgs should have independent semaphores."""
        sem1 = guard._get_or_create_semaphore("org-1", "free")
        sem2 = guard._get_or_create_semaphore("org-2", "free")
        assert sem1 is not sem2


# ---------------------------------------------------------------------------
# Tier-based concurrency limits
# ---------------------------------------------------------------------------

class TestTierLimits:
    """Verify correct concurrency limits per tier."""

    def test_free_tier_allows_1_concurrent(self, guard):
        sem = guard._get_or_create_semaphore("org-1", "free")
        # Semaphore with value 1 — internal _value attribute
        assert guard._get_limit_for_tier("free") == 1

    def test_starter_tier_allows_2_concurrent(self, guard):
        assert guard._get_limit_for_tier("starter") == 2

    def test_pro_tier_allows_5_concurrent(self, guard):
        assert guard._get_limit_for_tier("pro") == 5

    def test_business_tier_allows_10_concurrent(self, guard):
        assert guard._get_limit_for_tier("business") == 10

    def test_unknown_tier_defaults_to_1(self, guard):
        assert guard._get_limit_for_tier("unknown") == 1


# ---------------------------------------------------------------------------
# Acquire and release
# ---------------------------------------------------------------------------

class TestAcquireRelease:
    """Verify acquire/release lifecycle."""

    @pytest.mark.asyncio
    async def test_acquire_succeeds_when_under_limit(self, guard):
        """Should acquire successfully when under concurrency limit."""
        acquired = await guard.try_acquire("org-1", "starter")
        assert acquired is True

    @pytest.mark.asyncio
    async def test_acquire_fails_when_at_limit(self, guard):
        """Should fail to acquire when at concurrency limit."""
        # Free tier = 1 concurrent
        acquired1 = await guard.try_acquire("org-1", "free")
        assert acquired1 is True

        # Second acquire should fail (limit = 1)
        acquired2 = await guard.try_acquire("org-1", "free")
        assert acquired2 is False

    @pytest.mark.asyncio
    async def test_release_allows_new_acquire(self, guard):
        """After release, another acquire should succeed."""
        await guard.try_acquire("org-1", "free")
        guard.release("org-1")

        acquired = await guard.try_acquire("org-1", "free")
        assert acquired is True

    @pytest.mark.asyncio
    async def test_release_without_acquire_is_safe(self, guard):
        """Releasing without prior acquire should not crash."""
        guard.release("org-nonexistent")  # Should not raise

    @pytest.mark.asyncio
    async def test_multiple_acquires_up_to_limit(self, guard):
        """Pro tier (limit=5) should allow 5 concurrent acquires."""
        results = []
        for _ in range(5):
            results.append(await guard.try_acquire("org-1", "pro"))

        assert all(results)  # All 5 should succeed

        # 6th should fail
        assert await guard.try_acquire("org-1", "pro") is False


# ---------------------------------------------------------------------------
# Active count tracking
# ---------------------------------------------------------------------------

class TestActiveCount:
    """Verify active execution count tracking."""

    @pytest.mark.asyncio
    async def test_active_count_starts_at_zero(self, guard):
        assert guard.get_active_count("org-1") == 0

    @pytest.mark.asyncio
    async def test_active_count_increments_on_acquire(self, guard):
        await guard.try_acquire("org-1", "pro")
        assert guard.get_active_count("org-1") == 1

    @pytest.mark.asyncio
    async def test_active_count_decrements_on_release(self, guard):
        await guard.try_acquire("org-1", "pro")
        guard.release("org-1")
        assert guard.get_active_count("org-1") == 0

    @pytest.mark.asyncio
    async def test_active_count_tracks_multiple_acquires(self, guard):
        await guard.try_acquire("org-1", "pro")
        await guard.try_acquire("org-1", "pro")
        await guard.try_acquire("org-1", "pro")
        assert guard.get_active_count("org-1") == 3

    @pytest.mark.asyncio
    async def test_active_count_never_negative(self, guard):
        """Release without acquire should not go below 0."""
        guard.release("org-1")
        assert guard.get_active_count("org-1") == 0


# ---------------------------------------------------------------------------
# Org isolation
# ---------------------------------------------------------------------------

class TestOrgIsolation:
    """Verify orgs don't interfere with each other."""

    @pytest.mark.asyncio
    async def test_org1_full_does_not_block_org2(self, guard):
        """Org-1 at limit should not prevent org-2 from acquiring."""
        # Fill org-1 (free tier = 1)
        await guard.try_acquire("org-1", "free")
        assert await guard.try_acquire("org-1", "free") is False

        # org-2 should still succeed
        assert await guard.try_acquire("org-2", "free") is True

    @pytest.mark.asyncio
    async def test_release_on_org1_does_not_affect_org2(self, guard):
        """Releasing org-1 should not affect org-2 count."""
        await guard.try_acquire("org-1", "pro")
        await guard.try_acquire("org-2", "pro")

        guard.release("org-1")

        assert guard.get_active_count("org-1") == 0
        assert guard.get_active_count("org-2") == 1


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

class TestContextManager:
    """Verify async context manager usage."""

    @pytest.mark.asyncio
    async def test_context_manager_acquires_and_releases(self, guard):
        """async with should acquire on enter and release on exit."""
        async with guard.workflow_slot("org-1", "pro") as acquired:
            assert acquired is True
            assert guard.get_active_count("org-1") == 1

        # After context manager exit, should be released
        assert guard.get_active_count("org-1") == 0

    @pytest.mark.asyncio
    async def test_context_manager_releases_on_exception(self, guard):
        """Context manager should release even if body raises."""
        with pytest.raises(ValueError):
            async with guard.workflow_slot("org-1", "pro"):
                raise ValueError("test error")

        assert guard.get_active_count("org-1") == 0

    @pytest.mark.asyncio
    async def test_context_manager_returns_false_when_full(self, guard):
        """When at limit, context manager should yield False."""
        await guard.try_acquire("org-1", "free")

        async with guard.workflow_slot("org-1", "free") as acquired:
            assert acquired is False
