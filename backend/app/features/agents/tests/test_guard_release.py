"""Tests for concurrency guard release in generate-and-run endpoint.

Verifies the guard is released in all failure modes, including
asyncio.CancelledError from RequestTimeoutMiddleware.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class FakeGuard:
    """Minimal concurrency guard for testing release behavior."""

    def __init__(self) -> None:
        self.acquired: dict[str, int] = {}
        self.released: list[str] = []

    async def try_acquire(self, org_id: str, tier: str) -> bool:
        self.acquired[org_id] = self.acquired.get(org_id, 0) + 1
        return True

    def release(self, org_id: str) -> None:
        self.released.append(org_id)


async def _simulate_generate_and_run(
    guard: FakeGuard,
    org_id: str,
    *,
    gen_raises: type[Exception] | None = None,
    save_raises: type[Exception] | None = None,
) -> dict | None:
    """Simulate the generate-and-run try/except pattern from router.py.

    This mirrors the CURRENT (buggy) code pattern to verify the bug exists.
    """
    from fastapi import HTTPException

    acquired = await guard.try_acquire(org_id, "free")
    if not acquired:
        return None

    try:
        # Step 1: Generate
        if gen_raises:
            raise gen_raises("generation failed")

        # Step 2: Save
        if save_raises:
            raise save_raises("save failed")

        # Step 3: Execute (simulate success)
        # Step 4: Background task would release guard
        return {"execution_id": "test-123"}

    except HTTPException:
        guard.release(org_id)
        raise
    except Exception:
        guard.release(org_id)
        raise


async def _simulate_generate_and_run_fixed(
    guard: FakeGuard,
    org_id: str,
    *,
    gen_raises: type[Exception] | None = None,
    save_raises: type[Exception] | None = None,
) -> dict | None:
    """Simulate the FIXED try/finally pattern."""
    from fastapi import HTTPException
    from app.features.agents.exceptions import WorkflowQuotaExceededError

    acquired = await guard.try_acquire(org_id, "free")
    if not acquired:
        return None

    guard_released_to_bg = False
    try:
        # Step 1: Generate
        if gen_raises:
            raise gen_raises("generation failed")

        # Step 2: Save
        if save_raises:
            raise save_raises("save failed")

        # Step 3: Execute (simulate success)
        # Step 4: Background task would release guard
        guard_released_to_bg = True
        return {"execution_id": "test-123"}

    except WorkflowQuotaExceededError:
        from fastapi import HTTPException
        raise HTTPException(status_code=429, detail="Workflow quota exceeded")
    finally:
        if not guard_released_to_bg:
            guard.release(org_id)


class TestGuardReleaseCurrentBug:
    """Demonstrate the bug: CancelledError bypasses except Exception."""

    @pytest.mark.asyncio
    async def test_guard_released_on_regular_exception(self) -> None:
        """Guard IS released on regular Exception (existing behavior)."""
        guard = FakeGuard()
        with pytest.raises(RuntimeError):
            await _simulate_generate_and_run(
                guard, "org-1", gen_raises=RuntimeError
            )
        assert "org-1" in guard.released

    @pytest.mark.asyncio
    async def test_guard_NOT_released_on_cancelled_error(self) -> None:
        """Guard is NOT released on CancelledError — this is the BUG.

        asyncio.CancelledError is a BaseException (not Exception) in
        Python 3.9+, so `except Exception` doesn't catch it.
        """
        guard = FakeGuard()

        async def cancel_during_gen():
            await _simulate_generate_and_run(
                guard, "org-1", gen_raises=asyncio.CancelledError
            )

        task = asyncio.create_task(cancel_during_gen())
        with pytest.raises((asyncio.CancelledError, BaseException)):
            await task

        # BUG: guard was NOT released
        assert "org-1" not in guard.released


class TestGuardReleaseFixed:
    """Verify the fixed try/finally pattern releases in ALL cases."""

    @pytest.mark.asyncio
    async def test_guard_released_on_regular_exception(self) -> None:
        guard = FakeGuard()
        with pytest.raises(RuntimeError):
            await _simulate_generate_and_run_fixed(
                guard, "org-1", gen_raises=RuntimeError
            )
        assert "org-1" in guard.released

    @pytest.mark.asyncio
    async def test_guard_released_on_cancelled_error(self) -> None:
        """Fixed: guard IS released on CancelledError via finally block."""
        guard = FakeGuard()

        async def cancel_during_gen():
            await _simulate_generate_and_run_fixed(
                guard, "org-1", gen_raises=asyncio.CancelledError
            )

        task = asyncio.create_task(cancel_during_gen())
        with pytest.raises((asyncio.CancelledError, BaseException)):
            await task

        # FIXED: guard IS released
        assert "org-1" in guard.released

    @pytest.mark.asyncio
    async def test_guard_not_released_on_happy_path(self) -> None:
        """On success, background task owns the guard — don't release early."""
        guard = FakeGuard()
        result = await _simulate_generate_and_run_fixed(guard, "org-1")
        assert result is not None
        # Guard should NOT be released (background task releases it)
        assert "org-1" not in guard.released

    @pytest.mark.asyncio
    async def test_guard_released_on_keyboard_interrupt(self) -> None:
        """Even KeyboardInterrupt (BaseException) releases the guard."""
        guard = FakeGuard()
        with pytest.raises(KeyboardInterrupt):
            await _simulate_generate_and_run_fixed(
                guard, "org-1", gen_raises=KeyboardInterrupt
            )
        assert "org-1" in guard.released
