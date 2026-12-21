"""Tests for upload quota (daily uploads)."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.business.documents.upload_quota import UploadQuotaManager


class MockRedis:
    """Minimal mock Redis for quota tests."""

    def __init__(self):
        self._store = {}

    async def incr(self, key):
        self._store[key] = self._store.get(key, 0) + 1
        return self._store[key]

    async def incrby(self, key, amount):
        self._store[key] = self._store.get(key, 0) + amount
        return self._store[key]

    async def decrby(self, key, amount):
        self._store[key] = self._store.get(key, 0) - amount
        return self._store[key]

    async def expire(self, key, ttl):
        pass

    async def get(self, key):
        return str(self._store.get(key, 0)) if key in self._store else None


class MockCache:
    def __init__(self):
        self._redis = MockRedis()


# ── Upload Quota Tests ──


class TestUploadQuotaManager:

    @pytest.fixture
    def manager(self):
        return UploadQuotaManager(cache=MockCache())

    @pytest.mark.asyncio
    async def test_first_upload_allowed(self, manager):
        allowed, count = await manager.check_and_increment("org1", limit=3)
        assert allowed is True
        assert count == 1

    @pytest.mark.asyncio
    async def test_within_limit(self, manager):
        for _ in range(3):
            allowed, _ = await manager.check_and_increment("org1", limit=3)
            assert allowed is True

    @pytest.mark.asyncio
    async def test_exceeds_limit(self, manager):
        for _ in range(3):
            await manager.check_and_increment("org1", limit=3)
        allowed, count = await manager.check_and_increment("org1", limit=3)
        assert allowed is False
        assert count == 4

    @pytest.mark.asyncio
    async def test_unlimited(self, manager):
        for _ in range(100):
            allowed, _ = await manager.check_and_increment("org1", limit=-1)
            assert allowed is True

    @pytest.mark.asyncio
    async def test_separate_orgs(self, manager):
        for _ in range(3):
            await manager.check_and_increment("org1", limit=3)
        # org2 should still be allowed
        allowed, count = await manager.check_and_increment("org2", limit=3)
        assert allowed is True
        assert count == 1

    @pytest.mark.asyncio
    async def test_get_usage(self, manager):
        await manager.check_and_increment("org1", limit=10)
        await manager.check_and_increment("org1", limit=10)
        usage = await manager.get_usage("org1")
        assert usage == 2

    @pytest.mark.asyncio
    async def test_fail_open_on_redis_error(self):
        """When Redis fails, uploads should be allowed."""
        broken_redis = MagicMock()
        broken_redis._redis = MagicMock()
        broken_redis._redis.incr = AsyncMock(side_effect=ConnectionError("Redis down"))
        manager = UploadQuotaManager(cache=broken_redis)
        allowed, count = await manager.check_and_increment("org1", limit=3)
        assert allowed is True

    @pytest.mark.asyncio
    async def test_get_usage_no_data(self, manager):
        usage = await manager.get_usage("nonexistent")
        assert usage == 0
