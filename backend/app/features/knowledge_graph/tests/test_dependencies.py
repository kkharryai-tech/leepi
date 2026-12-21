"""Tests for KG dependencies — reset_neo4j_store singleton reset."""

import pytest
from unittest.mock import AsyncMock, patch

from app.features.knowledge_graph import dependencies


class TestResetNeo4jStore:
    """reset_neo4j_store() clears the process-level Neo4j singleton."""

    @pytest.mark.asyncio
    async def test_clears_singleton_and_flag(self):
        """After reset, _neo4j_store is None and _neo4j_store_initialized is False."""
        mock_store = AsyncMock()
        mock_store.close = AsyncMock()

        original_store = dependencies._neo4j_store
        original_flag = dependencies._neo4j_store_initialized
        try:
            dependencies._neo4j_store = mock_store
            dependencies._neo4j_store_initialized = True

            await dependencies.reset_neo4j_store()

            assert dependencies._neo4j_store is None
            assert dependencies._neo4j_store_initialized is False
            mock_store.close.assert_awaited_once()
        finally:
            dependencies._neo4j_store = original_store
            dependencies._neo4j_store_initialized = original_flag

    @pytest.mark.asyncio
    async def test_noop_when_no_store(self):
        """reset_neo4j_store() is safe to call when singleton is None."""
        original_store = dependencies._neo4j_store
        original_flag = dependencies._neo4j_store_initialized
        try:
            dependencies._neo4j_store = None
            dependencies._neo4j_store_initialized = False

            await dependencies.reset_neo4j_store()

            assert dependencies._neo4j_store is None
            assert dependencies._neo4j_store_initialized is False
        finally:
            dependencies._neo4j_store = original_store
            dependencies._neo4j_store_initialized = original_flag

    @pytest.mark.asyncio
    async def test_swallows_close_exception(self):
        """If close() raises, reset still clears the singleton."""
        mock_store = AsyncMock()
        mock_store.close = AsyncMock(side_effect=RuntimeError("connection lost"))

        original_store = dependencies._neo4j_store
        original_flag = dependencies._neo4j_store_initialized
        try:
            dependencies._neo4j_store = mock_store
            dependencies._neo4j_store_initialized = True

            await dependencies.reset_neo4j_store()

            assert dependencies._neo4j_store is None
            assert dependencies._neo4j_store_initialized is False
        finally:
            dependencies._neo4j_store = original_store
            dependencies._neo4j_store_initialized = original_flag
