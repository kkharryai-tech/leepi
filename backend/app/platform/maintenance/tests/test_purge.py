"""Tests for purge deleted documents logic.

TDD: These tests are written FIRST, before the implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_conn():
    """Create a mock asyncpg connection."""
    conn = AsyncMock()
    conn.fetchval = AsyncMock()
    conn.fetch = AsyncMock()
    conn.execute = AsyncMock()
    conn.close = AsyncMock()
    return conn


@pytest.fixture
def mock_deleted_rows():
    """Sample soft-deleted document rows."""
    return [
        {"id": "doc-1", "title": "Test Doc 1", "storage_path": "org1/doc1.pdf", "org_id": "org-1"},
        {"id": "doc-2", "title": "Test Doc 2", "storage_path": "org1/doc2.pdf", "org_id": "org-1"},
        {"id": "doc-3", "title": "Test Doc 3", "storage_path": None, "org_id": "org-1"},
    ]


# Shared patch target prefix for store helpers imported into purge.py
_P = "app.platform.maintenance.purge"
# Shared patch target prefix for store helpers tested directly
_PS = "app.platform.maintenance.purge_stores"


class TestPurgeDeletedDocuments:
    """Tests for purge_deleted_documents() function."""

    @pytest.mark.asyncio
    async def test_dry_run_no_deletes(self, mock_conn, mock_deleted_rows):
        """Dry run should report stats but NOT execute any DELETE or VACUUM."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            3, 3, 0, 3, 10, "100 MB", "50 MB"  # stats queries
        ]
        mock_conn.fetch.return_value = mock_deleted_rows

        result = await purge_deleted_documents(mock_conn, dry_run=True)

        # No DELETE or VACUUM should be called
        delete_calls = [
            c for c in mock_conn.execute.call_args_list
            if "DELETE" in str(c) or "VACUUM" in str(c)
        ]
        assert len(delete_calls) == 0

    @pytest.mark.asyncio
    async def test_live_deletes_chunks(self, mock_conn, mock_deleted_rows):
        """Live mode should DELETE chunks for soft-deleted documents."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            3, 3, 0, 3, 10, "100 MB", "50 MB",  # pre-stats
            "90 MB", "45 MB", 0, 7,  # post-stats
        ]
        mock_conn.fetch.return_value = mock_deleted_rows
        mock_conn.execute.return_value = "DELETE 10"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 3},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={"neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0, "pg_entities_deleted": 0, "pg_edges_deleted": 0},
        ):
            result = await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        # Verify DELETE was called (chunks, classifications, timeline, kg_links, docs)
        execute_calls = mock_conn.execute.call_args_list
        delete_calls = [c for c in execute_calls if "DELETE" in str(c)]
        assert len(delete_calls) >= 1

    @pytest.mark.asyncio
    async def test_r2_cleanup_failure_continues_to_db(self, mock_conn, mock_deleted_rows):
        """R2/S3 failure should be logged but not block DB cleanup."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            3, 3, 0, 3, 10, "100 MB", "50 MB",
            "90 MB", "45 MB", 0, 7,
        ]
        mock_conn.fetch.return_value = mock_deleted_rows
        mock_conn.execute.return_value = "DELETE 3"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 3, "skipped": 0},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={"neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0, "pg_entities_deleted": 0, "pg_edges_deleted": 0},
        ):
            result = await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        # DB cleanup should still proceed despite R2 failure
        execute_calls = mock_conn.execute.call_args_list
        assert len(execute_calls) > 0

    @pytest.mark.asyncio
    async def test_vacuum_full_on_correct_tables(self, mock_conn):
        """VACUUM FULL should be executed on the correct tables."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            2, 2, 0, 2, 5, "100 MB", "50 MB",
            "80 MB", "40 MB", 0, 3,
        ]
        mock_conn.fetch.return_value = [
            {"id": "doc-1", "title": "T", "storage_path": None, "org_id": "o"},
        ]
        mock_conn.execute.return_value = "DELETE 1"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 1},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={"neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0, "pg_entities_deleted": 0, "pg_edges_deleted": 0},
        ):
            await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=True
            )

        vacuum_calls = [
            str(c) for c in mock_conn.execute.call_args_list
            if "VACUUM FULL" in str(c)
        ]
        assert len(vacuum_calls) >= 1

    @pytest.mark.asyncio
    async def test_vacuum_analyze_when_not_full(self, mock_conn):
        """When vacuum_full=False, should use VACUUM ANALYZE."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            1, 1, 0, 1, 2, "100 MB", "50 MB",
            "95 MB", "48 MB", 0, 1,
        ]
        mock_conn.fetch.return_value = [
            {"id": "doc-1", "title": "T", "storage_path": None, "org_id": "o"},
        ]
        mock_conn.execute.return_value = "DELETE 1"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 1},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={"neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0, "pg_entities_deleted": 0, "pg_edges_deleted": 0},
        ):
            await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        vacuum_calls = [
            str(c) for c in mock_conn.execute.call_args_list
            if "VACUUM ANALYZE" in str(c)
        ]
        assert len(vacuum_calls) >= 1

    @pytest.mark.asyncio
    async def test_no_deleted_docs_early_return(self, mock_conn):
        """When 0 soft-deleted docs, should skip all cleanup steps."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            0, 0, 0, 0, 0, "100 MB", "50 MB",  # 0 deleted docs
        ]

        result = await purge_deleted_documents(mock_conn, dry_run=False)

        assert result["docs_purged"] == 0
        # No DELETE or VACUUM should be called
        assert mock_conn.execute.call_count == 0

    @pytest.mark.asyncio
    async def test_returns_correct_stats(self, mock_conn, mock_deleted_rows):
        """Result dict should contain expected stat keys."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            3, 3, 0, 3, 10, "100 MB", "50 MB",
            "80 MB", "40 MB", 0, 7,
        ]
        mock_conn.fetch.return_value = mock_deleted_rows
        mock_conn.execute.return_value = "DELETE 3"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 2, "failed": 0, "skipped": 1},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={"neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0, "pg_entities_deleted": 0, "pg_edges_deleted": 0},
        ):
            result = await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        assert "docs_purged" in result
        assert "chunks_deleted" in result
        assert "db_size_before" in result
        assert "db_size_after" in result

    @pytest.mark.asyncio
    async def test_handles_db_error(self, mock_conn):
        """asyncpg.PostgresError on stats queries should propagate."""
        import asyncpg

        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = asyncpg.PostgresError("connection lost")

        with pytest.raises(asyncpg.PostgresError):
            await purge_deleted_documents(mock_conn, dry_run=False)

    @pytest.mark.asyncio
    async def test_batch_deletion_with_many_docs(self, mock_conn):
        """Documents should be deleted in batches of 500."""
        from app.platform.maintenance.purge import purge_deleted_documents

        # 600 deleted docs to trigger batch logic
        many_rows = [
            {"id": f"doc-{i}", "title": f"Doc {i}", "storage_path": None, "org_id": "org-1"}
            for i in range(600)
        ]
        mock_conn.fetchval.side_effect = [
            600, 600, 0, 600, 1000, "200 MB", "100 MB",
            "150 MB", "75 MB", 0, 400,
        ]
        mock_conn.fetch.return_value = many_rows
        mock_conn.execute.return_value = "DELETE 500"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 600},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={"neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0, "pg_entities_deleted": 0, "pg_edges_deleted": 0},
        ):
            result = await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        # Should have multiple DELETE calls (batches of 500)
        delete_calls = [
            c for c in mock_conn.execute.call_args_list
            if "DELETE" in str(c)
        ]
        assert len(delete_calls) >= 2  # At least 2 batches for 600 docs


class TestDeleteQdrantVectors:
    """Tests for delete_qdrant_vectors() — Qdrant text vector cleanup."""

    @pytest.fixture
    def mock_qdrant_client(self):
        """Create a mock sync QdrantClient."""
        client = MagicMock()
        client.delete = MagicMock()
        client.close = MagicMock()
        return client

    @pytest.fixture
    def mock_settings(self):
        """Mock settings with Qdrant config."""
        settings = MagicMock()
        settings.qdrant_url = "https://qdrant.example.com"
        settings.qdrant_api_key = "test-key"
        settings.qdrant_collection = "documents"
        settings.ENABLE_VISUAL_RETRIEVAL = False
        settings.visual_qdrant_collection = "documents_visual"
        return settings

    @pytest.mark.asyncio
    async def test_delete_qdrant_vectors_deletes_all_doc_vectors(
        self, mock_qdrant_client, mock_settings
    ):
        """Should call client.delete for each document with correct filter."""
        from app.platform.maintenance.purge_stores import delete_qdrant_vectors

        deleted_rows = [
            {"id": "doc-1", "org_id": "org-1"},
            {"id": "doc-2", "org_id": "org-1"},
        ]

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.QdrantClient",
            return_value=mock_qdrant_client,
        ):
            result = await delete_qdrant_vectors(deleted_rows)

        assert result["deleted"] == 2
        assert result["failed"] == 0
        assert mock_qdrant_client.delete.call_count == 2
        mock_qdrant_client.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_qdrant_vectors_graceful_on_connection_error(
        self, mock_qdrant_client, mock_settings
    ):
        """Connection errors should be logged, not crash the pipeline."""
        from app.platform.maintenance.purge_stores import delete_qdrant_vectors

        mock_qdrant_client.delete.side_effect = ConnectionError("timeout")
        deleted_rows = [{"id": "doc-1", "org_id": "org-1"}]

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.QdrantClient",
            return_value=mock_qdrant_client,
        ):
            result = await delete_qdrant_vectors(deleted_rows)

        assert result["failed"] == 1
        assert result["deleted"] == 0
        mock_qdrant_client.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_qdrant_vectors_skipped_when_not_installed(self):
        """If qdrant_client is not installed, should return all skipped."""
        from app.platform.maintenance.purge_stores import delete_qdrant_vectors

        deleted_rows = [{"id": "doc-1", "org_id": "org-1"}]

        with patch(
            f"{_PS}.QdrantClient",
            side_effect=ImportError("No module named 'qdrant_client'"),
        ), patch(
            f"{_PS}.get_settings",
            return_value=MagicMock(qdrant_url="https://x.com"),
        ):
            result = await delete_qdrant_vectors(deleted_rows)

        assert result["skipped"] == 1

    @pytest.mark.asyncio
    async def test_delete_qdrant_vectors_uses_timeout_30(
        self, mock_settings
    ):
        """Qdrant client must be instantiated with timeout=30 per CLAUDE.md."""
        from app.platform.maintenance.purge_stores import delete_qdrant_vectors

        deleted_rows = [{"id": "doc-1", "org_id": "org-1"}]
        mock_cls = MagicMock()
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.QdrantClient",
            mock_cls,
        ):
            await delete_qdrant_vectors(deleted_rows)

        mock_cls.assert_called_once_with(
            url=mock_settings.qdrant_url,
            api_key=mock_settings.qdrant_api_key,
            timeout=30,
        )


class TestDeleteVisualVectors:
    """Tests for delete_visual_vectors() — visual page vector cleanup."""

    @pytest.mark.asyncio
    async def test_delete_visual_vectors_deletes_all_page_vectors(self):
        """Should call delete_document for each doc when visual enabled."""
        from app.platform.maintenance.purge_stores import delete_visual_vectors

        mock_visual_store = MagicMock()
        mock_visual_store.delete_document = MagicMock()
        mock_visual_store.close = MagicMock()

        mock_settings = MagicMock()
        mock_settings.ENABLE_VISUAL_RETRIEVAL = True
        mock_settings.visual_qdrant_collection = "documents_visual"
        mock_settings.qdrant_url = "https://qdrant.example.com"
        mock_settings.qdrant_api_key = "test-key"

        deleted_rows = [
            {"id": "doc-1", "org_id": "org-1"},
            {"id": "doc-2", "org_id": "org-1"},
        ]

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.QdrantVisualStore",
            return_value=mock_visual_store,
        ):
            result = await delete_visual_vectors(deleted_rows)

        assert result["deleted"] == 2
        assert mock_visual_store.delete_document.call_count == 2
        mock_visual_store.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_visual_vectors_skipped_when_disabled(self):
        """When ENABLE_VISUAL_RETRIEVAL=False, should skip all."""
        from app.platform.maintenance.purge_stores import delete_visual_vectors

        mock_settings = MagicMock()
        mock_settings.ENABLE_VISUAL_RETRIEVAL = False

        deleted_rows = [{"id": "doc-1", "org_id": "org-1"}]

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ):
            result = await delete_visual_vectors(deleted_rows)

        assert result["skipped"] == 1
        assert result["deleted"] == 0

    @pytest.mark.asyncio
    async def test_delete_visual_vectors_graceful_on_failure(self):
        """Failure on individual doc should log warning, continue to next."""
        from app.platform.maintenance.purge_stores import delete_visual_vectors

        mock_visual_store = MagicMock()
        mock_visual_store.delete_document = MagicMock(
            side_effect=TimeoutError("qdrant timeout")
        )
        mock_visual_store.close = MagicMock()

        mock_settings = MagicMock()
        mock_settings.ENABLE_VISUAL_RETRIEVAL = True
        mock_settings.visual_qdrant_collection = "documents_visual"
        mock_settings.qdrant_url = "https://qdrant.example.com"
        mock_settings.qdrant_api_key = "test-key"

        deleted_rows = [{"id": "doc-1", "org_id": "org-1"}]

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.QdrantVisualStore",
            return_value=mock_visual_store,
        ):
            result = await delete_visual_vectors(deleted_rows)

        assert result["failed"] == 1
        assert result["deleted"] == 0


class TestDeleteNeo4jEntities:
    """Tests for delete_neo4j_entities() — Neo4j orphan entity cleanup."""

    @pytest.fixture
    def mock_conn(self):
        """Mock asyncpg connection."""
        conn = AsyncMock()
        conn.fetch = AsyncMock()
        conn.execute = AsyncMock()
        return conn

    @pytest.mark.asyncio
    async def test_removes_orphan_entities_and_edges(self, mock_conn):
        """Entities linked only to deleted docs should be removed from Neo4j + PG."""
        from app.platform.maintenance.purge_stores import delete_neo4j_entities

        # Entity "ent-1" is linked only to deleted doc "doc-1" → orphan
        mock_conn.fetch.return_value = [{"entity_id": "ent-1"}]
        mock_conn.execute.return_value = "DELETE 1"

        mock_driver = AsyncMock()
        mock_session = AsyncMock()
        mock_record = {"deleted_count": 1}
        mock_result = AsyncMock()
        mock_result.single = AsyncMock(return_value=mock_record)
        mock_result.consume = AsyncMock()
        mock_session.run = AsyncMock(return_value=mock_result)
        mock_driver.session = MagicMock(return_value=mock_session)
        mock_driver.close = AsyncMock()

        mock_settings = MagicMock()
        mock_settings.neo4j_uri = "bolt://neo4j:7687"
        mock_settings.neo4j_username = "neo4j"
        mock_settings.neo4j_password = "test"
        mock_settings.neo4j_database = "neo4j"
        mock_settings.kg_neo4j_pool_size = 5
        mock_settings.kg_neo4j_connection_timeout_seconds = 10

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.AsyncGraphDatabase",
        ) as mock_agd:
            mock_agd.driver.return_value = mock_driver
            result = await delete_neo4j_entities(mock_conn, ["doc-1"])

        assert result["neo4j_entities_deleted"] >= 1
        mock_session.run.assert_called()
        mock_driver.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_keeps_entities_shared_with_live_docs(self, mock_conn):
        """Entities linked to both deleted AND live docs must NOT be removed."""
        from app.platform.maintenance.purge_stores import delete_neo4j_entities

        # No orphan entities — all are shared with live docs
        mock_conn.fetch.return_value = []

        mock_settings = MagicMock()
        mock_settings.neo4j_uri = "bolt://neo4j:7687"
        mock_settings.neo4j_username = "neo4j"
        mock_settings.neo4j_password = "test"
        mock_settings.neo4j_database = "neo4j"
        mock_settings.kg_neo4j_pool_size = 5
        mock_settings.kg_neo4j_connection_timeout_seconds = 10

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ):
            result = await delete_neo4j_entities(mock_conn, ["doc-1"])

        assert result["neo4j_entities_deleted"] == 0
        assert result["pg_entities_deleted"] == 0

    @pytest.mark.asyncio
    async def test_skipped_when_neo4j_not_configured(self, mock_conn):
        """When neo4j_uri is not set, Neo4j step should be skipped (PG still runs)."""
        from app.platform.maintenance.purge_stores import delete_neo4j_entities

        mock_conn.fetch.return_value = [{"entity_id": "ent-1"}]
        mock_conn.execute.return_value = "DELETE 1"

        mock_settings = MagicMock()
        mock_settings.neo4j_uri = ""  # Not configured

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ):
            result = await delete_neo4j_entities(mock_conn, ["doc-1"])

        # Neo4j skipped but PG cleanup should still run
        assert result["neo4j_entities_deleted"] == 0
        assert result["pg_entities_deleted"] >= 0

    @pytest.mark.asyncio
    async def test_graceful_on_neo4j_connection_error(self, mock_conn):
        """Neo4j connection failure should be logged, PG cleanup still runs."""
        from app.platform.maintenance.purge_stores import delete_neo4j_entities

        mock_conn.fetch.return_value = [{"entity_id": "ent-1"}]
        mock_conn.execute.return_value = "DELETE 1"

        mock_settings = MagicMock()
        mock_settings.neo4j_uri = "bolt://neo4j:7687"
        mock_settings.neo4j_username = "neo4j"
        mock_settings.neo4j_password = "test"
        mock_settings.neo4j_database = "neo4j"
        mock_settings.kg_neo4j_pool_size = 5
        mock_settings.kg_neo4j_connection_timeout_seconds = 10

        with patch(
            f"{_PS}.get_settings",
            return_value=mock_settings,
        ), patch(
            f"{_PS}.AsyncGraphDatabase",
        ) as mock_agd:
            mock_agd.driver.side_effect = ConnectionError("neo4j down")
            result = await delete_neo4j_entities(mock_conn, ["doc-1"])

        # Neo4j failed but PG cleanup should still run
        assert result["neo4j_entities_deleted"] == 0
        # PG edges + entities still cleaned
        pg_delete_calls = [
            c for c in mock_conn.execute.call_args_list
            if "DELETE" in str(c)
        ]
        assert len(pg_delete_calls) >= 1


class TestPurgeFullPipeline:
    """Integration tests — full pipeline with all stores mocked."""

    @pytest.fixture
    def mock_conn(self):
        """Mock asyncpg connection."""
        conn = AsyncMock()
        conn.fetchval = AsyncMock()
        conn.fetch = AsyncMock()
        conn.execute = AsyncMock()
        return conn

    @pytest.mark.asyncio
    async def test_full_pipeline_calls_all_cleanup_steps(self, mock_conn):
        """Purge should call R2 + Qdrant + Visual + Neo4j + DB + VACUUM in order."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            2, 2, 0, 2, 5, "100 MB", "50 MB",  # pre-stats
            "80 MB", "40 MB", 0, 3,  # post-stats
        ]
        mock_conn.fetch.return_value = [
            {"id": "doc-1", "title": "T", "storage_path": "p", "org_id": "o"},
        ]
        mock_conn.execute.return_value = "DELETE 1"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 1, "failed": 0, "skipped": 0},
        ) as mock_r2, patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 1, "failed": 0, "skipped": 0},
        ) as mock_qdrant, patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 1, "failed": 0, "skipped": 0},
        ) as mock_visual, patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={
                "neo4j_entities_deleted": 1, "neo4j_edges_deleted": 0,
                "pg_entities_deleted": 1, "pg_edges_deleted": 0,
            },
        ) as mock_neo4j:
            result = await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        # All steps called
        mock_r2.assert_awaited_once()
        mock_qdrant.assert_awaited_once()
        mock_visual.assert_awaited_once()
        mock_neo4j.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_result_dict_includes_all_new_fields(self, mock_conn):
        """Return dict should include qdrant, visual, and neo4j fields."""
        from app.platform.maintenance.purge import purge_deleted_documents

        mock_conn.fetchval.side_effect = [
            1, 1, 0, 1, 2, "100 MB", "50 MB",
            "90 MB", "45 MB", 0, 1,
        ]
        mock_conn.fetch.return_value = [
            {"id": "doc-1", "title": "T", "storage_path": None, "org_id": "o"},
        ]
        mock_conn.execute.return_value = "DELETE 1"

        with patch(
            f"{_P}.delete_r2_files",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 1},
        ), patch(
            f"{_P}.delete_qdrant_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 1, "failed": 0, "skipped": 0},
        ), patch(
            f"{_P}.delete_visual_vectors",
            new_callable=AsyncMock,
            return_value={"deleted": 0, "failed": 0, "skipped": 1},
        ), patch(
            f"{_P}.delete_neo4j_entities",
            new_callable=AsyncMock,
            return_value={
                "neo4j_entities_deleted": 0, "neo4j_edges_deleted": 0,
                "pg_entities_deleted": 0, "pg_edges_deleted": 0,
            },
        ):
            result = await purge_deleted_documents(
                mock_conn, dry_run=False, vacuum_full=False
            )

        # New fields present
        assert "qdrant_deleted" in result
        assert "qdrant_failed" in result
        assert "visual_deleted" in result
        assert "visual_failed" in result
        assert "neo4j_entities_deleted" in result
        assert "pg_entities_deleted" in result
        assert "pg_edges_deleted" in result
        # Existing fields still present
        assert "docs_purged" in result
        assert "chunks_deleted" in result
        assert "r2_deleted" in result
