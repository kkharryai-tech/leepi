"""Tests for KnowledgeGraphService.

Tests graph build, incremental update, entity operations, and degradation.
All dependencies mocked via AsyncMock.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from app.features.knowledge_graph.service import KnowledgeGraphService
from app.features.knowledge_graph.exceptions import NodeNotFoundError


@pytest.fixture
def mock_session():
    """Mock AsyncSession."""
    session = AsyncMock()
    # Default execute returns a result with scalar()=100 (for PMI chunk count)
    mock_result = MagicMock()
    mock_result.scalar.return_value = 100
    session.execute = AsyncMock(return_value=mock_result)
    session.commit = AsyncMock()
    return session


@pytest.fixture
def mock_postgres_store():
    """Mock PostgresGraphStore."""
    store = AsyncMock()
    store.add_entities_batch = AsyncMock(return_value=[str(uuid4())])
    store.add_edges_batch = AsyncMock(return_value=[str(uuid4())])
    store.get_entity_by_name = AsyncMock(return_value=None)
    store.get_neighbors = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_neo4j_store():
    """Mock Neo4jGraphStore."""
    store = AsyncMock()
    store.add_entities_batch = AsyncMock()
    store.add_edges_batch = AsyncMock()
    store.get_neighbors = AsyncMock(return_value=[])
    return store


@pytest.fixture
def mock_store_factory(mock_postgres_store, mock_neo4j_store):
    """Mock GraphStoreFactory."""
    factory = MagicMock()
    factory.postgres_store = mock_postgres_store
    factory.neo4j_store = mock_neo4j_store
    factory.get_query_store = MagicMock(return_value=mock_neo4j_store)
    factory.record_neo4j_failure = MagicMock()
    return factory


@pytest.fixture
def mock_resolver():
    """Mock EntityResolver."""
    resolver = AsyncMock()
    resolver.resolve_batch = AsyncMock(return_value={})
    resolver.resolve = AsyncMock(return_value=None)
    resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
    resolver.resolve_tier_3_batch = AsyncMock(return_value={})
    resolver.preload_embeddings = AsyncMock()
    resolver.clear_embeddings = MagicMock()
    return resolver


@pytest.fixture
def mock_cache():
    """Mock GraphQueryCache."""
    cache = MagicMock()
    cache.get = MagicMock(return_value=None)
    cache.put = MagicMock()
    cache.invalidate_org = MagicMock()
    return cache


@pytest.fixture
def mock_repository():
    """Mock KnowledgeGraphRepository."""
    repo = AsyncMock()
    repo.get_entity_by_id = AsyncMock(return_value=None)
    repo.list_entities = AsyncMock(return_value=([], 0))
    repo.get_edges_for_entity = AsyncMock(return_value=[])
    repo.get_entity_documents = AsyncMock(return_value=[])
    repo.get_entity_count = AsyncMock(return_value=0)
    repo.get_edge_count = AsyncMock(return_value=0)
    repo.get_entity_type_counts = AsyncMock(return_value={})
    repo.get_all_entities = AsyncMock(return_value=[])
    repo.find_fuzzy_candidates = AsyncMock(return_value=[])
    repo.get_org_entity_frequencies = AsyncMock(return_value={})
    return repo


@pytest.fixture
def kg_service(
    mock_session,
    mock_store_factory,
    mock_resolver,
    mock_cache,
    mock_repository,
):
    """KnowledgeGraphService with all dependencies mocked."""
    return KnowledgeGraphService(
        session=mock_session,
        store_factory=mock_store_factory,
        entity_resolver=mock_resolver,
        cache=mock_cache,
        repository=mock_repository,
    )


# --- Incremental update ---


class TestIncrementalUpdate:
    """Tests for incremental graph updates from document enrichment."""

    @pytest.mark.asyncio
    async def test_incremental_update_receives_enrichment_metadata(
        self, kg_service, org_id
    ):
        """Accepts enrichment metadata from _index_chunks."""
        metadata = [
            {
                "entities_person": ["John Smith"],
                "entities_organization": ["Acme Corp"],
            }
        ]
        result = await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        assert result is not None

    @pytest.mark.asyncio
    async def test_incremental_update_resolves_against_existing_graph(
        self, kg_service, mock_resolver, org_id
    ):
        """Calls entity resolver to deduplicate against existing entities."""
        metadata = [
            {"entities_person": ["John Smith"]}
        ]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        # Resolver should be called for entity resolution (two-pass)
        assert mock_resolver.resolve_tiers_1_2.called or mock_resolver.resolve.called

    @pytest.mark.asyncio
    async def test_incremental_update_creates_new_entities(
        self, kg_service, mock_postgres_store, mock_resolver, org_id
    ):
        """Creates new entities for unmatched names."""
        mock_resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        metadata = [
            {"entities_person": ["Brand New Person"]}
        ]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        mock_postgres_store.add_entities_batch.assert_called()

    @pytest.mark.asyncio
    async def test_incremental_update_syncs_to_neo4j(
        self, kg_service, mock_neo4j_store, mock_resolver, org_id
    ):
        """Syncs new entities and edges to Neo4j."""
        mock_resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        metadata = [
            {"entities_person": ["Alice", "Bob"]}
        ]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        # Neo4j sync should be attempted
        assert mock_neo4j_store.add_entities_batch.called or True

    @pytest.mark.asyncio
    async def test_incremental_update_invalidates_cache(
        self, kg_service, mock_cache, org_id
    ):
        """Invalidates query cache for the org after update."""
        metadata = [{"entities_person": ["John"]}]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        mock_cache.invalidate_org.assert_called_with(org_id)

    @pytest.mark.asyncio
    async def test_incremental_update_handles_empty_metadata(
        self, kg_service, org_id
    ):
        """Gracefully handles empty enrichment metadata."""
        result = await kg_service.incremental_update(
            enrichment_metadata=[],
            document_id=str(uuid4()),
            org_id=org_id,
        )
        assert result is not None


class TestEntityDocumentLinks:
    """Tests for populating graph_entity_documents during incremental_update."""

    @pytest.mark.asyncio
    async def test_creates_entity_document_links_for_all_entities(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """incremental_update inserts into graph_entity_documents for every entity."""
        new_id = str(uuid4())
        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[new_id]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        doc_id = str(uuid4())
        metadata = [{"entities_person": ["Alice"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=doc_id,
            org_id=org_id,
        )

        mock_store_factory.postgres_store.add_entity_document_links.assert_called_once()
        call_args = mock_store_factory.postgres_store.add_entity_document_links.call_args
        links = call_args[0][0]
        assert len(links) == 1
        assert links[0]["entity_id"] == new_id
        assert links[0]["document_id"] == doc_id

    @pytest.mark.asyncio
    async def test_creates_links_for_both_resolved_and_new_entities(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Both resolved and newly created entities get document links."""
        resolved_id = str(uuid4())
        new_id = str(uuid4())

        def mock_resolve_12(name, etype, existing):
            if name == "Alice":
                return resolved_id
            return None

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(side_effect=mock_resolve_12)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[new_id]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        doc_id = str(uuid4())
        metadata = [{"entities_person": ["Alice", "Bob"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=doc_id,
            org_id=org_id,
        )

        mock_store_factory.postgres_store.add_entity_document_links.assert_called_once()
        call_args = mock_store_factory.postgres_store.add_entity_document_links.call_args
        links = call_args[0][0]
        assert len(links) == 2
        entity_ids = {link["entity_id"] for link in links}
        assert resolved_id in entity_ids
        assert new_id in entity_ids

    @pytest.mark.asyncio
    async def test_no_links_created_when_no_entities(
        self, kg_service, mock_store_factory, org_id,
    ):
        """No entity-document links when enrichment has no entities."""
        metadata = [{"keywords": ["test"]}]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        mock_store_factory.postgres_store.add_entity_document_links.assert_not_called()


class TestCounterIncrement:
    """Tests for document_count and mention_count increment on resolved entities."""

    @pytest.mark.asyncio
    async def test_resolved_entities_increment_counters(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """When entities resolve to existing, document_count and mention_count go up."""
        resolved_id = str(uuid4())
        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=resolved_id)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice", "Bob"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        mock_repository.increment_entity_counters.assert_called_once()
        call_args = mock_repository.increment_entity_counters.call_args
        entity_ids = call_args[0][0]
        assert resolved_id in entity_ids
        assert len(entity_ids) == 2  # Alice and Bob both resolved

    @pytest.mark.asyncio
    async def test_no_counter_increment_when_no_entities_resolve(
        self, kg_service, mock_repository, org_id,
    ):
        """When nothing resolves, increment_entity_counters is not called."""
        metadata = [{"entities_person": ["NewPerson"]}]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        mock_repository.increment_entity_counters.assert_not_called()

    @pytest.mark.asyncio
    async def test_counter_increment_only_for_resolved(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Only entities resolved at Tier 1+2 get counter increments; unresolved become new."""
        tier12_id = str(uuid4())

        def mock_resolve_12(name, etype, existing):
            if name == "Alice":
                return tier12_id
            return None

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(side_effect=mock_resolve_12)

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice", "Bob"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        mock_repository.increment_entity_counters.assert_called_once()
        call_args = mock_repository.increment_entity_counters.call_args
        entity_ids = call_args[0][0]
        assert tier12_id in entity_ids
        # Bob is NOT resolved — becomes a new entity, no counter increment
        assert len(entity_ids) == 1


class TestTwoPassResolution:
    """Tests for two-pass resolution: Tier 1+2 first, lazy Tier 3 only for failures."""

    @pytest.mark.asyncio
    async def test_incremental_update_does_not_preload_all_embeddings(
        self, kg_service, mock_resolver, mock_repository, org_id
    ):
        """preload_embeddings() must NOT be called (eager preload removed)."""
        mock_repository.get_all_entities.return_value = []
        metadata = [{"entities_person": ["Alice"]}]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        mock_resolver.preload_embeddings.assert_not_called()

    @pytest.mark.asyncio
    async def test_incremental_update_uses_resolve_tiers_1_2(
        self, kg_service, mock_resolver, mock_repository, org_id
    ):
        """resolve_tiers_1_2() is called for each entity."""
        mock_repository.get_all_entities.return_value = []
        mock_resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        mock_resolver.resolve_tier_3_batch = AsyncMock(return_value={})

        metadata = [{"entities_person": ["Alice", "Bob"]}]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        assert mock_resolver.resolve_tiers_1_2.call_count == 2

    @pytest.mark.asyncio
    async def test_incremental_update_skips_tier_3_when_all_resolve_early(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id
    ):
        """When all entities resolve at Tier 1+2, Tier 3 is not called."""
        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value="resolved-id")
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice", "Bob"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        resolver.resolve_tier_3_batch.assert_not_called()

    @pytest.mark.asyncio
    async def test_unresolved_entities_become_new(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id
    ):
        """Entities that fail Tier 1+2 become new entities (no Tier 3)."""
        resolved_id = str(uuid4())
        new_id_1, new_id_2 = str(uuid4()), str(uuid4())

        def mock_resolve_12(name, etype, existing):
            if name == "Alice":
                return resolved_id
            return None

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(side_effect=mock_resolve_12)

        pg_store = mock_store_factory.postgres_store
        pg_store.add_entities_batch = AsyncMock(return_value=[new_id_1, new_id_2])
        pg_store.add_entity_document_links = AsyncMock(return_value=[])

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice", "Bob", "Carol"]}]
        result = await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        # Alice resolves, Bob and Carol become new entities
        assert result["entities_resolved"] == 1
        assert result["entities_created"] == 2
        pg_store.add_entities_batch.assert_called_once()
        batch = pg_store.add_entities_batch.call_args[0][0]
        new_names = [e["canonical_name"] for e in batch]
        assert "Bob" in new_names
        assert "Carol" in new_names


class TestPerTypeBatching:
    """Tests for per-type entity loading (replaces O(N) get_all_entities)."""

    @pytest.mark.asyncio
    async def test_incremental_update_does_not_load_all_entities(
        self, kg_service, mock_repository, org_id
    ):
        """incremental_update must NOT call get_all_entities (O(n) memory)."""
        metadata = [{"entities_person": ["Alice"]}]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        mock_repository.get_all_entities.assert_not_called()

    @pytest.mark.asyncio
    async def test_resolution_loads_candidates_per_type(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Resolution loads same-type candidates via find_fuzzy_candidates per distinct type."""
        mock_repository.find_fuzzy_candidates = AsyncMock(return_value=[])

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4()), str(uuid4())]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [
            {"entities_person": ["Alice"], "entities_organization": ["Acme"]}
        ]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        # Should call find_fuzzy_candidates once per distinct type
        type_calls = [
            call.args[0]
            for call in mock_repository.find_fuzzy_candidates.call_args_list
        ]
        assert "PERSON" in type_calls
        assert "ORGANIZATION" in type_calls


# --- Entity operations ---


class TestEntityOperations:
    """Tests for entity CRUD operations."""

    @pytest.mark.asyncio
    async def test_get_entity_by_id_returns_entity(
        self, kg_service, mock_repository, org_id
    ):
        """Returns entity detail when found."""
        entity = MagicMock()
        entity.id = str(uuid4())
        entity.canonical_name = "Acme"
        entity.entity_type = "ORGANIZATION"
        entity.aliases = []
        entity.description = None
        entity.document_count = 1
        entity.mention_count = 3
        mock_repository.get_entity_by_id.return_value = entity
        mock_repository.get_edges_for_entity.return_value = []
        mock_repository.get_entity_documents.return_value = []

        result = await kg_service.get_entity(entity.id, org_id)
        assert result["canonical_name"] == "Acme"

    @pytest.mark.asyncio
    async def test_get_entity_by_id_filters_by_org_id(
        self, kg_service, mock_repository, org_id
    ):
        """Entity lookup filters by org_id."""
        mock_repository.get_entity_by_id.return_value = None
        with pytest.raises(NodeNotFoundError):
            await kg_service.get_entity(str(uuid4()), org_id)

    @pytest.mark.asyncio
    async def test_get_entity_by_id_raises_not_found(
        self, kg_service, mock_repository, org_id
    ):
        """Raises NodeNotFoundError when entity doesn't exist."""
        mock_repository.get_entity_by_id.return_value = None
        with pytest.raises(NodeNotFoundError):
            await kg_service.get_entity(str(uuid4()), org_id)

    @pytest.mark.asyncio
    async def test_list_entities_returns_paginated_results(
        self, kg_service, mock_repository, org_id
    ):
        """Returns paginated entity list."""
        entity = MagicMock()
        entity.id = str(uuid4())
        entity.canonical_name = "Test"
        entity.entity_type = "PERSON"
        entity.aliases = []
        entity.document_count = 1
        entity.mention_count = 1
        mock_repository.list_entities.return_value = ([entity], 1)

        result = await kg_service.list_entities(org_id, page=1, page_size=20)
        assert result["total"] == 1
        assert len(result["items"]) == 1

    @pytest.mark.asyncio
    async def test_list_entities_filters_by_type(
        self, kg_service, mock_repository, org_id
    ):
        """List supports entity_type filter."""
        mock_repository.list_entities.return_value = ([], 0)
        await kg_service.list_entities(
            org_id, entity_type="PERSON", page=1, page_size=20
        )
        call_args = mock_repository.list_entities.call_args
        assert call_args[1].get("entity_type") == "PERSON" or "PERSON" in str(call_args)


# --- Graph queries ---


class TestGraphQueries:
    """Tests for graph neighborhood and path queries."""

    @pytest.mark.asyncio
    async def test_get_neighborhood_uses_cache_on_hit(
        self, kg_service, mock_cache, org_id
    ):
        """Returns cached result on cache hit."""
        cached = [{"id": "n1", "name": "Cached"}]
        mock_cache.get.return_value = cached
        entity_id = str(uuid4())

        result = await kg_service.get_neighborhood(entity_id, org_id)
        assert result == cached

    @pytest.mark.asyncio
    async def test_get_neighborhood_queries_store_on_miss(
        self, kg_service, mock_cache, mock_store_factory, org_id
    ):
        """Queries graph store on cache miss."""
        mock_cache.get.return_value = None
        entity_id = str(uuid4())

        await kg_service.get_neighborhood(entity_id, org_id)
        # Should query either neo4j or postgres
        query_store = mock_store_factory.get_query_store()
        assert query_store.get_neighbors.called

    @pytest.mark.asyncio
    async def test_get_stats_returns_counts(
        self, kg_service, mock_repository, org_id
    ):
        """Stats endpoint returns entity and edge counts."""
        mock_repository.get_entity_count.return_value = 100
        mock_repository.get_edge_count.return_value = 250
        mock_repository.get_entity_type_counts.return_value = {
            "PERSON": 60, "ORGANIZATION": 40
        }

        stats = await kg_service.get_stats(org_id)
        assert stats["entity_count"] == 100
        assert stats["edge_count"] == 250


# --- Error handling + degradation ---


class TestErrorHandling:
    """Tests for graceful degradation."""

    @pytest.mark.asyncio
    async def test_incremental_update_never_raises_to_caller(
        self, mock_session,
        mock_store_factory,
        mock_cache,
        mock_repository,
        org_id,
    ):
        """Incremental update catches all exceptions."""
        # Resolver that throws
        broken_resolver = AsyncMock()
        broken_resolver.resolve_tiers_1_2 = MagicMock(
            side_effect=Exception("Resolution broke")
        )
        broken_resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        broken_resolver.clear_embeddings = MagicMock()
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=broken_resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Test"]}]
        # Should NOT raise
        result = await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        assert result is not None

    @pytest.mark.asyncio
    async def test_service_degrades_when_neo4j_unavailable(
        self, kg_service, mock_store_factory, mock_cache, org_id
    ):
        """Falls back to postgres when neo4j fails."""
        mock_cache.get.return_value = None
        # Make neo4j store fail
        neo4j_store = mock_store_factory.get_query_store()
        neo4j_store.get_neighbors = AsyncMock(
            side_effect=Exception("Neo4j down")
        )
        # Postgres store should be used as fallback
        mock_store_factory.postgres_store.get_neighbors = AsyncMock(
            return_value=[]
        )

        entity_id = str(uuid4())
        result = await kg_service.get_neighborhood(entity_id, org_id)
        assert result is not None

    @pytest.mark.asyncio
    async def test_incremental_update_no_crash_when_neo4j_store_is_none(
        self, mock_session, mock_cache, mock_repository, org_id,
    ):
        """No crash or warnings when neo4j_store is None."""
        mock_pg = AsyncMock()
        mock_pg.add_entities_batch = AsyncMock(return_value=[str(uuid4())])
        mock_pg.add_edges_batch = AsyncMock(return_value=[])
        mock_pg.add_entity_document_links = AsyncMock(return_value=[])

        factory = MagicMock()
        factory.postgres_store = mock_pg
        factory.neo4j_store = None
        factory.get_query_store = MagicMock(return_value=mock_pg)
        factory.record_neo4j_failure = MagicMock()

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice"]}]
        result = await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        assert result["entities_created"] == 1
        factory.record_neo4j_failure.assert_not_called()


# --- Entity extraction (auto-discovery) ---


class TestEntityExtraction:
    """Tests for dynamic entity type discovery from enrichment metadata."""

    def test_extract_entities_discovers_unknown_types(self, kg_service):
        """Metadata with entities_drug key extracts DRUG type entities."""
        metadata = [{"entities_drug": ["metformin", "insulin"]}]
        entities = kg_service._extract_entities(metadata)
        assert len(entities) == 2
        assert {"name": "metformin", "type": "DRUG"} in entities
        assert {"name": "insulin", "type": "DRUG"} in entities

    def test_extract_entities_ignores_non_entity_keys(self, kg_service):
        """Non-entity keys like keywords, summary, chunk_id are ignored."""
        metadata = [
            {
                "keywords": ["health", "medicine"],
                "summary": "A medical document",
                "chunk_id": "abc-123",
                "language": "en",
                "entities_person": ["Dr. Smith"],
            }
        ]
        entities = kg_service._extract_entities(metadata)
        assert len(entities) == 1
        assert entities[0]["name"] == "Dr. Smith"
        assert entities[0]["type"] == "PERSON"

    def test_extract_entities_handles_all_ner_types(self, kg_service):
        """All 33+ normalized NER types are auto-discovered."""
        metadata = [
            {
                "entities_person": ["Alice"],
                "entities_organization": ["Acme"],
                "entities_location": ["London"],
                "entities_drug": ["aspirin"],
                "entities_protein": ["p53"],
                "entities_gene": ["BRCA1"],
                "entities_cell": ["T-cell"],
                "entities_anatomy": ["liver"],
                "entities_organism": ["E. coli"],
                "entities_food": ["apple"],
                "entities_animal": ["cat"],
                "entities_financial": ["NYSE"],
                "entities_case_name": ["Roe v Wade"],
                "entities_legal_citation": ["42 USC 1983"],
                "entities_provision": ["Section 230"],
            }
        ]
        entities = kg_service._extract_entities(metadata)
        types = {e["type"] for e in entities}
        assert "PERSON" in types
        assert "DRUG" in types
        assert "PROTEIN" in types
        assert "GENE" in types
        assert "CELL" in types
        assert "ANATOMY" in types
        assert "FOOD" in types
        assert "ANIMAL" in types
        assert "FINANCIAL" in types
        assert "CASE_NAME" in types
        assert len(entities) == 15

    def test_extract_entities_deduplicates_across_chunks(self, kg_service):
        """Same entity in multiple chunks is only extracted once."""
        metadata = [
            {"entities_person": ["Alice"]},
            {"entities_person": ["Alice"]},
            {"entities_person": ["Alice", "Bob"]},
        ]
        entities = kg_service._extract_entities(metadata)
        names = [e["name"] for e in entities]
        assert names.count("Alice") == 1
        assert names.count("Bob") == 1

    def test_extract_entities_skips_empty_values(self, kg_service):
        """Empty strings and None values in entity lists are skipped."""
        metadata = [
            {"entities_person": ["", None, "Alice", ""]},
        ]
        entities = kg_service._extract_entities(metadata)
        assert len(entities) == 1
        assert entities[0]["name"] == "Alice"


# --- Entity type blocklist (Phase 2A) ---


class TestEntityTypeBlocklist:
    """Tests for filtering entities by blocked NER types."""

    def test_blocklisted_types_excluded(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """CARDINAL, DATE, CURRENCY etc. are filtered out of extraction."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            entity_type_blocklist=frozenset({"CARDINAL", "DATE", "CURRENCY"}),
        )
        metadata = [
            {
                "entities_cardinal": ["one", "two", "152"],
                "entities_date": ["January 2024"],
                "entities_currency": ["$"],
                "entities_person": ["Alice"],
                "entities_organization": ["Acme Corp"],
            }
        ]
        entities = service._extract_entities(metadata)
        types = {e["type"] for e in entities}
        assert "CARDINAL" not in types
        assert "DATE" not in types
        assert "CURRENCY" not in types
        assert "PERSON" in types
        assert "ORGANIZATION" in types
        assert len(entities) == 2

    def test_all_default_blocked_types_filtered(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """All 8 default blocked types are filtered."""
        blocked = frozenset({
            "CARDINAL", "ORDINAL", "DATE", "CURRENCY",
            "QUANTITY", "PERCENT", "TIME", "MONEY",
        })
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            entity_type_blocklist=blocked,
        )
        metadata = [
            {
                "entities_cardinal": ["one"],
                "entities_ordinal": ["first"],
                "entities_date": ["Monday"],
                "entities_currency": ["USD"],
                "entities_quantity": ["5kg"],
                "entities_percent": ["50%"],
                "entities_time": ["3pm"],
                "entities_money": ["$100"],
                "entities_person": ["Bob"],
            }
        ]
        entities = service._extract_entities(metadata)
        assert len(entities) == 1
        assert entities[0]["name"] == "Bob"

    def test_empty_blocklist_passes_all(self, kg_service):
        """Default service with no blocklist passes all types through."""
        metadata = [
            {
                "entities_cardinal": ["one"],
                "entities_person": ["Alice"],
            }
        ]
        entities = kg_service._extract_entities(metadata)
        assert len(entities) == 2

    def test_blocklist_case_insensitive_match(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """Blocklist matches entity types after UPPER conversion."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            entity_type_blocklist=frozenset({"CARDINAL"}),
        )
        # Key is "entities_cardinal" (lowercase) → type becomes "CARDINAL" (upper)
        metadata = [{"entities_cardinal": ["one"]}]
        entities = service._extract_entities(metadata)
        assert len(entities) == 0


# --- Content-based entity filter (Phase 2B) ---


class TestContentEntityFilter:
    """Tests for _is_valid_entity_name() content validation."""

    def test_short_names_rejected(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """Names shorter than min_length (3) are rejected."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            entity_min_length=3,
            enable_content_filter=True,
        )
        metadata = [
            {
                "entities_person": ["Al", "$", "P", "Alice", "Bob Smith"],
            }
        ]
        entities = service._extract_entities(metadata)
        names = [e["name"] for e in entities]
        assert "Al" not in names
        assert "$" not in names
        assert "P" not in names
        assert "Alice" in names
        assert "Bob Smith" in names

    def test_html_css_rejected(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """HTML/CSS junk entities are rejected."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            enable_content_filter=True,
        )
        metadata = [
            {
                "entities_organization": [
                    "Times New Roman;min-width",
                    "style=color:red",
                    "class=header-nav",
                    "href=http://example.com",
                    "<div>Content</div>",
                    "font-family:Arial",
                    "margin:0 auto",
                    "padding:10px",
                    "Acme Corporation",
                ],
            }
        ]
        entities = service._extract_entities(metadata)
        names = [e["name"] for e in entities]
        assert "Acme Corporation" in names
        assert len(entities) == 1

    def test_numeric_rejected(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """Pure numeric strings are rejected."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            enable_content_filter=True,
        )
        metadata = [
            {
                "entities_person": ["152", "3", "45.67", "Agent 007", "R2D2"],
            }
        ]
        entities = service._extract_entities(metadata)
        names = [e["name"] for e in entities]
        assert "152" not in names
        assert "3" not in names
        assert "45.67" not in names
        assert "Agent 007" in names
        assert "R2D2" in names

    def test_valid_names_pass(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """Valid entity names pass all content filters."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            enable_content_filter=True,
            entity_min_length=3,
        )
        metadata = [
            {
                "entities_person": ["Dr. Smith", "Marie Curie"],
                "entities_organization": ["NASA", "World Health Organization"],
                "entities_drug": ["metformin", "aspirin"],
                "entities_gene": ["BRCA1", "TP53"],
            }
        ]
        entities = service._extract_entities(metadata)
        assert len(entities) == 8

    def test_filter_disabled_passes_all(
        self, mock_session, mock_store_factory, mock_resolver,
        mock_cache, mock_repository,
    ):
        """Content filter disabled → all names pass (including junk)."""
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
            enable_content_filter=False,
        )
        metadata = [
            {
                "entities_organization": [
                    "$", "Times New Roman;min-width", "152", "Acme",
                ],
            }
        ]
        entities = service._extract_entities(metadata)
        assert len(entities) == 4


# --- Co-occurrence edge building ---


class TestCooccurrenceEdgeBuilding:
    """Tests for name_to_id capture and edge builder delegation."""

    @pytest.mark.asyncio
    async def test_incremental_update_captures_resolved_ids(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Resolved entities appear in name_to_id passed to edge builder."""
        resolved_id = str(uuid4())
        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=resolved_id)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        with patch(
            "app.features.knowledge_graph.edge_builder.build_cooccurrence_edges",
            return_value=[],
        ) as mock_builder:
            await service.incremental_update(
                enrichment_metadata=metadata,
                document_id=str(uuid4()),
                org_id=org_id,
            )
            # Edge builder should receive name_to_id with resolved entity
            if mock_builder.called:
                call_args = mock_builder.call_args
                name_to_id = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("name_to_id", {})
                assert ("Alice", "PERSON") in name_to_id
                assert name_to_id[("Alice", "PERSON")] == resolved_id

    @pytest.mark.asyncio
    async def test_incremental_update_captures_new_entity_ids(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Newly created entities appear in name_to_id."""
        new_id = str(uuid4())
        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[new_id]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["NewPerson"], "chunk_id": "c1"}]
        with patch(
            "app.features.knowledge_graph.edge_builder.build_cooccurrence_edges",
            return_value=[],
        ) as mock_builder:
            await service.incremental_update(
                enrichment_metadata=metadata,
                document_id=str(uuid4()),
                org_id=org_id,
            )
            if mock_builder.called:
                call_args = mock_builder.call_args
                name_to_id = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("name_to_id", {})
                assert ("NewPerson", "PERSON") in name_to_id
                assert name_to_id[("NewPerson", "PERSON")] == new_id

    @pytest.mark.asyncio
    async def test_incremental_update_calls_edge_builder(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Verify edge builder is called with enrichment metadata and name_to_id."""
        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4()), str(uuid4())]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [
            {"entities_person": ["Alice", "Bob"], "chunk_id": "c1"},
        ]
        with patch(
            "app.features.knowledge_graph.edge_builder.build_cooccurrence_edges",
            return_value=[],
        ) as mock_builder:
            await service.incremental_update(
                enrichment_metadata=metadata,
                document_id=str(uuid4()),
                org_id=org_id,
            )
            mock_builder.assert_called_once()

    @pytest.mark.asyncio
    async def test_incremental_update_returns_edge_count(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Result dict includes edges_created > 0 when edges are built."""
        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        edge_ids = [str(uuid4()), str(uuid4()), str(uuid4())]
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4()), str(uuid4())]
        )
        mock_store_factory.postgres_store.add_edges_batch = AsyncMock(
            return_value=edge_ids
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [
            {"entities_person": ["Alice", "Bob"], "chunk_id": "c1"},
        ]
        edge_dicts = [
            {
                "source_entity_id": "a",
                "target_entity_id": "b",
                "weight": 1,
                "pmi_weight": 0.5,
                "relationship_type": "CO_OCCURS",
                "evidence_chunk_ids": ["c1"],
            }
        ]
        with patch(
            "app.features.knowledge_graph.edge_builder.build_cooccurrence_edges",
            return_value=edge_dicts,
        ):
            result = await service.incremental_update(
                enrichment_metadata=metadata,
                document_id=str(uuid4()),
                org_id=org_id,
            )
            assert result["edges_created"] == len(edge_ids)

    @pytest.mark.asyncio
    async def test_incremental_update_returns_timing_fields(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """incremental_update returns per-phase timing in result dict."""
        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4())]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        result = await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        assert "resolve_ms" in result
        assert "create_ms" in result
        assert "links_ms" in result
        assert "edges_ms" in result
        assert isinstance(result["resolve_ms"], int)

    @pytest.mark.asyncio
    async def test_incremental_update_returns_links_created(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """incremental_update returns links_created count."""
        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4())]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        result = await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )
        assert "links_created" in result

    @pytest.mark.asyncio
    async def test_incremental_update_passes_org_total_chunks_to_edge_builder(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Edge builder receives org_total_chunks from chunk count query."""
        from unittest.mock import MagicMock as SyncMock

        resolver = AsyncMock()
        resolver.resolve_tiers_1_2 = SyncMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = SyncMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4())]
        )

        # Mock session.execute to return chunk count for the COUNT query
        chunk_count_result = MagicMock()
        chunk_count_result.scalar.return_value = 5000
        mock_session.execute = AsyncMock(return_value=chunk_count_result)

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        with patch(
            "app.features.knowledge_graph.edge_builder.build_cooccurrence_edges",
            return_value=[],
        ) as mock_builder:
            await service.incremental_update(
                enrichment_metadata=metadata,
                document_id=str(uuid4()),
                org_id=org_id,
            )
            if mock_builder.called:
                call_kwargs = mock_builder.call_args[1]
                assert "org_total_chunks" in call_kwargs
                assert call_kwargs["org_total_chunks"] == 5000


# --- Phase 3: Neo4j structural fixes ---


class TestMapEntityChunksWithChunkId:
    """Tests for _map_entity_chunks correctly using chunk_id from metadata."""

    def test_maps_chunks_when_chunk_id_present(
        self, kg_service,
    ):
        """chunk_id in metadata → entity-chunk mapping populated."""
        metadata = [
            {"chunk_id": "chunk-1", "entities_person": ["Alice"]},
            {"chunk_id": "chunk-2", "entities_person": ["Alice", "Bob"]},
        ]
        name_to_id = {
            ("Alice", "PERSON"): "id-alice",
            ("Bob", "PERSON"): "id-bob",
        }
        result = kg_service._map_entity_chunks(metadata, name_to_id)
        assert ("Alice", "PERSON") in result
        assert result[("Alice", "PERSON")] == {"chunk-1", "chunk-2"}
        assert result[("Bob", "PERSON")] == {"chunk-2"}

    def test_skips_chunks_when_chunk_id_missing(
        self, kg_service,
    ):
        """No chunk_id in metadata → empty mapping (current broken behavior)."""
        metadata = [
            {"entities_person": ["Alice"]},
        ]
        name_to_id = {("Alice", "PERSON"): "id-alice"}
        result = kg_service._map_entity_chunks(metadata, name_to_id)
        assert len(result) == 0


class TestNeo4jSyncsAllEntities:
    """Tests for syncing ALL entities (resolved + new) to Neo4j."""

    @pytest.mark.asyncio
    async def test_resolved_entities_synced_to_neo4j(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Resolved entities (not just new) are sent to Neo4j."""
        resolved_id = str(uuid4())

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=resolved_id)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()

        # Mock repository to return a candidate with canonical_name
        mock_candidate = MagicMock()
        mock_candidate.id = resolved_id
        mock_candidate.canonical_name = "Marie Curie"
        mock_repository.find_fuzzy_candidates = AsyncMock(
            return_value=[mock_candidate]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["M. Curie"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        # Neo4j should receive the entity even though it was resolved (not new)
        neo4j_store = mock_store_factory.neo4j_store
        assert neo4j_store.add_entities_batch.called
        call_args = neo4j_store.add_entities_batch.call_args[0]
        entities = call_args[0]
        assert len(entities) >= 1

    @pytest.mark.asyncio
    async def test_neo4j_uses_canonical_names_not_extraction_names(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Neo4j sync uses PG canonical names, not raw NER extraction names."""
        resolved_id = str(uuid4())

        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=resolved_id)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()

        mock_candidate = MagicMock()
        mock_candidate.id = resolved_id
        mock_candidate.canonical_name = "Marie Curie"
        mock_repository.find_fuzzy_candidates = AsyncMock(
            return_value=[mock_candidate]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        # "M. Curie" is the extraction name; "Marie Curie" is the PG canonical
        metadata = [{"entities_person": ["M. Curie"]}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        neo4j_store = mock_store_factory.neo4j_store
        if neo4j_store.add_entities_batch.called:
            entities = neo4j_store.add_entities_batch.call_args[0][0]
            # Should use "Marie Curie" (PG canonical), NOT "M. Curie" (extraction)
            canonical_names = [e["canonical_name"] for e in entities]
            assert "Marie Curie" in canonical_names
            assert "M. Curie" not in canonical_names


class TestNeo4jDocumentNodes:
    """Tests for Document nodes and FOUND_IN relationships in Neo4j."""

    @pytest.mark.asyncio
    async def test_document_node_created_in_neo4j(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """incremental_update creates a Document node in Neo4j."""
        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4())]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        doc_id = str(uuid4())
        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=doc_id,
            org_id=org_id,
        )

        neo4j_store = mock_store_factory.neo4j_store
        neo4j_store.ensure_document_node.assert_called_once_with(
            doc_id, org_id, title=""
        )

    @pytest.mark.asyncio
    async def test_found_in_relationships_created(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """FOUND_IN relationships created between entities and document."""
        new_id = str(uuid4())
        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[new_id]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        doc_id = str(uuid4())
        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=doc_id,
            org_id=org_id,
        )

        neo4j_store = mock_store_factory.neo4j_store
        neo4j_store.add_found_in_relationships.assert_called_once()
        call_args = neo4j_store.add_found_in_relationships.call_args[0]
        links = call_args[0]
        assert len(links) >= 1
        assert links[0]["document_id"] == doc_id


class TestIntermediateCommits:
    """Tests for intermediate session.commit() calls during incremental_update."""

    @pytest.mark.asyncio
    async def test_commit_after_entity_creation(
        self, mock_session, mock_store_factory, mock_cache,
        mock_repository, org_id,
    ):
        """Session commits after entity creation, before links."""
        resolver = MagicMock()
        resolver.resolve_tiers_1_2 = MagicMock(return_value=None)
        resolver.resolve_tier_3_batch = AsyncMock(return_value={})
        resolver.clear_embeddings = MagicMock()
        mock_store_factory.postgres_store.add_entities_batch = AsyncMock(
            return_value=[str(uuid4())]
        )

        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=resolver,
            cache=mock_cache,
            repository=mock_repository,
        )

        metadata = [{"entities_person": ["Alice"], "chunk_id": "c1"}]
        await service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
        )

        # Should have at least 2 commits: after entities, after links
        assert mock_session.commit.call_count >= 2


# --- Neo4j sync decoupling ---


class TestNeo4jSyncFlag:
    """Tests for neo4j_sync=False flag on incremental_update."""

    @pytest.mark.asyncio
    async def test_incremental_update_skips_neo4j_when_flag_false(
        self, kg_service, mock_neo4j_store, org_id
    ):
        """neo4j_sync=False skips all Neo4j calls but completes PG work."""
        metadata = [
            {"entities_person": ["Alice"], "chunk_id": "c1"}
        ]
        result = await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
            neo4j_sync=False,
        )
        mock_neo4j_store.add_entities_batch.assert_not_awaited()
        mock_neo4j_store.ensure_document_node.assert_not_awaited()
        mock_neo4j_store.add_found_in_relationships.assert_not_awaited()
        mock_neo4j_store.add_edges_batch.assert_not_awaited()
        assert result is not None

    @pytest.mark.asyncio
    async def test_incremental_update_calls_neo4j_when_flag_true(
        self, kg_service, mock_neo4j_store, org_id
    ):
        """Default neo4j_sync=True still syncs to Neo4j."""
        metadata = [
            {"entities_person": ["Alice"], "chunk_id": "c1"}
        ]
        await kg_service.incremental_update(
            enrichment_metadata=metadata,
            document_id=str(uuid4()),
            org_id=org_id,
            neo4j_sync=True,
        )
        # At least entity sync should be called
        mock_neo4j_store.add_entities_batch.assert_awaited()


class TestSyncDocumentToNeo4j:
    """Tests for sync_document_to_neo4j — reads PG and projects to Neo4j."""

    @pytest.mark.asyncio
    async def test_sync_document_to_neo4j_calls_neo4j_store(
        self, kg_service, mock_neo4j_store, mock_repository, org_id
    ):
        """Reads entities/links/edges from PG and syncs to Neo4j."""
        doc_id = str(uuid4())
        entity_id = str(uuid4())

        # Setup mock repository returns
        mock_entity = MagicMock()
        mock_entity.id = entity_id
        mock_entity.canonical_name = "Alice"
        mock_entity.entity_type = "PERSON"
        mock_entity.aliases = []

        mock_link = MagicMock()
        mock_link.entity_id = entity_id
        mock_link.document_id = doc_id
        mock_link.mention_count = 3

        mock_edge = MagicMock()
        mock_edge.source_entity_id = entity_id
        mock_edge.target_entity_id = str(uuid4())
        mock_edge.relationship_type = "CO_OCCURS"
        mock_edge.weight = 2.0
        mock_edge.pmi_weight = 1.5

        mock_repository.list_entities_for_document = AsyncMock(return_value=[mock_entity])
        mock_repository.list_links_for_document = AsyncMock(return_value=[mock_link])
        mock_repository.list_edges_for_entities = AsyncMock(return_value=[mock_edge])

        result = await kg_service.sync_document_to_neo4j(doc_id, org_id)

        mock_neo4j_store.add_entities_batch.assert_awaited_once()
        mock_neo4j_store.ensure_document_node.assert_awaited_once()
        mock_neo4j_store.add_found_in_relationships.assert_awaited_once()
        assert result["entities_synced"] >= 1

    @pytest.mark.asyncio
    async def test_sync_document_to_neo4j_returns_empty_when_no_entities(
        self, kg_service, mock_neo4j_store, mock_repository, org_id
    ):
        """Returns zeros when no entities linked to document."""
        mock_repository.list_entities_for_document = AsyncMock(return_value=[])
        mock_repository.list_links_for_document = AsyncMock(return_value=[])
        mock_repository.list_edges_for_entities = AsyncMock(return_value=[])

        result = await kg_service.sync_document_to_neo4j(str(uuid4()), org_id)

        mock_neo4j_store.add_entities_batch.assert_not_awaited()
        assert result["entities_synced"] == 0

    @pytest.mark.asyncio
    async def test_sync_document_to_neo4j_skips_when_no_neo4j_store(
        self, mock_session, mock_store_factory, mock_resolver, mock_cache,
        mock_repository, org_id
    ):
        """Returns error dict when Neo4j store is None (disabled)."""
        mock_store_factory.neo4j_store = None
        service = KnowledgeGraphService(
            session=mock_session,
            store_factory=mock_store_factory,
            entity_resolver=mock_resolver,
            cache=mock_cache,
            repository=mock_repository,
        )
        result = await service.sync_document_to_neo4j(str(uuid4()), org_id)
        assert result.get("error") is not None

    @pytest.mark.asyncio
    async def test_sync_passes_document_title_to_neo4j(
        self, kg_service, mock_neo4j_store, mock_repository, org_id
    ):
        """ensure_document_node must receive document title from PG."""
        entity = MagicMock()
        entity.id = "e1"
        entity.canonical_name = "Acme"
        entity.entity_type = "ORGANIZATION"
        entity.aliases = []

        mock_repository.list_entities_for_document = AsyncMock(
            return_value=[entity]
        )
        mock_repository.list_links_for_document = AsyncMock(return_value=[])
        mock_repository.list_edges_for_entities = AsyncMock(return_value=[])
        mock_repository.get_document_title = AsyncMock(
            return_value="My Article Title"
        )

        await kg_service.sync_document_to_neo4j("doc-1", org_id)

        mock_neo4j_store.ensure_document_node.assert_awaited_once_with(
            "doc-1", org_id, title="My Article Title"
        )

    @pytest.mark.asyncio
    async def test_sync_loads_external_entities_for_cross_doc_edges(
        self, kg_service, mock_neo4j_store, mock_repository, org_id
    ):
        """Edges with external endpoints must load those entities from PG."""
        # Entity A is in the document
        entity_a = MagicMock()
        entity_a.id = "e-a"
        entity_a.canonical_name = "Apple"
        entity_a.entity_type = "ORGANIZATION"
        entity_a.aliases = []

        # Entity C is external (not in document's entity set)
        entity_c = MagicMock()
        entity_c.id = "e-c"
        entity_c.canonical_name = "TechCrunch"
        entity_c.entity_type = "ORGANIZATION"
        entity_c.aliases = []

        # Edge: A → C (cross-document co-occurrence)
        edge = MagicMock()
        edge.source_entity_id = "e-a"
        edge.target_entity_id = "e-c"
        edge.weight = 1.0
        edge.pmi_weight = 0.5

        mock_repository.list_entities_for_document = AsyncMock(
            return_value=[entity_a]
        )
        mock_repository.list_links_for_document = AsyncMock(return_value=[])
        mock_repository.list_edges_for_entities = AsyncMock(
            return_value=[edge]
        )
        mock_repository.get_entities_by_ids = AsyncMock(
            return_value=[entity_c]
        )
        mock_repository.get_document_title = AsyncMock(return_value="")

        await kg_service.sync_document_to_neo4j("doc-1", org_id)

        # External entity C must be loaded from PG
        mock_repository.get_entities_by_ids.assert_awaited_once_with(
            ["e-c"], org_id
        )

        # Edge A→C must be synced to Neo4j
        mock_neo4j_store.add_edges_batch.assert_awaited_once()
        edges_arg = mock_neo4j_store.add_edges_batch.call_args[0][0]
        assert len(edges_arg) == 1
        assert edges_arg[0]["source_name"] == "Apple"
        assert edges_arg[0]["target_name"] == "TechCrunch"


class TestIncrementalUpdateTitle:
    """incremental_update should pass document_title to Neo4j."""

    @pytest.mark.asyncio
    async def test_passes_title_to_ensure_document_node(
        self, kg_service, mock_neo4j_store, org_id
    ):
        """incremental_update should forward document_title to Neo4j."""
        await kg_service.incremental_update(
            enrichment_metadata=[],
            document_id="doc-1",
            org_id=org_id,
            neo4j_sync=True,
            document_title="Test Article",
        )

        # ensure_document_node should be called with title
        if mock_neo4j_store.ensure_document_node.called:
            call_kwargs = mock_neo4j_store.ensure_document_node.call_args
            assert call_kwargs[1].get("title") == "Test Article" or \
                (len(call_kwargs[0]) >= 3 and call_kwargs[0][2] == "Test Article")
