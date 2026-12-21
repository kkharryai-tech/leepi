"""Backfill CO_OCCURS edges for ALL documents (idempotent).

Reconstructs enrichment_metadata from document_chunks.metadata_json,
builds name_to_id from graph_entity_documents + graph_entities,
runs build_cooccurrence_edges() with org-wide entity frequencies,
persists to PG (upsert replaces), then syncs to Neo4j.

Run:
    DATABASE_PUBLIC_URL="postgresql://..." NEO4J_URI="..." NEO4J_PASSWORD="..." \
    python backend/scripts/backfill_cooccurrence_edges.py
"""

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def main():
    from sqlalchemy import select, func, text
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

    from app.features.knowledge_graph.dependencies import build_kg_service
    from app.features.knowledge_graph.edge_builder import build_cooccurrence_edges
    from app.features.knowledge_graph.models import (
        GraphEntity,
        GraphEntityDocument,
        GraphEdge,
    )
    from app.features.knowledge_graph.service import _ENTITY_KEY_PREFIX

    # DB setup — prefer public URL for local execution via `railway run`
    db_url = os.environ.get("DATABASE_PUBLIC_URL") or os.environ.get("DATABASE_URL", "")
    if not db_url:
        from app.platform.config import get_settings
        db_url = str(get_settings().database_url)

    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)

    print("Connecting to DB...")
    engine = create_async_engine(db_url, pool_size=5, max_overflow=0)
    SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

    async with SessionLocal() as session:
        # Get all active documents
        docs = (await session.execute(
            text("""
                SELECT d.id, d.org_id, d.title
                FROM documents d
                WHERE d.is_deleted = false
                ORDER BY d.created_at
            """)
        )).fetchall()
        print(f"Found {len(docs)} documents")

        # Get org-level chunk count for PMI denominator
        org_chunk_count = (await session.execute(
            text("SELECT count(*) FROM document_chunks")
        )).scalar() or 1
        print(f"Org total chunks: {org_chunk_count}")

        # Build KG service for PG store access
        kg_service = await build_kg_service(session)
        pg_store = kg_service._store_factory.postgres_store

        print("=" * 70)
        total_edges_created = 0
        docs_processed = 0
        docs_skipped = 0

        for i, (doc_id, org_id, title) in enumerate(docs, 1):
            doc_id_str = str(doc_id)
            org_id_str = str(org_id)
            short_title = (title or "untitled")[:40]

            t0 = time.time()

            try:
                # 1. Load chunk metadata for this document
                chunks = (await session.execute(
                    text("""
                        SELECT id, metadata_json
                        FROM document_chunks
                        WHERE document_id = :doc_id AND org_id = :org_id
                        ORDER BY chunk_index
                    """),
                    {"doc_id": doc_id_str, "org_id": org_id_str}
                )).fetchall()

                if not chunks:
                    docs_skipped += 1
                    continue

                # 2. Reconstruct enrichment_metadata from chunk metadata_json
                enrichment_metadata = []
                for chunk_id, meta_json in chunks:
                    if not meta_json:
                        continue
                    meta = json.loads(meta_json) if isinstance(meta_json, str) else meta_json
                    entity_keys = [k for k in meta if k.startswith("entities_")]
                    if entity_keys:
                        chunk_meta = {"chunk_id": str(chunk_id)}
                        for k in entity_keys:
                            chunk_meta[k] = meta[k]
                        enrichment_metadata.append(chunk_meta)

                if not enrichment_metadata:
                    docs_skipped += 1
                    continue

                # 3. Build name_to_id from graph_entities linked to this doc
                linked = (await session.execute(
                    text("""
                        SELECT e.id, e.canonical_name, e.entity_type
                        FROM graph_entities e
                        JOIN graph_entity_documents ged ON ged.entity_id = e.id
                        WHERE ged.document_id = :doc_id
                          AND ged.org_id = :org_id
                          AND ged.is_deleted = false
                          AND e.is_deleted = false
                    """),
                    {"doc_id": doc_id_str, "org_id": org_id_str}
                )).fetchall()

                if not linked:
                    docs_skipped += 1
                    continue

                # Build name_to_id: map all entity name variants to entity IDs
                name_to_id = {}
                canonical_map = {}
                entity_ids = []
                for eid, cname, etype in linked:
                    eid_str = str(eid)
                    entity_ids.append(eid_str)
                    # Map canonical name
                    name_to_id[(cname, etype.upper())] = eid_str
                    name_to_id[(cname.lower(), etype.upper())] = eid_str
                    canonical_map[eid_str] = (cname, etype)

                # Also map entity names as they appear in metadata
                # (enrichment stores raw names, not canonical)
                for chunk_meta in enrichment_metadata:
                    for key, names in chunk_meta.items():
                        if not key.startswith("entities_") or not isinstance(names, list):
                            continue
                        etype = key.removeprefix("entities_").upper()
                        for name in names:
                            if not name:
                                continue
                            if (name, etype) not in name_to_id:
                                lower_name = name.lower()
                                for linked_id, cname, linked_type in linked:
                                    if linked_type.upper() == etype and cname.lower() == lower_name:
                                        name_to_id[(name, etype)] = str(linked_id)
                                        break

                # 4. Get org-wide entity frequencies for correct PMI
                org_entity_freq = {}
                freq_rows = (await session.execute(
                    text("""
                        SELECT entity_id, SUM(mention_count) AS total
                        FROM graph_entity_documents
                        WHERE entity_id = ANY(:ids)
                          AND org_id = :org_id
                          AND is_deleted = false
                        GROUP BY entity_id
                    """),
                    {"ids": entity_ids, "org_id": org_id_str}
                )).fetchall()
                for eid, total in freq_rows:
                    org_entity_freq[str(eid)] = int(total)

                # 5. Build edges with org-wide PMI
                edge_dicts = build_cooccurrence_edges(
                    enrichment_metadata,
                    name_to_id,
                    min_count=1,
                    filter_negative_pmi=True,
                    org_total_chunks=org_chunk_count,
                    pmi_floor=0.0,
                    org_entity_freq=org_entity_freq,
                )

                if not edge_dicts:
                    elapsed = int((time.time() - t0) * 1000)
                    print(f"  [{i}/{len(docs)}] SKIP {short_title} (0 edges after PMI) {elapsed}ms")
                    docs_skipped += 1
                    continue

                # 6. Persist to PG — idempotent upsert (REPLACE, not accumulate)
                from uuid import uuid4 as _uuid4
                created_ids = []
                for ed in edge_dicts:
                    eid = str(_uuid4())
                    evidence = json.dumps(ed.get("evidence_chunk_ids", []))
                    await session.execute(
                        text("""
                            INSERT INTO graph_edges
                                (id, org_id, source_entity_id, target_entity_id,
                                 relationship_type, weight, pmi_weight, evidence_chunk_ids,
                                 is_deleted, version)
                            VALUES
                                (:id, :org_id, :src, :tgt, :rel, :weight, :pmi,
                                 CAST(:evidence AS jsonb), false, 1)
                            ON CONFLICT (org_id, source_entity_id, target_entity_id)
                            DO UPDATE SET
                                weight = EXCLUDED.weight,
                                pmi_weight = EXCLUDED.pmi_weight,
                                evidence_chunk_ids = EXCLUDED.evidence_chunk_ids
                        """),
                        {
                            "id": eid,
                            "org_id": org_id_str,
                            "src": ed["source_entity_id"],
                            "tgt": ed["target_entity_id"],
                            "rel": ed.get("relationship_type", "CO_OCCURS"),
                            "weight": ed.get("weight", 1.0),
                            "pmi": ed.get("pmi_weight", 0.0),
                            "evidence": evidence,
                        }
                    )
                    created_ids.append(eid)
                await session.commit()

                elapsed = int((time.time() - t0) * 1000)
                print(
                    f"  [{i}/{len(docs)}] OK   {short_title} "
                    f"edges={len(created_ids)} chunks={len(enrichment_metadata)} "
                    f"entities={len(linked)} {elapsed}ms"
                )
                total_edges_created += len(created_ids)
                docs_processed += 1

            except Exception as e:
                elapsed = int((time.time() - t0) * 1000)
                print(f"  [{i}/{len(docs)}] FAIL {short_title} error={e} {elapsed}ms")
                await session.rollback()

        print("=" * 70)
        print(f"Done: {docs_processed} docs processed, {docs_skipped} skipped, {total_edges_created} edges created")

    # Phase 2: Sync all edges to Neo4j
    print("\nPhase 2: Syncing edges to Neo4j...")
    async with SessionLocal() as session:
        kg_service = await build_kg_service(session)
        neo4j_store = kg_service._store_factory.neo4j_store
        if neo4j_store is None:
            print("Neo4j not available — skip edge sync")
        else:
            synced = 0
            for i, (doc_id, org_id, title) in enumerate(docs, 1):
                try:
                    result = await kg_service.sync_document_to_neo4j(str(doc_id), str(org_id))
                    edges = result.get("edges_synced", 0)
                    if edges > 0:
                        synced += 1
                        if synced % 50 == 0:
                            print(f"  [{i}/{len(docs)}] {synced} docs synced so far...")
                except Exception as e:
                    print(f"  [{i}/{len(docs)}] Neo4j sync failed: {e}")
            print(f"Neo4j edge sync complete: {synced} docs with edges synced")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
