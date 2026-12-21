"""One-off script to backfill Neo4j sync for all documents.

Run on Railway:
    railway run --service llm python backend/scripts/backfill_neo4j_sync.py

Or locally with prod env vars:
    DATABASE_URL=... NEO4J_URI=... python backend/scripts/backfill_neo4j_sync.py
"""

import asyncio
import os
import sys
import time

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def main():
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

    from app.features.knowledge_graph.dependencies import build_kg_service

    # Get DB URL — prefer public URL for local execution via `railway run`
    db_url = os.environ.get("DATABASE_PUBLIC_URL", "") or os.environ.get("DATABASE_URL", "")
    if not db_url:
        from app.platform.config import get_settings
        settings = get_settings()
        db_url = str(settings.database_url)

    # Fix postgres:// -> postgresql+asyncpg://
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+asyncpg://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)

    print(f"Connecting to DB...")
    engine = create_async_engine(db_url, pool_size=5, max_overflow=0)
    SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

    async with SessionLocal() as session:
        # Get all documents with their org_id
        result = await session.execute(
            text("SELECT id, org_id, title FROM documents WHERE is_deleted = false ORDER BY created_at")
        )
        docs = result.fetchall()
        print(f"Found {len(docs)} documents")

        # Build KG service
        kg_service = await build_kg_service(session)

        if kg_service._store_factory.neo4j_store is None:
            print("ERROR: Neo4j store not available. Check NEO4J_URI/NEO4J_PASSWORD env vars.")
            await engine.dispose()
            return

        print(f"Neo4j store connected")

        # Phase 0: Backfill document titles in Neo4j
        neo4j = kg_service._store_factory.neo4j_store
        title_updated = 0
        print("=" * 70)
        print("Phase 0: Backfilling document titles in Neo4j...")
        for doc_id, org_id, title in docs:
            if title:
                try:
                    await neo4j.ensure_document_node(
                        str(doc_id), str(org_id), title=title
                    )
                    title_updated += 1
                except Exception as e:
                    print(f"  WARN: title backfill failed doc={doc_id} error={e}")
        print(f"  Updated {title_updated} document titles in Neo4j")

        # Phase 1: Re-sync all edges (now with OR logic)
        print("=" * 70)
        print("Phase 1: Re-syncing entities + edges (with OR logic)...")

        success = 0
        failed = 0
        skipped = 0

        for i, (doc_id, org_id, title) in enumerate(docs, 1):
            short_title = (title or "untitled")[:40]
            t0 = time.time()

            try:
                result = await kg_service.sync_document_to_neo4j(str(doc_id), str(org_id))
                elapsed = int((time.time() - t0) * 1000)

                entities_synced = result.get("entities_synced", 0)
                edges_synced = result.get("edges_synced", 0)
                links_synced = result.get("links_synced", 0)

                if entities_synced == 0 and "error" not in result:
                    print(f"  [{i}/{len(docs)}] SKIP {short_title} (no entities)")
                    skipped += 1
                else:
                    print(
                        f"  [{i}/{len(docs)}] OK   {short_title} "
                        f"entities={entities_synced} links={links_synced} edges={edges_synced} "
                        f"{elapsed}ms"
                    )
                    success += 1

            except Exception as e:
                elapsed = int((time.time() - t0) * 1000)
                print(f"  [{i}/{len(docs)}] FAIL {short_title} error={e} {elapsed}ms")
                failed += 1

        print("=" * 70)
        print(f"Done: {success} synced, {skipped} skipped (no entities), {failed} failed")

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
