#!/usr/bin/env python3
"""
Leepi.ai — Full Data Wipe Script

Wipes ALL user data across all services while preserving a single admin account.
This is IRREVERSIBLE.

Services cleared:
  1. PostgreSQL — all content tables, other users/orgs
  2. Qdrant — delete + recreate documents collection
  3. Cloudflare R2 — all stored files
  4. Redis — full flush (cache DB only, not Celery broker/results)
  5. Neo4j — all graph entities and edges

Usage:
    python3 backend/scripts/wipe_all_data.py --keep-email test@example.com --confirm
"""

import os
import sys
import argparse
import asyncio
import time

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── helpers ──────────────────────────────────────────────────────────

def log(emoji: str, msg: str):
    print(f"  {emoji} {msg}")


def section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# ── PostgreSQL ───────────────────────────────────────────────────────

async def wipe_postgres(keep_email: str, dry_run: bool):
    """Delete all orgs except keep_email's, all users except keep_email,
    and hard-delete ALL content (including keep_email's docs)."""
    section("1/5  PostgreSQL")

    import asyncpg
    from app.platform.config.settings import get_settings
    settings = get_settings()

    # Convert SQLAlchemy URL to asyncpg format
    db_url = str(settings.database_url)
    if db_url.startswith("postgresql+asyncpg://"):
        db_url = db_url.replace("postgresql+asyncpg://", "postgresql://")
    elif db_url.startswith("postgresql://"):
        pass

    conn = await asyncpg.connect(db_url)
    try:
        # Find the keep user
        keep_user = await conn.fetchrow(
            "SELECT id, email, current_org_id FROM users WHERE email = $1",
            keep_email,
        )
        if not keep_user:
            log("❌", f"User {keep_email} not found in database!")
            await conn.close()
            return
        keep_user_id = str(keep_user["id"])
        keep_org_id = str(keep_user["current_org_id"]) if keep_user["current_org_id"] else None

        log("👤", f"Keeping user: {keep_email} (id={keep_user_id}, org={keep_org_id})")

        # Find all orgs owned by this user (org.id is varchar, owner_id is varchar)
        keep_org_ids = []
        if keep_org_id:
            keep_org_ids.append(keep_org_id)
        owned_orgs = await conn.fetch(
            "SELECT id FROM organizations WHERE owner_id = $1",
            keep_user_id,
        )
        for row in owned_orgs:
            oid = str(row["id"])
            if oid not in keep_org_ids:
                keep_org_ids.append(oid)

        log("🏢", f"Keeping orgs: {keep_org_ids}")

        # Count what we're deleting
        other_users = await conn.fetchval(
            "SELECT count(*) FROM users WHERE id::text != $1",
            keep_user_id,
        )
        other_orgs = await conn.fetchval(
            "SELECT count(*) FROM organizations WHERE id != ALL($1::text[])",
            keep_org_ids,
        )
        total_docs = await conn.fetchval("SELECT count(*) FROM documents")
        total_chunks = await conn.fetchval("SELECT count(*) FROM document_chunks")

        log("📊", f"Will delete: {other_users} users, {other_orgs} orgs, "
                   f"{total_docs} documents, {total_chunks} chunks")

        if dry_run:
            log("🔍", "DRY RUN — no changes made")
            await conn.close()
            return

        # ── Delete content tables (all orgs, including keep org) ──
        # Order matters: children before parents (FK constraints)
        content_tables = [
            # Observability (no FK cascade from org)
            ("evaluation_results", "run_id IN (SELECT id FROM evaluation_runs)"),
            ("evaluation_runs", None),
            ("usage_events", None),
            ("usage_aggregates", None),
            ("cost_breakdowns", None),
            ("user_engagements", None),
            ("dashboard_snapshots", None),
            ("log_records", None),
            # Features — deep children first
            ("web_search_results", None),
            ("research_messages", None),
            ("research_reports", None),
            ("research_sessions", None),
            ("execution_shares", None),
            ("workflow_executions", None),
            ("workflow_quota_usage", None),
            ("custom_workflows", None),
            ("contract_analysis_results", None),
            ("form_fields", None),
            ("form_templates", None),
            ("clause_templates", None),
            ("diff_results", None),
            ("diff_snapshots", None),
            ("diff_sessions", None),
            ("document_versions", None),
            ("document_snapshots", None),
            ("timeline_entries", None),
            ("template_versions", None),
            ("templates", None),
            ("template_categories", None),
            ("folder_shares", None),
            # Business — deep children first
            ("rag_cache", None),
            ("rag_queries", None),
            ("rag_configs", None),
            ("prompt_templates", None),
            ("saved_searches", None),
            ("search_history", None),
            ("chat_session_shares", None),
            ("chat_messages", None),
            ("chat_sessions", None),
            ("graph_entity_documents", None),
            ("graph_edges", None),
            ("graph_entities", None),
            ("extracted_entities", None),
            ("document_classifications", None),
            ("document_tag_associations", None),
            ("document_collection_members", None),
            ("document_chunks", None),
            ("documents", None),
            ("document_tags", None),
            ("document_collections", None),
            # Security
            ("audit_logs", None),
            ("role_assignments", None),
            ("roles", "org_id IS NOT NULL"),  # keep system roles
            # Integrations
            ("connected_accounts", None),
            ("notifications", None),
        ]

        for table, condition in content_tables:
            try:
                if condition:
                    result = await conn.execute(f"DELETE FROM {table} WHERE {condition}")
                else:
                    result = await conn.execute(f"DELETE FROM {table}")
                count = int(result.split(" ")[-1]) if result else 0
                if count > 0:
                    log("🗑️", f"  {table}: {count} rows deleted")
            except Exception as e:
                # Table might not exist or have different schema
                log("⚠️", f"  {table}: {e}")

        # ── Delete other orgs (cascades to billing, memberships, invitations, etc.) ──
        if other_orgs > 0:
            # First delete billing children that might block org deletion
            billing_tables = [
                "invoices", "payments", "payment_methods",
                "stripe_customers", "subscriptions", "usage_quotas",
            ]
            for table in billing_tables:
                try:
                    result = await conn.execute(
                        f"DELETE FROM {table} WHERE org_id != ALL($1::text[])",
                        keep_org_ids,
                    )
                    count = int(result.split(" ")[-1]) if result else 0
                    if count > 0:
                        log("🗑️", f"  {table}: {count} rows deleted")
                except Exception as e:
                    log("⚠️", f"  {table}: {e}")

            # Delete memberships and invitations for other orgs
            for table in ["invitations", "memberships", "teams"]:
                try:
                    result = await conn.execute(
                        f"DELETE FROM {table} WHERE org_id != ALL($1::text[])",
                        keep_org_ids,
                    )
                    count = int(result.split(" ")[-1]) if result else 0
                    if count > 0:
                        log("🗑️", f"  {table}: {count} rows deleted")
                except Exception as e:
                    log("⚠️", f"  {table}: {e}")

            # Now delete the orgs themselves
            result = await conn.execute(
                "DELETE FROM organizations WHERE id != ALL($1::text[])",
                keep_org_ids,
            )
            log("🗑️", f"  organizations: {result}")

        # ── Delete other users ──
        if other_users > 0:
            # Delete user-scoped tables for other users
            for table in ["refresh_tokens", "magic_links", "oauth_connections",
                          "password_reset_tokens", "user_preferences", "user_profiles"]:
                try:
                    result = await conn.execute(
                        f"DELETE FROM {table} WHERE user_id::text != $1",
                        keep_user_id,
                    )
                    count = int(result.split(" ")[-1]) if result else 0
                    if count > 0:
                        log("🗑️", f"  {table}: {count} rows deleted")
                except Exception as e:
                    log("⚠️", f"  {table}: {e}")

            # Delete memberships for other users in keep org
            await conn.execute(
                "DELETE FROM memberships WHERE user_id::text != $1",
                keep_user_id,
            )

            # Finally delete the users
            result = await conn.execute(
                "DELETE FROM users WHERE id::text != $1",
                keep_user_id,
            )
            log("🗑️", f"  users: {result}")

        # ── Also clean up keep org's billing data that references deleted content ──
        # Reset usage quotas for keep org
        if keep_org_ids:
            for org_id in keep_org_ids:
                try:
                    await conn.execute(
                        """UPDATE usage_quotas SET
                            documents_count = 0, storage_bytes = 0,
                            queries_today = 0, queries_month = 0
                        WHERE org_id = $1::text""",
                        org_id,
                    )
                    log("🔄", f"  Reset usage_quotas for org {org_id}")
                except Exception as e:
                    log("⚠️", f"  usage_quotas reset: {e}")

        # VACUUM
        log("🧹", "Running VACUUM ANALYZE...")
        await conn.execute("VACUUM ANALYZE")
        log("✅", "PostgreSQL wipe complete")

    finally:
        await conn.close()


# ── Qdrant ───────────────────────────────────────────────────────────

async def wipe_qdrant(dry_run: bool):
    """Delete and recreate the documents collection."""
    section("2/5  Qdrant")

    from app.platform.config.settings import get_settings
    settings = get_settings()

    if not settings.qdrant_url or not settings.qdrant_api_key:
        log("⚠️", "Qdrant not configured, skipping")
        return

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=60,
    )

    collection_name = settings.qdrant_collection
    vector_size = settings.qdrant_vector_size

    # Check current state
    try:
        info = client.get_collection(collection_name)
        point_count = info.points_count
        log("📊", f"Collection '{collection_name}': {point_count} vectors")
    except Exception:
        log("⚠️", f"Collection '{collection_name}' not found")
        point_count = 0

    # Also check visual collection
    visual_collection = getattr(settings, "visual_qdrant_collection", None)
    visual_count = 0
    if visual_collection:
        try:
            vinfo = client.get_collection(visual_collection)
            visual_count = vinfo.points_count
            log("📊", f"Visual collection '{visual_collection}': {visual_count} vectors")
        except Exception:
            pass

    if dry_run:
        log("🔍", f"DRY RUN — would delete {point_count} + {visual_count} vectors")
        return

    # Delete and recreate main collection
    if point_count > 0:
        log("🗑️", f"Deleting collection '{collection_name}'...")
        client.delete_collection(collection_name)
        time.sleep(2)

    log("🔨", f"Recreating collection '{collection_name}' (dim={vector_size})...")
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )
    # Recreate payload indexes (must match metadata.* prefix used by app)
    for field in ["metadata.org_id", "metadata.document_id", "metadata.collection_ids"]:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema="keyword",
        )
    log("✅", f"Qdrant collection recreated with indexes")

    # Delete and recreate visual collection so ColPali uploads work immediately.
    # Visual uses multi-vector (128-dim ColPali) with top-level payload (no metadata prefix).
    if visual_collection and visual_count > 0:
        log("🗑️", f"Deleting visual collection '{visual_collection}'...")
        try:
            client.delete_collection(visual_collection)
            # Recreate with top-level payload indexes (matches qdrant_visual.py)
            from qdrant_client.models import (
                PayloadSchemaType,
                MultiVectorConfig,
                MultiVectorComparator,
            )
            client.create_collection(
                collection_name=visual_collection,
                vectors_config={
                    "colpali": VectorParams(
                        size=128,
                        distance=Distance.COSINE,
                        multivector_config=MultiVectorConfig(
                            comparator=MultiVectorComparator.MAX_SIM
                        ),
                    )
                },
            )
            for field, schema in [
                ("org_id", PayloadSchemaType.KEYWORD),
                ("document_id", PayloadSchemaType.KEYWORD),
                ("page_number", PayloadSchemaType.INTEGER),
            ]:
                client.create_payload_index(
                    collection_name=visual_collection,
                    field_name=field,
                    field_schema=schema,
                )
            log("✅", "Visual collection recreated with indexes")
        except Exception as e:
            log("⚠️", f"Visual collection wipe failed: {e}")


# ── R2 / S3 ─────────────────────────────────────────────────────────

async def wipe_r2(dry_run: bool):
    """Delete all objects in the R2 bucket."""
    section("3/5  Cloudflare R2")

    from app.platform.config.settings import get_settings
    settings = get_settings()

    if not settings.s3_access_key or not settings.s3_secret_key:
        log("⚠️", "S3/R2 not configured, skipping")
        return

    import boto3

    client = boto3.client(
        "s3",
        region_name=settings.s3_region,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        endpoint_url=settings.s3_endpoint_url or None,
    )

    bucket = settings.s3_bucket
    total_deleted = 0

    # List and delete in batches of 1000
    paginator = client.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=bucket)

    all_keys = []
    for page in pages:
        for obj in page.get("Contents", []):
            all_keys.append(obj["Key"])

    log("📊", f"Found {len(all_keys)} objects in bucket '{bucket}'")

    if dry_run:
        log("🔍", f"DRY RUN — would delete {len(all_keys)} objects")
        return

    # Delete in batches of 1000 (S3 limit)
    batch_size = 1000
    for i in range(0, len(all_keys), batch_size):
        batch = all_keys[i:i + batch_size]
        delete_objects = [{"Key": key} for key in batch]
        client.delete_objects(
            Bucket=bucket,
            Delete={"Objects": delete_objects, "Quiet": True},
        )
        total_deleted += len(batch)
        log("🗑️", f"  Deleted batch {i // batch_size + 1} ({total_deleted}/{len(all_keys)})")

    log("✅", f"R2 wipe complete: {total_deleted} objects deleted")


# ── Redis ────────────────────────────────────────────────────────────

async def wipe_redis(dry_run: bool):
    """Flush Redis cache database (DB 0 only — not Celery broker/results)."""
    section("4/5  Redis")

    from app.platform.config.settings import get_settings
    settings = get_settings()

    if not settings.redis_url:
        log("⚠️", "Redis not configured, skipping")
        return

    import redis.asyncio as aioredis

    client = aioredis.from_url(settings.redis_url, decode_responses=True)

    try:
        info = await client.dbsize()
        log("📊", f"Redis DB keys: {info}")

        if dry_run:
            log("🔍", f"DRY RUN — would flush {info} keys")
            return

        await client.flushdb()
        log("✅", f"Redis flushed: {info} keys deleted")
    finally:
        await client.aclose()


# ── Neo4j ────────────────────────────────────────────────────────────

async def wipe_neo4j(dry_run: bool):
    """Delete all nodes and relationships in Neo4j."""
    section("5/5  Neo4j")

    from app.platform.config.settings import get_settings
    settings = get_settings()

    if not settings.neo4j_uri or not settings.neo4j_password:
        log("⚠️", "Neo4j not configured, skipping")
        return

    from neo4j import AsyncGraphDatabase

    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )

    try:
        async with driver.session(database=settings.neo4j_database) as session:
            # Count nodes
            result = await session.run("MATCH (n) RETURN count(n) AS cnt")
            record = await result.single()
            node_count = record["cnt"] if record else 0

            result = await session.run("MATCH ()-[r]->() RETURN count(r) AS cnt")
            record = await result.single()
            edge_count = record["cnt"] if record else 0

            log("📊", f"Neo4j: {node_count} nodes, {edge_count} edges")

            if dry_run:
                log("🔍", f"DRY RUN — would delete {node_count} nodes, {edge_count} edges")
                return

            # Delete in batches to avoid memory issues
            batch_size = 5000
            total_deleted = 0
            while True:
                result = await session.run(
                    f"MATCH (n) WITH n LIMIT {batch_size} DETACH DELETE n RETURN count(*) AS cnt"
                )
                record = await result.single()
                deleted = record["cnt"] if record else 0
                total_deleted += deleted
                if deleted < batch_size:
                    break
                log("🗑️", f"  Deleted batch ({total_deleted} nodes so far)")

            # Recreate constraints + indexes so the next document upload has them
            # ready. These match the constraints in neo4j_store.ensure_indexes().
            constraint_stmts = [
                "CREATE CONSTRAINT entity_name_type_org_unique IF NOT EXISTS "
                "FOR (e:Entity) REQUIRE (e.canonical_name, e.entity_type, e.org_id) IS UNIQUE",
                "CREATE CONSTRAINT document_id_org_unique IF NOT EXISTS "
                "FOR (d:Document) REQUIRE (d.id, d.org_id) IS UNIQUE",
                "CREATE INDEX entity_pg_id IF NOT EXISTS FOR (e:Entity) ON (e.pg_id)",
            ]
            for stmt in constraint_stmts:
                r = await session.run(stmt)
                await r.consume()
            log("✅", "Neo4j constraints + indexes recreated")

            log("✅", f"Neo4j wipe complete: {total_deleted} nodes deleted")
    finally:
        await driver.close()


# ── Verification ─────────────────────────────────────────────────────

async def verify_wipe():
    """Check all stores are empty after wipe. Prints PASS/FAIL for each."""
    section("POST-WIPE VERIFICATION")
    passed = 0
    failed = 0

    # PostgreSQL
    try:
        import asyncpg
        from app.platform.config.settings import get_settings
        settings = get_settings()
        db_url = str(settings.database_url)
        if db_url.startswith("postgresql+asyncpg://"):
            db_url = db_url.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(db_url)
        doc_count = await conn.fetchval("SELECT count(*) FROM documents")
        chunk_count = await conn.fetchval("SELECT count(*) FROM document_chunks")
        await conn.close()
        if doc_count == 0 and chunk_count == 0:
            log("✅", f"PG: PASS (0 docs, 0 chunks)")
            passed += 1
        else:
            log("❌", f"PG: FAIL ({doc_count} docs, {chunk_count} chunks remain)")
            failed += 1
    except Exception as e:
        log("❌", f"PG: ERROR ({e})")
        failed += 1

    # Qdrant
    try:
        from app.platform.config.settings import get_settings
        settings = get_settings()
        from qdrant_client import QdrantClient
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
        info = client.get_collection(settings.qdrant_collection)
        if info.points_count == 0:
            log("✅", f"Qdrant '{settings.qdrant_collection}': PASS (0 vectors)")
            passed += 1
        else:
            log("❌", f"Qdrant: FAIL ({info.points_count} vectors remain)")
            failed += 1
    except Exception as e:
        log("❌", f"Qdrant: ERROR ({e})")
        failed += 1

    # Neo4j
    try:
        from app.platform.config.settings import get_settings
        settings = get_settings()
        from neo4j import AsyncGraphDatabase
        driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_username, settings.neo4j_password),
        )
        async with driver.session(database=settings.neo4j_database) as session:
            result = await session.run("MATCH (n) RETURN count(n) AS cnt")
            record = await result.single()
            node_count = record["cnt"] if record else 0

            # Check constraints exist
            result = await session.run("SHOW CONSTRAINTS")
            constraints = [r async for r in result]
        await driver.close()

        if node_count == 0:
            log("✅", f"Neo4j: PASS (0 nodes)")
            passed += 1
        else:
            log("❌", f"Neo4j: FAIL ({node_count} nodes remain)")
            failed += 1

        if len(constraints) >= 2:
            log("✅", f"Neo4j constraints: PASS ({len(constraints)} constraints)")
            passed += 1
        else:
            log("⚠️", f"Neo4j constraints: {len(constraints)} (expected >= 2)")
            failed += 1
    except Exception as e:
        log("❌", f"Neo4j: ERROR ({e})")
        failed += 1

    # R2
    try:
        from app.platform.config.settings import get_settings
        settings = get_settings()
        import boto3
        client = boto3.client(
            "s3",
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            endpoint_url=settings.s3_endpoint_url or None,
        )
        resp = client.list_objects_v2(Bucket=settings.s3_bucket, MaxKeys=1)
        obj_count = resp.get("KeyCount", 0)
        if obj_count == 0:
            log("✅", f"R2: PASS (0 objects)")
            passed += 1
        else:
            log("❌", f"R2: FAIL (objects remain)")
            failed += 1
    except Exception as e:
        log("❌", f"R2: ERROR ({e})")
        failed += 1

    print()
    total = passed + failed
    if failed == 0:
        log("✅", f"ALL {total} CHECKS PASSED")
    else:
        log("❌", f"{failed}/{total} CHECKS FAILED")


# ── Main ─────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Wipe ALL Leepi.ai user data")
    parser.add_argument("--keep-email", required=True, help="Email of user to keep")
    parser.add_argument("--confirm", action="store_true", help="Actually execute (without this, dry run)")
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--skip-r2", action="store_true")
    parser.add_argument("--skip-redis", action="store_true")
    parser.add_argument("--skip-neo4j", action="store_true")
    parser.add_argument("--skip-pg", action="store_true")
    parser.add_argument("--force", action="store_true", help="Skip interactive confirmation")
    parser.add_argument("--verify", action="store_true", help="Run post-wipe verification checks")
    args = parser.parse_args()

    dry_run = not args.confirm

    print()
    print("=" * 70)
    print("  ⚠️  LEEPI.AI — FULL DATA WIPE")
    print("=" * 70)
    print(f"  Keep user:  {args.keep_email}")
    print(f"  Mode:       {'🔴 LIVE — IRREVERSIBLE' if not dry_run else '🔍 DRY RUN'}")
    print(f"  Services:   PG={'skip' if args.skip_pg else 'wipe'}, "
          f"Qdrant={'skip' if args.skip_qdrant else 'wipe'}, "
          f"R2={'skip' if args.skip_r2 else 'wipe'}, "
          f"Redis={'skip' if args.skip_redis else 'wipe'}, "
          f"Neo4j={'skip' if args.skip_neo4j else 'wipe'}")
    print("=" * 70)

    if not dry_run and not args.force:
        print("\n  🚨 THIS WILL PERMANENTLY DELETE ALL DATA 🚨")
        answer = input("  Type 'DELETE EVERYTHING' to proceed: ")
        if answer != "DELETE EVERYTHING":
            print("  Aborted.")
            return

    start = time.time()

    if not args.skip_pg:
        await wipe_postgres(args.keep_email, dry_run)

    if not args.skip_qdrant:
        await wipe_qdrant(dry_run)

    if not args.skip_r2:
        await wipe_r2(dry_run)

    if not args.skip_redis:
        await wipe_redis(dry_run)

    if not args.skip_neo4j:
        await wipe_neo4j(dry_run)

    elapsed = time.time() - start

    print()
    print("=" * 70)
    if dry_run:
        print(f"  🔍 DRY RUN COMPLETE ({elapsed:.1f}s)")
        print(f"  Run with --confirm to execute for real")
    else:
        print(f"  ✅ FULL WIPE COMPLETE ({elapsed:.1f}s)")
        print(f"  Kept user: {args.keep_email}")
    print("=" * 70)

    if args.verify:
        await verify_wipe()


if __name__ == "__main__":
    asyncio.run(main())
