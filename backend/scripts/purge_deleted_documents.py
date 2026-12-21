#!/usr/bin/env python3
"""Purge soft-deleted documents: hard-delete chunks, R2 files, and document rows.

Core logic lives in app.platform.maintenance.purge — this script
is a CLI wrapper with human-readable output.

Usage:
    python backend/scripts/purge_deleted_documents.py --dry-run        # preview only
    python backend/scripts/purge_deleted_documents.py                   # delete + VACUUM ANALYZE
    python backend/scripts/purge_deleted_documents.py --vacuum-full     # delete + VACUUM FULL (reclaims disk)
"""

import asyncio
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def main(dry_run: bool = True, vacuum_full: bool = False):
    """CLI entry point — connects to DB and runs purge."""
    import asyncpg
    from app.platform.config.settings import get_settings
    from app.platform.maintenance.purge import purge_deleted_documents

    settings = get_settings()
    conn = await asyncpg.connect(str(settings.database_url))

    print("=" * 70)
    print(f"  PURGE SOFT-DELETED DOCUMENTS  ({'DRY RUN' if dry_run else 'LIVE'})")
    print("=" * 70)

    try:
        result = await purge_deleted_documents(
            conn, dry_run=dry_run, vacuum_full=vacuum_full
        )

        print(f"\n  Summary:")
        print(f"    DB size before:    {result.get('db_size_before', 'N/A')}")

        if dry_run:
            print(f"    Would purge:       {result.get('would_purge', 0)} documents")
            print(f"    Would delete:      {result.get('would_delete_chunks', 0)} chunks")
            print(f"\n  [DRY RUN] No changes made. Run without --dry-run to execute.")
        else:
            print(f"    Docs purged:       {result.get('docs_purged', 0)}")
            print(f"    Chunks deleted:    {result.get('chunks_deleted', 0)}")
            print(f"    Classifications:   {result.get('classifications_deleted', 0)}")
            print(f"    Timeline entries:  {result.get('timeline_deleted', 0)}")
            print(f"    KG links:          {result.get('kg_links_deleted', 0)}")
            print(f"    R2 files deleted:  {result.get('r2_deleted', 0)}")
            print(f"    R2 files failed:   {result.get('r2_failed', 0)}")
            print(f"    DB size after:     {result.get('db_size_after', 'N/A')}")
    finally:
        await conn.close()

    print("\n" + "=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Purge soft-deleted documents")
    parser.add_argument("--dry-run", action="store_true", help="Preview only, no changes")
    parser.add_argument("--vacuum-full", action="store_true",
                        help="Use VACUUM FULL (locks tables, reclaims disk) instead of VACUUM ANALYZE")
    args = parser.parse_args()
    asyncio.run(main(dry_run=args.dry_run, vacuum_full=args.vacuum_full))
