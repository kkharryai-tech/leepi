#!/usr/bin/env python3
"""Enforce data retention policy by soft-deleting expired documents.

Free-tier orgs have 90-day retention. Documents older than the retention
period are soft-deleted (is_deleted=true, deleted_at=NOW()). Run
purge_deleted_documents.py afterward to hard-delete and reclaim space.

Core logic lives in app.platform.maintenance.retention — this script
is a CLI wrapper.

Usage:
    python backend/scripts/enforce_retention.py --dry-run   # preview only
    python backend/scripts/enforce_retention.py              # soft-delete expired docs
"""

import asyncio
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


async def main(dry_run: bool = True):
    """CLI entry point — connects to DB and runs enforcement."""
    import asyncpg
    from app.platform.config.settings import get_settings
    from app.platform.maintenance.retention import enforce_retention

    settings = get_settings()
    conn = await asyncpg.connect(str(settings.database_url))

    print("=" * 70)
    print(f"  DATA RETENTION ENFORCEMENT  ({'DRY RUN' if dry_run else 'LIVE'})")
    print("=" * 70)

    try:
        result = await enforce_retention(conn, dry_run=dry_run)

        print(f"\n  Summary:")
        if dry_run:
            print(f"    Would soft-delete: {result['total_would_delete']} documents")
        else:
            print(f"    Soft-deleted:      {result['total_soft_deleted']} documents")
        print(f"    Orgs processed:    {result['orgs_processed']}")
        print(f"    Orgs skipped:      {result['orgs_skipped']} (unlimited retention)")

        if not dry_run and result.get("total_soft_deleted", 0) > 0:
            print(f"\n  Run purge_deleted_documents.py to hard-delete and reclaim space.")
    finally:
        await conn.close()

    print("\n" + "=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enforce data retention policy")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview only — count expired docs without deleting",
    )
    args = parser.parse_args()
    asyncio.run(main(dry_run=args.dry_run))
