#!/usr/bin/env python3
"""
SQLite to PostgreSQL migration script.

Migrates all data from the local SQLite database to a PostgreSQL database.
Run this after setting up your Railway PostgreSQL.

Usage:
    # Set environment variables
    export SQLITE_PATH=./leepi.db
    export DATABASE_URL=postgresql://user:pass@host:5432/dbname
    
    # Run migration
    python scripts/migrate_to_postgres.py
"""

import os
import sys
import sqlite3
from datetime import datetime

from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def fix_postgres_url(url: str) -> str:
    """Railway uses postgres://, SQLAlchemy needs postgresql://"""
    if url and url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql://", 1)
    return url


def get_sqlite_tables(conn) -> list:
    """Get all table names from SQLite database."""
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )
    return [row[0] for row in cursor.fetchall()]


def get_table_columns(conn, table: str) -> list:
    """Get column names for a table."""
    cursor = conn.execute(f"PRAGMA table_info({table})")
    return [row[1] for row in cursor.fetchall()]


def migrate_table(sqlite_conn, pg_session, table: str, batch_size: int = 1000) -> int:
    """
    Migrate a single table from SQLite to PostgreSQL.
    
    Returns number of rows migrated.
    """
    print(f"\n📦 Migrating table: {table}")
    
    # Get data from SQLite
    cursor = sqlite_conn.execute(f"SELECT * FROM {table}")
    columns = [description[0] for description in cursor.description]
    
    rows = cursor.fetchall()
    if not rows:
        print(f"   └─ No data to migrate")
        return 0
    
    migrated = 0
    errors = 0
    
    for row in rows:
        try:
            # Convert row to dict
            values = {}
            for i, col in enumerate(columns):
                val = row[i]
                # Handle datetime strings
                if isinstance(val, str) and 'T' in val and len(val) > 18:
                    try:
                        val = datetime.fromisoformat(val.replace('Z', '+00:00'))
                    except ValueError:
                        pass
                values[col] = val
            
            # Build insert statement with ON CONFLICT DO NOTHING
            cols_str = ", ".join([f'"{c}"' for c in columns])
            placeholders = ", ".join([f":{c}" for c in columns])
            
            sql = text(f'INSERT INTO "{table}" ({cols_str}) VALUES ({placeholders}) ON CONFLICT DO NOTHING')
            pg_session.execute(sql, values)
            migrated += 1
            
        except Exception as e:
            errors += 1
            if errors <= 5:  # Only show first 5 errors
                print(f"   └─ Error on row: {e}")
    
    pg_session.commit()
    
    if errors > 5:
        print(f"   └─ ... and {errors - 5} more errors")
    
    print(f"   └─ Migrated {migrated}/{len(rows)} rows")
    return migrated


def create_tables_if_needed(pg_engine):
    """Create tables in PostgreSQL if they don't exist."""
    print("\n🔧 Ensuring tables exist in PostgreSQL...")
    
    try:
        # Import and create all models
        from app.platform.database.connection import Base
        
        # Import all models to register them
        from app.identity.auth import models as auth_models
        from app.business.documents import models as doc_models
        from app.business.chat import models as chat_models
        from app.observability.analytics import models as analytics_models
        
        Base.metadata.create_all(bind=pg_engine)
        print("   └─ Tables created/verified")
        
    except ImportError as e:
        print(f"   └─ Warning: Could not import models: {e}")
        print("   └─ Tables must already exist in PostgreSQL")


def main():
    print("=" * 60)
    print("📊 Leepi.ai SQLite → PostgreSQL Migration")
    print("=" * 60)
    
    # Get configuration
    sqlite_path = os.environ.get("SQLITE_PATH", "./leepi.db")
    postgres_url = os.environ.get("DATABASE_URL")
    
    if not postgres_url:
        print("\n❌ ERROR: DATABASE_URL environment variable not set")
        print("   Set it to your PostgreSQL connection string:")
        print("   export DATABASE_URL=postgresql://user:pass@host:5432/dbname")
        sys.exit(1)
    
    if not os.path.exists(sqlite_path):
        print(f"\n❌ ERROR: SQLite database not found: {sqlite_path}")
        print("   Set SQLITE_PATH to your SQLite database location")
        sys.exit(1)
    
    postgres_url = fix_postgres_url(postgres_url)
    
    print(f"\n📂 Source: {sqlite_path}")
    print(f"🎯 Target: {postgres_url.split('@')[1] if '@' in postgres_url else postgres_url}")
    
    # Connect to SQLite
    print("\n🔌 Connecting to SQLite...")
    sqlite_conn = sqlite3.connect(sqlite_path)
    sqlite_conn.row_factory = sqlite3.Row
    
    # Connect to PostgreSQL
    print("🔌 Connecting to PostgreSQL...")
    try:
        pg_engine = create_engine(postgres_url, echo=False)
        PgSession = sessionmaker(bind=pg_engine)
        pg_session = PgSession()
        
        # Test connection
        pg_session.execute(text("SELECT 1"))
        print("   └─ Connected successfully")
    except Exception as e:
        print(f"\n❌ ERROR: Could not connect to PostgreSQL: {e}")
        sys.exit(1)
    
    # Create tables
    create_tables_if_needed(pg_engine)
    
    # Get tables from SQLite
    tables = get_sqlite_tables(sqlite_conn)
    print(f"\n📋 Found {len(tables)} tables: {', '.join(tables)}")
    
    # Define migration order (foreign key dependencies)
    priority_tables = [
        "users",
        "organizations", 
        "teams",
        "memberships",
        "documents",
        "document_chunks",
        "chat_sessions",
        "chat_messages",
        "refresh_tokens",
        "magic_links",
        "password_reset_tokens",
        "oauth_connections",
        "analytics_events",
        "query_metrics",
    ]
    
    # Order tables by priority
    ordered_tables = []
    for t in priority_tables:
        if t in tables:
            ordered_tables.append(t)
    for t in tables:
        if t not in ordered_tables:
            ordered_tables.append(t)
    
    # Migrate each table
    total_migrated = 0
    for table in ordered_tables:
        try:
            count = migrate_table(sqlite_conn, pg_session, table)
            total_migrated += count
        except Exception as e:
            print(f"   └─ ❌ Failed to migrate {table}: {e}")
    
    # Cleanup
    sqlite_conn.close()
    pg_session.close()
    
    print("\n" + "=" * 60)
    print(f"✅ Migration complete! Migrated {total_migrated} total rows")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Verify data in PostgreSQL")
    print("  2. Update your app to use DATABASE_URL")
    print("  3. Deploy to Railway")


if __name__ == "__main__":
    main()
