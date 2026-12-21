"""
Script to manually create research module tables.

Run this to create research tables in an existing database.
"""
import asyncio
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.platform.database.connection import async_engine
from app.platform.database.base_model import BaseModel
from app.features.research.models import (
    ResearchSession,
    ResearchMessage,
    WebSearchResult,
    ResearchReport,
)


async def create_research_tables():
    """Create research module tables."""
    print("Creating research module tables...")

    # Get only research tables from metadata
    research_tables = [
        table for table in BaseModel.metadata.tables.values()
        if table.name in ['research_sessions', 'research_messages', 'web_search_results', 'research_reports']
    ]

    print(f"Found {len(research_tables)} research tables to create:")
    for table in research_tables:
        print(f"  - {table.name}")

    async with async_engine.begin() as conn:
        # Create only research tables
        await conn.run_sync(
            lambda sync_conn: BaseModel.metadata.create_all(
                sync_conn,
                tables=research_tables,
                checkfirst=True  # Only create if they don't exist
            )
        )

    print("✓ Research tables created successfully!")


if __name__ == "__main__":
    asyncio.run(create_research_tables())
