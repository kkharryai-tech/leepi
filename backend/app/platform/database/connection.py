"""
Database connection management.

Provides SQLAlchemy engine, session factory, and FastAPI dependency.
Supports both async and sync operations.
"""

from contextlib import asynccontextmanager, contextmanager
from typing import Generator, AsyncGenerator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session, declarative_base
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool

from app.platform.config import get_settings
from app.platform.database.query_logger import setup_all_database_logging

settings = get_settings()

# =============================================================================
# Database URL Configuration
# =============================================================================

_db_url = settings.database_url
if _db_url.startswith("postgres://"):
    _db_url = _db_url.replace("postgres://", "postgresql://", 1)

# Both engines name their driver explicitly. SQLAlchemy's default driver for a
# bare postgresql:// URL moved to psycopg v3, but the images install
# psycopg2-binary, so relying on that default crashed the worker on import with
# ModuleNotFoundError: No module named 'psycopg'.
if _db_url.startswith("postgresql://"):
    async_db_url = _db_url.replace("postgresql://", "postgresql+asyncpg://")
    sync_db_url = _db_url.replace("postgresql://", "postgresql+psycopg2://")
elif _db_url.startswith("sqlite://"):
    async_db_url = _db_url.replace("sqlite://", "sqlite+aiosqlite://")
    sync_db_url = _db_url
else:
    # Assume it's already a valid async URL or compatible (e.g. mysql)
    # But for this project we strictly want Postgres
    async_db_url = _db_url
    sync_db_url = _db_url

# =============================================================================
# Async Database Configuration (Primary for API routes)
# =============================================================================

async_engine = create_async_engine(
    async_db_url,
    pool_size=settings.database_pool_size,
    max_overflow=settings.database_max_overflow,
    pool_timeout=settings.database_pool_timeout,
    pool_recycle=settings.database_pool_recycle,
    echo=settings.database_echo,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)

# =============================================================================
# Sync Database Configuration (For migrations and scripts)
# =============================================================================

engine = create_engine(
    sync_db_url,
    pool_size=settings.database_pool_size,
    max_overflow=settings.database_max_overflow,
    pool_timeout=settings.database_pool_timeout,
    pool_recycle=settings.database_pool_recycle,
    echo=settings.database_echo,
    pool_pre_ping=True,
)

# Setup database query performance tracking
setup_all_database_logging(engine)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

# =============================================================================
# Dependencies and Utilities
# =============================================================================

Base = declarative_base()

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that provides an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

@asynccontextmanager
async def get_async_db_context() -> AsyncGenerator[AsyncSession, None]:
    """Async context manager for database sessions outside of FastAPI."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

def get_sync_db() -> Generator[Session, None, None]:
    """FastAPI dependency that provides a sync database session."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

@contextmanager
def get_db_context() -> Generator[Session, None, None]:
    """Context manager for sync database sessions outside of FastAPI."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

def init_db() -> None:
    """Initialize the database (no-op; schema managed by Alembic)."""
    pass

async def init_async_db() -> None:
    """Create GIN FTS index that Alembic cannot represent.

    Schema DDL is managed by Alembic migrations (`alembic upgrade head`).
    This function only handles the PostgreSQL GIN index for full-text search,
    which uses to_tsvector() and cannot be expressed in SQLAlchemy metadata.
    """
    async with async_engine.begin() as conn:
        if "postgresql" in str(async_engine.url):
            await conn.execute(text(
                "CREATE INDEX IF NOT EXISTS idx_chunks_fts "
                "ON document_chunks USING GIN (to_tsvector('english', content))"
            ))

def dispose_db() -> None:
    """Dispose of the database engine."""
    engine.dispose()

async def dispose_async_db() -> None:
    """Dispose of the async database engine."""
    await async_engine.dispose()
