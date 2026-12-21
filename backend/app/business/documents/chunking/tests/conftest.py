"""
Conftest for chunking tests.

Sets minimal environment variables required by Settings() so the import
chain (chunkers -> platform -> Settings) does not fail when tests run
outside Docker or without a .env file.
"""

import os

# Settings() is triggered at import time via the platform config chain.
# Provide dummy values so collection never raises ValidationError.
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
