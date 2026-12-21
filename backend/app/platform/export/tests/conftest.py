"""Test fixtures for platform export module.

Sets minimal env vars to satisfy Settings validation.
Export tests are pure unit tests — no real DB/Redis/Qdrant needed.
"""

import os

os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://x:x@localhost/x")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
