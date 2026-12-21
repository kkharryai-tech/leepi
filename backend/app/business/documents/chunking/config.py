"""
Versioned chunking configuration.

V1: Single-stage 1000/200 chars (legacy)
V2: Two-stage parent-child — 1200/200 parent + 300/50 child
"""

from enum import Enum
from dataclasses import dataclass


class ChunkingVersion(str, Enum):
    V1 = "v1"  # 1000/200 single-stage (legacy)
    V2 = "v2"  # 300/50 child + 1200/200 parent (two-stage)


@dataclass
class ChunkingConfig:
    """Configuration for a chunking strategy version."""

    version: ChunkingVersion
    parent_chunk_size: int  # chars
    parent_chunk_overlap: int  # chars
    child_chunk_size: int  # chars
    child_chunk_overlap: int  # chars
    strategy: str = "recursive"

    @classmethod
    def v1(cls) -> "ChunkingConfig":
        """Legacy single-stage config: 1000 char chunks, 200 char overlap."""
        return cls(
            version=ChunkingVersion.V1,
            parent_chunk_size=1000,
            parent_chunk_overlap=200,
            child_chunk_size=1000,
            child_chunk_overlap=200,
        )

    @classmethod
    def v2(cls) -> "ChunkingConfig":
        """Two-stage config: 1200/200 parent + 300/50 child."""
        return cls(
            version=ChunkingVersion.V2,
            parent_chunk_size=1200,
            parent_chunk_overlap=200,
            child_chunk_size=300,
            child_chunk_overlap=50,
        )

    @classmethod
    def from_settings(cls, settings) -> "ChunkingConfig":
        """Build config from app settings."""
        version = getattr(settings, "default_chunking_version", "v2")
        strategy = getattr(settings, "default_chunking_strategy", "recursive")
        if version == "v1":
            config = cls.v1()
            config.strategy = strategy
            return config
        return cls(
            version=ChunkingVersion.V2,
            parent_chunk_size=getattr(settings, "parent_chunk_size", 1200),
            parent_chunk_overlap=getattr(settings, "parent_chunk_overlap", 200),
            child_chunk_size=getattr(settings, "child_chunk_size", 300),
            child_chunk_overlap=getattr(settings, "child_chunk_overlap", 50),
            strategy=strategy,
        )
