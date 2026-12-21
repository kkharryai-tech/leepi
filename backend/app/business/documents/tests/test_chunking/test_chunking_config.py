"""
Tests for versioned chunking configuration.
"""

import pytest
from app.business.documents.chunking.config import ChunkingConfig, ChunkingVersion


class TestChunkingVersion:
    """Tests for the ChunkingVersion enum."""

    def test_v1_value(self):
        assert ChunkingVersion.V1 == "v1"

    def test_v2_value(self):
        assert ChunkingVersion.V2 == "v2"

    def test_is_str_enum(self):
        assert isinstance(ChunkingVersion.V1, str)
        assert isinstance(ChunkingVersion.V2, str)

    def test_from_string(self):
        assert ChunkingVersion("v1") == ChunkingVersion.V1
        assert ChunkingVersion("v2") == ChunkingVersion.V2

    def test_invalid_version_raises(self):
        with pytest.raises(ValueError):
            ChunkingVersion("v3")


class TestChunkingConfigV1:
    """Tests for V1 (legacy) chunking config."""

    def test_v1_factory(self):
        config = ChunkingConfig.v1()
        assert config.version == ChunkingVersion.V1

    def test_v1_parent_chunk_size(self):
        config = ChunkingConfig.v1()
        assert config.parent_chunk_size == 1000

    def test_v1_parent_chunk_overlap(self):
        config = ChunkingConfig.v1()
        assert config.parent_chunk_overlap == 200

    def test_v1_child_equals_parent(self):
        """V1 is single-stage, so child sizes equal parent sizes."""
        config = ChunkingConfig.v1()
        assert config.child_chunk_size == config.parent_chunk_size
        assert config.child_chunk_overlap == config.parent_chunk_overlap

    def test_v1_default_strategy(self):
        config = ChunkingConfig.v1()
        assert config.strategy == "recursive"


class TestChunkingConfigV2:
    """Tests for V2 (two-stage) chunking config."""

    def test_v2_factory(self):
        config = ChunkingConfig.v2()
        assert config.version == ChunkingVersion.V2

    def test_v2_parent_chunk_size(self):
        config = ChunkingConfig.v2()
        assert config.parent_chunk_size == 1200

    def test_v2_parent_chunk_overlap(self):
        config = ChunkingConfig.v2()
        assert config.parent_chunk_overlap == 200

    def test_v2_child_chunk_size(self):
        config = ChunkingConfig.v2()
        assert config.child_chunk_size == 300

    def test_v2_child_chunk_overlap(self):
        config = ChunkingConfig.v2()
        assert config.child_chunk_overlap == 50

    def test_v2_child_smaller_than_parent(self):
        config = ChunkingConfig.v2()
        assert config.child_chunk_size < config.parent_chunk_size

    def test_v2_default_strategy(self):
        config = ChunkingConfig.v2()
        assert config.strategy == "recursive"


class TestChunkingConfigFromSettings:
    """Tests for building config from application settings."""

    def test_from_settings_v1(self):
        class MockSettings:
            default_chunking_version = "v1"

        config = ChunkingConfig.from_settings(MockSettings())
        assert config.version == ChunkingVersion.V1
        assert config.parent_chunk_size == 1000

    def test_from_settings_v2_defaults(self):
        class MockSettings:
            default_chunking_version = "v2"
            parent_chunk_size = 1200
            parent_chunk_overlap = 200
            child_chunk_size = 300
            child_chunk_overlap = 50

        config = ChunkingConfig.from_settings(MockSettings())
        assert config.version == ChunkingVersion.V2
        assert config.parent_chunk_size == 1200
        assert config.child_chunk_size == 300

    def test_from_settings_custom_sizes(self):
        class MockSettings:
            default_chunking_version = "v2"
            parent_chunk_size = 2000
            parent_chunk_overlap = 400
            child_chunk_size = 500
            child_chunk_overlap = 100

        config = ChunkingConfig.from_settings(MockSettings())
        assert config.parent_chunk_size == 2000
        assert config.parent_chunk_overlap == 400
        assert config.child_chunk_size == 500
        assert config.child_chunk_overlap == 100

    def test_from_settings_missing_version_defaults_v2(self):
        """If settings don't have default_chunking_version, default to v2."""

        class MockSettings:
            pass

        config = ChunkingConfig.from_settings(MockSettings())
        assert config.version == ChunkingVersion.V2

    def test_from_settings_missing_sizes_uses_defaults(self):
        """If settings don't have chunk sizes, use v2 defaults."""

        class MockSettings:
            default_chunking_version = "v2"

        config = ChunkingConfig.from_settings(MockSettings())
        assert config.parent_chunk_size == 1200
        assert config.child_chunk_size == 300


class TestChunkingConfigCustom:
    """Tests for custom config creation."""

    def test_custom_strategy(self):
        config = ChunkingConfig(
            version=ChunkingVersion.V2,
            parent_chunk_size=1000,
            parent_chunk_overlap=100,
            child_chunk_size=200,
            child_chunk_overlap=20,
            strategy="semantic",
        )
        assert config.strategy == "semantic"

    def test_dataclass_equality(self):
        a = ChunkingConfig.v2()
        b = ChunkingConfig.v2()
        assert a == b

    def test_dataclass_inequality(self):
        a = ChunkingConfig.v1()
        b = ChunkingConfig.v2()
        assert a != b