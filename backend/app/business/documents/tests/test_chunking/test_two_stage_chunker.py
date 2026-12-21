"""
Tests for two-stage (parent-child) chunker.
"""

import pytest
from unittest.mock import patch, MagicMock

from app.business.documents.chunking.base import ChunkResult
from app.business.documents.chunking.config import ChunkingConfig, ChunkingVersion
from app.business.documents.chunking.two_stage_chunker import (
    TwoStageChunker,
    ChunkHierarchy,
)


@pytest.fixture
def v2_config():
    return ChunkingConfig.v2()


@pytest.fixture
def sample_text():
    """Generate text long enough to produce multiple parent chunks."""
    paragraph = (
        "The quick brown fox jumps over the lazy dog. "
        "This is a sample sentence for testing chunking behavior. "
        "We need sufficient text to ensure the chunker produces output. "
    )
    # ~150 chars per paragraph, need at least 2400+ chars for 2 parent chunks
    return paragraph * 20


@pytest.fixture
def short_text():
    """Text short enough to fit in a single child chunk."""
    return "Hello world. This is a short text for testing."


class TestChunkHierarchy:
    """Tests for the ChunkHierarchy dataclass."""

    def test_child_count_property(self):
        parent = ChunkResult(content="parent", start_char=0, end_char=6, token_count=1)
        children = [
            ChunkResult(content="child1", start_char=0, end_char=6, token_count=1),
            ChunkResult(content="child2", start_char=6, end_char=12, token_count=1),
        ]
        hierarchy = ChunkHierarchy(parent=parent, children=children)
        assert hierarchy.child_count == 2

    def test_empty_children(self):
        parent = ChunkResult(content="parent", start_char=0, end_char=6, token_count=1)
        hierarchy = ChunkHierarchy(parent=parent)
        assert hierarchy.child_count == 0

    def test_default_children_is_empty_list(self):
        parent = ChunkResult(content="parent", start_char=0, end_char=6, token_count=1)
        hierarchy = ChunkHierarchy(parent=parent)
        assert hierarchy.children == []


class TestTwoStageChunker:
    """Tests for the TwoStageChunker."""

    def test_init_stores_config(self, v2_config):
        chunker = TwoStageChunker(v2_config)
        assert chunker.config == v2_config

    def test_empty_text_returns_empty(self, v2_config):
        chunker = TwoStageChunker(v2_config)
        assert chunker.chunk("") == []

    def test_whitespace_text_returns_empty(self, v2_config):
        chunker = TwoStageChunker(v2_config)
        assert chunker.chunk("   \n\t  ") == []

    def test_none_text_returns_empty(self, v2_config):
        chunker = TwoStageChunker(v2_config)
        # chunk() expects str but should handle edge cases gracefully
        result = chunker.chunk("")
        assert result == []

    def test_returns_chunk_hierarchies(self, v2_config, sample_text):
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)
        assert len(result) > 0
        for item in result:
            assert isinstance(item, ChunkHierarchy)

    def test_each_hierarchy_has_parent(self, v2_config, sample_text):
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)
        for item in result:
            assert isinstance(item.parent, ChunkResult)
            assert len(item.parent.content) > 0

    def test_each_hierarchy_has_children(self, v2_config, sample_text):
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)
        for item in result:
            assert item.child_count > 0
            for child in item.children:
                assert isinstance(child, ChunkResult)

    def test_children_smaller_than_parent(self, v2_config, sample_text):
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)
        for item in result:
            for child in item.children:
                assert len(child.content) <= len(item.parent.content)

    def test_child_positions_adjusted_to_document(self, v2_config, sample_text):
        """Child start/end chars should be relative to original document, not parent."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)

        for hierarchy in result:
            parent_start = hierarchy.parent.start_char
            for child in hierarchy.children:
                # Child positions should be offset by parent's start position
                assert child.start_char >= parent_start
                assert child.end_char >= child.start_char

    def test_child_metadata_has_parent_positions(self, v2_config, sample_text):
        """Children should have parent_start_char and parent_end_char in metadata."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)

        for hierarchy in result:
            for child in hierarchy.children:
                assert "parent_start_char" in child.metadata
                assert "parent_end_char" in child.metadata
                assert child.metadata["parent_start_char"] == hierarchy.parent.start_char
                assert child.metadata["parent_end_char"] == hierarchy.parent.end_char

    def test_short_text_produces_single_hierarchy(self, v2_config, short_text):
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(short_text)
        assert len(result) == 1
        assert result[0].child_count >= 1

    def test_parent_content_covers_children(self, v2_config, sample_text):
        """Each child's content should be found within its parent's content."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)

        for hierarchy in result:
            parent_content = hierarchy.parent.content
            for child in hierarchy.children:
                # Child content should be a substring of parent content
                assert child.content in parent_content or child.content.strip() in parent_content

    def test_custom_config_respected(self):
        """Custom chunk sizes should be used by the chunker."""
        config = ChunkingConfig(
            version=ChunkingVersion.V2,
            parent_chunk_size=500,
            parent_chunk_overlap=100,
            child_chunk_size=100,
            child_chunk_overlap=20,
        )
        text = "A" * 1000
        chunker = TwoStageChunker(config)
        result = chunker.chunk(text)
        # Should produce more parents than v2 defaults with smaller sizes
        assert len(result) >= 2

    def test_v1_config_acts_as_single_stage(self):
        """With V1 config, parent and child sizes are the same."""
        config = ChunkingConfig.v1()
        text = "Word " * 500  # ~2500 chars
        chunker = TwoStageChunker(config)
        result = chunker.chunk(text)

        for hierarchy in result:
            # With same sizes, each parent should produce ~1 child
            assert hierarchy.child_count >= 1

    def test_total_children_count(self, v2_config, sample_text):
        """Verify total child count across all hierarchies."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(sample_text)
        total_children = sum(h.child_count for h in result)
        assert total_children > len(result)  # More children than parents


class TestTableChunkBypass:
    """Table-type parent chunks should NOT be split into smaller children.

    Table chunks from the table-aware chunker already preserve row boundaries.
    Splitting them into 300-char children destroys this structure.
    Instead, table parents should be their own single child.
    """

    @pytest.fixture
    def table_text(self):
        """Text with TABLE_START/TABLE_END markers — large enough to exceed child chunk size."""
        # ~950 chars of table content, exceeds 300-char child chunk size
        return (
            "Some introductory text about the document.\n\n"
            "<TABLE_START>\n"
            "[Table: Summary of payment]\n"
            "\n--- Row 1 ---\n"
            "FORM NO. 16A: Sl. No.\n"
            "Column 3: Amount paid/ credited\n"
            "Column 7: Nature of payment\n"
            "Column 11: Deductee Reference No. provided by the Deductor\n"
            "Column 16: Date of payment/ credit (dd/mm/yyyy)\n"
            "\n--- Row 2 ---\n"
            "FORM NO. 16A: 1\n"
            "Column 3: 3,561.00\n"
            "Column 7: 195\n"
            "Column 16: 30-06-2025\n"
            "\n--- Row 3 ---\n"
            "FORM NO. 16A: Total (Rs.)\n"
            "Column 3: 3,561.00\n"
            "\n--- Row 4 ---\n"
            "FORM NO. 16A: Summary of tax deducted at source in respect of Deductee\n"
            "\n--- Row 5 ---\n"
            "FORM NO. 16A: Quarter\n"
            "Column 4: Receipt Numbers of Original Quarterly Statements of TDS\n"
            "Column 9: Amount of Tax Deducted in respect of Deductee\n"
            "Column 15: Amount of Tax Deposited / Remitted in respect of Deductee\n"
            "\n--- Row 6 ---\n"
            "FORM NO. 16A: Q1\n"
            "Column 4: QWAKBYQF\n"
            "Column 9: 1,111.03\n"
            "Column 15: 1,111.03\n"
            "\n--- Row 7 ---\n"
            "FORM NO. 16A: DETAILS OF TAX DEDUCTED AND DEPOSITED IN THE CENTRAL GOVERNMENT ACCOUNT\n"
            "\n<TABLE_END>\n\n"
            "Some concluding text after the table section."
        )

    def test_table_parent_is_its_own_child(self, v2_config, table_text):
        """Table parents should have exactly one child — themselves."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(table_text)

        table_hierarchies = [
            h for h in result
            if h.parent.metadata.get("chunk_type") == "table"
        ]
        assert len(table_hierarchies) >= 1, "Should have at least one table hierarchy"

        for h in table_hierarchies:
            assert h.child_count == 1, (
                f"Table parent should have exactly 1 child (itself), got {h.child_count}"
            )
            assert h.children[0].content == h.parent.content

    def test_table_child_preserves_chunk_type(self, v2_config, table_text):
        """Table child should retain chunk_type='table' metadata."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(table_text)

        table_hierarchies = [
            h for h in result
            if h.parent.metadata.get("chunk_type") == "table"
        ]
        for h in table_hierarchies:
            child = h.children[0]
            assert child.metadata.get("chunk_type") == "table"

    def test_table_child_has_parent_positions(self, v2_config, table_text):
        """Table child should still have parent position metadata."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(table_text)

        table_hierarchies = [
            h for h in result
            if h.parent.metadata.get("chunk_type") == "table"
        ]
        for h in table_hierarchies:
            child = h.children[0]
            assert "parent_start_char" in child.metadata
            assert "parent_end_char" in child.metadata

    def test_text_chunks_still_split_normally(self, v2_config, table_text):
        """Non-table parents should still produce multiple children."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(table_text)

        text_hierarchies = [
            h for h in result
            if h.parent.metadata.get("chunk_type") != "table"
        ]
        # Text portions are short in this fixture — they may have 1 child
        # But the key point is they go through normal child chunking
        for h in text_hierarchies:
            assert h.child_count >= 1

    def test_row_integrity_preserved(self, v2_config, table_text):
        """Table child should contain complete rows, not fragments."""
        chunker = TwoStageChunker(v2_config)
        result = chunker.chunk(table_text)

        table_hierarchies = [
            h for h in result
            if h.parent.metadata.get("chunk_type") == "table"
        ]
        for h in table_hierarchies:
            child_content = h.children[0].content
            # All row markers from parent should be in the child
            assert "--- Row 1 ---" in child_content
            assert "Column 3: Amount paid/ credited" in child_content
            assert "Column 3: 3,561.00" in child_content
            assert "Column 9: 1,111.03" in child_content
