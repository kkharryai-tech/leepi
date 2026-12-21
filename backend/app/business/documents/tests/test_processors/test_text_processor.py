"""
Tests for text processor.

Tests extraction from plain text, markdown, and code files.
"""

import pytest
from pathlib import Path
import tempfile
import os

from app.business.documents.processors.text_processor import TextProcessor
from app.platform.exceptions import ProcessingError


class TestTextProcessor:
    """Tests for TextProcessor."""

    @pytest.fixture
    def processor(self):
        """Create text processor instance."""
        return TextProcessor()

    @pytest.fixture
    def small_processor(self):
        """Create text processor with small file size limit."""
        return TextProcessor(max_file_size=100)

    def test_can_process_plain_text(self, processor):
        """Test that processor handles plain text MIME type."""
        assert processor.can_process("text/plain") is True

    def test_can_process_markdown(self, processor):
        """Test that processor handles markdown MIME type."""
        assert processor.can_process("text/markdown") is True

    def test_can_process_python(self, processor):
        """Test that processor handles Python MIME type."""
        assert processor.can_process("text/x-python") is True

    def test_can_process_javascript(self, processor):
        """Test that processor handles JavaScript MIME type."""
        assert processor.can_process("text/javascript") is True
        assert processor.can_process("application/javascript") is True

    def test_can_process_json(self, processor):
        """Test that processor handles JSON MIME type."""
        assert processor.can_process("application/json") is True

    def test_cannot_process_binary(self, processor):
        """Test that processor rejects binary MIME types."""
        assert processor.can_process("application/octet-stream") is False
        assert processor.can_process("application/pdf") is False
        assert processor.can_process("image/png") is False

    def test_can_process_extension_txt(self, processor):
        """Test extension detection for .txt files."""
        assert processor.can_process_extension(".txt") is True

    def test_can_process_extension_py(self, processor):
        """Test extension detection for .py files."""
        assert processor.can_process_extension(".py") is True

    def test_can_process_extension_md(self, processor):
        """Test extension detection for .md files."""
        assert processor.can_process_extension(".md") is True

    def test_cannot_process_extension_binary(self, processor):
        """Test that processor rejects binary extensions."""
        assert processor.can_process_extension(".exe") is False
        assert processor.can_process_extension(".dll") is False

    @pytest.mark.asyncio
    async def test_extract_plain_text(self, processor):
        """Test extraction from plain text file."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write("Hello, World!\nThis is a test file.")
            f.flush()
            file_path = Path(f.name)

        try:
            content = await processor.extract(file_path)

            assert content.text == "Hello, World!\nThis is a test file."
            assert len(content.pages) == 1
            assert content.pages[0].page_number == 1
            assert content.metadata["line_count"] == 2
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_extract_markdown(self, processor):
        """Test extraction from markdown file."""
        markdown_content = """# Title

This is a paragraph.

## Subtitle

- Item 1
- Item 2
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False
        ) as f:
            f.write(markdown_content)
            f.flush()
            file_path = Path(f.name)

        try:
            content = await processor.extract(file_path)

            assert "# Title" in content.text
            assert "## Subtitle" in content.text
            assert content.metadata.get("language") == "markdown"
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_extract_python_code(self, processor):
        """Test extraction from Python file."""
        python_code = '''def hello():
    """Say hello."""
    print("Hello, World!")

if __name__ == "__main__":
    hello()
'''
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as f:
            f.write(python_code)
            f.flush()
            file_path = Path(f.name)

        try:
            content = await processor.extract(file_path)

            assert "def hello():" in content.text
            assert content.metadata.get("language") == "python"
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_extract_json(self, processor):
        """Test extraction from JSON file."""
        json_content = '{"name": "test", "value": 123}'
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            f.write(json_content)
            f.flush()
            file_path = Path(f.name)

        try:
            content = await processor.extract(file_path)

            assert '"name": "test"' in content.text
            assert content.metadata.get("language") == "json"
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_extract_utf8_content(self, processor):
        """Test extraction of UTF-8 encoded content."""
        utf8_content = "Hello 世界! Привет мир! 🌍"
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            f.write(utf8_content)
            f.flush()
            file_path = Path(f.name)

        try:
            content = await processor.extract(file_path)

            assert "世界" in content.text
            assert "Привет" in content.text
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_extract_file_too_large(self, small_processor):
        """Test that large files are rejected."""
        # Create file larger than 100 bytes limit
        large_content = "x" * 200
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write(large_content)
            f.flush()
            file_path = Path(f.name)

        try:
            with pytest.raises(ProcessingError) as exc_info:
                await small_processor.extract(file_path)

            assert "too large" in str(exc_info.value).lower()
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_extract_file_not_found(self, processor):
        """Test extraction of nonexistent file."""
        file_path = Path("/nonexistent/path/file.txt")

        with pytest.raises(ProcessingError) as exc_info:
            await processor.extract(file_path)

        assert "not found" in str(exc_info.value).lower()

    @pytest.mark.asyncio
    async def test_extract_empty_file(self, processor):
        """Test extraction of empty file."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            # Write nothing
            f.flush()
            file_path = Path(f.name)

        try:
            content = await processor.extract(file_path)

            assert content.text == ""
            assert content.metadata["line_count"] == 1
        finally:
            os.unlink(file_path)

    def test_detect_language_python(self, processor):
        """Test language detection for Python files."""
        assert processor._detect_language(Path("test.py")) == "python"
        assert processor._detect_language(Path("test.pyw")) == "python"

    def test_detect_language_javascript(self, processor):
        """Test language detection for JavaScript files."""
        assert processor._detect_language(Path("test.js")) == "javascript"
        assert processor._detect_language(Path("test.jsx")) == "javascript"

    def test_detect_language_typescript(self, processor):
        """Test language detection for TypeScript files."""
        assert processor._detect_language(Path("test.ts")) == "typescript"
        assert processor._detect_language(Path("test.tsx")) == "typescript"

    def test_detect_language_unknown(self, processor):
        """Test language detection for unknown extension."""
        assert processor._detect_language(Path("test.xyz")) is None

    @pytest.mark.asyncio
    async def test_encoding_detection(self, processor):
        """Test automatic encoding detection."""
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".txt", delete=False
        ) as f:
            # Write UTF-8 content
            f.write("Hello World".encode("utf-8"))
            f.flush()
            file_path = Path(f.name)

        try:
            encoding = await processor._detect_encoding(file_path)
            # Should detect as utf-8 or ascii (both work for ASCII content)
            assert encoding in ("utf-8", "ascii")
        finally:
            os.unlink(file_path)

    @pytest.mark.asyncio
    async def test_metadata_includes_file_info(self, processor):
        """Test that metadata includes file information."""
        content = "Line 1\nLine 2\nLine 3"
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write(content)
            f.flush()
            file_path = Path(f.name)

        try:
            result = await processor.extract(file_path)

            assert "encoding" in result.metadata
            assert "file_size" in result.metadata
            assert "line_count" in result.metadata
            assert result.metadata["line_count"] == 3
            assert result.metadata["file_extension"] == ".txt"
        finally:
            os.unlink(file_path)
