"""
Text file processor for plain text, markdown, and code files.
"""

from pathlib import Path
from typing import List, ClassVar, Optional
import aiofiles
import chardet

from app.platform.logging import get_logger
from app.platform.exceptions import ProcessingError
from app.business.documents.processors.base import (
    IDocumentProcessor,
    ExtractedContent,
    PageContent,
)

logger = get_logger(__name__)


class TextProcessor:
    """
    Processor for plain text files.

    Supports:
    - Plain text (.txt)
    - Markdown (.md, .markdown)
    - Code files (.py, .js, .ts, .java, .go, .rs, etc.)
    - Configuration files (.json, .yaml, .yml, .toml, .xml)
    - Log files (.log)
    """

    supported_types: ClassVar[List[str]] = [
        # Plain text
        "text/plain",
        # Markdown
        "text/markdown",
        "text/x-markdown",
        # Code files
        "text/x-python",
        "application/x-python-code",
        "text/javascript",
        "application/javascript",
        "text/x-typescript",
        "text/x-java-source",
        "text/x-go",
        "text/x-rust",
        "text/x-c",
        "text/x-c++",
        "text/x-csharp",
        "text/x-ruby",
        "text/x-php",
        "text/x-swift",
        "text/x-kotlin",
        "text/x-scala",
        # Configuration
        "application/json",
        "application/x-yaml",
        "text/yaml",
        "application/toml",
        "application/xml",
        "text/xml",
        # CSV
        "text/csv",
        # Shell scripts
        "application/x-sh",
        "text/x-shellscript",
        # HTML
        "text/html",
        # CSS
        "text/css",
        # SQL
        "application/sql",
        "text/x-sql",
    ]

    # File extensions we can handle even with generic MIME types
    supported_extensions: ClassVar[List[str]] = [
        ".txt", ".text",
        ".md", ".markdown",
        ".py", ".pyw",
        ".js", ".mjs", ".cjs", ".jsx",
        ".ts", ".tsx", ".mts", ".cts",
        ".java",
        ".go",
        ".rs",
        ".c", ".h",
        ".cpp", ".cc", ".cxx", ".hpp", ".hxx",
        ".cs",
        ".rb",
        ".php",
        ".swift",
        ".kt", ".kts",
        ".scala",
        ".json",
        ".yaml", ".yml",
        ".toml",
        ".xml",
        ".csv",
        ".sh", ".bash", ".zsh",
        ".html", ".htm",
        ".css", ".scss", ".sass", ".less",
        ".sql",
        ".log",
        ".ini", ".cfg", ".conf",
        ".env",
        ".gitignore", ".dockerignore",
        ".dockerfile",
        ".makefile",
    ]

    def __init__(self, max_file_size: int = 10 * 1024 * 1024):
        """
        Initialize text processor.

        Args:
            max_file_size: Maximum file size to process in bytes (default 10MB)
        """
        self.max_file_size = max_file_size

    def can_process(self, mime_type: str) -> bool:
        """Check if this processor can handle the given MIME type."""
        return mime_type.lower() in self.supported_types

    def can_process_extension(self, extension: str) -> bool:
        """Check if this processor can handle the given file extension."""
        return extension.lower() in self.supported_extensions

    async def extract(self, file_path: Path) -> ExtractedContent:
        """
        Extract content from a text file.

        Args:
            file_path: Path to the text file

        Returns:
            ExtractedContent with extracted text

        Raises:
            ProcessingError: If extraction fails
        """
        logger.info("Extracting text content", file_path=str(file_path))

        try:
            # Check file size
            file_size = file_path.stat().st_size
            if file_size > self.max_file_size:
                raise ProcessingError(
                    f"File too large: {file_size} bytes (max {self.max_file_size})",
                    stage="text_extraction",
                )

            # Detect encoding
            encoding = await self._detect_encoding(file_path)
            logger.debug("Detected encoding", encoding=encoding)

            # Read file content
            async with aiofiles.open(file_path, mode="r", encoding=encoding) as f:
                text = await f.read()

            # Create page content (text files are single-page)
            pages = [
                PageContent(
                    page_number=1,
                    text=text,
                )
            ]

            # Build metadata
            metadata = {
                "encoding": encoding,
                "file_size": file_size,
                "line_count": text.count("\n") + 1,
                "file_extension": file_path.suffix.lower(),
            }

            # Detect language for code files
            language = self._detect_language(file_path)
            if language:
                metadata["language"] = language

            logger.info(
                "Text extraction complete",
                file_path=str(file_path),
                word_count=len(text.split()),
                line_count=metadata["line_count"],
            )

            return ExtractedContent(
                text=text,
                pages=pages,
                metadata=metadata,
            )

        except UnicodeDecodeError as e:
            logger.error("Encoding error", file_path=str(file_path), error=str(e))
            raise ProcessingError(
                f"Could not decode file: {e}",
                stage="text_extraction",
            )
        except FileNotFoundError:
            raise ProcessingError(
                f"File not found: {file_path}",
                stage="text_extraction",
            )
        except PermissionError:
            raise ProcessingError(
                f"Permission denied: {file_path}",
                stage="text_extraction",
            )
        except Exception as e:
            logger.exception("Text extraction failed", file_path=str(file_path))
            raise ProcessingError(
                f"Text extraction failed: {e}",
                stage="text_extraction",
            )

    async def _detect_encoding(self, file_path: Path) -> str:
        """
        Detect file encoding.

        Args:
            file_path: Path to the file

        Returns:
            Detected encoding name
        """
        try:
            async with aiofiles.open(file_path, mode="rb") as f:
                raw_content = await f.read(10000)  # Read first 10KB

            detection = chardet.detect(raw_content)
            encoding = detection.get("encoding", "utf-8")

            # Normalize encoding names
            if encoding:
                encoding = encoding.lower()
                if encoding in ("ascii", "utf-8-sig"):
                    encoding = "utf-8"
                elif encoding.startswith("iso-8859"):
                    pass  # Keep as is
                elif encoding == "windows-1252":
                    pass  # Keep as is
            else:
                encoding = "utf-8"

            return encoding

        except Exception:
            return "utf-8"

    def _detect_language(self, file_path: Path) -> Optional[str]:
        """
        Detect programming language from file extension.

        Args:
            file_path: Path to the file

        Returns:
            Language name or None
        """
        extension_to_language = {
            ".py": "python",
            ".pyw": "python",
            ".js": "javascript",
            ".mjs": "javascript",
            ".cjs": "javascript",
            ".jsx": "javascript",
            ".ts": "typescript",
            ".tsx": "typescript",
            ".java": "java",
            ".go": "go",
            ".rs": "rust",
            ".c": "c",
            ".h": "c",
            ".cpp": "cpp",
            ".cc": "cpp",
            ".cxx": "cpp",
            ".hpp": "cpp",
            ".cs": "csharp",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
            ".scala": "scala",
            ".sql": "sql",
            ".sh": "bash",
            ".bash": "bash",
            ".zsh": "zsh",
            ".html": "html",
            ".htm": "html",
            ".css": "css",
            ".scss": "scss",
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".xml": "xml",
            ".md": "markdown",
            ".markdown": "markdown",
        }
        return extension_to_language.get(file_path.suffix.lower())
