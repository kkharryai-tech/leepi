"""
Recursive character text splitter.

Splits text using a hierarchy of separators, falling back to smaller
separators when chunks are too large.
"""

from typing import List, Optional
import re

from app.platform.logging import get_logger
from app.business.documents.chunking.base import IChunker, ChunkResult

logger = get_logger(__name__)


# Try to import tiktoken for accurate token counting
_tiktoken_available = False
try:
    import tiktoken
    _tiktoken_available = True
except ImportError:
    pass


class RecursiveChunker:
    """
    Recursive character text splitter.

    Splits text using a hierarchy of separators:
    1. Double newlines (paragraphs)
    2. Single newlines
    3. Sentences (period + space)
    4. Spaces (words)
    5. Characters (last resort)

    The splitter recursively applies smaller separators when chunks
    are too large, ensuring all chunks are within the size limit.
    """

    # Default separator hierarchy
    DEFAULT_SEPARATORS = [
        "\n\n",  # Paragraphs
        "\n",    # Lines
        ". ",    # Sentences
        "? ",    # Questions
        "! ",    # Exclamations
        "; ",    # Semicolons
        ", ",    # Clauses
        " ",     # Words
        "",      # Characters
    ]

    def __init__(
        self,
        separators: Optional[List[str]] = None,
        encoding_name: str = "cl100k_base",
        keep_separator: bool = True,
    ):
        """
        Initialize recursive chunker.

        Args:
            separators: Custom separator hierarchy (or use defaults)
            encoding_name: Tiktoken encoding name for token counting
            keep_separator: Whether to keep separators in output
        """
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.encoding_name = encoding_name
        self.keep_separator = keep_separator

        # Initialize tokenizer
        self._tokenizer = None
        if _tiktoken_available:
            try:
                self._tokenizer = tiktoken.get_encoding(encoding_name)
            except Exception as e:
                logger.warning(f"Failed to load tiktoken encoding: {e}")

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.

        Uses tiktoken if available, otherwise estimates based on character count.

        Args:
            text: Text to count tokens for

        Returns:
            Token count
        """
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text))
        else:
            # Rough estimate: ~4 characters per token for English
            return len(text) // 4

    # Regex pattern for table markers injected by ExtractedContent.get_full_text()
    _TABLE_PATTERN = re.compile(r'<TABLE_START>\n(.*?)\n<TABLE_END>', re.DOTALL)

    # Section header detection patterns
    # Pattern 1: ALL-CAPS line, multi-word, 8-120 chars
    _ALLCAPS_HEADER = re.compile(r'^([A-Z][A-Z0-9\s\-\(\)/,\.&:]{7,119})$', re.MULTILINE)
    # Pattern 2: Markdown headers (## or ###)
    _MARKDOWN_HEADER = re.compile(r'^(#{2,4}\s+.{3,120})$', re.MULTILINE)
    # Pattern 3: Previously propagated [Section: ...] tags (self-reinforcing)
    _SECTION_TAG = re.compile(r'^\[Section:\s+(.+?)\]\s*$', re.MULTILINE)
    # Pattern 4: ALL-CAPS prefix followed by [ bracket descriptor (IRS forms: "SECTION TITLE [details...]")
    _ALLCAPS_PREFIX_HEADER = re.compile(r'^([A-Z][A-Z0-9\s\-\(\)/,\.&:]{7,119})\s*\[', re.MULTILINE)

    def chunk(
        self,
        text: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[ChunkResult]:
        """
        Split text into chunks using recursive character splitting.

        Table regions (wrapped in <TABLE_START>/<TABLE_END> markers) are
        chunked at row boundaries to preserve column semantics.

        Args:
            text: Text to split
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks in characters

        Returns:
            List of ChunkResult objects
        """
        if not text or not text.strip():
            return []

        logger.debug(
            "Starting recursive chunking",
            text_length=len(text),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Segment into text and table regions, chunk each appropriately
        segments = self._segment_text_and_tables(text)
        all_results: List[ChunkResult] = []

        for segment in segments:
            if segment["type"] == "table":
                table_chunks = self._chunk_table(segment["content"], chunk_size)
                all_results.extend(table_chunks)
            else:
                # Standard recursive chunking for non-table text
                chunks = self._split_text(segment["content"], chunk_size, self.separators)
                results = self._create_overlapping_chunks(
                    chunks, chunk_size, chunk_overlap, segment["content"]
                )
                all_results.extend(results)

        # Section header propagation (feature-flagged)
        try:
            from app.platform.config import get_settings
            _s = get_settings()
            propagate = getattr(_s, "rag_section_header_propagation", True)
            max_hdr = getattr(_s, "rag_section_header_max_length", 120)
            min_hdr = getattr(_s, "rag_section_header_min_length", 8)
        except Exception:
            propagate = True
            max_hdr = 120
            min_hdr = 8

        if propagate and text:
            all_results = self._propagate_section_headers(
                all_results, text, max_header_len=max_hdr, min_header_len=min_hdr
            )

        # Re-number chunk indices sequentially
        for i, result in enumerate(all_results):
            result.metadata["chunk_index"] = i

        logger.debug(
            "Recursive chunking complete",
            chunk_count=len(all_results),
            avg_tokens=sum(c.token_count for c in all_results) / len(all_results) if all_results else 0,
        )

        return all_results

    def _segment_text_and_tables(self, text: str) -> List[dict]:
        """Split text into alternating text and table segments.

        Uses <TABLE_START>/<TABLE_END> markers injected by
        ExtractedContent.get_full_text() to identify table regions.

        Args:
            text: Full text potentially containing table markers

        Returns:
            List of dicts with 'type' ('text' or 'table') and 'content' keys
        """
        segments: List[dict] = []
        last_end = 0

        for match in self._TABLE_PATTERN.finditer(text):
            # Text before this table
            if match.start() > last_end:
                text_before = text[last_end:match.start()].strip()
                if text_before:
                    segments.append({"type": "text", "content": text_before})
            # The table content (without markers)
            segments.append({"type": "table", "content": match.group(1)})
            last_end = match.end()

        # Remaining text after last table
        if last_end < len(text):
            remaining = text[last_end:].strip()
            if remaining:
                segments.append({"type": "text", "content": remaining})

        # If no markers found, return entire text as single text segment
        if not segments:
            segments.append({"type": "text", "content": text})

        return segments

    def _chunk_table(self, table_text: str, chunk_size: int) -> List[ChunkResult]:
        """Chunk a table by splitting at row boundaries.

        Never splits mid-row. Each chunk gets the table caption prepended
        for context. Chunks are tagged with chunk_type='table' metadata.

        Args:
            table_text: Table content (without markers)
            chunk_size: Maximum chunk size in characters

        Returns:
            List of ChunkResult objects for this table
        """
        # Split by row markers
        row_pattern = re.compile(r'(?=\n--- Row \d+ ---)')
        parts = row_pattern.split(table_text)

        # Extract table header (caption/context before first row)
        table_header = ""
        row_parts: List[str] = []
        if parts and not parts[0].strip().startswith("--- Row"):
            table_header = parts[0].strip()
            row_parts = parts[1:]
        else:
            row_parts = parts

        results: List[ChunkResult] = []
        current_chunk = table_header if table_header else ""

        for part in row_parts:
            part = part.strip()
            if not part:
                continue

            # Try adding this row to current chunk
            if current_chunk:
                candidate = current_chunk + "\n\n" + part
            else:
                candidate = (table_header + "\n\n" + part) if table_header else part

            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                # Flush current chunk
                if current_chunk.strip():
                    results.append(ChunkResult(
                        content=current_chunk.strip(),
                        start_char=0,
                        end_char=len(current_chunk),
                        token_count=self.count_tokens(current_chunk),
                        metadata={"strategy": "recursive", "chunk_type": "table"},
                    ))
                # Start new chunk — prepend caption for context
                current_chunk = (table_header + "\n\n" + part) if table_header else part

        # Flush last chunk
        if current_chunk.strip():
            results.append(ChunkResult(
                content=current_chunk.strip(),
                start_char=0,
                end_char=len(current_chunk),
                token_count=self.count_tokens(current_chunk),
                metadata={"strategy": "recursive", "chunk_type": "table"},
            ))

        return results

    def _split_text(
        self,
        text: str,
        chunk_size: int,
        separators: List[str],
    ) -> List[str]:
        """
        Recursively split text using the separator hierarchy.

        Args:
            text: Text to split
            chunk_size: Maximum chunk size
            separators: Remaining separators to try

        Returns:
            List of text chunks
        """
        if not separators:
            # No more separators - split by character
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        separator = separators[0]
        remaining_separators = separators[1:]

        # Split by current separator
        if separator:
            splits = text.split(separator)
        else:
            # Empty separator means split by character
            splits = list(text)

        # Process splits
        chunks: List[str] = []
        current_chunk = ""

        for split in splits:
            # Add separator back if keeping it
            piece = split
            if self.keep_separator and separator and split != splits[-1]:
                piece = split + separator

            if len(current_chunk) + len(piece) <= chunk_size:
                current_chunk += piece
            else:
                # Current chunk is full
                if current_chunk:
                    # Check if current chunk needs further splitting
                    if len(current_chunk) > chunk_size and remaining_separators:
                        sub_chunks = self._split_text(
                            current_chunk, chunk_size, remaining_separators
                        )
                        chunks.extend(sub_chunks)
                    else:
                        chunks.append(current_chunk)

                # Start new chunk with current piece
                if len(piece) > chunk_size and remaining_separators:
                    # Piece itself is too large - split it further
                    sub_chunks = self._split_text(piece, chunk_size, remaining_separators)
                    if sub_chunks:
                        current_chunk = sub_chunks[-1]
                        chunks.extend(sub_chunks[:-1])
                    else:
                        current_chunk = piece
                else:
                    current_chunk = piece

        # Don't forget the last chunk
        if current_chunk:
            if len(current_chunk) > chunk_size and remaining_separators:
                sub_chunks = self._split_text(
                    current_chunk, chunk_size, remaining_separators
                )
                chunks.extend(sub_chunks)
            else:
                chunks.append(current_chunk)

        return chunks

    def _create_overlapping_chunks(
        self,
        chunks: List[str],
        chunk_size: int,
        chunk_overlap: int,
        original_text: str,
    ) -> List[ChunkResult]:
        """
        Create final chunks with overlap from split chunks.

        Args:
            chunks: Initial chunks from splitting
            chunk_size: Target chunk size
            chunk_overlap: Overlap between chunks
            original_text: Original full text for position tracking

        Returns:
            List of ChunkResult with proper overlap
        """
        if not chunks:
            return []

        results: List[ChunkResult] = []
        current_position = 0

        # Merge very small chunks
        merged_chunks: List[str] = []
        current_merge = ""

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue

            if len(current_merge) + len(chunk) + 1 < chunk_size // 2:
                if current_merge:
                    current_merge += " " + chunk
                else:
                    current_merge = chunk
            else:
                if current_merge:
                    merged_chunks.append(current_merge)
                current_merge = chunk

        if current_merge:
            merged_chunks.append(current_merge)

        # Create chunks with overlap
        for i, chunk_text in enumerate(merged_chunks):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            # Find position in original text
            try:
                start_char = original_text.find(chunk_text, current_position)
                if start_char == -1:
                    start_char = current_position
                end_char = start_char + len(chunk_text)
                current_position = start_char + 1
            except Exception:
                start_char = 0
                end_char = len(chunk_text)

            # Add overlap from previous chunk
            if i > 0 and chunk_overlap > 0 and results:
                prev_chunk = results[-1].content
                # Take the last chunk_overlap characters from previous
                overlap_text = prev_chunk[-chunk_overlap:] if len(prev_chunk) > chunk_overlap else prev_chunk
                # Find a good break point in the overlap
                overlap_text = self._find_good_start(overlap_text)
                if overlap_text and overlap_text not in chunk_text[:len(overlap_text)]:
                    chunk_text = overlap_text + " " + chunk_text

            # Count tokens
            token_count = self.count_tokens(chunk_text)

            results.append(ChunkResult(
                content=chunk_text,
                start_char=start_char,
                end_char=end_char,
                token_count=token_count,
                metadata={
                    "chunk_index": i,
                    "strategy": "recursive",
                },
            ))

        return results

    def _find_good_start(self, text: str) -> str:
        """
        Find a good starting point in text (at a sentence or word boundary).

        Args:
            text: Text to find starting point in

        Returns:
            Text starting from a good boundary
        """
        # Try to find a sentence boundary
        for sep in [". ", "? ", "! ", "; "]:
            idx = text.find(sep)
            if idx != -1 and idx < len(text) - 10:
                return text[idx + len(sep):]

        # Try to find a word boundary
        idx = text.find(" ")
        if idx != -1 and idx < len(text) - 5:
            return text[idx + 1:]

        return text

    def _propagate_section_headers(
        self,
        chunks: List[ChunkResult],
        original_text: str,
        max_header_len: int = 120,
        min_header_len: int = 8,
    ) -> List[ChunkResult]:
        """Propagate detected section headers to subsequent chunks.

        Scans original_text for section headers (ALL-CAPS lines, markdown ##,
        [Section: ...] tags). For each chunk, finds the nearest preceding
        header and prepends it as [Section: HEADER] prefix. Table chunks are
        skipped (they carry their own captions).

        Args:
            chunks: List of ChunkResult objects from chunking.
            original_text: Full original text that was chunked.
            max_header_len: Max chars for header detection.
            min_header_len: Min chars for header detection.

        Returns:
            Modified chunks with section headers prepended where appropriate.
        """
        if not chunks or not original_text:
            return chunks

        # Find table regions to exclude from header detection
        table_regions: list = []
        for m in self._TABLE_PATTERN.finditer(original_text):
            table_regions.append((m.start(), m.end()))

        def _in_table_region(pos: int) -> bool:
            for start, end in table_regions:
                if start <= pos <= end:
                    return True
            return False

        # Security/company name terms — reject ALL-CAPS lines containing these
        _SECURITY_NAME_TERMS = {
            "ETF", "CALL", "PUT", "CUSIP", "CORP", "CORPORATION",
            "INC", "LLC", "LTD", "COMMON", "PREFERRED", "TRUST",
            "FUND", "ADR", "CLASS", "SERIES", "WARRANTS", "REIT",
        }

        def _is_security_name(header: str) -> bool:
            """Reject ALL-CAPS lines that look like security/company names."""
            words = header.split()
            for w in words:
                if w in _SECURITY_NAME_TERMS:
                    return True
            # Reject if last word is a single character (truncated word from line break)
            if words and len(words[-1]) == 1:
                return True
            return False

        def _followed_by_financial_data(pos: int) -> bool:
            """Reject if next non-empty line after this match looks like financial data."""
            # Look at next 200 chars after the match end
            after = original_text[pos:pos + 200]
            lines_after = after.split("\n")
            for line in lines_after[1:4]:  # Check next 3 lines
                stripped = line.strip()
                if not stripped:
                    continue
                # If next line starts with a date (MM/DD), number, or is very short
                # alphanumeric (CUSIP-like), it's likely financial data
                if re.match(r'^\d{2}[/\-]', stripped):
                    return True
                # CUSIP pattern: 8-9 alphanumeric chars
                if re.match(r'^[A-Z0-9]{8,9}\s', stripped):
                    return True
                break  # Only check first non-empty line
            return False

        # Build header index from all 4 patterns
        headers: list = []  # list of (start_char, header_text)
        seen_positions: set = set()

        # Pattern 1: ALL-CAPS headers
        for m in self._ALLCAPS_HEADER.finditer(original_text):
            header_text = m.group(1).strip()
            if m.start() in seen_positions:
                continue
            if _in_table_region(m.start()):
                continue
            # Reject single-word headers under 15 chars
            if " " not in header_text and len(header_text) < 15:
                continue
            if len(header_text) < min_header_len:
                continue
            # Reject lines with $ signs (data rows)
            if "$" in header_text:
                continue
            # Reject lines with more than 3 numeric tokens
            numeric_count = sum(
                1 for word in header_text.split()
                if any(c.isdigit() for c in word)
            )
            if numeric_count > 3:
                continue
            # Reject security/company names (ETF, CORP, CALL, PUT, etc.)
            if _is_security_name(header_text):
                continue
            # Reject if followed by financial data (dates, CUSIPs)
            if _followed_by_financial_data(m.end()):
                continue
            seen_positions.add(m.start())
            headers.append((m.start(), header_text))

        # Pattern 2: Markdown headers
        for m in self._MARKDOWN_HEADER.finditer(original_text):
            header_text = m.group(1).strip()
            if m.start() in seen_positions:
                continue
            if _in_table_region(m.start()):
                continue
            seen_positions.add(m.start())
            headers.append((m.start(), header_text))

        # Pattern 3: [Section: ...] tags (self-reinforcing for two-stage)
        for m in self._SECTION_TAG.finditer(original_text):
            header_text = m.group(1).strip()
            if m.start() in seen_positions:
                continue
            if _in_table_region(m.start()):
                continue
            seen_positions.add(m.start())
            headers.append((m.start(), header_text))

        # Pattern 4: ALL-CAPS prefix followed by [ (IRS form section headers)
        for m in self._ALLCAPS_PREFIX_HEADER.finditer(original_text):
            header_text = m.group(1).strip()
            if m.start() in seen_positions:
                continue
            if _in_table_region(m.start()):
                continue
            if " " not in header_text and len(header_text) < 15:
                continue
            if len(header_text) < min_header_len:
                continue
            if "$" in header_text:
                continue
            numeric_count = sum(
                1 for word in header_text.split()
                if any(c.isdigit() for c in word)
            )
            if numeric_count > 3:
                continue
            if _is_security_name(header_text):
                continue
            seen_positions.add(m.start())
            headers.append((m.start(), header_text))

        if not headers:
            return chunks

        # Sort by position
        headers.sort(key=lambda x: x[0])
        header_positions = [h[0] for h in headers]

        # For each chunk, find the nearest preceding header
        import bisect

        for chunk in chunks:
            # Skip table chunks
            if chunk.metadata.get("chunk_type") == "table":
                continue

            # Binary search for nearest preceding header
            idx = bisect.bisect_right(header_positions, chunk.start_char) - 1
            if idx < 0:
                continue

            _, header_text = headers[idx]

            # Don't prepend if chunk already starts with the header or [Section:
            content_start = chunk.content[:200] if len(chunk.content) > 200 else chunk.content
            if content_start.startswith("[Section:"):
                continue
            if header_text in content_start:
                continue

            # Prepend section header
            prefix = f"[Section: {header_text}]\n"
            chunk.content = prefix + chunk.content
            chunk.token_count = self.count_tokens(chunk.content)
            chunk.metadata["section_header"] = header_text

        return chunks
