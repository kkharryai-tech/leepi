"""
Semantic boundary-aware text chunker.

Splits text on semantic boundaries like paragraphs, sections, and sentences,
preserving context and meaning better than simple character splitting.
"""

from typing import List, Optional, Tuple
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


class SemanticChunker:
    """
    Semantic boundary-aware text chunker.

    This chunker identifies semantic boundaries in text:
    - Section headers (markdown, numbering)
    - Paragraphs (double newlines)
    - Sentences

    It preserves these boundaries when possible, creating more coherent
    chunks than simple character splitting.
    """

    # Regex patterns for semantic boundaries
    SECTION_PATTERNS = [
        r"^#{1,6}\s+.+$",           # Markdown headers
        r"^\d+\.\s+.+$",            # Numbered sections
        r"^[A-Z][A-Za-z\s]+:$",     # Title case labels
        r"^[A-Z\s]+$",              # ALL CAPS headers
        r"^-{3,}$|^={3,}$",         # Horizontal rules
    ]

    # Sentence ending patterns
    SENTENCE_ENDINGS = re.compile(
        r'(?<=[.!?])\s+(?=[A-Z])|'  # After .!? followed by capital
        r'(?<=[.!?])\s*\n'          # After .!? at end of line
    )

    def __init__(
        self,
        encoding_name: str = "cl100k_base",
        min_chunk_size: int = 100,
        preserve_paragraphs: bool = True,
        preserve_sentences: bool = True,
    ):
        """
        Initialize semantic chunker.

        Args:
            encoding_name: Tiktoken encoding name for token counting
            min_chunk_size: Minimum chunk size in characters
            preserve_paragraphs: Try to keep paragraphs together
            preserve_sentences: Try to keep sentences together
        """
        self.encoding_name = encoding_name
        self.min_chunk_size = min_chunk_size
        self.preserve_paragraphs = preserve_paragraphs
        self.preserve_sentences = preserve_sentences

        # Compile section patterns
        self._section_pattern = re.compile(
            "|".join(f"({p})" for p in self.SECTION_PATTERNS),
            re.MULTILINE
        )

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

        Args:
            text: Text to count tokens for

        Returns:
            Token count
        """
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text))
        else:
            return len(text) // 4

    def chunk(
        self,
        text: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[ChunkResult]:
        """
        Split text into chunks using semantic boundaries.

        Args:
            text: Text to split
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks

        Returns:
            List of ChunkResult objects
        """
        if not text or not text.strip():
            return []

        logger.debug(
            "Starting semantic chunking",
            text_length=len(text),
            chunk_size=chunk_size,
        )

        # Step 1: Identify semantic segments
        segments = self._identify_segments(text)

        # Step 2: Group segments into chunks
        chunks = self._group_segments(segments, chunk_size)

        # Step 3: Add overlap
        results = self._add_overlap(chunks, chunk_overlap, text)

        logger.debug(
            "Semantic chunking complete",
            segment_count=len(segments),
            chunk_count=len(results),
        )

        return results

    def _identify_segments(self, text: str) -> List[Tuple[str, str, int]]:
        """
        Identify semantic segments in text.

        Args:
            text: Text to segment

        Returns:
            List of (segment_text, segment_type, start_position) tuples
        """
        segments: List[Tuple[str, str, int]] = []

        # Split by sections first
        section_splits = self._split_by_sections(text)

        for section_text, section_start in section_splits:
            if not section_text.strip():
                continue

            if self.preserve_paragraphs:
                # Split section into paragraphs
                para_splits = self._split_by_paragraphs(section_text, section_start)
                for para_text, para_start in para_splits:
                    if not para_text.strip():
                        continue

                    if self.preserve_sentences:
                        # Split paragraph into sentences
                        sent_splits = self._split_by_sentences(para_text, para_start)
                        segments.extend(sent_splits)
                    else:
                        segments.append((para_text, "paragraph", para_start))
            else:
                segments.append((section_text, "section", section_start))

        return segments

    def _split_by_sections(self, text: str) -> List[Tuple[str, int]]:
        """
        Split text by section headers.

        Args:
            text: Text to split

        Returns:
            List of (section_text, start_position) tuples
        """
        sections: List[Tuple[str, int]] = []

        # Find all section headers
        matches = list(self._section_pattern.finditer(text))

        if not matches:
            return [(text, 0)]

        # Split at section boundaries
        current_start = 0
        for match in matches:
            # Add content before this header
            if match.start() > current_start:
                section_text = text[current_start:match.start()]
                if section_text.strip():
                    sections.append((section_text, current_start))

            current_start = match.start()

        # Add final section
        if current_start < len(text):
            sections.append((text[current_start:], current_start))

        return sections if sections else [(text, 0)]

    def _split_by_paragraphs(
        self,
        text: str,
        base_offset: int = 0,
    ) -> List[Tuple[str, int]]:
        """
        Split text by paragraphs (double newlines).

        Args:
            text: Text to split
            base_offset: Offset in original text

        Returns:
            List of (paragraph_text, start_position) tuples
        """
        paragraphs: List[Tuple[str, int]] = []

        # Split on double newlines
        parts = re.split(r'\n\s*\n', text)

        current_pos = 0
        for part in parts:
            part = part.strip()
            if part:
                # Find actual position in text
                try:
                    idx = text.find(part, current_pos)
                    if idx != -1:
                        current_pos = idx
                except Exception:
                    pass

                paragraphs.append((part, base_offset + current_pos))
                current_pos += len(part)

        return paragraphs if paragraphs else [(text, base_offset)]

    def _split_by_sentences(
        self,
        text: str,
        base_offset: int = 0,
    ) -> List[Tuple[str, str, int]]:
        """
        Split text by sentences.

        Args:
            text: Text to split
            base_offset: Offset in original text

        Returns:
            List of (sentence_text, "sentence", start_position) tuples
        """
        sentences: List[Tuple[str, str, int]] = []

        # Split on sentence boundaries
        parts = self.SENTENCE_ENDINGS.split(text)

        current_pos = 0
        for part in parts:
            part = part.strip()
            if part:
                # Find actual position
                try:
                    idx = text.find(part, current_pos)
                    if idx != -1:
                        current_pos = idx
                except Exception:
                    pass

                sentences.append((part, "sentence", base_offset + current_pos))
                current_pos += len(part)

        return sentences if sentences else [(text, "text", base_offset)]

    def _group_segments(
        self,
        segments: List[Tuple[str, str, int]],
        chunk_size: int,
    ) -> List[Tuple[str, int, int]]:
        """
        Group segments into chunks that fit within size limit.

        Args:
            segments: List of (text, type, position) tuples
            chunk_size: Maximum chunk size

        Returns:
            List of (chunk_text, start_pos, end_pos) tuples
        """
        chunks: List[Tuple[str, int, int]] = []
        current_text = ""
        current_start = 0

        for segment_text, segment_type, segment_start in segments:
            segment_text = segment_text.strip()
            if not segment_text:
                continue

            # Check if adding this segment exceeds chunk size
            potential_text = current_text + ("\n\n" if current_text else "") + segment_text

            if len(potential_text) <= chunk_size:
                if not current_text:
                    current_start = segment_start
                current_text = potential_text
            else:
                # Save current chunk if it's big enough
                if current_text and len(current_text) >= self.min_chunk_size:
                    chunks.append((
                        current_text,
                        current_start,
                        current_start + len(current_text),
                    ))

                # Start new chunk
                # If single segment is too big, split it
                if len(segment_text) > chunk_size:
                    # Split the large segment
                    sub_chunks = self._split_large_segment(
                        segment_text, chunk_size, segment_start
                    )
                    chunks.extend(sub_chunks)
                    current_text = ""
                    current_start = 0
                else:
                    current_text = segment_text
                    current_start = segment_start

        # Don't forget the last chunk
        if current_text and len(current_text) >= self.min_chunk_size:
            chunks.append((
                current_text,
                current_start,
                current_start + len(current_text),
            ))
        elif current_text and chunks:
            # Merge small final chunk with previous
            prev_text, prev_start, _ = chunks[-1]
            merged = prev_text + "\n\n" + current_text
            chunks[-1] = (merged, prev_start, prev_start + len(merged))

        return chunks

    def _split_large_segment(
        self,
        text: str,
        chunk_size: int,
        base_offset: int,
    ) -> List[Tuple[str, int, int]]:
        """
        Split a large segment that exceeds chunk size.

        Args:
            text: Segment text
            chunk_size: Maximum chunk size
            base_offset: Position in original text

        Returns:
            List of (chunk_text, start_pos, end_pos) tuples
        """
        chunks: List[Tuple[str, int, int]] = []

        # Try to split on sentences
        sentences = self.SENTENCE_ENDINGS.split(text)
        current_text = ""
        current_start = base_offset

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(current_text) + len(sentence) + 1 <= chunk_size:
                current_text += (" " if current_text else "") + sentence
            else:
                if current_text:
                    chunks.append((
                        current_text,
                        current_start,
                        current_start + len(current_text),
                    ))
                    current_start = current_start + len(current_text) + 1
                current_text = sentence

        if current_text:
            chunks.append((
                current_text,
                current_start,
                current_start + len(current_text),
            ))

        return chunks

    def _add_overlap(
        self,
        chunks: List[Tuple[str, int, int]],
        chunk_overlap: int,
        original_text: str,
    ) -> List[ChunkResult]:
        """
        Add overlap to chunks and create ChunkResult objects.

        Args:
            chunks: List of (text, start, end) tuples
            chunk_overlap: Overlap size
            original_text: Original full text

        Returns:
            List of ChunkResult objects
        """
        results: List[ChunkResult] = []

        for i, (chunk_text, start_pos, end_pos) in enumerate(chunks):
            # Add overlap from previous chunk
            if i > 0 and chunk_overlap > 0:
                prev_text = chunks[i - 1][0]
                if len(prev_text) > chunk_overlap:
                    # Get overlap text from end of previous chunk
                    overlap = prev_text[-chunk_overlap:]
                    # Find sentence boundary in overlap
                    for sep in [". ", "? ", "! "]:
                        idx = overlap.find(sep)
                        if idx != -1:
                            overlap = overlap[idx + len(sep):]
                            break

                    if overlap and overlap not in chunk_text[:len(overlap)]:
                        chunk_text = overlap.strip() + " " + chunk_text

            results.append(ChunkResult(
                content=chunk_text,
                start_char=start_pos,
                end_char=end_pos,
                token_count=self.count_tokens(chunk_text),
                metadata={
                    "chunk_index": i,
                    "strategy": "semantic",
                },
            ))

        return results
