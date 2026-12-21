"""
Document classifier for PDF routing decisions.

Performs quick analysis to determine document characteristics
for intelligent extraction engine selection.
"""

import asyncio
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz  # PyMuPDF for quick analysis

from app.platform.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentCharacteristics:
    """Document analysis results for routing."""

    has_tables: bool
    table_density: float  # 0.0-1.0 (% of pages with tables)
    is_scanned: bool
    image_ratio: float  # 0.0-1.0 (% of content that's images)
    page_count: int
    file_size_mb: float
    text_density: float  # Average chars per page
    complexity_score: float  # 0.0-1.0 (overall complexity)


class DocumentClassifier:
    """Fast document analysis for routing decisions."""

    # Detection thresholds
    TABLE_KEYWORD_THRESHOLD = 0.3  # 30% of pages have table-like patterns
    SCANNED_IMAGE_THRESHOLD = 0.5  # 50% of content is images
    LOW_TEXT_THRESHOLD = 50  # Chars per page

    # Table detection patterns
    TABLE_PATTERNS = [
        r"\$[\d,]+\.\d{2}",  # Money amounts ($123.45)
        r"\d+\s*[x×]\s*\d+",  # Quantities (5 x 3)
        r"Total[:\s]+\$",  # Total lines
        r"\|\s*\w+\s*\|",  # Pipe-separated columns
        r"\t\w+\t",  # Tab-separated columns
        r"(?:\d+\s+){3,}",  # Multiple numbers in sequence
        r"Subtotal|Amount|Price|Quantity|Qty",  # Financial keywords
    ]

    async def analyze(self, file_path: Path) -> DocumentCharacteristics:
        """
        Quick document analysis (< 1 second).

        Delegates to sync helper via thread pool — PyMuPDF operations
        are blocking I/O + CPU.

        Args:
            file_path: Path to PDF file

        Returns:
            DocumentCharacteristics with analysis results
        """
        return await asyncio.to_thread(self._analyze_sync, file_path)

    def _analyze_sync(self, file_path: Path) -> DocumentCharacteristics:
        """Synchronous document analysis (runs in thread pool)."""
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            logger.error(
                "classifier_open_failed",
                file=str(file_path),
                error=str(e),
                exc_info=True,
            )
            return self._default_characteristics(file_path)

        try:
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
            page_count = len(doc)

            sample_pages = self._get_sample_pages(page_count)
            sample_size = len(sample_pages)

            tables_found = 0
            images_found = 0
            total_chars = 0

            for page_num in sample_pages:
                page = doc[page_num]
                text = page.get_text()

                if self._has_table_pattern(text):
                    tables_found += 1

                images = page.get_images()
                if len(images) > 0:
                    images_found += 1

                total_chars += len(text)

            table_density = tables_found / sample_size
            image_ratio = images_found / sample_size
            text_density = total_chars / sample_size
            is_scanned = (
                image_ratio > self.SCANNED_IMAGE_THRESHOLD
                or text_density < self.LOW_TEXT_THRESHOLD
            )
            has_tables = table_density > self.TABLE_KEYWORD_THRESHOLD

            complexity_score = min(
                1.0,
                table_density * 0.5 + image_ratio * 0.3 + (0.2 if is_scanned else 0.0),
            )

            logger.info(
                "document_classified",
                file=file_path.name,
                pages=page_count,
                has_tables=has_tables,
                is_scanned=is_scanned,
                complexity=round(complexity_score, 2),
            )

            return DocumentCharacteristics(
                has_tables=has_tables,
                table_density=table_density,
                is_scanned=is_scanned,
                image_ratio=image_ratio,
                page_count=page_count,
                file_size_mb=file_size_mb,
                text_density=text_density,
                complexity_score=complexity_score,
            )

        finally:
            doc.close()

    def _get_sample_pages(self, page_count: int) -> List[int]:
        """
        Get distributed sample pages across entire document.

        Catches tables/scans that appear anywhere in document, not just beginning.

        Strategy:
        - Short docs (≤5 pages): Sample all pages
        - Medium docs (6-20 pages): First 3, middle 2, last 2 = 7 pages
        - Long docs (>20 pages): First 5, every 20th, last 5 = distributed coverage

        Args:
            page_count: Total pages in document

        Returns:
            List of page indices to sample (0-indexed)
        """
        if page_count <= 5:
            # Short docs: Sample all pages
            return list(range(page_count))

        elif page_count <= 20:
            # Medium docs: First 3, middle 2, last 2 = 7 pages
            middle = page_count // 2
            return [0, 1, 2, middle - 1, middle, page_count - 2, page_count - 1]

        else:
            # Long docs: First 5, distributed middle, last 5
            middle_pages = list(range(5, page_count - 5, max(1, page_count // 20)))
            first_five = [0, 1, 2, 3, 4]
            last_five = [page_count - 5, page_count - 4, page_count - 3, page_count - 2, page_count - 1]

            # Combine and deduplicate
            all_pages = first_five + middle_pages + last_five
            return sorted(list(set(all_pages)))  # Remove duplicates and sort

    def _has_table_pattern(self, text: str) -> bool:
        """Check if text contains table-like patterns."""
        matches = sum(1 for pattern in self.TABLE_PATTERNS if re.search(pattern, text))
        return matches >= 2  # At least 2 patterns = likely a table

    def _default_characteristics(self, file_path: Path) -> DocumentCharacteristics:
        """Return safe defaults if classification fails."""
        try:
            file_size_mb = file_path.stat().st_size / (1024 * 1024)
        except Exception:
            file_size_mb = 0.0

        return DocumentCharacteristics(
            has_tables=False,
            table_density=0.0,
            is_scanned=False,
            image_ratio=0.0,
            page_count=1,
            file_size_mb=file_size_mb,
            text_density=100.0,
            complexity_score=0.0,
        )
