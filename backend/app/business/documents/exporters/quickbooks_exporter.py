"""QuickBooks CSV exporter for document tables.

Thin adapter over the shared platform CsvExporter. Keeps QB-specific
date/amount parsing logic but delegates actual CSV writing to the
platform module.
"""

from typing import List, Optional
from datetime import datetime

from app.platform.export.csv_exporter import CsvExporter
from app.platform.export.types import ExportTable
from app.platform.logging import get_logger

logger = get_logger(__name__)


class QuickBooksExporter:
    """Export tables to QuickBooks-compatible CSV format via shared platform exporter."""

    TRANSACTION_COLUMNS = [
        "Date",
        "Transaction Type",
        "Num",
        "Name",
        "Memo",
        "Account",
        "Amount",
        "Class",
    ]

    def __init__(self) -> None:
        """Initialize with the shared platform CSV exporter."""
        self._platform = CsvExporter()

    def export_transactions(
        self,
        rows: List[List[str]],
        headers: Optional[List[str]] = None,
        date_column: int = 0,
        amount_column: int = -1,
        description_column: int = 1,
    ) -> str:
        """Export table data as QuickBooks-compatible transactions CSV.

        Args:
            rows: Table rows.
            headers: Original headers (for mapping).
            date_column: Column index for date.
            amount_column: Column index for amount (-1 for last).
            description_column: Column index for description.

        Returns:
            CSV string for QuickBooks import.
        """
        qb_rows: list[list[str]] = []

        for row_idx, row in enumerate(rows):
            if not row or len(row) < 2:
                continue

            try:
                date_str = self._parse_date(row[date_column] if date_column < len(row) else "")
                amt_idx = amount_column if amount_column >= 0 else len(row) - 1
                amount = self._parse_amount(row[amt_idx] if amt_idx < len(row) else "0")
                desc = row[description_column] if description_column < len(row) else ""

                qb_rows.append([
                    date_str,
                    "Check",
                    str(row_idx + 1),
                    "",
                    desc,
                    "Uncategorized",
                    amount,
                    "",
                ])
            except Exception as e:
                logger.debug(f"Skipped row {row_idx}: {e}")
                continue

        table = ExportTable(
            title="Transactions",
            headers=self.TRANSACTION_COLUMNS,
            rows=qb_rows,
        )
        result = self._platform.generate([table]).getvalue()
        logger.info("Exported QuickBooks CSV", row_count=len(rows))
        return result

    def export_simple_table(
        self,
        headers: List[str],
        rows: List[List[str]],
    ) -> str:
        """Export table as simple CSV (preserving original structure).

        Args:
            headers: Column headers.
            rows: Table rows.

        Returns:
            CSV string.
        """
        table = ExportTable(title="Data", headers=headers, rows=rows)
        return self._platform.generate([table]).getvalue()

    def _parse_date(self, value: str) -> str:
        """Parse date string to MM/DD/YYYY format for QuickBooks."""
        if not value:
            return datetime.now().strftime("%m/%d/%Y")

        value = value.strip()
        formats = [
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%d/%m/%Y",
            "%Y/%m/%d",
            "%m-%d-%Y",
            "%d-%m-%Y",
        ]

        for fmt in formats:
            try:
                dt = datetime.strptime(value, fmt)
                return dt.strftime("%m/%d/%Y")
            except ValueError:
                continue

        return value

    def _parse_amount(self, value: str) -> str:
        """Parse amount string to numeric format."""
        if not value:
            return "0.00"

        cleaned = value.strip()
        for char in ["$", "\u20ac", "\u00a3", "\u00a5", ",", " "]:
            cleaned = cleaned.replace(char, "")

        if cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = "-" + cleaned[1:-1]

        try:
            amount = float(cleaned)
            return f"{amount:.2f}"
        except ValueError:
            return "0.00"
