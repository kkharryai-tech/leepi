"""
Base protocol for diff engines.
"""

from typing import Protocol, Dict, Any, Optional, runtime_checkable

from app.features.diff.schemas import DiffOptions


@runtime_checkable
class IDiffEngine(Protocol):
    """Protocol for diff engine implementations."""

    def diff(
        self,
        original: str,
        modified: str,
        options: Optional[DiffOptions] = None,
    ) -> Dict[str, Any]:
        """
        Compute the diff between two texts.

        Args:
            original: Original text content
            modified: Modified text content
            options: Diff options

        Returns:
            Dict containing diff results:
            - diff_output: Formatted diff string
            - additions: Number of additions
            - deletions: Number of deletions
            - modifications: Number of modifications
            - similarity_score: Float 0-1
            - changes: List of individual changes (optional)
        """
        ...
