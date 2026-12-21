"""
Diff engines for the Diff module.

Provides:
- TextDiffEngine: Line/character-level diff
- SemanticDiffEngine: Embedding-based semantic diff
- StructuredDiffEngine: JSON/XML structural diff
"""

from app.features.diff.engines.base import IDiffEngine
from app.features.diff.engines.text_diff import TextDiffEngine
from app.features.diff.engines.semantic_diff import SemanticDiffEngine
from app.features.diff.engines.structured_diff import StructuredDiffEngine

__all__ = [
    "IDiffEngine",
    "TextDiffEngine",
    "SemanticDiffEngine",
    "StructuredDiffEngine",
]
