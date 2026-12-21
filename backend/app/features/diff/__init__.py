"""
Diff module for text comparison and change detection.

Provides:
- Text diff (line/character level)
- Semantic diff (embedding-based comparison)
- Structured diff (JSON/XML comparison)
- Document version comparison
"""

from app.features.diff.models import DiffResult, DiffSession
from app.features.diff.schemas import (
    DiffType,
    DiffFormat,
    DiffOptions,
    TextDiffRequest,
    TextDiffResponse,
    SemanticDiffRequest,
    SemanticDiffResponse,
    DocumentDiffRequest,
    DocumentDiffResponse,
    DiffChange,
    DiffStatistics,
)
from app.features.diff.events import (
    DiffCreated,
    DocumentsCompared,
    VersionsCompared,
)
from app.features.diff.service import IDiffService, DiffService
from app.features.diff.exceptions import (
    DiffError,
    DiffNotFoundError,
    DocumentNotFoundError,
    BinaryContentError,
    DiffSizeExceededError,
)

__all__ = [
    # Models
    "DiffResult",
    "DiffSession",
    # Schemas
    "DiffType",
    "DiffFormat",
    "DiffOptions",
    "TextDiffRequest",
    "TextDiffResponse",
    "SemanticDiffRequest",
    "SemanticDiffResponse",
    "DocumentDiffRequest",
    "DocumentDiffResponse",
    "DiffChange",
    "DiffStatistics",
    # Events
    "DiffCreated",
    "DocumentsCompared",
    "VersionsCompared",
    # Service
    "IDiffService",
    "DiffService",
    # Exceptions
    "DiffError",
    "DiffNotFoundError",
    "DocumentNotFoundError",
    "BinaryContentError",
    "DiffSizeExceededError",
]
