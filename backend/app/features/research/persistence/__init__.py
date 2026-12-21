"""
Research persistence module.

Handles saving research Q&A pairs to vector database for future retrieval.
"""

from app.features.research.persistence.vector_db import (
    ResearchPersistenceService,
    IResearchPersistenceService,
    SavedQAPair,
    SaveResult,
)

__all__ = [
    "ResearchPersistenceService",
    "IResearchPersistenceService",
    "SavedQAPair",
    "SaveResult",
]
