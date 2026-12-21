"""
Custom exceptions for the research module.
"""


class ResearchError(Exception):
    """Base exception for research module."""
    pass


class ResearchSessionNotFoundError(ResearchError):
    """Raised when research session is not found."""
    pass


class ResearchMessageNotFoundError(ResearchError):
    """Raised when research message is not found."""
    pass


class WebSearchError(ResearchError):
    """Raised when web search fails."""
    pass


class ReportGenerationError(ResearchError):
    """Raised when report generation fails."""
    pass


class ChartRenderError(ResearchError):
    """Raised when chart rendering fails."""
    pass


class VectorDBPersistenceError(ResearchError):
    """Raised when saving to vector DB fails."""
    pass
