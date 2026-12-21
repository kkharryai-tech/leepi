"""
Custom exceptions for the Document Intelligence module.
"""

from typing import Optional, Dict, Any


class IntelligenceError(Exception):
    """Base exception for intelligence operations."""

    def __init__(
        self,
        message: str,
        code: str = "INTELLIGENCE_ERROR",
        details: Optional[Dict[str, Any]] = None,
    ):
        self.message = message
        self.code = code
        self.details = details or {}
        super().__init__(message)


# ============================================================================
# Entity Extraction Exceptions
# ============================================================================


class EntityNotFoundError(IntelligenceError):
    """Raised when an entity is not found."""

    def __init__(self, entity_id: str):
        super().__init__(
            message=f"Entity not found: {entity_id}",
            code="ENTITY_NOT_FOUND",
            details={"entity_id": entity_id},
        )


class EntityExtractionError(IntelligenceError):
    """Raised when entity extraction fails."""

    def __init__(self, document_id: str, message: str):
        super().__init__(
            message=f"Entity extraction failed for document {document_id}: {message}",
            code="ENTITY_EXTRACTION_FAILED",
            details={"document_id": document_id},
        )


class ExtractorNotAvailableError(IntelligenceError):
    """Raised when the requested extractor is not available."""

    def __init__(self, extractor: str):
        super().__init__(
            message=f"Extractor not available: {extractor}",
            code="EXTRACTOR_NOT_AVAILABLE",
            details={"extractor": extractor},
        )


# ============================================================================
# Classification Exceptions
# ============================================================================


class ClassificationNotFoundError(IntelligenceError):
    """Raised when a classification is not found."""

    def __init__(self, classification_id: str):
        super().__init__(
            message=f"Classification not found: {classification_id}",
            code="CLASSIFICATION_NOT_FOUND",
            details={"classification_id": classification_id},
        )


class ClassificationError(IntelligenceError):
    """Raised when document classification fails."""

    def __init__(self, document_id: str, message: str):
        super().__init__(
            message=f"Classification failed for document {document_id}: {message}",
            code="CLASSIFICATION_FAILED",
            details={"document_id": document_id},
        )


class ClassifierNotAvailableError(IntelligenceError):
    """Raised when the requested classifier is not available."""

    def __init__(self, classifier: str):
        super().__init__(
            message=f"Classifier not available: {classifier}",
            code="CLASSIFIER_NOT_AVAILABLE",
            details={"classifier": classifier},
        )


# ============================================================================
# Form Recognition Exceptions
# ============================================================================


class FormFieldNotFoundError(IntelligenceError):
    """Raised when a form field is not found."""

    def __init__(self, field_id: str):
        super().__init__(
            message=f"Form field not found: {field_id}",
            code="FORM_FIELD_NOT_FOUND",
            details={"field_id": field_id},
        )


class FormExtractionError(IntelligenceError):
    """Raised when form extraction fails."""

    def __init__(self, document_id: str, message: str):
        super().__init__(
            message=f"Form extraction failed for document {document_id}: {message}",
            code="FORM_EXTRACTION_FAILED",
            details={"document_id": document_id},
        )


class FormParserNotAvailableError(IntelligenceError):
    """Raised when the requested form parser is not available."""

    def __init__(self, parser: str):
        super().__init__(
            message=f"Form parser not available: {parser}",
            code="PARSER_NOT_AVAILABLE",
            details={"parser": parser},
        )


# ============================================================================
# Template Exceptions
# ============================================================================


class FormTemplateNotFoundError(IntelligenceError):
    """Raised when a form template is not found."""

    def __init__(self, template_id: str):
        super().__init__(
            message=f"Form template not found: {template_id}",
            code="TEMPLATE_NOT_FOUND",
            details={"template_id": template_id},
        )


class DuplicateTemplateNameError(IntelligenceError):
    """Raised when a template with the same name already exists."""

    def __init__(self, name: str):
        super().__init__(
            message=f"Template with name '{name}' already exists",
            code="DUPLICATE_TEMPLATE_NAME",
            details={"name": name},
        )


class TemplateValidationError(IntelligenceError):
    """Raised when template validation fails."""

    def __init__(self, message: str, field: Optional[str] = None):
        super().__init__(
            message=f"Template validation failed: {message}",
            code="TEMPLATE_VALIDATION_FAILED",
            details={"field": field} if field else {},
        )


# ============================================================================
# Document Exceptions
# ============================================================================


class DocumentNotFoundError(IntelligenceError):
    """Raised when a document is not found."""

    def __init__(self, document_id: str):
        super().__init__(
            message=f"Document not found: {document_id}",
            code="DOCUMENT_NOT_FOUND",
            details={"document_id": document_id},
        )


class DocumentContentError(IntelligenceError):
    """Raised when document content cannot be retrieved."""

    def __init__(self, document_id: str, message: str):
        super().__init__(
            message=f"Cannot retrieve content for document {document_id}: {message}",
            code="DOCUMENT_CONTENT_ERROR",
            details={"document_id": document_id},
        )


class UnsupportedDocumentTypeError(IntelligenceError):
    """Raised when the document type is not supported for an operation."""

    def __init__(self, document_type: str, operation: str):
        super().__init__(
            message=f"Document type '{document_type}' is not supported for {operation}",
            code="UNSUPPORTED_DOCUMENT_TYPE",
            details={"document_type": document_type, "operation": operation},
        )


# ============================================================================
# Rate Limiting / Quota Exceptions
# ============================================================================


class QuotaExceededError(IntelligenceError):
    """Raised when intelligence quota is exceeded."""

    def __init__(self, operation: str, limit: int, current: int):
        super().__init__(
            message=f"Quota exceeded for {operation}: {current}/{limit}",
            code="QUOTA_EXCEEDED",
            details={"operation": operation, "limit": limit, "current": current},
        )


class RateLimitExceededError(IntelligenceError):
    """Raised when rate limit is exceeded."""

    def __init__(self, operation: str, retry_after: int):
        super().__init__(
            message=f"Rate limit exceeded for {operation}. Retry after {retry_after} seconds",
            code="RATE_LIMIT_EXCEEDED",
            details={"operation": operation, "retry_after": retry_after},
        )
