"""
RAG-specific exceptions.

Extends the base Leepi.ai exception hierarchy with RAG-related errors.
"""

from typing import Optional, Dict, Any, List

from app.platform.exceptions.base import LeepiException


class RAGError(LeepiException):
    """Base exception for all RAG-related errors."""

    def __init__(
        self,
        message: str,
        code: str = "RAG_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code=code,
            status_code=status_code,
            details=details,
        )


class RetrievalError(RAGError):
    """Context retrieval failed."""

    def __init__(
        self,
        message: str = "Failed to retrieve relevant context",
        query: Optional[str] = None,
        search_type: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if query:
            details["query_preview"] = query[:100] + "..." if len(query) > 100 else query
        if search_type:
            details["search_type"] = search_type
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="RETRIEVAL_ERROR",
            status_code=502,
            details=details,
        )


class SynthesisError(RAGError):
    """Response generation failed."""

    def __init__(
        self,
        message: str = "Failed to generate response",
        model: Optional[str] = None,
        stage: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if model:
            details["model"] = model
        if stage:
            details["stage"] = stage
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="SYNTHESIS_ERROR",
            status_code=502,
            details=details,
        )


class GuardrailBlockedError(RAGError):
    """Response blocked by guardrail."""

    def __init__(
        self,
        guardrail_type: str,
        message: str = "Response blocked by guardrail",
        action: str = "blocked",
        reason: Optional[str] = None,
        details_info: Optional[Dict[str, Any]] = None,
    ):
        self.guardrail_type = guardrail_type
        self.reason = reason or message

        details = {
            "guardrail_type": guardrail_type,
            "action": action,
            "reason": self.reason,
        }
        if details_info:
            details.update(details_info)

        super().__init__(
            message=f"{message}: {guardrail_type}",
            code="GUARDRAIL_BLOCKED",
            status_code=422,
            details=details,
        )


class NoRelevantContextError(RAGError):
    """No relevant context found for the query."""

    def __init__(
        self,
        query: Optional[str] = None,
        min_score: Optional[float] = None,
        retrieved_count: int = 0,
    ):
        self.query = query
        self.min_score = min_score
        self.retrieved_count = retrieved_count

        details = {"retrieved_count": retrieved_count}
        if query:
            details["query_preview"] = query[:100] + "..." if len(query) > 100 else query
        if min_score is not None:
            details["min_score_threshold"] = min_score

        super().__init__(
            message="No relevant context found for the query. Try rephrasing or uploading relevant documents.",
            code="NO_RELEVANT_CONTEXT",
            status_code=404,
            details=details,
        )


class ContextTooLargeError(RAGError):
    """Context exceeds token limit."""

    def __init__(
        self,
        context_tokens: int,
        max_tokens: int,
        message: Optional[str] = None,
    ):
        super().__init__(
            message=message or f"Context ({context_tokens} tokens) exceeds maximum ({max_tokens} tokens)",
            code="CONTEXT_TOO_LARGE",
            status_code=413,
            details={
                "context_tokens": context_tokens,
                "max_tokens": max_tokens,
            },
        )


class TemplateNotFoundError(RAGError):
    """Prompt template not found."""

    def __init__(
        self,
        template_id: str,
        message: Optional[str] = None,
    ):
        super().__init__(
            message=message or f"Prompt template with id '{template_id}' not found",
            code="TEMPLATE_NOT_FOUND",
            status_code=404,
            details={"template_id": template_id},
        )


class InvalidRAGConfigError(RAGError):
    """Invalid RAG configuration."""

    def __init__(
        self,
        message: str = "Invalid RAG configuration",
        setting: Optional[str] = None,
        expected: Optional[str] = None,
        actual: Optional[str] = None,
    ):
        details = {}
        if setting:
            details["setting"] = setting
        if expected:
            details["expected"] = expected
        if actual:
            details["actual"] = actual

        super().__init__(
            message=message,
            code="INVALID_RAG_CONFIG",
            status_code=400,
            details=details,
        )


class StreamingError(RAGError):
    """Error during streaming response."""

    def __init__(
        self,
        message: str = "Error during streaming response",
        query_id: Optional[str] = None,
        tokens_generated: int = 0,
        original_error: Optional[Exception] = None,
    ):
        details = {"tokens_generated": tokens_generated}
        if query_id:
            details["query_id"] = query_id
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="STREAMING_ERROR",
            status_code=500,
            details=details,
        )


class RAGQueryNotFoundError(RAGError):
    """RAG query not found."""

    def __init__(
        self,
        query_id: str,
        message: Optional[str] = None,
    ):
        super().__init__(
            message=message or f"RAG query with id '{query_id}' not found",
            code="RAG_QUERY_NOT_FOUND",
            status_code=404,
            details={"query_id": query_id},
        )


class LLMProviderError(RAGError):
    """LLM provider error during RAG operation."""

    def __init__(
        self,
        provider: str,
        message: str = "LLM provider error",
        model: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {"provider": provider}
        if model:
            details["model"] = model
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=f"{provider} error: {message}",
            code="LLM_PROVIDER_ERROR",
            status_code=502,
            details=details,
        )


class GuardrailConfigError(RAGError):
    """Invalid guardrail configuration."""

    def __init__(
        self,
        guardrail_type: str,
        message: str = "Invalid guardrail configuration",
    ):
        super().__init__(
            message=f"{guardrail_type}: {message}",
            code="GUARDRAIL_CONFIG_ERROR",
            status_code=500,
            details={"guardrail_type": guardrail_type},
        )


class ConfigurationError(RAGError):
    """RAG configuration error."""

    def __init__(
        self,
        message: str = "Invalid RAG configuration",
        setting: Optional[str] = None,
        details_info: Optional[Dict[str, Any]] = None,
    ):
        details = details_info or {}
        if setting:
            details["setting"] = setting

        super().__init__(
            message=message,
            code="CONFIGURATION_ERROR",
            status_code=500,
            details=details,
        )


class QueryRewriteError(RAGError):
    """Query rewriting failed during multi-turn conversation."""

    def __init__(
        self,
        message: str = "Failed to rewrite query",
        original_query: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if original_query:
            details["original_query"] = original_query[:100]
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="QUERY_REWRITE_ERROR",
            status_code=500,
            details=details,
        )


class CacheError(RAGError):
    """RAG cache error."""

    def __init__(
        self,
        message: str = "Cache operation failed",
        operation: Optional[str] = None,
        original_error: Optional[Exception] = None,
    ):
        details = {}
        if operation:
            details["operation"] = operation
        if original_error:
            details["original_error"] = str(original_error)

        super().__init__(
            message=message,
            code="CACHE_ERROR",
            status_code=500,
            details=details,
        )
