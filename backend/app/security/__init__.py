# Security module for Document Chatbot
# Provides input validation, prompt injection protection, rate limiting, and content filtering

from .input_validation import InputSanitizer, MAX_QUERY_LENGTH, MAX_MESSAGE_LENGTH
from .prompt_protection import (
    PromptInjectionDetector,
    SafePromptBuilder,
    get_injection_detector,
    ThreatLevel,
)
from .content_filter import (
    get_response_filter,
    get_web_sanitizer,
    ResponseContentFilter,
    WebSearchResultSanitizer,
)

# Rate limiter requires slowapi - import conditionally
try:
    from .rate_limiter import (
        limiter,
        setup_rate_limiting,
        RateLimitConfig,
        get_ws_rate_limiter,
    )
    _RATE_LIMITER_AVAILABLE = True
except ImportError:
    _RATE_LIMITER_AVAILABLE = False
    limiter = None
    setup_rate_limiting = None
    RateLimitConfig = None
    get_ws_rate_limiter = None

__all__ = [
    # Input validation
    "InputSanitizer",
    "MAX_QUERY_LENGTH",
    "MAX_MESSAGE_LENGTH",
    # Prompt protection
    "PromptInjectionDetector",
    "SafePromptBuilder",
    "get_injection_detector",
    "ThreatLevel",
    # Rate limiting (requires slowapi)
    "limiter",
    "setup_rate_limiting",
    "RateLimitConfig",
    "get_ws_rate_limiter",
    # Content filtering
    "get_response_filter",
    "get_web_sanitizer",
    "ResponseContentFilter",
    "WebSearchResultSanitizer",
]
