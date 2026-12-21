"""
Standardized log type constants for consistent categorization.

All logs should use these constants for the log_type field to enable
proper filtering, searching, and analytics.
"""


class LogType:
    """Standardized log type constants."""

    # ==========================================
    # RAG Pipeline
    # ==========================================
    RAG_QUERY_STARTED = "rag_query_started"
    RAG_QUERY_COMPLETED = "rag_query_completed"
    RAG_QUERY_FAILED = "rag_query_failed"
    RAG_RETRIEVAL_STARTED = "rag_retrieval_started"
    RAG_RETRIEVAL_COMPLETED = "rag_retrieval_completed"
    RAG_RETRIEVAL_NO_RESULTS = "rag_retrieval_no_results"
    RAG_RETRIEVAL_FAILED = "rag_retrieval_failed"
    RAG_RERANKING_STARTED = "rag_reranking_started"
    RAG_RERANKING_COMPLETED = "rag_reranking_completed"
    RAG_RERANKING_FAILED = "rag_reranking_failed"
    RAG_CONTEXT_BUILDING_STARTED = "rag_context_building_started"
    RAG_CONTEXT_BUILDING_COMPLETED = "rag_context_building_completed"
    RAG_SYNTHESIS_STARTED = "rag_synthesis_started"
    RAG_SYNTHESIS_COMPLETED = "rag_synthesis_completed"
    RAG_SYNTHESIS_FAILED = "rag_synthesis_failed"
    RAG_CITATIONS_EXTRACTED = "rag_citations_extracted"
    RAG_GUARDRAIL_TRIGGERED = "rag_guardrail_triggered"
    RAG_CACHE_HIT = "rag_cache_hit"
    RAG_CACHE_MISS = "rag_cache_miss"

    # ==========================================
    # Document Processing
    # ==========================================
    DOC_UPLOAD_STARTED = "doc_upload_started"
    DOC_UPLOAD_COMPLETED = "doc_upload_completed"
    DOC_UPLOAD_FAILED = "doc_upload_failed"
    DOC_PROCESSING_STARTED = "doc_processing_started"
    DOC_PROCESSING_COMPLETED = "doc_processing_completed"
    DOC_PROCESSING_FAILED = "doc_processing_failed"
    DOC_TEXT_EXTRACTION_STARTED = "doc_text_extraction_started"
    DOC_TEXT_EXTRACTION_COMPLETED = "doc_text_extraction_completed"
    DOC_TEXT_EXTRACTION_FAILED = "doc_text_extraction_failed"
    DOC_CHUNKING_STARTED = "doc_chunking_started"
    DOC_CHUNKING_COMPLETED = "doc_chunking_completed"
    DOC_EMBEDDING_STARTED = "doc_embedding_started"
    DOC_EMBEDDING_COMPLETED = "doc_embedding_completed"
    DOC_EMBEDDING_FAILED = "doc_embedding_failed"
    DOC_INDEXING_STARTED = "doc_indexing_started"
    DOC_INDEXING_COMPLETED = "doc_indexing_completed"
    DOC_INDEXING_FAILED = "doc_indexing_failed"
    DOC_DELETED = "doc_deleted"
    DOC_REPROCESSED = "doc_reprocessed"

    # ==========================================
    # Chat
    # ==========================================
    CHAT_SESSION_CREATED = "chat_session_created"
    CHAT_SESSION_UPDATED = "chat_session_updated"
    CHAT_SESSION_DELETED = "chat_session_deleted"
    CHAT_MESSAGE_SENT = "chat_message_sent"
    CHAT_MESSAGE_RECEIVED = "chat_message_received"
    CHAT_STREAMING_STARTED = "chat_streaming_started"
    CHAT_STREAMING_COMPLETED = "chat_streaming_completed"
    CHAT_STREAMING_FAILED = "chat_streaming_failed"
    CHAT_FEEDBACK_RECEIVED = "chat_feedback_received"

    # ==========================================
    # Research Agent
    # ==========================================
    RESEARCH_SESSION_CREATED = "research_session_created"
    RESEARCH_SESSION_UPDATED = "research_session_updated"
    RESEARCH_SESSION_DELETED = "research_session_deleted"
    RESEARCH_QUERY_STARTED = "research_query_started"
    RESEARCH_QUERY_COMPLETED = "research_query_completed"
    RESEARCH_QUERY_FAILED = "research_query_failed"
    RESEARCH_WEB_SEARCH_STARTED = "research_web_search_started"
    RESEARCH_WEB_SEARCH_COMPLETED = "research_web_search_completed"
    RESEARCH_WEB_SEARCH_FAILED = "research_web_search_failed"
    RESEARCH_REPORT_GENERATED = "research_report_generated"
    RESEARCH_CHART_GENERATED = "research_chart_generated"

    # ==========================================
    # Search
    # ==========================================
    SEARCH_QUERY_STARTED = "search_query_started"
    SEARCH_QUERY_COMPLETED = "search_query_completed"
    SEARCH_SEMANTIC_EXECUTED = "search_semantic_executed"
    SEARCH_BM25_EXECUTED = "search_bm25_executed"
    SEARCH_HYBRID_EXECUTED = "search_hybrid_executed"
    SEARCH_NO_RESULTS = "search_no_results"

    # ==========================================
    # Authentication
    # ==========================================
    AUTH_REGISTER_SUCCESS = "auth_register_success"
    AUTH_REGISTER_FAILED = "auth_register_failed"
    AUTH_LOGIN_SUCCESS = "auth_login_success"
    AUTH_LOGIN_FAILED = "auth_login_failed"
    AUTH_LOGOUT = "auth_logout"
    AUTH_TOKEN_REFRESHED = "auth_token_refreshed"
    AUTH_TOKEN_EXPIRED = "auth_token_expired"
    AUTH_PASSWORD_CHANGED = "auth_password_changed"
    AUTH_PASSWORD_RESET_REQUESTED = "auth_password_reset_requested"
    AUTH_PASSWORD_RESET_COMPLETED = "auth_password_reset_completed"
    AUTH_OAUTH_STARTED = "auth_oauth_started"
    AUTH_OAUTH_COMPLETED = "auth_oauth_completed"
    AUTH_OAUTH_FAILED = "auth_oauth_failed"
    AUTH_MAGIC_LINK_SENT = "auth_magic_link_sent"
    AUTH_MAGIC_LINK_VERIFIED = "auth_magic_link_verified"

    # ==========================================
    # Performance
    # ==========================================
    SLOW_REQUEST = "slow_request"
    SLOW_DATABASE_QUERY = "slow_database_query"
    SLOW_LLM_CALL = "slow_llm_call"
    SLOW_EMBEDDING_CALL = "slow_embedding_call"
    SLOW_RERANKER_CALL = "slow_reranker_call"
    LARGE_PAYLOAD = "large_payload"
    HIGH_MEMORY_USAGE = "high_memory_usage"

    # ==========================================
    # Database
    # ==========================================
    DATABASE_CONNECTION_OPENED = "database_connection_opened"
    DATABASE_CONNECTION_CLOSED = "database_connection_closed"
    DATABASE_CONNECTION_FAILED = "database_connection_failed"
    DATABASE_ERROR = "database_error"
    DATABASE_TRANSACTION_ROLLBACK = "database_transaction_rollback"

    # ==========================================
    # Frontend
    # ==========================================
    FRONTEND_ERROR = "frontend_error"
    FRONTEND_API_ERROR = "frontend_api_error"
    FRONTEND_JS_ERROR = "frontend_js_error"
    FRONTEND_PROMISE_REJECTION = "frontend_promise_rejection"
    FRONTEND_REACT_ERROR = "frontend_react_error"
    FRONTEND_NETWORK_ERROR = "frontend_network_error"
    FRONTEND_PERFORMANCE = "frontend_performance"
    FRONTEND_USER_ACTION = "frontend_user_action"
    FRONTEND_API_TIMING = "frontend_api_timing"

    # ==========================================
    # System
    # ==========================================
    SYSTEM_STARTUP = "system_startup"
    SYSTEM_SHUTDOWN = "system_shutdown"
    SYSTEM_CONFIG_LOADED = "system_config_loaded"
    HEALTH_CHECK_PASSED = "health_check_passed"
    HEALTH_CHECK_FAILED = "health_check_failed"
    CACHE_HIT = "cache_hit"
    CACHE_MISS = "cache_miss"
    CACHE_ERROR = "cache_error"

    # ==========================================
    # Billing
    # ==========================================
    BILLING_SUBSCRIPTION_CREATED = "billing_subscription_created"
    BILLING_SUBSCRIPTION_UPDATED = "billing_subscription_updated"
    BILLING_SUBSCRIPTION_CANCELED = "billing_subscription_canceled"
    BILLING_PAYMENT_SUCCESS = "billing_payment_success"
    BILLING_PAYMENT_FAILED = "billing_payment_failed"
    BILLING_QUOTA_EXCEEDED = "billing_quota_exceeded"
    BILLING_QUOTA_WARNING = "billing_quota_warning"

    # ==========================================
    # Security
    # ==========================================
    SECURITY_RATE_LIMIT_EXCEEDED = "security_rate_limit_exceeded"
    SECURITY_PROMPT_INJECTION_DETECTED = "security_prompt_injection_detected"
    SECURITY_UNAUTHORIZED_ACCESS = "security_unauthorized_access"
    SECURITY_INVALID_TOKEN = "security_invalid_token"
    SECURITY_SUSPICIOUS_ACTIVITY = "security_suspicious_activity"


# Helper function to get all log types (useful for validation)
def get_all_log_types() -> list[str]:
    """Get list of all defined log types."""
    return [
        value
        for key, value in vars(LogType).items()
        if not key.startswith("_") and isinstance(value, str)
    ]
