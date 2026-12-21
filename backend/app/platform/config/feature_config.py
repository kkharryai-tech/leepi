"""
Feature flags configuration.

Provides toggles for enabling/disabling features at runtime.
"""

from functools import lru_cache
from typing import Dict, Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class FeatureFlags(BaseSettings):
    """Feature flag settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="FEATURE_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Security Features
    rate_limiting: bool = Field(default=False, description="Enable rate limiting")
    prompt_protection: bool = Field(default=False, description="Enable prompt injection protection")
    content_filtering: bool = Field(default=False, description="Enable content filtering")
    pii_redaction: bool = Field(default=False, description="Enable PII redaction")

    # RAG Features
    hybrid_search: bool = Field(default=True, description="Enable hybrid search (semantic + BM25)")
    reranking: bool = Field(default=True, description="Enable search result reranking")
    chain_of_thought: bool = Field(default=True, description="Enable chain-of-thought reasoning")
    web_search: bool = Field(default=False, description="Enable web search fallback")
    web_search_page_fetch: bool = Field(default=True, description="Fetch page content for top web search results")

    # Document Processing
    docling_processing: bool = Field(default=True, description="Use Docling for document processing")
    ocr_enabled: bool = Field(default=False, description="Enable OCR for images")

    # Analytics
    usage_tracking: bool = Field(default=True, description="Enable usage analytics tracking")
    cost_tracking: bool = Field(default=True, description="Enable cost tracking")

    # UI Features
    dark_mode: bool = Field(default=True, description="Enable dark mode support")
    command_palette: bool = Field(default=True, description="Enable command palette (Cmd+K)")
    keyboard_shortcuts: bool = Field(default=True, description="Enable keyboard shortcuts")

    # Experimental Features
    voice_input: bool = Field(default=False, description="Enable voice input (STT)")
    voice_output: bool = Field(default=False, description="Enable voice output (TTS)")
    document_timeline: bool = Field(default=False, description="Enable document version timeline")
    regulatory_monitoring: bool = Field(default=False, description="Enable regulatory monitoring")

    def is_enabled(self, feature_name: str) -> bool:
        """Check if a feature is enabled by name."""
        return getattr(self, feature_name, False)

    def get_all(self) -> Dict[str, bool]:
        """Get all feature flags as a dictionary."""
        return {
            field_name: getattr(self, field_name)
            for field_name in self.model_fields
        }

    def get_enabled(self) -> Dict[str, bool]:
        """Get only enabled feature flags."""
        return {
            field_name: value
            for field_name, value in self.get_all().items()
            if value is True
        }


@lru_cache
def get_feature_flags() -> FeatureFlags:
    """Get cached feature flags instance."""
    return FeatureFlags()
