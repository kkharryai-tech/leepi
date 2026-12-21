"""Environment-based configuration for the agent service."""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    """Agent service configuration — all values from environment variables."""

    # LLM providers
    groq_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-2.5-flash"
    openai_timeout: float = 90.0

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/agent_db"

    # Embedding model (for similarity matching)
    embedding_model: str = "all-MiniLM-L6-v2"

    # Sentry (optional)
    sentry_dsn: str = ""
    environment: str = "production"

    # Slide generation
    slide_generation_mode: str = "single_call"  # "single_call" or "per_slide"

    # Limits
    max_sources_per_run: int = 10
    max_slide_count: int = 30
    url_fetch_timeout: float = 15.0
    gemini_timeout: float = 120.0
    groq_timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        return cls(
            groq_api_key=os.environ.get("GROQ_API_KEY", ""),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            groq_model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            openai_timeout=float(os.environ.get("OPENAI_TIMEOUT", "90.0")),
            database_url=os.environ.get(
                "AGENT_DATABASE_URL",
                "postgresql+asyncpg://postgres:postgres@localhost:5432/agent_db",
            ),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            sentry_dsn=os.environ.get("SENTRY_DSN", ""),
            environment=os.environ.get("ENVIRONMENT", "production"),
            slide_generation_mode=os.environ.get("SLIDE_GENERATION_MODE", "single_call"),
            max_sources_per_run=int(os.environ.get("MAX_SOURCES_PER_RUN", "10")),
            max_slide_count=int(os.environ.get("MAX_SLIDE_COUNT", "30")),
            url_fetch_timeout=float(os.environ.get("URL_FETCH_TIMEOUT", "15.0")),
            gemini_timeout=float(os.environ.get("GEMINI_TIMEOUT", "120.0")),
            groq_timeout=float(os.environ.get("GROQ_TIMEOUT", "60.0")),
        )


# Module-level singleton — loaded once before gunicorn fork
config = Config.from_env()
