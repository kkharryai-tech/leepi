"""Alembic environment configuration for Leepi.ai.

Configures Alembic to use the project's SQLAlchemy models and database
connection. Handles the GIN index special case and supports both
online (sync) and offline migration modes.
"""

import sys
from pathlib import Path
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

# Add backend directory to sys.path so app imports work
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.platform.config import get_settings  # noqa: E402
from app.platform.database.connection import Base  # noqa: E402

# Import ALL models to register them with Base.metadata
# (mirrors the imports in app/main.py lines 92-143)
from app.identity.tenants.models import Organization, Team, Membership, Invitation  # noqa: E402,F401
from app.identity.users.models import User  # noqa: E402,F401
from app.business.documents.models import (  # noqa: E402,F401
    Document, DocumentChunk, DocumentCollection, DocumentTag,
    document_collection_members, document_tag_associations,
)
from app.features.timeline.models import TimelineEntry, DocumentVersion, DocumentSnapshot  # noqa: E402,F401
from app.observability.analytics.models import (  # noqa: E402,F401
    UsageEvent, UsageAggregate, CostBreakdown, UserEngagement, DashboardSnapshot,
)
from app.features.research.models import (  # noqa: E402,F401
    ResearchSession, ResearchMessage, WebSearchResult, ResearchReport,
)
from app.features.sharing.models import FolderShare  # noqa: E402,F401
from app.features.intelligence.models import (  # noqa: E402,F401
    ExtractedEntity, DocumentClassification, FormField, FormTemplate,
    ClauseTemplate, ContractAnalysisResult,
)
from app.features.knowledge_graph.models import GraphEntity, GraphEdge, GraphEntityDocument  # noqa: E402,F401
from app.features.agents.models import WorkflowExecution, WorkflowQuotaUsage, CustomWorkflow, ExecutionShare  # noqa: E402,F401
from app.integrations.connectors.models import ConnectedAccount  # noqa: E402,F401
from app.observability.evaluation.models import EvaluationRun, EvaluationResult  # noqa: E402,F401
from app.observability.logging.models import LogRecord  # noqa: E402,F401
from app.business.chat.models import ChatSession, ChatMessage, ActiveConnection  # noqa: E402,F401
from app.business.search.models import SearchHistory, SavedSearch  # noqa: E402,F401
from app.business.rag.models import RAGQuery, PromptTemplate, RAGConfig, RAGCache  # noqa: E402,F401
from app.identity.auth.models import RefreshToken, MagicLink, OAuthConnection, PasswordResetToken  # noqa: E402,F401
from app.identity.billing.models import (  # noqa: E402,F401
    Subscription, StripeCustomer, PaymentMethod, Payment, Invoice, UsageQuota,
)
from app.security.audit.models import AuditLog  # noqa: E402,F401
from app.security.permissions.models import Permission, Role, RoleAssignment  # noqa: E402,F401
from app.features.templates.models import Template, TemplateVersion, TemplateCategory  # noqa: E402,F401
from app.features.diff.models import DiffResult, DiffSession, DiffSnapshot  # noqa: E402,F401
from app.integrations.notifications.models import Notification  # noqa: E402,F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Alembic autogenerate cannot represent GIN indexes with to_tsvector()
# and will repeatedly flag them as "changed". We exclude them.
EXCLUDED_INDEXES = {
    "idx_chunks_fts",
}


def include_object(
    object: object,
    name: str,
    type_: str,
    reflected: bool,
    compare_to: object,
) -> bool:
    """Filter objects during autogenerate comparison.

    Excludes GIN FTS indexes that Alembic cannot represent.

    Args:
        object: The schema object being inspected.
        name: The name of the object.
        type_: The type (table, column, index, etc.).
        reflected: Whether this was reflected from the database.
        compare_to: The object being compared against (model side).

    Returns:
        True to include the object, False to exclude.
    """
    if type_ == "index" and name in EXCLUDED_INDEXES:
        return False
    return True


def get_url() -> str:
    """Get database URL from application settings."""
    settings = get_settings()
    url = settings.database_url
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (generate SQL without connecting)."""
    url = get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (execute against live database)."""
    configuration = config.get_section(config.config_ini_section) or {}
    configuration["sqlalchemy.url"] = get_url()

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
