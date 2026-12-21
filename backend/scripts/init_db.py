"""Initialize database for fresh environments (Docker, new Railway deploys).

On Railway (production), tables were created before Alembic was introduced.
Migration 0001 is a no-op "stamp" migration. Fresh databases (Docker) have
no tables at all, so running `alembic upgrade head` fails.

This script replicates what Railway's DB looks like:
1. Check if alembic_version table exists (i.e., DB already initialized)
2. If fresh: create all tables from SQLAlchemy models + stamp at head
3. If existing: run normal `alembic upgrade head`

Usage:
    python scripts/init_db.py   (called from Dockerfile CMD)
"""

import subprocess
import sys
from pathlib import Path

# Add backend dir to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import create_engine, inspect, text
from app.platform.config import get_settings
from app.platform.database.connection import Base

# Import ALL models so Base.metadata knows about them
from app.identity.tenants.models import Organization, Team, Membership, Invitation  # noqa: F401
from app.identity.users.models import User  # noqa: F401
from app.business.documents.models import (  # noqa: F401
    Document, DocumentChunk, DocumentCollection, DocumentTag,
    document_collection_members, document_tag_associations,
)
from app.features.timeline.models import TimelineEntry, DocumentVersion, DocumentSnapshot  # noqa: F401
from app.observability.analytics.models import (  # noqa: F401
    UsageEvent, UsageAggregate, CostBreakdown, UserEngagement, DashboardSnapshot,
)
from app.features.research.models import (  # noqa: F401
    ResearchSession, ResearchMessage, WebSearchResult, ResearchReport,
)
from app.features.sharing.models import FolderShare  # noqa: F401
from app.features.intelligence.models import (  # noqa: F401
    ExtractedEntity, DocumentClassification, FormField, FormTemplate,
    ClauseTemplate, ContractAnalysisResult,
)
from app.features.knowledge_graph.models import GraphEntity, GraphEdge, GraphEntityDocument  # noqa: F401
from app.features.agents.models import WorkflowExecution, WorkflowQuotaUsage, CustomWorkflow, ExecutionShare  # noqa: F401
from app.integrations.connectors.models import ConnectedAccount  # noqa: F401
from app.observability.evaluation.models import EvaluationRun, EvaluationResult  # noqa: F401
from app.observability.logging.models import LogRecord  # noqa: F401
from app.business.chat.models import ChatSession, ChatMessage, ActiveConnection  # noqa: F401
from app.business.search.models import SearchHistory, SavedSearch  # noqa: F401
from app.business.rag.models import RAGQuery, PromptTemplate, RAGConfig, RAGCache  # noqa: F401
from app.identity.auth.models import RefreshToken, MagicLink, OAuthConnection, PasswordResetToken  # noqa: F401
from app.identity.billing.models import (  # noqa: F401
    Subscription, StripeCustomer, PaymentMethod, Payment, Invoice, UsageQuota,
)
from app.security.audit.models import AuditLog  # noqa: F401
from app.security.permissions.models import Permission, Role, RoleAssignment  # noqa: F401
from app.features.templates.models import Template, TemplateVersion, TemplateCategory  # noqa: F401
from app.features.diff.models import DiffResult, DiffSession, DiffSnapshot  # noqa: F401
from app.integrations.notifications.models import Notification  # noqa: F401


def main() -> None:
    settings = get_settings()
    url = settings.database_url
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)

    engine = create_engine(url)
    inspector = inspect(engine)

    has_alembic = "alembic_version" in inspector.get_table_names()

    if has_alembic:
        # Existing DB — run normal migrations
        print("init_db: alembic_version found, running alembic upgrade head")
        result = subprocess.run(["alembic", "upgrade", "head"], cwd="/app")
        sys.exit(result.returncode)
    else:
        # Fresh DB — create all tables from models, then stamp
        existing_tables = inspector.get_table_names()
        if existing_tables:
            print(f"init_db: no alembic_version but {len(existing_tables)} tables exist — running alembic upgrade head")
            result = subprocess.run(["alembic", "upgrade", "head"], cwd="/app")
            sys.exit(result.returncode)

        print("init_db: fresh database, creating all tables from SQLAlchemy models")
        Base.metadata.create_all(engine)

        created_tables = inspect(engine).get_table_names()
        print(f"init_db: created {len(created_tables)} tables")

        # Stamp at head so future alembic upgrade head is a no-op
        print("init_db: stamping alembic at head")
        result = subprocess.run(["alembic", "stamp", "head"], cwd="/app")
        if result.returncode != 0:
            print("init_db: alembic stamp failed")
            sys.exit(result.returncode)

        print("init_db: database initialized successfully")

    engine.dispose()


if __name__ == "__main__":
    main()
