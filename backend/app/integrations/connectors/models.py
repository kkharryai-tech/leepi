"""SQLAlchemy model for connected third-party accounts.

Tokens are stored and encrypted by Nango (AES-GCM in Nango's own PostgreSQL).
We only store the org↔Nango connection mapping + display metadata.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    DateTime,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.platform.database.base_model import BaseModel, TenantAwareMixin, SoftDeleteMixin


class ConnectedAccount(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """Maps an org's connected provider to its Nango connection.

    One connection per provider per org (enforced by unique constraint).
    Nango connection_id format: ``org-{org_id}`` for org-level isolation.

    Attributes:
        provider: Provider name (e.g., "google_drive", "notion", "slack").
        nango_connection_id: ID used in Nango API calls (format: org-{org_id}).
        nango_integration_id: Nango integration config key (e.g., "google-drive").
        provider_account_name: Display name (e.g., "harry@gmail.com").
        status: Connection status ("active", "disconnected", "error").
        last_import_at: When content was last imported via this connection.
        metadata_json: Arbitrary JSON for provider-specific metadata.
    """

    __tablename__ = "connected_accounts"

    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    nango_connection_id: Mapped[str] = mapped_column(String(255), nullable=False)
    nango_integration_id: Mapped[str] = mapped_column(String(255), nullable=False)
    provider_account_name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), insert_default="active", nullable=False
    )
    last_import_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    metadata_json: Mapped[str] = mapped_column(
        Text, insert_default="{}", nullable=False
    )

    __table_args__ = (
        UniqueConstraint("org_id", "provider", name="uq_connected_account_org_provider"),
        Index("ix_connected_accounts_org_status", "org_id", "status"),
        Index("ix_connected_accounts_org_provider", "org_id", "provider"),
    )

    def __repr__(self) -> str:
        return (
            f"<ConnectedAccount(id={self.id}, org_id={self.org_id}, "
            f"provider={self.provider}, status={self.status})>"
        )
