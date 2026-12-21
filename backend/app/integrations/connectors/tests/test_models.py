"""Tests for ConnectedAccount model."""

import pytest
from datetime import datetime, timezone
from uuid import uuid4

from app.integrations.connectors.models import ConnectedAccount


class TestConnectedAccountModel:
    """Test ConnectedAccount SQLAlchemy model."""

    def test_create_instance_with_all_fields(self):
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=str(uuid4()),
            provider="google_drive",
            nango_connection_id="org-abc123",
            nango_integration_id="google-drive",
            provider_account_name="harry@gmail.com",
            status="active",
            metadata_json="{}",
        )
        assert account.provider == "google_drive"
        assert account.nango_connection_id == "org-abc123"
        assert account.nango_integration_id == "google-drive"
        assert account.provider_account_name == "harry@gmail.com"
        assert account.status == "active"
        # is_deleted default only applies at DB flush level (SoftDeleteMixin)

    def test_status_values(self):
        for status in ["active", "disconnected", "error"]:
            account = ConnectedAccount(
                id=str(uuid4()),
                org_id=str(uuid4()),
                provider="notion",
                nango_connection_id="org-def456",
                nango_integration_id="notion",
                provider_account_name="workspace-name",
                status=status,
                metadata_json="{}",
            )
            assert account.status == status

    def test_metadata_json_stores_custom_data(self):
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=str(uuid4()),
            provider="slack",
            nango_connection_id="org-ghi789",
            nango_integration_id="slack",
            provider_account_name="team-name",
            status="active",
            metadata_json='{"team_id": "T123"}',
        )
        assert '"team_id"' in account.metadata_json

    def test_soft_delete(self):
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=str(uuid4()),
            provider="google_drive",
            nango_connection_id="org-abc123",
            nango_integration_id="google-drive",
            provider_account_name="test@example.com",
            status="active",
            metadata_json="{}",
        )
        user_id = str(uuid4())
        account.soft_delete(user_id=user_id)

        assert account.is_deleted is True
        assert account.deleted_at is not None
        assert account.deleted_by_id == user_id

    def test_restore(self):
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=str(uuid4()),
            provider="google_drive",
            nango_connection_id="org-abc123",
            nango_integration_id="google-drive",
            provider_account_name="test@example.com",
            status="active",
            metadata_json="{}",
            is_deleted=True,
            deleted_at=datetime.now(timezone.utc),
        )
        account.restore()

        assert account.is_deleted is False
        assert account.deleted_at is None
        assert account.deleted_by_id is None

    def test_repr(self):
        account = ConnectedAccount(
            id="test-id",
            org_id="org-id",
            provider="slack",
            nango_connection_id="org-test",
            nango_integration_id="slack",
            provider_account_name="team",
            status="active",
            metadata_json="{}",
        )
        repr_str = repr(account)
        assert "ConnectedAccount" in repr_str
        assert "slack" in repr_str
        assert "active" in repr_str

    def test_tablename(self):
        assert ConnectedAccount.__tablename__ == "connected_accounts"

    def test_last_import_at_can_be_set(self):
        now = datetime.now(timezone.utc)
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=str(uuid4()),
            provider="notion",
            nango_connection_id="org-test",
            nango_integration_id="notion",
            provider_account_name="workspace",
            status="active",
            metadata_json="{}",
            last_import_at=now,
        )
        assert account.last_import_at == now

    def test_org_id_is_stored(self):
        org_id = str(uuid4())
        account = ConnectedAccount(
            id=str(uuid4()),
            org_id=org_id,
            provider="google_drive",
            nango_connection_id=f"org-{org_id}",
            nango_integration_id="google-drive",
            provider_account_name="test@example.com",
            status="active",
            metadata_json="{}",
        )
        assert account.org_id == org_id
        assert account.nango_connection_id == f"org-{org_id}"
