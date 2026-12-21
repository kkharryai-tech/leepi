"""Tests for superuser admin tier management endpoints."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException

from app.identity.tenants.models import SubscriptionTier
from app.identity.billing.quotas.limits import TIER_QUOTAS, TIER_FEATURES


class TestGetOrgLimits:
    """GET /admin/orgs/{org_id}/limits — view org tier + quotas."""

    @pytest.mark.asyncio
    async def test_returns_org_tier_and_quotas(self):
        """Superuser can view any org's limits."""
        from app.platform.admin_router import get_org_limits

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_row = MagicMock()
        mock_row.subscription_tier = "free"
        mock_row.name = "Test Org"
        mock_result.first.return_value = mock_row
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await get_org_limits(org_id="org-123", db=mock_db)

        assert result["org_id"] == "org-123"
        assert result["tier"] == "free"
        assert result["org_name"] == "Test Org"
        assert "quotas" in result
        assert "features" in result
        assert result["quotas"]["max_documents"] == TIER_QUOTAS[SubscriptionTier.FREE]["max_documents"]

    @pytest.mark.asyncio
    async def test_org_not_found_returns_404(self):
        """Non-existent org returns 404."""
        from app.platform.admin_router import get_org_limits

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        with pytest.raises(HTTPException) as exc_info:
            await get_org_limits(org_id="nonexistent", db=mock_db)

        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_returns_correct_features_for_tier(self):
        """Features should match the tier's TIER_FEATURES config."""
        from app.platform.admin_router import get_org_limits

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_row = MagicMock()
        mock_row.subscription_tier = "pro"
        mock_row.name = "Pro Org"
        mock_result.first.return_value = mock_row
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await get_org_limits(org_id="org-pro", db=mock_db)

        assert result["tier"] == "pro"
        assert result["features"]["api_access"] is True
        assert result["features"]["connectors"] is True
        assert result["features"]["sharing"] is True


class TestChangeOrgTier:
    """PATCH /admin/orgs/{org_id}/tier — superuser tier override."""

    @pytest.mark.asyncio
    async def test_changes_tier_successfully(self):
        """Superuser can change any org's tier."""
        from app.platform.admin_router import change_org_tier, ChangeTierBody

        mock_db = AsyncMock()
        # First execute: check org exists
        mock_org_result = MagicMock()
        mock_org_row = MagicMock()
        mock_org_row.subscription_tier = "free"
        mock_org_row.name = "Test Org"
        mock_org_result.first.return_value = mock_org_row

        # Second execute: update org
        mock_update_result = MagicMock()
        mock_update_result.rowcount = 1

        mock_db.execute = AsyncMock(side_effect=[mock_org_result, mock_update_result])
        mock_db.commit = AsyncMock()

        body = ChangeTierBody(tier="starter")
        result = await change_org_tier(org_id="org-123", body=body, db=mock_db)

        assert result["org_id"] == "org-123"
        assert result["old_tier"] == "free"
        assert result["new_tier"] == "starter"
        mock_db.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalid_tier_returns_422(self):
        """Invalid tier name is rejected by Pydantic validation."""
        from app.platform.admin_router import ChangeTierBody
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            ChangeTierBody(tier="invalid_tier")

    @pytest.mark.asyncio
    async def test_org_not_found_returns_404(self):
        """Non-existent org returns 404."""
        from app.platform.admin_router import change_org_tier, ChangeTierBody

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        body = ChangeTierBody(tier="pro")
        with pytest.raises(HTTPException) as exc_info:
            await change_org_tier(org_id="nonexistent", body=body, db=mock_db)

        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_same_tier_returns_no_change(self):
        """Changing to same tier returns success with no_change flag."""
        from app.platform.admin_router import change_org_tier, ChangeTierBody

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_row = MagicMock()
        mock_row.subscription_tier = "pro"
        mock_row.name = "Pro Org"
        mock_result.first.return_value = mock_row
        mock_db.execute = AsyncMock(return_value=mock_result)

        body = ChangeTierBody(tier="pro")
        result = await change_org_tier(org_id="org-123", body=body, db=mock_db)

        assert result["old_tier"] == "pro"
        assert result["new_tier"] == "pro"
        assert result["changed"] is False
        # Should NOT commit (no change)
        mock_db.commit.assert_not_called()


class TestChangeTierBodyValidation:
    """Pydantic validation for tier change request."""

    def test_valid_tiers(self):
        """All valid tier names are accepted."""
        from app.platform.admin_router import ChangeTierBody

        for tier in ["free", "starter", "pro", "business"]:
            body = ChangeTierBody(tier=tier)
            assert body.tier == tier

    def test_invalid_tier_rejected(self):
        """Invalid tier names are rejected."""
        from app.platform.admin_router import ChangeTierBody
        from pydantic import ValidationError

        for invalid in ["gold", "enterprise", "premium", "", "FREE"]:
            with pytest.raises(ValidationError):
                ChangeTierBody(tier=invalid)
