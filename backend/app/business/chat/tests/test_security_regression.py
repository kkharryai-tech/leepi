"""
Security regression tests for chat module.

Proves that C1 (header spoofing bypass) is blocked — chat requires real JWT auth.
Written retroactively after fix (TDD rule: regression tests prove the fix holds).
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.business.chat.dependencies import get_current_user, CurrentUser


class TestChatAuthRegression:
    """C1 regression: Chat module must require JWT, not trust X-User-Id headers."""

    @pytest.mark.asyncio
    async def test_get_current_user_requires_user_object_not_headers(self):
        """get_current_user takes a User model object (from JWT), not raw strings."""
        import inspect
        sig = inspect.signature(get_current_user)
        param_names = list(sig.parameters.keys())
        # Must accept 'user' (JWT User model) and 'db', NOT 'user_id'/'org_id'
        assert "user" in param_names
        assert "db" in param_names
        assert "user_id" not in param_names
        assert "org_id" not in param_names

    @pytest.mark.asyncio
    async def test_no_header_based_auth_in_dependencies(self):
        """No X-User-Id or X-Org-Id header extraction in chat dependencies."""
        import importlib
        import inspect
        mod = importlib.import_module("app.business.chat.dependencies")
        source = inspect.getsource(mod)
        assert "X-User-Id" not in source
        assert "X-Org-Id" not in source
        assert "Header(" not in source

    @pytest.mark.asyncio
    async def test_get_current_user_uses_jwt_user_org_id(self):
        """get_current_user extracts org_id from JWT User model, not headers."""
        mock_user = MagicMock()
        mock_user.id = "jwt-user-123"
        mock_user.current_org_id = "jwt-org-456"
        mock_db = AsyncMock()

        result = await get_current_user(user=mock_user, db=mock_db)
        assert result.user_id == "jwt-user-123"
        assert result.org_id == "jwt-org-456"

    @pytest.mark.asyncio
    async def test_get_current_user_rejects_user_without_org(self):
        """get_current_user raises 403 when user has no org membership."""
        from fastapi import HTTPException

        mock_user = MagicMock()
        mock_user.id = "user-no-org"
        mock_user.current_org_id = None

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(user=mock_user, db=mock_db)
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_get_current_user_falls_back_to_membership_query(self):
        """When user has no current_org_id, falls back to Membership table lookup."""
        mock_user = MagicMock()
        mock_user.id = "user-abc"
        mock_user.current_org_id = None

        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = "org-from-membership"
        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(return_value=mock_result)

        result = await get_current_user(user=mock_user, db=mock_db)
        assert result.org_id == "org-from-membership"
        mock_db.execute.assert_called_once()
