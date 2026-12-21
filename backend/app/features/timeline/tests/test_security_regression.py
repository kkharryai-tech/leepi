"""
Security regression tests for timeline module.

Proves that C2 (hardcoded mock auth) is blocked — timeline requires real JWT auth.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.features.timeline.dependencies import get_current_user, CurrentUser


class TestTimelineAuthRegression:
    """C2 regression: Timeline must use JWT auth, not hardcoded mock user."""

    @pytest.mark.asyncio
    async def test_no_hardcoded_mock_user_id(self):
        """get_current_user must NOT return hardcoded 'mock-user-id'."""
        mock_user = MagicMock()
        mock_user.id = "real-user-789"
        mock_user.current_org_id = "real-org-012"
        mock_user.full_name = "Test User"
        mock_user.username = "testuser"
        mock_user.email = "test@example.com"
        mock_db = AsyncMock()

        result = await get_current_user(user=mock_user, db=mock_db)
        assert result.user_id != "mock-user-id"
        assert result.org_id != "mock-org-id"
        assert result.user_id == "real-user-789"
        assert result.org_id == "real-org-012"

    @pytest.mark.asyncio
    async def test_get_current_user_requires_user_object(self):
        """get_current_user takes a User model (from JWT), not nothing."""
        import inspect
        sig = inspect.signature(get_current_user)
        param_names = list(sig.parameters.keys())
        assert "user" in param_names
        assert "db" in param_names

    @pytest.mark.asyncio
    async def test_no_header_based_auth_in_dependencies(self):
        """No X-User-Id or X-Org-Id header extraction in timeline dependencies."""
        import importlib
        import inspect
        mod = importlib.import_module("app.features.timeline.dependencies")
        source = inspect.getsource(mod)
        assert "X-User-Id" not in source
        assert "X-Org-Id" not in source
        assert "mock-user-id" not in source
        assert "mock-org-id" not in source

    @pytest.mark.asyncio
    async def test_preserves_user_name_and_email(self):
        """Timeline CurrentUser preserves user_name and email from JWT user."""
        mock_user = MagicMock()
        mock_user.id = "user-abc"
        mock_user.current_org_id = "org-xyz"
        mock_user.full_name = "Jane Doe"
        mock_user.username = "janedoe"
        mock_user.email = "jane@example.com"
        mock_db = AsyncMock()

        result = await get_current_user(user=mock_user, db=mock_db)
        assert result.user_name == "Jane Doe"
        assert result.email == "jane@example.com"

    @pytest.mark.asyncio
    async def test_rejects_user_without_org(self):
        """Raises 403 when user has no org membership."""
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
