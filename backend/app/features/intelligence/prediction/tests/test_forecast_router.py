"""Tests for forecast router endpoint."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.intelligence.prediction.router import forecast_router


@pytest.fixture
def mock_user():
    user = MagicMock()
    user.org_id = "org1"
    user.id = "user1"
    return user


@pytest.fixture
def mock_forecast_result():
    return {
        "org_id": "org1",
        "forecasts": [
            {
                "metric": "queries_executed",
                "forecast": [50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 62.0],
                "trend": "trending",
                "avg_recent": 45.0,
                "avg_forecast": 56.0,
                "pct_change": 24.4,
                "horizon_days": 7,
                "data_points_used": 14,
            }
        ],
        "alerts": [
            {"metric": "queries_executed", "trend": "trending", "pct_change": 24.4}
        ],
    }


def _build_client(mock_user, mock_forecast_result):
    """Build test client with patched service via context manager."""
    app = FastAPI()
    app.include_router(forecast_router, prefix="/api/v1/intelligence")

    from app.identity.auth.current_user import get_current_user
    from app.platform.database.connection import get_db

    app.dependency_overrides[get_current_user] = lambda: mock_user
    app.dependency_overrides[get_db] = lambda: AsyncMock()

    return TestClient(app), mock_forecast_result


class TestForecastEndpoint:
    def test_get_forecasts_success(self, mock_user, mock_forecast_result):
        with patch(
            "app.features.intelligence.prediction.router.UsageForecastService"
        ) as MockCls:
            instance = AsyncMock()
            instance.get_forecasts.return_value = mock_forecast_result
            MockCls.return_value = instance

            client, _ = _build_client(mock_user, mock_forecast_result)
            resp = client.get("/api/v1/intelligence/forecasts")

            assert resp.status_code == 200
            data = resp.json()
            assert data["org_id"] == "org1"
            assert len(data["forecasts"]) == 1
            assert data["forecasts"][0]["metric"] == "queries_executed"

    def test_get_forecasts_with_horizon(self, mock_user, mock_forecast_result):
        with patch(
            "app.features.intelligence.prediction.router.UsageForecastService"
        ) as MockCls:
            instance = AsyncMock()
            instance.get_forecasts.return_value = mock_forecast_result
            MockCls.return_value = instance

            client, _ = _build_client(mock_user, mock_forecast_result)
            resp = client.get("/api/v1/intelligence/forecasts", params={"horizon": 14})

            assert resp.status_code == 200

    def test_get_forecasts_includes_alerts(self, mock_user, mock_forecast_result):
        with patch(
            "app.features.intelligence.prediction.router.UsageForecastService"
        ) as MockCls:
            instance = AsyncMock()
            instance.get_forecasts.return_value = mock_forecast_result
            MockCls.return_value = instance

            client, _ = _build_client(mock_user, mock_forecast_result)
            resp = client.get("/api/v1/intelligence/forecasts")

            data = resp.json()
            assert len(data["alerts"]) == 1
            assert data["alerts"][0]["trend"] == "trending"
