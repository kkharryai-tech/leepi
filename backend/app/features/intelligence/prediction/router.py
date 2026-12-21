"""FastAPI router for usage forecasting API."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.features.intelligence.prediction.service import UsageForecastService
from app.identity.auth.current_user import CurrentUser, get_current_user
from app.platform.database.connection import get_db
from app.platform.logging import get_logger

logger = get_logger(__name__)

forecast_router = APIRouter()


async def get_forecast_service(
    db: AsyncSession = Depends(get_db),
) -> UsageForecastService:
    """Build UsageForecastService from session."""
    return UsageForecastService(session=db)


@forecast_router.get("/forecasts")
async def get_forecasts(
    horizon: int = Query(7, ge=1, le=30, description="Forecast horizon in days"),
    current_user: CurrentUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get usage forecasts for the authenticated user's organization.

    Forecasts queries, chats, searches, and uploads using exponential smoothing
    on the last 30 days of daily aggregate data.

    Args:
        horizon: Number of days to forecast (1-30).
        current_user: Authenticated user.
        db: Database session.

    Returns:
        Forecasts with trend alerts.
    """
    service = UsageForecastService(session=db, horizon=horizon)
    return await service.get_forecasts(current_user.org_id)
