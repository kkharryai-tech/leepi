"""
Cost collector for analytics.

Tracks and calculates costs for LLM usage, embeddings, and storage.
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from uuid import uuid4

from app.observability.analytics.models import CostBreakdown, PeriodType
from app.observability.analytics.repository import (
    IUsageEventRepository,
    ICostBreakdownRepository,
)


# Cost per 1K tokens for different models
COST_PER_1K_TOKENS: Dict[str, Dict[str, float]] = {
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
    "text-embedding-ada-002": {"input": 0.0001},
    "text-embedding-3-small": {"input": 0.00002},
    "text-embedding-3-large": {"input": 0.00013},
    "claude-3-opus": {"input": 0.015, "output": 0.075},
    "claude-3-sonnet": {"input": 0.003, "output": 0.015},
    "claude-3-haiku": {"input": 0.00025, "output": 0.00125},
    # Default fallback rates
    "default": {"input": 0.01, "output": 0.02},
}


class CostCollector:
    """
    Collector for cost data.

    Calculates and tracks costs for LLM operations, embeddings, and storage.
    """

    def __init__(
        self,
        event_repo: IUsageEventRepository,
        cost_repo: ICostBreakdownRepository,
    ):
        self.event_repo = event_repo
        self.cost_repo = cost_repo

    def calculate_cost(
        self,
        model: str,
        tokens: int,
        is_output: bool = False,
    ) -> float:
        """
        Calculate cost for token usage.

        Args:
            model: Model name
            tokens: Number of tokens
            is_output: Whether these are output tokens

        Returns:
            Cost in USD
        """
        costs = COST_PER_1K_TOKENS.get(model, COST_PER_1K_TOKENS["default"])
        rate_key = "output" if is_output else "input"
        rate = costs.get(rate_key, costs.get("input", 0.01))
        return (tokens / 1000) * rate

    async def estimate_query_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Estimate total cost for a query."""
        input_cost = self.calculate_cost(model, input_tokens, is_output=False)
        output_cost = self.calculate_cost(model, output_tokens, is_output=True)
        return input_cost + output_cost

    async def get_cost_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get cost summary for a time range."""
        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=10000,
        )

        total_cost = 0.0
        by_model: Dict[str, float] = {}
        by_feature: Dict[str, float] = {"rag": 0.0, "chat": 0.0, "search": 0.0, "embedding": 0.0}

        for event in events:
            cost = event.estimated_cost_usd
            total_cost += cost

            # Track by model
            model = event.metadata_json.get("model", "unknown")
            by_model[model] = by_model.get(model, 0.0) + cost

            # Track by feature
            if event.event_type == "query_executed":
                by_feature["rag"] += cost
            elif event.event_type == "chat_message":
                by_feature["chat"] += cost
            elif event.event_type == "search_executed":
                by_feature["search"] += cost
            elif event.event_type == "document_processed":
                by_feature["embedding"] += cost

        return {
            "total_cost_usd": total_cost,
            "by_model": by_model,
            "by_feature": by_feature,
        }

    async def calculate_period_costs(
        self,
        org_id: str,
        period_start: datetime,
        period_end: datetime,
        period_type: str,
    ) -> CostBreakdown:
        """Calculate and store costs for a period."""
        events = await self.event_repo.get_events(
            org_id=org_id,
            start=period_start,
            end=period_end,
            limit=10000,
        )

        costs_by_model: Dict[str, float] = {}
        costs_by_feature: Dict[str, float] = {}
        costs_by_user: Dict[str, float] = {}
        tokens_by_model: Dict[str, int] = {}

        for event in events:
            cost = event.estimated_cost_usd
            tokens = event.tokens_used

            # Track by model
            model = event.metadata_json.get("model", "unknown")
            costs_by_model[model] = costs_by_model.get(model, 0.0) + cost
            tokens_by_model[model] = tokens_by_model.get(model, 0) + tokens

            # Track by feature
            feature = self._event_to_feature(event.event_type)
            costs_by_feature[feature] = costs_by_feature.get(feature, 0.0) + cost

            # Track by user
            if event.user_id:
                costs_by_user[event.user_id] = costs_by_user.get(event.user_id, 0.0) + cost

        breakdown = CostBreakdown(
            id=str(uuid4()),
            organization_id=org_id,
            period_type=period_type,
            period_start=period_start,
            costs_by_model=costs_by_model,
            costs_by_feature=costs_by_feature,
            costs_by_user=costs_by_user,
            tokens_by_model=tokens_by_model,
        )

        return await self.cost_repo.upsert(breakdown)

    def _event_to_feature(self, event_type: str) -> str:
        """Map event type to feature category."""
        mapping = {
            "query_executed": "rag",
            "chat_message": "chat",
            "search_executed": "search",
            "document_processed": "embedding",
            "document_uploaded": "storage",
        }
        return mapping.get(event_type, "other")

    async def estimate_monthly_cost(
        self,
        org_id: str,
        days_sample: int = 7,
    ) -> float:
        """Estimate monthly cost based on recent usage."""
        end = datetime.utcnow()
        start = end - timedelta(days=days_sample)

        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=10000,
        )

        total_cost = sum(event.estimated_cost_usd for event in events)

        if days_sample > 0:
            daily_cost = total_cost / days_sample
            return daily_cost * 30  # Extrapolate to 30 days

        return 0.0
