"""
Tests for cost collector.

TDD: These tests are written FIRST, before implementation.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime, timedelta
from uuid import uuid4

from app.observability.analytics.collectors.cost import CostCollector, COST_PER_1K_TOKENS


class TestCostConstants:
    """Test cost constants."""

    def test_gpt4_input_cost_defined(self):
        """Test GPT-4 input cost is defined."""
        assert "gpt-4" in COST_PER_1K_TOKENS
        assert "input" in COST_PER_1K_TOKENS["gpt-4"]

    def test_gpt4_output_cost_defined(self):
        """Test GPT-4 output cost is defined."""
        assert "output" in COST_PER_1K_TOKENS["gpt-4"]

    def test_gpt35_costs_defined(self):
        """Test GPT-3.5-turbo costs are defined."""
        assert "gpt-3.5-turbo" in COST_PER_1K_TOKENS

    def test_embedding_cost_defined(self):
        """Test embedding model costs are defined."""
        assert "text-embedding-ada-002" in COST_PER_1K_TOKENS


class TestCostCollector:
    """Test CostCollector implementation."""

    @pytest.fixture
    def mock_event_repo(self):
        """Create a mock usage event repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_cost_repo(self):
        """Create a mock cost breakdown repository."""
        return AsyncMock()

    @pytest.fixture
    def collector(self, mock_event_repo, mock_cost_repo):
        """Create a CostCollector with mocked dependencies."""
        return CostCollector(
            event_repo=mock_event_repo,
            cost_repo=mock_cost_repo,
        )

    def test_calculate_cost_gpt4_input(self, collector):
        """Test cost calculation for GPT-4 input tokens."""
        cost = collector.calculate_cost(
            model="gpt-4",
            tokens=1000,
            is_output=False,
        )

        # GPT-4 input is $0.03 per 1K tokens
        assert cost == pytest.approx(0.03, rel=0.01)

    def test_calculate_cost_gpt4_output(self, collector):
        """Test cost calculation for GPT-4 output tokens."""
        cost = collector.calculate_cost(
            model="gpt-4",
            tokens=1000,
            is_output=True,
        )

        # GPT-4 output is $0.06 per 1K tokens
        assert cost == pytest.approx(0.06, rel=0.01)

    def test_calculate_cost_gpt35(self, collector):
        """Test cost calculation for GPT-3.5-turbo."""
        cost = collector.calculate_cost(
            model="gpt-3.5-turbo",
            tokens=1000,
            is_output=False,
        )

        # GPT-3.5 input is $0.0015 per 1K tokens
        assert cost == pytest.approx(0.0015, rel=0.01)

    def test_calculate_cost_embedding(self, collector):
        """Test cost calculation for embeddings."""
        cost = collector.calculate_cost(
            model="text-embedding-ada-002",
            tokens=1000,
            is_output=False,
        )

        # Embedding is $0.0001 per 1K tokens
        assert cost == pytest.approx(0.0001, rel=0.01)

    def test_calculate_cost_unknown_model(self, collector):
        """Test cost calculation for unknown model uses default."""
        cost = collector.calculate_cost(
            model="unknown-model",
            tokens=1000,
            is_output=False,
        )

        # Should use default rate
        assert cost > 0

    def test_calculate_cost_scales_with_tokens(self, collector):
        """Test cost scales linearly with token count."""
        cost_1k = collector.calculate_cost(model="gpt-4", tokens=1000)
        cost_5k = collector.calculate_cost(model="gpt-4", tokens=5000)

        assert cost_5k == pytest.approx(cost_1k * 5, rel=0.01)

    @pytest.mark.asyncio
    async def test_estimate_query_cost(self, collector, org_id, user_id):
        """Test estimating cost for a query."""
        cost = await collector.estimate_query_cost(
            model="gpt-4",
            input_tokens=500,
            output_tokens=1000,
        )

        expected_input_cost = 0.03 * 0.5  # 500 tokens = 0.5 * $0.03
        expected_output_cost = 0.06 * 1.0  # 1000 tokens = 1.0 * $0.06
        expected_total = expected_input_cost + expected_output_cost

        assert cost == pytest.approx(expected_total, rel=0.01)

    @pytest.mark.asyncio
    async def test_get_cost_summary(self, collector, mock_event_repo, org_id):
        """Test getting cost summary for a time range."""
        events = [
            MagicMock(
                event_type="query_executed",
                tokens_used=1000,
                estimated_cost_usd=0.05,
                metadata_json={"model": "gpt-4"},
            ),
            MagicMock(
                event_type="query_executed",
                tokens_used=2000,
                estimated_cost_usd=0.03,
                metadata_json={"model": "gpt-3.5-turbo"},
            ),
            MagicMock(
                event_type="document_processed",
                tokens_used=500,
                estimated_cost_usd=0.001,
                metadata_json={"model": "text-embedding-ada-002"},
            ),
        ]
        mock_event_repo.get_events.return_value = events

        now = datetime.utcnow()
        result = await collector.get_cost_summary(
            org_id=org_id,
            start=now - timedelta(days=30),
            end=now,
        )

        assert "total_cost_usd" in result
        assert "by_model" in result
        assert "by_feature" in result

    @pytest.mark.asyncio
    async def test_calculate_period_costs(self, collector, mock_event_repo, mock_cost_repo, org_id):
        """Test calculating costs for a period."""
        events = [
            MagicMock(
                event_type="query_executed",
                tokens_used=1000,
                estimated_cost_usd=0.05,
                user_id=str(uuid4()),
                metadata_json={"model": "gpt-4"},
            ),
        ]
        mock_event_repo.get_events.return_value = events
        mock_cost_repo.upsert.return_value = MagicMock()

        now = datetime.utcnow()
        result = await collector.calculate_period_costs(
            org_id=org_id,
            period_start=now - timedelta(days=1),
            period_end=now,
            period_type="daily",
        )

        mock_cost_repo.upsert.assert_called_once()

    @pytest.mark.asyncio
    async def test_estimate_monthly_cost(self, collector, mock_event_repo, org_id):
        """Test estimating monthly cost based on recent usage."""
        # Simulate events from last 7 days
        events = [
            MagicMock(estimated_cost_usd=1.0) for _ in range(7)
        ]
        mock_event_repo.get_events.return_value = events

        result = await collector.estimate_monthly_cost(org_id=org_id)

        # 7 days with $1/day = $7, extrapolated to 30 days = ~$30
        assert result == pytest.approx(30.0, rel=0.2)
