"""Tests for RemoteRerankerClient — HTTP client for reranker microservice."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

import httpx

from app.business.search.reranking.remote_client import RemoteRerankerClient
from app.business.search.reranking.base import RerankerResult
from app.business.search.exceptions import RerankerError


@pytest.fixture
def client():
    """Create a RemoteRerankerClient for testing."""
    return RemoteRerankerClient(
        base_url="http://reranker-worker:8000",
        timeout=10.0,
        top_n_default=25,
    )


@pytest.fixture
def sample_results():
    """Sample search results for reranking."""
    return [
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "content": "This is about machine learning and AI.",
            "score": 0.8,
            "metadata": {"page": 1},
        },
        {
            "chunk_id": "chunk-2",
            "document_id": "doc-1",
            "content": "Deep learning is a subset of machine learning.",
            "score": 0.7,
            "metadata": {"page": 2},
        },
        {
            "chunk_id": "chunk-3",
            "document_id": "doc-2",
            "content": "Python is a programming language.",
            "score": 0.5,
            "metadata": {"page": 1},
        },
    ]


@pytest.fixture
def mock_rerank_response():
    """Mock response from the reranker service."""
    return {
        "results": [
            {
                "chunk_id": "chunk-2",
                "document_id": "doc-1",
                "content": "Deep learning is a subset of machine learning.",
                "original_score": 0.7,
                "rerank_score": 0.92,
                "original_rank": 1,
                "new_rank": 0,
                "metadata": {"page": 2},
            },
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "content": "This is about machine learning and AI.",
                "original_score": 0.8,
                "rerank_score": 0.85,
                "original_rank": 0,
                "new_rank": 1,
                "metadata": {"page": 1},
            },
        ],
        "latency_ms": 150,
        "model_name": "jinaai/jina-reranker-v2-base-multilingual",
        "input_count": 3,
        "output_count": 2,
    }


class TestRemoteRerankerClientInit:
    """Test client initialization."""

    def test_init_with_defaults(self):
        client = RemoteRerankerClient(base_url="http://localhost:8000")
        assert client._base_url == "http://localhost:8000"
        assert client._timeout == 60.0
        assert client._client is None

    def test_init_strips_trailing_slash(self):
        client = RemoteRerankerClient(base_url="http://localhost:8000/")
        assert client._base_url == "http://localhost:8000"

    def test_reranker_type(self, client):
        assert client.reranker_type == "remote"


class TestRemoteRerankerClientRerank:
    """Test rerank method."""

    @pytest.mark.asyncio
    async def test_rerank_empty_results(self, client):
        results = await client.rerank("query", [], top_n=10)
        assert results == []

    @pytest.mark.asyncio
    async def test_rerank_success(self, client, sample_results, mock_rerank_response):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_rerank_response
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)
        mock_http_client.is_closed = False
        client._client = mock_http_client

        results = await client.rerank("machine learning", sample_results, top_n=2)

        assert len(results) == 2
        assert isinstance(results[0], RerankerResult)
        assert results[0].chunk_id == "chunk-2"
        assert results[0].rerank_score == 0.92
        assert results[0].new_rank == 0
        assert results[1].chunk_id == "chunk-1"
        assert results[1].rerank_score == 0.85

    @pytest.mark.asyncio
    async def test_rerank_sends_correct_payload(self, client, sample_results, mock_rerank_response):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_rerank_response
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)
        mock_http_client.is_closed = False
        client._client = mock_http_client

        await client.rerank("test query", sample_results, top_n=5)

        call_args = mock_http_client.post.call_args
        assert call_args[0][0] == "/rerank"
        payload = call_args[1]["json"]
        assert payload["query"] == "test query"
        assert payload["top_n"] == 5
        assert len(payload["chunks"]) == 3
        assert payload["chunks"][0]["chunk_id"] == "chunk-1"

    @pytest.mark.asyncio
    async def test_rerank_connect_error_raises_reranker_error(self, client, sample_results):
        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        mock_http_client.is_closed = False
        client._client = mock_http_client

        with pytest.raises(RerankerError) as exc_info:
            await client.rerank("query", sample_results)

        assert "unreachable" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_rerank_timeout_raises_reranker_error(self, client, sample_results):
        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(
            side_effect=httpx.ReadTimeout("Read timed out")
        )
        mock_http_client.is_closed = False
        client._client = mock_http_client

        with pytest.raises(RerankerError) as exc_info:
            await client.rerank("query", sample_results)

        assert "timed out" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_rerank_http_error_raises_reranker_error(self, client, sample_results):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "Internal Server Error",
                request=MagicMock(),
                response=mock_response,
            )
        )

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)
        mock_http_client.is_closed = False
        client._client = mock_http_client

        with pytest.raises(RerankerError):
            await client.rerank("query", sample_results)


class TestRemoteRerankerClientScorePair:
    """Test score_pair method."""

    @pytest.mark.asyncio
    async def test_score_pair_delegates_to_rerank(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [
                {
                    "chunk_id": "single",
                    "document_id": "",
                    "content": "test document",
                    "original_score": 0.0,
                    "rerank_score": 0.75,
                    "original_rank": 0,
                    "new_rank": 0,
                    "metadata": {},
                }
            ],
            "latency_ms": 10,
            "model_name": "test",
            "input_count": 1,
            "output_count": 1,
        }
        mock_response.raise_for_status = MagicMock()

        mock_http_client = AsyncMock()
        mock_http_client.post = AsyncMock(return_value=mock_response)
        mock_http_client.is_closed = False
        client._client = mock_http_client

        score = await client.score_pair("query", "test document")
        assert score == 0.75


class TestRemoteRerankerClientHealth:
    """Test health_check method."""

    @pytest.mark.asyncio
    async def test_health_check_success(self, client):
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "ok", "model_loaded": True}

        mock_http_client = AsyncMock()
        mock_http_client.get = AsyncMock(return_value=mock_response)
        mock_http_client.is_closed = False
        client._client = mock_http_client

        result = await client.health_check()
        assert result is True

    @pytest.mark.asyncio
    async def test_health_check_service_down(self, client):
        mock_http_client = AsyncMock()
        mock_http_client.get = AsyncMock(
            side_effect=httpx.ConnectError("Connection refused")
        )
        mock_http_client.is_closed = False
        client._client = mock_http_client

        result = await client.health_check()
        assert result is False

    @pytest.mark.asyncio
    async def test_health_check_model_not_loaded(self, client):
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "loading", "model_loaded": False}

        mock_http_client = AsyncMock()
        mock_http_client.get = AsyncMock(return_value=mock_response)
        mock_http_client.is_closed = False
        client._client = mock_http_client

        result = await client.health_check()
        assert result is False


class TestRemoteRerankerClientMetrics:
    """Test get_metrics method."""

    def test_get_metrics(self, client):
        results = [
            RerankerResult(
                chunk_id="c1", document_id="d1", content="test",
                original_score=0.5, rerank_score=0.8,
                original_rank=0, new_rank=0,
            ),
        ]
        metrics = client.get_metrics(results, latency_ms=100, input_count=3)
        assert metrics.input_count == 3
        assert metrics.output_count == 1
        assert metrics.latency_ms == 100
        assert metrics.model_name == "remote"


class TestRemoteRerankerClientClose:
    """Test close method."""

    @pytest.mark.asyncio
    async def test_close_client(self, client):
        mock_http_client = AsyncMock()
        mock_http_client.is_closed = False
        mock_http_client.aclose = AsyncMock()
        client._client = mock_http_client

        await client.close()
        mock_http_client.aclose.assert_called_once()
        assert client._client is None

    @pytest.mark.asyncio
    async def test_close_when_no_client(self, client):
        await client.close()  # Should not raise
