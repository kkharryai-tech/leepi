"""Tests for ModalVisualClient — Modal serverless GPU embedding (pages + queries).

TDD: These tests define the expected behavior of the Modal client:
- Calls Modal Cls.from_name().embed_pages.remote.aio() with images
- Calls Modal Cls.from_name().embed_query.remote.aio() with query text
- Raises VisualServiceError on any Modal failure (no HTTP fallback)
- Converts Modal response to standard format
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.platform.visual.modal_client import ModalVisualClient, VisualServiceError


class TestModalVisualClientEmbedPages:
    """Tests for Modal serverless GPU page embedding."""

    def setup_method(self):
        self.client = ModalVisualClient(
            app_name="leepi-visual",
            function_name="ColPaliService",
            timeout=30,
        )

    @pytest.mark.asyncio
    async def test_modal_embed_calls_remote_aio(self):
        """Modal client calls Cls.from_name() and .remote.aio()."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(return_value=[
            [[0.1] * 128, [0.2] * 128],  # page 0: 2 patches
        ])
        mock_method.remote = mock_remote
        mock_cls.embed_pages = mock_method
        self.client._modal_cls = mock_cls

        pages = [{"page_number": 0, "image_base64": "dGVzdA=="}]
        result = await self.client.embed_pages(pages)

        assert result is not None
        assert "patches" in result
        assert len(result["patches"]) == 2  # 2 patches from 1 page
        assert result["patches"][0]["page_number"] == 0
        assert len(result["patches"][0]["vector"]) == 128

    @pytest.mark.asyncio
    async def test_modal_error_raises_visual_service_error(self):
        """Modal failure raises VisualServiceError (no HTTP fallback)."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(side_effect=ConnectionError("Modal unavailable"))
        mock_method.remote = mock_remote
        mock_cls.embed_pages = mock_method
        self.client._modal_cls = mock_cls

        pages = [{"page_number": 0, "image_base64": "dGVzdA=="}]
        with pytest.raises(VisualServiceError, match="Modal unavailable"):
            await self.client.embed_pages(pages)

    @pytest.mark.asyncio
    async def test_modal_timeout_raises_visual_service_error(self):
        """asyncio.TimeoutError on Modal call raises VisualServiceError."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(side_effect=asyncio.TimeoutError())
        mock_method.remote = mock_remote
        mock_cls.embed_pages = mock_method
        self.client._modal_cls = mock_cls

        pages = [{"page_number": 0, "image_base64": "dGVzdA=="}]
        with pytest.raises(VisualServiceError, match="Modal embed_pages failed"):
            await self.client.embed_pages(pages)

    @pytest.mark.asyncio
    async def test_modal_response_format_matches_http(self):
        """Modal response is converted to standard patch format."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(return_value=[
            [[0.1] * 128, [0.2] * 128, [0.3] * 128],  # page 0: 3 patches
            [[0.4] * 128, [0.5] * 128],                 # page 1: 2 patches
        ])
        mock_method.remote = mock_remote
        mock_cls.embed_pages = mock_method
        self.client._modal_cls = mock_cls

        pages = [
            {"page_number": 0, "image_base64": "dGVzdA=="},
            {"page_number": 1, "image_base64": "dGVzdA=="},
        ]
        result = await self.client.embed_pages(pages)

        assert "patches" in result
        assert "processing_time_ms" in result
        assert len(result["patches"]) == 5  # 3 + 2 patches total

        page_0_patches = [p for p in result["patches"] if p["page_number"] == 0]
        page_1_patches = [p for p in result["patches"] if p["page_number"] == 1]
        assert len(page_0_patches) == 3
        assert len(page_1_patches) == 2
        assert [p["patch_index"] for p in page_0_patches] == [0, 1, 2]
        assert [p["patch_index"] for p in page_1_patches] == [0, 1]

    @pytest.mark.asyncio
    async def test_modal_empty_input_returns_empty(self):
        """Empty pages list returns empty patches without calling Modal."""
        result = await self.client.embed_pages([])
        assert result == {"patches": [], "processing_time_ms": 0}


class TestModalVisualClientEmbedQuery:
    """Tests for Modal-based query embedding (all-Modal migration)."""

    def setup_method(self):
        self.client = ModalVisualClient(
            app_name="leepi-visual",
            function_name="ColPaliService",
            timeout=30,
        )

    @pytest.mark.asyncio
    async def test_embed_query_calls_modal_remote(self):
        """embed_query() calls Modal GPU and returns vectors dict."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(return_value=[[0.1] * 128 for _ in range(10)])
        mock_method.remote = mock_remote
        mock_cls.embed_query = mock_method
        self.client._modal_cls = mock_cls

        result = await self.client.embed_query("financial data analysis")

        assert "vectors" in result
        assert "processing_time_ms" in result
        assert len(result["vectors"]) == 10
        assert len(result["vectors"][0]) == 128

    @pytest.mark.asyncio
    async def test_embed_query_timeout_raises_visual_service_error(self):
        """Timeout on Modal query embedding raises VisualServiceError."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(side_effect=asyncio.TimeoutError())
        mock_method.remote = mock_remote
        mock_cls.embed_query = mock_method
        self.client._modal_cls = mock_cls

        with pytest.raises(VisualServiceError, match="timeout"):
            await self.client.embed_query("test query")

    @pytest.mark.asyncio
    async def test_embed_query_connection_error_raises(self):
        """ConnectionError on Modal raises VisualServiceError."""
        mock_cls = MagicMock()
        mock_method = MagicMock()
        mock_remote = MagicMock()
        mock_remote.aio = AsyncMock(side_effect=ConnectionError("Modal down"))
        mock_method.remote = mock_remote
        mock_cls.embed_query = mock_method
        self.client._modal_cls = mock_cls

        with pytest.raises(VisualServiceError, match="Modal down"):
            await self.client.embed_query("test query")

    @pytest.mark.asyncio
    async def test_embed_query_import_error_raises(self):
        """Missing Modal SDK raises VisualServiceError."""
        client = ModalVisualClient(
            app_name="leepi-visual",
            function_name="ColPaliService",
            timeout=30,
        )

        with patch.dict("sys.modules", {"modal": None}):
            with pytest.raises((VisualServiceError, ImportError)):
                await client.embed_query("test query")

    @pytest.mark.asyncio
    async def test_health_returns_ok(self):
        """health() returns status ok (no Modal health endpoint, stub)."""
        result = await self.client.health()
        assert result["status"] == "ok"
