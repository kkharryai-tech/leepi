"""Tests for GraphRAG retriever wiring in RAGService._get_strategy_factory().

Bug: _get_strategy_factory() created Retriever without graph_retriever kwarg,
so graph_enabled was always False and graph_chunks always 0.
The working code existed in dependencies.py:get_retriever() and
dependencies.py:get_strategy_factory() but was never called — dead code
since Feb 8 (ab0ba31).
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.asyncio
async def test_get_strategy_factory_creates_graph_retriever_when_enabled():
    """_get_strategy_factory must create GraphRAGRetriever when enable_graph_rag=True.

    This was the root cause of graph_enabled=false in all prod queries.
    """
    from app.business.rag.service import RAGService

    # Build minimal RAGService
    svc = RAGService.__new__(RAGService)
    svc._search_service = MagicMock()
    svc._llm_provider = MagicMock()
    svc._llm_provider.model_name = "test-model"
    svc._fast_llm_provider = MagicMock()
    svc._fast_llm_provider.model_name = "test-fast"
    svc._prompt_factory = MagicMock()
    svc._query_optimizer = None
    svc._strategy_factory = None
    svc._db = AsyncMock()

    # Mock settings to enable graph_rag
    mock_settings = MagicMock()
    mock_settings.enable_graph_rag = True
    mock_settings.kg_graph_hop_depth = 2
    mock_settings.kg_graph_max_results = 20
    mock_settings.kg_graph_score_discount = 0.9
    mock_settings.kg_graph_expansion_timeout_ms = 500
    mock_settings.rag_multi_document_grouping = True
    mock_settings.rag_multi_doc_max_token_share = 0.7
    mock_settings.rag_retriever_fetch_multiplier = 3.0

    with patch("app.platform.config.get_settings", return_value=mock_settings):
        factory = await svc._get_strategy_factory()

    retriever = factory._retriever
    assert retriever._graph_retriever is not None, (
        "_get_strategy_factory must wire GraphRAGRetriever into Retriever "
        "when enable_graph_rag=True. This was dead code since Feb 8."
    )


@pytest.mark.asyncio
async def test_get_strategy_factory_no_graph_retriever_when_disabled():
    """_get_strategy_factory must NOT create GraphRAGRetriever when enable_graph_rag=False."""
    from app.business.rag.service import RAGService

    svc = RAGService.__new__(RAGService)
    svc._search_service = MagicMock()
    svc._llm_provider = MagicMock()
    svc._llm_provider.model_name = "test-model"
    svc._fast_llm_provider = MagicMock()
    svc._fast_llm_provider.model_name = "test-fast"
    svc._prompt_factory = MagicMock()
    svc._query_optimizer = None
    svc._strategy_factory = None
    svc._db = AsyncMock()

    mock_settings = MagicMock()
    mock_settings.enable_graph_rag = False
    mock_settings.rag_multi_document_grouping = True
    mock_settings.rag_multi_doc_max_token_share = 0.7
    mock_settings.rag_retriever_fetch_multiplier = 3.0

    with patch("app.platform.config.get_settings", return_value=mock_settings):
        factory = await svc._get_strategy_factory()

    retriever = factory._retriever
    assert retriever._graph_retriever is None
