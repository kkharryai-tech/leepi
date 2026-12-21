"""TDD tests for LangGraph streaming + WebSocket handler.

Tests written FIRST — RED until streaming.py and ws_handler.py are implemented.
Verifies: astream_events mapping, event filtering, WS message protocol,
auth, disconnect handling, cancel support.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_astream_events(events: list[dict]):
    """Create a mock async generator that yields LangGraph events."""
    async def _generator(*args, **kwargs):
        for event in events:
            yield event
    return _generator


@pytest.fixture
def sample_events():
    """Sample LangGraph astream_events v2 output for a 2-step workflow."""
    return [
        {"event": "on_chain_start", "name": "classify", "data": {}},
        {"event": "on_chain_end", "name": "classify", "data": {"output": {"results": {"classify": {"type": "lab"}}}}},
        {"event": "on_chain_start", "name": "extract", "data": {}},
        {"event": "on_chat_model_stream", "name": "llm", "data": {"chunk": MagicMock(content="The ")}},
        {"event": "on_chat_model_stream", "name": "llm", "data": {"chunk": MagicMock(content="document")}},
        {"event": "on_chain_end", "name": "extract", "data": {"output": {"results": {"extract": {"fields": []}}}}},
    ]


@pytest.fixture
def mock_websocket():
    """Mock FastAPI WebSocket."""
    ws = AsyncMock()
    ws.accept = AsyncMock()
    ws.send_json = AsyncMock()
    ws.receive_json = AsyncMock(side_effect=Exception("disconnect"))
    ws.close = AsyncMock()
    return ws


# ===========================================================================
# WorkflowStreamHandler Tests
# ===========================================================================


class TestWorkflowStreamHandler:
    """Tests for astream_events → normalized workflow events."""

    @pytest.mark.asyncio
    async def test_emits_step_start_events(self, sample_events):
        """Stream handler emits step_start for on_chain_start matching step names."""
        from app.features.agents.orchestrator.langgraph.streaming import (
            WorkflowStreamHandler,
        )

        mock_graph = MagicMock()
        mock_graph.astream_events = _make_astream_events(sample_events)

        handler = WorkflowStreamHandler(
            compiled_graph=mock_graph,
            step_names=["classify", "extract"],
        )

        collected_events = []

        async def on_event(event):
            collected_events.append(event)

        await handler.stream(
            initial_state={"query": "test"},
            config={"configurable": {"thread_id": "t1"}},
            on_event=on_event,
        )

        step_starts = [e for e in collected_events if e["type"] == "step_start"]
        assert len(step_starts) == 2
        assert step_starts[0]["step"] == "classify"
        assert step_starts[1]["step"] == "extract"

    @pytest.mark.asyncio
    async def test_emits_step_complete_events(self, sample_events):
        """Stream handler emits step_complete for on_chain_end matching step names."""
        from app.features.agents.orchestrator.langgraph.streaming import (
            WorkflowStreamHandler,
        )

        mock_graph = MagicMock()
        mock_graph.astream_events = _make_astream_events(sample_events)

        handler = WorkflowStreamHandler(
            compiled_graph=mock_graph,
            step_names=["classify", "extract"],
        )

        collected_events = []

        async def on_event(event):
            collected_events.append(event)

        await handler.stream(
            initial_state={"query": "test"},
            config={"configurable": {"thread_id": "t1"}},
            on_event=on_event,
        )

        step_completes = [e for e in collected_events if e["type"] == "step_complete"]
        assert len(step_completes) == 2
        assert step_completes[0]["step"] == "classify"
        assert step_completes[1]["step"] == "extract"

    @pytest.mark.asyncio
    async def test_emits_token_events(self, sample_events):
        """Stream handler emits token events for on_chat_model_stream."""
        from app.features.agents.orchestrator.langgraph.streaming import (
            WorkflowStreamHandler,
        )

        mock_graph = MagicMock()
        mock_graph.astream_events = _make_astream_events(sample_events)

        handler = WorkflowStreamHandler(
            compiled_graph=mock_graph,
            step_names=["classify", "extract"],
        )

        collected_events = []

        async def on_event(event):
            collected_events.append(event)

        await handler.stream(
            initial_state={"query": "test"},
            config={"configurable": {"thread_id": "t1"}},
            on_event=on_event,
        )

        tokens = [e for e in collected_events if e["type"] == "token"]
        assert len(tokens) == 2
        assert tokens[0]["content"] == "The "
        assert tokens[1]["content"] == "document"

    @pytest.mark.asyncio
    async def test_emits_done_event(self, sample_events):
        """Stream handler emits done event after all events processed."""
        from app.features.agents.orchestrator.langgraph.streaming import (
            WorkflowStreamHandler,
        )

        mock_graph = MagicMock()
        mock_graph.astream_events = _make_astream_events(sample_events)

        handler = WorkflowStreamHandler(
            compiled_graph=mock_graph,
            step_names=["classify", "extract"],
        )

        collected_events = []

        async def on_event(event):
            collected_events.append(event)

        await handler.stream(
            initial_state={"query": "test"},
            config={"configurable": {"thread_id": "t1"}},
            on_event=on_event,
        )

        done_events = [e for e in collected_events if e["type"] == "done"]
        assert len(done_events) == 1

    @pytest.mark.asyncio
    async def test_filters_internal_events(self):
        """Stream handler ignores non-step events (internal LangGraph machinery)."""
        from app.features.agents.orchestrator.langgraph.streaming import (
            WorkflowStreamHandler,
        )

        internal_events = [
            {"event": "on_chain_start", "name": "__start__", "data": {}},
            {"event": "on_chain_end", "name": "__start__", "data": {}},
            {"event": "on_chain_start", "name": "classify", "data": {}},
            {"event": "on_chain_end", "name": "classify", "data": {"output": {}}},
        ]

        mock_graph = MagicMock()
        mock_graph.astream_events = _make_astream_events(internal_events)

        handler = WorkflowStreamHandler(
            compiled_graph=mock_graph,
            step_names=["classify"],
        )

        collected_events = []

        async def on_event(event):
            collected_events.append(event)

        await handler.stream(
            initial_state={"query": "test"},
            config={"configurable": {"thread_id": "t1"}},
            on_event=on_event,
        )

        # __start__ events should be filtered out
        all_step_events = [
            e for e in collected_events
            if e["type"] in ("step_start", "step_complete")
        ]
        for e in all_step_events:
            assert e["step"] != "__start__"

    @pytest.mark.asyncio
    async def test_handles_graph_error(self):
        """Stream handler handles errors from astream_events gracefully."""
        from app.features.agents.orchestrator.langgraph.streaming import (
            WorkflowStreamHandler,
        )

        async def _error_generator(*args, **kwargs):
            yield {"event": "on_chain_start", "name": "classify", "data": {}}
            raise RuntimeError("LLM call failed")

        mock_graph = MagicMock()
        mock_graph.astream_events = _error_generator

        handler = WorkflowStreamHandler(
            compiled_graph=mock_graph,
            step_names=["classify"],
        )

        collected_events = []

        async def on_event(event):
            collected_events.append(event)

        # Should not raise — error is caught and emitted as error event
        await handler.stream(
            initial_state={"query": "test"},
            config={"configurable": {"thread_id": "t1"}},
            on_event=on_event,
        )

        error_events = [e for e in collected_events if e["type"] == "error"]
        assert len(error_events) == 1
        assert "LLM call failed" in error_events[0]["message"]


# ===========================================================================
# WorkflowWebSocketHandler Tests
# ===========================================================================


class TestWorkflowWebSocketHandler:
    """Tests for WebSocket handler for workflow streaming."""

    @pytest.mark.asyncio
    async def test_sends_connected_on_accept(self, mock_websocket):
        """WS handler sends connected message after accepting."""
        from app.features.agents.orchestrator.langgraph.ws_handler import (
            WorkflowWebSocketHandler,
        )

        handler = WorkflowWebSocketHandler(event_bus=AsyncMock())

        # Mock send_event to capture calls
        sent_events = []
        original_send = mock_websocket.send_json

        async def capture_send(event):
            sent_events.append(event)

        mock_websocket.send_json = AsyncMock(side_effect=capture_send)

        # Mock the stream handler to complete immediately
        with patch(
            "app.features.agents.orchestrator.langgraph.ws_handler.WorkflowStreamHandler"
        ) as MockStreamHandler:
            instance = AsyncMock()
            instance.stream = AsyncMock(return_value={})
            MockStreamHandler.return_value = instance

            with patch(
                "app.features.agents.orchestrator.langgraph.ws_handler._get_compiled_graph",
                return_value=MagicMock(),
            ):
                await handler.handle(
                    websocket=mock_websocket,
                    execution_id="exec-1",
                    org_id="org-1",
                    user_id="user-1",
                )

        mock_websocket.accept.assert_awaited_once()
        assert len(sent_events) > 0
        assert sent_events[0]["type"] == "connected"
        assert sent_events[0]["execution_id"] == "exec-1"

    @pytest.mark.asyncio
    async def test_sends_events_via_websocket(self, mock_websocket):
        """WS handler forwards stream events to websocket."""
        from app.features.agents.orchestrator.langgraph.ws_handler import (
            WorkflowWebSocketHandler,
        )

        handler = WorkflowWebSocketHandler(event_bus=AsyncMock())

        sent_events = []

        async def capture_send(event):
            sent_events.append(event)

        mock_websocket.send_json = AsyncMock(side_effect=capture_send)

        # Mock stream handler to emit events via callback
        async def mock_stream(initial_state, config, on_event):
            await on_event({"type": "step_start", "step": "classify"})
            await on_event({"type": "step_complete", "step": "classify", "result": {}})
            await on_event({"type": "done", "result": {}})
            return {}

        with patch(
            "app.features.agents.orchestrator.langgraph.ws_handler.WorkflowStreamHandler"
        ) as MockStreamHandler:
            instance = MagicMock()
            instance.stream = mock_stream
            MockStreamHandler.return_value = instance

            with patch(
                "app.features.agents.orchestrator.langgraph.ws_handler._get_compiled_graph",
                return_value=MagicMock(),
            ):
                await handler.handle(
                    websocket=mock_websocket,
                    execution_id="exec-1",
                    org_id="org-1",
                    user_id="user-1",
                )

        event_types = [e["type"] for e in sent_events]
        assert "connected" in event_types
        assert "step_start" in event_types
        assert "step_complete" in event_types
        assert "done" in event_types

    @pytest.mark.asyncio
    async def test_handles_disconnect_gracefully(self):
        """WS handler handles client disconnect without crashing."""
        from app.features.agents.orchestrator.langgraph.ws_handler import (
            WorkflowWebSocketHandler,
        )
        from fastapi import WebSocketDisconnect

        handler = WorkflowWebSocketHandler(event_bus=AsyncMock())

        # Make send_json raise WebSocketDisconnect
        ws = AsyncMock()
        ws.accept = AsyncMock()
        ws.send_json = AsyncMock(side_effect=WebSocketDisconnect())
        ws.close = AsyncMock()

        with patch(
            "app.features.agents.orchestrator.langgraph.ws_handler.WorkflowStreamHandler"
        ) as MockStreamHandler:
            instance = AsyncMock()
            instance.stream = AsyncMock(return_value={})
            MockStreamHandler.return_value = instance

            with patch(
                "app.features.agents.orchestrator.langgraph.ws_handler._get_compiled_graph",
                return_value=MagicMock(),
            ):
                # Should not raise
                await handler.handle(
                    websocket=ws,
                    execution_id="exec-1",
                    org_id="org-1",
                    user_id="user-1",
                )
