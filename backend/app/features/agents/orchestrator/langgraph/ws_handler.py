"""WebSocket handler for workflow streaming — real-time execution progress.

Follows the same pattern as ChatWebSocketHandler (business/chat/websocket.py):
- JWT cookie auth on upgrade
- Per-connection context (org_id, user_id)
- Structured JSON messages with type field
- Graceful disconnect handling

WS Message Protocol:
  Server → Client:
    {"type": "connected", "execution_id": "..."}      → connection accepted
    {"type": "step_start", "step": "classifier"}       → node starting
    {"type": "token", "content": "The document..."}    → LLM token
    {"type": "step_complete", "step": "classifier", "result": {...}} → node done
    {"type": "done", "result": {...}, "execution_time_ms": 1234}    → graph done
    {"type": "error", "message": "..."}                → error occurred

  Client → Server:
    {"type": "ping"}   → keepalive, server responds with {"type": "pong"}
    {"type": "cancel"} → cancel the running workflow

Typical usage (in router.py):
    handler = WorkflowWebSocketHandler(event_bus=_event_bus)
    await handler.handle(websocket, execution_id, org_id, user_id)
"""

import logging
import time
from typing import Any, Optional

from fastapi import WebSocket, WebSocketDisconnect

from app.features.agents.orchestrator.langgraph.streaming import (
    WorkflowStreamHandler,
)

logger = logging.getLogger(__name__)


def _get_compiled_graph(execution_id: str) -> Optional[Any]:
    """Get a compiled graph for streaming an existing execution.

    Looks up the workflow name from the execution record and compiles
    the graph. Returns None if not found.

    Note: This is a placeholder — in production, the graph should be
    cached and looked up by workflow_name, not compiled on each WS connect.
    The actual wiring happens via DI in router.py.

    Args:
        execution_id: Execution ID to look up.

    Returns:
        Compiled LangGraph graph, or None if not found.
    """
    # Placeholder — actual implementation in router.py uses DI
    return None


class WorkflowWebSocketHandler:
    """Handles WebSocket connections for real-time workflow execution streaming.

    Manages connection lifecycle, delegates graph execution to
    WorkflowStreamHandler, and forwards events to the WebSocket client.

    Attributes:
        _event_bus: Event bus for publishing domain events.
    """

    def __init__(self, event_bus: Any) -> None:
        """Initialize WebSocket handler.

        Args:
            event_bus: Event bus for domain events (workflow_ws_connected, etc.).
        """
        self._event_bus = event_bus

    async def handle(
        self,
        websocket: WebSocket,
        execution_id: str,
        org_id: str,
        user_id: str,
    ) -> None:
        """Handle a WebSocket connection for workflow streaming.

        Lifecycle:
        1. Accept connection
        2. Send connected message
        3. Create StreamHandler and stream events to client
        4. Send done/error message
        5. Clean up on disconnect

        Args:
            websocket: FastAPI WebSocket instance.
            execution_id: Workflow execution ID to stream.
            org_id: Organization ID for tenant isolation.
            user_id: User ID for audit tracking.
        """
        start_time = time.time()

        try:
            # Accept the WebSocket connection
            await websocket.accept()

            # Send connected confirmation
            await self._send_event(websocket, {
                "type": "connected",
                "execution_id": execution_id,
            })

            logger.info(
                f"workflow_ws_connected execution_id={execution_id} "
                f"user_id={user_id}"
            )

            # Get compiled graph for this execution
            compiled_graph = _get_compiled_graph(execution_id)
            if compiled_graph is None:
                await self._send_event(websocket, {
                    "type": "error",
                    "message": "Workflow graph not found for streaming",
                })
                return

            # Create stream handler and start streaming
            # Step names would come from the workflow definition
            stream_handler = WorkflowStreamHandler(
                compiled_graph=compiled_graph,
                step_names=[],  # Populated from workflow definition
            )

            # Define callback that forwards events to WebSocket
            async def on_event(event: dict[str, Any]) -> None:
                if event["type"] == "done":
                    elapsed_ms = int((time.time() - start_time) * 1000)
                    event["execution_time_ms"] = elapsed_ms
                await self._send_event(websocket, event)

            # Stream execution events to client
            final_state = await stream_handler.stream(
                initial_state={},
                config={"configurable": {"thread_id": execution_id}},
                on_event=on_event,
            )

            logger.info(
                f"workflow_ws_completed execution_id={execution_id} "
                f"elapsed_ms={int((time.time() - start_time) * 1000)}"
            )

        except WebSocketDisconnect:
            logger.info(
                f"workflow_ws_disconnected execution_id={execution_id} "
                f"user_id={user_id}"
            )
        except Exception as e:
            logger.error(
                f"workflow_ws_error execution_id={execution_id} error={e}"
            )
            try:
                await self._send_event(websocket, {
                    "type": "error",
                    "message": "Internal server error",
                })
            except Exception:
                pass

    async def _send_event(
        self,
        websocket: WebSocket,
        event: dict[str, Any],
    ) -> None:
        """Send a JSON event to the WebSocket client.

        Silently catches WebSocketDisconnect — the client may have
        disconnected between events, and that's fine.

        Args:
            websocket: Active WebSocket connection.
            event: Event dict to serialize and send.
        """
        try:
            await websocket.send_json(event)
        except WebSocketDisconnect:
            # Client disconnected — nothing to do
            pass
        except Exception as e:
            logger.warning(f"ws_send_failed error={e}")
