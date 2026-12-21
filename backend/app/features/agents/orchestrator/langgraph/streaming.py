"""LangGraph streaming handler — maps astream_events to normalized workflow events.

Iterates graph.astream_events(input, config, version="v2") and maps LangGraph's
internal event types to a normalized workflow event protocol that can be sent
to WebSocket clients or any other consumer.

Event mapping:
  LangGraph event                → Normalized event
  on_chain_start (step name)     → {"type": "step_start", "step": name}
  on_chain_end (step name)       → {"type": "step_complete", "step": name, "result": data}
  on_chat_model_stream           → {"type": "token", "content": text}
  graph complete                 → {"type": "done", "result": final_state}
  error during streaming         → {"type": "error", "message": str}

Filtering:
  - Only emits step_start/step_complete for nodes matching known step_names
  - Ignores internal LangGraph events (__start__, __end__, serialization, etc.)
  - Token events only for on_chat_model_stream (LLM token generation)

Typical usage:
    handler = WorkflowStreamHandler(compiled_graph, step_names=["classify", "extract"])
    result = await handler.stream(initial_state, config, on_event=ws.send_json)
"""

import logging
from typing import Any, Callable, Awaitable, Optional

logger = logging.getLogger(__name__)


class WorkflowStreamHandler:
    """Streams LangGraph execution events through a callback.

    Wraps graph.astream_events() and normalizes event types for consumers
    (WebSocket handler, SSE endpoint, or any async callback).

    Attributes:
        _compiled_graph: Compiled LangGraph StateGraph.
        _step_names: Known workflow step names for filtering.
    """

    def __init__(
        self,
        compiled_graph: Any,
        step_names: list[str],
    ) -> None:
        """Initialize stream handler.

        Args:
            compiled_graph: Compiled LangGraph graph (from GraphCompiler.compile()).
            step_names: List of workflow step names to emit events for.
                Used to filter out internal LangGraph nodes (__start__, etc.).
        """
        self._compiled_graph = compiled_graph
        self._step_names = set(step_names)

    async def stream(
        self,
        initial_state: dict[str, Any],
        config: dict[str, Any],
        on_event: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> dict[str, Any]:
        """Stream workflow execution events via callback.

        Iterates graph.astream_events() and maps each event to a normalized
        dict, calling on_event() for each. Returns the final graph state
        after all events are consumed.

        Args:
            initial_state: LangGraphWorkflowState to start from.
            config: LangGraph config dict (must include configurable.thread_id).
            on_event: Async callback invoked for each normalized event.
                Receives dicts like {"type": "step_start", "step": "classify"}.

        Returns:
            Final state dict from the completed graph, or empty dict on error.
        """
        final_state: dict[str, Any] = {}

        try:
            async for event in self._compiled_graph.astream_events(
                initial_state, config=config, version="v2"
            ):
                normalized = self._normalize_event(event)
                if normalized is not None:
                    await on_event(normalized)

                    # Track final state from step_complete events
                    if normalized["type"] == "step_complete":
                        final_state = normalized.get("result", final_state)

        except Exception as e:
            logger.error(f"stream_error error={e}")
            await on_event({
                "type": "error",
                "message": str(e),
            })
            return final_state

        # Emit done event after all events consumed
        await on_event({
            "type": "done",
            "result": final_state,
        })

        return final_state

    def _normalize_event(self, event: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Map a LangGraph event to a normalized workflow event.

        Args:
            event: Raw LangGraph astream_events v2 event dict with keys:
                event (str), name (str), data (dict).

        Returns:
            Normalized event dict, or None if the event should be filtered out.
        """
        event_type = event.get("event", "")
        name = event.get("name", "")
        data = event.get("data", {})

        # Step start — node begins execution
        if event_type == "on_chain_start" and name in self._step_names:
            return {
                "type": "step_start",
                "step": name,
            }

        # Step complete — node finished execution
        if event_type == "on_chain_end" and name in self._step_names:
            output = data.get("output", {})
            return {
                "type": "step_complete",
                "step": name,
                "result": output,
            }

        # Token streaming — LLM generating text
        if event_type == "on_chat_model_stream":
            chunk = data.get("chunk")
            if chunk is not None:
                content = getattr(chunk, "content", str(chunk))
                if content:
                    return {
                        "type": "token",
                        "content": content,
                    }

        # All other events are filtered out (internal LangGraph machinery)
        return None
