"""
WebSocket handler for the chat module.

Real-time WebSocket communication for chat sessions.
Streaming response format per APP_VISION.md (lines 4526-4540).
"""

from typing import Dict, Optional, Any, AsyncIterator, List
from datetime import datetime
from uuid import uuid4
import logging
import asyncio
import time

from fastapi import WebSocket, WebSocketDisconnect

from app.business.chat.models import (
    ChatSession,
    ChatMessage,
    ActiveConnection,
    MessageRole,
    MessageStatus,
    ConnectionStatus,
)
from app.business.chat.repository import (
    ChatSessionRepository,
    ChatMessageRepository,
    ActiveConnectionRepository,
)
from app.business.chat.events import (
    UserConnected,
    UserDisconnected,
    TypingStarted,
    TypingStopped,
    MessageStreamed,
)
from app.business.rag.schemas import RAGQueryRequest, RAGStrategy
from app.business.rag.service import IRAGService, RAGService

logger = logging.getLogger(__name__)


class WSMessageType:
    """WebSocket message types."""
    
    # Client → Server
    PING = "ping"
    SUBSCRIBE = "subscribe"
    UNSUBSCRIBE = "unsubscribe"
    MESSAGE = "message"
    TYPING = "typing"
    
    # Server → Client
    PONG = "pong"
    START = "start"
    SOURCES = "sources"
    TOKEN = "token"
    DONE = "done"
    ERROR = "error"
    SUBSCRIBED = "subscribed"
    TYPING_UPDATE = "typing_update"
    SECTIONS = "sections"


class ChatWebSocketHandler:
    """
    Handler for chat WebSocket connections.
    
    Manages real-time communication including:
    - Connection lifecycle (connect, ping/pong, disconnect)
    - Session subscriptions
    - Message streaming with SSE-like format
    - Typing indicators
    - Broadcasting to session participants
    """
    
    def __init__(
        self,
        session_factory,
        search_service,
        llm_provider,
        event_bus,
        cache=None,
    ):
        """Initialize WebSocket handler."""
        self.session_factory = session_factory
        self.search_service = search_service
        self.llm_provider = llm_provider
        self.event_bus = event_bus
        self.cache = cache

        # In-memory connection mapping
        self._connections: Dict[str, WebSocket] = {}
        self._connection_sessions: Dict[str, str] = {}  # connection_id -> session_id
        # Per-connection context — thread-safe for multiple simultaneous connections
        self._connection_context: Dict[str, Dict[str, str]] = {}  # connection_id -> {org_id, user_id}
        # Rate limiting: sliding window of message timestamps per connection
        self._message_timestamps: Dict[str, List[float]] = {}
        self._rate_limit_messages_per_minute = 30
        self._max_message_size = 50_000  # 50KB
    
    def _get_context(self, connection_id: str) -> Dict[str, str]:
        """Get org_id and user_id for a connection."""
        ctx = self._connection_context.get(connection_id)
        if not ctx:
            return {"org_id": "unknown", "user_id": "unknown"}
        return ctx

    async def connect(
        self,
        websocket: WebSocket,
        org_id: str,
        user_id: str,
        client_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Handle new WebSocket connection.
        
        Args:
            websocket: FastAPI WebSocket instance
            org_id: Organization ID
            user_id: User ID
            client_info: Optional client metadata
            
        Returns:
            Connection ID
        """
        await websocket.accept()

        connection_id = str(uuid4())
        self._connection_context[connection_id] = {"org_id": org_id, "user_id": user_id}
        
        # Create connection record using a fresh session
        async with self.session_factory() as session:
            connection_repo = ActiveConnectionRepository(session)
            connection = ActiveConnection(
                id=str(uuid4()),
                user_id=user_id,
                org_id=org_id,
                connection_id=connection_id,
                client_info=client_info or {},
                status=ConnectionStatus.CONNECTED,
                is_typing=False,
                last_ping_at=datetime.utcnow(),
                created_at=datetime.utcnow(),
            )
            
            await connection_repo.create(connection)
            await session.commit()
            
        self._connections[connection_id] = websocket
        
        # Emit event
        event = UserConnected(
            org_id=org_id,
            user_id=user_id,
            connection_id=connection_id,
            client_info=client_info or {},
        )
        self.event_bus.publish(event)
        
        logger.info(
            "WebSocket connected",
            extra={
                "org_id": org_id,
                "user_id": user_id,
                "connection_id": connection_id,
            }
        )
        
        return connection_id
    
    async def disconnect(
        self,
        connection_id: str,
        org_id: str,
        user_id: str,
    ) -> None:
        """Handle WebSocket disconnection."""
        # Calculate session duration
        session_id = self._connection_sessions.get(connection_id)
        
        async with self.session_factory() as session:
            connection_repo = ActiveConnectionRepository(session)
            await connection_repo.disconnect(connection_id)
            await session.commit()
        
        # Remove from in-memory tracking
        self._connections.pop(connection_id, None)
        self._connection_sessions.pop(connection_id, None)
        self._connection_context.pop(connection_id, None)
        self._message_timestamps.pop(connection_id, None)
        
        # Emit event
        event = UserDisconnected(
            org_id=org_id,
            user_id=user_id,
            connection_id=connection_id,
            session_id=session_id,
            session_duration_ms=0,  # Would calculate from connection start
            messages_sent=0,
        )
        self.event_bus.publish(event)
        
        logger.info(
            "WebSocket disconnected",
            extra={"connection_id": connection_id}
        )
    
    async def handle_message(
        self,
        websocket: WebSocket,
        connection_id: str,
        message: Dict[str, Any],
    ) -> None:
        """
        Handle incoming WebSocket message.
        
        Args:
            websocket: WebSocket instance
            connection_id: Connection ID
            message: Parsed message dict with type and payload
        """
        msg_type = message.get("type")
        payload = message.get("payload")

        # Fallback for legacy format (direct payload)
        if not msg_type and not payload:
            msg_type = WSMessageType.MESSAGE
            payload = message
        elif msg_type and payload is None:
            payload = {}

        # Rate limiting — skip for pings
        if msg_type != WSMessageType.PING:
            now = time.time()
            timestamps = self._message_timestamps.setdefault(connection_id, [])
            # Prune timestamps older than 60s
            timestamps[:] = [t for t in timestamps if now - t < 60]
            if len(timestamps) >= self._rate_limit_messages_per_minute:
                await self._send_error(websocket, "Rate limit exceeded. Please slow down.")
                return
            timestamps.append(now)

        try:
            if msg_type == WSMessageType.PING:
                await self._handle_ping(websocket, connection_id)
            
            elif msg_type == WSMessageType.SUBSCRIBE:
                await self._handle_subscribe(websocket, connection_id, payload)
            
            elif msg_type == WSMessageType.UNSUBSCRIBE:
                await self._handle_unsubscribe(websocket, connection_id)
            
            elif msg_type == WSMessageType.MESSAGE:
                await self._handle_message(websocket, connection_id, payload)
            
            elif msg_type == WSMessageType.TYPING:
                await self._handle_typing(websocket, connection_id, payload)
            
            else:
                await self._send_error(websocket, f"Unknown message type: {msg_type}")
        
        except Exception as e:
            logger.exception("Error handling WebSocket message")
            await self._send_error(websocket, str(e))
    
    async def _handle_ping(self, websocket: WebSocket, connection_id: str) -> None:
        """Handle ping message."""
        async with self.session_factory() as session:
            connection_repo = ActiveConnectionRepository(session)
            await connection_repo.update_last_ping(connection_id)
            await session.commit()
            
        await websocket.send_json({
            "type": WSMessageType.PONG,
            "timestamp": datetime.utcnow().isoformat(),
        })
    
    async def _handle_subscribe(
        self,
        websocket: WebSocket,
        connection_id: str,
        payload: Dict[str, Any],
    ) -> None:
        """Handle session subscription."""
        session_id = payload.get("session_id")
        if not session_id:
            await self._send_error(websocket, "session_id required")
            return
        
        # Verify session exists and user has access
        ctx = self._get_context(connection_id)
        async with self.session_factory() as session:
            session_repo = ChatSessionRepository(session)
            chat_session = await session_repo.get_by_id(session_id, ctx["org_id"])
            
            if not chat_session:
                await self._send_error(websocket, f"Session {session_id} not found")
                return
            
            session_title = chat_session.title
        
        self._connection_sessions[connection_id] = session_id
        
        await websocket.send_json({
            "type": WSMessageType.SUBSCRIBED,
            "payload": {
                "session_id": session_id,
                "title": session_title,
            },
        })
    
    async def _handle_unsubscribe(
        self,
        websocket: WebSocket,
        connection_id: str,
    ) -> None:
        """Handle session unsubscription."""
        self._connection_sessions.pop(connection_id, None)
        await websocket.send_json({
            "type": "unsubscribed",
            "payload": {},
        })
    
    async def _handle_message(
        self,
        websocket: WebSocket,
        connection_id: str,
        payload: Dict[str, Any],
    ) -> None:
        """Handle incoming chat message with streaming and citation persistence."""
        content = payload.get("content")
        # Fall back to payload session_id when client skips SUBSCRIBE (e.g. frontend sends MESSAGE directly)
        session_id = self._connection_sessions.get(connection_id) or payload.get("session_id")
        # Document scoping — frontend sends document_ids for scoped RAG queries
        payload_doc_ids = payload.get("document_ids")
        # Web search mode — skip RAG, use web search + LLM
        web_search_enabled = payload.get("web_search_enabled", False)
        ctx = self._get_context(connection_id)
        org_id = ctx["org_id"]
        user_id = ctx["user_id"]

        if not content:
            await self._send_error(websocket, "content required")
            return

        if not session_id:
            await self._send_error(websocket, "Not subscribed to a session")
            return

        # Prompt injection detection (fast regex check)
        from app.security.prompt_protection import get_injection_detector
        injection_result = get_injection_detector().detect(content)
        if injection_result.should_block:
            logger.warning(
                f"prompt_injection_blocked_ws org_id={org_id} "
                f"session_id={session_id} "
                f"patterns={injection_result.detected_patterns}"
            )
            await self._send_error(websocket, "Your message could not be processed. Please rephrase your question.")
            return

        # Create user message
        async with self.session_factory() as session:
            message_repo = ChatMessageRepository(session)
            user_message = ChatMessage(
                id=str(uuid4()),
                org_id=org_id,
                session_id=session_id,
                role=MessageRole.USER,
                content=content,
                attachments=[],
                citations=[],
                suggested_questions=[],
                status=MessageStatus.SENT,
                tokens_used=len(content.split()),
                created_at=datetime.utcnow(),
            )

            await message_repo.create(user_message)
            await session.commit()

            # Get requested models
            requested_models = payload.get("models", [])
            if not requested_models:
                session_repo = ChatSessionRepository(session)
                chat_session = await session_repo.get_by_id(session_id, org_id)
                default_model = chat_session.settings_json.get("model") if chat_session else None
                from app.platform.config import get_settings
                _ws_settings = get_settings()
                _fallback_model = {"groq": _ws_settings.groq_model, "openai": _ws_settings.openai_model, "anthropic": _ws_settings.anthropic_model}.get(_ws_settings.llm_provider, _ws_settings.groq_model)
                requested_models = [default_model] if default_model else [_fallback_model]

            # Merge payload document_ids with session-level fallback (mirrors REST path in service.py)
            effective_doc_ids = payload_doc_ids or (chat_session.document_ids if chat_session else None) or []

        async def process_model(model_name: str):
            assistant_message_id = str(uuid4())

            # Create a dedicated session for this model's processing
            async with self.session_factory() as session:
                message_repo = ChatMessageRepository(session)

                # Create assistant message record (empty content — filled after streaming)
                assistant_message = ChatMessage(
                    id=assistant_message_id,
                    org_id=org_id,
                    session_id=session_id,
                    role=MessageRole.ASSISTANT,
                    content="",
                    status=MessageStatus.SENT,
                    created_at=datetime.utcnow(),
                    metadata_json={"model": model_name},
                )
                await message_repo.create(assistant_message)
                await session.commit()

                # Build QueryOrchestrator and route the query
                from app.business.documents.repository import DocumentRepository
                from app.business.chat.query_orchestrator import QueryOrchestrator
                from app.platform.config.feature_config import get_feature_flags

                doc_repo = DocumentRepository(session)

                # Build orchestrator (reuses rag_service components once created)
                rag_service_pre = RAGService(
                    db=session,
                    search_service=self.search_service,
                    llm_provider=self.llm_provider,
                    event_bus=self.event_bus,
                    cache=self.cache,
                )
                orchestrator = QueryOrchestrator(
                    doc_repo=doc_repo,
                    query_router=rag_service_pre._query_router,
                    spell_corrector=rag_service_pre._query_spell_corrector,
                    query_rewriter=rag_service_pre._query_rewriter,
                    fast_llm=rag_service_pre._fast_llm_provider,
                    feature_flags=get_feature_flags(),
                )

                try:
                    decision = await orchestrator.route(
                        query=content,
                        org_id=org_id,
                        user_id=user_id,
                        document_ids=effective_doc_ids,
                        web_search_enabled=web_search_enabled,
                    )
                except ValueError as exc:
                    await self._send_error(websocket, str(exc))
                    return

                # Handle zero-doc and meta-query decisions immediately
                if decision.kind in ("zero_doc", "meta_query"):
                    meta_type = "welcome" if decision.kind == "zero_doc" else "meta_query"
                    assistant_message.content = decision.content
                    assistant_message.metadata_json = {"type": meta_type, "model": "system"}
                    await session.commit()

                    async def _static_gen():
                        yield decision.content

                    await self.stream_response(
                        websocket, session_id, assistant_message_id,
                        _static_gen(), model_id="system",
                    )
                    return

                # Use preprocessed query from orchestrator for all downstream paths
                effective_content = decision.effective_query or content

                # Web search mode — skip RAG, use web search + LLM directly
                if decision.kind == "web_search":
                    try:
                        from app.platform.web_search.factory import get_search_provider
                        from app.platform.llm.protocol import Message as LLMMessage

                        import asyncio as _asyncio

                        search_provider = get_search_provider()

                        # Run text search + instant answer in parallel
                        web_results, instant_answer = await _asyncio.gather(
                            search_provider.search(query=effective_content, max_results=5),
                            search_provider.get_instant_answer(effective_content),
                        )

                        # Fetch page content for top 2 results (feature-flagged)
                        if get_feature_flags().web_search_page_fetch:
                            from app.platform.web_search.page_fetcher import PageFetcher
                            page_fetcher = PageFetcher()
                            web_results = await page_fetcher.fetch_top_pages(web_results, max_pages=2)

                        web_context = search_provider.format_results_for_llm(web_results, instant_answer=instant_answer)
                        web_citations = search_provider.to_source_attribution(web_results)

                        # Build LLM messages with web context + chat history
                        llm_messages = [
                            LLMMessage.system(
                                "You are a web research assistant. Synthesize the search results into a direct answer.\n\n"
                                "FORMAT:\n"
                                "- Lead with the answer (no preamble like 'Based on the search results...')\n"
                                "- Cite sources as [1], [2] inline with facts\n"
                                "- For factual questions: state the fact, then supporting detail\n"
                                "- For how-to questions: numbered steps extracted from results\n"
                                "- For comparisons: bullet points with key differences\n"
                                "- Maximum 150 words for simple questions, 300 for complex\n\n"
                                "RULES:\n"
                                "- The search snippets ARE your knowledge — extract facts from them\n"
                                "- Never say 'I cannot access' or 'click the link'\n"
                                "- Never start with 'According to the search results'\n"
                                "- If results lack the answer, say 'The search results don't contain this information' in one sentence"
                            ),
                        ]

                        # Add recent chat history for conversational context
                        recent_msgs = await message_repo.get_recent(session_id, org_id, limit=6)
                        for msg in reversed(recent_msgs):
                            if msg.role == MessageRole.USER:
                                llm_messages.append(LLMMessage.user(msg.content))
                            elif msg.role == MessageRole.ASSISTANT:
                                llm_messages.append(LLMMessage.assistant(msg.content))

                        llm_messages.append(LLMMessage.user(
                            f"Web search results:\n{web_context}\n\nQuestion: {effective_content}"
                        ))

                        # Stream LLM response
                        total_content = await self.stream_response(
                            websocket, session_id, assistant_message_id,
                            self.llm_provider.generate_stream(
                                messages=llm_messages,
                                max_tokens=2000,
                                temperature=0.3,
                            ),
                            model_id=model_name,
                        )

                        # Persist message with web citations
                        await message_repo.update(
                            message_id=assistant_message_id,
                            org_id=org_id,
                            content=total_content,
                            citations=web_citations,
                            tokens_used=len(total_content.split()),
                            status=MessageStatus.DELIVERED,
                            metadata_json={"model": model_name, "source_mode": "web"},
                        )
                        await session.commit()

                        # Send citations to client
                        if web_citations:
                            await websocket.send_json({
                                "type": WSMessageType.SOURCES,
                                "payload": {
                                    "message_id": assistant_message_id,
                                    "citations": web_citations,
                                },
                            })
                        return  # Skip RAG path
                    except Exception as e:
                        logger.warning(f"ws_web_search_failed error={e}, falling back to RAG")
                        # Fall through to RAG path

                # Reuse the RAG service already created for the orchestrator
                rag_service = rag_service_pre

                if rag_service:
                    request = RAGQueryRequest(
                        query=effective_content,
                        session_id=session_id,
                        document_ids=effective_doc_ids if effective_doc_ids else None,
                        model=model_name,
                        stream=True,
                        skip_preprocessing=True,
                        pre_routing=decision.routing,
                    )

                    # Collect citations and metadata alongside text tokens
                    collected_citations = []
                    collected_metadata = {}

                    async def rag_stream_wrapper():
                        async for chunk in rag_service.query_stream(request, org_id, user_id):
                            if chunk.type == "text" and chunk.content:
                                yield chunk.content
                            elif chunk.type == "citation" and chunk.citation:
                                collected_citations.append(chunk.citation.dict() if hasattr(chunk.citation, 'dict') else chunk.citation)
                            elif chunk.type == "metadata" and chunk.metadata:
                                collected_metadata.update(chunk.metadata)
                            elif chunk.type == "done":
                                break

                    total_content = await self.stream_response(
                        websocket, session_id, assistant_message_id,
                        rag_stream_wrapper(), model_id=model_name,
                    )

                    # Persist streamed content + citations to DB
                    await message_repo.update(
                        message_id=assistant_message_id,
                        org_id=org_id,
                        content=total_content,
                        citations=collected_citations,
                        tokens_used=len(total_content.split()),
                        status=MessageStatus.DELIVERED,
                    )
                    await session.commit()

                    # Send citations to client as sources message
                    if collected_citations:
                        await websocket.send_json({
                            "type": WSMessageType.SOURCES,
                            "payload": {
                                "message_id": assistant_message_id,
                                "citations": collected_citations,
                            },
                        })

                    # SmartCards structured sections (after text + sources)
                    format_hint = collected_metadata.get("format_hint")
                    if format_hint and total_content:
                        try:
                            from app.platform.config import get_settings
                            _sc_settings = get_settings()
                            if _sc_settings.ENABLE_RAG_SMART_CARDS:
                                from app.business.rag.pipeline.smart_cards import generate_smart_cards
                                sections = await generate_smart_cards(
                                    query=content,
                                    response_text=total_content,
                                    format_hint=format_hint,
                                    llm_provider=self.llm_provider,
                                    max_tokens=_sc_settings.RAG_SMART_CARDS_MAX_TOKENS,
                                )
                                if sections:
                                    await websocket.send_json({
                                        "type": WSMessageType.SECTIONS,
                                        "payload": {
                                            "message_id": assistant_message_id,
                                            "sections": sections,
                                        },
                                    })
                                    # Persist sections to DB
                                    await message_repo.update(
                                        message_id=assistant_message_id,
                                        org_id=org_id,
                                        structured_sections=sections,
                                    )
                                    await session.commit()
                        except (TimeoutError, ValueError) as e:
                            logger.warning(f"ws_smart_cards_failed error={e}")
                else:
                    # Fallback to mock if RAG service not available
                    async def mock_response():
                        yield f"[{model_name}] I received your message: "
                        yield content[:50]
                        if len(content) > 50:
                            yield "..."

                    total_content = await self.stream_response(
                        websocket, session_id, assistant_message_id,
                        mock_response(), model_id=model_name,
                    )

                    # Persist mock content
                    await message_repo.update(
                        message_id=assistant_message_id,
                        org_id=org_id,
                        content=total_content,
                        status=MessageStatus.DELIVERED,
                    )
                    await session.commit()

        # Run all model requests in parallel
        results = await asyncio.gather(*(process_model(m) for m in requested_models), return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"ws_model_processing_failed error={r}")
    
    async def _handle_typing(
        self,
        websocket: WebSocket,
        connection_id: str,
        payload: Dict[str, Any],
    ) -> None:
        """Handle typing indicator."""
        is_typing = payload.get("is_typing", False)
        session_id = payload.get("session_id") or self._connection_sessions.get(connection_id)
        ctx = self._get_context(connection_id)

        async with self.session_factory() as session:
            connection_repo = ActiveConnectionRepository(session)
            await connection_repo.set_typing(connection_id, is_typing)
            await session.commit()

        # Broadcast typing indicator to other session participants
        if session_id:
            await self.broadcast_to_session(
                session_id,
                {
                    "type": WSMessageType.TYPING_UPDATE,
                    "payload": {
                        "user_id": ctx["user_id"],
                        "is_typing": is_typing,
                    },
                },
                exclude_connection=connection_id,
            )
    
    async def _send_error(self, websocket: WebSocket, message: str) -> None:
        """Send error message."""
        await websocket.send_json({
            "type": WSMessageType.ERROR,
            "payload": {"message": message},
            "timestamp": datetime.utcnow().isoformat(),
        })
    
    async def stream_response(
        self,
        websocket: WebSocket,
        session_id: str,
        message_id: str,
        stream: AsyncIterator[str],
        model_id: Optional[str] = None,
    ) -> str:
        """Stream LLM response to client token-by-token.

        Format per APP_VISION.md:
        - start: {"type": "start", "message_id": "..."}
        - token: {"type": "token", "content": "..."}
        - done: {"type": "done", "usage": {...}}

        Returns:
            The accumulated full response text for DB persistence.
        """
        # Send start
        await websocket.send_json({
            "type": WSMessageType.START,
            "payload": {
                "session_id": session_id,
                "message_id": message_id,
                "model_id": model_id,
            },
        })

        total_content = ""
        chunk_index = 0
        start_time = datetime.utcnow()

        try:
            async for chunk in stream:
                total_content += chunk
                chunk_index += 1

                await websocket.send_json({
                    "type": WSMessageType.TOKEN,
                    "payload": {
                        "content": chunk,
                        "chunk_index": chunk_index,
                        "model_id": model_id,
                        "message_id": message_id,
                    },
                })

        except Exception as e:
            logger.exception("Error during streaming")
            await self._send_error(websocket, "An error occurred while streaming")
            return total_content

        # Calculate duration
        duration_ms = int((datetime.utcnow() - start_time).total_seconds() * 1000)

        # Send done
        await websocket.send_json({
            "type": WSMessageType.DONE,
            "payload": {
                "message_id": message_id,
                "model_id": model_id,
                "total_chunks": chunk_index,
                "usage": {
                    "tokens": len(total_content.split()),
                },
            },
        })

        # Emit streaming complete event
        event = MessageStreamed(
            org_id=session_id,  # Will be overwritten — event bus uses these for routing
            user_id="",
            session_id=session_id,
            message_id=message_id,
            total_chunks=chunk_index,
            total_tokens=len(total_content.split()),
            duration_ms=duration_ms,
        )
        self.event_bus.publish(event)

        return total_content
    
    async def broadcast_to_session(
        self,
        session_id: str,
        message: Dict[str, Any],
        exclude_connection: Optional[str] = None,
    ) -> None:
        """
        Broadcast message to all connections in a session.
        
        Args:
            session_id: Target session ID
            message: Message to broadcast
            exclude_connection: Optional connection to exclude
        """
        async with self.session_factory() as session:
            connection_repo = ActiveConnectionRepository(session)
            connections = await connection_repo.list_by_session(session_id)
        
        for conn in connections:
            if conn.connection_id == exclude_connection:
                continue
            
            websocket = self._connections.get(conn.connection_id)
            if websocket:
                try:
                    await websocket.send_json(message)
                except Exception:
                    logger.warning(f"Failed to send to {conn.connection_id}")
