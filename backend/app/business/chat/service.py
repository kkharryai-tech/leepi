"""
Service layer for the chat module.

IChatService protocol and ChatService implementation.
Following patterns from documents/service.py.
Uses async repository methods for non-blocking I/O.
"""

from typing import Protocol, Optional, List, runtime_checkable
from datetime import datetime
from uuid import uuid4
import logging
import time

from app.platform.observability import traced
from app.business.chat.models import ChatSession, ChatMessage, MessageRole, MessageStatus, SessionStatus
from app.business.chat.schemas import (
    CreateSessionRequest,
    SendMessageRequest,
    UpdateSessionRequest,
    MessageFeedbackRequest,
    ExportSessionRequest,
    SessionResponse,
    SessionListResponse,
    SessionSummary,
    MessageResponse,
    MessageListResponse,
    SessionExportResponse,
    ChatStatsResponse,
    WSMessageChunk,
)
from app.business.chat.repository import (
    IChatSessionRepository,
    IChatMessageRepository,
    IActiveConnectionRepository,
)
from app.business.chat.events import (
    SessionCreated,
    SessionDeleted,
    MessageSent,
    FeedbackReceived,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Service Protocol (Async)
# =============================================================================

@runtime_checkable
class IChatService(Protocol):
    """Protocol for chat service operations."""

    async def create_session(
        self,
        org_id: str,
        user_id: str,
        request: CreateSessionRequest,
    ) -> ChatSession:
        """Create a new chat session."""
        ...

    async def get_session(
        self,
        session_id: str,
        org_id: str,
    ) -> Optional[ChatSession]:
        """Get session by ID."""
        ...

    async def list_sessions(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> SessionListResponse:
        """List sessions for a user."""
        ...

    async def update_session(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
        request: UpdateSessionRequest,
    ) -> ChatSession:
        """Update a session."""
        ...

    async def delete_session(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Delete a session."""
        ...

    async def send_message(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
        request: SendMessageRequest,
    ) -> MessageResponse:
        """Send a message in a session."""
        ...

    async def get_messages(
        self,
        session_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> MessageListResponse:
        """Get messages for a session."""
        ...

    async def submit_feedback(
        self,
        message_id: str,
        org_id: str,
        user_id: str,
        request: MessageFeedbackRequest,
    ) -> None:
        """Submit feedback on a message."""
        ...

    async def export_session(
        self,
        session_id: str,
        org_id: str,
        request: ExportSessionRequest,
    ) -> SessionExportResponse:
        """Export a session."""
        ...

    async def get_stats(
        self,
        org_id: str,
        user_id: str,
    ) -> ChatStatsResponse:
        """Get chat statistics."""
        ...


# =============================================================================
# Service Implementation (Async)
# =============================================================================

class ChatService:
    """
    Async chat service implementation.

    Handles all chat business logic including session management,
    messaging, and integration with RAG for query responses.
    """

    def __init__(
        self,
        session_repo: IChatSessionRepository,
        message_repo: IChatMessageRepository,
        connection_repo: IActiveConnectionRepository,
        event_bus,
        rag_service=None,
        history_buffer=None,
        fallback_max_tokens: int = 1024,
    ):
        """Initialize chat service with dependencies."""
        self.session_repo = session_repo
        self.message_repo = message_repo
        self.connection_repo = connection_repo
        self.event_bus = event_bus
        self.rag_service = rag_service
        self._history_buffer = history_buffer
        self._fallback_max_tokens = fallback_max_tokens

    # =========================================================================
    # Session Operations
    # =========================================================================

    async def create_session(
        self,
        org_id: str,
        user_id: str,
        request: CreateSessionRequest,
    ) -> ChatSession:
        """Create a new chat session."""
        session = ChatSession(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            title=request.title,
            document_ids=request.document_ids or [],
            collection_ids=request.collection_ids or [],
            status=SessionStatus.ACTIVE,
            message_count=0,
            total_tokens_used=0,
            is_pinned=False,
            settings_json=request.settings.model_dump() if request.settings else {},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        created_session = await self.session_repo.create(session)

        # Emit event
        event = SessionCreated(
            org_id=org_id,
            user_id=user_id,
            session_id=created_session.id,
            title=request.title,
            document_ids=request.document_ids or [],
        )
        self.event_bus.publish(event)

        logger.info(
            "Session created",
            extra={
                "org_id": org_id,
                "user_id": user_id,
                "session_id": created_session.id,
            }
        )

        return created_session

    async def get_session(
        self,
        session_id: str,
        org_id: str,
    ) -> Optional[ChatSession]:
        """Get session by ID."""
        return await self.session_repo.get_by_id(session_id, org_id)

    async def list_sessions(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> SessionListResponse:
        """List sessions for a user."""
        # Single DB pass — list_by_user returns (sessions, total) tuple.
        # Previously called count_by_user separately, wasting a round-trip.
        sessions, total = await self.session_repo.list_by_user(
            org_id=org_id,
            user_id=user_id,
            page=page,
            page_size=page_size,
            status=status,
        )

        items = [
            SessionSummary(
                id=s.id,
                title=s.title,
                message_count=s.message_count,
                is_pinned=s.is_pinned,
                document_count=len(s.document_ids) if s.document_ids else 0,
                last_message_at=s.last_message_at,
                created_at=s.created_at,
            )
            for s in sessions
        ]

        return SessionListResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
        )

    async def update_session(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
        request: UpdateSessionRequest,
    ) -> ChatSession:
        """Update a session."""
        session = await self.session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        if request.title is not None:
            session.title = request.title
        if request.document_ids is not None:
            old_scope = set(session.document_ids or [])
            new_scope = set(request.document_ids)
            if old_scope != new_scope and self._history_buffer:
                self._history_buffer.clear(session_id)
                logger.info(f"history_buffer_cleared_scope_change session_id={session_id}")
            session.document_ids = request.document_ids
        if request.collection_ids is not None:
            session.collection_ids = request.collection_ids
        if request.is_pinned is not None:
            session.is_pinned = request.is_pinned
        if request.settings is not None:
            session.settings_json = request.settings.model_dump()

        session.updated_at = datetime.utcnow()

        return await self.session_repo.update(session)

    async def delete_session(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
    ) -> bool:
        """Delete a session."""
        session = await self.session_repo.get_by_id(session_id, org_id)
        if not session:
            return False

        result = await self.session_repo.delete(session_id, org_id)

        if result:
            event = SessionDeleted(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                message_count=session.message_count,
                total_tokens_used=session.total_tokens_used,
            )
            self.event_bus.publish(event)

            logger.info(
                "Session deleted",
                extra={"org_id": org_id, "session_id": session_id}
            )

        return result

    # =========================================================================
    # Message Operations
    # =========================================================================

    @traced("chat_send_message")
    async def send_message(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
        request: SendMessageRequest,
    ) -> MessageResponse:
        """Send a user message in a session."""
        # Prompt injection detection (fast regex check before any processing)
        from app.security.prompt_protection import get_injection_detector
        injection_result = get_injection_detector().detect(request.content)
        if injection_result.should_block:
            logger.warning(
                f"prompt_injection_blocked_chat org_id={org_id} "
                f"session_id={session_id} "
                f"patterns={injection_result.detected_patterns}"
            )
            raise ValueError("Your message could not be processed. Please rephrase your question.")

        session = await self.session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        # Cache settings_json early — after session_repo.update() SQLAlchemy expires
        # attributes, and lazy-loading in async context causes MissingGreenlet.
        session_settings = session.settings_json or {}

        # Clear history buffer if per-message document scope differs from session
        if self._history_buffer and request.document_ids:
            current_scope = set(session.document_ids or [])
            message_scope = set(request.document_ids)
            if current_scope != message_scope:
                self._history_buffer.clear(session_id)
                logger.info(f"history_buffer_cleared_message_scope_change session_id={session_id}")

        # Fetch conversation history BEFORE creating user message
        # so the buffer contains only prior messages (not the current one)
        chat_history = []
        if self._history_buffer:
            try:
                chat_history = await self._history_buffer.get_history(
                    session_id, org_id, self.message_repo
                )
            except Exception as e:
                logger.warning(f"history_buffer_failed session_id={session_id} error={e}")

        # Create user message
        message = ChatMessage(
            id=str(uuid4()),
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.USER,
            content=request.content,
            attachments=[a.model_dump() for a in request.attachments] if request.attachments else [],
            citations=[],
            suggested_questions=[],
            status=MessageStatus.SENT,
            tokens_used=len(request.content.split()),  # Rough estimate
            created_at=datetime.utcnow(),
            metadata_json={"requested_models": request.models} if request.models else {},
        )

        created_message = await self.message_repo.create(message)

        # Update session stats
        session.increment_message_count(tokens=created_message.tokens_used)
        await self.session_repo.update(session)

        # Append user message to buffer
        if self._history_buffer:
            self._history_buffer.append(session_id, "user", request.content)

        # Emit event for user message
        user_event = MessageSent(
            org_id=org_id,
            user_id=user_id,
            session_id=session_id,
            message_id=created_message.id,
            role=MessageRole.USER,
            content_length=len(request.content),
            tokens_used=created_message.tokens_used,
            models=request.models,
        )
        self.event_bus.publish(user_event)

        # Process link attachments — ingest URLs as documents for RAG context
        link_doc_ids: list[str] = []
        if request.attachments:
            for attachment in request.attachments:
                if attachment.type == "link" and attachment.url:
                    try:
                        from app.business.documents.service import DocumentService
                        from app.platform.database.connection import AsyncSessionLocal
                        from app.business.documents.repository import (
                            DocumentRepository, DocumentChunkRepository,
                            DocumentCollectionRepository, DocumentTagRepository,
                        )
                        from app.business.documents.storage import DocumentStorageManager
                        from app.platform.storage.factory import get_storage_backend
                        from app.business.documents.processors.factory import get_cached_processor_factory
                        from app.business.documents.chunking import ChunkerFactory
                        from app.platform.events import EventBus as EvBus

                        # Fresh session for isolation
                        async with AsyncSessionLocal() as url_session:
                            doc_repo = DocumentRepository(url_session)
                            chunk_repo = DocumentChunkRepository(url_session)
                            coll_repo = DocumentCollectionRepository(url_session)
                            tag_repo = DocumentTagRepository(url_session)
                            storage_mgr = DocumentStorageManager(get_storage_backend())
                            doc_svc = DocumentService(
                                document_repo=doc_repo,
                                chunk_repo=chunk_repo,
                                collection_repo=coll_repo,
                                tag_repo=tag_repo,
                                storage_manager=storage_mgr,
                                processor_factory=get_cached_processor_factory(),
                                chunker_factory=ChunkerFactory(),
                                event_bus=EvBus(),
                            )
                            doc = await doc_svc.ingest_url(
                                url=attachment.url,
                                user_id=user_id,
                                org_id=org_id,
                                title=attachment.name,
                            )
                            await url_session.commit()

                            # Process synchronously so content is available for RAG
                            await doc_svc.process(
                                document_id=str(doc.id), org_id=org_id
                            )
                            link_doc_ids.append(str(doc.id))
                    except Exception as e:
                        logger.warning(f"chat_link_ingestion_failed url={attachment.url} error={e}")

        # If RAG service is available, generate assistant response
        if self.rag_service:
            from app.business.rag.schemas import RAGQueryRequest
            from app.business.rag.exceptions import NoRelevantContextError, GuardrailBlockedError, SynthesisError

            # Use the first model requested or default
            model_id = request.models[0] if request.models else None

            # Merge link document IDs with request/session document IDs
            base_doc_ids = request.document_ids or session.document_ids or []
            all_document_ids = list(set(base_doc_ids + link_doc_ids)) if link_doc_ids else base_doc_ids

            # Route the query through the orchestrator
            from app.business.documents.repository import DocumentRepository
            from app.business.chat.query_orchestrator import QueryOrchestrator
            from app.platform.config.feature_config import get_feature_flags

            doc_repo = DocumentRepository(self.message_repo.db)
            session_web = session_settings.get("web_search_enabled", False)
            do_web = request.web_search_enabled if request.web_search_enabled is not None else session_web

            orchestrator = QueryOrchestrator(
                doc_repo=doc_repo,
                query_router=self.rag_service._query_router,
                spell_corrector=self.rag_service._query_spell_corrector,
                query_rewriter=self.rag_service._query_rewriter,
                fast_llm=self.rag_service._fast_llm_provider,
                feature_flags=get_feature_flags(),
            )

            try:
                decision = await orchestrator.route(
                    query=request.content,
                    org_id=org_id,
                    user_id=user_id,
                    document_ids=all_document_ids,
                    web_search_enabled=do_web,
                )
            except ValueError as exc:
                raise ValueError(str(exc))

            # Handle zero-doc and meta-query immediately
            if decision.kind in ("zero_doc", "meta_query"):
                meta_type = "welcome" if decision.kind == "zero_doc" else "meta_query"
                assistant_msg = ChatMessage(
                    id=str(uuid4()),
                    org_id=org_id,
                    session_id=session_id,
                    role=MessageRole.ASSISTANT,
                    content=decision.content,
                    citations=[],
                    attachments=[],
                    suggested_questions=[],
                    status=MessageStatus.SENT,
                    tokens_used=0,
                    metadata_json={"type": meta_type, "model": "system"},
                )
                created_msg = await self.message_repo.create(assistant_msg)
                await self.message_repo.db.commit()

                self.event_bus.publish(MessageSent(
                    org_id=org_id, user_id=user_id, session_id=session_id,
                    message_id=created_msg.id, role=MessageRole.ASSISTANT,
                ))
                logger.info(f"orchestrator_{decision.kind} session_id={session_id} org_id={org_id}")
                return MessageResponse.model_validate(created_msg)

            effective_content = decision.effective_query or request.content

            rag_request = RAGQueryRequest(
                query=effective_content,
                session_id=session_id,
                document_ids=all_document_ids,
                collection_ids=session.collection_ids,
                model=model_id,
                include_reasoning=request.enable_reasoning,
                chat_history=chat_history if chat_history else None,
                skip_preprocessing=True,
                pre_routing=decision.routing,
            )

            # Initialize defaults before RAG try/except
            latency_ms = 0
            rag_response = None
            web_search_mode = False

            # Web search mode — skip RAG entirely, use web search + LLM
            if decision.kind == "web_search":
                try:
                    import time as _time
                    from app.platform.web_search.factory import get_search_provider
                    from app.platform.llm import get_llm_provider
                    from app.platform.llm.protocol import Message

                    import asyncio as _asyncio

                    web_start = _time.perf_counter()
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

                    llm_provider = get_llm_provider()
                    messages = [
                        Message.system(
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
                    for h in chat_history:
                        if h["role"] == "user":
                            messages.append(Message.user(h["content"]))
                        elif h["role"] == "assistant":
                            messages.append(Message.assistant(h["content"]))
                    messages.append(Message.user(
                        f"Web search results:\n{web_context}\n\nQuestion: {effective_content}"
                    ))

                    llm_response = await llm_provider.generate(
                        messages=messages,
                        max_tokens=2000,
                        temperature=0.3,
                    )
                    latency_ms = int((_time.perf_counter() - web_start) * 1000)

                    response_content = llm_response.content
                    response_citations = web_citations
                    response_confidence = None
                    response_reasoning = None
                    response_suggestions = []
                    response_tokens = llm_response.total_tokens or len(response_content.split())
                    response_model = llm_response.model
                    web_search_mode = True
                except Exception as e:
                    logger.warning(f"web_search_mode_failed error={e}, falling back to RAG")
                    # Fall through to RAG path

            if not web_search_mode:
                try:
                    from app.business.rag.citation_utils import citations_to_dicts

                    rag_start = time.perf_counter()
                    rag_response = await self.rag_service.query(rag_request, org_id, user_id)
                    latency_ms = int((time.perf_counter() - rag_start) * 1000)

                    response_content = rag_response.response
                    response_citations = citations_to_dicts(rag_response.citations)
                    response_confidence = rag_response.confidence_score
                    response_reasoning = rag_response.reasoning
                    response_suggestions = [q.text for q in rag_response.suggested_questions]
                    response_tokens = rag_response.tokens_used
                    response_model = rag_response.model_used
                except NoRelevantContextError:
                    # No document context available, use direct LLM call
                    logger.info("No document context, falling back to direct LLM response")

                    # Get the LLM provider from RAG service and generate direct response
                    from app.platform.llm import get_fast_llm_provider
                    from app.platform.llm.protocol import Message
                    llm_provider = get_fast_llm_provider()

                    # Build messages with conversation history for context
                    messages = []
                    for h in chat_history:
                        if h["role"] == "user":
                            messages.append(Message.user(h["content"]))
                        elif h["role"] == "assistant":
                            messages.append(Message.assistant(h["content"]))
                    messages.append(Message.user(request.content))
                    llm_response = await llm_provider.generate(
                        messages=messages,
                        max_tokens=self._fallback_max_tokens,
                    )

                    response_content = llm_response.content
                    response_citations = []
                    response_confidence = None
                    response_reasoning = None
                    response_suggestions = []
                    response_tokens = llm_response.total_tokens or len(response_content.split())
                    response_model = llm_response.model

                except GuardrailBlockedError as e:
                    # Guardrail blocked RAG response — log with type for visibility
                    logger.warning(
                        "chat_guardrail_blocked",
                        guardrail_type=e.guardrail_type,
                        message=str(e),
                        session_id=str(session_id),
                    )
                    from app.platform.llm import get_llm_provider
                    from app.platform.llm.protocol import Message
                    llm_provider = get_llm_provider()
                    messages = []
                    for h in chat_history:
                        if h["role"] == "user":
                            messages.append(Message.user(h["content"]))
                        elif h["role"] == "assistant":
                            messages.append(Message.assistant(h["content"]))
                    messages.append(Message.user(request.content))
                    llm_response = await llm_provider.generate(
                        messages=messages,
                        max_tokens=self._fallback_max_tokens,
                    )
                    response_content = llm_response.content
                    response_citations = []
                    response_confidence = None
                    response_reasoning = f"Guardrail blocked: {e.guardrail_type}"
                    response_suggestions = []
                    response_tokens = llm_response.total_tokens or len(response_content.split())
                    response_model = llm_response.model

                except SynthesisError as e:
                    # RAG synthesis failed (often wraps RerankerError) — log for visibility
                    logger.warning(
                        f"chat_synthesis_failed: {str(e)}",
                        extra={"session_id": str(session_id), "error": str(e)}
                    )
                    from app.platform.llm import get_llm_provider
                    from app.platform.llm.protocol import Message
                    llm_provider = get_llm_provider()
                    messages = []
                    for h in chat_history:
                        if h["role"] == "user":
                            messages.append(Message.user(h["content"]))
                        elif h["role"] == "assistant":
                            messages.append(Message.assistant(h["content"]))
                    messages.append(Message.user(request.content))
                    llm_response = await llm_provider.generate(
                        messages=messages,
                        max_tokens=self._fallback_max_tokens,
                    )
                    response_content = llm_response.content
                    response_citations = []
                    response_confidence = None
                    response_reasoning = None
                    response_suggestions = []
                    response_tokens = llm_response.total_tokens or len(response_content.split())
                    response_model = llm_response.model

                except Exception as e:
                    # Unexpected error — final safety net
                    logger.error(
                        "chat_rag_unexpected_error",
                        error=str(e),
                        error_type=type(e).__name__,
                        session_id=str(session_id),
                    )
                    from app.platform.llm import get_llm_provider
                    from app.platform.llm.protocol import Message
                    llm_provider = get_llm_provider()
                    messages = []
                    for h in chat_history:
                        if h["role"] == "user":
                            messages.append(Message.user(h["content"]))
                        elif h["role"] == "assistant":
                            messages.append(Message.assistant(h["content"]))
                    messages.append(Message.user(request.content))
                    llm_response = await llm_provider.generate(
                        messages=messages,
                        max_tokens=self._fallback_max_tokens,
                    )
                    response_content = llm_response.content
                    response_citations = []
                    response_confidence = None
                    response_reasoning = None
                    response_suggestions = []
                    response_tokens = llm_response.total_tokens or len(response_content.split())
                    response_model = llm_response.model

            # Create assistant message
            assistant_message = ChatMessage(
                id=str(uuid4()),
                org_id=org_id,
                session_id=session_id,
                role=MessageRole.ASSISTANT,
                content=response_content,
                citations=response_citations,
                confidence_score=response_confidence,
                reasoning=response_reasoning,
                suggested_questions=response_suggestions,
                structured_sections=getattr(rag_response, 'structured_sections', None) if rag_response else None,
                status=MessageStatus.SENT,
                tokens_used=response_tokens,
                created_at=datetime.utcnow(),
                metadata_json={
                    "model": response_model,
                    "latency_ms": latency_ms,
                    "strategy": getattr(rag_response, 'strategy_used', None) if not web_search_mode else "web_search",
                    "source_mode": "web" if web_search_mode else "rag",
                },
            )
            
            created_assistant_message = await self.message_repo.create(assistant_message)

            # Append assistant response to buffer
            if self._history_buffer:
                self._history_buffer.append(session_id, "assistant", response_content)

            # Update session stats for assistant message
            # Re-fetch session to ensure it's fresh after RAG query commit
            session = await self.session_repo.get_by_id(session_id, org_id)
            if session:
                session.increment_message_count(tokens=created_assistant_message.tokens_used)
                await self.session_repo.update(session)
            
            # Emit event for assistant message
            assistant_event = MessageSent(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                message_id=created_assistant_message.id,
                role=MessageRole.ASSISTANT,
                content_length=len(response_content),
                tokens_used=created_assistant_message.tokens_used,
                models=[response_model],
            )
            self.event_bus.publish(assistant_event)
            
            return MessageResponse.model_validate(created_assistant_message)

        return MessageResponse.model_validate(created_message)


    async def get_messages(
        self,
        session_id: str,
        org_id: str,
        page: int = 1,
        page_size: int = 50,
    ) -> MessageListResponse:
        """Get messages for a session."""
        # Single DB pass — list_by_session returns (messages, total) tuple.
        # Previously called count_by_session separately, wasting a round-trip.
        messages, total = await self.message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=page,
            page_size=page_size,
        )

        items = [MessageResponse.model_validate(m) for m in messages]

        return MessageListResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
        )

    async def submit_feedback(
        self,
        message_id: str,
        org_id: str,
        user_id: str,
        request: MessageFeedbackRequest,
    ) -> None:
        """Submit feedback on a message.

        Security barriers:
        1. Only assistant messages can receive feedback
        2. Only the session owner can submit feedback
        3. HTML tags are stripped from feedback text

        Args:
            message_id: Message to rate.
            org_id: Organization for multi-tenant isolation.
            user_id: User submitting the feedback.
            request: Feedback payload (rating: -1/0/1, optional text).

        Raises:
            ValueError: If message not found, wrong role, or not session owner.
        """
        import re

        message = await self.message_repo.get_by_id(message_id, org_id)
        if not message:
            raise ValueError(f"Message {message_id} not found")

        # BARRIER 1: Only assistant messages can receive feedback
        if message.role != "assistant":
            raise ValueError("Feedback can only be submitted on assistant messages")

        # BARRIER 2: Verify user owns the session
        session = await self.session_repo.get_by_id(message.session_id, org_id)
        if not session or session.created_by_id != user_id:
            raise ValueError("Cannot submit feedback on another user's messages")

        # BARRIER 3: Sanitize optional feedback text (strip HTML tags)
        sanitized_text = None
        if request.text:
            sanitized_text = re.sub(r'<[^>]+>', '', request.text).strip()

        await self.message_repo.update_feedback(
            message_id=message_id,
            org_id=org_id,
            rating=request.rating,
            text=sanitized_text,
        )

        # Emit event
        event = FeedbackReceived(
            org_id=org_id,
            user_id=user_id,
            message_id=message_id,
            rating=request.rating,
            has_text=sanitized_text is not None,
        )
        self.event_bus.publish(event)

        logger.info(f"feedback_received message_id={message_id} org_id={org_id} rating={request.rating}")

    # =========================================================================
    # Export and Stats
    # =========================================================================

    async def export_session(
        self,
        session_id: str,
        org_id: str,
        request: ExportSessionRequest,
    ) -> SessionExportResponse:
        """Export a session."""
        session = await self.session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        messages = await self.message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=1,
            page_size=1000,  # Get all messages
        )

        if request.format == "json":
            import json
            content = json.dumps({
                "session": {
                    "id": session.id,
                    "title": session.title,
                    "created_at": session.created_at.isoformat() if session.created_at else None,
                },
                "messages": [
                    {
                        "role": m.role,
                        "content": m.content,
                        "created_at": m.created_at.isoformat() if m.created_at else None,
                    }
                    for m in messages
                ],
            }, indent=2)
        elif request.format == "markdown":
            lines = [f"# {session.title or 'Chat Session'}", ""]
            for m in messages:
                role = "**User:**" if m.role == MessageRole.USER else "**Assistant:**"
                lines.append(f"{role} {m.content}")
                lines.append("")
            content = "\n".join(lines)
        else:
            content = None  # PDF would be generated separately

        return SessionExportResponse(
            session_id=session_id,
            format=request.format,
            content=content,
        )

    async def get_stats(
        self,
        org_id: str,
        user_id: str,
    ) -> ChatStatsResponse:
        """Get chat statistics."""
        stats = await self.session_repo.get_stats(org_id, user_id)

        return ChatStatsResponse(
            total_sessions=stats.get("total_sessions", 0),
            active_sessions=stats.get("active_sessions", 0),
            total_messages=stats.get("total_messages", 0),
            messages_today=stats.get("messages_today", 0),
            total_tokens_used=stats.get("total_tokens_used", 0),
            avg_messages_per_session=stats.get("avg_messages_per_session", 0.0),
            avg_response_time_ms=stats.get("avg_response_time_ms", 0.0),
        )
