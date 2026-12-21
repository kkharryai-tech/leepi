"""
Research service implementation.

Core orchestration layer for the Research Agent feature.
Coordinates RAG retrieval, web search, result fusion, and response generation.
"""

import time
import uuid
import random
from typing import Protocol, Optional, List, runtime_checkable
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.observability import traced
from app.platform.logging import get_logger
from app.platform.events import event_bus as default_event_bus, EventBus
from app.platform.llm import ILLMProvider, Message
from app.business.rag.pipeline import Retriever
from app.business.search import ISearchService

from app.features.research.models import (
    ResearchSession,
    ResearchMessage,
    WebSearchResult,
    ResearchReport,
    MessageRole,
)
from app.features.research.schemas import (
    CreateResearchSessionRequest,
    UpdateResearchSessionRequest,
    ResearchSessionResponse,
    ResearchSessionListResponse,
    ExecuteResearchQueryRequest,
    ResearchResponse,
    SourceAttribution,
    ResearchStatsResponse,
    ChartSpecRequest,
    ChartResponse,
    GenerateReportRequest,
    ReportResponse,
    SaveQAPairsResponse,
    AutoGenerateReportRequest,
)
from app.features.research.repository import (
    ResearchSessionRepository,
    ResearchMessageRepository,
    WebSearchResultRepository,
    ResearchReportRepository,
)
from app.platform.web_search.client import DuckDuckGoClient
from app.features.research.web_search.fusion import ResultFusionService
from app.features.research.reports.charts import ChartRenderer
from app.features.research.reports.generator import ReportGenerator
from app.features.research.persistence.vector_db import (
    ResearchPersistenceService,
    SaveResult,
)
from app.features.research.exceptions import (
    ResearchSessionNotFoundError,
    ResearchMessageNotFoundError,
    WebSearchError,
    ChartRenderError,
    ReportGenerationError,
)
from app.features.research.events import (
    ResearchSessionCreated,
    ResearchQueryExecuted,
    WebSearchExecuted,
    ResultsFused,
    ChartRequested,
    ChartGenerated,
    ReportGenerationStarted,
    ReportGenerationCompleted,
    QAPairsSaved,
)

logger = get_logger(__name__)


@runtime_checkable
class IResearchService(Protocol):
    """Protocol for research service implementations."""

    async def create_session(
        self,
        request: CreateResearchSessionRequest,
        org_id: str,
        user_id: str,
    ) -> ResearchSessionResponse:
        """Create a new research session."""
        ...

    async def get_session(
        self,
        session_id: str,
        org_id: str,
    ) -> Optional[ResearchSessionResponse]:
        """Get a research session by ID."""
        ...

    async def list_sessions(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> ResearchSessionListResponse:
        """List research sessions for a user."""
        ...

    async def update_session(
        self,
        session_id: str,
        request: UpdateResearchSessionRequest,
        org_id: str,
    ) -> ResearchSessionResponse:
        """Update a research session."""
        ...

    async def delete_session(
        self,
        session_id: str,
        org_id: str,
    ) -> bool:
        """Delete a research session (soft delete)."""
        ...

    async def execute_query(
        self,
        session_id: str,
        request: ExecuteResearchQueryRequest,
        org_id: str,
        user_id: str,
    ) -> ResearchResponse:
        """Execute a research query with RAG + optional web search."""
        ...

    async def get_stats(
        self,
        org_id: str,
        user_id: str,
    ) -> ResearchStatsResponse:
        """Get research statistics for a user."""
        ...

    async def request_chart(
        self,
        session_id: str,
        request: ChartSpecRequest,
        org_id: str,
        user_id: str,
    ) -> ChartResponse:
        """Request a chart for a research message."""
        ...

    async def generate_report(
        self,
        session_id: str,
        request: GenerateReportRequest,
        org_id: str,
        user_id: str,
    ) -> ReportResponse:
        """Generate a PDF report for a research session."""
        ...

    async def save_qa_pairs(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
    ) -> SaveQAPairsResponse:
        """Save Q&A pairs from session to vector DB."""
        ...

    async def auto_generate_report(
        self,
        request: AutoGenerateReportRequest,
        org_id: str,
        user_id: str,
    ) -> ReportResponse:
        """Auto-generate a report from selected documents."""
        ...


class ResearchService(IResearchService):
    """
    Main research service implementation.

    Orchestrates the complete research pipeline:
    1. Session management (create, update, list)
    2. RAG retrieval from documents
    3. Web search via DuckDuckGo (optional)
    4. Result fusion (RAG + Web)
    5. LLM synthesis with fused context
    6. Source attribution (clear "Web:" prefix)
    7. Message persistence and analytics
    """

    def __init__(
        self,
        db: AsyncSession,
        llm_provider: ILLMProvider,
        event_bus: Optional[EventBus] = None,
        rag_service=None,
    ):
        """
        Initialize the research service.

        Args:
            db: Database session
            llm_provider: LLM provider for response generation
            event_bus: Event bus for domain events
            rag_service: RAG service for document retrieval and citation extraction
        """
        self._db = db
        self._llm_provider = llm_provider
        self._event_bus = event_bus or default_event_bus

        # Initialize repositories
        self._session_repo = ResearchSessionRepository(db)
        self._message_repo = ResearchMessageRepository(db)
        self._web_result_repo = WebSearchResultRepository(db)
        self._report_repo = ResearchReportRepository(db)

        # Initialize pipeline components
        self._web_client = DuckDuckGoClient(timeout=10)

        # Initialize RAG service for proper citation extraction
        self._rag_service = rag_service

        # Initialize vector store for direct retrieval (fallback)
        from app.platform.vector import get_vector_store
        self._vector_store = get_vector_store()

        # Initialize report components
        self._chart_renderer = ChartRenderer()
        self._report_generator = ReportGenerator()

        # Initialize persistence components
        from app.platform.vector import get_vector_store
        self._persistence_service = ResearchPersistenceService(
            vector_store=get_vector_store(),
            llm_provider=llm_provider,
        )

    # =============================================================================
    # Session Management
    # =============================================================================

    async def create_session(
        self,
        request: CreateResearchSessionRequest,
        org_id: str,
        user_id: str,
    ) -> ResearchSessionResponse:
        """Create a new research session."""
        logger.info(
            "Creating research session",
            extra={
                "org_id": org_id,
                "user_id": user_id,
                "web_search_enabled": request.web_search_enabled,
            },
        )

        # Create session entity
        session = ResearchSession(
            id=str(uuid.uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            title=request.title,
            description=request.description,
            document_ids=request.document_ids,
            collection_ids=request.collection_ids,
            web_search_enabled=request.web_search_enabled,
            web_search_weight=request.web_search_weight,
        )

        session = await self._session_repo.create(session)
        await self._db.commit()

        # Publish event
        await self._event_bus.publish_async(
            ResearchSessionCreated(
                org_id=org_id,
                user_id=user_id,
                session_id=session.id,
                title=session.title,
                document_ids=session.document_ids,
                collection_ids=session.collection_ids,
                web_search_enabled=session.web_search_enabled,
            )
        )

        return ResearchSessionResponse.model_validate(session)

    async def get_session(
        self,
        session_id: str,
        org_id: str,
    ) -> Optional[ResearchSessionResponse]:
        """Get a research session by ID."""
        session = await self._session_repo.get_by_id(session_id, org_id)
        if not session:
            return None
        return ResearchSessionResponse.model_validate(session)

    async def list_sessions(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> ResearchSessionListResponse:
        """List research sessions for a user."""
        # Single DB pass — list_by_user returns (sessions, total) tuple.
        # Previously called count_by_user separately, wasting a round-trip.
        sessions, total = await self._session_repo.list_by_user(
            org_id=org_id,
            user_id=user_id,
            page=page,
            page_size=page_size,
            status=status,
        )

        return ResearchSessionListResponse(
            sessions=[ResearchSessionResponse.model_validate(s) for s in sessions],
            total=total,
            page=page,
            page_size=page_size,
        )

    async def update_session(
        self,
        session_id: str,
        request: UpdateResearchSessionRequest,
        org_id: str,
    ) -> ResearchSessionResponse:
        """Update a research session."""
        session = await self._session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ResearchSessionNotFoundError(f"Session {session_id} not found")

        # Update fields
        if request.title is not None:
            session.title = request.title
        if request.description is not None:
            session.description = request.description
        if request.status is not None:
            session.status = request.status
        if request.web_search_enabled is not None:
            session.web_search_enabled = request.web_search_enabled
        if request.web_search_weight is not None:
            session.web_search_weight = request.web_search_weight

        session = await self._session_repo.update(session)
        await self._db.commit()

        return ResearchSessionResponse.model_validate(session)

    async def delete_session(
        self,
        session_id: str,
        org_id: str,
    ) -> bool:
        """Delete a research session (soft delete)."""
        result = await self._session_repo.delete(session_id, org_id)
        if result:
            await self._db.commit()
        return result

    # =============================================================================
    # Query Execution
    # =============================================================================

    @traced("research_query")
    async def execute_query(
        self,
        session_id: str,
        request: ExecuteResearchQueryRequest,
        org_id: str,
        user_id: str,
    ) -> ResearchResponse:
        """
        Execute a research query with RAG + optional web search.

        Pipeline:
        1. Validate session exists
        2. Create user message
        3. Execute RAG retrieval (with session's document_ids)
        4. Execute web search (if enabled)
        5. Fuse RAG + web results
        6. Generate response via LLM with fused context
        7. Create assistant message with sources
        8. Update session stats
        9. Return response
        """
        start_time = time.perf_counter()

        logger.info(
            "Executing research query",
            extra={
                "session_id": session_id,
                "org_id": org_id,
                "query_length": len(request.query),
                "web_search_enabled": request.web_search_enabled,
            },
        )

        # 1. Validate session
        session = await self._session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ResearchSessionNotFoundError(f"Session {session_id} not found")

        # 2. Create user message
        user_message = ResearchMessage(
            id=str(uuid.uuid4()),
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.USER,
            query=request.query,
            tokens_used=0,
        )
        user_message = await self._message_repo.create(user_message)

        # 3. Execute RAG retrieval using proper RAG service (like Chat Agent)
        response_content = None
        sources = []
        confidence_score = None
        tokens_used = 0

        if self._rag_service:
            # Use RAG service for proper citation extraction and confidence scoring
            try:
                from app.business.rag.schemas import RAGQueryRequest

                rag_request = RAGQueryRequest(
                    query=request.query,
                    session_id=None,  # Research sessions don't link to chat_sessions table
                    document_ids=session.document_ids,
                    collection_ids=session.collection_ids,
                )

                rag_response = await self._rag_service.query(rag_request, org_id, user_id)

                # Extract response and properly formatted citations
                response_content = rag_response.response
                confidence_score = rag_response.confidence_score
                tokens_used = rag_response.tokens_used

                # Convert RAG citations to research sources format
                sources = [
                    {
                        "type": "document",
                        "title": c.document_title or "Untitled Document",
                        "snippet": c.text[:500] if c.text else None,
                        "document_id": c.document_id,
                        "page_number": c.page_number,
                        "relevance_score": c.relevance_score,
                    }
                    for c in rag_response.citations
                ]

                logger.info(
                    "RAG retrieval completed",
                    extra={
                        "session_id": session_id,
                        "sources_count": len(sources),
                        "confidence_score": confidence_score,
                    },
                )

            except Exception as e:
                logger.error(f"RAG retrieval failed: {str(e)}", exc_info=True)
                response_content = None
                sources = []
                confidence_score = None
        else:
            logger.warning("No RAG service available, using fallback direct retrieval")
            # Fallback to direct vector search if RAG service not available
            try:
                query_embeddings = await self._llm_provider.get_embeddings([request.query])
                query_embedding = query_embeddings[0]

                filter_dict = {"metadata.org_id": org_id}
                if session.document_ids:
                    filter_dict["metadata.document_id"] = session.document_ids

                search_results = await self._vector_store.search(
                    query_embedding=query_embedding,
                    top_k=5,
                    filter=filter_dict,
                    include_metadata=True,
                )

                for result in search_results:
                    sources.append({
                        "type": "document",
                        "document_id": result.metadata.get("document_id", "unknown"),
                        "chunk_id": result.id,
                        "content": result.content[:200],
                        "score": result.score,
                    })

                logger.info(f"Fallback vector search returned {len(search_results)} results")

            except Exception as e:
                logger.error(f"Fallback vector retrieval failed: {str(e)}", exc_info=True)
                sources = []

        # 4. Execute web search (if enabled)
        web_results = []
        if request.web_search_enabled and session.web_search_enabled:
            try:
                web_start = time.perf_counter()
                web_results = await self._web_client.search(
                    query=request.query,
                    max_results=3,
                )
                web_latency = int((time.perf_counter() - web_start) * 1000)

                # Add web results to sources
                if web_results:
                    for result in web_results:
                        sources.append({
                            "type": "web",
                            "title": result.title,
                            "url": result.url,
                            "snippet": result.snippet,
                            "score": 1.0,
                        })

                    # If we have a RAG response, append web results to it
                    if response_content:
                        web_summary = "\n\n**Additional Web Sources:**\n"
                        for idx, r in enumerate(web_results, 1):
                            web_summary += f"- [{r.title}]({r.url})\n"
                        response_content += web_summary

                # Publish web search event
                await self._event_bus.publish_async(
                    WebSearchExecuted(
                        org_id=org_id,
                        user_id=user_id,
                        query=request.query,
                        results_count=len(web_results),
                        latency_ms=web_latency,
                        cached=False,
                    )
                )

            except Exception as e:
                logger.error(f"Web search failed: {str(e)}", exc_info=True)
                # Continue without web results

        # 5. Generate LLM response if RAG didn't provide one
        if not response_content:
            logger.warning("No RAG response, generating fallback response")
            # Build context from sources manually
            context_parts = [s.get("text", s.get("content", "")) for s in sources if s.get("type") == "document"]
            context = "\n\n".join(context_parts)

            prompt = self._build_research_prompt(request.query, context)
            llm_response = await self._llm_provider.generate([Message.user(prompt)])
            response_content = llm_response.content
            if not tokens_used:
                tokens_used = llm_response.total_tokens

        # 6. Create assistant message
        assistant_message = ResearchMessage(
            id=str(uuid.uuid4()),
            org_id=org_id,
            session_id=session_id,
            role=MessageRole.ASSISTANT,
            response=response_content or "No response generated",
            sources=sources,
            web_results=[{
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
            } for r in web_results] if web_results else [],
            tokens_used=tokens_used,
            latency_ms=int((time.perf_counter() - start_time) * 1000),
        )
        assistant_message = await self._message_repo.create(assistant_message)

        # 7. Update session stats
        session.message_count += 2  # User + assistant
        session.total_tokens_used += tokens_used
        await self._session_repo.update(session)
        await self._db.commit()

        # 8. Publish query event
        await self._event_bus.publish_async(
            ResearchQueryExecuted(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                query=request.query,
                sources_used=len(sources),
                rag_sources=len(sources) - len(web_results),
                web_sources=len(web_results),
                tokens_used=tokens_used,
                latency_ms=assistant_message.latency_ms or 0,
            )
        )

        # 9. Build response
        return ResearchResponse(
            message_id=assistant_message.id,
            query=request.query,
            response=response_content or "No response generated",
            sources=[SourceAttribution(**s) for s in sources],
            confidence_score=confidence_score,
            tokens_used=tokens_used,
            latency_ms=assistant_message.latency_ms or 0,
            has_web_results=len(web_results) > 0,
            web_results_count=len(web_results),
        )

    def _build_research_prompt(self, query: str, context: str) -> str:
        """Build prompt for LLM with query and fused context."""
        return f"""You are a helpful research assistant. Answer the user's question based on the provided context.

Context:
{context}

User Question: {query}

Instructions:
- Provide a clear, comprehensive answer based on the context
- Cite sources by referencing [1], [2], etc. from the context
- For web sources, prefix with "Web:" in your response
- If the context doesn't contain enough information, acknowledge this
- Be concise but thorough

Answer:"""

    # =============================================================================
    # Statistics
    # =============================================================================

    async def get_stats(
        self,
        org_id: str,
        user_id: str,
    ) -> ResearchStatsResponse:
        """Get research statistics for a user."""
        stats = await self._session_repo.get_stats(org_id, user_id)

        # Calculate derived metrics
        web_searches = stats.get("web_searches_count", 0)  # TODO: Track separately
        avg_tokens = (
            stats["total_tokens_used"] / stats["total_messages"]
            if stats["total_messages"] > 0
            else 0
        )

        return ResearchStatsResponse(
            total_sessions=stats["total_sessions"],
            active_sessions=stats["active_sessions"],
            completed_sessions=stats["completed_sessions"],
            total_messages=stats["total_messages"],
            total_queries=stats["total_messages"] // 2,  # Approx user queries
            total_tokens_used=stats["total_tokens_used"],
            web_searches_count=web_searches,
            reports_generated=stats["reports_generated"],
            avg_messages_per_session=stats["avg_messages_per_session"],
            avg_tokens_per_query=avg_tokens,
        )

    # =============================================================================
    # Chart Request
    # =============================================================================

    async def request_chart(
        self,
        session_id: str,
        request: ChartSpecRequest,
        org_id: str,
        user_id: str,
    ) -> ChartResponse:
        """
        Request a chart for a research message.

        Args:
            session_id: Session ID
            request: Chart specification
            org_id: Organization ID
            user_id: User ID

        Returns:
            ChartResponse with chart metadata

        Raises:
            ResearchMessageNotFoundError: If message not found
            ChartRenderError: If chart rendering fails
        """
        start_time = time.perf_counter()

        logger.info(
            "Requesting chart",
            extra={
                "session_id": session_id,
                "message_id": request.message_id,
                "chart_type": request.chart_type,
            },
        )

        # Validate message exists
        message = await self._message_repo.get_by_id(request.message_id, org_id)
        if not message:
            raise ResearchMessageNotFoundError(
                f"Message {request.message_id} not found"
            )

        # Publish chart requested event
        await self._event_bus.publish_async(
            ChartRequested(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                message_id=request.message_id,
                chart_type=request.chart_type,
            )
        )

        # Render chart
        try:
            if request.chart_type == "bar":
                chart_path = self._chart_renderer.render_bar_chart(
                    data=request.data,
                    x_field=request.x_field or "x",
                    y_field=request.y_field or "y",
                    title=request.title,
                )
            elif request.chart_type == "line":
                chart_path = self._chart_renderer.render_line_chart(
                    data=request.data,
                    x_field=request.x_field or "x",
                    y_field=request.y_field or "y",
                    title=request.title,
                )
            elif request.chart_type == "pie":
                chart_path = self._chart_renderer.render_pie_chart(
                    data=request.data,
                    label_field=request.x_field or "label",
                    value_field=request.y_field or "value",
                    title=request.title,
                )
            elif request.chart_type == "scatter":
                chart_path = self._chart_renderer.render_scatter_chart(
                    data=request.data,
                    x_field=request.x_field or "x",
                    y_field=request.y_field or "y",
                    title=request.title,
                )
            else:
                raise ChartRenderError(f"Unsupported chart type: {request.chart_type}")

        except Exception as e:
            logger.error(f"Chart rendering failed: {str(e)}", exc_info=True)
            raise ChartRenderError(f"Failed to render chart: {str(e)}")

        # Update message with chart info
        message.chart_requested = True
        message.chart_spec = {
            "chart_type": request.chart_type,
            "title": request.title,
            "x_field": request.x_field,
            "y_field": request.y_field,
        }
        message.chart_image_path = str(chart_path)
        await self._message_repo.update(message)
        await self._db.commit()

        generation_time = int((time.perf_counter() - start_time) * 1000)

        # Publish chart generated event
        chart_id = str(uuid.uuid4())
        await self._event_bus.publish_async(
            ChartGenerated(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                chart_id=chart_id,
                chart_type=request.chart_type,
                file_path=str(chart_path),
                generation_time_ms=generation_time,
            )
        )

        return ChartResponse(
            chart_id=chart_id,
            message_id=request.message_id,
            chart_type=request.chart_type,
            chart_image_path=str(chart_path),
            file_size_bytes=chart_path.stat().st_size,
            generation_time_ms=generation_time,
        )

    # =============================================================================
    # Report Generation
    # =============================================================================

    async def generate_report(
        self,
        session_id: str,
        request: GenerateReportRequest,
        org_id: str,
        user_id: str,
    ) -> ReportResponse:
        """
        Generate a PDF report for a research session.

        Args:
            session_id: Session ID
            request: Report generation request
            org_id: Organization ID
            user_id: User ID

        Returns:
            ReportResponse with report metadata

        Raises:
            ResearchSessionNotFoundError: If session not found
            ReportGenerationError: If generation fails
        """
        start_time = time.perf_counter()

        logger.info(
            "Generating report",
            extra={
                "session_id": session_id,
                "include_charts": request.include_charts,
            },
        )

        # Validate session exists
        session = await self._session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ResearchSessionNotFoundError(f"Session {session_id} not found")

        # Publish report generation started event
        await self._event_bus.publish_async(
            ReportGenerationStarted(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                include_charts=request.include_charts,
            )
        )

        # Get all messages
        messages = await self._message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=1,
            page_size=1000,  # Get all messages
            order="asc",
        )

        # Generate PDF
        try:
            report_path = await self._report_generator.generate_pdf(
                session=session,
                messages=messages,
                include_charts=request.include_charts,
                summary_text=request.summary_prompt,
            )
        except Exception as e:
            logger.error(f"Report generation failed: {str(e)}", exc_info=True)
            raise ReportGenerationError(f"Failed to generate report: {str(e)}")

        # Count charts
        chart_count = sum(1 for m in messages if m.chart_image_path) if request.include_charts else 0

        # Create report record
        report = ResearchReport(
            id=str(uuid.uuid4()),
            org_id=org_id,
            session_id=session_id,
            title=request.title or session.title or "Research Report",
            format="pdf",
            total_messages=len(messages),
            total_charts=chart_count,
            file_path=str(report_path),
            file_size_bytes=report_path.stat().st_size,
            generation_time_ms=int((time.perf_counter() - start_time) * 1000),
        )

        report = await self._report_repo.create(report)

        # Update session
        session.report_requested = True
        session.report_generated_at = datetime.utcnow()
        session.report_file_path = str(report_path)
        await self._session_repo.update(session)
        await self._db.commit()

        # Publish report generation completed event
        await self._event_bus.publish_async(
            ReportGenerationCompleted(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                report_id=report.id,
                file_path=str(report_path),
                file_size_bytes=report.file_size_bytes or 0,
                generation_time_ms=report.generation_time_ms or 0,
                total_messages=report.total_messages,
                total_charts=report.total_charts,
            )
        )

        return ReportResponse.model_validate(report)

    # =============================================================================
    # Vector DB Persistence
    # =============================================================================

    async def save_qa_pairs(
        self,
        session_id: str,
        org_id: str,
        user_id: str,
    ) -> SaveQAPairsResponse:
        """
        Save Q&A pairs from research session to vector DB.

        Extracts user-assistant message pairs and stores them in Qdrant
        for future semantic search and retrieval.

        Args:
            session_id: Session ID
            org_id: Organization ID
            user_id: User ID

        Returns:
            SaveQAPairsResponse with saved pairs count

        Raises:
            ResearchSessionNotFoundError: If session not found
        """
        start_time = time.perf_counter()

        logger.info(
            "Saving Q&A pairs to vector DB",
            extra={
                "session_id": session_id,
                "org_id": org_id,
            },
        )

        # Validate session exists
        session = await self._session_repo.get_by_id(session_id, org_id)
        if not session:
            raise ResearchSessionNotFoundError(f"Session {session_id} not found")

        # Get all messages
        messages = await self._message_repo.list_by_session(
            session_id=session_id,
            org_id=org_id,
            page=1,
            page_size=1000,  # Get all messages
            order="asc",
        )

        # Save to vector DB
        result = await self._persistence_service.save_qa_pairs(
            session_id=session_id,
            messages=messages,
            org_id=org_id,
        )

        if not result.success:
            logger.error(
                f"Failed to save Q&A pairs: {result.error}",
                extra={"session_id": session_id},
            )
            raise Exception(f"Failed to save Q&A pairs: {result.error}")

        storage_time = int((time.perf_counter() - start_time) * 1000)

        # Publish event
        await self._event_bus.publish_async(
            QAPairsSaved(
                org_id=org_id,
                user_id=user_id,
                session_id=session_id,
                pairs_count=result.pairs_saved,
                vector_ids=result.vector_ids,
                embedding_model=self._llm_provider.model_name,
            )
        )

        # Build response with Q&A pairs
        from app.features.research.schemas import SavedQAPair

        qa_pairs = []
        # Re-extract pairs to build response (could optimize this)
        for i in range(len(messages) - 1):
            if messages[i].role == "user" and messages[i + 1].role == "assistant":
                if messages[i].query and messages[i + 1].response:
                    qa_pair = SavedQAPair(
                        query=messages[i].query,
                        response=messages[i + 1].response,
                        sources=[
                            SourceAttribution(**src)
                            for src in (messages[i + 1].sources or [])
                        ],
                        vector_id=f"{session_id}_{messages[i].id}_{messages[i + 1].id}",
                        embedding_model=self._llm_provider.model_name,
                    )
                    qa_pairs.append(qa_pair)

        # Calculate total tokens (approximate)
        total_tokens = sum(len(pair.query.split()) * 2 for pair in qa_pairs)  # Rough estimate

        return SaveQAPairsResponse(
            session_id=session_id,
            pairs_saved=result.pairs_saved,
            qa_pairs=qa_pairs,
            total_tokens_embedded=total_tokens,
            storage_time_ms=storage_time,
        )

    # =============================================================================
    # Auto-Generate Report
    # =============================================================================

    async def _generate_report_queries(
        self,
        document_titles: List[str],
        focus_areas: Optional[List[str]] = None,
        num_template: int = 2,
        num_llm: int = 3,
        include_closing: bool = True,
        custom_queries: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Generate a list of research queries for the auto-report.

        Combines template queries, LLM-generated queries, a closing query,
        and optional custom user queries.
        """
        queries: List[str] = []

        # 1. Template queries (pick num_template from pool)
        template_pool = [
            "Summarize the key points and main findings from these documents.",
            "What are the primary themes and topics covered across these documents?",
            "What notable data points, statistics, or metrics are presented?",
            "What methodology or approach is described in these documents?",
            "What are the limitations or gaps identified in these documents?",
        ]
        if num_template > 0:
            selected = random.sample(template_pool, min(num_template, len(template_pool)))
            queries.extend(selected)

        # 2. LLM-generated queries
        if num_llm > 0:
            titles_str = ", ".join(document_titles[:10])
            focus_str = ""
            if focus_areas:
                focus_str = f"\nFocus areas: {', '.join(focus_areas)}"

            prompt = f"""Given documents titled: {titles_str}{focus_str}

Generate exactly {num_llm} specific research questions that would extract the most valuable insights from these documents. Each question should target different aspects of the content.

Return ONLY the questions, one per line, no numbering or bullets."""

            try:
                llm_response = await self._llm_provider.generate(
                    [Message.user(prompt)]
                )
                generated = [
                    q.strip().lstrip("0123456789.-) ")
                    for q in llm_response.content.strip().split("\n")
                    if q.strip() and len(q.strip()) > 10
                ]
                queries.extend(generated[:num_llm])
            except Exception as e:
                logger.warning(f"LLM query generation failed, using fallback: {e}")
                fallback = [
                    "What are the most important conclusions in these documents?",
                    "What evidence or data supports the main arguments?",
                    "How do the different documents relate to each other?",
                ]
                queries.extend(fallback[:num_llm])

        # 3. Closing query
        if include_closing:
            queries.append(
                "What are the key conclusions and actionable recommendations based on all the information gathered?"
            )

        # 4. Custom user queries
        if custom_queries:
            queries.extend([q for q in custom_queries if q.strip()])

        return queries

    @traced("auto_report")
    async def auto_generate_report(
        self,
        request: AutoGenerateReportRequest,
        org_id: str,
        user_id: str,
    ) -> ReportResponse:
        """
        Auto-generate a report from selected documents.

        Pipeline:
        1. Fetch document titles
        2. Create a research session scoped to the documents
        3. Generate queries (_generate_report_queries)
        4. Execute each query through the RAG pipeline (reuse execute_query)
        5. Generate an executive summary via LLM
        6. Generate PDF report (reuse generate_report)
        7. Return ReportResponse
        """
        start_time = time.perf_counter()

        logger.info(
            "Auto-generating report",
            extra={
                "org_id": org_id,
                "user_id": user_id,
                "document_count": len(request.document_ids),
                "num_template": request.num_template_queries,
                "num_llm": request.num_llm_queries,
            },
        )

        # 1. Fetch document titles
        from app.business.documents.repository import DocumentRepository
        doc_repo = DocumentRepository(self._db)
        doc_titles = []
        for doc_id in request.document_ids:
            doc = await doc_repo.get_by_id(doc_id, org_id)
            if doc:
                doc_titles.append(doc.title or doc.filename or "Untitled")

        if not doc_titles:
            raise ReportGenerationError("No valid documents found for the provided IDs.")

        # 2. Create research session scoped to documents
        session_response = await self.create_session(
            CreateResearchSessionRequest(
                title=request.title or "Auto-Generated Report",
                document_ids=request.document_ids,
                web_search_enabled=request.web_search_enabled,
            ),
            org_id=org_id,
            user_id=user_id,
        )
        session_id = session_response.id

        # 3. Generate queries
        queries = await self._generate_report_queries(
            document_titles=doc_titles,
            focus_areas=request.focus_areas,
            num_template=request.num_template_queries,
            num_llm=request.num_llm_queries,
            include_closing=request.include_closing_query,
            custom_queries=request.custom_queries,
        )

        logger.info(
            "Generated report queries",
            extra={
                "session_id": session_id,
                "query_count": len(queries),
            },
        )

        # 4. Execute each query through RAG pipeline
        successful_queries = 0
        for query_text in queries:
            try:
                response = await self.execute_query(
                    session_id=session_id,
                    request=ExecuteResearchQueryRequest(
                        query=query_text,
                        web_search_enabled=request.web_search_enabled,
                    ),
                    org_id=org_id,
                    user_id=user_id,
                )
                # Count as successful if response has meaningful content
                if response.response and len(response.response) >= 50:
                    successful_queries += 1
            except Exception as e:
                logger.warning(
                    f"Auto-report query failed, continuing: {e}",
                    extra={"query": query_text[:100], "session_id": session_id},
                )

        if successful_queries == 0:
            raise ReportGenerationError(
                "No relevant content found in the selected documents. "
                "Try selecting different documents or adjusting focus areas."
            )

        # 5. Generate executive summary via LLM
        summary_text = None
        try:
            # Reload messages to get all responses
            all_messages = await self._message_repo.list_by_session(
                session_id=session_id,
                org_id=org_id,
                page=1,
                page_size=1000,
                order="asc",
            )

            # Build summary context from assistant responses
            response_texts = []
            for msg in all_messages:
                if msg.role == MessageRole.ASSISTANT and msg.response:
                    response_texts.append(msg.response)

            if response_texts:
                combined = "\n\n---\n\n".join(response_texts)
                summary_prompt = f"""Based on the following research findings, write a concise executive summary (3-5 paragraphs) that highlights the most important insights, key findings, and actionable recommendations.

Research Findings:
{combined[:8000]}

Executive Summary:"""

                summary_response = await self._llm_provider.generate(
                    [Message.user(summary_prompt)]
                )
                summary_text = summary_response.content
                # Truncate if LLM returns extremely long summary
                if summary_text and len(summary_text) > 4500:
                    summary_text = summary_text[:4500] + "..."

        except Exception as e:
            logger.warning(f"Executive summary generation failed: {e}")
            # Continue without summary — the report generator handles None

        # 6. Generate PDF report (reuse existing method)
        report_response = await self.generate_report(
            session_id=session_id,
            request=GenerateReportRequest(
                include_charts=request.include_charts,
                summary_prompt=summary_text,
                title=request.title or "Auto-Generated Report",
            ),
            org_id=org_id,
            user_id=user_id,
        )

        total_time = int((time.perf_counter() - start_time) * 1000)
        logger.info(
            "Auto-report generation completed",
            extra={
                "session_id": session_id,
                "report_id": report_response.id,
                "queries_executed": len(queries),
                "successful_queries": successful_queries,
                "total_time_ms": total_time,
            },
        )

        return report_response
