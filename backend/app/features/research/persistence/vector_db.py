"""
Vector DB persistence service for research Q&A pairs.

Saves research questions and answers to Qdrant for future retrieval and analysis.
"""

import logging
from typing import List, Optional, Protocol, runtime_checkable
from dataclasses import dataclass
from datetime import datetime

from app.platform.vector import IVectorStore
from app.platform.llm import ILLMProvider
from app.features.research.models import ResearchSession, ResearchMessage


logger = logging.getLogger(__name__)


@dataclass
class SavedQAPair:
    """Represents a saved Q&A pair in vector DB."""

    vector_id: str
    question: str
    answer: str
    session_id: str
    org_id: str
    sources_count: int
    rag_sources: int
    web_sources: int


@dataclass
class SaveResult:
    """Result of saving Q&A pairs to vector DB."""

    session_id: str
    pairs_saved: int
    vector_ids: List[str]
    collection_name: str
    success: bool
    # FIX: Use Optional[str] instead of str | None for Python 3.9 compatibility.
    # The union syntax (X | Y) for type hints is only supported in Python 3.10+.
    error: Optional[str] = None


@runtime_checkable
class IResearchPersistenceService(Protocol):
    """Protocol for research persistence service."""

    async def save_qa_pairs(
        self,
        session_id: str,
        messages: List[ResearchMessage],
        org_id: str,
    ) -> SaveResult:
        """Save Q&A pairs from research session to vector DB."""
        ...


class ResearchPersistenceService(IResearchPersistenceService):
    """
    Saves research Q&A pairs to vector database.

    Pipeline:
    1. Extract Q&A pairs from messages (user question → assistant response)
    2. Generate embeddings for questions
    3. Store in Qdrant collection "research_qa"
    4. Include metadata: session_id, org_id, sources, timestamp
    """

    COLLECTION_NAME = "research_qa"

    def __init__(
        self,
        vector_store: IVectorStore,
        llm_provider: ILLMProvider,
    ):
        """
        Initialize persistence service.

        Args:
            vector_store: Vector database client
            llm_provider: LLM provider for embeddings
        """
        self._vector_store = vector_store
        self._llm_provider = llm_provider

    async def save_qa_pairs(
        self,
        session_id: str,
        messages: List[ResearchMessage],
        org_id: str,
    ) -> SaveResult:
        """
        Save Q&A pairs from research session to vector DB.

        Extracts user-assistant message pairs and stores them for future retrieval.

        Args:
            session_id: Research session ID
            messages: List of research messages
            org_id: Organization ID

        Returns:
            SaveResult with saved pairs count and vector IDs
        """
        logger.info(
            f"Saving Q&A pairs to vector DB for session {session_id}",
            extra={
                "session_id": session_id,
                "org_id": org_id,
                "total_messages": len(messages),
            },
        )

        try:
            # Extract Q&A pairs
            qa_pairs = self._extract_qa_pairs(messages)

            if not qa_pairs:
                logger.warning(f"No Q&A pairs found in session {session_id}")
                return SaveResult(
                    session_id=session_id,
                    pairs_saved=0,
                    vector_ids=[],
                    collection_name=self.COLLECTION_NAME,
                    success=True,
                )

            # Prepare data for vector DB
            vector_ids: List[str] = []
            texts: List[str] = []
            metadatas: List[dict] = []

            for user_msg, assistant_msg in qa_pairs:
                # Use question as the text to embed (for semantic search)
                texts.append(user_msg.query or "")

                # Build metadata
                metadata = {
                    "session_id": session_id,
                    "org_id": org_id,
                    "user_message_id": user_msg.id,
                    "assistant_message_id": assistant_msg.id,
                    "question": user_msg.query or "",
                    "answer": assistant_msg.response or "",
                    "sources": assistant_msg.sources or [],
                    "sources_count": len(assistant_msg.sources or []),
                    "rag_sources": len(
                        [s for s in (assistant_msg.sources or []) if s.get("type") == "document"]
                    ),
                    "web_sources": len(
                        [s for s in (assistant_msg.sources or []) if s.get("type") == "web"]
                    ),
                    "confidence_score": assistant_msg.confidence_score,
                    "tokens_used": assistant_msg.tokens_used,
                    "created_at": assistant_msg.created_at.isoformat() if assistant_msg.created_at else None,
                }

                metadatas.append(metadata)
                # Generate unique vector ID
                vector_id = f"{session_id}_{user_msg.id}_{assistant_msg.id}"
                vector_ids.append(vector_id)

            # Generate embeddings for questions
            logger.info(f"Generating embeddings for {len(texts)} questions")
            embeddings = await self._llm_provider.create_embeddings(texts)

            # Save to vector DB
            logger.info(f"Saving {len(embeddings)} Q&A pairs to {self.COLLECTION_NAME}")
            await self._vector_store.upsert(
                collection_name=self.COLLECTION_NAME,
                ids=vector_ids,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            logger.info(
                f"Successfully saved {len(vector_ids)} Q&A pairs",
                extra={
                    "session_id": session_id,
                    "pairs_saved": len(vector_ids),
                },
            )

            return SaveResult(
                session_id=session_id,
                pairs_saved=len(vector_ids),
                vector_ids=vector_ids,
                collection_name=self.COLLECTION_NAME,
                success=True,
            )

        except Exception as e:
            logger.error(
                f"Failed to save Q&A pairs: {str(e)}",
                exc_info=True,
                extra={"session_id": session_id},
            )
            return SaveResult(
                session_id=session_id,
                pairs_saved=0,
                vector_ids=[],
                collection_name=self.COLLECTION_NAME,
                success=False,
                error=str(e),
            )

    def _extract_qa_pairs(
        self, messages: List[ResearchMessage]
    ) -> List[tuple[ResearchMessage, ResearchMessage]]:
        """
        Extract Q&A pairs from messages.

        Pairs user questions with assistant responses.

        Args:
            messages: List of research messages

        Returns:
            List of (user_message, assistant_message) tuples
        """
        qa_pairs: List[tuple[ResearchMessage, ResearchMessage]] = []

        for i in range(len(messages) - 1):
            current_msg = messages[i]
            next_msg = messages[i + 1]

            # Check if we have a user → assistant pair
            if current_msg.role == "user" and next_msg.role == "assistant":
                # Ensure both have content
                if current_msg.query and next_msg.response:
                    qa_pairs.append((current_msg, next_msg))

        logger.info(
            f"Extracted {len(qa_pairs)} Q&A pairs from {len(messages)} messages"
        )

        return qa_pairs

    async def search_similar_qa(
        self,
        query: str,
        org_id: str,
        limit: int = 5,
        min_score: float = 0.7,
    ) -> List[SavedQAPair]:
        """
        Search for similar Q&A pairs using semantic search.

        Useful for finding related research across sessions.

        Args:
            query: Search query
            org_id: Organization ID (for filtering)
            limit: Maximum results to return
            min_score: Minimum similarity score (0-1)

        Returns:
            List of similar Q&A pairs
        """
        logger.info(
            f"Searching for similar Q&A pairs: {query}",
            extra={"org_id": org_id, "limit": limit},
        )

        try:
            # Generate query embedding
            query_embeddings = await self._llm_provider.create_embeddings([query])
            query_embedding = query_embeddings[0]

            # Search vector DB
            results = await self._vector_store.search(
                collection_name=self.COLLECTION_NAME,
                query_embedding=query_embedding,
                limit=limit,
                filters={"metadata.org_id": org_id},
            )

            # Convert to SavedQAPair objects
            qa_pairs: List[SavedQAPair] = []
            for result in results:
                # Filter by minimum score
                if result.score < min_score:
                    continue

                metadata = result.metadata
                qa_pair = SavedQAPair(
                    vector_id=result.id,
                    question=metadata.get("question", ""),
                    answer=metadata.get("answer", ""),
                    session_id=metadata.get("session_id", ""),
                    org_id=metadata.get("org_id", ""),
                    sources_count=metadata.get("sources_count", 0),
                    rag_sources=metadata.get("rag_sources", 0),
                    web_sources=metadata.get("web_sources", 0),
                )
                qa_pairs.append(qa_pair)

            logger.info(
                f"Found {len(qa_pairs)} similar Q&A pairs",
                extra={"query": query, "results": len(qa_pairs)},
            )

            return qa_pairs

        except Exception as e:
            logger.error(
                f"Failed to search similar Q&A pairs: {str(e)}",
                exc_info=True,
            )
            return []
