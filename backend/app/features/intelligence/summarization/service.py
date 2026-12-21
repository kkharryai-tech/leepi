"""
Document Summarization Service.

Uses the RAG pipeline to generate document summaries.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field

from app.platform.logging import get_logger
from app.platform.llm import ILLMProvider
from app.platform.llm.protocol import Message
from app.platform.observability import traced
from app.business.documents.repository import DocumentChunkRepository

logger = get_logger(__name__)


class SummarizationRequest(BaseModel):
    """Request for document summarization."""
    document_id: str
    summary_type: Literal["brief", "detailed", "executive"] = "brief"


class SummarizationResponse(BaseModel):
    """Response from summarization."""
    document_id: str
    summary: str
    key_points: list[str] = Field(default_factory=list)
    summary_type: str
    word_count: int


class SummarizationService:
    """
    Service for generating document summaries.
    
    Uses LLM to create different types of summaries:
    - brief: 2-3 sentence overview
    - detailed: Comprehensive summary with key sections
    - executive: Business-focused summary with key insights
    """

    SUMMARY_PROMPTS = {
        "brief": """Summarize the following document in 2-3 concise sentences. 
Focus on the main topic and key takeaway.

Document:
{content}

Summary:""",
        "detailed": """Create a detailed summary of the following document.
Include:
1. Main topic and purpose
2. Key points and arguments
3. Important details and data
4. Conclusions or recommendations

Document:
{content}

Detailed Summary:""",
        "executive": """Create an executive summary of the following document suitable for business leaders.
Include:
1. Business context and relevance
2. Key findings or recommendations (bullet points)
3. Action items or next steps
4. Potential impact or risks

Document:
{content}

Executive Summary:""",
    }

    def __init__(
        self,
        llm_provider: ILLMProvider,
        chunk_repo: DocumentChunkRepository,
    ):
        self._llm = llm_provider
        self._chunk_repo = chunk_repo

    @traced("summarize_document")
    async def summarize(
        self,
        request: SummarizationRequest,
        org_id: str,
    ) -> SummarizationResponse:
        """
        Generate a summary of a document.
        
        Args:
            request: Summarization request with document ID and summary type
            org_id: Organization ID
            
        Returns:
            SummarizationResponse with summary and key points
        """
        # Get document content efficiently in single query
        content = await self._chunk_repo.get_content_for_document(
            document_id=request.document_id,
            org_id=org_id,
            max_chunks=20,  # First 20 chunks for summarization
        )
        
        if not content:
            raise ValueError(f"Document {request.document_id} not found or has no content")

        # Truncate if too long
        max_chars = 30000
        if len(content) > max_chars:
            content = content[:max_chars] + "\n\n[Content truncated...]"

        # Get prompt template
        prompt = self.SUMMARY_PROMPTS.get(request.summary_type, self.SUMMARY_PROMPTS["brief"])
        
        # Generate summary
        messages = [
            Message(role="user", content=prompt.format(content=content))
        ]
        
        response = await self._llm.generate(
            messages=messages,
            temperature=0.3,
            max_tokens=1000,
        )
        
        summary = response.content.strip()
        
        # Extract key points (simple extraction)
        key_points = []
        for line in summary.split("\n"):
            line = line.strip()
            if line.startswith(("-", "•", "*", "1.", "2.", "3.", "4.", "5.")):
                # Remove bullet/number prefix
                point = line.lstrip("-•* 0123456789.").strip()
                if point:
                    key_points.append(point)

        logger.info(
            f"document_summarized document_id={request.document_id} "
            f"summary_type={request.summary_type} summary_length={len(summary)} "
            f"key_points_count={len(key_points)}"
        )

        return SummarizationResponse(
            document_id=request.document_id,
            summary=summary,
            key_points=key_points,
            summary_type=request.summary_type,
            word_count=len(summary.split()),
        )
