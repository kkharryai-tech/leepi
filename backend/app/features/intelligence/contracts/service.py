"""
Contract Analysis Service.

Uses LLM to analyze legal contracts and extract key information.
"""

import time
from typing import Optional, List, Any, Dict
from pydantic import BaseModel, Field

from app.platform.logging import get_logger
from app.platform.llm import ILLMProvider
from app.platform.llm.protocol import Message
from app.platform.observability import traced
from app.business.documents.repository import DocumentChunkRepository

logger = get_logger(__name__)


class ContractObligation(BaseModel):
    """A contractual obligation."""
    party: str
    obligation: str
    due_date: Optional[str] = None
    priority: str = "medium"  # high, medium, low


class ContractTerm(BaseModel):
    """A key contract term."""
    term_type: str  # duration, termination, payment, etc.
    description: str
    value: Optional[str] = None


class ContractRisk(BaseModel):
    """A potential risk in the contract."""
    risk_type: str
    description: str
    severity: str = "medium"  # high, medium, low
    recommendation: Optional[str] = None


class ClauseDeviation(BaseModel):
    """A deviation from standard clause library."""
    clause_category: str
    expected: str
    found: str
    similarity: float
    severity: str = "medium"  # high, medium, low
    guidance: Optional[str] = None


class ContractAnalysisRequest(BaseModel):
    """Request for contract analysis."""
    document_id: str
    include_deviation_check: bool = True


class ContractAnalysisResponse(BaseModel):
    """Response from contract analysis."""
    document_id: str
    contract_type: str
    parties: list[str] = Field(default_factory=list)
    effective_date: Optional[str] = None
    expiration_date: Optional[str] = None
    obligations: list[ContractObligation] = Field(default_factory=list)
    key_terms: list[ContractTerm] = Field(default_factory=list)
    risks: list[ContractRisk] = Field(default_factory=list)
    summary: str
    # New clause library fields
    deviations: list[ClauseDeviation] = Field(default_factory=list)
    compliance_score: Optional[float] = None
    result_id: Optional[str] = None  # Reference to persisted result


class ContractAnalysisService:
    """
    Service for analyzing legal contracts.
    
    Extracts:
    - Contract type and parties
    - Key dates (effective, expiration)
    - Obligations by party
    - Key terms (payment, termination, etc.)
    - Potential risks
    - Clause deviations and compliance score (with clause library)
    """

    ANALYSIS_PROMPT = """Analyze the following contract and extract key information.

Respond in the following JSON format:
{{
    "contract_type": "Service Agreement",
    "parties": ["Party A", "Party B"],
    "effective_date": "2024-01-01",
    "expiration_date": "2025-01-01",
    "obligations": [
        {{"party": "Party A", "obligation": "Deliver services monthly", "priority": "high"}}
    ],
    "key_terms": [
        {{"term_type": "payment", "description": "Net 30 payment terms", "value": "$50,000/month"}}
    ],
    "risks": [
        {{"risk_type": "liability", "description": "Unlimited liability clause", "severity": "high", "recommendation": "Negotiate cap"}}
    ],
    "summary": "One paragraph summary of the contract"
}}

Contract:
{content}

JSON Analysis:"""

    def __init__(
        self,
        llm_provider: ILLMProvider,
        chunk_repo: DocumentChunkRepository,
        clause_service: Optional[Any] = None,
        result_repo: Optional[Any] = None,
    ):
        self._llm = llm_provider
        self._chunk_repo = chunk_repo
        self._clause_service = clause_service
        self._result_repo = result_repo

    @traced("analyze_contract")
    async def analyze(
        self,
        request: ContractAnalysisRequest,
        org_id: str,
        user_id: Optional[str] = None,
    ) -> ContractAnalysisResponse:
        """
        Analyze a contract document.
        
        Args:
            request: Analysis request with document ID
            org_id: Organization ID
            user_id: User ID (for persisting results)
            
        Returns:
            ContractAnalysisResponse with extracted information
        """
        import json
        start_time = time.time()

        # Get document content efficiently in single query
        content = await self._chunk_repo.get_content_for_document(
            document_id=request.document_id,
            org_id=org_id,
            max_chunks=30,  # First 30 chunks for contract analysis
        )
        
        if not content:
            raise ValueError(f"Document {request.document_id} not found or has no content")

        # Truncate if too long
        max_chars = 40000
        if len(content) > max_chars:
            content = content[:max_chars] + "\n\n[Content truncated...]"

        # Generate analysis
        messages = [
            Message(role="user", content=self.ANALYSIS_PROMPT.format(content=content))
        ]
        
        response = await self._llm.generate(
            messages=messages,
            temperature=0.2,
            max_tokens=2000,
        )
        
        # Parse JSON response
        response_text = response.content.strip()
        
        # Extract JSON from response (handle markdown code blocks)
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]
        
        try:
            analysis = json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.warning(
                f"contract_analysis_parse_failed document_id={request.document_id} error={str(e)}"
            )
            # Return minimal response on parse failure
            return ContractAnalysisResponse(
                document_id=request.document_id,
                contract_type="Unknown",
                summary=f"Failed to parse analysis: {str(e)}",
            )

        # Build response
        obligations = [
            ContractObligation(**o) for o in analysis.get("obligations", [])
        ]
        key_terms = [
            ContractTerm(**t) for t in analysis.get("key_terms", [])
        ]
        risks = [
            ContractRisk(**r) for r in analysis.get("risks", [])
        ]

        # Deviation analysis (if service available and requested)
        deviations = []
        compliance_score = None
        
        if self._clause_service and request.include_deviation_check:
            try:
                # Build terms list from key terms for deviation analysis
                terms_for_check = [
                    {"text": t.description, "term_type": t.term_type}
                    for t in key_terms
                ]
                
                deviation_results, compliance_score = await self._clause_service.analyze_deviations(
                    extracted_terms=terms_for_check,
                    org_id=org_id,
                )
                
                deviations = [
                    ClauseDeviation(**d) for d in deviation_results
                ]
                
                logger.info(
                    f"deviation_analysis_complete document_id={request.document_id} "
                    f"deviation_count={len(deviations)} compliance_score={compliance_score}"
                )
            except Exception as e:
                logger.warning(
                    f"deviation_analysis_failed document_id={request.document_id} error={str(e)}"
                )

        # Calculate analysis time
        analysis_time_ms = int((time.time() - start_time) * 1000)

        # Persist result if repository available
        result_id = None
        if self._result_repo and user_id:
            try:
                result = self._result_repo.create(
                    org_id=org_id,
                    user_id=user_id,
                    document_id=request.document_id,
                    contract_type=analysis.get("contract_type") or "Unknown",
                    parties=analysis.get("parties", []),
                    effective_date=analysis.get("effective_date"),
                    expiration_date=analysis.get("expiration_date"),
                    obligations={"items": [o.model_dump() for o in obligations]},
                    key_terms={"items": [t.model_dump() for t in key_terms]},
                    risks={"items": [r.model_dump() for r in risks]},
                    deviations={"items": [d.model_dump() for d in deviations]} if deviations else None,
                    compliance_score=compliance_score,
                    summary=analysis.get("summary") or "No summary available",
                    analysis_time_ms=analysis_time_ms,
                )
                result_id = result.id
                
                logger.info(
                    f"contract_analysis_persisted result_id={result_id} document_id={request.document_id}"
                )
            except Exception as e:
                logger.warning(
                    f"contract_analysis_persist_failed document_id={request.document_id} error={str(e)}"
                )

        logger.info(
            f"contract_analyzed document_id={request.document_id} "
            f"contract_type={analysis.get('contract_type')} "
            f"parties_count={len(analysis.get('parties', []))} obligations_count={len(obligations)} "
            f"risks_count={len(risks)} deviations_count={len(deviations)} "
            f"compliance_score={compliance_score} analysis_time_ms={analysis_time_ms}"
        )

        return ContractAnalysisResponse(
            document_id=request.document_id,
            contract_type=analysis.get("contract_type") or "Unknown",
            parties=analysis.get("parties", []),
            effective_date=analysis.get("effective_date"),
            expiration_date=analysis.get("expiration_date"),
            obligations=obligations,
            key_terms=key_terms,
            risks=risks,
            summary=analysis.get("summary") or "No summary available",
            deviations=deviations,
            compliance_score=compliance_score,
            result_id=result_id,
        )

