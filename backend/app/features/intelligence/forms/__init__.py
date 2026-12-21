"""
Form Extraction Service.

Standalone LLM-powered form extraction that works with direct LLM injection,
following the same pattern as SummarizationService and ContractAnalysisService.
"""

import json
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Dict

from app.platform.logging import get_logger
from app.platform.llm.protocol import Message

logger = get_logger(__name__)


@dataclass
class FormExtractionRequest:
    """Request for form extraction."""
    document_id: str
    template_id: Optional[str] = None


@dataclass
class ExtractedField:
    """Single extracted form field."""
    field_name: str
    field_value: str
    field_type: str
    confidence: float


@dataclass 
class FormExtractionResult:
    """Result of form extraction."""
    document_id: str
    fields: List[ExtractedField]
    extraction_time_ms: int

    def model_dump(self) -> Dict[str, Any]:
        """Convert to dict for JSON response."""
        return {
            "document_id": self.document_id,
            "fields": [
                {
                    "field_name": f.field_name,
                    "field_value": f.field_value,
                    "field_type": f.field_type,
                    "confidence": f.confidence,
                }
                for f in self.fields
            ],
            "extraction_time_ms": self.extraction_time_ms,
        }


FORM_EXTRACTION_PROMPT = """Extract key-value pairs from the document.
For each field: field_name, field_value, field_type (text, number, date, currency, email, phone, address, checkbox, other), confidence (0.0-1.0).

IMPORTANT: If the document does not appear to be a form or contains no clear key-value pairs, return an empty list immediately: {{"fields": []}}.

Respond ONLY with valid JSON:
{{
    "fields": [
        {{
            "field_name": "...",
            "field_value": "...",
            "field_type": "...",
            "confidence": 0.0
        }}
    ]
}}

Text:
{text}"""


class FormExtractionService:
    """Service for extracting form fields using LLM."""

    def __init__(self, llm_provider: Any, chunk_repo: Any):
        """
        Initialize the form extraction service.
        
        Args:
            llm_provider: LLM provider for generating extractions
            chunk_repo: Repository for fetching document chunks
        """
        self._llm = llm_provider
        self._chunk_repo = chunk_repo

    async def extract(
        self,
        request: FormExtractionRequest,
        org_id: str,
    ) -> FormExtractionResult:
        """
        Extract form fields from a document.
        
        Args:
            request: Extraction request with document_id
            org_id: Organization ID
            
        Returns:
            FormExtractionResult with extracted fields
            
        Raises:
            ValueError: If document not found or has no content
        """
        start_time = time.time()
        
        try:
            # Get document content (limit to 4000 chars for form extraction)
            content = await self._get_document_content(request.document_id, org_id, max_chars=4000)
            
            if not content:
                raise ValueError(f"Document {request.document_id} not found or has no content")

            # Build prompt and call LLM
            prompt = FORM_EXTRACTION_PROMPT.format(text=content)
            
            logger.info(
                f"form_extraction_started document_id={request.document_id} content_length={len(content)}"
            )

            messages = [Message(role="user", content=prompt)]
            llm_response = await self._llm.generate(
                messages=messages,
                temperature=0.3,
                max_tokens=2000,
            )
            response_text = llm_response.content
            
            logger.info(
                f"form_extraction_llm_response document_id={request.document_id} "
                f"response_length={len(response_text) if response_text else 0}"
            )

            # Parse the LLM response
            fields = self._parse_response(response_text)
            
            extraction_time_ms = int((time.time() - start_time) * 1000)
            
            logger.info(
                f"form_extraction_complete document_id={request.document_id} "
                f"field_count={len(fields)} extraction_time_ms={extraction_time_ms}"
            )

            return FormExtractionResult(
                document_id=request.document_id,
                fields=fields,
                extraction_time_ms=extraction_time_ms,
            )
        except ValueError:
            raise  # Re-raise ValueError for 404
        except Exception as e:
            logger.error(
                f"form_extraction_error document_id={request.document_id} error={str(e)} error_type={type(e).__name__}"
            )
            raise

    async def _get_document_content(
        self,
        document_id: str,
        org_id: str,
        max_chars: int = 4000,
    ) -> Optional[str]:
        """Get document content by joining chunks."""
        # Use repository method like SummarizationService
        content = await self._chunk_repo.get_content_for_document(
            document_id=document_id,
            org_id=org_id,
            max_chunks=10,  # First 10 chunks for form extraction
        )
        
        if not content:
            return None
        
        return content[:max_chars] if len(content) > max_chars else content

    def _parse_response(self, response: str) -> List[ExtractedField]:
        """Parse LLM response into extracted fields."""
        try:
            # Handle markdown code blocks
            json_str = response
            
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                if end > start:
                    json_str = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                if end > start:
                    json_str = response[start:end].strip()
            else:
                # Find JSON object
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = response[start:end]

            data = json.loads(json_str)
            fields_list = data.get("fields", [])

            valid_types = {"text", "number", "date", "currency", "email", "phone", "address", "checkbox", "other"}
            fields = []

            for item in fields_list:
                if not isinstance(item, dict):
                    continue

                field_name = str(item.get("field_name", "")).strip()
                field_value = str(item.get("field_value", "")).strip()
                field_type = str(item.get("field_type", "text")).lower()
                confidence = float(item.get("confidence", 0.5))

                if not field_name or not field_value:
                    continue

                # Validate field type
                if field_type not in valid_types:
                    field_type = "text"

                # Clamp confidence
                confidence = max(0.0, min(1.0, confidence))

                fields.append(ExtractedField(
                    field_name=field_name,
                    field_value=field_value,
                    field_type=field_type,
                    confidence=confidence,
                ))

            return fields

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"form_extraction_parse_failed error={str(e)}")
            return []
