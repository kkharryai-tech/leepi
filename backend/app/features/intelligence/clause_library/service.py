"""
Clause Library service for managing clause templates and deviation detection.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from app.platform.logging import get_logger
from app.features.intelligence.repository import (
    IClauseTemplateRepository,
    IContractAnalysisResultRepository,
)
from app.features.intelligence.models import ClauseIndustry

logger = get_logger(__name__)

# Path to industry template files
TEMPLATES_DIR = Path(__file__).parent / "templates"


class ClauseLibraryService:
    """Service for managing clause library and analyzing deviations."""

    def __init__(
        self,
        clause_repo: IClauseTemplateRepository,
        result_repo: IContractAnalysisResultRepository,
        vector_store: Optional[Any] = None,
        llm_provider: Optional[Any] = None,
    ):
        self._clause_repo = clause_repo
        self._result_repo = result_repo
        self._vector_store = vector_store
        self._llm = llm_provider

    async def seed_industry_templates(
        self,
        org_id: Optional[str],  # None for global system templates
        user_id: Optional[str],
        industry: str,
    ) -> int:
        """
        Seed pre-built templates for an industry.
        
        Args:
            org_id: Organization ID (None for global system templates)
            user_id: User ID (optional for system templates)
            industry: Industry name (saas, real_estate, employment, consulting, universal)
            
        Returns:
            Number of templates seeded
        """
        # Load templates from JSON file
        template_path = TEMPLATES_DIR / f"{industry}.json"
        if not template_path.exists():
            logger.warning(
                "industry_templates_not_found",
                industry=industry,
                path=str(template_path),
            )
            return 0

        with open(template_path, "r") as f:
            data = json.load(f)
            templates = data.get("templates", [])

        if not templates:
            return 0

        # Add industry field to each template
        for template in templates:
            template["industry"] = industry
            template["is_system_template"] = True

        # Create batch in database - org_id=None for global templates
        clauses = await self._clause_repo.create_batch(None, user_id, templates)

        # If vector store available, create embeddings (global)
        if self._vector_store and self._llm:
            await self._create_clause_embeddings(clauses, None)

        logger.info(
            "industry_templates_seeded",
            industry=industry,
            count=len(clauses),
            global_template=True,
        )

        return len(clauses)

    async def seed_all_industries(
        self,
        org_id: Optional[str] = None,  # Not used - always creates global templates
        user_id: Optional[str] = None,
    ) -> Dict[str, int]:
        """Seed global templates for all industries."""
        results = {}
        for industry in ClauseIndustry:
            count = await self.seed_industry_templates(None, user_id, industry.value)
            results[industry.value] = count
        return results

    async def _create_clause_embeddings(
        self,
        clauses: List[Any],
        org_id: str,
    ) -> None:
        """Create embeddings for clauses and store in vector DB."""
        if not self._llm or not self._vector_store:
            return

        for clause in clauses:
            try:
                # Generate embedding
                embeddings = await self._llm.get_embeddings([clause.standard_text])
                if not embeddings:
                    continue

                # Store in Qdrant with clause metadata
                await self._vector_store.upsert(
                    ids=[clause.id],
                    embeddings=embeddings,
                    contents=[clause.standard_text],
                    metadatas=[{
                        "org_id": org_id,
                        "clause_type": "standard_clause",
                        "clause_id": clause.id,
                        "category": clause.category,
                        "industry": clause.industry,
                        "risk_level": clause.risk_level_if_deviated,
                    }]
                )

                # Update clause with embedding reference
                await self._clause_repo.update_embedding_id(clause.id, org_id, clause.id)

            except Exception as e:
                logger.warning(
                    "clause_embedding_failed",
                    clause_id=clause.id,
                    error=str(e),
                )

    async def analyze_deviations(
        self,
        extracted_terms: List[Dict[str, Any]],
        org_id: str,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Compare extracted terms against clause library.
        
        Args:
            extracted_terms: List of terms extracted from contract
            org_id: Organization ID
            
        Returns:
            Tuple of (deviations list, compliance score)
        """
        if not self._llm or not self._vector_store:
            # Return empty if no vector capabilities
            return [], 1.0

        deviations = []

        for term in extracted_terms:
            term_text = term.get("description") or term.get("text") or str(term)
            if not term_text or len(term_text) < 20:
                continue

            try:
                # Get embedding for extracted clause
                embeddings = await self._llm.get_embeddings([term_text])
                if not embeddings:
                    continue

                # Search clause library
                results = await self._vector_store.search(
                    query_embedding=embeddings[0],
                    top_k=3,
                    filter={
                        "org_id": org_id,
                        "clause_type": "standard_clause",
                    },
                )

                if not results:
                    continue

                best_match = results[0]
                similarity = getattr(best_match, "score", 0.0)

                # Skip if no good match
                if similarity < 0.5:
                    continue

                # Flag deviation if similarity is below threshold
                if similarity < 0.90:
                    metadata = getattr(best_match, "metadata", {})
                    deviations.append({
                        "clause_category": metadata.get("category", "unknown"),
                        "expected": getattr(best_match, "content", ""),
                        "found": term_text,
                        "similarity": round(similarity, 3),
                        "severity": metadata.get("risk_level", "medium"),
                        "guidance": term.get("guidance"),
                    })

            except Exception as e:
                logger.warning(
                    "deviation_analysis_error",
                    term=term_text[:50],
                    error=str(e),
                )

        # Calculate compliance score
        compliance_score = self._calculate_compliance_score(deviations)

        return deviations, compliance_score

    def _calculate_compliance_score(
        self,
        deviations: List[Dict[str, Any]],
    ) -> float:
        """
        Calculate compliance score based on deviations.
        
        Scoring:
        - Start at 1.0 (100% compliant)
        - High severity deviation: -0.15
        - Medium severity deviation: -0.08
        - Low severity deviation: -0.03
        - Minimum score: 0.0
        """
        if not deviations:
            return 1.0

        high_count = sum(1 for d in deviations if d.get("severity") == "high")
        medium_count = sum(1 for d in deviations if d.get("severity") == "medium")
        low_count = len(deviations) - high_count - medium_count

        penalty = (high_count * 0.15) + (medium_count * 0.08) + (low_count * 0.03)
        score = max(0.0, 1.0 - penalty)

        return round(score, 2)

    async def get_all_clauses(self, org_id: str) -> List[Any]:
        """Get all clauses for an organization."""
        return await self._clause_repo.get_all(org_id)

    async def get_clauses_by_category(self, org_id: str, category: str) -> List[Any]:
        """Get clauses by category."""
        return await self._clause_repo.get_by_category(org_id, category)

    async def get_clauses_by_industry(self, org_id: str, industry: str) -> List[Any]:
        """Get clauses by industry."""
        return await self._clause_repo.get_by_industry(org_id, industry)

    async def delete_clause(self, clause_id: str, org_id: str) -> bool:
        """Delete a clause."""
        return await self._clause_repo.delete(clause_id, org_id)

    async def get_analysis_history(
        self,
        org_id: str,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[Any], int]:
        """Get contract analysis history for org."""
        return await self._result_repo.list_for_org(org_id, page, page_size)

    async def get_analysis_by_id(self, result_id: str, org_id: str) -> Optional[Any]:
        """Get a specific analysis result."""
        return await self._result_repo.get_by_id(result_id, org_id)
