"""
Enrichment-based document classifier.

Uses NER entity metadata from document_chunks.metadata_json to classify
documents without any LLM call or model inference. Aggregates entity counts,
boolean flags, and data patterns across all chunks, then scores against a
weighted matrix mapping entity types to document categories.

Standalone and stateless — receives pre-aggregated metadata, no DB access.
Designed to slot into the classification chain between DB cache and FastFit:

    DB cache → **Enrichment** → FastFit → Keyword → LLM

Typical usage:
    chunks_meta = [chunk.metadata_json for chunk in chunks]
    aggregated = EnrichmentClassifier.aggregate_chunk_metadata(chunks_meta)
    result = EnrichmentClassifier().classify(aggregated)
    if result:
        print(f"{result.category} (confidence={result.confidence:.2f})")
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.features.intelligence.models import DocumentCategory
from app.platform.logging import get_logger

logger = get_logger(__name__)

# Maximum entity count per type to prevent a single dominant type from skewing scores.
# A document with 50 "money" entities shouldn't score 50× more than one with 5.
_ENTITY_COUNT_CAP = 10

# Threshold for the derived signal "meta_numerical_density_high".
_NUMERICAL_DENSITY_HIGH_THRESHOLD = 0.1


@dataclass
class EnrichmentClassificationResult:
    """Result of enrichment-based classification.

    Attributes:
        category: Best-matching DocumentCategory.
        confidence: Normalized score (top_score / sum_of_all_scores).
        reasoning: Human-readable explanation of why this category was chosen.
        scores: Full score breakdown by category (for debugging/logging).
    """

    category: str
    confidence: float
    reasoning: str
    scores: Dict[str, float] = field(default_factory=dict)


class EnrichmentClassifier:
    """Classifies documents using aggregated chunk enrichment metadata.

    Scores each DocumentCategory against a weighted matrix of entity signals.
    Categories not in the matrix (e.g., LETTER, EMAIL) cannot be detected by
    enrichment alone and will fall through to the next tier (FastFit/keyword/LLM).

    The scoring matrix maps (signal_key, weight) pairs to each category.
    Signal types:
        - Entity list signals (e.g. "entities_disease"): weight × min(count, cap)
        - Boolean signals (e.g. "has_money"): weight × 1.0 if True
        - Derived signals (e.g. "meta_numerical_density_high"): computed from aggregated data

    Attributes:
        _scoring_matrix: Category → list of (signal_key, weight) tuples.
        _min_confidence: Below this threshold, return None (not confident enough).
        _min_entity_count: Minimum total entities to attempt classification.
    """

    # Default scoring matrix — tuned for en_leepi_ner (200 entity types, 18 domains)
    DEFAULT_SCORING_MATRIX: Dict[str, List[tuple]] = {
        DocumentCategory.MEDICAL: [
            ("entities_disease", 5.0),
            ("entities_drug", 4.0),
            ("entities_gene", 3.0),
            ("entities_cell", 3.0),
            ("entities_anatomy", 3.0),
            ("entities_organism", 2.0),
            ("entities_amino_acid", 2.0),
            ("entities_cancer", 4.0),
            ("entities_pathological_formation", 3.0),
            ("entities_clinical_attribute", 2.0),
            ("entities_symptom", 4.0),
            ("entities_vaccine", 3.0),
            ("entities_drug_brand", 3.0),
            ("entities_lab_test", 3.0),
            ("entities_medical_procedure", 3.0),
        ],
        DocumentCategory.FINANCIAL: [
            ("entities_money", 4.0),
            ("has_money", 2.0),
            ("meta_has_statistics", 2.0),
            ("meta_has_percentages", 2.0),
            ("meta_numerical_density_high", 3.0),
            ("entities_percent", 1.5),
            ("entities_stock_ticker", 4.0),
            ("entities_financial_metric", 3.0),
            ("entities_stock_exchange", 2.0),
            # Expanded financial signals (Phase 2)
            ("entities_regulatory_body", 3.0),
            ("entities_compliance_term", 3.0),
            ("entities_financial_event", 3.0),
            ("entities_insurance_term", 3.0),
            ("entities_esg_metric", 2.5),
            ("entities_security_identifier", 4.0),
            ("entities_financial_instrument", 3.0),
            ("entities_credit_rating", 3.5),
            ("entities_financial_ratio", 2.5),
            ("entities_fiscal_period", 2.0),
        ],
        DocumentCategory.LEGAL: [
            ("entities_law", 5.0),
            ("entities_legal_term", 4.0),
            ("entities_court", 3.0),
            ("entities_organization", 1.5),
            ("has_dates", 1.0),
            ("has_organizations", 1.0),
            ("entities_case_name", 5.0),
            ("entities_statute", 4.0),
            ("entities_judge", 3.0),
            ("entities_legal_citation", 3.0),
            ("entities_provision", 2.0),
        ],
        DocumentCategory.CONTRACT: [
            ("entities_organization", 3.0),
            ("entities_money", 2.0),
            ("has_dates", 2.0),
            ("has_organizations", 2.0),
            ("has_money", 1.5),
            ("entities_person", 1.0),
        ],
        DocumentCategory.INVOICE: [
            ("entities_money", 4.0),
            ("has_money", 3.0),
            ("meta_numerical_density_high", 2.0),
            ("entities_organization", 1.0),
            ("entities_quantity", 1.5),
        ],
        DocumentCategory.RECEIPT: [
            ("entities_money", 3.0),
            ("has_money", 2.5),
            ("meta_numerical_density_high", 2.0),
            ("entities_quantity", 1.0),
        ],
        DocumentCategory.RESUME: [
            ("entities_person", 3.0),
            ("entities_skill", 4.0),
            ("entities_organization", 2.0),
            ("has_people", 2.0),
            ("entities_language", 2.0),
            ("entities_education", 3.0),
            ("entities_job_title", 4.0),
            ("entities_degree", 3.0),
            ("entities_university", 3.0),
        ],
        DocumentCategory.REPORT: [
            ("meta_has_statistics", 3.0),
            ("meta_has_percentages", 3.0),
            ("meta_has_trends", 3.0),
            ("meta_has_comparisons", 2.0),
            ("meta_numerical_density_high", 2.0),
        ],
        DocumentCategory.TECHNICAL: [
            ("entities_product", 3.0),
            ("meta_has_statistics", 2.0),
            ("entities_technology", 3.0),
            ("meta_numerical_density_high", 1.5),
            ("entities_programming_language", 4.0),
            ("entities_framework", 3.0),
            ("entities_algorithm", 3.0),
        ],
    }

    def __init__(
        self,
        scoring_matrix: Optional[Dict[str, List[tuple]]] = None,
        min_confidence: float = 0.35,
        min_entity_count: int = 3,
    ):
        """Initialize enrichment classifier.

        Args:
            scoring_matrix: Custom scoring matrix. Uses DEFAULT_SCORING_MATRIX if None.
            min_confidence: Minimum confidence to return a result. Below → None.
            min_entity_count: Minimum total entity count across chunks to attempt scoring.
        """
        self._scoring_matrix = scoring_matrix or self.DEFAULT_SCORING_MATRIX
        self._min_confidence = min_confidence
        self._min_entity_count = min_entity_count

    def classify(
        self, aggregated_metadata: Dict[str, Any]
    ) -> Optional[EnrichmentClassificationResult]:
        """Classify a document based on aggregated chunk metadata.

        Args:
            aggregated_metadata: Merged metadata dict from aggregate_chunk_metadata().

        Returns:
            EnrichmentClassificationResult if confident, None otherwise.
        """
        if not aggregated_metadata:
            return None

        # Check minimum entity count threshold
        total_entities = aggregated_metadata.get("entity_count", 0)
        if total_entities < self._min_entity_count:
            return None

        # Compute derived signals
        aggregated_metadata["meta_numerical_density_high"] = (
            aggregated_metadata.get("meta_numerical_density", 0.0) > _NUMERICAL_DENSITY_HIGH_THRESHOLD
        )

        # Score each category
        scores: Dict[str, float] = {}
        for category, signals in self._scoring_matrix.items():
            cat_key = category.value if hasattr(category, "value") else str(category)
            score = 0.0
            for signal_key, weight in signals:
                value = aggregated_metadata.get(signal_key)
                if value is None:
                    continue
                if isinstance(value, bool):
                    score += weight * (1.0 if value else 0.0)
                elif isinstance(value, (int, float)):
                    # Numeric signal — use directly (already capped for entity counts)
                    score += weight * float(value)
                elif isinstance(value, list):
                    # Entity list — score by count, capped
                    count = min(len(value), _ENTITY_COUNT_CAP)
                    score += weight * count
            scores[cat_key] = score

        # Find the best category
        if not scores or all(s == 0 for s in scores.values()):
            return None

        best_category_key = max(scores, key=scores.get)
        best_score = scores[best_category_key]
        total_score = sum(scores.values())

        if total_score == 0:
            return None

        confidence = best_score / total_score

        if confidence < self._min_confidence:
            return None

        # Build reasoning string
        top_signals = []
        for signal_key, weight in self._scoring_matrix.get(best_category_key, []):
            value = aggregated_metadata.get(signal_key)
            if value and (isinstance(value, list) and len(value) > 0 or isinstance(value, bool) and value):
                if isinstance(value, list):
                    top_signals.append(f"{signal_key}={len(value)}")
                else:
                    top_signals.append(signal_key)

        reasoning = (
            f"Enrichment classification: {best_category_key} "
            f"(confidence={confidence:.2f}, signals: {', '.join(top_signals[:5])})"
        )

        return EnrichmentClassificationResult(
            category=best_category_key,
            confidence=confidence,
            reasoning=reasoning,
            scores=scores,
        )

    @staticmethod
    def aggregate_chunk_metadata(
        chunks_metadata: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Aggregate metadata_json from multiple chunks into a single dict.

        Entity lists: case-insensitive deduplication, values merged across chunks.
        Boolean flags: OR'd (True if any chunk has True).
        Numerical values (meta_numerical_density): averaged across chunks.
        Entity count: summed.

        Args:
            chunks_metadata: List of metadata_json dicts from DocumentChunks.

        Returns:
            Single aggregated metadata dict suitable for classify().
        """
        if not chunks_metadata:
            return {}

        aggregated: Dict[str, Any] = {}
        entity_sets: Dict[str, Dict[str, str]] = {}  # key → {lower: original}
        boolean_flags: Dict[str, bool] = {}
        numerical_sums: Dict[str, float] = {}
        numerical_counts: Dict[str, int] = {}
        total_entity_count = 0

        for meta in chunks_metadata:
            if not meta:
                continue

            for key, value in meta.items():
                if key == "entity_count":
                    total_entity_count += int(value) if isinstance(value, (int, float)) else 0
                elif key.startswith("entities_") and isinstance(value, list):
                    # Entity list — deduplicate case-insensitively
                    if key not in entity_sets:
                        entity_sets[key] = {}
                    for item in value:
                        item_str = str(item)
                        lower = item_str.lower()
                        if lower not in entity_sets[key]:
                            entity_sets[key][lower] = item_str
                elif isinstance(value, bool):
                    # Boolean — OR across chunks
                    boolean_flags[key] = boolean_flags.get(key, False) or value
                elif key == "meta_numerical_density" and isinstance(value, (int, float)):
                    numerical_sums[key] = numerical_sums.get(key, 0.0) + float(value)
                    numerical_counts[key] = numerical_counts.get(key, 0) + 1
                elif key == "meta_keywords" and isinstance(value, list):
                    # Deduplicate keywords
                    if "meta_keywords" not in entity_sets:
                        entity_sets["meta_keywords"] = {}
                    for kw in value:
                        kw_str = str(kw)
                        lower = kw_str.lower()
                        if lower not in entity_sets["meta_keywords"]:
                            entity_sets["meta_keywords"][lower] = kw_str

        # Build aggregated dict
        aggregated["entity_count"] = total_entity_count

        for key, deduped in entity_sets.items():
            aggregated[key] = list(deduped.values())

        for key, flag in boolean_flags.items():
            aggregated[key] = flag

        for key, total in numerical_sums.items():
            count = numerical_counts.get(key, 1)
            aggregated[key] = total / count if count > 0 else 0.0

        return aggregated
