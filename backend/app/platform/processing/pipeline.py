"""
Generic document processing pipeline with tier-based routing and 3-tier fallback.

REUSABLE ACROSS ALL DOMAINS:
- Document uploads
- Invoice extraction (bookkeeper)
- Any file processing

KEY PRINCIPLE: Tesseract ALWAYS first for images (all tiers), paid OCR only as fallback.
"""

from typing import Protocol, List, Optional, Any, Dict
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

from app.platform.logging import get_logger
from app.identity.billing.quotas.limits import TIER_QUOTAS, SubscriptionTier

logger = get_logger(__name__)


# === PROTOCOLS (Type-Safe Interfaces) ===

class ProcessingEngine(Protocol):
    """
    Protocol for any extraction engine (PDF, Image, OCR, Invoice, etc.).

    All engines must implement this interface for type safety.
    """

    @property
    def name(self) -> str:
        """Engine name (e.g., 'pymupdf', 'tesseract', 'llamaparse')."""
        ...

    @property
    def cost_per_page(self) -> float:
        """Cost per page in USD (0.0 for free engines)."""
        ...

    @property
    def requires_tier(self) -> Optional[SubscriptionTier]:
        """Minimum tier required (None = available for all)."""
        ...

    async def extract(self, file_path: Path, **kwargs) -> Any:
        """
        Extract content from file.

        Returns domain-specific result (ExtractedContent, InvoiceData, etc.)
        """
        ...


class QualityChecker(Protocol):
    """
    Protocol for validating extraction quality.

    Different domains can have different quality criteria.
    """

    def is_good(self, result: Any, expected_features: Dict[str, Any]) -> bool:
        """
        Check if extraction result meets quality standards.

        Args:
            result: Domain-specific extraction result
            expected_features: Expected features dict (e.g., {"has_tables": True})

        Returns:
            True if quality is acceptable, False to trigger fallback
        """
        ...


# === DATA CLASSES ===

@dataclass
class ProcessingCharacteristics:
    """
    Generic document characteristics for routing decisions.

    Works for any file type - PDFs, images, invoices, office docs, etc.
    """
    file_type: str  # "pdf", "image", "invoice", "office", "text"
    page_count: int
    expected_features: Dict[str, Any]  # e.g., {"has_tables": True, "requires_ocr": False}
    complexity_score: float  # 0-1 (simple to complex)


@dataclass
class RoutingDecision:
    """
    Which engines to try in order (3-tier fallback).

    Primary → Secondary → Tertiary (last resort)
    """
    primary: ProcessingEngine
    secondary: ProcessingEngine
    tertiary: ProcessingEngine
    reasoning: str  # Human-readable explanation
    estimated_cost: float  # In USD


# === TIER CONFIGURATION ===

class TierConfig:
    """
    Centralized tier configuration reader.

    ALL tier limits come from limits.py - NO HARDCODING!
    """

    def __init__(self, tier: SubscriptionTier):
        self.tier = tier
        self.quotas = TIER_QUOTAS[tier]

    def can_use_llamaparse(self) -> bool:
        """Check if tier allows LlamaParse."""
        return self.quotas.get("enable_llamaparse", False)

    def can_use_advanced_ocr(self) -> bool:
        """Check if tier allows advanced OCR (LlamaParse OCR as fallback)."""
        return self.quotas.get("enable_advanced_ocr", False)

    def can_use_vision_ocr(self) -> bool:
        """Check if tier allows Vision OCR (GPT-4o scanned PDF extraction)."""
        return self.quotas.get("enable_vision_ocr", False)

    def can_use_premium_office(self) -> bool:
        """Check if tier allows premium Office extraction."""
        return self.quotas.get("enable_premium_office", False)

    def get_llamaparse_monthly_limit(self) -> int:
        """Get monthly page limit for LlamaParse."""
        return self.quotas.get("llamaparse_max_pages_per_month", 0)

    def get_processing_quality(self) -> str:
        """Get processing quality level: basic, standard, premium."""
        return self.quotas.get("processing_quality", "basic")


# === ENGINE REGISTRY ===

class EngineRegistry:
    """
    Registry of available engines with tier-based filtering.

    REUSABLE: Register any engines (PDF, OCR, Invoice, etc.)
    """

    def __init__(self, tier_config: TierConfig):
        self.tier_config = tier_config
        self._engines: Dict[str, ProcessingEngine] = {}

    def register(self, engine: ProcessingEngine) -> None:
        """Register an engine for use."""
        self._engines[engine.name] = engine

    def get_available_engines(self, file_type: str = "") -> List[ProcessingEngine]:
        """
        Get engines available for this tier and file type.

        Filters based on:
        - Tier requirements
        - Cost (free engines first)

        Args:
            file_type: Optional file type filter

        Returns:
            List of available engines, sorted by cost (free first)
        """
        available = []

        for engine in self._engines.values():
            # Check tier requirement
            if engine.requires_tier is not None:
                # Compare tier values (FREE=0, STARTER=1, PRO=2, BUSINESS=3)
                tier_order = {
                    SubscriptionTier.FREE: 0,
                    SubscriptionTier.STARTER: 1,
                    SubscriptionTier.PRO: 2,
                    SubscriptionTier.BUSINESS: 3,
                }
                current_level = tier_order.get(self.tier_config.tier, 0)
                required_level = tier_order.get(engine.requires_tier, 0)

                if current_level < required_level:
                    continue  # Tier too low for this engine

            # Check LlamaParse quota
            if "llamaparse" in engine.name.lower():
                if not self.tier_config.can_use_llamaparse():
                    continue
                # TODO: Track monthly usage against limit in production

            available.append(engine)

        # Sort: free engines first, then by cost
        available.sort(key=lambda e: (e.cost_per_page, e.name))
        return available


# === GENERIC ROUTING STRATEGY ===

class RouterStrategy:
    """
    Generic routing strategy for any file type.

    KEY PRINCIPLE: Images ALWAYS use free Tesseract first (all tiers).
    PDFs use tier-based routing (FREE=free only, STARTER=free first, PRO=paid first).

    REUSABLE: Works for PDFs, images, invoices, office docs, etc.
    """

    def __init__(self, tier_config: TierConfig, registry: EngineRegistry):
        self.tier_config = tier_config
        self.registry = registry

    def route(self, characteristics: ProcessingCharacteristics) -> RoutingDecision:
        """
        Route based on tier, file type, and document characteristics.

        Strategy:
        - IMAGES: Always Tesseract first (all tiers), LlamaParse OCR fallback
        - PDFs: Tier-based (FREE=free only, STARTER=free first, PRO=paid first)
        - INVOICES: Same as PDFs
        """
        available = self.registry.get_available_engines(characteristics.file_type)

        if not available:
            raise ValueError(f"No engines available for {characteristics.file_type}")

        # SPECIAL CASE: Images ALWAYS use free OCR first
        if characteristics.file_type in ["image", "scan"]:
            return self._route_images(available, characteristics)

        # OCR-required PDFs: route to OCR-capable engines first
        if characteristics.expected_features.get("requires_ocr", False):
            ocr_decision = self._route_ocr(available, characteristics)
            if ocr_decision is not None:
                return ocr_decision

        # All tiers: free engines first (DocLing), paid as fallback.
        # Tier gating in EngineRegistry already filters available engines.
        return self._route_by_cost(available, characteristics)

    def _route_images(
        self, available: List[ProcessingEngine], characteristics: ProcessingCharacteristics
    ) -> RoutingDecision:
        """
        Route images: ALWAYS Tesseract first (all tiers), LlamaParse OCR fallback.

        This saves money - even PRO/BUSINESS users get free OCR first!
        """
        free_engines = [e for e in available if e.cost_per_page == 0]
        paid_engines = [e for e in available if e.cost_per_page > 0]

        if not free_engines:
            raise ValueError("No free OCR engine available (Tesseract missing)")

        # Primary: Free OCR (Tesseract)
        primary = free_engines[0]

        # Secondary: Paid OCR (LlamaParse) if available and tier allows
        if paid_engines and self.tier_config.can_use_advanced_ocr():
            secondary = paid_engines[0]
        else:
            secondary = primary  # Retry Tesseract

        # Tertiary: Fallback to primary
        tertiary = primary

        reasoning = (
            f"Image OCR → {primary.name} (free) first, "
            f"{secondary.name} fallback (only if quality poor)"
        )

        return RoutingDecision(
            primary=primary,
            secondary=secondary,
            tertiary=tertiary,
            reasoning=reasoning,
            estimated_cost=0.0,  # Tesseract is free!
        )

    def _route_by_cost(
        self, available: List[ProcessingEngine], characteristics: ProcessingCharacteristics
    ) -> RoutingDecision:
        """All tiers: free engines first (DocLing), paid as fallback.

        EngineRegistry already filters engines by tier — FREE users only see
        free engines, STARTER+ users see paid engines too. This method just
        sorts cheapest-first so the best free engine is always primary.
        """
        available.sort(key=lambda e: (e.cost_per_page, e.name))

        primary = available[0]
        secondary = available[1] if len(available) > 1 else primary
        tertiary = available[-1]

        tier_name = self.tier_config.tier.value.upper()
        reasoning = (
            f"{tier_name} tier → {primary.name} (${primary.cost_per_page}/pg) first"
            + (f", {secondary.name} fallback" if secondary.name != primary.name else "")
        )

        return RoutingDecision(
            primary=primary,
            secondary=secondary,
            tertiary=tertiary,
            reasoning=reasoning,
            estimated_cost=0.0,
        )

    def _route_ocr(
        self, available: List[ProcessingEngine], characteristics: ProcessingCharacteristics
    ) -> Optional[RoutingDecision]:
        """Route scanned/OCR-required PDFs to OCR-capable engines.

        Filters engines to OCR-capable ones, sorted by cost (free first):
        DocLing ($0) → LlamaParse ($0.003) → VisionOCR ($0.01).

        Returns None if no OCR engines available (falls back to standard routing).
        """
        ocr_engines = [
            e for e in available
            if getattr(e, "supports_ocr", False)
        ]

        if not ocr_engines:
            logger.debug(
                "no_ocr_engines_available",
                message="Falling back to standard routing for OCR-required document",
            )
            return None

        # Sort by cost (free first)
        ocr_engines.sort(key=lambda e: (e.cost_per_page, e.name))

        primary = ocr_engines[0]
        secondary = ocr_engines[1] if len(ocr_engines) > 1 else primary
        tertiary = ocr_engines[2] if len(ocr_engines) > 2 else (
            ocr_engines[1] if len(ocr_engines) > 1 else primary
        )

        reasoning = (
            f"OCR required → {primary.name} (${primary.cost_per_page}/pg) first"
            + (f", {secondary.name} fallback" if secondary.name != primary.name else "")
        )

        return RoutingDecision(
            primary=primary,
            secondary=secondary,
            tertiary=tertiary,
            reasoning=reasoning,
            estimated_cost=characteristics.page_count * primary.cost_per_page,
        )



# === GENERIC PROCESSING PIPELINE ===

class ProcessingPipeline:
    """
    Generic 3-tier fallback pipeline.

    REUSABLE ACROSS ALL DOMAINS:
    - Documents: PDFProcessor → pdfplumber → PyMuPDF
    - Images: Tesseract → LlamaParse OCR (only if Tesseract fails)
    - Invoices: QuickExtract → LlamaParse → Manual
    - Office: python-docx → LlamaParse

    ✅ Type-safe with protocols
    ✅ No code duplication
    ✅ Fully configurable via limits.py
    ✅ Tesseract ALWAYS first for images
    """

    def __init__(
        self,
        tier_config: TierConfig,
        registry: EngineRegistry,
        router: RouterStrategy,
        quality_checker: QualityChecker,
    ):
        self.tier_config = tier_config
        self.registry = registry
        self.router = router
        self.quality_checker = quality_checker

    async def process(
        self,
        file_path: Path,
        characteristics: ProcessingCharacteristics,
        **kwargs,
    ) -> Any:
        """
        Process file with intelligent routing and 3-tier fallback.

        Args:
            file_path: Path to file
            characteristics: Document characteristics for routing
            **kwargs: Additional arguments passed to engines

        Returns:
            Domain-specific result (ExtractedContent, InvoiceData, etc.)

        Raises:
            Exception: If all three engines fail
        """
        # Step 1: Get routing decision
        decision = self.router.route(characteristics)

        logger.info(
            "processing_routed",
            file_type=characteristics.file_type,
            tier=self.tier_config.tier.value,
            primary=decision.primary.name,
            secondary=decision.secondary.name,
            tertiary=decision.tertiary.name,
            reasoning=decision.reasoning,
            estimated_cost=decision.estimated_cost,
        )

        # Step 2: Try primary engine
        try:
            result = await decision.primary.extract(file_path, **kwargs)

            if self.quality_checker.is_good(result, characteristics.expected_features):
                logger.info(
                    "processing_success",
                    engine=decision.primary.name,
                    tier="primary",
                    file_type=characteristics.file_type,
                )
                return result

            logger.warning(
                "processing_poor_quality",
                engine=decision.primary.name,
                falling_back_to=decision.secondary.name,
            )

        except Exception as e:
            logger.warning(
                "processing_failed",
                engine=decision.primary.name,
                error=str(e),
                error_type=type(e).__name__,
                falling_back_to=decision.secondary.name,
            )

        # Step 3: Try secondary engine
        try:
            result = await decision.secondary.extract(file_path, **kwargs)

            logger.info(
                "processing_success",
                engine=decision.secondary.name,
                tier="secondary",
                file_type=characteristics.file_type,
                message="Used fallback engine",
            )
            return result

        except Exception as e:
            logger.warning(
                "processing_failed",
                engine=decision.secondary.name,
                error=str(e),
                error_type=type(e).__name__,
                falling_back_to=decision.tertiary.name,
            )

        # Step 4: Tertiary fallback (last resort)
        result = await decision.tertiary.extract(file_path, **kwargs)

        logger.warning(
            "processing_success",
            engine=decision.tertiary.name,
            tier="tertiary",
            file_type=characteristics.file_type,
            message="Using last resort extraction, quality may be poor",
        )

        return result
