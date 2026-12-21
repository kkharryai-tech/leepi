# Generic Document Processing Pipeline

## Overview

A **reusable**, **tier-based**, **Protocol-driven** document processing pipeline that works across ALL domains (documents, invoices, receipts, forms, etc.).

**Zero code duplication** — same pipeline for every file processing need!

## Key Features

✅ **Protocol-Based Design** — Type-safe interfaces for engines and quality checkers
✅ **Tier-Based Routing** — FREE, STARTER, PRO, BUSINESS with configurable limits
✅ **3-Tier Fallback** — Primary → Secondary → Tertiary for reliability
✅ **Cost Optimization** — Free engines first (Tesseract ALWAYS first for images)
✅ **Fully Configurable** — All limits in `limits.py` (single source of truth)
✅ **Domain Agnostic** — Works for documents, invoices, any file processing

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ProcessingPipeline                        │
│  (Generic 3-tier fallback — reusable everywhere)            │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input: File + Characteristics                              │
│     │                                                        │
│     ├──> RouterStrategy (tier-based decision)               │
│     │      ├─> For images: Tesseract ALWAYS first          │
│     │      ├─> For PDFs (FREE): Free engines only          │
│     │      ├─> For PDFs (STARTER): Free first, paid fallback│
│     │      └─> For PDFs (PRO/BUSINESS): Best quality first │
│     │                                                        │
│     ├──> Primary Engine (try first)                         │
│     │      ├─> Success? → QualityChecker                    │
│     │      └─> Fail? → Secondary Engine                     │
│     │                                                        │
│     ├──> Secondary Engine (fallback)                        │
│     │      ├─> Success? → Return                            │
│     │      └─> Fail? → Tertiary Engine                      │
│     │                                                        │
│     └──> Tertiary Engine (last resort)                      │
│            └─> Return (even if quality poor)                │
│                                                              │
│  Output: Domain-specific result (ExtractedContent, InvoiceData, etc.) │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. `TierConfig` — Reads from `limits.py`

**NO HARDCODING!** All tier limits configured in one place.

```python
from app.identity.billing.quotas.limits import TIER_QUOTAS
from app.identity.tenants.models import SubscriptionTier

tier_config = TierConfig(SubscriptionTier.PRO)

tier_config.can_use_llamaparse()  # True for PRO
tier_config.get_llamaparse_monthly_limit()  # 5000 pages/month
tier_config.get_processing_quality()  # "premium"
```

**Configuration in `limits.py`:**

| Tier | enable_llamaparse | llamaparse_pages/month | processing_quality | Cost |
|------|------------------|------------------------|-------------------|------|
| FREE | False | 0 | basic | $0 |
| STARTER | True | 500 | standard | Free first, paid fallback |
| PRO | True | 5000 | premium | Best quality (PDFs), free first for images |
| BUSINESS | True | 50000 | premium | Same as PRO, higher limits |

### 2. `ProcessingEngine` Protocol — Type-Safe Interface

```python
class ProcessingEngine(Protocol):
    """Any extraction engine must implement this interface."""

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
        """Extract content from file. Returns domain-specific result."""
        ...
```

**Example Engine Adapters:**

```python
class PyMuPDFEngine:
    name = "pymupdf"
    cost_per_page = 0.0
    requires_tier = None  # Available for all tiers

    def __init__(self):
        self.processor = PDFProcessor(use_docling=False)

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        return await self.processor.extract(file_path)

class LlamaParseEngine:
    name = "llamaparse"
    cost_per_page = 0.003
    requires_tier = SubscriptionTier.STARTER  # Minimum STARTER tier

    def __init__(self):
        self.processor = LlamaParseProcessor()

    async def extract(self, file_path: Path, **kwargs) -> ExtractedContent:
        use_ocr = kwargs.get("use_ocr", False)
        return await self.processor.extract(file_path, use_ocr=use_ocr)
```

### 3. `QualityChecker` Protocol — Domain-Specific Validation

```python
class QualityChecker(Protocol):
    """Validates extraction quality (domain-specific criteria)."""

    def is_good(self, result: Any, expected_features: Dict[str, Any]) -> bool:
        """
        Check if extraction meets quality standards.

        Returns:
            True if quality acceptable, False to trigger fallback
        """
        ...
```

**Example: Document Quality Checker**

```python
class DocumentQualityChecker:
    def is_good(self, result: ExtractedContent, expected_features: Dict[str, Any]) -> bool:
        # Check minimum text
        if len(result.text) < expected_features.get("min_chars", 100):
            return False

        # Check table extraction (if expected)
        if expected_features.get("has_tables", False):
            if not result.tables or len(result.tables) == 0:
                return False  # Tables expected but not found → FALLBACK

        return True
```

**Example: Invoice Quality Checker**

```python
class InvoiceQualityChecker:
    def is_good(self, result: ExtractedContent, expected_features: Dict[str, Any]) -> bool:
        text = result.text.lower()

        # Check for invoice indicators
        invoice_indicators = ["invoice", "bill", "total", "amount", "due"]
        found = sum(1 for ind in invoice_indicators if ind in text)

        if found < 2:
            return False

        # Check for monetary amounts
        if expected_features.get("has_amounts", True):
            has_currency = any(sym in text for sym in ["$", "usd", "eur"])
            if not has_currency:
                return False

        return True
```

### 4. `RouterStrategy` — Tier-Based Routing

**Special Image Routing** (COST OPTIMIZATION):

```python
def _route_images(available, characteristics):
    """
    Images: ALWAYS Tesseract first (all tiers), LlamaParse OCR fallback.

    This saves money - even PRO/BUSINESS users get free OCR first!
    """
    primary = tesseract_engine  # Free
    secondary = llamaparse_ocr if tier_allows else tesseract_engine
    tertiary = tesseract_engine

    return RoutingDecision(
        primary=primary,
        secondary=secondary,
        tertiary=tertiary,
        estimated_cost=0.0  # Tesseract is free!
    )
```

**PDF Routing (Tier-Based):**

| Tier | Strategy | Primary | Secondary | Tertiary |
|------|----------|---------|-----------|----------|
| FREE | Free only | PyMuPDF | pdfplumber | PyMuPDF |
| STARTER | Free first, paid fallback | pdfplumber | LlamaParse | PyMuPDF |
| PRO | Best quality first | LlamaParse | pdfplumber | PyMuPDF |
| BUSINESS | Best quality first | LlamaParse | pdfplumber | PyMuPDF |

### 5. `ProcessingPipeline` — 3-Tier Fallback

```python
async def process(
    file_path: Path,
    characteristics: ProcessingCharacteristics,
    **kwargs
) -> Any:
    """Process file with intelligent routing and 3-tier fallback."""

    # Step 1: Get routing decision
    decision = router.route(characteristics)

    # Step 2: Try primary engine
    try:
        result = await decision.primary.extract(file_path, **kwargs)
        if quality_checker.is_good(result, characteristics.expected_features):
            return result
    except Exception:
        pass  # Continue to secondary

    # Step 3: Try secondary engine
    try:
        result = await decision.secondary.extract(file_path, **kwargs)
        return result
    except Exception:
        pass  # Continue to tertiary

    # Step 4: Tertiary fallback (last resort)
    return await decision.tertiary.extract(file_path, **kwargs)
```

## Usage Examples

### Example 1: Document Processing

```python
from app.platform.processing.pipeline import (
    TierConfig, EngineRegistry, RouterStrategy,
    ProcessingPipeline, ProcessingCharacteristics
)
from app.identity.tenants.models import SubscriptionTier
from app.business.documents.processors.universal_processor import (
    PyMuPDFEngine, PDFPlumberEngine, LlamaParseEngine,
    TesseractEngine, DocumentQualityChecker
)

# Create tier config (reads from limits.py)
tier_config = TierConfig(SubscriptionTier.PRO)

# Register engines
registry = EngineRegistry(tier_config)
registry.register(PyMuPDFEngine())
registry.register(PDFPlumberEngine())
registry.register(TesseractEngine())
if tier_config.can_use_llamaparse():
    registry.register(LlamaParseEngine())

# Create pipeline
pipeline = ProcessingPipeline(
    tier_config=tier_config,
    registry=registry,
    router=RouterStrategy(tier_config, registry),
    quality_checker=DocumentQualityChecker(),
)

# Process document
characteristics = ProcessingCharacteristics(
    file_type="pdf",
    page_count=10,
    expected_features={"has_tables": True, "requires_ocr": False},
    complexity_score=0.7
)

result = await pipeline.process(file_path, characteristics)
```

### Example 2: Invoice Processing (Bookkeeper)

```python
from app.features.bookkeeper.processors import InvoiceProcessor
from app.identity.tenants.models import SubscriptionTier

# Create invoice processor (reuses same pipeline!)
processor = InvoiceProcessor(
    tier=SubscriptionTier.STARTER,
    org_id="org_123"
)

# Extract invoice data
invoice_data = await processor.extract(
    file_path=Path("/path/to/invoice.pdf"),
    mime_type="application/pdf"
)

print(invoice_data.vendor_name)  # "Acme Corp"
print(invoice_data.total_amount)  # 1234.56
print(invoice_data.invoice_number)  # "INV-2024-001"
```

### Example 3: Custom Domain (Receipt Processing)

```python
# Create your own processor in 3 steps:

# 1. Create engine adapters (reuse existing processors!)
class PyMuPDFReceiptEngine:
    name = "pymupdf_receipt"
    cost_per_page = 0.0
    requires_tier = None

    def __init__(self):
        self.processor = PDFProcessor(use_docling=False)

    async def extract(self, file_path: Path, **kwargs):
        return await self.processor.extract(file_path)

# 2. Create quality checker (receipt-specific criteria)
class ReceiptQualityChecker:
    def is_good(self, result, expected_features):
        text = result.text.lower()
        # Check for receipt indicators
        return any(ind in text for ind in ["receipt", "purchase", "transaction"])

# 3. Create processor (thin wrapper around generic pipeline)
class ReceiptProcessor:
    def __init__(self, tier, org_id):
        tier_config = TierConfig(tier)
        registry = EngineRegistry(tier_config)
        registry.register(PyMuPDFReceiptEngine())
        # ... register other engines

        self.pipeline = ProcessingPipeline(
            tier_config=tier_config,
            registry=registry,
            router=RouterStrategy(tier_config, registry),
            quality_checker=ReceiptQualityChecker(),
        )

    async def extract(self, file_path, mime_type):
        characteristics = # ... analyze file
        return await self.pipeline.process(file_path, characteristics)
```

## Benefits

### 1. Zero Code Duplication

**Before (Without Generic Pipeline):**
- DocumentProcessor: 200 lines of routing logic
- InvoiceProcessor: 200 lines of duplicated routing logic
- ReceiptProcessor: 200 lines of duplicated routing logic
- **Total: 600 lines**

**After (With Generic Pipeline):**
- ProcessingPipeline: 150 lines (reusable)
- DocumentProcessor: 50 lines (thin adapter)
- InvoiceProcessor: 50 lines (thin adapter)
- ReceiptProcessor: 50 lines (thin adapter)
- **Total: 300 lines (50% reduction!)**

### 2. Single Source of Truth

All configuration in `limits.py`:
```python
TIER_QUOTAS = {
    SubscriptionTier.PRO: {
        "enable_llamaparse": True,
        "llamaparse_max_pages_per_month": 5000,
        "processing_quality": "premium",
        # ... all other limits
    }
}
```

No hardcoded values anywhere!

### 3. Cost Optimization

**Images: Always Free First**
- Tesseract first (all tiers) → saves $0.003/page
- LlamaParse OCR only as fallback when quality poor
- Even PRO/BUSINESS users benefit (saves money!)

**PDFs: Tier-Based**
- FREE: Free engines only (PyMuPDF, pdfplumber)
- STARTER: Free first, LlamaParse fallback (500 pages/month)
- PRO: Best quality (LlamaParse primary, 5000 pages/month)

### 4. Safety

**Won't break existing RAG pipeline:**
- Returns same `ExtractedContent` interface
- Service.py only uses `.text`, `.page_count`, `.word_count`
- Backward compatible with all existing code

### 5. Reusability

Same pipeline works for:
- 📄 Documents (PDFs, Office files)
- 🧾 Invoices (bookkeeper)
- 🧾 Receipts (expense tracking)
- 📋 Forms (data extraction)
- 📊 Reports (business intelligence)
- 🎫 Tickets (support systems)
- 📜 Contracts (legal documents)
- **Any file processing need!**

## Testing

```bash
# Test tier configuration
pytest app/platform/processing/tests/test_tier_config.py

# Test routing strategy
pytest app/platform/processing/tests/test_router.py

# Test quality checkers
pytest app/platform/processing/tests/test_quality.py

# Test full pipeline
pytest app/platform/processing/tests/test_pipeline.py

# Test document integration
pytest app/business/documents/processors/tests/test_universal_processor.py

# Test invoice integration
pytest app/features/bookkeeper/processors/tests/test_invoice_processor.py
```

## Configuration Reference

### Tier Limits (`limits.py`)

| Field | Type | Description |
|-------|------|-------------|
| `enable_llamaparse` | bool | Allow LlamaParse usage |
| `enable_advanced_ocr` | bool | Allow LlamaParse OCR fallback for images |
| `enable_premium_office` | bool | Allow premium Office extraction |
| `llamaparse_max_pages_per_month` | int | Monthly page limit |
| `processing_quality` | str | "basic", "standard", or "premium" |

### Processing Quality Levels

| Level | Tiers | PDF Strategy | Image Strategy |
|-------|-------|--------------|----------------|
| basic | FREE | Free engines only | Tesseract only |
| standard | STARTER | Free first, paid fallback | Tesseract first, LlamaParse fallback |
| premium | PRO, BUSINESS | Best quality first | Tesseract first, LlamaParse fallback |

## Migration Guide

### From Old Unified Processor

**Before:**
```python
from app.business.documents.processors.unified_processor import UnifiedPDFProcessor

processor = UnifiedPDFProcessor(user_tier="pro", org_id="org_123")
result = await processor.extract(file_path)
```

**After:**
```python
from app.business.documents.processors.universal_processor import UniversalDocumentProcessor
from app.identity.tenants.models import SubscriptionTier

processor = UniversalDocumentProcessor(
    tier=SubscriptionTier.PRO,
    org_id="org_123"
)
result = await processor.extract(file_path, mime_type="application/pdf")
```

**Changes:**
- `user_tier` string → `tier` enum
- Added `mime_type` parameter (required for routing)
- Returns same `ExtractedContent` (backward compatible)

## Future Enhancements

- [ ] Office document engines (Docling, python-docx)
- [ ] Video processing engines (Whisper transcription)
- [ ] Web scraping engines (BeautifulSoup, Playwright)
- [ ] Audio processing engines (Whisper, AssemblyAI)
- [ ] Adaptive routing (learn from past quality scores)
- [ ] Usage tracking integration (Celery tasks)
- [ ] Real-time progress updates (WebSocket)
