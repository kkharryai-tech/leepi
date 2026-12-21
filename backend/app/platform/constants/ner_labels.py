"""
Shared NER label mapping — single source of truth.

This dict maps spaCy model output labels to normalized entity type names
used throughout the system. Both the enrichment pipeline (celery-worker)
and the query-time metadata filter (API workers) import from HERE.

WHY THIS EXISTS:
    The enrichment pipeline stores entities in Qdrant payloads as
    `entities_{normalized_type}` (e.g., `entities_organization`).
    At query time, the metadata filter extracts entities from the user's
    query and builds Qdrant filters on those same field names.

    If these two sides use different label maps, filters silently fail —
    queries filter on values that don't exist in the Qdrant payloads.
    A single source of truth prevents this drift.

CONSUMERS:
    1. backend/app/features/intelligence/extractors/spacy_ner_adapter.py
       → Enrichment pipeline (celery-worker), maps NER output → Qdrant payload keys
    2. backend/app/business/rag/optimization/query_router.py
       → Query-time metadata extraction (API workers), maps NER output → Qdrant filter keys

    Both import: `from app.platform.constants.ner_labels import NER_LABEL_MAP`

UPDATING THIS MAP:
    When adding new NER models or entity types:
    1. Add the mapping here
    2. Both enrichment and query-time filtering automatically pick it up
    3. Existing Qdrant payloads from BEFORE the update won't have the new fields —
       this is fine, the filter just won't match old docs (no false positives)
    4. Re-enriching old docs will add the new fields

FORMAT:
    Key:   Raw spaCy entity label (e.g., "ORG", "disease")
    Value: Normalized type name used as Qdrant payload field suffix
           (e.g., "organization" → stored as `entities_organization`)
"""

from typing import Dict

# ─────────────────────────────────────────────────────────────────────
# Pinned spaCy model version.
#
# CRITICAL: Both the API backend (Dockerfile) and celery-worker
# (Dockerfile.worker) MUST use the exact same en_core_web_sm version.
# If they diverge, the same text may produce different entity labels,
# causing metadata filters to silently miss matching chunks.
#
# When upgrading: update this constant, then update BOTH Dockerfiles
# to install the new version. Run the golden benchmark to verify
# entity extraction consistency.
# ─────────────────────────────────────────────────────────────────────

SPACY_CORE_MODEL_VERSION = "3.7.1"
"""Pinned en_core_web_sm version. Must match the pip install URL in:
- backend/Dockerfile (API workers)
- backend/Dockerfile.worker (celery-worker)
"""

SPACY_CORE_MODEL_URL = (
    f"https://github.com/explosion/spacy-models/releases/download/"
    f"en_core_web_sm-{SPACY_CORE_MODEL_VERSION}/"
    f"en_core_web_sm-{SPACY_CORE_MODEL_VERSION}-py3-none-any.whl"
)
"""Direct download URL for the pinned model. Referenced in Dockerfiles."""

# ─────────────────────────────────────────────────────────────────────
# v3.6.0: Maps model output labels → normalized entity types.
# 18 UPPERCASE OntoNotes core + ~58 trained domain lowercase.
# No gazetteer-only entries — all domain knowledge is trained.
# ─────────────────────────────────────────────────────────────────────

NER_LABEL_MAP: Dict[str, str] = {
    # ── 18 OntoNotes core types (UPPERCASE, from all spaCy models) ────
    # These are the types that en_core_web_sm (loaded on API workers)
    # can detect. They handle the most common query-time filters:
    # "What did TechCrunch report?" → ORG → "organization"
    # "articles from October 2023" → DATE → "date"
    "PERSON": "person",
    "ORG": "organization",
    "GPE": "location",           # Geopolitical entities (cities, countries)
    "LOC": "location",           # Non-GPE locations (mountains, rivers)
    "DATE": "date",
    "MONEY": "money",
    "PRODUCT": "product",
    "EVENT": "event",
    "QUANTITY": "quantity",
    "CARDINAL": "cardinal",
    "ORDINAL": "ordinal",
    "PERCENT": "percent",
    "NORP": "nationality",       # Nationalities, religious groups
    "TIME": "time",
    "FAC": "facility",           # Buildings, airports, highways
    "WORK_OF_ART": "work_of_art",
    "LAW": "law",
    "LANGUAGE": "language",

    # ── CoNLL-2003 alternative labels (some models use these) ─────────
    "PER": "person",
    "MISC": "miscellaneous",
    "ORGANISATION": "organization",  # British spelling variant

    # ── Biomedical trained (BC5CDR, NCBI-Disease, JNLPBA, MultiCoNER) ──
    # Only detected by domain models on celery-worker, NOT by
    # en_core_web_sm on API. Query-time filters won't fire for these
    # unless we add a NER microservice later (Option A in the plan).
    "disease": "disease",
    "drug": "drug",
    "protein": "protein",
    "gene": "gene",
    "cell": "cell",
    "cell_type": "cell_type",
    "anatomy": "anatomy",
    "symptom": "symptom",
    "medical_procedure": "medical_procedure",

    # ── Financial trained (FiNER-139) ─────────────────────────────────
    "financial_metric": "financial_metric",
    "financial_instrument": "financial_instrument",
    "financial_statement": "financial_statement",
    "fiscal_year": "fiscal_year",
    "currency_amount": "currency_amount",
    "revenue_type": "revenue_type",
    "regulatory_filing": "regulatory_filing",
    "stock_exchange": "stock_exchange",

    # ── India-specific trained (Indian Legal NER) ─────────────────────
    "indian_court": "indian_court",
    "indian_statute": "indian_statute",
    "indian_case_number": "indian_case_number",
    "petitioner": "petitioner",
    "respondent": "respondent",
    "judge": "judge",
    "legal_provision": "legal_provision",

    # ── Science/Tech trained (CrossNER, MultiCoNER) ───────────────────
    "academic_field": "academic_field",
    "algorithm": "algorithm",
    "software": "software",
    "programming_language": "programming_language",
    "scientific_journal": "scientific_journal",
    "chemical_compound": "chemical_compound",
    "chemical_element": "chemical_element",
    "natural_phenomenon": "natural_phenomenon",

    # ── Media & Culture trained (CrossNER, MultiCoNER, Few-NERD) ──────
    "media": "media",
    "book_title": "book_title",
    "film": "film",
    "music_genre": "music_genre",
    "artist": "artist",
    "cultural_heritage": "cultural_heritage",
    "degree": "degree",
    "island": "island",
    "mountain": "mountain",
    "ocean": "ocean",
    "national_park": "national_park",
    "battle": "battle",

    # ── Other trained domain types ────────────────────────────────────
    "university": "university",
    "federal_agency": "federal_agency",

    # ── Domain-specific trained (v5.0 domain chain) ───────────────────
    "species": "species",
    "scientific_term": "scientific_term",
    "fiscal_period": "fiscal_period",
    "financial_ratio": "financial_ratio",
    "financial_event": "financial_event",
    "insurance_term": "insurance_term",
    "stock_ticker": "stock_ticker",
    "currency": "currency",
    "legal_citation": "legal_citation",
    "statute": "statute",
    "legal_precedent": "legal_precedent",
    "provision": "provision",

    # ── Regex-only EntityRuler (structured IDs, all models) ───────────
    "pin_code": "pin_code",
    "aadhaar_pattern": "aadhaar_pattern",
    "pan_pattern": "pan_pattern",
    "gstin_pattern": "gstin_pattern",
    "ifsc_code": "ifsc_code",
    "zip_code": "zip_code",
    "ssn_pattern": "ssn_pattern",
    "ein_pattern": "ein_pattern",
    "phone_number": "phone_number",
    "security_identifier": "security_identifier",
}


# ─────────────────────────────────────────────────────────────────────
# Subset: types that en_core_web_sm (API workers) can detect.
# Used by query-time metadata filter to know which entity types
# are available for filtering without the domain models.
#
# If a query mentions "diabetes" (a disease entity), en_core_web_sm
# won't detect it, so no filter is built — falls back to pure
# semantic search (same as today, no regression).
# ─────────────────────────────────────────────────────────────────────

CORE_NER_LABELS: frozenset = frozenset({
    "PERSON", "ORG", "GPE", "LOC", "DATE", "MONEY", "PRODUCT", "EVENT",
    "QUANTITY", "CARDINAL", "ORDINAL", "PERCENT", "NORP", "TIME",
    "FAC", "WORK_OF_ART", "LAW", "LANGUAGE",
    # CoNLL-2003 alternatives
    "PER", "MISC", "ORGANISATION",
})
"""Labels that en_core_web_sm can detect (OntoNotes 18 + CoNLL-2003)."""


# ─────────────────────────────────────────────────────────────────────
# Subset: entity types useful for Qdrant metadata pre-filtering.
# Not all entity types make good filters — "cardinal" (numbers) and
# "ordinal" would create too many false matches. We only filter on
# types that meaningfully narrow the search space.
# ─────────────────────────────────────────────────────────────────────

FILTERABLE_ENTITY_TYPES: frozenset = frozenset({
    "organization",   # "according to TechCrunch" → filter entities_organization
    "person",         # "what did Elon Musk say" → filter entities_person
    "date",           # "in October 2023" → filter entities_date
    "location",       # "news from Europe" → filter entities_location
})
"""Normalized entity types that are useful as Qdrant pre-filters.

Only these types generate metadata filters at query time.
Other types (cardinal, percent, quantity, etc.) are too noisy
to use as filters — they'd match too many irrelevant chunks."""
