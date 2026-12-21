"""
76 Entity Type Taxonomy for en_leepi_ner v3.6.0.

Every type here has real training data (public dataset or regex pattern).
No ghost types. No gazetteer-only types.

Defines all entity types, their descriptions, domain groupings,
and label mappings from external NER datasets.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


@dataclass
class EntityType:
    """Single entity type definition."""
    name: str
    description: str
    domain: str
    examples: List[str] = field(default_factory=list)
    regex_pattern: Optional[str] = None


# ─────────────────────────────────────────────────
# 76 Entity Types — All with real training data
# ─────────────────────────────────────────────────

ENTITY_TYPES: Dict[str, EntityType] = {}


def _register(name: str, description: str, domain: str,
              examples: Optional[List[str]] = None,
              regex: Optional[str] = None) -> None:
    ENTITY_TYPES[name] = EntityType(
        name=name,
        description=description,
        domain=domain,
        examples=examples or [],
        regex_pattern=regex,
    )


# ── Core (18 types — OntoNotes standard, from en_core_web_lg) ──
_register("person", "Named person or character", "core", ["Albert Einstein", "Narendra Modi"])
_register("organization", "Company, agency, institution", "core", ["Google", "WHO", "ISRO"])
_register("location", "Geographic location or address", "core", ["Paris", "Himalayan foothills"])
_register("date", "Calendar date or period", "core", ["January 2024", "last Tuesday"])
_register("time", "Time of day", "core", ["3:00 PM", "midnight"])
_register("money", "Monetary value with currency", "core", ["$100", "₹50,000"])
_register("percent", "Percentage value", "core", ["15%", "0.5 percent"])
_register("cardinal", "Numerical value (not ordinal)", "core", ["42", "three million"])
_register("ordinal", "Ordinal number", "core", ["first", "23rd"])
_register("quantity", "Measurement or count", "core", ["10 kg", "500 miles"])
_register("language", "Natural or programming language (as spoken)", "core", ["English", "Mandarin"])
_register("nationality", "National or ethnic group", "core", ["American", "Indian"])
_register("facility", "Named building, airport, bridge", "core", ["Pentagon", "Taj Mahal"])
_register("event", "Named event", "core", ["World War II", "Olympics"])
_register("work_of_art", "Title of creative work", "core", ["Mona Lisa", "Hamlet"])
_register("law", "Named law or legal document", "core", ["GDPR", "Right to Information Act"])
_register("product", "Named product, vehicle, or weapon", "core", ["iPhone", "Boeing 747"])
_register("miscellaneous", "Entity not fitting other categories", "core")

# ── Medical (7 types — BC5CDR, JNLPBA, MultiCoNER) ──
_register("disease", "Disease or medical condition", "medical", ["diabetes", "COVID-19", "hypertension"])
_register("drug", "Drug or medication", "medical", ["metformin", "aspirin", "ibuprofen"])
_register("gene", "Gene name or symbol", "medical", ["BRCA1", "TP53", "EGFR"])
_register("protein", "Protein name", "medical", ["hemoglobin", "insulin", "p53"])
_register("anatomy", "Body part or anatomical structure", "medical", ["liver", "femur", "cerebral cortex"])
_register("cell", "Specific cell instance", "medical", ["red blood cell", "T-cell"])
_register("cell_type", "Category of cell", "medical", ["lymphocyte", "fibroblast", "neuron"])

# ── Science (4 types — CrossNER, Few-NERD) ──
_register("scientific_term", "General scientific concept", "science", ["photosynthesis", "entropy"])
_register("scientific_journal", "Academic journal name", "science", ["Nature", "The Lancet"])
_register("species", "Biological species (binomial name)", "science", ["Homo sapiens", "Canis lupus"])
_register("natural_phenomenon", "Natural phenomenon", "science", ["aurora borealis", "El Niño"])

# ── Chemistry (2 types — CrossNER, Few-NERD) ──
_register("chemical_element", "Chemical element", "chemistry", ["hydrogen", "gold", "uranium"])
_register("chemical_compound", "Chemical compound name", "chemistry", ["sodium chloride", "ethanol"])

# ── Technology (3 types — CrossNER AI) ──
_register("programming_language", "Programming language", "technology", ["Python", "Rust", "JavaScript"])
_register("software", "Named software product", "technology", ["Docker", "Kubernetes", "VS Code"])
_register("algorithm", "Named algorithm", "technology", ["PageRank", "BERT", "RSA"])

# ── Legal (5 types — Indian Legal NER) ──
_register("legal_citation", "Legal citation reference", "legal", ["42 U.S.C. § 1983", "AIR 1973 SC 1461"])
_register("statute", "Named statute or act", "legal", ["Companies Act 2013", "Clean Air Act"])
_register("judge", "Judge name in legal context", "legal", ["Justice Chandrachud", "Judge Judy"])
_register("legal_precedent", "Legal precedent reference", "legal", ["Marbury v. Madison principle"])
_register("provision", "Legal provision or section", "legal", ["Section 377", "Article 21"])

# ── Financial (9 types — FiNER-139, Few-NERD) ──
_register("stock_ticker", "Stock ticker symbol", "financial", ["AAPL", "RELIANCE.NSE", "TCS.BSE"])
_register("stock_exchange", "Stock exchange name", "financial", ["NYSE", "NSE", "BSE"])
_register("currency", "Currency name or code", "financial", ["USD", "INR", "Bitcoin"])
_register("financial_metric", "Financial metric or KPI", "financial", ["EBITDA", "P/E ratio", "ROI"])
_register("fiscal_period", "Fiscal period reference", "financial", ["Q3 2024", "FY2023-24"])
_register("financial_instrument", "Financial instrument type", "financial", ["bond", "futures", "options"])
_register("financial_ratio", "Financial ratio name", "financial", ["debt-to-equity", "current ratio"])
_register("financial_event", "Corporate action or financial event", "financial", ["merger", "IPO", "stock buyback"])
_register("insurance_term", "Insurance industry term", "financial", ["premium", "deductible", "underwriting"])

# ── Education (3 types — Few-NERD, CrossNER) ──
_register("degree", "Academic degree", "education", ["PhD", "MBA", "B.Tech"])
_register("university", "University or college name", "education", ["MIT", "IIT Bombay", "Oxford"])
_register("academic_field", "Academic discipline", "education", ["computer science", "molecular biology"])

# ── Geography (4 types — Few-NERD) ──
_register("island", "Island name", "geography", ["Andaman Islands", "Madagascar"])
_register("mountain", "Mountain or range", "geography", ["Mount Everest", "Andes"])
_register("ocean", "Ocean or sea name", "geography", ["Pacific Ocean", "Arabian Sea"])
_register("national_park", "National park", "geography", ["Yellowstone", "Jim Corbett"])

# ── History (1 type — Few-NERD) ──
_register("battle", "Named battle", "history", ["Battle of Waterloo", "Battle of Panipat"])

# ── India-Specific (6 types — Indian Legal NER + regex) ──
_register("indian_court", "Indian court name", "india", ["Supreme Court of India", "Bombay High Court"])
_register("pin_code", "Indian PIN code", "india", ["400001", "560001"],
         regex=r"^[1-9]\d{5}$")
_register("aadhaar_pattern", "Aadhaar number pattern", "india", ["1234 5678 9012"],
         regex=r"^\d{4}\s?\d{4}\s?\d{4}$")
_register("pan_pattern", "PAN card number", "india", ["ABCDE1234F"],
         regex=r"^[A-Z]{5}\d{4}[A-Z]$")
_register("gstin_pattern", "GST identification number", "india", ["22AAAAA0000A1Z5"],
         regex=r"^\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d][A-Z]$")
_register("ifsc_code", "IFSC bank code", "india", ["SBIN0001234", "HDFC0000001"],
         regex=r"^[A-Z]{4}0[A-Z0-9]{6}$")

# ── US-Specific (4 types — Few-NERD + regex) ──
_register("federal_agency", "US federal agency", "us", ["FBI", "NASA", "SEC"])
_register("zip_code", "US ZIP code", "us", ["94105", "10001"],
         regex=r"^\d{5}(-\d{4})?$")
_register("ssn_pattern", "Social Security Number pattern", "us", ["123-45-6789"],
         regex=r"^\d{3}-\d{2}-\d{4}$")
_register("ein_pattern", "Employer Identification Number", "us", ["12-3456789"],
         regex=r"^\d{2}-\d{7}$")

# ── Document (1 type — regex) ──
_register("phone_number", "Phone number", "document", ["1-800-654-2593", "650-940-2700"],
         regex=r"^1?-?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$")

# ── Financial — regex (1 type) ──
_register("security_identifier", "Security identifier (CUSIP, ISIN)", "financial",
         ["US0378331005", "037833100"],
         regex=r"^[A-Z0-9]{8}[0-9]$")

# ── Media & Culture (6 types — Few-NERD, CrossNER, MultiCoNER) ──
_register("media", "Media outlet or platform", "media", ["BBC", "Netflix", "The Hindu"])
_register("book_title", "Book title", "media", ["1984", "Sapiens", "The Alchemist"])
_register("film", "Film or movie title", "media", ["Inception", "RRR", "Sholay"])
_register("music_genre", "Music genre", "media", ["classical", "hip-hop", "Carnatic"])
_register("artist", "Artist or performer", "media", ["Picasso", "A.R. Rahman"])
_register("cultural_heritage", "Cultural heritage item or site", "media", ["Angkor Wat", "Bharatanatyam"])

# ── Additional trained types (3 — Few-NERD, MultiCoNER) ──
_register("medical_procedure", "Clinical procedure or surgery", "medical_ext", ["MRI", "biopsy", "angioplasty"])
_register("symptom", "Clinical symptom", "medical_ext", ["fever", "nausea", "chest pain"])


# ─────────────────────────────────────────────────
# Validate total count
# ─────────────────────────────────────────────────
assert len(ENTITY_TYPES) == 76, f"Expected 76 entity types, got {len(ENTITY_TYPES)}"


# ─────────────────────────────────────────────────
# Domain groupings
# ─────────────────────────────────────────────────
DOMAINS: Dict[str, List[str]] = {}
for name, et in ENTITY_TYPES.items():
    DOMAINS.setdefault(et.domain, []).append(name)


def get_all_labels() -> List[str]:
    """Return sorted list of all entity type names."""
    return sorted(ENTITY_TYPES.keys())


def get_regex_types() -> Dict[str, str]:
    """Return entity types with regex patterns for EntityRuler."""
    return {name: et.regex_pattern for name, et in ENTITY_TYPES.items()
            if et.regex_pattern is not None}


def get_domain_types(domain: str) -> List[str]:
    """Return entity types for a given domain."""
    return DOMAINS.get(domain, [])


# ─────────────────────────────────────────────────
# External Dataset Label Mappings
# ─────────────────────────────────────────────────
# Maps external dataset labels → our taxonomy labels.
# Used by map_public_datasets.py to convert downloaded data.

# Few-NERD: 66 fine-grained types → our types
FEW_NERD_LABEL_MAP: Dict[str, str] = {
    # Person subtypes
    "person-artist/author": "artist",
    "person-actor": "person",
    "person-athlete": "person",
    "person-director": "person",
    "person-politician": "person",
    "person-scholar": "person",
    "person-soldier": "person",
    "person-other": "person",
    # Organization subtypes
    "organization-company": "organization",
    "organization-education": "university",
    "organization-government/governmentagency": "federal_agency",
    "organization-media/newspaper": "media",
    "organization-politicalparty": "organization",
    "organization-religion": "organization",
    "organization-showorganization": "organization",
    "organization-sportsleague": "organization",
    "organization-sportsteam": "organization",
    "organization-other": "organization",
    # Location subtypes
    "location-GPE": "location",
    "location-bodiesofwater": "ocean",
    "location-island": "island",
    "location-mountain": "mountain",
    "location-park": "national_park",
    "location-road/railway/highway/transit": "facility",
    "location-other": "location",
    # Building subtypes
    "building-airport": "facility",
    "building-hospital": "facility",
    "building-hotel": "facility",
    "building-library": "facility",
    "building-restaurant": "facility",
    "building-sportsfacility": "facility",
    "building-theater": "facility",
    "building-other": "facility",
    # Product subtypes
    "product-airplane": "product",
    "product-car": "product",
    "product-food": "product",
    "product-game": "product",
    "product-ship": "product",
    "product-software": "software",
    "product-train": "product",
    "product-weapon": "product",
    "product-other": "product",
    # Art subtypes
    "art-broadcastprogram": "work_of_art",
    "art-film": "film",
    "art-music": "work_of_art",
    "art-painting": "work_of_art",
    "art-writtenart": "book_title",
    "art-other": "work_of_art",
    # Event subtypes
    "event-attack/battle/war/militaryconflict": "battle",
    "event-disaster": "event",
    "event-election": "event",
    "event-protest": "event",
    "event-sportsevent": "event",
    "event-other": "event",
    # Other subtypes
    "other-astronomything": "natural_phenomenon",
    "other-award": "event",
    "other-biologything": "species",
    "other-chemicalthing": "chemical_compound",
    "other-currency": "currency",
    "other-disease": "disease",
    "other-educationaldegree": "degree",
    "other-god": "cultural_heritage",
    "other-language": "language",
    "other-law": "law",
    "other-livingthing": "species",
    "other-medical": "medical_procedure",
    "other-religion": "cultural_heritage",
}

# CoNLL-2003: 4 types → our types
CONLL_LABEL_MAP: Dict[str, str] = {
    "PER": "person",
    "ORG": "organization",
    "LOC": "location",
    "MISC": "miscellaneous",
}

# WNUT-2017: 6 types → our types
WNUT_LABEL_MAP: Dict[str, str] = {
    "person": "person",
    "location": "location",
    "corporation": "organization",
    "product": "product",
    "creative-work": "work_of_art",
    "group": "organization",
}

# BC5CDR: 2 types → our types
BC5CDR_LABEL_MAP: Dict[str, str] = {
    "Chemical": "chemical_compound",
    "Disease": "disease",
}

# FiNER-139: financial XBRL types → our types
FINER_LABEL_MAP: Dict[str, str] = {
    # Revenue/income
    "Revenue": "financial_metric",
    "Revenues": "financial_metric",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "financial_metric",
    "NetIncomeLoss": "financial_metric",
    "OperatingIncomeLoss": "financial_metric",
    "GrossProfit": "financial_metric",
    # Assets/liabilities
    "Assets": "financial_metric",
    "Liabilities": "financial_metric",
    "StockholdersEquity": "financial_metric",
    "CashAndCashEquivalentsAtCarryingValue": "financial_metric",
    # Shares
    "CommonStockSharesOutstanding": "financial_metric",
    "EarningsPerShareBasic": "financial_ratio",
    "EarningsPerShareDiluted": "financial_ratio",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted": "financial_metric",
    # Expenses
    "CostOfRevenue": "financial_metric",
    "OperatingExpenses": "financial_metric",
    "ResearchAndDevelopmentExpense": "financial_metric",
    "SellingGeneralAndAdministrativeExpense": "financial_metric",
    "InterestExpense": "financial_metric",
    "DepreciationAndAmortization": "financial_metric",
    "IncomeTaxExpenseBenefit": "financial_metric",
    # Cash flow
    "NetCashProvidedByUsedInOperatingActivities": "financial_metric",
    "NetCashProvidedByUsedInInvestingActivities": "financial_metric",
    "NetCashProvidedByUsedInFinancingActivities": "financial_metric",
    "PaymentsOfDividends": "financial_metric",
    # Periods
    "DocumentPeriodEndDate": "fiscal_period",
    "DocumentFiscalYearFocus": "fiscal_period",
    "DocumentFiscalPeriodFocus": "fiscal_period",
    # Entity info
    "EntityRegistrantName": "organization",
    "EntityCentralIndexKey": "organization",
    "TradingSymbol": "stock_ticker",
    "SecurityExchangeName": "stock_exchange",
    # Balance sheet / valuation
    "Goodwill": "financial_metric",
    "LongTermDebt": "financial_metric",
    "OperatingLeaseRightOfUseAsset": "financial_metric",
    "SharePrice": "financial_metric",
    "RestructuringCharges": "financial_metric",
    "GoodwillImpairmentLoss": "financial_metric",
    "AssetImpairmentCharges": "financial_metric",
    "LineOfCreditFacilityMaximumBorrowingCapacity": "financial_metric",
    # Ratios / rates
    "DebtInstrumentInterestRateStatedPercentage": "financial_ratio",
    "EffectiveIncomeTaxRateContinuingOperations": "financial_ratio",
    "DebtWeightedAverageInterestRate": "financial_ratio",
    "OperatingLeaseWeightedAverageDiscountRatePercent": "financial_ratio",
    # Instruments / periods
    "DebtInstrumentFaceAmount": "financial_instrument",
    "DebtInstrumentMaturityDate": "fiscal_period",
    "DebtInstrumentTerm": "fiscal_period",
    # Corporate events
    "BusinessCombinationConsiderationTransferred1": "financial_event",
    "StockRepurchasedAndRetiredDuringPeriodShares": "financial_event",
    "StockRepurchasedDuringPeriodShares": "financial_event",
    "PaymentsToAcquireBusinessesGross": "financial_event",
    "PaymentsToAcquireBusinessesNetOfCashAcquired": "financial_event",
    # Insurance
    "SupplementalInformationForPropertyCasualtyInsuranceUnderwritersPriorYearClaimsAndClaimsAdjustmentExpense": "insurance_term",
}

# Indian Legal NER: 14 types → our types
INDIAN_LEGAL_LABEL_MAP: Dict[str, str] = {
    "COURT": "indian_court",
    "PETITIONER": "person",
    "RESPONDENT": "person",
    "JUDGE": "judge",
    "LAWYER": "person",
    "DATE": "date",
    "ORG": "organization",
    "GPE": "location",
    "STATUTE": "statute",
    "PROVISION": "provision",
    "PRECEDENT": "legal_precedent",
    "CASE_NUMBER": "legal_citation",
    "WITNESS": "person",
    "OTHER_PERSON": "person",
}

# ── NEW v3.6.0 Dataset Label Maps ──

# NCBI-Disease: disease NER from PubMed abstracts
NCBI_DISEASE_LABEL_MAP: Dict[str, str] = {
    "Disease": "disease",
    "Modifier": "disease",  # Disease modifiers are part of disease mentions
}

# JNLPBA: biomedical NER — protein, DNA, RNA, cell entities
JNLPBA_LABEL_MAP: Dict[str, str] = {
    "protein": "protein",
    "DNA": "gene",
    "RNA": "gene",
    "cell_line": "cell",
    "cell_type": "cell_type",
}

# CrossNER: 5 cross-domain NER datasets
CROSSNER_SCIENCE_LABEL_MAP: Dict[str, str] = {
    "scientist": "person",
    "university": "university",
    "discipline": "academic_field",
    "enzyme": "protein",
    "protein": "protein",
    "chemicalelement": "chemical_element",
    "chemicalcompound": "chemical_compound",
    "astronomicalobject": "natural_phenomenon",
    "academicjournal": "scientific_journal",
    "event": "event",
    "theory": "scientific_term",
    "award": "event",
    "country": "location",
    "location": "location",
    "person": "person",
    "organization": "organization",
    "misc": "miscellaneous",
}

CROSSNER_POLITICS_LABEL_MAP: Dict[str, str] = {
    "politician": "person",
    "politicalparty": "organization",
    "election": "event",
    "country": "location",
    "location": "location",
    "person": "person",
    "organization": "organization",
    "event": "event",
    "misc": "miscellaneous",
}

CROSSNER_MUSIC_LABEL_MAP: Dict[str, str] = {
    "musicgenre": "music_genre",
    "song": "work_of_art",
    "band": "organization",
    "album": "work_of_art",
    "musicalartist": "artist",
    "musicalinstrument": "product",
    "award": "event",
    "event": "event",
    "country": "location",
    "location": "location",
    "person": "person",
    "organization": "organization",
    "misc": "miscellaneous",
}

CROSSNER_LITERATURE_LABEL_MAP: Dict[str, str] = {
    "writer": "person",
    "book": "book_title",
    "poem": "work_of_art",
    "literarygenre": "miscellaneous",
    "award": "event",
    "magazine": "media",
    "event": "event",
    "country": "location",
    "location": "location",
    "person": "person",
    "organization": "organization",
    "misc": "miscellaneous",
}

CROSSNER_AI_LABEL_MAP: Dict[str, str] = {
    "field": "academic_field",
    "task": "algorithm",
    "product": "software",
    "algorithm": "algorithm",
    "researcher": "person",
    "metrics": "scientific_term",
    "university": "university",
    "programlang": "programming_language",
    "conference": "event",
    "country": "location",
    "location": "location",
    "person": "person",
    "organization": "organization",
    "misc": "miscellaneous",
}

# MultiCoNER v2: complex NER in noisy text
MULTICONER_LABEL_MAP: Dict[str, str] = {
    # Medical
    "MedicalProcedure": "medical_procedure",
    "Medication/Vaccine": "drug",
    "Disease": "disease",
    "AnatomicalStructure": "anatomy",
    "Symptom": "symptom",
    # Creative works
    "MusicalWork": "work_of_art",
    "VisualWork": "film",
    "WrittenWork": "book_title",
    "ArtWork": "work_of_art",
    "Software": "software",
    # Organizations
    "MusicalGRP": "organization",
    "PublicCorp": "organization",
    "PrivateCorp": "organization",
    "AerospaceManufacturer": "organization",
    "SportsGRP": "organization",
    "CarManufacturer": "organization",
    "ORG": "organization",
    # People
    "Scientist": "person",
    "Artist": "artist",
    "Athlete": "person",
    "Politician": "person",
    "Cleric": "person",
    "SportsManager": "person",
    "OtherPER": "person",
    # Locations
    "Facility": "facility",
    "OtherLOC": "location",
    "HumanSettlement": "location",
    "Station": "facility",
    # Products
    "Clothing": "product",
    "Vehicle": "product",
    "Food": "product",
    "Drink": "product",
    "OtherPROD": "product",
}


# HiFi-KPI: us-gaap XBRL labels from SEC filings → our types
# Reuses FiNER-139 mappings for known labels. 1000+ unknown labels
# default to financial_metric in map_public_datasets.py (catch-all).
HIFI_KPI_LABEL_MAP: Dict[str, str] = dict(FINER_LABEL_MAP)  # Start with FiNER base
HIFI_KPI_LABEL_MAP.update({
    # Common us-gaap labels not already in FiNER
    "AccountsPayableCurrent": "financial_metric",
    "AccountsReceivableNetCurrent": "financial_metric",
    "Assets": "financial_metric",
    "AssetsCurrent": "financial_metric",
    "Liabilities": "financial_metric",
    "LiabilitiesCurrent": "financial_metric",
    "StockholdersEquity": "financial_metric",
    "CashAndCashEquivalentsAtCarryingValue": "financial_metric",
    "OperatingLeaseRightOfUseAsset": "financial_metric",
    "NumberOfOperatingSegments": "financial_metric",
    "NumberOfReportableSegments": "financial_metric",
    "NumberOfStores": "financial_metric",
    "ShareBasedCompensation": "financial_metric",
    "AllocatedShareBasedCompensationExpense": "financial_metric",
    "AdvertisingExpense": "financial_metric",
    "Dividends": "financial_metric",
    "DividendsPerShare": "financial_ratio",
    "RetainedEarningsAccumulatedDeficit": "financial_metric",
})


# Aggregate all label maps for easy lookup
ALL_LABEL_MAPS: Dict[str, Dict[str, str]] = {
    "few_nerd": FEW_NERD_LABEL_MAP,
    "conll2003": CONLL_LABEL_MAP,
    "wnut17": WNUT_LABEL_MAP,
    "bc5cdr": BC5CDR_LABEL_MAP,
    "finer_139": FINER_LABEL_MAP,
    "hifi_kpi": HIFI_KPI_LABEL_MAP,
    "indian_legal": INDIAN_LEGAL_LABEL_MAP,
    "ncbi_disease": NCBI_DISEASE_LABEL_MAP,
    "jnlpba": JNLPBA_LABEL_MAP,
    "crossner_science": CROSSNER_SCIENCE_LABEL_MAP,
    "crossner_politics": CROSSNER_POLITICS_LABEL_MAP,
    "crossner_music": CROSSNER_MUSIC_LABEL_MAP,
    "crossner_literature": CROSSNER_LITERATURE_LABEL_MAP,
    "crossner_ai": CROSSNER_AI_LABEL_MAP,
    "multiconer": MULTICONER_LABEL_MAP,
}


# ─────────────────────────────────────────────────
# Training Label Remap — lowercase → UPPERCASE OntoNotes
# ─────────────────────────────────────────────────
# The 18 core types map to their UPPERCASE OntoNotes equivalents
# so pretrained en_core_web_lg weights get gradient signal during training.
# Domain-specific types (medical, legal, tech, etc.) stay lowercase.

TRAINING_LABEL_REMAP: Dict[str, str] = {
    "person": "PERSON",
    "organization": "ORG",
    "location": "GPE",
    "date": "DATE",
    "time": "TIME",
    "money": "MONEY",
    "percent": "PERCENT",
    "cardinal": "CARDINAL",
    "ordinal": "ORDINAL",
    "quantity": "QUANTITY",
    "language": "LANGUAGE",
    "nationality": "NORP",
    "facility": "FAC",
    "event": "EVENT",
    "work_of_art": "WORK_OF_ART",
    "law": "LAW",
    "product": "PRODUCT",
    "miscellaneous": "MISC",
}

TRAINING_LABEL_REVERSE: Dict[str, str] = {v: k for k, v in TRAINING_LABEL_REMAP.items()}

# OntoNotes identity map — native UPPERCASE labels pass through unchanged
ONTONOTES_LABEL_MAP: Dict[str, str] = {v: v for v in TRAINING_LABEL_REMAP.values()}


def get_training_label(label: str) -> str:
    """Remap a lowercase taxonomy label to its UPPERCASE training form."""
    return TRAINING_LABEL_REMAP.get(label, label)


def get_all_training_labels() -> Set[str]:
    """Return the full set of valid training labels.

    Includes 18 UPPERCASE OntoNotes labels + all lowercase domain-specific labels
    that are NOT remapped (i.e., not in TRAINING_LABEL_REMAP).
    """
    uppercase_labels = set(TRAINING_LABEL_REMAP.values())
    domain_labels = {name for name in ENTITY_TYPES.keys()
                     if name not in TRAINING_LABEL_REMAP}
    return uppercase_labels | domain_labels


if __name__ == "__main__":
    print(f"Total entity types: {len(ENTITY_TYPES)}")
    print(f"Domains: {len(DOMAINS)}")
    for domain, types in sorted(DOMAINS.items()):
        print(f"  {domain}: {len(types)} types")
    print(f"\nRegex patterns: {len(get_regex_types())}")
    print(f"\nTraining label remap: {len(TRAINING_LABEL_REMAP)} lowercase → UPPERCASE")
    print(f"Valid training labels: {len(get_all_training_labels())} total")
    print(f"  UPPERCASE (OntoNotes): {len(set(TRAINING_LABEL_REMAP.values()))}")
    print(f"  lowercase (domain): {len(get_all_training_labels()) - len(set(TRAINING_LABEL_REMAP.values()))}")
    print(f"\nExternal dataset mappings:")
    for ds_name, lmap in ALL_LABEL_MAPS.items():
        target_types = set(v for v in lmap.values() if v is not None)
        print(f"  {ds_name}: {len(lmap)} labels → {len(target_types)} unique types")
