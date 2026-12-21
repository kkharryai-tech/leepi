"""Default PackRegistry with all 10 reference packs pre-registered.

Provides a factory function that returns a PackRegistry populated with
metadata for all available reference packs (icd10, fda_drugs, cfr_real_estate,
state_disclosures, openstax, us_tax_code, naics, snomed_ct, rxnorm, loinc).

Typical usage:
    registry = build_default_registry()
    metadata = registry.get("icd10")
"""

from app.features.agents.reference.pack_registry import PackRegistry


_DEFAULT_PACKS = {
    "icd10": {
        "description": "ICD-10-CM diagnostic codes from CMS",
        "source": "CMS.gov (cms.gov/medicare/coding-billing/icd-10-codes)",
        "est_vectors": 72000,
    },
    "fda_drugs": {
        "description": "FDA-approved drug labels with indications and warnings",
        "source": "openFDA API (open.fda.gov)",
        "est_vectors": 35000,
    },
    "cfr_real_estate": {
        "description": "Code of Federal Regulations Title 24 — Housing and Urban Development",
        "source": "eCFR API (ecfr.gov)",
        "est_vectors": 5000,
    },
    "state_disclosures": {
        "description": "State-by-state real estate disclosure requirements",
        "source": "Curated static dataset (50 states)",
        "est_vectors": 250,
    },
    "openstax": {
        "description": "OpenStax open-source textbook chapter and section metadata",
        "source": "OpenStax API (openstax.org)",
        "est_vectors": 15000,
    },
    "us_tax_code": {
        "description": "Key IRC sections and tax forms from the US Tax Code",
        "source": "Cornell LII / curated JSON",
        "est_vectors": 8000,
    },
    "naics": {
        "description": "NAICS industry classification codes",
        "source": "Census.gov CSV (census.gov/naics)",
        "est_vectors": 2000,
    },
    "snomed_ct": {
        "description": "SNOMED CT clinical terminology — diagnoses, procedures, findings",
        "source": "NLM UMLS (download.nlm.nih.gov)",
        "est_vectors": 350000,
    },
    "rxnorm": {
        "description": "RxNorm drug terminology — names, ingredients, dose forms",
        "source": "NLM RxNav API (rxnav.nlm.nih.gov)",
        "est_vectors": 50000,
    },
    "loinc": {
        "description": "LOINC lab observation codes — test names, components, systems",
        "source": "Regenstrief Institute (loinc.org)",
        "est_vectors": 2000,
    },
}


def build_default_registry() -> PackRegistry:
    """Build a PackRegistry with all 10 reference packs registered.

    Returns:
        PackRegistry with icd10, fda_drugs, cfr_real_estate,
        state_disclosures, openstax, us_tax_code, naics,
        snomed_ct, rxnorm, loinc.
    """
    registry = PackRegistry()
    for name, metadata in _DEFAULT_PACKS.items():
        registry.register(name, metadata)
    return registry
