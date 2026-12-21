#!/usr/bin/env python3
"""
Leepi.ai — Workflow Result Quality E2E Testing Agent

Executes ALL pre-built workflows against the live backend with real LLM calls,
then validates every structured section in the output for quality issues:
  - No N/A metric values (indicates LLM parse failure)
  - No empty checklist items (indicates checklist agent parse failure)
  - No empty chart series/slices (indicates chart data missing)
  - No placeholder alert messages (indicates fallback defaults)
  - No snake_case labels in key_value or table sections
  - No empty list items
  - All sections have valid data matching their type

This tests the REAL end-to-end flow: document upload → workflow execution →
LLM generation → structured output parsing → section assembly.

Usage:
    # Test all workflows
    python backend/scripts/test_agent_workflow_results.py --env local

    # Test single vertical
    python backend/scripts/test_agent_workflow_results.py --env local --vertical healthcare

    # Test single workflow
    python backend/scripts/test_agent_workflow_results.py --env local --workflow invoice_processor

    # Production
    python backend/scripts/test_agent_workflow_results.py --env prod
"""

import os
import sys
import json
import time
import re
import uuid
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

from test_report_builder import load_env_file, pretty

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("WorkflowResultAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


# ---------------------------------------------------------------------------
# Workflow test configs — workflow name → (query, test doc content, vertical)
# ---------------------------------------------------------------------------
# Each workflow gets a purpose-built test document that exercises its features.
# Using inline content avoids dependency on external files.
# ---------------------------------------------------------------------------

SNAKE_CASE_RE = re.compile(r"^[a-z]+(_[a-z]+)+$")

# Page reference anti-patterns — real data should never be "Reported on page 11"
PAGE_REF_PATTERNS = [
    re.compile(r"(?i)reported\s+on\s+page\s+\d+"),
    re.compile(r"(?i)see\s+page\s+\d+"),
    re.compile(r"(?i)shown\s+in\s+(?:box|table|figure|section)\s+\w+"),
    re.compile(r"(?i)refer\s+to\s+(?:page|section|appendix)\s+"),
    re.compile(r"(?i)found\s+on\s+page\s+\d+"),
    re.compile(r"(?i)(?:listed|detailed|described)\s+(?:on|in)\s+page\s+\d+"),
    re.compile(r"(?i)as\s+(?:shown|noted|indicated)\s+(?:on|in)\s+page\s+\d+"),
]
PLACEHOLDER_RE = re.compile(
    r"^(?:N/?A|TBD|To be determined|Not specified|Not available|Various|Multiple|Unknown|Pending)$",
    re.IGNORECASE,
)

GENERATOR_STEPS: Dict[str, List[str]] = {
    # Healthcare
    "lab_interpreter": ["generate_interpretation"],
    "diagnosis_coder": ["generate_report"],
    "patient_summary": ["generate_summary"],
    "discharge_planner": ["generate_plan"],
    "medication_review": ["generate_review"],
    # Personal
    "budget_planner": ["generate_budget"],
    "resume_analyzer": ["generate_profile"],
    "receipt_organizer": ["generate_expense_report"],
    "invoice_processor": ["generate_payment_summary"],
    "tax_prep": ["generate_summary"],
    # Real Estate
    "contract_review": ["generate_summary", "flag_review"],
    "property_appraisal": ["generate_appraisal_report"],
    "closing_checklist": ["generate_closing_summary"],
    "lease_analyzer": ["generate_lease_summary", "flag_lease_issues"],
    "title_search": ["generate_title_report"],
    # Research
    "literature_review": ["synthesize_review"],
    "data_extraction": ["generate_extraction_report"],
    "methodology_reviewer": ["generate_review"],
    "grant_analyzer": ["generate_grant_summary"],
    "patent_analyzer": ["generate_patent_analysis"],
}


# ---------------------------------------------------------------------------
# Test documents — one per vertical, covering multiple workflows
# ---------------------------------------------------------------------------

HEALTHCARE_DOC = """PATIENT VITALS RECORD
Patient: Jane Martinez
Date of Birth: 1965-03-15
MRN: MRN-2026-44210
Visit Date: 2026-02-12

VITAL SIGNS:
Blood Pressure: 148/92 mmHg (HIGH)
Heart Rate: 78 bpm (Normal)
Temperature: 98.4 F (Normal)
Respiratory Rate: 16 breaths/min (Normal)
SpO2: 98% on room air (Normal)
Weight: 175 lbs
Height: 5'6"
BMI: 28.2 (Overweight)

LABORATORY RESULTS:
- HbA1c: 7.1% (Diabetic range, target < 7.0%)
- Fasting Glucose: 142 mg/dL (HIGH, reference 70-100)
- Total Cholesterol: 228 mg/dL (HIGH, reference < 200)
- LDL: 145 mg/dL (HIGH, reference < 100)
- HDL: 42 mg/dL (LOW, reference > 50 for women)
- Triglycerides: 188 mg/dL (HIGH, reference < 150)
- Creatinine: 0.9 mg/dL (Normal)
- eGFR: 82 mL/min (Normal)
- TSH: 3.2 mIU/L (Normal)
- CBC: Within normal limits

CURRENT MEDICATIONS:
1. Metformin 1000mg PO BID (Type 2 Diabetes)
2. Lisinopril 20mg PO daily (Hypertension)
3. Atorvastatin 40mg PO daily (Hyperlipidemia)
4. Aspirin 81mg PO daily (Cardiovascular prophylaxis)

DIAGNOSES:
1. Type 2 Diabetes Mellitus — ICD-10: E11.65
2. Essential Hypertension — ICD-10: I10
3. Mixed Hyperlipidemia — ICD-10: E78.2
4. Overweight — ICD-10: E66.3

ASSESSMENT:
HbA1c slightly above target. Consider adding GLP-1 receptor agonist.
Blood pressure elevated despite Lisinopril 20mg — add Amlodipine 5mg.
LDL remains high — increase Atorvastatin to 80mg.

DISCHARGE INSTRUCTIONS:
Follow up in 3 months with repeat HbA1c and lipid panel.
Continue current medications with adjustments noted above.
Dietary counseling for diabetic and heart-healthy diet.
Exercise recommendation: 150 minutes moderate activity per week.
"""

PERSONAL_DOC = """INVOICE
Invoice Number: INV-2026-0042
Date: February 10, 2026
Due Date: March 10, 2026

FROM:
Acme Web Solutions LLC
123 Developer Lane
San Francisco, CA 94105
Tax ID: 82-1234567

BILL TO:
TechStart Inc.
456 Innovation Blvd
Austin, TX 78701

LINE ITEMS:
1. Website Redesign — Frontend Development    Qty: 80 hrs    Rate: $150/hr    Total: $12,000.00
2. Backend API Integration                     Qty: 40 hrs    Rate: $175/hr    Total: $7,000.00
3. Database Migration (PostgreSQL)            Qty: 16 hrs    Rate: $200/hr    Total: $3,200.00
4. QA Testing & Bug Fixes                     Qty: 24 hrs    Rate: $125/hr    Total: $3,000.00
5. Project Management                         Qty: 20 hrs    Rate: $100/hr    Total: $2,000.00

Subtotal: $27,200.00
Tax (8.25%): $2,244.00
Total Due: $29,444.00

PAYMENT TERMS:
Net 30. Late payments subject to 1.5% monthly interest.
Payment methods: Wire transfer, ACH, check.

RECEIPT DETAILS:
Store: Whole Foods Market
Date: February 8, 2026
Location: 525 Market St, San Francisco, CA
Items:
- Organic Milk (1 gal): $6.99
- Sourdough Bread: $5.49
- Atlantic Salmon (1.2 lb): $14.99
- Avocados (4 pack): $4.99
- Mixed Greens (5 oz): $4.49
- Greek Yogurt (32 oz): $7.49
- Bananas (bunch): $1.29
- Coffee Beans (12 oz): $12.99
Subtotal: $58.72
Tax: $0.00
Total: $58.72
Payment: Visa ending 4242

MONTHLY BUDGET:
Category           Budget      Actual      Variance
Housing            $2,500      $2,500      $0
Food & Grocery     $600        $720        -$120
Transportation     $350        $290        +$60
Utilities          $200        $185        +$15
Entertainment      $150        $210        -$60
Healthcare         $100        $45         +$55
Savings            $500        $500        $0
Insurance          $300        $300        $0
Total              $4,700      $4,750      -$50

RESUME:
Jane Smith
Senior Software Engineer
Email: jane.smith@email.com | Phone: (555) 123-4567
LinkedIn: linkedin.com/in/janesmith | GitHub: github.com/janesmith

EXPERIENCE:
Senior Software Engineer — Google (2022-Present)
- Led migration of monolithic service to microservices architecture
- Reduced API latency by 40% through Redis caching and query optimization
- Mentored team of 5 junior engineers

Software Engineer — Meta (2019-2022)
- Built real-time data pipeline processing 10M events/day
- Implemented A/B testing framework used by 50+ teams
- Received "Impact Award" for cross-team collaboration

EDUCATION:
M.S. Computer Science — Stanford University (2019)
B.S. Computer Science — UC Berkeley (2017)

SKILLS:
Python, Go, Java, TypeScript, React, Kubernetes, AWS, PostgreSQL, Redis

TAX INFORMATION:
Filing Status: Single
W-2 Income: $185,000
1099-INT Interest: $1,240
1099-DIV Dividends: $3,450
Student Loan Interest: $2,500
Charitable Donations: $4,200
State Taxes Paid: $12,500
Estimated Tax Payments: $15,000
"""

REAL_ESTATE_DOC = """REAL ESTATE PURCHASE AGREEMENT
Property Address: 742 Evergreen Terrace, Springfield, IL 62704
Parcel Number: 09-15-300-012

SELLER: Robert & Helen Thompson
BUYER: Michael & Sarah Johnson

PURCHASE PRICE: $425,000.00
Earnest Money Deposit: $10,000.00
Down Payment (20%): $85,000.00
Loan Amount: $340,000.00
Loan Type: 30-year fixed, 6.5% APR

PROPERTY DETAILS:
Year Built: 1995
Square Footage: 2,400 sq ft
Lot Size: 0.35 acres
Bedrooms: 4
Bathrooms: 2.5
Garage: 2-car attached
Roof: Asphalt shingle (replaced 2020)
HVAC: Central air + gas furnace (installed 2018)
Foundation: Poured concrete, no visible cracks

COMPARABLE SALES:
1. 718 Evergreen Terrace — Sold $415,000 (Jan 2026), 2,300 sq ft, 4BR/2BA
2. 801 Oak Street — Sold $440,000 (Dec 2025), 2,500 sq ft, 4BR/3BA
3. 655 Maple Drive — Sold $398,000 (Nov 2025), 2,200 sq ft, 3BR/2BA

APPRAISAL VALUE: $430,000.00

TITLE SEARCH RESULTS:
Recording Date: December 15, 2025
Current Owner: Robert H. Thompson & Helen M. Thompson
Deed Type: Warranty Deed
Mortgage: First National Bank, recorded 2015, balance $180,000
Tax Liens: None
Mechanic's Liens: None
HOA: Springfield Homeowners Association ($150/month)
Easements: 10-foot utility easement along rear property line

LEASE TERMS (if applicable):
Tenant: James Williams
Lease Start: January 1, 2026
Lease End: December 31, 2026
Monthly Rent: $2,200
Security Deposit: $2,200
Late Fee: $100 after 5th of month
Pet Policy: 1 pet allowed, $500 deposit
Utilities: Tenant pays all except water/sewer

CLOSING CHECKLIST:
- Purchase agreement signed: Yes
- Home inspection completed: Yes (Jan 15, 2026)
- Appraisal ordered: Yes
- Title search completed: Yes
- Homeowners insurance obtained: Pending
- Final walkthrough scheduled: Pending
- Closing date: March 1, 2026
"""

RESEARCH_DOC = """RESEARCH ARTICLE: Machine Learning Applications in Drug Discovery

Title: Deep Learning Approaches for Molecular Property Prediction
Authors: Dr. Emily Chen, Dr. James Park, Dr. Sarah Williams
Institution: Stanford University School of Medicine
Journal: Nature Computational Science
DOI: 10.1038/s43588-026-0001
Published: January 2026

ABSTRACT:
This study presents a novel graph neural network (GNN) architecture for predicting
molecular properties relevant to drug discovery. Our model, MolGraphNet, achieves
state-of-the-art performance on the MoleculeNet benchmark suite, with AUROC improvements
of 3-8% over existing methods across 12 tasks. We demonstrate practical utility through
successful identification of 3 novel kinase inhibitors validated in cell-based assays.

METHODOLOGY:
Study Design: Computational + experimental validation
Dataset: MoleculeNet benchmark (1.2M molecules)
Model Architecture: Message-passing GNN with attention mechanism
Training: 5-fold cross-validation, Adam optimizer, lr=1e-4
Evaluation Metrics: AUROC, AUPRC, Enrichment Factor
Validation: In-vitro cell-based kinase inhibition assays
Sample Size: 1,200,000 molecules (training), 150,000 (test)
Statistical Tests: Paired t-test, Wilcoxon signed-rank

RESULTS:
Task                     MolGraphNet    Previous SOTA    Improvement
BBBP (Blood-brain)       0.942          0.912            +3.3%
HIV Activity             0.847          0.782            +8.3%
Tox21                    0.891          0.862            +3.4%
BACE Inhibition          0.923          0.887            +4.1%

GRANT INFORMATION:
Funding Agency: NIH NIGMS
Grant Number: R01-GM-134567
Period: 2024-2027
Total Award: $1,250,000
PI: Dr. Emily Chen

PATENT APPLICATION:
Patent Number: US 2026/0012345 A1
Title: Graph Neural Network System for Molecular Property Prediction
Filing Date: October 15, 2025
Inventors: Emily Chen, James Park
Claims: 12
Status: Published, pending examination

REFERENCES:
1. Wu Z, et al. "MoleculeNet: A Benchmark for Molecular ML." Chemical Science, 2018.
2. Gilmer J, et al. "Neural Message Passing." ICML, 2017.
3. Yang K, et al. "Analyzing Learned Molecular Representations." JCIM, 2019.
4. Hu W, et al. "Open Graph Benchmark." NeurIPS, 2020.
5. Stokes JM, et al. "Deep Learning for Antibiotic Discovery." Cell, 2020.
"""

WORKFLOW_CONFIGS: Dict[str, Dict[str, Any]] = {
    # Healthcare
    "lab_interpreter": {
        "query": "Interpret lab results and flag abnormal values",
        "vertical": "healthcare",
        "doc": HEALTHCARE_DOC,
        "doc_name": "patient_vitals.txt",
    },
    "diagnosis_coder": {
        "query": "Code diagnoses with ICD-10 codes",
        "vertical": "healthcare",
        "doc": HEALTHCARE_DOC,
        "doc_name": "patient_vitals.txt",
    },
    "patient_summary": {
        "query": "Generate comprehensive patient summary",
        "vertical": "healthcare",
        "doc": HEALTHCARE_DOC,
        "doc_name": "patient_vitals.txt",
    },
    "discharge_planner": {
        "query": "Create discharge plan with follow-up instructions",
        "vertical": "healthcare",
        "doc": HEALTHCARE_DOC,
        "doc_name": "patient_vitals.txt",
    },
    "medication_review": {
        "query": "Review medications for interactions and appropriateness",
        "vertical": "healthcare",
        "doc": HEALTHCARE_DOC,
        "doc_name": "patient_vitals.txt",
    },
    # Personal
    "invoice_processor": {
        "query": "Process invoice and extract payment details",
        "vertical": "personal",
        "doc": PERSONAL_DOC,
        "doc_name": "financial_docs.txt",
    },
    "receipt_organizer": {
        "query": "Organize receipt and categorize expenses",
        "vertical": "personal",
        "doc": PERSONAL_DOC,
        "doc_name": "financial_docs.txt",
    },
    "budget_planner": {
        "query": "Analyze budget and provide recommendations",
        "vertical": "personal",
        "doc": PERSONAL_DOC,
        "doc_name": "financial_docs.txt",
    },
    "resume_analyzer": {
        "query": "Analyze resume and provide assessment",
        "vertical": "personal",
        "doc": PERSONAL_DOC,
        "doc_name": "financial_docs.txt",
    },
    "tax_prep": {
        "query": "Prepare tax summary and identify deductions",
        "vertical": "personal",
        "doc": PERSONAL_DOC,
        "doc_name": "financial_docs.txt",
    },
    # Real Estate
    "contract_review": {
        "query": "Review purchase agreement and flag issues",
        "vertical": "real_estate",
        "doc": REAL_ESTATE_DOC,
        "doc_name": "real_estate_docs.txt",
    },
    "property_appraisal": {
        "query": "Analyze property appraisal with comparables",
        "vertical": "real_estate",
        "doc": REAL_ESTATE_DOC,
        "doc_name": "real_estate_docs.txt",
    },
    "closing_checklist": {
        "query": "Generate closing checklist status",
        "vertical": "real_estate",
        "doc": REAL_ESTATE_DOC,
        "doc_name": "real_estate_docs.txt",
    },
    "lease_analyzer": {
        "query": "Analyze lease terms and flag concerns",
        "vertical": "real_estate",
        "doc": REAL_ESTATE_DOC,
        "doc_name": "real_estate_docs.txt",
    },
    "title_search": {
        "query": "Review title search results for issues",
        "vertical": "real_estate",
        "doc": REAL_ESTATE_DOC,
        "doc_name": "real_estate_docs.txt",
    },
    # Research
    "literature_review": {
        "query": "Synthesize literature review from research paper",
        "vertical": "research",
        "doc": RESEARCH_DOC,
        "doc_name": "research_article.txt",
    },
    "data_extraction": {
        "query": "Extract key data points and findings",
        "vertical": "research",
        "doc": RESEARCH_DOC,
        "doc_name": "research_article.txt",
    },
    "methodology_reviewer": {
        "query": "Review methodology and assess rigor",
        "vertical": "research",
        "doc": RESEARCH_DOC,
        "doc_name": "research_article.txt",
    },
    "grant_analyzer": {
        "query": "Analyze grant information and funding details",
        "vertical": "research",
        "doc": RESEARCH_DOC,
        "doc_name": "research_article.txt",
    },
    "patent_analyzer": {
        "query": "Analyze patent claims and prior art",
        "vertical": "research",
        "doc": RESEARCH_DOC,
        "doc_name": "research_article.txt",
    },
}


# ---------------------------------------------------------------------------
# Section quality validators
# ---------------------------------------------------------------------------

def is_snake_case(s: str) -> bool:
    """Check if a string is snake_case (e.g. 'invoice_number')."""
    return bool(SNAKE_CASE_RE.match(s))


def validate_section(section: Dict[str, Any]) -> List[str]:
    """Validate a single structured section for quality issues.

    Args:
        section: A section dict with type, title, data.

    Returns:
        List of issue strings. Empty means section is clean.
    """
    issues: List[str] = []
    stype = section.get("type", "")
    data = section.get("data", {})
    title = section.get("title", "")

    if not data:
        issues.append(f"[{stype}] '{title}': empty data object")
        return issues

    if stype == "metric":
        value = data.get("value", "")
        label = data.get("label", "")
        if str(value).strip().upper() in ("N/A", "NA", "", "NONE", "NULL"):
            issues.append(f"[metric] '{title}': value is '{value}' (N/A)")
        if is_snake_case(label):
            issues.append(f"[metric] '{title}': snake_case label '{label}'")

    elif stype == "key_value":
        items = data.get("items", [])
        if not items:
            issues.append(f"[key_value] '{title}': empty items list")
        for item in items:
            label = item.get("label", "")
            if is_snake_case(label):
                issues.append(f"[key_value] '{title}': snake_case label '{label}'")

    elif stype == "table":
        headers = data.get("headers", [])
        rows = data.get("rows", [])
        if not headers:
            issues.append(f"[table] '{title}': empty headers")
        if not rows:
            issues.append(f"[table] '{title}': empty rows")
        for h in headers:
            if is_snake_case(h):
                issues.append(f"[table] '{title}': snake_case header '{h}'")

    elif stype == "checklist":
        items = data.get("items", [])
        if not items:
            issues.append(f"[checklist] '{title}': empty items list")
        all_skipped = all(
            item.get("status") == "skipped" or item.get("reason") == "evaluator_unavailable"
            for item in items
        ) if items else False
        if all_skipped:
            issues.append(f"[checklist] '{title}': all items skipped/unavailable")

    elif stype == "list":
        items = data.get("items", [])
        if not items:
            issues.append(f"[list] '{title}': empty items list")

    elif stype == "alert":
        message = data.get("message", "")
        variant = data.get("variant", "")
        # Detect placeholder alerts from _default_data_for_type
        if not message or message == title:
            issues.append(f"[alert] '{title}': placeholder/empty message")

    elif stype in ("chart_bar", "chart_line"):
        series = data.get("series", [])
        if not series:
            issues.append(f"[{stype}] '{title}': empty series")

    elif stype == "chart_pie":
        slices = data.get("slices", [])
        if not slices:
            issues.append(f"[chart_pie] '{title}': empty slices")

    elif stype == "text":
        content = data.get("content", "")
        if not content or content.strip() == "":
            issues.append(f"[text] '{title}': empty content")

    elif stype == "header":
        content = data.get("content", "")
        if not content or content.strip() == "":
            issues.append(f"[header] '{title}': empty content")

    elif stype == "timeline":
        events = data.get("events", [])
        if not events:
            issues.append(f"[timeline] '{title}': empty events")

    elif stype == "citation":
        entries = data.get("entries", [])
        if not entries:
            issues.append(f"[citation] '{title}': empty entries")

    # Cross-type: page reference and placeholder detection
    checkable_values: List[str] = []
    if stype == "key_value":
        checkable_values = [str(i.get("value", "")) for i in data.get("items", [])]
    elif stype == "table":
        for row in data.get("rows", []):
            checkable_values.extend(str(cell) for cell in row)
    elif stype == "metric":
        checkable_values = [str(data.get("value", ""))]
    elif stype in ("text", "header"):
        checkable_values = [str(data.get("content", ""))]
    elif stype == "alert":
        checkable_values = [str(data.get("message", ""))]

    for val in checkable_values:
        val_str = val.strip()
        if not val_str:
            continue
        for pat in PAGE_REF_PATTERNS:
            if pat.search(val_str):
                issues.append(f"[{stype}] '{title}': page reference found: '{val_str[:60]}'")
                break
        if PLACEHOLDER_RE.match(val_str):
            issues.append(f"[{stype}] '{title}': placeholder value: '{val_str}'")

    return issues


def _html_escape(text: str) -> str:
    """Escape HTML special characters."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


PIE_COLORS = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#06b6d4", "#84cc16"]


def _render_section_html(stype: str, data: Dict[str, Any]) -> str:
    """Render a section's data as HTML for the report.

    Args:
        stype: Section type string.
        data: Section data dict.

    Returns:
        HTML string for the section body.
    """
    if not data:
        return "<em>No data</em>"

    if stype in ("text", "header"):
        content = data.get("content", "")
        return f"<p>{_html_escape(content)}</p>"

    if stype == "key_value":
        items = data.get("items", [])
        if not items:
            return "<em>Empty</em>"
        parts = ['<div class="kv-grid">']
        for item in items:
            label = item.get("label", "")
            value = item.get("value", "")
            parts.append(f'<div class="kv-item"><span class="kv-label">{_html_escape(label)}</span><span class="kv-value">{_html_escape(str(value))}</span></div>')
        parts.append("</div>")
        return "\n".join(parts)

    if stype == "table":
        headers = data.get("headers", [])
        rows = data.get("rows", [])
        parts = ["<table><thead><tr>"]
        for h in headers:
            parts.append(f"<th>{_html_escape(h)}</th>")
        parts.append("</tr></thead><tbody>")
        for row in rows[:20]:  # Cap at 20 rows
            parts.append("<tr>")
            for cell in row:
                parts.append(f"<td>{_html_escape(str(cell))}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")
        if len(rows) > 20:
            parts.append(f"<em>... and {len(rows) - 20} more rows</em>")
        return "\n".join(parts)

    if stype == "metric":
        value = data.get("value", "N/A")
        label = data.get("label", "")
        return f'<div class="metric-box"><div class="metric-value">{_html_escape(str(value))}</div><div class="metric-label">{_html_escape(label)}</div></div>'

    if stype == "list":
        items = data.get("items", [])
        if not items:
            return "<em>Empty list</em>"
        parts = ["<ul>"]
        for item in items:
            text = item.get("text", str(item)) if isinstance(item, dict) else str(item)
            parts.append(f"<li>{_html_escape(text)}</li>")
        parts.append("</ul>")
        return "\n".join(parts)

    if stype == "alert":
        variant = data.get("variant", "info")
        message = data.get("message", "")
        css_class = f"alert-{variant}" if variant in ("info", "warning", "error", "success") else "alert-info"
        return f'<div class="alert-box {css_class}"><strong>{_html_escape(variant.upper())}</strong>: {_html_escape(message)}</div>'

    if stype == "checklist":
        items = data.get("items", [])
        passed_count = data.get("passed", 0)
        total_count = data.get("total", len(items))
        pass_rate = data.get("pass_rate", 0)
        parts = [f"<p><strong>{passed_count}/{total_count}</strong> passed ({pass_rate*100:.0f}%)</p>"]
        for item in items:
            req = item.get("requirement", str(item))
            is_passed = item.get("passed", False)
            icon = "&#x2705;" if is_passed else "&#x274c;"
            parts.append(f'<div class="checklist-item"><span class="icon">{icon}</span>{_html_escape(req)}</div>')
        return "\n".join(parts)

    if stype == "chart_bar":
        series = data.get("series", [])
        if not series:
            return "<em>Empty chart</em>"
        max_val = max((s.get("value", 0) for s in series), default=1) or 1
        parts = ['<div class="bar">']
        for s in series[:15]:
            name = s.get("name", "")
            val = s.get("value", 0)
            pct = (val / max_val) * 100 if max_val else 0
            parts.append(f'<div class="bar-col" style="height:{max(pct, 3):.0f}%;" title="{_html_escape(name)}: {val}"><span class="bar-label">{_html_escape(name)}</span></div>')
        parts.append("</div>")
        return "\n".join(parts)

    if stype == "chart_pie":
        slices = data.get("slices", [])
        if not slices:
            return "<em>Empty chart</em>"
        total_val = sum(s.get("value", 0) for s in slices) or 1
        parts = ['<ul class="pie-list">']
        for i, s in enumerate(slices):
            name = s.get("name", "")
            val = s.get("value", 0)
            pct = (val / total_val) * 100
            color = PIE_COLORS[i % len(PIE_COLORS)]
            parts.append(f'<li><span class="dot" style="background:{color};"></span>{_html_escape(name)}: {val} ({pct:.1f}%)</li>')
        parts.append("</ul>")
        return "\n".join(parts)

    if stype == "chart_line":
        series = data.get("series", [])
        if not series:
            return "<em>Empty chart</em>"
        parts = ["<table><thead><tr><th>X</th><th>Y</th></tr></thead><tbody>"]
        for s in series[:15]:
            parts.append(f'<tr><td>{_html_escape(str(s.get("x", "")))}</td><td>{_html_escape(str(s.get("y", "")))}</td></tr>')
        parts.append("</tbody></table>")
        return "\n".join(parts)

    if stype == "timeline":
        events = data.get("events", [])
        if not events:
            return "<em>Empty timeline</em>"
        parts = ["<ul>"]
        for e in events:
            date = e.get("date", "")
            title = e.get("title", "")
            desc = e.get("description", "")
            parts.append(f"<li><strong>{_html_escape(date)}</strong> — {_html_escape(title)}{f': {_html_escape(desc)}' if desc else ''}</li>")
        parts.append("</ul>")
        return "\n".join(parts)

    if stype == "citation":
        entries = data.get("entries", [])
        if not entries:
            return "<em>Empty citations</em>"
        parts = ["<ol>"]
        for e in entries:
            formatted = e.get("formatted", str(e))
            parts.append(f"<li>{_html_escape(formatted)}</li>")
        parts.append("</ol>")
        return "\n".join(parts)

    # Fallback: JSON dump
    return f'<pre>{_html_escape(json.dumps(data, indent=2, default=str)[:2000])}</pre>'


def extract_structured_sections(
    checkpoint_state: Dict[str, Any],
    workflow_name: str,
) -> Optional[List[Dict[str, Any]]]:
    """Extract structured_sections from checkpoint_state.

    Args:
        checkpoint_state: The full checkpoint_state dict from execution.
        workflow_name: The workflow name to look up generator step names.

    Returns:
        List of section dicts, or None if not found.
    """
    step_names = GENERATOR_STEPS.get(workflow_name, [])

    for step_name in step_names:
        step_data = checkpoint_state.get(step_name)
        if step_data and isinstance(step_data, dict):
            sections = step_data.get("structured_sections")
            if sections and isinstance(sections, list):
                return sections

    # Fallback: scan all checkpoint keys for structured_sections
    for key, value in checkpoint_state.items():
        if isinstance(value, dict):
            sections = value.get("structured_sections")
            if sections and isinstance(sections, list):
                return sections

    return None


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------
class WorkflowResultTestAgent:
    """E2E test agent validating structured output quality across all workflows."""

    def __init__(
        self,
        base_url: str,
        env: str,
        vertical_filter: Optional[str] = None,
        workflow_filter: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.vertical_filter = vertical_filter
        self.workflow_filter = workflow_filter
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.doc_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()
        # Track which docs we've already uploaded (by doc_name)
        self._uploaded_docs: Dict[str, str] = {}  # doc_name → doc_id
        # Store actual sections per workflow for HTML report
        self._workflow_sections: Dict[str, List[Dict[str, Any]]] = {}

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a proof entry."""
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        }
        if data is not None:
            entry["data"] = data
        self.results.append(entry)

        icon = {"PASS": "\u2705", "FAIL": "\u274c", "SKIP": "\u26a0\ufe0f"}.get(status, "?")
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status}] {step}")
        log.info(f"     {summary}")
        if data:
            log.info(f"{THIN_SEP}")
            # Truncate proof data display
            text = pretty(data)
            if len(text) > 800:
                text = text[:800] + "\n  ... (truncated)"
            log.info(f"   PROOF:\n{text}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, quiet: bool = False) -> bool:
        """Login and store JWT token."""
        if not quiet:
            log.info(f"\n{'#' * 72}")
            log.info("STEP 0: Authenticate")
            log.info('#' * 72)

        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError:
            if not quiet:
                self.proof("auth", "FAIL", f"Cannot connect to {self.base_url}")
            return False

        if resp.status_code != 200:
            if not quiet:
                self.proof("auth", "FAIL", f"Login failed: HTTP {resp.status_code}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
        if me_resp.status_code == 200:
            me = me_resp.json()
            self.org_id = me.get("organization_id") or me.get("org_id")
        else:
            if not quiet:
                self.proof("auth", "FAIL", f"/me failed: HTTP {me_resp.status_code}")
            return False

        if not quiet:
            self.proof("auth", "PASS", f"Authenticated org_id={self.org_id}", {
                "org_id": self.org_id,
            })
        return True

    def _reauth_if_needed(self, resp: requests.Response) -> bool:
        """If response is 401, re-authenticate silently."""
        if resp.status_code == 401:
            log.info("    Token expired, re-authenticating...")
            return self.authenticate(quiet=True)
        return False

    # ------------------------------------------------------------------
    # Upload document (with caching — same doc reused across workflows)
    # ------------------------------------------------------------------

    def upload_document(self, doc_name: str, doc_content: str) -> Optional[str]:
        """Upload a test document. Returns doc_id. Reuses if already uploaded."""
        if doc_name in self._uploaded_docs:
            return self._uploaded_docs[doc_name]

        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        doc_content = doc_content + f"\n\n[Test Run: {uuid.uuid4()}]"
        files = {
            "file": (doc_name, doc_content.encode("utf-8"), "text/plain"),
        }

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents",
                    files=files,
                )
            except requests.ConnectionError as e:
                log.error(f"    Upload connection error: {e}")
                return None

            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue
            break

        if resp.status_code not in (200, 201):
            log.error(f"    Upload failed: HTTP {resp.status_code}: {resp.text[:200]}")
            return None

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        if not doc_id:
            log.error(f"    No document ID in response: {data}")
            return None

        self._uploaded_docs[doc_name] = doc_id
        self.doc_ids.append(doc_id)
        log.info(f"    Uploaded {doc_name} → doc_id={doc_id}")
        return doc_id

    # ------------------------------------------------------------------
    # Execute + poll workflow
    # ------------------------------------------------------------------

    def execute_and_poll(
        self, workflow_name: str, query: str, doc_id: str, timeout: int = 180
    ) -> Optional[Dict[str, Any]]:
        """Execute a workflow and poll until complete.

        Args:
            workflow_name: The pre-built workflow name.
            query: User query for the workflow.
            doc_id: Document ID to process.
            timeout: Max poll time in seconds.

        Returns:
            Full execution response dict, or None on failure.
        """
        payload = {
            "query": query,
            "workflow_name": workflow_name,
            "document_ids": [doc_id],
            "output_format": "structured_json",
        }

        # Submit execution
        for attempt in range(6):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/execute",
                    json=payload,
                )
            except requests.ConnectionError as e:
                log.error(f"    Execute connection error: {e}")
                return None

            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue

            if resp.status_code == 429 and attempt < 5:
                wait = 10 * (attempt + 1)
                log.info(f"    429 concurrency limit, retrying in {wait}s (attempt {attempt + 1}/5)")
                time.sleep(wait)
                continue
            break

        if resp.status_code != 202:
            log.error(f"    Execute failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None

        data = resp.json()
        exec_id = data.get("execution_id")
        if not exec_id:
            log.error(f"    No execution_id in response: {data}")
            return None

        log.info(f"    execution_id={exec_id}, polling...")

        # Poll until terminal state
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{exec_id}"
                )
            except requests.ConnectionError:
                time.sleep(3)
                continue

            if resp.status_code == 401:
                self._reauth_if_needed(resp)
                time.sleep(1)
                continue

            if resp.status_code != 200:
                time.sleep(3)
                continue

            data = resp.json()
            status = data.get("status", "")
            steps_done = data.get("steps_completed", "?")
            steps_total = data.get("steps_total", "?")
            log.info(f"    [{workflow_name}] status={status} steps={steps_done}/{steps_total}")

            if status in ("completed", "failed", "cancelled"):
                return data

            time.sleep(3)

        log.error(f"    Timeout after {timeout}s for {workflow_name}")
        return None

    # ------------------------------------------------------------------
    # Run single workflow test
    # ------------------------------------------------------------------

    def run_workflow_test(self, workflow_name: str, index: int, total: int) -> bool:
        """Run a single workflow test and validate output quality.

        Args:
            workflow_name: The workflow to test.
            index: 1-based index for display.
            total: Total tests for display.

        Returns:
            True if all quality checks pass.
        """
        config = WORKFLOW_CONFIGS[workflow_name]
        vertical = config["vertical"]
        query = config["query"]
        doc_content = config["doc"]
        doc_name = config["doc_name"]

        log.info(f"\n{'#' * 72}")
        log.info(f"  TEST {index}/{total}: {vertical}/{workflow_name}")
        log.info(f"{'#' * 72}")

        t0 = time.time()

        # 1. Upload document (cached per doc_name)
        doc_id = self.upload_document(doc_name, doc_content)
        if not doc_id:
            self.proof(f"{vertical}/{workflow_name}", "FAIL", "Document upload failed")
            return False

        # Wait for processing on first upload only
        if len(self._uploaded_docs) == len(set(c["doc_name"] for c in WORKFLOW_CONFIGS.values() if c["doc_name"] == doc_name)):
            pass  # Already waited
        time.sleep(2)  # Small buffer between executions

        # 2. Execute workflow
        execution = self.execute_and_poll(workflow_name, query, doc_id)
        if not execution:
            self.proof(f"{vertical}/{workflow_name}", "FAIL", "Execution failed or timed out")
            return False

        status = execution.get("status")
        exec_time_ms = execution.get("execution_time_ms")

        if status != "completed":
            self.proof(
                f"{vertical}/{workflow_name}",
                "FAIL",
                f"Execution {status}: {execution.get('error_message', 'unknown')}",
                {"status": status, "error_message": execution.get("error_message")},
            )
            return False

        # 3. Extract structured sections
        checkpoint = execution.get("checkpoint_state") or {}
        sections = extract_structured_sections(checkpoint, workflow_name)

        if not sections:
            self.proof(
                f"{vertical}/{workflow_name}",
                "FAIL",
                f"No structured_sections in checkpoint. Keys: {list(checkpoint.keys())}",
                {"checkpoint_keys": list(checkpoint.keys())},
            )
            return False

        # Store sections for HTML report
        self._workflow_sections[f"{vertical}/{workflow_name}"] = sections

        # 4. Validate every section
        all_issues: List[str] = []
        section_summary: List[Dict[str, Any]] = []

        for section in sections:
            issues = validate_section(section)
            all_issues.extend(issues)
            section_summary.append({
                "type": section.get("type"),
                "title": section.get("title"),
                "issues": issues,
                "ok": len(issues) == 0,
            })

        elapsed_ms = int((time.time() - t0) * 1000)
        section_types = [s.get("type") for s in sections]
        unique_types = sorted(set(section_types))
        clean_count = sum(1 for s in section_summary if s["ok"])

        if not all_issues:
            self.proof(
                f"{vertical}/{workflow_name}",
                "PASS",
                f"{len(sections)} sections, {len(unique_types)} types, "
                f"all clean. exec={exec_time_ms}ms, total={elapsed_ms}ms",
                {
                    "section_count": len(sections),
                    "section_types": unique_types,
                    "execution_time_ms": exec_time_ms,
                    "total_time_ms": elapsed_ms,
                },
            )
            return True
        else:
            self.proof(
                f"{vertical}/{workflow_name}",
                "FAIL",
                f"{len(sections)} sections, {clean_count}/{len(sections)} clean, "
                f"{len(all_issues)} issues. exec={exec_time_ms}ms",
                {
                    "section_count": len(sections),
                    "clean_sections": clean_count,
                    "issue_count": len(all_issues),
                    "issues": all_issues[:20],  # Cap at 20
                    "section_types": unique_types,
                    "execution_time_ms": exec_time_ms,
                    "sections_with_issues": [
                        s for s in section_summary if not s["ok"]
                    ],
                },
            )
            return False

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete all uploaded test documents."""
        log.info(f"\n  Cleaning up {len(self.doc_ids)} uploaded documents...")
        for doc_id in self.doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Summary + Report
    # ------------------------------------------------------------------

    def print_summary(self) -> bool:
        """Print summary and save JSON report. Returns True if all passed."""
        elapsed = time.time() - self.start_time

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        skipped = sum(1 for r in self.results if r["status"] == "SKIP")
        total = len(self.results)

        log.info(f"\n\n{'=' * 72}")
        log.info("WORKFLOW RESULT QUALITY TEST SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment:  {self.env}")
        log.info(f"  Total steps:  {total}")
        log.info(f"  \u2705 PASS:       {passed}")
        log.info(f"  \u274c FAIL:       {failed}")
        log.info(f"  \u26a0\ufe0f  SKIP:       {skipped}")
        log.info(f"  Duration:     {elapsed:.1f}s")

        # Group by vertical
        vertical_stats: Dict[str, Dict[str, int]] = {}
        for r in self.results:
            step = r["step"]
            if "/" in step and step != "auth":
                vertical = step.split("/")[0]
                if vertical not in vertical_stats:
                    vertical_stats[vertical] = {"pass": 0, "fail": 0}
                if r["status"] == "PASS":
                    vertical_stats[vertical]["pass"] += 1
                elif r["status"] == "FAIL":
                    vertical_stats[vertical]["fail"] += 1

        if vertical_stats:
            log.info(f"\n  By vertical:")
            for v, stats in sorted(vertical_stats.items()):
                total_v = stats["pass"] + stats["fail"]
                log.info(f"    {v}: {stats['pass']}/{total_v} passed")

        # List failures
        failures = [r for r in self.results if r["status"] == "FAIL"]
        if failures:
            log.info(f"\n  Failures:")
            for r in failures:
                log.info(f"    \u274c {r['step']}: {r['summary'][:100]}")

        log.info(f"\n{'=' * 72}")

        # Save report
        report = {
            "agent": "workflow_result_quality",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "duration_s": round(elapsed, 1),
            "summary": {
                "total": total,
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
            },
            "vertical_stats": vertical_stats,
            "results": self.results,
        }

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"workflow_result_report_{self.env}_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"  Report saved: {report_path}")

        # Generate HTML report with rendered sections
        html_path = self.generate_html_report(ts, elapsed, vertical_stats)
        log.info(f"  HTML report: {html_path}")

        return failed == 0

    # ------------------------------------------------------------------
    # HTML Report Generation
    # ------------------------------------------------------------------

    def generate_html_report(
        self, ts: str, elapsed: float, vertical_stats: Dict[str, Dict[str, int]]
    ) -> str:
        """Generate an HTML report showing each workflow's rendered sections.

        Args:
            ts: Timestamp string for filename.
            elapsed: Total elapsed time in seconds.
            vertical_stats: Pass/fail counts per vertical.

        Returns:
            Path to the generated HTML file.
        """
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = passed + failed

        html_parts: List[str] = []
        html_parts.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Workflow Result Quality Report — {self.env} — {ts}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 8px; }}
  h2 {{ font-size: 22px; font-weight: 600; margin: 32px 0 16px; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }}
  h3 {{ font-size: 18px; font-weight: 600; margin: 16px 0 8px; }}
  .meta {{ color: #64748b; font-size: 14px; margin-bottom: 24px; }}
  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 16px; margin: 24px 0; }}
  .card {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); text-align: center; }}
  .card .num {{ font-size: 36px; font-weight: 700; }}
  .card .label {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
  .card.pass .num {{ color: #16a34a; }}
  .card.fail .num {{ color: #dc2626; }}
  .card.total .num {{ color: #2563eb; }}
  .card.time .num {{ color: #7c3aed; font-size: 24px; }}
  .toc {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 24px 0; }}
  .toc a {{ color: #2563eb; text-decoration: none; display: inline-block; margin: 4px 8px; }}
  .toc a:hover {{ text-decoration: underline; }}
  .toc a.pass::before {{ content: '\\2705 '; }}
  .toc a.fail::before {{ content: '\\274c '; }}
  .workflow-card {{ background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 16px 0; }}
  .workflow-card.pass {{ border-left: 4px solid #16a34a; }}
  .workflow-card.fail {{ border-left: 4px solid #dc2626; }}
  .wf-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }}
  .wf-title {{ font-size: 20px; font-weight: 600; }}
  .badge {{ padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .section-grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
  .section {{ border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; }}
  .section-header {{ background: #f1f5f9; padding: 10px 16px; display: flex; justify-content: space-between; align-items: center; }}
  .section-type {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; background: #dbeafe; color: #1e40af; }}
  .section-type.chart {{ background: #f3e8ff; color: #6b21a8; }}
  .section-type.alert {{ background: #fef3c7; color: #92400e; }}
  .section-type.metric {{ background: #d1fae5; color: #065f46; }}
  .section-type.checklist {{ background: #ede9fe; color: #5b21b6; }}
  .section-body {{ padding: 12px 16px; font-size: 14px; }}
  .section-body pre {{ background: #f8fafc; padding: 8px; border-radius: 4px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; }}
  .kv-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }}
  .kv-item {{ display: flex; flex-direction: column; }}
  .kv-label {{ font-size: 12px; color: #64748b; font-weight: 500; }}
  .kv-value {{ font-size: 14px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 8px; border-bottom: 2px solid #e2e8f0; }}
  td {{ padding: 8px; border-bottom: 1px solid #f1f5f9; }}
  tr:nth-child(even) td {{ background: #fafbfc; }}
  .metric-box {{ text-align: center; padding: 16px; }}
  .metric-value {{ font-size: 32px; font-weight: 700; color: #2563eb; }}
  .metric-label {{ font-size: 14px; color: #64748b; margin-top: 4px; }}
  .alert-box {{ padding: 12px 16px; border-radius: 8px; }}
  .alert-info {{ background: #dbeafe; color: #1e40af; }}
  .alert-warning {{ background: #fef3c7; color: #92400e; }}
  .alert-error {{ background: #fee2e2; color: #991b1b; }}
  .alert-success {{ background: #dcfce7; color: #166534; }}
  .checklist-item {{ display: flex; align-items: center; padding: 6px 0; }}
  .checklist-item .icon {{ margin-right: 8px; font-size: 16px; }}
  .issue-tag {{ background: #fee2e2; color: #991b1b; font-size: 11px; padding: 2px 6px; border-radius: 4px; margin-left: 8px; }}
  .bar {{ display: flex; align-items: flex-end; gap: 4px; height: 120px; padding: 8px; }}
  .bar-col {{ flex: 1; background: #3b82f6; border-radius: 4px 4px 0 0; min-height: 4px; position: relative; }}
  .bar-col .bar-label {{ position: absolute; bottom: -20px; font-size: 10px; white-space: nowrap; text-align: center; width: 100%; }}
  .pie-list {{ list-style: none; }}
  .pie-list li {{ padding: 4px 0; display: flex; align-items: center; }}
  .pie-list .dot {{ width: 12px; height: 12px; border-radius: 50%; margin-right: 8px; flex-shrink: 0; }}
  .issues-list {{ margin-top: 12px; padding: 12px; background: #fef2f2; border-radius: 8px; }}
  .issues-list li {{ color: #dc2626; font-size: 13px; margin: 4px 0; }}
</style>
</head>
<body>
<div class="container">
<h1>Workflow Result Quality Report</h1>
<div class="meta">Environment: <strong>{self.env}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Duration: {elapsed:.1f}s</div>

<div class="summary-cards">
  <div class="card total"><div class="num">{total}</div><div class="label">Total Workflows</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="label">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="label">Failed</div></div>
  <div class="card time"><div class="num">{elapsed:.0f}s</div><div class="label">Duration</div></div>
</div>
""")

        # Table of contents
        html_parts.append('<div class="toc"><h3>Workflow Index</h3>')
        for key in sorted(self._workflow_sections.keys()):
            status_class = "pass"
            for r in self.results:
                if r["step"] == key:
                    status_class = "pass" if r["status"] == "PASS" else "fail"
                    break
            anchor = key.replace("/", "-")
            html_parts.append(f'<a href="#{anchor}" class="{status_class}">{key}</a>')
        # Also include workflows that failed before section extraction
        for r in self.results:
            if r["step"] != "auth" and "/" in r["step"] and r["step"] not in self._workflow_sections:
                anchor = r["step"].replace("/", "-")
                html_parts.append(f'<a href="#{anchor}" class="fail">{r["step"]}</a>')
        html_parts.append("</div>")

        # Render each workflow
        for key in sorted(self._workflow_sections.keys()):
            sections = self._workflow_sections[key]
            anchor = key.replace("/", "-")

            # Find status
            status_class = "pass"
            issues_for_wf: List[str] = []
            for r in self.results:
                if r["step"] == key:
                    status_class = "pass" if r["status"] == "PASS" else "fail"
                    if r.get("data") and "issues" in r["data"]:
                        issues_for_wf = r["data"]["issues"]
                    break

            html_parts.append(f'<div class="workflow-card {status_class}" id="{anchor}">')
            html_parts.append(f'<div class="wf-header">')
            html_parts.append(f'<div class="wf-title">{key}</div>')
            badge_text = "PASS" if status_class == "pass" else "FAIL"
            html_parts.append(f'<span class="badge {status_class}">{badge_text} — {len(sections)} sections</span>')
            html_parts.append("</div>")

            if issues_for_wf:
                html_parts.append('<ul class="issues-list">')
                for issue in issues_for_wf[:10]:
                    html_parts.append(f"<li>{_html_escape(issue)}</li>")
                html_parts.append("</ul>")

            html_parts.append('<div class="section-grid">')

            for section in sections:
                stype = section.get("type", "unknown")
                title = section.get("title", "Untitled")
                data = section.get("data", {})
                issues = validate_section(section)

                type_class = ""
                if stype.startswith("chart"):
                    type_class = " chart"
                elif stype == "alert":
                    type_class = " alert"
                elif stype == "metric":
                    type_class = " metric"
                elif stype == "checklist":
                    type_class = " checklist"

                html_parts.append('<div class="section">')
                html_parts.append(f'<div class="section-header">')
                html_parts.append(f'<strong>{_html_escape(title)}</strong>')
                issue_tag = f'<span class="issue-tag">{len(issues)} issues</span>' if issues else ""
                html_parts.append(f'<span class="section-type{type_class}">{stype}</span>{issue_tag}')
                html_parts.append("</div>")
                html_parts.append('<div class="section-body">')

                html_parts.append(_render_section_html(stype, data))

                html_parts.append("</div></div>")

            html_parts.append("</div></div>")

        # Failed workflows without sections
        for r in self.results:
            if r["step"] != "auth" and "/" in r["step"] and r["step"] not in self._workflow_sections:
                anchor = r["step"].replace("/", "-")
                html_parts.append(f'<div class="workflow-card fail" id="{anchor}">')
                html_parts.append(f'<div class="wf-header"><div class="wf-title">{r["step"]}</div>')
                html_parts.append(f'<span class="badge fail">FAIL</span></div>')
                html_parts.append(f'<p>{_html_escape(r["summary"])}</p></div>')

        html_parts.append("</div></body></html>")

        html_path = f"workflow_result_report_{self.env}_{ts}.html"
        with open(html_path, "w") as f:
            f.write("\n".join(html_parts))
        return html_path

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run all workflow tests."""
        # 1. Authenticate
        if not self.authenticate():
            self.print_summary()
            return False

        # 2. Determine which workflows to test
        workflows_to_test: List[str] = []

        if self.workflow_filter:
            if self.workflow_filter in WORKFLOW_CONFIGS:
                workflows_to_test = [self.workflow_filter]
            else:
                log.error(f"Unknown workflow: {self.workflow_filter}")
                log.info(f"Available: {sorted(WORKFLOW_CONFIGS.keys())}")
                return False
        elif self.vertical_filter:
            workflows_to_test = [
                name for name, cfg in WORKFLOW_CONFIGS.items()
                if cfg["vertical"] == self.vertical_filter
            ]
            if not workflows_to_test:
                log.error(f"No workflows for vertical: {self.vertical_filter}")
                return False
        else:
            workflows_to_test = list(WORKFLOW_CONFIGS.keys())

        log.info(f"\n  Testing {len(workflows_to_test)} workflows: {workflows_to_test}")

        # 3. Upload documents first (one per vertical doc)
        log.info(f"\n{'#' * 72}")
        log.info("UPLOADING TEST DOCUMENTS")
        log.info('#' * 72)

        doc_names_needed = set(
            WORKFLOW_CONFIGS[wf]["doc_name"] for wf in workflows_to_test
        )
        for doc_name in sorted(doc_names_needed):
            # Find matching doc content
            for wf in workflows_to_test:
                if WORKFLOW_CONFIGS[wf]["doc_name"] == doc_name:
                    doc_id = self.upload_document(doc_name, WORKFLOW_CONFIGS[wf]["doc"])
                    if not doc_id:
                        self.proof(f"upload/{doc_name}", "FAIL", "Upload failed")
                    break

        # Wait for document processing
        log.info("  Waiting 10s for document processing...")
        time.sleep(10)

        # 4. Run each workflow test
        total = len(workflows_to_test)
        for i, wf_name in enumerate(workflows_to_test, 1):
            self.run_workflow_test(wf_name, i, total)

        # 5. Cleanup + Summary
        self.cleanup()
        return self.print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai — Workflow Result Quality E2E Testing Agent"
    )
    parser.add_argument(
        "--env",
        choices=["local", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    parser.add_argument(
        "--vertical",
        type=str,
        default=None,
        help="Test only this vertical (healthcare, personal, real_estate, research)",
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default=None,
        help="Test only this workflow (e.g. invoice_processor)",
    )
    args = parser.parse_args()

    # Load env
    load_env_file("backend/.env")

    if args.env == "local":
        base_url = os.environ.get("TEST_LOCAL_URL", "http://localhost:8001")
    else:
        base_url = os.environ.get(
            "TEST_PROD_URL",
            "https://api.example.com",
        )

    log.info(f"\n{SEPARATOR}")
    log.info("Leepi.ai — Workflow Result Quality E2E Testing Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Base URL:    {base_url}")
    log.info(f"  Vertical:    {args.vertical or 'all'}")
    log.info(f"  Workflow:    {args.workflow or 'all'}")
    log.info(SEPARATOR)

    agent = WorkflowResultTestAgent(
        base_url=base_url,
        env=args.env,
        vertical_filter=args.vertical,
        workflow_filter=args.workflow,
    )

    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
