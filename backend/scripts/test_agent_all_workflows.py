#!/usr/bin/env python3
"""
Leepi.ai — All-Workflows E2E Testing Agent (Structured JSON Validation)

Tests ALL 25 workflows with real LLM output and validates structured_json
section types against expected patterns. Each workflow is executed with
domain-appropriate synthetic documents. The test validates:
  - format == "structured_json"
  - structured_sections is a non-empty list
  - Section count meets minimum threshold
  - Expected section types appear in output
  - Required data keys per section type are present

Usage:
    python backend/scripts/test_agent_all_workflows.py --env local
    python backend/scripts/test_agent_all_workflows.py --env local --workflow diagnosis_coder
    python backend/scripts/test_agent_all_workflows.py --env local --vertical healthcare
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional
from datetime import datetime

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("AllWorkflowsAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Required data keys per section type — validated structurally
# ---------------------------------------------------------------------------

REQUIRED_DATA_KEYS: Dict[str, List[str]] = {
    "header": ["content"],
    "text": ["content"],
    "key_value": ["items"],
    "table": ["headers", "rows"],
    "metric": ["value", "label"],
    "list": ["items"],
    "alert": ["variant", "message"],
    "checklist": ["items"],
    "timeline": ["events"],
    "flashcard": ["cards"],
    "quiz": ["questions"],
    "citation": ["entries"],
}

# ---------------------------------------------------------------------------
# Workflow patterns — expected output structure for ALL 25 workflows
# ---------------------------------------------------------------------------

WORKFLOW_PATTERNS: Dict[str, Dict[str, Any]] = {
    # Healthcare (5)
    "patient_summary": {
        "vertical": "healthcare",
        "generator_step": "generate_summary",
        "expected_section_types": [],
        "min_sections": 2,
        "query": "Generate a patient summary from the discharge records",
    },
    "diagnosis_coder": {
        "vertical": "healthcare",
        "generator_step": "generate_report",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract diagnoses and findings, match ICD-10 codes, generate coding report",
    },
    "lab_interpreter": {
        "vertical": "healthcare",
        "generator_step": "generate_interpretation",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Interpret lab results with reference ranges and clinical significance",
    },
    "discharge_planner": {
        "vertical": "healthcare",
        "generator_step": "generate_plan",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Generate discharge planning checklist from patient records",
    },
    "medication_review": {
        "vertical": "healthcare",
        "generator_step": "generate_review",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract medications and cross-reference for interactions",
    },

    # Real Estate (5)
    "lease_analyzer": {
        "vertical": "real_estate",
        "generator_step": "generate_lease_summary",
        "alt_generator_step": "flag_lease_issues",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Analyze lease agreement terms, check standard clauses, flag any issues",
        "doc_index": [0],
    },
    "contract_review": {
        "vertical": "real_estate",
        "generator_step": "generate_summary",
        "alt_generator_step": "flag_review",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Review purchase contract terms, check completeness, generate review summary",
        "doc_index": [1],
    },
    "closing_checklist": {
        "vertical": "real_estate",
        "generator_step": "generate_closing_summary",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Validate closing documents are complete and generate closing summary",
    },
    "property_appraisal": {
        "vertical": "real_estate",
        "generator_step": "generate_appraisal_report",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract property details and generate appraisal summary report",
    },
    "title_search": {
        "vertical": "real_estate",
        "generator_step": "generate_title_report",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract title information, identify liens and encumbrances",
    },

    # Personal (5)
    "invoice_processor": {
        "vertical": "personal",
        "generator_step": "generate_payment_summary",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Process invoice INV-2026-0847 and generate payment summary",
    },
    "budget_planner": {
        "vertical": "personal",
        "generator_step": "generate_budget",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract financial data and generate budget plan",
    },
    "receipt_organizer": {
        "vertical": "personal",
        "generator_step": "generate_expense_report",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract receipt data and categorize expenses",
    },
    "resume_analyzer": {
        "vertical": "personal",
        "generator_step": "generate_profile",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract resume sections and generate structured profile summary",
    },
    "tax_prep": {
        "vertical": "personal",
        "generator_step": "generate_summary",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract income and deductions from tax documents",
    },

    # Research (5)
    "literature_review": {
        "vertical": "research",
        "generator_step": "synthesize_review",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Review research methodology and key findings on the topic",
    },
    "patent_analyzer": {
        "vertical": "research",
        "generator_step": "generate_patent_analysis",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract patent claims and generate analysis",
    },
    "data_extraction": {
        "vertical": "research",
        "generator_step": "generate_extraction_report",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract structured data tables from research papers",
    },
    "methodology_reviewer": {
        "vertical": "research",
        "generator_step": "generate_review",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract and evaluate research methodology, flag potential issues",
    },
    "grant_analyzer": {
        "vertical": "research",
        "generator_step": "generate_grant_summary",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract grant proposal sections and evaluate against funding criteria",
    },

    # Student (5)
    "study_guide": {
        "vertical": "student",
        "generator_step": "generate_guide",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Generate a study guide from the cell biology material",
    },
    "flashcard_generator": {
        "vertical": "student",
        "generator_step": "generate_flashcards",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Generate flashcards from cell biology material about mitosis and DNA replication",
    },
    "quiz_generator": {
        "vertical": "student",
        "generator_step": "generate_quiz",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Generate quiz questions from the study material with answer keys",
    },
    "essay_outliner": {
        "vertical": "student",
        "generator_step": "generate_outline",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Analyze research sources and generate a structured essay outline",
    },
    "citation_formatter": {
        "vertical": "student",
        "generator_step": "generate_citations",
        "expected_section_types": [],
        "min_sections": 1,
        "query": "Extract bibliographic data from sources and format citations",
    },
}


# ---------------------------------------------------------------------------
# Test Documents — Same synthetic content as test_agent_workflows.py
# ---------------------------------------------------------------------------

DOCUMENTS = {
    "healthcare": [
        {
            "filename": "clinical_discharge_summary.txt",
            "content": """DISCHARGE SUMMARY
Patient: Maria Gonzales
Date of Birth: 1965-03-12
MRN: MRN-2026-12345
Admission Date: 2026-01-10
Discharge Date: 2026-01-15

CHIEF COMPLAINT: Shortness of breath, productive cough for 5 days

HISTORY OF PRESENT ILLNESS:
Ms. Gonzales is a 60-year-old female with a past medical history significant for Type 2 Diabetes Mellitus and Hypertension who presents with a 5-day history of productive cough with yellowish sputum, shortness of breath on exertion, and low-grade fever (100.4F). She reports worsening dyspnea over the past 48 hours. She denies chest pain, hemoptysis, or recent travel. Her blood glucose levels have been poorly controlled over the past month with readings ranging from 180-250 mg/dL. She takes Metformin 1000mg twice daily and Lisinopril 20mg daily but reports inconsistent compliance.

REVIEW OF SYSTEMS:
Constitutional: Low-grade fever, fatigue, malaise
Respiratory: Productive cough, dyspnea on exertion, no hemoptysis
Cardiovascular: No chest pain, no palpitations, no edema
Endocrine: Polyuria, polydipsia consistent with hyperglycemia

PHYSICAL EXAMINATION:
Vitals: T 100.4F, BP 148/92 mmHg, HR 88 bpm, RR 22, SpO2 94% on room air
Lungs: Bilateral rhonchi, right lower lobe crackles, no wheezing
Heart: Regular rate and rhythm, no murmurs
Abdomen: Soft, non-tender, non-distended

LABORATORY RESULTS:
- HbA1c: 7.8% (elevated, target < 7.0%)
- Fasting Glucose: 186 mg/dL (HIGH, reference 70-100)
- WBC: 12.4 x10^3/uL (elevated, reference 4.5-11.0)
- Creatinine: 1.2 mg/dL (normal, reference 0.6-1.2)
- BUN: 22 mg/dL (normal, reference 7-20)
- Chest X-ray: Right lower lobe infiltrate consistent with pneumonia

DIAGNOSES:
1. Acute Bronchitis with Pneumonia — ICD-10: J20.9, J18.9
2. Type 2 Diabetes Mellitus, poorly controlled — ICD-10: E11.65
3. Essential Hypertension — ICD-10: I10

MEDICATIONS AT DISCHARGE:
1. Metformin 1000mg PO BID — continue
2. Lisinopril 20mg PO daily — continue
3. Azithromycin 250mg PO daily x 5 days — NEW
4. Albuterol MDI 2 puffs Q4H PRN — NEW
5. Acetaminophen 650mg PO Q6H PRN fever

FOLLOW-UP:
- PCP Dr. Rodriguez in 7 days
- Pulmonology if symptoms not improved in 10 days
- Repeat HbA1c in 3 months
- Diabetic education referral placed

ASSESSMENT AND PLAN:
Patient is being discharged in stable condition with improving respiratory status. Counseled on medication compliance, diabetic diet, and return precautions including worsening dyspnea, high fever, or chest pain.
""",
        },
        {
            "filename": "lab_report_cmp.txt",
            "content": """LABORATORY REPORT
Patient: Maria Gonzales
MRN: MRN-2026-12345
Collection Date: 2026-01-11
Report Date: 2026-01-11

COMPLETE BLOOD COUNT (CBC) WITH DIFFERENTIAL:
WBC:        12.4 x10^3/uL   (H)  Reference: 4.5-11.0
RBC:         4.52 x10^6/uL         Reference: 4.0-5.5
Hemoglobin:  13.1 g/dL             Reference: 12.0-16.0
Hematocrit:  39.2%                 Reference: 36-46
Platelets:   245 x10^3/uL         Reference: 150-400
Neutrophils: 78%              (H)  Reference: 40-70
Lymphocytes: 15%              (L)  Reference: 20-40
Monocytes:   5%                    Reference: 2-8

COMPREHENSIVE METABOLIC PANEL (CMP):
Glucose:      186 mg/dL       (H)  Reference: 70-100
BUN:          22 mg/dL             Reference: 7-20
Creatinine:   1.2 mg/dL           Reference: 0.6-1.2
Sodium:       139 mEq/L           Reference: 136-145
Potassium:    4.1 mEq/L           Reference: 3.5-5.0
Chloride:     101 mEq/L           Reference: 98-106
CO2:          24 mEq/L            Reference: 23-29
Calcium:      9.2 mg/dL           Reference: 8.5-10.5
Total Protein: 7.0 g/dL           Reference: 6.0-8.3
Albumin:      3.8 g/dL            Reference: 3.5-5.5
AST:          28 U/L              Reference: 10-40
ALT:          32 U/L              Reference: 7-56
Alk Phos:     85 U/L              Reference: 44-147

LIPID PANEL:
Total Cholesterol: 242 mg/dL  (H)  Reference: <200
LDL Cholesterol:   158 mg/dL  (H)  Reference: <100
HDL Cholesterol:    42 mg/dL  (L)  Reference: >40
Triglycerides:     210 mg/dL  (H)  Reference: <150

HbA1c: 7.8%                  (H)  Reference: <5.7% (normal), 5.7-6.4% (prediabetes)

INTERPRETATION:
Elevated WBC with neutrophilia suggests active bacterial infection. Elevated glucose and HbA1c confirm poorly controlled Type 2 DM. Dyslipidemia with elevated LDL and triglycerides, low HDL — cardiovascular risk assessment recommended. Renal function normal. Liver enzymes within normal limits.
""",
        },
    ],
    "student": [
        {
            "filename": "cell_biology_chapter.txt",
            "content": """CHAPTER 5: CELL BIOLOGY — Structure, Division, and DNA Replication

5.1 CELL STRUCTURE AND ORGANELLES

The cell is the basic unit of life. All living organisms are composed of one or more cells. Eukaryotic cells contain membrane-bound organelles that carry out specialized functions.

Key Organelles:
- Nucleus: Contains DNA organized into chromosomes. The nuclear envelope has pores that regulate transport of mRNA and proteins. The nucleolus within the nucleus produces ribosomal RNA (rRNA).
- Mitochondria: The powerhouse of the cell. Generates ATP through oxidative phosphorylation. Has its own DNA (mtDNA) inherited maternally. Double membrane structure with cristae that increase surface area.
- Endoplasmic Reticulum (ER): Rough ER (studded with ribosomes) synthesizes proteins destined for secretion or membrane insertion. Smooth ER synthesizes lipids and detoxifies drugs.
- Golgi Apparatus: Modifies, sorts, and packages proteins from the ER into vesicles for transport. Consists of stacked cisternae (flattened membrane sacs).
- Ribosomes: Sites of protein synthesis. Composed of rRNA and proteins. Found free in cytoplasm or bound to rough ER.
- Lysosomes: Contain hydrolytic enzymes for intracellular digestion. Break down worn-out organelles (autophagy), bacteria (phagocytosis), and macromolecules.
- Cell Membrane: Phospholipid bilayer with embedded proteins. Controls what enters and exits the cell. Fluid mosaic model describes its structure.

5.2 MITOSIS — Cell Division for Growth and Repair

Mitosis produces two genetically identical daughter cells from one parent cell. It consists of four main phases:

1. Prophase: Chromatin condenses into visible chromosomes. Each chromosome consists of two sister chromatids joined at the centromere. The mitotic spindle begins to form from centrosomes. The nuclear envelope begins to break down.

2. Metaphase: Chromosomes align along the metaphase plate (cell equator). Spindle fibers from opposite centrosomes attach to kinetochores at each centromere. This alignment ensures equal distribution of genetic material.

3. Anaphase: Sister chromatids separate and move toward opposite poles. Motor proteins walk along spindle microtubules, pulling chromatids apart. The cell elongates as polar microtubules push against each other.

4. Telophase: Chromatids arrive at opposite poles and decondense back into chromatin. Nuclear envelopes reform around each set of chromosomes. Cytokinesis begins — in animal cells via a cleavage furrow, in plant cells via a cell plate.

5.3 MEIOSIS — Cell Division for Reproduction

Meiosis produces four genetically unique haploid cells (gametes) from one diploid cell. It involves TWO rounds of division:

Meiosis I (Reductional Division):
- Prophase I: Homologous chromosomes pair up (synapsis) forming tetrads. Crossing over occurs — segments of DNA are exchanged between homologs, increasing genetic diversity.
- Metaphase I: Tetrads align at the metaphase plate. Independent assortment — each pair orients randomly, creating 2^23 possible combinations in humans.
- Anaphase I: Homologous chromosomes separate (not sister chromatids).
- Telophase I: Two haploid cells form, each with one chromosome from each homologous pair.

5.4 DNA REPLICATION

DNA replication is semiconservative — each new double helix contains one original strand and one newly synthesized strand (proven by Meselson-Stahl experiment, 1958).

Steps:
1. Helicase unwinds the double helix at the origin of replication, creating a replication fork.
2. Single-strand binding proteins (SSBPs) stabilize the separated strands.
3. Primase synthesizes a short RNA primer complementary to the template strand.
4. DNA Polymerase III extends the primer, adding nucleotides in the 5' to 3' direction.
   - Leading strand: synthesized continuously toward the replication fork.
   - Lagging strand: synthesized in short Okazaki fragments away from the fork.
5. DNA Polymerase I replaces RNA primers with DNA.
6. DNA Ligase seals the gaps (nicks) between Okazaki fragments on the lagging strand.

Key Terms: chromatin, centromere, spindle fiber, kinetochore, homologous chromosomes, crossing over, haploid, diploid, replication fork, Okazaki fragments.
""",
        },
        {
            "filename": "industrial_revolution.txt",
            "content": """THE INDUSTRIAL REVOLUTION: Causes, Innovations, and Social Impact (1760-1840)

INTRODUCTION
The Industrial Revolution was a period of rapid technological change that transformed agrarian societies in Europe and America into industrial powerhouses.

KEY FIGURES AND INVENTIONS:
1. James Watt (1736-1819): Improved the steam engine in 1769, making it commercially viable.
2. Richard Arkwright (1732-1792): Invented the water frame (1769) for spinning cotton. Built the first water-powered cotton mill at Cromford in 1771.
3. Eli Whitney (1765-1825): Invented the cotton gin (1793). Also pioneered interchangeable parts for muskets.
4. George Stephenson (1781-1848): Built the first public inter-city railway (1830).

CAUSES:
- Agricultural Revolution: New farming techniques increased food supply, freeing labor for factories.
- Access to Resources: Britain had abundant coal and iron ore deposits.
- Colonial Markets: Overseas colonies provided raw materials and markets.
- Financial Systems: Development of banking and joint-stock companies.

SOCIAL CONSEQUENCES:
- Urbanization: Massive rural-to-urban migration. Manchester grew from 25,000 (1772) to 303,000 (1850).
- Working Conditions: 14-16 hour workdays, child labor, dangerous machinery.
- Reform Movements: Factory Acts (1833, 1844) limited child labor. Trade unions formed.

REFERENCES:
Author: Thompson, E.P. Title: "The Making of the English Working Class". Publisher: Vintage Books. Year: 1963. ISBN: 978-0394703220.
Author: Hobsbawm, Eric. Title: "The Age of Revolution: 1789-1848". Publisher: Weidenfeld & Nicolson. Year: 1962.
Author: Mokyr, Joel. Title: "The Lever of Riches: Technological Creativity and Economic Progress". Publisher: Oxford University Press. Year: 1990. ISBN: 978-0195074772.
""",
        },
    ],
    "real_estate": [
        {
            "filename": "residential_lease_agreement.txt",
            "content": """RESIDENTIAL LEASE AGREEMENT

This Lease Agreement ("Lease") is entered into this 1st day of February, 2026.

PARTIES:
Landlord: Robert J. Thompson, residing at 456 Maple Drive, Austin, TX 78701
Tenant: Jennifer K. Martinez, currently residing at 789 Pine Street, Apt 3B, Austin, TX 78702

PROPERTY:
The Landlord hereby leases to the Tenant the residential property located at:
123 Oak Street, Unit A, Austin, TX 78703

TERM:
The lease term shall be twelve (12) months, commencing on March 1, 2026 and ending on February 28, 2027. This lease shall automatically convert to a month-to-month tenancy thereafter unless either party provides 60 days written notice of termination.

RENT:
Monthly rent shall be Two Thousand Four Hundred Dollars ($2,400.00), due on the 1st of each month. Rent received after the 5th of the month will incur a late fee of $120.00 (5% of monthly rent).

SECURITY DEPOSIT:
Tenant shall pay a security deposit of Four Thousand Eight Hundred Dollars ($4,800.00) upon execution of this Lease.

UTILITIES:
Tenant shall be responsible for all utilities including electricity, gas, water, sewer, trash, internet, and cable.

MAINTENANCE AND REPAIRS:
Tenant shall maintain the Premises in clean and sanitary condition. Landlord shall be responsible for structural repairs, plumbing, electrical systems, and HVAC maintenance.

PETS:
One pet (dog or cat) under 40 pounds is permitted with a non-refundable pet deposit of $500.

SUBLETTING:
Tenant shall not sublet the Premises or assign this Lease without prior written consent from the Landlord.

TERMINATION:
Either party may terminate this Lease with 60 days written notice. Early termination by the Tenant shall require payment of two months' rent as an early termination fee.

SIGNATURES:
Landlord: Robert J. Thompson     Date: February 1, 2026
Tenant: Jennifer K. Martinez     Date: February 1, 2026
""",
        },
        {
            "filename": "purchase_contract.txt",
            "content": """RESIDENTIAL PURCHASE AND SALE AGREEMENT

Date: January 20, 2026
Property Address: 742 Evergreen Terrace, Austin, TX 78704

PARTIES:
Buyer: David Chen and Lisa Chen, husband and wife
Seller: Margaret A. Williams, a single woman

PURCHASE PRICE AND TERMS:
The Buyer agrees to purchase the above property for Four Hundred Eighty-Five Thousand Dollars ($485,000.00).

Earnest Money: Buyer shall deposit Fifteen Thousand Dollars ($15,000.00) as earnest money with First Title Company of Texas within 3 business days of mutual acceptance.

FINANCING:
Buyer intends to obtain a conventional mortgage loan for 80% of the purchase price ($388,000). This contract is contingent upon Buyer obtaining loan approval within 30 days.

CONTINGENCIES:
1. Inspection Contingency: Buyer has 10 days to conduct a home inspection.
2. Appraisal Contingency: The property must appraise at or above the purchase price.
3. Financing Contingency: Contract is contingent on Buyer obtaining satisfactory financing within 30 days.
4. Title Contingency: Seller shall provide clear and marketable title.

CLOSING:
Closing shall occur on or before March 15, 2026 at the offices of First Title Company of Texas.

HOA DISCLOSURES:
The property is subject to the Evergreen Heights Homeowners Association. Monthly HOA dues are $185.

SIGNATURES:
Buyer: David Chen                Date: January 20, 2026
Buyer: Lisa Chen                 Date: January 20, 2026
Seller: Margaret A. Williams     Date: January 22, 2026
""",
        },
    ],
    "personal": [
        {
            "filename": "vendor_invoice.txt",
            "content": """INVOICE

From: TechConsult Solutions LLC
      1500 Technology Blvd, Suite 300
      San Francisco, CA 94107
      Tax ID: 94-3456789

Bill To: Leepi.ai Inc.
         200 Innovation Way
         Austin, TX 78701

Invoice Number: INV-2026-0847
Invoice Date: January 15, 2026
Due Date: February 14, 2026
Payment Terms: Net 30

DESCRIPTION                          QUANTITY    UNIT PRICE    AMOUNT
----------------------------------------------------------------------
Software Architecture Consulting       40 hrs     $125.00      $5,000.00
Annual Software License Renewal         1          $1,200.00    $1,200.00
Travel Expenses (Austin visit)          1          $800.00      $800.00

----------------------------------------------------------------------
                                      SUBTOTAL:               $7,000.00
                                      Sales Tax (8.25%):        $577.50
                                      TOTAL DUE:             $7,577.50

Payment Methods:
1. ACH Transfer: First Republic Bank, Routing 321081669, Acct 44556677
2. Check: Payable to TechConsult Solutions LLC
""",
        },
        {
            "filename": "bank_statement.txt",
            "content": """MONTHLY BANK STATEMENT

Account Holder: Sarah J. Anderson
Account Number: ****7892
Statement Period: January 1 - January 31, 2026

BEGINNING BALANCE: $8,245.67

DEPOSITS AND CREDITS:
01/02  Direct Deposit - Employer        $3,850.00
01/16  Direct Deposit - Employer        $3,850.00
01/20  Venmo Transfer In                  $125.00
                          TOTAL CREDITS: $7,825.00

WITHDRAWALS AND DEBITS:
01/01  Rent Payment - Oak Street Apts   $1,800.00
01/03  Grocery Store - HEB              $142.35
01/05  Electric Bill - Austin Energy      $87.50
01/07  Gas Station - Shell                $45.20
01/10  Restaurant - Thai Kitchen          $38.90
01/12  Amazon.com Purchase               $67.99
01/15  Internet - AT&T Fiber             $79.99
01/18  Insurance - State Farm           $145.00
01/22  Grocery Store - Whole Foods      $198.45
01/25  Gym Membership                    $49.99
01/28  Streaming - Netflix+Spotify       $27.98
01/30  Gas Station - Chevron             $52.10
                          TOTAL DEBITS: $2,735.45

ENDING BALANCE: $13,335.22

RESUME OF SARAH J. ANDERSON:
Experience: Senior Software Engineer at TechCorp (2022-present)
Education: BS Computer Science, UT Austin (2018)
Skills: Python, React, AWS, PostgreSQL
Certifications: AWS Solutions Architect, Certified Scrum Master
""",
        },
    ],
    "research": [
        {
            "filename": "mindfulness_study.txt",
            "content": """RESEARCH ARTICLE

Title: Effects of Mindfulness-Based Stress Reduction on Anxiety in Healthcare Workers: A Randomized Controlled Trial

Authors: Chen, L., Martinez, R., & Thompson, K.
Journal: Journal of Occupational Health Psychology, 2026, Vol 41(2), 145-162
DOI: 10.1037/occ0000456

ABSTRACT:
This randomized controlled trial examined the effects of an 8-week Mindfulness-Based Stress Reduction (MBSR) program on anxiety, burnout, and job satisfaction among 120 healthcare workers.

METHODOLOGY:
Design: Randomized controlled trial with parallel groups
Participants: N=120 healthcare workers (nurses=65, physicians=35, allied health=20)
Setting: Three urban hospitals in the southwestern United States
Intervention: 8-week MBSR program (2.5 hours/week group sessions + 45 minutes/day home practice)
Control: Waitlist control with access to standard employee assistance program
Primary Outcome: Generalized Anxiety Disorder-7 (GAD-7) scores at 8 weeks
Secondary Outcomes: Maslach Burnout Inventory (MBI), Job Satisfaction Scale (JSS)
Randomization: Computer-generated, stratified by profession and years of experience

RESULTS:
Baseline characteristics were balanced between groups (p>0.05 for all demographics).
GAD-7 Scores (Mean +/- SD):
  Intervention: Pre 12.4 +/- 3.2, Post 7.1 +/- 2.8 (p<0.001)
  Control:      Pre 12.1 +/- 3.5, Post 11.8 +/- 3.3 (p=0.42)
  Between-group difference: -4.9 points (95% CI: -6.2 to -3.6, p<0.001)
  Effect size: Cohen's d = 0.85 (large)

CONCLUSIONS:
MBSR significantly reduced anxiety symptoms in healthcare workers with a large effect size. Results support implementing workplace mindfulness programs.

DATA TABLE:
| Variable | Intervention (n=60) | Control (n=60) | p-value |
| GAD-7 Pre | 12.4 (3.2) | 12.1 (3.5) | 0.62 |
| GAD-7 Post | 7.1 (2.8) | 11.8 (3.3) | <0.001 |
| MBI-EE Pre | 28.5 (6.1) | 27.9 (5.8) | 0.58 |
| MBI-EE Post | 21.3 (5.2) | 27.1 (5.9) | <0.001 |

PATENT-LIKE CLAIMS (for patent_analyzer testing):
Claim 1: A method for reducing workplace anxiety comprising administering an 8-week mindfulness-based intervention program.
Claim 2: The method of claim 1, wherein the intervention includes weekly group sessions of 2.5 hours duration.
Claim 3: A system for measuring intervention efficacy using GAD-7 scoring at baseline and 8-week endpoints.
""",
        },
        {
            "filename": "grant_proposal.txt",
            "content": """RESEARCH GRANT PROPOSAL

Title: AI-Augmented Literature Review for Evidence Synthesis
Principal Investigator: Dr. Sarah Chen, Associate Professor
Institution: University of Texas at Austin
Department: School of Information
Requested Amount: $450,000 over 3 years

PROJECT SUMMARY:
This project develops AI tools for automated literature review using Retrieval-Augmented Generation (RAG). We propose a system that can process thousands of research papers, extract key findings, synthesize evidence across studies, and generate structured review narratives.

METHODOLOGY:
Phase 1 (Months 1-12): Corpus preparation and baseline RAG system.
Phase 2 (Months 13-24): Domain adaptation and synthesis.
Phase 3 (Months 25-36): User study and deployment.

BUDGET JUSTIFICATION:
- Personnel: 1 PhD student ($35K/yr stipend), 1 postdoc (50% time, $30K/yr)
- Computing: GPU cluster allocation ($25K/yr for A100 training)
- Travel: Conference presentations ($5K/yr)
- Participant compensation: User study ($10K in Year 3)

BROADER IMPACTS:
Democratizes literature review for researchers at under-resourced institutions.
""",
        },
    ],
}


# ---------------------------------------------------------------------------
# All-Workflow Test Agent
# ---------------------------------------------------------------------------

class AllWorkflowTestAgent:
    """E2E integration test agent for ALL 25 workflows with structured_json validation."""

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.vertical_docs: Dict[str, List[str]] = {}
        self.execution_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()

    # ----- Proof / Reporting -----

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
        icon = "PASS" if status == "PASS" else "FAIL" if status == "FAIL" else "SKIP"
        log.info(f"  [{icon}] {step}: {summary}")

    # ----- Auth -----

    def authenticate(self) -> bool:
        """Login and store JWT token."""
        log.info(f"\n{SEPARATOR}")
        log.info("STEP 0: Authenticate")
        log.info(SEPARATOR)

        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError:
            self.proof("auth", "FAIL", f"Cannot connect to {self.base_url} — is Docker running?")
            return False

        if resp.status_code != 200:
            self.proof("auth", "FAIL", f"Login failed: {resp.status_code} {resp.text}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        self.session.headers["Authorization"] = f"Bearer {self.token}"

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.org_id = me.get("organization_id") or me.get("org_id")
        self.proof("auth", "PASS", f"Authenticated as {email}, org_id={self.org_id}")
        return True

    # ----- Document Upload -----

    def _upload_doc(self, filename: str, content: str) -> Optional[str]:
        """Upload a text document, return doc_id or None."""
        files = {"file": (filename, content.encode(), "text/plain")}
        resp = self.session.post(f"{self.base_url}/api/v1/documents/", files=files)
        if resp.status_code not in (200, 201):
            log.warning(f"  Upload failed for {filename}: {resp.status_code}")
            return None
        doc_id = resp.json().get("id")
        return str(doc_id) if doc_id else None

    def _wait_for_processing(self, doc_id: str, timeout: int = 120) -> bool:
        """Poll until document is processed."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            if resp.status_code != 200:
                time.sleep(3)
                continue
            status = resp.json().get("status", "")
            if status in ("completed", "processed", "ready"):
                return True
            if status in ("failed", "error"):
                return False
            time.sleep(3)
        return False

    def upload_all_documents(self):
        """Upload 2 documents per vertical, wait for processing."""
        log.info(f"\n{SEPARATOR}")
        log.info("STEP 1: Upload Documents (5 verticals x 2 docs)")
        log.info(SEPARATOR)

        for vertical, docs in DOCUMENTS.items():
            doc_ids = []
            for doc_info in docs:
                doc_id = self._upload_doc(doc_info["filename"], doc_info["content"])
                if doc_id:
                    doc_ids.append(doc_id)
                    log.info(f"  Uploaded {doc_info['filename']} -> {doc_id}")
                else:
                    self.proof(f"upload_{vertical}", "FAIL", f"Failed to upload {doc_info['filename']}")

            # Wait for processing
            for doc_id in doc_ids:
                processed = self._wait_for_processing(doc_id)
                if not processed:
                    log.warning(f"  Doc {doc_id} processing incomplete (continuing anyway)")

            self.vertical_docs[vertical] = doc_ids
            self.proof(
                f"upload_{vertical}",
                "PASS" if len(doc_ids) == len(docs) else "FAIL",
                f"Uploaded {len(doc_ids)}/{len(docs)} docs: {doc_ids}",
            )

    # ----- Workflow Execution -----

    def _execute_workflow(
        self, workflow_name: str, query: str, doc_ids: List[str],
    ) -> Optional[Dict[str, Any]]:
        """POST /execute, return response body or None."""
        payload: Dict[str, Any] = {
            "query": query,
            "workflow_name": workflow_name,
            "document_ids": doc_ids,
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/execute", json=payload,
            )
        except (requests.ConnectionError, requests.TooManyRedirects) as e:
            return {"_error": 0, "_detail": str(e)}
        if resp.status_code == 202:
            return resp.json()
        return {"_error": resp.status_code, "_detail": resp.text}

    def _poll_execution(self, execution_id: str, timeout: int = 180) -> Optional[Dict[str, Any]]:
        """Poll GET /executions/{id} until terminal state."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            resp = self.session.get(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}"
            )
            if resp.status_code != 200:
                time.sleep(3)
                continue
            data = resp.json()
            status = data.get("status", "")
            if status in ("completed", "failed", "cancelled"):
                return data
            time.sleep(3)
        return None

    # ----- Structured Output Validation -----

    def _validate_structured_sections(
        self,
        test_name: str,
        sections: list,
        pattern: Dict[str, Any],
    ) -> bool:
        """Validate structured_sections against expected pattern.

        Args:
            test_name: Test name prefix for proof entries.
            sections: The structured_sections list from generator output.
            pattern: Workflow pattern from WORKFLOW_PATTERNS.

        Returns:
            True if all validations pass.
        """
        ok = True
        min_sections = pattern.get("min_sections", 1)
        expected_types = pattern.get("expected_section_types", [])

        # Check minimum section count
        if len(sections) >= min_sections:
            self.proof(
                f"{test_name}_section_count",
                "PASS",
                f"{len(sections)} sections (min={min_sections})",
            )
        else:
            self.proof(
                f"{test_name}_section_count",
                "FAIL",
                f"Only {len(sections)} sections (expected >= {min_sections})",
            )
            ok = False

        # Log each section for debugging
        actual_types = []
        for i, section in enumerate(sections):
            s_id = section.get("id", "?")
            s_type = section.get("type", "?")
            s_title = section.get("title", "?")
            s_order = section.get("order", "?")
            actual_types.append(s_type)
            log.info(f"    Section {i}: id={s_id} type={s_type} title={s_title} order={s_order}")

        # Check expected section types appear
        for expected_type in expected_types:
            if expected_type in actual_types:
                self.proof(
                    f"{test_name}_has_{expected_type}",
                    "PASS",
                    f"Section type '{expected_type}' present",
                )
            else:
                self.proof(
                    f"{test_name}_has_{expected_type}",
                    "FAIL",
                    f"Section type '{expected_type}' missing (actual: {actual_types})",
                )
                ok = False

        # Validate required data keys per section type
        for section in sections:
            s_type = section.get("type", "unknown")
            s_data = section.get("data", {})
            required_keys = REQUIRED_DATA_KEYS.get(s_type, [])

            if not isinstance(s_data, dict):
                continue

            for key in required_keys:
                if key not in s_data:
                    self.proof(
                        f"{test_name}_{s_type}_data.{key}",
                        "FAIL",
                        f"Section type '{s_type}' missing data key '{key}'",
                    )
                    ok = False

        return ok

    # ----- Single Workflow Test -----

    def _test_workflow(self, workflow_name: str, pattern: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Execute a single workflow and validate structured_json output.

        Args:
            workflow_name: Name of the workflow to test.
            pattern: Expected output pattern from WORKFLOW_PATTERNS.

        Returns:
            The execution response dict, or None on failure.
        """
        vertical = pattern["vertical"]
        generator_step = pattern["generator_step"]
        alt_generator_step = pattern.get("alt_generator_step")
        query = pattern["query"]

        # Select documents
        all_docs = self.vertical_docs.get(vertical, [])
        doc_index = pattern.get("doc_index")
        if doc_index is not None:
            doc_ids = [all_docs[i] for i in doc_index if i < len(all_docs)]
        else:
            doc_ids = all_docs

        if not doc_ids:
            self.proof(f"{workflow_name}", "SKIP", f"No documents for vertical '{vertical}'")
            return None

        test_name = workflow_name

        log.info(f"\n{THIN_SEP}")
        log.info(f"  Testing: {workflow_name} ({vertical})")
        log.info(THIN_SEP)

        # Execute
        result = self._execute_workflow(workflow_name, query, doc_ids)
        if not result or "_error" in result:
            self.proof(test_name, "FAIL", f"Execute failed: {result}")
            return None

        exec_id = result.get("execution_id")
        if not exec_id:
            self.proof(test_name, "FAIL", f"No execution_id in response: {result}")
            return None

        self.execution_ids.append(exec_id)
        self.proof(f"{test_name}_submit", "PASS", f"HTTP 202, execution_id={exec_id}")

        # Poll
        execution = self._poll_execution(exec_id, timeout=240)
        if not execution:
            self.proof(test_name, "FAIL", f"Timeout waiting for completion (240s)")
            return None

        status = execution.get("status")
        error_msg = execution.get("error_message")
        checkpoint = execution.get("checkpoint_state") or {}
        exec_time = execution.get("execution_time_ms")

        # Status check
        if status != "completed":
            self.proof(f"{test_name}_status", "FAIL", f"status={status}, error={error_msg}")
            return execution
        else:
            self.proof(f"{test_name}_status", "PASS", f"status=completed in {exec_time}ms")

        # Find generator step result (handle dual-generator workflows)
        gen_result = checkpoint.get(generator_step)
        used_step = generator_step
        if not gen_result and alt_generator_step:
            gen_result = checkpoint.get(alt_generator_step)
            used_step = alt_generator_step

        if not gen_result:
            self.proof(
                f"{test_name}_generator_found",
                "FAIL",
                f"Generator step '{generator_step}' not in checkpoint (keys: {list(checkpoint.keys())})",
            )
            return execution

        self.proof(
            f"{test_name}_generator_found",
            "PASS",
            f"Generator step '{used_step}' present with {len(gen_result)} fields",
        )

        if not isinstance(gen_result, dict):
            self.proof(f"{test_name}_generator_type", "FAIL", f"Generator result is not a dict: {type(gen_result)}")
            return execution

        # Validate format == structured_json
        actual_format = gen_result.get("format", "")
        if actual_format == "structured_json":
            self.proof(f"{test_name}_format", "PASS", f"format=structured_json")
        else:
            self.proof(f"{test_name}_format", "FAIL", f"Expected structured_json, got '{actual_format}'")

        # Validate structured_sections exists and is a list
        sections = gen_result.get("structured_sections")
        if isinstance(sections, list) and len(sections) > 0:
            self.proof(
                f"{test_name}_structured_sections",
                "PASS",
                f"structured_sections is list with {len(sections)} items",
            )
        elif isinstance(sections, list):
            self.proof(f"{test_name}_structured_sections", "FAIL", "structured_sections is empty list")
            return execution
        else:
            self.proof(f"{test_name}_structured_sections", "FAIL", f"structured_sections is {type(sections)}")
            return execution

        # Validate content field
        content = gen_result.get("content", "")
        if isinstance(content, str) and len(content) > 0:
            self.proof(f"{test_name}_content", "PASS", f"content length={len(content)}")
        else:
            self.proof(f"{test_name}_content", "FAIL", f"content empty or missing")

        # Validate llm_enhanced
        llm_enhanced = gen_result.get("llm_enhanced")
        if llm_enhanced is True:
            self.proof(f"{test_name}_llm_enhanced", "PASS", "llm_enhanced=True")
        else:
            self.proof(f"{test_name}_llm_enhanced", "FAIL", f"llm_enhanced={llm_enhanced}")

        # Validate structured sections against expected pattern
        self._validate_structured_sections(test_name, sections, pattern)

        return execution

    # ----- Run All Workflows -----

    def test_all_workflows(
        self,
        workflow_filter: Optional[str] = None,
        vertical_filter: Optional[str] = None,
    ):
        """Execute all (or filtered) workflows and validate structured output."""
        log.info(f"\n{SEPARATOR}")
        log.info("STEP 2: Execute & Validate ALL Workflows (structured_json)")
        log.info(SEPARATOR)

        workflows_to_test = {}
        for name, pattern in WORKFLOW_PATTERNS.items():
            if workflow_filter and name != workflow_filter:
                continue
            if vertical_filter and pattern["vertical"] != vertical_filter:
                continue
            workflows_to_test[name] = pattern

        log.info(f"  Testing {len(workflows_to_test)} workflows")

        for name, pattern in workflows_to_test.items():
            self._test_workflow(name, pattern)

    # ----- Cleanup -----

    def cleanup_documents(self):
        """Delete uploaded test documents."""
        log.info(f"\n{SEPARATOR}")
        log.info("CLEANUP: Deleting test documents")
        log.info(SEPARATOR)

        deleted = 0
        for vertical, doc_ids in self.vertical_docs.items():
            for doc_id in doc_ids:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                if resp.status_code in (200, 204):
                    deleted += 1
        log.info(f"  Deleted {deleted} documents")

    # ----- Report -----

    def print_summary(self) -> bool:
        """Print summary report and save JSON."""
        elapsed = time.time() - self.start_time

        log.info(f"\n{SEPARATOR}")
        log.info("FINAL REPORT")
        log.info(SEPARATOR)

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        skipped = sum(1 for r in self.results if r["status"] == "SKIP")
        total = len(self.results)

        log.info(f"  Total assertions: {total}")
        log.info(f"  PASSED: {passed}")
        log.info(f"  FAILED: {failed}")
        log.info(f"  SKIPPED: {skipped}")
        log.info(f"  Elapsed: {elapsed:.1f}s")
        log.info(f"  Workflows executed: {len(self.execution_ids)}")

        # Print failures
        if failed > 0:
            log.info(f"\n  FAILURES:")
            for r in self.results:
                if r["status"] == "FAIL":
                    log.info(f"    - {r['step']}: {r['summary']}")

        # Save JSON report
        report = {
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "total": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "execution_ids": self.execution_ids,
            "results": self.results,
        }
        ts = int(time.time())
        report_path = f"report_all_workflows_{self.env}_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"\n  Report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="All Workflows E2E", env=self.env, base_url=self.base_url, uid=self.org_id or "",
        ).build(results=self.results, output_prefix="all_workflows_report")
        log.info(f"  HTML report: {html_path}")

        return failed == 0

    # ----- Orchestration -----

    def run(
        self,
        workflow: Optional[str] = None,
        vertical: Optional[str] = None,
    ) -> bool:
        """Run all tests or filtered subset."""
        # Auth
        if not self.authenticate():
            self.print_summary()
            return False

        # Upload docs
        self.upload_all_documents()

        # Execute all workflows
        self.test_all_workflows(
            workflow_filter=workflow,
            vertical_filter=vertical,
        )

        # Cleanup
        self.cleanup_documents()

        # Report
        return self.print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="All-Workflows E2E Testing Agent")
    parser.add_argument("--env", choices=["local", "prod"], default="local")
    parser.add_argument("--workflow", type=str, default=None,
                        help="Run only this workflow (e.g., diagnosis_coder)")
    parser.add_argument("--vertical", type=str, default=None,
                        help="Run only workflows in this vertical (e.g., healthcare)")
    args = parser.parse_args()

    # Load env
    if args.env == "local":
        load_env_file("backend/.env")
        base_url = os.environ.get("LOCAL_BASE_URL", "http://localhost:8001")
    else:
        load_env_file("backend/.env.prod")
        base_url = os.environ.get(
            "PROD_BASE_URL",
            "https://api.example.com",
        )

    log.info(f"All-Workflows E2E Agent — env={args.env}, base_url={base_url}")
    if args.workflow:
        log.info(f"Single workflow mode: {args.workflow}")
    if args.vertical:
        log.info(f"Vertical filter: {args.vertical}")

    agent = AllWorkflowTestAgent(base_url, args.env)
    success = agent.run(workflow=args.workflow, vertical=args.vertical)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
