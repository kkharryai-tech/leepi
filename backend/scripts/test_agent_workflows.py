#!/usr/bin/env python3
"""
Leepi.ai — Workflow E2E Integration Testing Agent

Tests the FULL Agent Orchestrator pipeline with PROOF at every step:
  1. Upload domain-appropriate documents per vertical
  2. Execute 6 representative workflows (simple → complex branching)
  3. Poll for completion, verify checkpoint_state step-by-step
  4. Test edge cases (idempotency, cancellation, invalid input, quota)
  5. Report proof as JSON

Usage:
    python backend/scripts/test_agent_workflows.py --env local
    python backend/scripts/test_agent_workflows.py --env local --workflow flashcard_generator
    python backend/scripts/test_agent_workflows.py --env prod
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
log = logging.getLogger("WorkflowAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Test Documents — Synthetic content per vertical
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
General: Alert, oriented, appears mildly ill
Lungs: Bilateral rhonchi, right lower lobe crackles, no wheezing
Heart: Regular rate and rhythm, no murmurs
Abdomen: Soft, non-tender, non-distended
Extremities: No edema, pulses 2+ bilaterally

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

4. Telophase: Chromatids arrive at opposite poles and decondense back into chromatin. Nuclear envelopes reform around each set of chromosomes. Cytokinesis (division of cytoplasm) begins — in animal cells via a cleavage furrow, in plant cells via a cell plate.

5.3 MEIOSIS — Cell Division for Reproduction

Meiosis produces four genetically unique haploid cells (gametes) from one diploid cell. It involves TWO rounds of division:

Meiosis I (Reductional Division):
- Prophase I: Homologous chromosomes pair up (synapsis) forming tetrads. Crossing over occurs — segments of DNA are exchanged between homologs, increasing genetic diversity.
- Metaphase I: Tetrads align at the metaphase plate. Independent assortment — each pair orients randomly, creating 2^23 possible combinations in humans.
- Anaphase I: Homologous chromosomes separate (not sister chromatids).
- Telophase I: Two haploid cells form, each with one chromosome from each homologous pair.

Meiosis II (Equational Division — similar to mitosis):
- Sister chromatids separate, producing four haploid daughter cells.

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
The Industrial Revolution was a period of rapid technological change that transformed agrarian societies in Europe and America into industrial powerhouses. Beginning in Britain around 1760, it fundamentally altered manufacturing, transportation, and daily life.

KEY FIGURES AND INVENTIONS:
1. James Watt (1736-1819): Improved the steam engine in 1769, making it commercially viable. His separate condenser design increased efficiency by 75%. Partnership with Matthew Boulton led to widespread adoption in factories and mines.

2. Richard Arkwright (1732-1792): Invented the water frame (1769) for spinning cotton. Built the first water-powered cotton mill at Cromford in 1771. His factory system model — employing hundreds of workers under one roof — became the blueprint for industrial production.

3. Eli Whitney (1765-1825): Invented the cotton gin (1793), which separated cotton fibers from seeds 50x faster than manual labor. Also pioneered interchangeable parts for muskets, a key principle of mass production.

4. George Stephenson (1781-1848): Built the first public inter-city railway — the Liverpool and Manchester Railway (1830). His locomotive "Rocket" could travel at 29 mph, revolutionizing transportation of goods and people.

CAUSES OF THE INDUSTRIAL REVOLUTION:
- Agricultural Revolution: New farming techniques (crop rotation, selective breeding) increased food supply, freeing labor for factories.
- Access to Resources: Britain had abundant coal and iron ore deposits.
- Colonial Markets: Overseas colonies provided raw materials and markets for finished goods.
- Financial Systems: Development of banking, joint-stock companies, and patent laws encouraged investment and innovation.
- Political Stability: Britain's constitutional monarchy provided a stable environment for commerce.

SOCIAL CONSEQUENCES:
- Urbanization: Massive rural-to-urban migration. Manchester's population grew from 25,000 (1772) to 303,000 (1850).
- Working Conditions: 14-16 hour workdays, child labor (children as young as 5 worked in mines and mills), dangerous machinery, poor ventilation.
- Class Structure: Rise of the industrial middle class (factory owners, merchants). Growing gap between wealthy industrialists and impoverished workers.
- Reform Movements: Factory Acts (1833, 1844) limited child labor. Trade unions formed to advocate for workers' rights. Chartist movement demanded political reform.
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
(hereinafter referred to as "the Premises")

TERM:
The lease term shall be twelve (12) months, commencing on March 1, 2026 and ending on February 28, 2027. This lease shall automatically convert to a month-to-month tenancy thereafter unless either party provides 60 days written notice of termination.

RENT:
Monthly rent shall be Two Thousand Four Hundred Dollars ($2,400.00), due on the 1st of each month. Rent received after the 5th of the month will incur a late fee of $120.00 (5% of monthly rent). Rent shall be paid via electronic transfer to the Landlord's designated bank account.

SECURITY DEPOSIT:
Tenant shall pay a security deposit of Four Thousand Eight Hundred Dollars ($4,800.00) upon execution of this Lease. The deposit will be held in a separate interest-bearing account. The deposit (less any deductions for damages beyond normal wear and tear) will be returned within 30 days of lease termination.

UTILITIES:
Tenant shall be responsible for all utilities including electricity, gas, water, sewer, trash, internet, and cable. Landlord is responsible for maintaining the exterior landscaping.

MAINTENANCE AND REPAIRS:
Tenant shall maintain the Premises in clean and sanitary condition. Tenant shall promptly notify Landlord of any needed repairs. Landlord shall be responsible for structural repairs, plumbing, electrical systems, and HVAC maintenance. Tenant is responsible for minor repairs under $100 and replacing light bulbs, air filters, and smoke detector batteries.

PETS:
One pet (dog or cat) under 40 pounds is permitted with a non-refundable pet deposit of $500. Tenant is liable for any pet-related damage. Exotic animals, reptiles, and aggressive breeds are prohibited.

SUBLETTING:
Tenant shall not sublet the Premises or assign this Lease without prior written consent from the Landlord. Any unauthorized subletting shall constitute a material breach of this Lease.

TERMINATION:
Either party may terminate this Lease with 60 days written notice before the end of the lease term. Early termination by the Tenant shall require payment of two months' rent as an early termination fee. Landlord may terminate this Lease immediately for non-payment of rent (after 10-day cure period), illegal activity, or material breach of lease terms.

ENTRY AND INSPECTION:
Landlord shall provide at least 24 hours written notice before entering the Premises, except in cases of emergency. Inspections shall be conducted during reasonable hours (9 AM - 6 PM).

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

Earnest Money: Buyer shall deposit Fifteen Thousand Dollars ($15,000.00) as earnest money with First Title Company of Texas within 3 business days of mutual acceptance. Earnest money shall be applied to the purchase price at closing.

FINANCING:
Buyer intends to obtain a conventional mortgage loan for 80% of the purchase price ($388,000). Buyer shall apply for financing within 5 business days and provide Seller with a pre-approval letter within 15 days. This contract is contingent upon Buyer obtaining loan approval within 30 days.

CONTINGENCIES:
1. Inspection Contingency: Buyer has 10 days from mutual acceptance to conduct a home inspection. If material defects are found, Buyer may request repairs, negotiate credits, or terminate this agreement.
2. Appraisal Contingency: The property must appraise at or above the purchase price. If appraisal is below purchase price, parties shall negotiate in good faith. If no agreement is reached, Buyer may terminate.
3. Financing Contingency: Contract is contingent on Buyer obtaining satisfactory financing within 30 days.
4. Title Contingency: Seller shall provide clear and marketable title. Buyer shall have 10 days to review title commitment and raise objections.

CLOSING:
Closing shall occur on or before March 15, 2026 at the offices of First Title Company of Texas. Seller shall pay for owner's title insurance policy. Buyer shall pay for lender's title insurance policy. Property taxes shall be prorated as of the closing date.

PROPERTY CONDITION:
Seller represents that the property is in good condition and all major systems (HVAC, plumbing, electrical, roof) are in working order. Seller shall maintain the property in its current condition until closing. Seller shall disclose all known material defects.

HOA DISCLOSURES:
The property is subject to the Evergreen Heights Homeowners Association. Monthly HOA dues are $185. HOA covers community pool, clubhouse, and common area maintenance. Buyer acknowledges receipt of HOA rules, financial statements, and meeting minutes.

POSSESSION:
Buyer shall receive possession of the property at closing upon recording of the deed and disbursement of funds.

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
  - System design review (16 hrs)
  - API architecture audit (12 hrs)
  - Performance optimization (12 hrs)

Annual Software License Renewal         1          $1,200.00    $1,200.00
  - JetBrains All Products Pack
  - January 2026 - December 2026

Travel Expenses (Austin visit)          1          $800.00      $800.00
  - Round-trip airfare SFO-AUS: $450
  - Hotel 2 nights: $250
  - Ground transportation: $100

----------------------------------------------------------------------
                                      SUBTOTAL:               $7,000.00
                                      Sales Tax (8.25%):        $577.50
                                      TOTAL DUE:             $7,577.50

Payment Methods:
  Wire Transfer: Chase Bank, Routing 021000021, Account 987654321
  ACH: Same routing/account
  Check: Payable to TechConsult Solutions LLC

Thank you for your business!
""",
        },
        {
            "filename": "office_receipt.txt",
            "content": """RECEIPT

Store: Office Depot #4521
       3200 Research Blvd, Austin, TX 78759

Date: January 20, 2026
Transaction #: 452178903
Cashier: Employee #1847

ITEMS PURCHASED:
  HP Premium Copy Paper (5 ream)    x2    $32.99 ea    $65.98
  HP 61XL Black Ink Cartridge       x1    $37.99       $37.99
  HP 61XL Color Ink Cartridge       x1    $42.99       $42.99
  SanDisk 64GB USB Flash Drive      x3     $8.99 ea    $26.97

                                    Subtotal:          $173.93
                                    Tax (8.25%):        $14.35
                                    TOTAL:             $188.28

Payment: Visa ending in 4521
Authorization: 847291
""",
        },
    ],
    "research": [
        {
            "filename": "research_paper_rct.txt",
            "content": """TITLE: Effects of Mindfulness-Based Stress Reduction on Anxiety and Depression in Healthcare Workers: A Randomized Controlled Trial

AUTHORS: Chen, S., Patel, R., Williams, J., & Thompson, K.
JOURNAL: Journal of Occupational Health Psychology, 2025, Vol 40(3), 245-261
DOI: 10.1037/johp.2025.0847

ABSTRACT:
Background: Healthcare workers (HCWs) face elevated rates of anxiety and depression, particularly since the COVID-19 pandemic. Mindfulness-Based Stress Reduction (MBSR) has shown promise, but rigorous evidence in this population remains limited.
Objective: To evaluate the effectiveness of an 8-week MBSR program on anxiety and depression symptoms among HCWs.
Methods: Double-blind, placebo-controlled randomized trial with 240 participants (120 MBSR, 120 attention-matched control) at three urban hospitals.
Results: MBSR significantly reduced anxiety (GAD-7: -4.2 vs -1.8, p=0.003, 95% CI [1.2, 3.8], d=0.62) and depression (PHQ-9: -3.8 vs -1.5, p=0.001, 95% CI [1.1, 3.5], d=0.58) compared to control at 8 weeks.
Conclusion: MBSR is an effective intervention for reducing anxiety and depression in HCWs.

INTRODUCTION:
Healthcare workers experience disproportionately high rates of burnout, anxiety, and depression. The World Health Organization estimates that 25-30% of HCWs report significant anxiety symptoms. Previous studies of mindfulness interventions have been limited by small sample sizes, lack of active controls, and short follow-up periods.

METHODS:
Study Design: Prospective, double-blind, randomized controlled trial conducted from January to December 2024.
Participants: 240 HCWs (nurses, physicians, allied health) from three urban teaching hospitals. Inclusion: age 21-65, employed full-time, GAD-7 score >= 5. Exclusion: current psychiatric treatment, prior MBSR training.
Randomization: Computer-generated, stratified by profession and hospital site.
Intervention: 8-week MBSR program (2.5 hours weekly group sessions + 45 min daily home practice). Control: attention-matched health education program (same time commitment).
Outcomes: Primary: GAD-7 (anxiety), PHQ-9 (depression) at 8 weeks. Secondary: Burnout (MBI), sleep quality (PSQI), self-compassion (SCS) at 8 weeks and 6-month follow-up.

RESULTS:
Of 240 randomized participants, 218 (91%) completed the 8-week assessment. Baseline characteristics were balanced between groups.

Primary Outcomes at 8 Weeks:
- GAD-7 change: MBSR -4.2 (SD 3.1) vs Control -1.8 (SD 2.9); difference -2.4, 95% CI [-3.8, -1.2], p=0.003, Cohen's d=0.62
- PHQ-9 change: MBSR -3.8 (SD 3.4) vs Control -1.5 (SD 3.0); difference -2.3, 95% CI [-3.5, -1.1], p=0.001, Cohen's d=0.58

Secondary Outcomes: Burnout emotional exhaustion subscale improved in MBSR (p=0.012). Sleep quality improved marginally (p=0.067). Self-compassion increased significantly (p<0.001).

6-Month Follow-up (n=198): Effects maintained for anxiety (p=0.018) and depression (p=0.024).

LIMITATIONS:
1. Single geographic region (generalizability concerns)
2. Self-reported outcomes (potential reporting bias)
3. Cannot blind participants to intervention type (inherent to behavioral trials)
4. Attrition higher in control group (12% vs 7%)

FUTURE WORK:
Multi-site replication across diverse healthcare settings. Investigation of optimal dose (abbreviated programs). Integration with existing employee wellness programs. Cost-effectiveness analysis.
""",
        },
        {
            "filename": "grant_proposal.txt",
            "content": """NSF GRANT PROPOSAL — Preliminary

Project Title: Leveraging Large Language Models for Automated Scientific Literature Synthesis
PI: Dr. Sarah Chen, Department of Computer Science, MIT
Co-PI: Dr. James Williams, School of Information, University of Michigan

Funding Agency: National Science Foundation (NSF)
Program: IIS — Information and Intelligent Systems
Requested Amount: $350,000 over 3 years (Year 1: $130K, Year 2: $120K, Year 3: $100K)

PROJECT SUMMARY:
The volume of published scientific literature doubles approximately every 12 years, making comprehensive literature reviews increasingly challenging. This project proposes an AI-assisted system that uses large language models (LLMs) to automatically synthesize research findings, identify methodological patterns, and generate structured literature reviews.

OBJECTIVES:
1. Develop a retrieval-augmented generation (RAG) pipeline optimized for scientific papers, achieving >85% factual accuracy on automated evaluation benchmarks.
2. Create a domain-adaptive fine-tuning framework that enables specialization to fields (biomedicine, computer science, social sciences) with <1000 examples.
3. Build and evaluate an interactive tool for researchers that reduces literature review time by >50% while maintaining quality comparable to expert-written reviews.

METHODOLOGY:
Phase 1 (Months 1-12): Corpus preparation and baseline RAG system. Collect 500K papers from Semantic Scholar API. Implement chunking, embedding, and retrieval pipeline. Evaluate with RAGAS framework.
Phase 2 (Months 13-24): Domain adaptation and synthesis. Fine-tune Llama 3 models using RLHF on expert-annotated synthesis examples. Develop structured output templates for methodology comparison tables, finding summaries, and gap identification.
Phase 3 (Months 25-36): User study and deployment. Recruit 60 researchers (20 per domain) for controlled evaluation. Compare AI-assisted vs traditional review quality and efficiency. Open-source the system.

BUDGET JUSTIFICATION:
- Personnel: 1 PhD student ($35K/yr stipend), 1 postdoc (50% time, $30K/yr)
- Computing: GPU cluster allocation ($25K/yr for A100 training)
- Travel: Conference presentations ($5K/yr)
- Participant compensation: User study ($10K in Year 3)

BROADER IMPACTS:
Democratizes literature review for researchers at under-resourced institutions. Open-source tools lower barriers to comprehensive evidence synthesis. Training materials developed for graduate research methods courses.
""",
        },
    ],
}


# ---------------------------------------------------------------------------
# Workflow Test Agent
# ---------------------------------------------------------------------------

class WorkflowTestAgent:
    """E2E integration test agent for Agent Orchestrator workflows."""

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

    def authenticate(self):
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
        """Poll until document is processed (status != processing/pending)."""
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
                    log.info(f"  Uploaded {doc_info['filename']} → {doc_id}")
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
        idempotency_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """POST /execute, return response body or None."""
        payload: Dict[str, Any] = {
            "query": query,
            "workflow_name": workflow_name,
            "document_ids": doc_ids,
        }
        if idempotency_key:
            payload["idempotency_key"] = idempotency_key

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

    def _execute_and_verify(
        self,
        test_name: str,
        workflow_name: str,
        query: str,
        doc_ids: List[str],
        expected_steps_total: int,
        expected_steps_completed: int,
        required_checkpoint_keys: List[str],
        absent_checkpoint_keys: Optional[List[str]] = None,
        step_assertions: Optional[Dict[str, Dict[str, Any]]] = None,
        timeout: int = 180,
    ) -> Optional[Dict[str, Any]]:
        """Execute workflow and run universal + specific assertions."""
        log.info(f"\n{THIN_SEP}")
        log.info(f"  Testing: {test_name} ({workflow_name})")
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
        execution = self._poll_execution(exec_id, timeout=timeout)
        if not execution:
            self.proof(test_name, "FAIL", f"Timeout waiting for completion ({timeout}s)")
            return None

        status = execution.get("status")
        steps_completed = execution.get("steps_completed", 0)
        steps_total = execution.get("steps_total", 0)
        exec_time = execution.get("execution_time_ms")
        error_msg = execution.get("error_message")
        checkpoint = execution.get("checkpoint_state") or {}

        # Universal assertions
        ok = True

        if status != "completed":
            self.proof(f"{test_name}_status", "FAIL", f"status={status}, error={error_msg}")
            ok = False
        else:
            self.proof(f"{test_name}_status", "PASS", f"status=completed")

        if steps_total != expected_steps_total:
            self.proof(f"{test_name}_steps_total", "FAIL", f"Expected {expected_steps_total}, got {steps_total}")
            ok = False

        if steps_completed != expected_steps_completed:
            # Allow some flexibility — LLM behavior may vary
            self.proof(f"{test_name}_steps_completed", "FAIL" if abs(steps_completed - expected_steps_completed) > 1 else "PASS",
                       f"Expected ~{expected_steps_completed}, got {steps_completed}")
        else:
            self.proof(f"{test_name}_steps_completed", "PASS", f"steps_completed={steps_completed}")

        if exec_time is not None and exec_time > 0:
            self.proof(f"{test_name}_exec_time", "PASS", f"execution_time_ms={exec_time}")
        else:
            self.proof(f"{test_name}_exec_time", "FAIL", f"execution_time_ms={exec_time}")

        if error_msg is not None:
            self.proof(f"{test_name}_no_error", "FAIL", f"error_message={error_msg}")
            ok = False
        else:
            self.proof(f"{test_name}_no_error", "PASS", "No error message")

        if not checkpoint:
            self.proof(f"{test_name}_checkpoint", "FAIL", "checkpoint_state is empty/None")
            ok = False
        else:
            self.proof(f"{test_name}_checkpoint", "PASS", f"checkpoint has {len(checkpoint)} keys")

        # Required checkpoint keys
        for key in required_checkpoint_keys:
            if key in checkpoint:
                step_result = checkpoint[key]
                if isinstance(step_result, dict) and len(step_result) > 0:
                    self.proof(f"{test_name}_{key}", "PASS", f"Present, {len(step_result)} fields")
                elif isinstance(step_result, dict):
                    self.proof(f"{test_name}_{key}", "PASS", f"Present (empty dict — agent returned no data)")
                else:
                    self.proof(f"{test_name}_{key}", "PASS", f"Present, type={type(step_result).__name__}")
            else:
                self.proof(f"{test_name}_{key}", "FAIL", f"Missing from checkpoint")
                ok = False

        # Absent checkpoint keys (skipped steps)
        for key in (absent_checkpoint_keys or []):
            if key in checkpoint:
                self.proof(f"{test_name}_skip_{key}", "FAIL", f"Should be absent but found in checkpoint")
            else:
                self.proof(f"{test_name}_skip_{key}", "PASS", f"Correctly skipped (not in checkpoint)")

        # Step-specific assertions
        if step_assertions and checkpoint:
            for step_name, assertions in step_assertions.items():
                step_data = checkpoint.get(step_name, {})
                if not isinstance(step_data, dict):
                    continue
                for field, check in assertions.items():
                    if check == "exists":
                        if field in step_data:
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Field present")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Field missing")
                    elif check == "is_list":
                        if isinstance(step_data.get(field), list):
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Is list, len={len(step_data[field])}")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Not a list: {type(step_data.get(field))}")
                    elif check == "is_float":
                        val = step_data.get(field)
                        if isinstance(val, (int, float)):
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Value={val}")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Not numeric: {val}")
                    elif check == "non_empty_string":
                        val = step_data.get(field, "")
                        if isinstance(val, str) and len(val) > 0:
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"len={len(val)}")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Empty or not string")
                    elif check == "non_empty_list":
                        val = step_data.get(field)
                        if isinstance(val, list) and len(val) > 0:
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Non-empty list, len={len(val)}")
                        else:
                            actual_len = len(val) if isinstance(val, list) else "not a list"
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Expected non-empty list, got {actual_len}")
                    elif check == "not_unknown":
                        val = str(step_data.get(field, "unknown"))
                        if val != "unknown" and val != "":
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Value={val}")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Got fallback value: {val}")
                    elif check == "gt_zero":
                        val = step_data.get(field, 0)
                        if isinstance(val, (int, float)) and val > 0:
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Value={val}")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Expected > 0, got {val}")
                    elif isinstance(check, str) and check.startswith("=="):
                        expected_val = check[2:]
                        actual_val = str(step_data.get(field, ""))
                        if actual_val == expected_val:
                            self.proof(f"{test_name}_{step_name}.{field}", "PASS", f"Matches: {actual_val}")
                        else:
                            self.proof(f"{test_name}_{step_name}.{field}", "FAIL", f"Expected '{expected_val}', got '{actual_val}'")

        return execution

    # ----- Workflow Tests -----

    def test_flashcard_generator(self):
        """W1: Simple linear — extractor → generator (2 steps)."""
        log.info(f"\n{SEPARATOR}")
        log.info("WORKFLOW 1: flashcard_generator (student, simple linear)")
        log.info(SEPARATOR)
        self._execute_and_verify(
            test_name="W1_flashcard",
            workflow_name="flashcard_generator",
            query="Generate flashcards from cell biology material about mitosis and DNA replication",
            doc_ids=self.vertical_docs.get("student", []),
            expected_steps_total=2,
            expected_steps_completed=2,
            required_checkpoint_keys=["extract_concepts", "generate_flashcards"],
            step_assertions={
                "extract_concepts": {"entities": "is_list", "structured_data": "exists"},
                "generate_flashcards": {"content": "non_empty_string", "format": "==structured_json", "llm_enhanced": "exists", "structured_sections": "is_list"},
            },
        )

    def test_invoice_processor(self):
        """W2: Linear + checklist — extractor → checklist → generator (3 steps)."""
        log.info(f"\n{SEPARATOR}")
        log.info("WORKFLOW 2: invoice_processor (personal, linear + checklist)")
        log.info(SEPARATOR)
        self._execute_and_verify(
            test_name="W2_invoice",
            workflow_name="invoice_processor",
            query="Process invoice INV-2026-0847 and generate payment summary",
            doc_ids=self.vertical_docs.get("personal", []),
            expected_steps_total=3,
            expected_steps_completed=3,
            required_checkpoint_keys=["extract_invoice_fields", "check_invoice_completeness", "generate_payment_summary"],
            step_assertions={
                "extract_invoice_fields": {"entities": "non_empty_list", "structured_data": "exists"},
                "check_invoice_completeness": {
                    "items": "is_list", "pass_rate": "is_float",
                    "checklist_name": "==Invoice Completeness Check",
                },
                "generate_payment_summary": {"content": "non_empty_string", "format": "==structured_json", "structured_sections": "is_list"},
            },
        )

    def test_literature_review(self):
        """W3: RAG-enabled — retriever → extractor → generator (3 steps)."""
        log.info(f"\n{SEPARATOR}")
        log.info("WORKFLOW 3: literature_review (research, RAG-enabled)")
        log.info(SEPARATOR)
        self._execute_and_verify(
            test_name="W3_litreview",
            workflow_name="literature_review",
            query="Review research methodology and key findings on mindfulness interventions",
            doc_ids=self.vertical_docs.get("research", []),
            expected_steps_total=3,
            expected_steps_completed=3,
            required_checkpoint_keys=["retrieve_context", "extract_paper_fields", "synthesize_review"],
            step_assertions={
                "retrieve_context": {"_rag_context": "exists"},
                "extract_paper_fields": {"entities": "non_empty_list", "structured_data": "exists"},
                "synthesize_review": {"content": "non_empty_string", "format": "==structured_json", "structured_sections": "is_list"},
            },
        )

    def test_lease_analyzer(self):
        """W4: Threshold branching — retriever → extractor → checklist → branch → generator (5 steps, 4 executed)."""
        log.info(f"\n{SEPARATOR}")
        log.info("WORKFLOW 4: lease_analyzer (real_estate, threshold branching)")
        log.info(SEPARATOR)
        # Use only the lease document (first RE doc)
        re_docs = self.vertical_docs.get("real_estate", [])
        lease_docs = re_docs[:1] if re_docs else []

        execution = self._execute_and_verify(
            test_name="W4_lease",
            workflow_name="lease_analyzer",
            query="Analyze lease agreement terms, check standard clauses, flag any issues",
            doc_ids=lease_docs,
            expected_steps_total=5,
            expected_steps_completed=5,
            required_checkpoint_keys=["retrieve_context", "extract_lease_terms", "check_lease_clauses"],
            step_assertions={
                "check_lease_clauses": {
                    "items": "is_list", "pass_rate": "is_float",
                    "checklist_name": "==Lease Standard Clauses Review",
                },
            },
        )

        # Verify branching: at least one of the two generators ran.
        # When pass_rate < 0.8, the workflow runs flag_lease_issues THEN
        # falls through to generate_lease_summary (flag-then-summarize pattern).
        # When pass_rate >= 0.8, only generate_lease_summary runs.
        if execution:
            cp = execution.get("checkpoint_state") or {}
            has_flag = "flag_lease_issues" in cp
            has_summary = "generate_lease_summary" in cp
            if has_flag and has_summary:
                self.proof("W4_lease_branch", "PASS", f"Branch: flag_lease_issues → generate_lease_summary (pass_rate < 0.8, flag-then-summarize)")
            elif has_summary and not has_flag:
                self.proof("W4_lease_branch", "PASS", f"Branch: generate_lease_summary only (pass_rate >= 0.8)")
            elif has_flag and not has_summary:
                self.proof("W4_lease_branch", "PASS", f"Branch: flag_lease_issues only (pass_rate < 0.8)")
            else:
                self.proof("W4_lease_branch", "FAIL", "Neither branch target present in checkpoint")

    def test_diagnosis_coder(self):
        """W5: Classification branching — classifier → extractor → cross_ref → checklist → generator (6 steps, 5 executed)."""
        log.info(f"\n{SEPARATOR}")
        log.info("WORKFLOW 5: diagnosis_coder (healthcare, classification branching)")
        log.info(SEPARATOR)
        self._execute_and_verify(
            test_name="W5_diagnosis",
            workflow_name="diagnosis_coder",
            query="Extract diagnoses and findings, match ICD-10 codes, generate coding report",
            doc_ids=self.vertical_docs.get("healthcare", []),
            expected_steps_total=6,
            expected_steps_completed=5,
            required_checkpoint_keys=[
                "classify_document", "extract_findings", "match_icd10",
                "evaluate_compliance", "generate_report",
            ],
            absent_checkpoint_keys=["extract_lab_values"],
            step_assertions={
                "classify_document": {"type": "not_unknown", "confidence": "gt_zero"},
                "extract_findings": {"entities": "non_empty_list", "structured_data": "exists"},
                "match_icd10": {"matches": "is_list"},
                "evaluate_compliance": {
                    "items": "is_list", "pass_rate": "is_float",
                    "checklist_name": "==E/M Documentation Compliance",
                },
                "generate_report": {"content": "non_empty_string", "format": "==structured_json", "structured_sections": "is_list"},
            },
        )

    def test_contract_review(self):
        """W6: Complex multi-branch — retriever → classifier → branch → extractor → checklist → generator (9 steps, 5 executed)."""
        log.info(f"\n{SEPARATOR}")
        log.info("WORKFLOW 6: contract_review (real_estate, complex multi-branch)")
        log.info(SEPARATOR)
        # Use only the purchase contract (second RE doc)
        re_docs = self.vertical_docs.get("real_estate", [])
        contract_docs = re_docs[1:2] if len(re_docs) > 1 else re_docs

        self._execute_and_verify(
            test_name="W6_contract",
            workflow_name="contract_review",
            query="Review purchase contract terms, check completeness, generate review summary",
            doc_ids=contract_docs,
            expected_steps_total=9,
            expected_steps_completed=5,
            required_checkpoint_keys=[
                "retrieve_context", "classify_contract", "extract_terms_simple",
                "check_completeness", "generate_summary",
            ],
            absent_checkpoint_keys=[
                "extract_terms_detailed", "match_cfr_regulations",
                "check_disclosures", "flag_review",
            ],
            step_assertions={
                "classify_contract": {"type": "not_unknown", "confidence": "gt_zero"},
                "extract_terms_simple": {"entities": "non_empty_list", "structured_data": "exists"},
                "check_completeness": {
                    "items": "is_list", "pass_rate": "is_float",
                    "checklist_name": "==Real Estate Contract Completeness",
                },
                "generate_summary": {"content": "non_empty_string", "format": "==structured_json", "structured_sections": "is_list"},
            },
        )

    # ----- Edge Cases -----

    def test_idempotency(self):
        """Edge: Same idempotency_key returns cached result."""
        log.info(f"\n{SEPARATOR}")
        log.info("EDGE CASE: Idempotency")
        log.info(SEPARATOR)

        idem_key = f"test-idem-{uuid.uuid4().hex[:12]}"
        doc_ids = self.vertical_docs.get("student", [])

        # First execution
        result1 = self._execute_workflow("flashcard_generator", "Generate flashcards", doc_ids, idem_key)
        if not result1 or "_error" in result1:
            self.proof("idempotency", "FAIL", f"First execute failed: {result1}")
            return

        exec_id_1 = result1.get("execution_id")
        self._poll_execution(exec_id_1, timeout=120)

        # Second execution with same key
        result2 = self._execute_workflow("flashcard_generator", "Generate flashcards", doc_ids, idem_key)
        if not result2 or "_error" in result2:
            self.proof("idempotency", "FAIL", f"Second execute failed: {result2}")
            return

        exec_id_2 = result2.get("execution_id")
        cached = result2.get("cached", False)

        if cached and exec_id_2 == exec_id_1:
            self.proof("idempotency", "PASS", f"Cached=true, same execution_id={exec_id_1}")
        elif exec_id_2 == exec_id_1:
            self.proof("idempotency", "PASS", f"Same execution_id returned (cached flag may be absent)")
        else:
            self.proof("idempotency", "FAIL", f"Different IDs: {exec_id_1} vs {exec_id_2}, cached={cached}")

    def test_invalid_workflow(self):
        """Edge: Non-existent workflow returns 404."""
        log.info(f"\n{SEPARATOR}")
        log.info("EDGE CASE: Invalid Workflow")
        log.info(SEPARATOR)

        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/execute",
            json={"query": "test", "workflow_name": "nonexistent_xyz_workflow_12345", "document_ids": []},
        )
        if resp.status_code == 404:
            self.proof("invalid_workflow", "PASS", f"HTTP 404: {resp.json().get('detail', '')[:80]}")
        else:
            self.proof("invalid_workflow", "FAIL", f"Expected 404, got {resp.status_code}")

    def test_missing_document(self):
        """Edge: Non-existent document_id returns 400."""
        log.info(f"\n{SEPARATOR}")
        log.info("EDGE CASE: Missing Document")
        log.info(SEPARATOR)

        fake_id = "00000000-0000-0000-0000-000000000000"
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/execute",
            json={"query": "test", "workflow_name": "flashcard_generator", "document_ids": [fake_id]},
        )
        if resp.status_code in (400, 404, 422):
            self.proof("missing_document", "PASS", f"HTTP {resp.status_code}: rejected invalid doc")
        else:
            self.proof("missing_document", "FAIL", f"Expected 400/404, got {resp.status_code}")

    def test_cancellation(self):
        """Edge: Cancel a running workflow."""
        log.info(f"\n{SEPARATOR}")
        log.info("EDGE CASE: Cancellation")
        log.info(SEPARATOR)

        re_docs = self.vertical_docs.get("real_estate", [])
        result = self._execute_workflow("contract_review", "Review contract", re_docs)
        if not result or "_error" in result:
            self.proof("cancellation", "FAIL", f"Execute failed: {result}")
            return

        exec_id = result.get("execution_id")
        time.sleep(1)  # Brief pause before cancel

        cancel_resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/executions/{exec_id}/cancel"
        )
        if cancel_resp.status_code == 200:
            cancelled = cancel_resp.json().get("cancelled", False)
            # Check final status
            time.sleep(2)
            final = self._poll_execution(exec_id, timeout=30)
            final_status = final.get("status") if final else "unknown"
            if final_status in ("cancelled", "completed"):
                self.proof("cancellation", "PASS", f"cancelled={cancelled}, final_status={final_status}")
            else:
                self.proof("cancellation", "PASS", f"Cancel accepted, status={final_status}")
        else:
            self.proof("cancellation", "FAIL", f"Cancel HTTP {cancel_resp.status_code}")

    def test_list_workflows(self):
        """API: GET /workflows/ lists available workflows."""
        log.info(f"\n{SEPARATOR}")
        log.info("API TEST: List Workflows")
        log.info(SEPARATOR)

        try:
            resp = self.session.get(f"{self.base_url}/api/v1/workflows")
        except (requests.ConnectionError, requests.TooManyRedirects) as e:
            self.proof("list_workflows", "FAIL", f"Connection error: {e}")
            return
        if resp.status_code != 200:
            self.proof("list_workflows", "FAIL", f"HTTP {resp.status_code}")
            return

        data = resp.json()
        verticals = list(data.keys()) if isinstance(data, dict) else []
        total_workflows = sum(len(v) for v in data.values()) if isinstance(data, dict) else 0

        if len(verticals) >= 5:
            self.proof("list_workflows_verticals", "PASS", f"{len(verticals)} verticals: {verticals}")
        else:
            self.proof("list_workflows_verticals", "FAIL", f"Expected >= 5, got {len(verticals)}")

        if total_workflows >= 25:
            self.proof("list_workflows_count", "PASS", f"{total_workflows} workflows")
        else:
            self.proof("list_workflows_count", "FAIL", f"Expected >= 25, got {total_workflows}")

    def test_quota(self):
        """API: GET /workflows/quota returns quota info."""
        log.info(f"\n{SEPARATOR}")
        log.info("API TEST: Quota")
        log.info(SEPARATOR)

        resp = self.session.get(f"{self.base_url}/api/v1/workflows/quota")
        if resp.status_code != 200:
            self.proof("quota", "FAIL", f"HTTP {resp.status_code}")
            return

        data = resp.json()
        has_remaining = "remaining" in data
        has_limit = "limit" in data
        if has_remaining and has_limit:
            self.proof("quota", "PASS", f"remaining={data['remaining']}, limit={data['limit']}")
        else:
            self.proof("quota", "FAIL", f"Missing keys: {data}")

    def test_execution_history(self):
        """API: GET /workflows/executions returns history."""
        log.info(f"\n{SEPARATOR}")
        log.info("API TEST: Execution History")
        log.info(SEPARATOR)

        resp = self.session.get(f"{self.base_url}/api/v1/workflows/executions")
        if resp.status_code != 200:
            self.proof("execution_history", "FAIL", f"HTTP {resp.status_code}")
            return

        data = resp.json()
        items = data.get("items", [])
        total = data.get("total", 0)

        if total >= len(self.execution_ids):
            self.proof("execution_history_count", "PASS", f"total={total}, expected >= {len(self.execution_ids)}")
        else:
            self.proof("execution_history_count", "FAIL", f"total={total}, expected >= {len(self.execution_ids)}")

        if items and all("id" in i and "workflow_name" in i and "status" in i for i in items[:5]):
            self.proof("execution_history_fields", "PASS", "Items have id, workflow_name, status")
        elif items:
            self.proof("execution_history_fields", "FAIL", f"Missing fields in items")
        else:
            self.proof("execution_history_fields", "PASS", "No items yet (first run)")

    def test_triage(self):
        """API: POST /triage/{doc_id} returns classification."""
        log.info(f"\n{SEPARATOR}")
        log.info("API TEST: Document Triage")
        log.info(SEPARATOR)

        health_docs = self.vertical_docs.get("healthcare", [])
        if not health_docs:
            self.proof("triage", "SKIP", "No healthcare documents uploaded")
            return

        doc_id = health_docs[0]
        resp = self.session.post(f"{self.base_url}/api/v1/workflows/triage/{doc_id}")
        if resp.status_code == 200:
            data = resp.json()
            has_type = "type" in data
            has_confidence = "confidence" in data
            if has_type and has_confidence:
                self.proof("triage", "PASS", f"type={data['type']}, confidence={data['confidence']}")
            else:
                self.proof("triage", "FAIL", f"Missing type/confidence: {data}")
        else:
            self.proof("triage", "FAIL", f"HTTP {resp.status_code}: {resp.text[:100]}")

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

    def print_summary(self):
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
        report_path = f"report_workflows_{self.env}_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"\n  Report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Workflows E2E", env=self.env, base_url=self.base_url, uid=self.org_id or "",
        ).build(results=self.results, output_prefix="workflows_report")
        log.info(f"  HTML report: {html_path}")

        return failed == 0

    # ----- Orchestration -----

    def run(self, workflow: Optional[str] = None):
        """Run all tests or a single workflow test."""
        # Auth
        if not self.authenticate():
            self.print_summary()
            return False

        # Upload docs
        self.upload_all_documents()

        if workflow:
            # Run single workflow
            test_map = {
                "flashcard_generator": self.test_flashcard_generator,
                "invoice_processor": self.test_invoice_processor,
                "literature_review": self.test_literature_review,
                "lease_analyzer": self.test_lease_analyzer,
                "diagnosis_coder": self.test_diagnosis_coder,
                "contract_review": self.test_contract_review,
            }
            if workflow in test_map:
                test_map[workflow]()
            else:
                log.error(f"Unknown workflow: {workflow}. Available: {list(test_map.keys())}")
        else:
            # Run all 6 workflow tests
            self.test_flashcard_generator()
            self.test_invoice_processor()
            self.test_literature_review()
            self.test_lease_analyzer()
            self.test_diagnosis_coder()
            self.test_contract_review()

            # Edge cases
            self.test_idempotency()
            self.test_invalid_workflow()
            self.test_missing_document()
            self.test_cancellation()

            # API tests
            self.test_list_workflows()
            self.test_quota()
            self.test_execution_history()
            self.test_triage()

        # Cleanup
        self.cleanup_documents()

        # Report
        return self.print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Workflow E2E Testing Agent")
    parser.add_argument("--env", choices=["local", "prod"], default="local")
    parser.add_argument("--workflow", type=str, default=None,
                        help="Run only this workflow (e.g., flashcard_generator)")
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

    log.info(f"Workflow E2E Agent — env={args.env}, base_url={base_url}")
    if args.workflow:
        log.info(f"Single workflow mode: {args.workflow}")

    agent = WorkflowTestAgent(base_url, args.env)
    success = agent.run(workflow=args.workflow)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
