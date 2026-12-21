#!/usr/bin/env python3
"""
Leepi.ai — Intelligence API End-to-End Testing Agent

Tests the FULL Intelligence pipeline with PROOF at every step:
  1. Create & upload documents (topic chosen interactively)
  2. Verify processing + show full enrichment metadata
  3. Verify chunks in Qdrant AND PostgreSQL (with proof)
  4. Verify Cloudflare R2 storage (with proof)
  5. Test Entity Extraction (spaCy/LLM/regex extractors)
  6. Test Document Classification
  7. Test Form Field Extraction
  8. Test Summarization (brief, detailed, executive)
  9. Test Contract Analysis
  10. Test Document Comparison (text diff)
  11. Test Clause Library (seed + list)
  12. Test Entity Statistics & Search
  13. Full proof printout at every step

Usage:
    python backend/scripts/test_agent_intelligence.py --env local
    python backend/scripts/test_agent_intelligence.py --env prod
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from typing import Dict, Any, List, Optional
from datetime import datetime

# Qdrant client (optional — for deep verification)
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

# boto3 for R2/S3 verification
try:
    import boto3
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("IntelligenceAgent")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "=" * 72
THIN_SEP  = "-" * 72

from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Document content generators — one per topic
# Intelligence tests need docs with entities, structured data, contract-like
# language, and form-like fields to exercise all Intelligence endpoints.
# ---------------------------------------------------------------------------

TOPIC_GENERATORS: Dict[str, callable] = {}

def _register(name: str):
    def decorator(fn):
        TOPIC_GENERATORS[name] = fn
        return fn
    return decorator

@_register("contract")
def _gen_contract(uid: str) -> Dict[str, str]:
    """Generates a synthetic contract + invoice for intelligence testing."""
    txt = (
        f"SERVICE AGREEMENT — Document ID: {uid}\n\n"
        "This Service Agreement ('Agreement') is entered into as of January 15, 2026,\n"
        "by and between Acme Corporation ('Provider'), located at 123 Tech Avenue, San Francisco, CA 94105,\n"
        "and GlobalTech Industries ('Client'), located at 456 Innovation Drive, New York, NY 10001.\n\n"
        "1. SERVICES\n"
        "Provider shall deliver cloud infrastructure management services including:\n"
        "- 99.9% uptime SLA for all production environments\n"
        "- 24/7 monitoring and incident response within 15 minutes\n"
        "- Monthly security audits and vulnerability assessments\n"
        "- Data backup with 4-hour RPO and 1-hour RTO\n\n"
        "2. TERM AND PAYMENT\n"
        "This Agreement commences on February 1, 2026 and continues for 24 months.\n"
        "Client shall pay Provider $125,000 per month, due within 30 days of invoice.\n"
        "Late payments accrue interest at 1.5% per month.\n"
        "Total contract value: $3,000,000 over 24 months.\n\n"
        "3. CONFIDENTIALITY\n"
        "Both parties agree to maintain confidentiality of proprietary information for 5 years\n"
        "following termination of this Agreement.\n\n"
        "4. LIABILITY\n"
        "Provider's total liability shall not exceed 12 months of fees ($1,500,000).\n"
        "Neither party shall be liable for indirect, consequential, or punitive damages.\n\n"
        "5. TERMINATION\n"
        "Either party may terminate with 90 days written notice.\n"
        "Client may terminate for cause if Provider fails to meet SLA for 3 consecutive months.\n\n"
        "6. GOVERNING LAW\n"
        "This Agreement shall be governed by the laws of the State of California.\n"
        "Disputes shall be resolved through binding arbitration in San Francisco.\n\n"
        "Signed:\n"
        "John Smith, CEO — Acme Corporation      Date: January 15, 2026\n"
        "Sarah Johnson, CTO — GlobalTech Industries    Date: January 15, 2026\n"
        f"\nDocument verification marker: {uid}\n"
    )
    pdf_txt = (
        f"INVOICE #INV-2026-0042 — Marker: {uid}\n\n"
        "From: Acme Corporation\n"
        "123 Tech Avenue, San Francisco, CA 94105\n"
        "Tax ID: 94-1234567\n"
        "Contact: billing@acmecorp.com\n\n"
        "To: GlobalTech Industries\n"
        "456 Innovation Drive, New York, NY 10001\n"
        "Attn: Accounts Payable Department\n\n"
        "Invoice Date: February 1, 2026\n"
        "Due Date: March 3, 2026\n"
        "Payment Terms: Net 30\n\n"
        "Description                          Quantity    Unit Price    Amount\n"
        "--------------------------------------------------------------------\n"
        "Cloud Infrastructure Management      1 month     $125,000     $125,000\n"
        "Additional Storage (500 TB)          500 TB      $50/TB       $25,000\n"
        "Emergency Support Hours              12 hrs      $500/hr      $6,000\n"
        "Security Audit (quarterly)           1           $15,000      $15,000\n"
        "--------------------------------------------------------------------\n"
        "                                     Subtotal:                $171,000\n"
        "                                     Tax (8.5%):              $14,535\n"
        "                                     TOTAL DUE:              $185,535\n\n"
        "Payment Methods:\n"
        "Wire Transfer: Chase Bank, Account #987654321, Routing #021000021\n"
        "ACH: Same account details\n"
        "Check: Payable to 'Acme Corporation'\n\n"
        "Notes: Per Service Agreement dated January 15, 2026.\n"
        "Purchase Order: PO-2026-GT-0018\n"
        f"\nDocument verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}

@_register("medical")
def _gen_medical(uid: str) -> Dict[str, str]:
    """Generates a synthetic medical report + patient intake form."""
    txt = (
        f"CLINICAL RESEARCH REPORT — Marker: {uid}\n\n"
        "Title: Phase III Trial of Luminavir for Chronic Hepatitis B Treatment\n"
        "Principal Investigator: Dr. Elena Rodriguez, MD, PhD\n"
        "Institution: Stanford University Medical Center, Palo Alto, CA\n"
        "Trial Registration: NCT04567890\n"
        "Date: January 2026\n\n"
        "STUDY POPULATION\n"
        "Enrolled 847 patients across 32 sites in North America and Europe.\n"
        "Mean age: 45.3 years (SD 12.1). Male: 58%, Female: 42%.\n"
        "Inclusion: HBsAg positive >6 months, HBV DNA >2000 IU/mL, ALT 1.5-10x ULN.\n"
        "Exclusion: HIV co-infection, decompensated cirrhosis, prior organ transplant.\n\n"
        "PRIMARY ENDPOINTS\n"
        "- HBsAg loss at Week 48: 12.4% (Luminavir) vs 1.2% (standard of care), p<0.001\n"
        "- HBV DNA <29 IU/mL at Week 48: 78.3% vs 62.1%, p<0.001\n"
        "- ALT normalization: 71.5% vs 49.8%, p<0.001\n\n"
        "ADVERSE EVENTS\n"
        "Fatigue (23%), headache (18%), nausea (12%), elevated creatinine (8%).\n"
        "Serious adverse events: 4.7% (Luminavir) vs 3.2% (control).\n"
        "No treatment-related deaths reported.\n\n"
        "CONCLUSION\n"
        "Luminavir demonstrated superior efficacy in achieving functional cure of HBV.\n"
        "NNT (number needed to treat) for HBsAg loss = 9 patients.\n"
        f"\nDocument verification marker: {uid}\n"
    )
    pdf_txt = (
        f"PATIENT INTAKE FORM — Marker: {uid}\n\n"
        "Patient Name: James Michael Thompson\n"
        "Date of Birth: March 14, 1978\n"
        "Age: 47 years\n"
        "Gender: Male\n"
        "SSN: ***-**-4521\n"
        "Medical Record Number: MRN-2026-08742\n\n"
        "Address: 789 Oak Street, Palo Alto, CA 94301\n"
        "Phone: (650) 555-0147\n"
        "Email: j.thompson@email.com\n"
        "Emergency Contact: Mary Thompson (spouse) — (650) 555-0148\n\n"
        "Insurance: BlueCross BlueShield PPO\n"
        "Policy Number: BCB-9876543\n"
        "Group Number: GRP-12345\n\n"
        "Chief Complaint: Chronic fatigue and jaundice for 3 months\n"
        "Current Medications: Tenofovir 300mg daily, Vitamin D 2000 IU daily\n"
        "Allergies: Penicillin (rash), Sulfa drugs (anaphylaxis)\n"
        "Blood Type: O+\n\n"
        "Vital Signs:\n"
        "Blood Pressure: 132/84 mmHg\n"
        "Heart Rate: 72 bpm\n"
        "Temperature: 37.2°C (99.0°F)\n"
        "Weight: 82 kg (180.8 lbs)\n"
        "Height: 178 cm (5'10\")\n"
        "BMI: 25.9\n\n"
        "Lab Results:\n"
        "HBsAg: Positive\n"
        "HBV DNA: 45,000 IU/mL\n"
        "ALT: 87 U/L (normal <40)\n"
        "AST: 62 U/L (normal <40)\n"
        "Platelets: 142,000/μL\n"
        "Albumin: 3.4 g/dL\n"
        f"\nDocument verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}

@_register("technology")
def _gen_technology(uid: str) -> Dict[str, str]:
    """Generates a synthetic technical report + project proposal."""
    txt = (
        f"MACHINE LEARNING INFRASTRUCTURE REPORT — Marker: {uid}\n\n"
        "Organization: DeepScale AI Labs\n"
        "Author: Dr. Wei Chen, Principal Engineer\n"
        "Date: January 2026\n\n"
        "CLUSTER SPECIFICATIONS\n"
        "GPU cluster: 256x NVIDIA H100 80GB GPUs across 32 nodes\n"
        "Interconnect: 400 Gbps InfiniBand NDR with SHARP in-network reduction\n"
        "Storage: 2 PB Lustre parallel filesystem with 200 GB/s aggregate throughput\n"
        "CPU: 2x AMD EPYC 9654 per node (192 cores total per node)\n"
        "Memory: 1.5 TB DDR5 ECC per node\n"
        "Power consumption: 890 kW peak, 620 kW average\n"
        "Annual electricity cost: $543,000 at $0.10/kWh\n\n"
        "TRAINING BENCHMARKS\n"
        "Model: LLaMA-70B equivalent (70 billion parameters)\n"
        "Training throughput: 312 TFLOPS/GPU sustained (52% MFU)\n"
        "Time to train 1T tokens: 18.5 days on 256 GPUs\n"
        "Cost per training run: $2.1M (compute + storage + networking)\n"
        "Checkpoint frequency: every 1000 steps (4.2 TB per checkpoint)\n\n"
        "INFERENCE OPTIMIZATION\n"
        "Quantization: FP16 → INT8 via GPTQ reduces memory 2x with <1% quality loss\n"
        "KV-cache optimization: PagedAttention reduces memory waste by 60-80%\n"
        "Batch scheduling: Continuous batching achieves 4.2x throughput vs static\n"
        "Latency: P50=42ms, P95=128ms, P99=340ms for 256-token generation\n"
        f"\nDocument verification marker: {uid}\n"
    )
    pdf_txt = (
        f"PROJECT BUDGET PROPOSAL — Marker: {uid}\n\n"
        "Project: Next-Generation Language Model Training Platform\n"
        "Submitted by: Dr. Wei Chen, DeepScale AI Labs\n"
        "Budget Period: Q1-Q4 2026\n"
        "Total Request: $8,750,000\n\n"
        "Category                     Q1          Q2          Q3          Q4          Total\n"
        "---------------------------------------------------------------------------------\n"
        "GPU Cloud Compute        $1,200,000  $1,200,000  $1,500,000  $1,500,000  $5,400,000\n"
        "Engineering Staff (12)     $450,000    $450,000    $450,000    $450,000  $1,800,000\n"
        "Storage & Networking       $150,000    $150,000    $200,000    $200,000    $700,000\n"
        "Software Licenses          $100,000    $100,000    $100,000    $100,000    $400,000\n"
        "Travel & Conferences        $50,000     $50,000     $50,000     $50,000    $200,000\n"
        "Contingency (3%)            $58,500     $58,500     $69,000     $69,000    $250,000\n"
        "---------------------------------------------------------------------------------\n"
        "TOTAL                    $2,008,500  $2,008,500  $2,369,000  $2,369,000  $8,750,000\n\n"
        "Key Milestones:\n"
        "Q1: Infrastructure setup, baseline model training\n"
        "Q2: Architecture improvements, RLHF pipeline\n"
        "Q3: Scale to 256 GPUs, multi-modal training\n"
        "Q4: Production deployment, customer pilot programs\n\n"
        "ROI Projection: 3.2x return within 18 months based on enterprise licensing revenue.\n"
        f"\nDocument verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}

@_register("cats")
def _gen_cats(uid: str) -> Dict[str, str]:
    txt = (
        f"FELINE BIOLOGY HANDBOOK — Marker: {uid}\n\n"
        "Domestic cats (Felis catus) have 230 bones, 30 more than humans.\n"
        "A cat's purr vibrates at 25-150 Hz, a frequency range shown to promote bone healing.\n"
        "The Jacobson's organ in the roof of a cat's mouth allows them to 'taste' scent molecules.\n"
        "Cats spend approximately 70% of their lives sleeping, averaging 13-14 hours per day.\n"
        "A group of cats is called a 'clowder', and a group of kittens is a 'kindle'.\n"
        "Maine Coons are the largest domestic breed, reaching up to 11.3 kg (25 lbs).\n"
        "Cats have over 20 vocalizations including the purr, meow, chirp, trill, and hiss.\n"
        "Night vision in cats is 6x better than humans due to the tapetum lucidum reflective layer.\n"
    )
    pdf_txt = (
        f"CAT HEALTH SCIENCE REPORT — Marker: {uid}\n\n"
        "Feline Infectious Peritonitis (FIP) is caused by a mutated feline coronavirus.\n"
        "GS-441524 (Remdesivir analog) shows 96% cure rate in FIP clinical trials.\n"
        "Chronic Kidney Disease (CKD) affects 30-40% of cats over 10 years old.\n"
        "IRIS stages CKD from Stage 1 (creatinine <1.6 mg/dL) to Stage 4 (>5.0 mg/dL).\n"
        "Hyperthyroidism treatment options: methimazole, I-131 radioiodine, or thyroidectomy.\n"
        "Vaccination protocol: FVRCP core vaccine at 6-8 weeks, boosted every 3-4 weeks until 16 weeks.\n"
        f"Document verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}

@_register("history")
def _gen_history(uid: str) -> Dict[str, str]:
    txt = (
        f"ANCIENT CIVILIZATIONS OVERVIEW — Marker: {uid}\n\n"
        "The Great Pyramid of Giza was built c. 2560 BCE using 2.3 million limestone blocks.\n"
        "Each block weighs an average of 2.5 tonnes; the total mass is 6.1 million tonnes.\n"
        "The Roman Empire at its peak (117 CE) controlled 5 million km2 of territory.\n"
        "The Library of Alexandria held an estimated 400,000 scrolls at its height.\n"
        "Mesopotamian cuneiform is the oldest known writing system, dating to 3400 BCE.\n"
        "The Silk Road connected Chang'an to Constantinople, spanning 6,400 km.\n"
        "Mayan civilization developed the concept of zero independently around 36 BCE.\n"
        "The Indus Valley Civilization (3300-1300 BCE) had advanced urban drainage systems.\n"
    )
    pdf_txt = (
        f"MEDIEVAL HISTORY COMPENDIUM — Marker: {uid}\n\n"
        "The Black Death (1347-1351) killed 75-200 million people, 30-60% of Europe's population.\n"
        "Gutenberg's printing press (1440) reduced book production cost by 80%.\n"
        "The Magna Carta (1215) established that the king was subject to law.\n"
        "Viking longships could achieve 15 knots and carry 60-100 warriors.\n"
        "The Byzantine Empire lasted from 330 CE to 1453 CE — over 1,100 years.\n"
        "Charlemagne united most of Western Europe and was crowned Emperor in 800 CE.\n"
        f"Document verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}


# ---------------------------------------------------------------------------
# Main Test Agent
# ---------------------------------------------------------------------------

class IntelligenceTestAgent:
    """End-to-end Intelligence API tester with proof at every step."""

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None
        self.qdrant_client: Optional[Any] = None
        self.s3_client: Optional[Any] = None
        self.s3_bucket: Optional[str] = None

        self.results: List[Dict] = []
        self.doc_ids: List[str] = []
        self.topic: str = ""
        self.uid: str = ""

        # Credentials
        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------
    # Logging / proof helpers
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "\u2753")
        entry = {"step": step, "status": status, "summary": summary, "data": data, "ts": datetime.now().isoformat()}
        self.results.append(entry)

        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(f"{THIN_SEP}")
            print(f"   PROOF:")
            proof_str = pretty(data)
            for line in proof_str.split("\n"):
                print(f"   {line}")
        print(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 0: Interactive topic selection
    # ------------------------------------------------------------------

    def ask_topic(self):
        available = sorted(TOPIC_GENERATORS.keys())
        print(f"\n{SEPARATOR}")
        print("  DOCUMENT TOPIC SELECTION (Intelligence Agent)")
        print(f"  Available topics: {', '.join(available)}")
        print(f"  Recommended: 'contract' (best for intelligence testing)")
        print(f"  (or type a custom topic and we'll use 'contract' as fallback)")
        print(SEPARATOR)
        choice = input("  Enter topic: ").strip().lower()
        if choice not in TOPIC_GENERATORS:
            log.warning(f"Unknown topic '{choice}', falling back to 'contract'")
            choice = "contract"
        self.topic = choice
        self.uid = uuid.uuid4().hex
        print(f"  Selected: {self.topic}  |  Run UID: {self.uid}")

    # ------------------------------------------------------------------
    # Step 1: Authentication
    # ------------------------------------------------------------------

    def authenticate(self):
        print(f"\n{'='*72}\n  STEP 0: AUTHENTICATION\n{'='*72}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text)
            sys.exit(1)

        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})

        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        })

        self._init_qdrant()
        self._init_s3()

    def _init_qdrant(self):
        if not QDRANT_AVAILABLE:
            log.warning("qdrant-client not installed — Qdrant proof will be skipped")
            return
        url = os.getenv("QDRANT_URL")
        key = os.getenv("QDRANT_API_KEY")
        if url and key:
            try:
                self.qdrant_client = QdrantClient(url=url, api_key=key, timeout=30)
                log.info("Qdrant client connected")
            except Exception as e:
                log.warning(f"Qdrant init failed: {e}")

    def _init_s3(self):
        if not BOTO3_AVAILABLE:
            log.warning("boto3 not installed — R2 proof will be skipped")
            return
        endpoint = os.getenv("S3_ENDPOINT_URL")
        access = os.getenv("S3_ACCESS_KEY")
        secret = os.getenv("S3_SECRET_KEY")
        self.s3_bucket = os.getenv("S3_BUCKET", "leepi-uploads")
        if endpoint and access and secret:
            try:
                self.s3_client = boto3.client(
                    "s3",
                    endpoint_url=endpoint,
                    aws_access_key_id=access,
                    aws_secret_access_key=secret,
                    region_name=os.getenv("S3_REGION", "auto"),
                )
                log.info("S3/R2 client connected")
            except Exception as e:
                log.warning(f"S3/R2 init failed: {e}")

    # ------------------------------------------------------------------
    # Step 1: Upload documents
    # ------------------------------------------------------------------

    def upload_documents(self):
        print(f"\n{'='*72}\n  STEP 1: UPLOAD DOCUMENTS (topic={self.topic})\n{'='*72}")
        gen = TOPIC_GENERATORS[self.topic]
        content = gen(self.uid)

        # TXT document
        txt_id = self._upload_bytes(
            filename=f"{self.topic}_intel_a_{self.uid[:8]}.txt",
            data=content["txt"].encode("utf-8"),
            mime="text/plain",
            label="TXT",
        )
        if txt_id:
            self.doc_ids.append(txt_id)

        # Second document
        pdf_id = self._upload_bytes(
            filename=f"{self.topic}_intel_b_{self.uid[:8]}.txt",
            data=content["pdf_txt"].encode("utf-8"),
            mime="text/plain",
            label="TXT-2",
        )
        if pdf_id:
            self.doc_ids.append(pdf_id)

        if not self.doc_ids:
            self.proof("Upload", "FAIL", "No documents uploaded successfully")
            sys.exit(1)

        self.proof("Upload.Summary", "PASS", f"Uploaded {len(self.doc_ids)} documents", {
            "doc_ids": self.doc_ids, "topic": self.topic, "uid": self.uid,
        })

    def _upload_bytes(self, filename: str, data: bytes, mime: str, label: str) -> Optional[str]:
        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        data = data + f"\n\n[Test Run: {uuid.uuid4()}]".encode()
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (filename, data, mime)},
        )
        if resp.status_code not in (200, 201):
            self.proof(f"Upload.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return None
        doc_id = resp.json()["id"]
        self.proof(f"Upload.{label}", "PASS", f"Uploaded -> {doc_id}", {
            "filename": filename, "doc_id": doc_id, "size_bytes": len(data),
        })

        # Poll for completion
        for attempt in range(1, 61):
            time.sleep(1)
            r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            status = r.json().get("status", "unknown")
            if status == "completed":
                self.proof(f"Processing.{label}", "PASS", f"Completed in {attempt}s", {
                    "doc_id": doc_id, "attempts": attempt,
                })
                return doc_id
            if status == "failed":
                self.proof(f"Processing.{label}", "FAIL", "Processing failed", r.json())
                return None
        self.proof(f"Processing.{label}", "FAIL", f"Timed out (60s), status={status}")
        return None

    # ------------------------------------------------------------------
    # Step 2: Enrichment metadata proof
    # ------------------------------------------------------------------

    def verify_enrichment(self):
        print(f"\n{'='*72}\n  STEP 2: ENRICHMENT METADATA PROOF\n{'='*72}")
        for doc_id in self.doc_ids:
            resp = self.session.get(
                f"{self.base_url}/api/v1/documents/{doc_id}/chunks",
                params={"page": 1, "page_size": 100},
            )
            if resp.status_code != 200:
                self.proof(f"Enrichment.{doc_id[:8]}", "FAIL", f"HTTP {resp.status_code}", resp.text)
                continue

            data = resp.json()
            items = data.get("items", data) if isinstance(data, dict) else data
            if not isinstance(items, list):
                items = [items] if items else []

            chunk_count = len(items)
            if chunk_count == 0:
                self.proof(f"Enrichment.{doc_id[:8]}", "FAIL", "0 chunks returned")
                continue

            enrichment_proof = []
            for i, chunk in enumerate(items):
                enrichment_proof.append({
                    "chunk_index": i,
                    "chunk_id": chunk.get("id"),
                    "content_preview": (chunk.get("content") or "")[:120] + "...",
                    "metadata_json_FULL": chunk.get("metadata_json", {}),
                    "chunk_index_in_doc": chunk.get("chunk_index"),
                    "token_count": chunk.get("token_count"),
                })

            self.proof(f"Enrichment.{doc_id[:8]}", "PASS",
                       f"{chunk_count} chunks with full enrichment metadata",
                       {"doc_id": doc_id, "chunk_count": chunk_count, "chunks": enrichment_proof})

    # ------------------------------------------------------------------
    # Step 3: Qdrant + PostgreSQL chunk proof
    # ------------------------------------------------------------------

    def verify_chunks_storage(self):
        print(f"\n{'='*72}\n  STEP 3: QDRANT + POSTGRESQL CHUNK PROOF\n{'='*72}")
        for doc_id in self.doc_ids:
            # PostgreSQL via API
            resp = self.session.get(
                f"{self.base_url}/api/v1/documents/{doc_id}/chunks",
                params={"page": 1, "page_size": 100},
            )
            pg_chunks = []
            if resp.status_code == 200:
                data = resp.json()
                pg_chunks = data.get("items", data) if isinstance(data, dict) else data
                if not isinstance(pg_chunks, list):
                    pg_chunks = [pg_chunks] if pg_chunks else []

            pg_count = len(pg_chunks)
            pg_ids = [c.get("id") for c in pg_chunks]

            self.proof(f"PostgreSQL.{doc_id[:8]}", "PASS" if pg_count > 0 else "FAIL",
                       f"{pg_count} chunks in PostgreSQL", {
                           "doc_id": doc_id, "chunk_count": pg_count, "chunk_ids": pg_ids,
                       })

            # Qdrant direct
            if self.qdrant_client:
                try:
                    q_filter = Filter(must=[
                        FieldCondition(key="metadata.document_id", match=MatchValue(value=doc_id))
                    ])
                    points, _ = self.qdrant_client.scroll(
                        collection_name="documents",
                        scroll_filter=q_filter,
                        limit=100,
                        with_payload=True,
                        with_vectors=False,
                    )
                    qdrant_count = len(points)
                    qdrant_proof = []
                    for pt in points[:5]:
                        qdrant_proof.append({
                            "point_id": str(pt.id),
                            "payload_keys": list(pt.payload.keys()) if pt.payload else [],
                            "metadata": pt.payload.get("metadata", {}),
                            "page_content_preview": (pt.payload.get("page_content") or "")[:100],
                        })
                    self.proof(f"Qdrant.{doc_id[:8]}", "PASS" if qdrant_count > 0 else "FAIL",
                               f"{qdrant_count} vectors in Qdrant", {
                                   "doc_id": doc_id, "vector_count": qdrant_count,
                                   "sample_points": qdrant_proof,
                               })
                    if pg_count != qdrant_count:
                        self.proof(f"CrossCheck.{doc_id[:8]}", "WARN",
                                   f"Count mismatch: PG={pg_count}, Qdrant={qdrant_count}")
                    else:
                        self.proof(f"CrossCheck.{doc_id[:8]}", "PASS",
                                   f"Counts match: PG={pg_count} == Qdrant={qdrant_count}")
                except Exception as e:
                    self.proof(f"Qdrant.{doc_id[:8]}", "FAIL", f"Qdrant query error: {e}")
            else:
                self.proof(f"Qdrant.{doc_id[:8]}", "WARN", "Qdrant client not available — skipped")

    # ------------------------------------------------------------------
    # Step 4: Cloudflare R2 storage proof
    # ------------------------------------------------------------------

    def verify_r2_storage(self):
        print(f"\n{'='*72}\n  STEP 4: CLOUDFLARE R2 STORAGE PROOF\n{'='*72}")
        for doc_id in self.doc_ids:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            if resp.status_code != 200:
                self.proof(f"R2.{doc_id[:8]}", "FAIL", f"Cannot fetch doc details: HTTP {resp.status_code}")
                continue

            doc_data = resp.json()
            storage_path = doc_data.get("storage_path") or doc_data.get("file_path")

            dl_resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/download")
            if dl_resp.status_code == 200:
                self.proof(f"R2.Download.{doc_id[:8]}", "PASS",
                           f"Download returned {len(dl_resp.content)} bytes", {
                               "doc_id": doc_id, "storage_path": storage_path,
                               "download_size_bytes": len(dl_resp.content),
                               "content_type": dl_resp.headers.get("content-type"),
                           })
            else:
                self.proof(f"R2.Download.{doc_id[:8]}", "WARN",
                           f"Download HTTP {dl_resp.status_code}", dl_resp.text[:200])

            if self.s3_client and storage_path:
                try:
                    head = self.s3_client.head_object(Bucket=self.s3_bucket, Key=storage_path)
                    self.proof(f"R2.HeadObject.{doc_id[:8]}", "PASS",
                               "Object exists in Cloudflare R2", {
                                   "bucket": self.s3_bucket, "key": storage_path,
                                   "size_bytes": head.get("ContentLength"),
                                   "content_type": head.get("ContentType"),
                                   "last_modified": str(head.get("LastModified")),
                                   "etag": head.get("ETag"),
                               })
                except Exception as e:
                    self.proof(f"R2.HeadObject.{doc_id[:8]}", "FAIL",
                               f"R2 head_object failed: {e}", {"key": storage_path})
            elif not self.s3_client:
                self.proof(f"R2.Direct.{doc_id[:8]}", "WARN", "boto3 not available — direct R2 check skipped")

    # ------------------------------------------------------------------
    # Step 5: Entity Extraction
    # ------------------------------------------------------------------

    def test_entity_extraction(self):
        print(f"\n{'='*72}\n  STEP 5: ENTITY EXTRACTION\n{'='*72}")

        for doc_id in self.doc_ids:
            print(f"\n{THIN_SEP}")
            print(f"  ENTITY EXTRACTION — doc {doc_id[:8]}")
            print(THIN_SEP)

            t0 = time.time()
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/entities/extract",
                json={
                    "document_id": doc_id,
                    "extractors": ["spacy", "regex"],
                },
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if resp.status_code != 200:
                self.proof(f"Intel.Entities.{doc_id[:8]}", "FAIL",
                           f"HTTP {resp.status_code}", resp.text[:500])
                continue

            data = resp.json()

            # Full raw response
            self.proof(f"Intel.Entities.{doc_id[:8]}.RAW", "INFO",
                       f"Full entity extraction response", data)

            entities = data.get("entities", [])
            extraction_time = data.get("extraction_time_ms")

            # Validate entity structure
            entity_types_found = set()
            valid_entities = 0
            for ent in entities:
                etype = ent.get("entity_type") or ent.get("type")
                value = ent.get("value") or ent.get("text")
                confidence = ent.get("confidence") or ent.get("confidence_score")
                if etype and value:
                    entity_types_found.add(etype)
                    valid_entities += 1

            status = "PASS" if valid_entities > 0 else "FAIL"
            self.proof(f"Intel.Entities.{doc_id[:8]}.PROOF", status,
                       f"Extracted {valid_entities} entities | Types: {sorted(entity_types_found)} | Latency={latency_ms:.0f}ms",
                       {
                           "doc_id": doc_id,
                           "total_entities": len(entities),
                           "valid_entities": valid_entities,
                           "entity_types": sorted(entity_types_found),
                           "extraction_time_ms": extraction_time,
                           "latency_ms": round(latency_ms),
                           "sample_entities": entities[:10],
                       })

    # ------------------------------------------------------------------
    # Step 6: Document Classification
    # ------------------------------------------------------------------

    def test_classification(self):
        print(f"\n{'='*72}\n  STEP 6: DOCUMENT CLASSIFICATION\n{'='*72}")

        for doc_id in self.doc_ids:
            print(f"\n{THIN_SEP}")
            print(f"  CLASSIFICATION — doc {doc_id[:8]}")
            print(THIN_SEP)

            t0 = time.time()
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/documents/{doc_id}/classify",
                params={"classifier": "auto"},
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if resp.status_code != 200:
                self.proof(f"Intel.Classify.{doc_id[:8]}", "FAIL",
                           f"HTTP {resp.status_code}", resp.text[:500])
                continue

            data = resp.json()

            self.proof(f"Intel.Classify.{doc_id[:8]}.RAW", "INFO",
                       "Full classification response", data)

            category = data.get("category") or data.get("classification") or data.get("document_type")
            confidence = data.get("confidence") or data.get("confidence_score")
            subcategories = data.get("subcategories", [])

            status = "PASS" if category else "FAIL"
            self.proof(f"Intel.Classify.{doc_id[:8]}.PROOF", status,
                       f"Category='{category}' | Confidence={confidence} | Latency={latency_ms:.0f}ms",
                       {
                           "doc_id": doc_id,
                           "category": category,
                           "confidence": confidence,
                           "subcategories": subcategories,
                           "latency_ms": round(latency_ms),
                       })

    # ------------------------------------------------------------------
    # Step 7: Form Field Extraction
    # ------------------------------------------------------------------

    def test_form_extraction(self):
        print(f"\n{'='*72}\n  STEP 7: FORM FIELD EXTRACTION\n{'='*72}")

        # Use the second doc (invoice/form-like) if available
        doc_id = self.doc_ids[-1] if len(self.doc_ids) > 1 else self.doc_ids[0]

        print(f"\n{THIN_SEP}")
        print(f"  FORM EXTRACTION — doc {doc_id[:8]}")
        print(THIN_SEP)

        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/intelligence/documents/{doc_id}/forms/extract",
            timeout=120,
        )
        latency_ms = (time.time() - t0) * 1000

        if resp.status_code != 200:
            self.proof(f"Intel.FormExtract.{doc_id[:8]}", "FAIL",
                       f"HTTP {resp.status_code}", resp.text[:500])
            return

        data = resp.json()

        self.proof(f"Intel.FormExtract.{doc_id[:8]}.RAW", "INFO",
                   "Full form extraction response", data)

        fields = data.get("fields", [])
        extraction_time = data.get("extraction_time_ms")

        # Validate fields
        valid_fields = 0
        field_names = []
        for field in fields:
            name = field.get("field_name") or field.get("name") or field.get("key")
            value = field.get("field_value") or field.get("value")
            if name and value:
                valid_fields += 1
                field_names.append(name)

        status = "PASS" if valid_fields > 0 else "WARN"
        self.proof(f"Intel.FormExtract.{doc_id[:8]}.PROOF", status,
                   f"Extracted {valid_fields} fields | Latency={latency_ms:.0f}ms",
                   {
                       "doc_id": doc_id,
                       "total_fields": len(fields),
                       "valid_fields": valid_fields,
                       "field_names": field_names,
                       "extraction_time_ms": extraction_time,
                       "latency_ms": round(latency_ms),
                       "fields_full": fields,
                   })

        # Also verify GET form fields
        get_resp = self.session.get(
            f"{self.base_url}/api/v1/intelligence/documents/{doc_id}/forms/fields",
            timeout=30,
        )
        if get_resp.status_code == 200:
            get_data = get_resp.json()
            stored_count = len(get_data) if isinstance(get_data, list) else 0
            self.proof(f"Intel.FormFields.GET.{doc_id[:8]}", "PASS",
                       f"{stored_count} fields stored", {"stored_count": stored_count})
        else:
            self.proof(f"Intel.FormFields.GET.{doc_id[:8]}", "WARN",
                       f"HTTP {get_resp.status_code}", get_resp.text[:200])

    # ------------------------------------------------------------------
    # Step 8: Summarization (brief, detailed, executive)
    # ------------------------------------------------------------------

    def test_summarization(self):
        print(f"\n{'='*72}\n  STEP 8: SUMMARIZATION\n{'='*72}")

        doc_id = self.doc_ids[0]
        summary_types = ["brief", "detailed", "executive"]

        for stype in summary_types:
            print(f"\n{THIN_SEP}")
            print(f"  SUMMARIZATION ({stype}) — doc {doc_id[:8]}")
            print(THIN_SEP)

            t0 = time.time()
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/summarize",
                params={"document_id": doc_id, "summary_type": stype},
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if resp.status_code != 200:
                self.proof(f"Intel.Summary.{stype}", "FAIL",
                           f"HTTP {resp.status_code}", resp.text[:500])
                continue

            data = resp.json()

            self.proof(f"Intel.Summary.{stype}.RAW", "INFO",
                       f"Full {stype} summary response", data)

            summary = data.get("summary") or data.get("text") or data.get("content") or ""
            word_count = len(summary.split()) if summary else 0

            status = "PASS" if word_count > 10 else "FAIL"
            self.proof(f"Intel.Summary.{stype}.PROOF", status,
                       f"type={stype} | words={word_count} | Latency={latency_ms:.0f}ms",
                       {
                           "doc_id": doc_id,
                           "summary_type": stype,
                           "word_count": word_count,
                           "summary_text": summary,
                           "latency_ms": round(latency_ms),
                       })

    # ------------------------------------------------------------------
    # Step 9: Contract Analysis
    # ------------------------------------------------------------------

    def test_contract_analysis(self):
        print(f"\n{'='*72}\n  STEP 9: CONTRACT ANALYSIS\n{'='*72}")

        doc_id = self.doc_ids[0]

        print(f"\n{THIN_SEP}")
        print(f"  CONTRACT ANALYSIS — doc {doc_id[:8]}")
        print(THIN_SEP)

        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/intelligence/analyze-contract",
            params={"document_id": doc_id},
            timeout=120,
        )
        latency_ms = (time.time() - t0) * 1000

        if resp.status_code != 200:
            self.proof(f"Intel.Contract.{doc_id[:8]}", "FAIL",
                       f"HTTP {resp.status_code}", resp.text[:500])
            return

        data = resp.json()

        self.proof(f"Intel.Contract.{doc_id[:8]}.RAW", "INFO",
                   "Full contract analysis response", data)

        # Validate key sections
        parties = data.get("parties", [])
        obligations = data.get("obligations", [])
        risks = data.get("risks", [])
        terms = data.get("terms") or data.get("key_terms", [])
        analysis = data.get("analysis") or data.get("summary") or ""

        has_content = bool(parties or obligations or risks or terms or analysis)
        status = "PASS" if has_content else "FAIL"

        self.proof(f"Intel.Contract.{doc_id[:8]}.PROOF", status,
                   f"Parties={len(parties)} | Obligations={len(obligations)} | Risks={len(risks)} | Latency={latency_ms:.0f}ms",
                   {
                       "doc_id": doc_id,
                       "parties": parties,
                       "obligations_count": len(obligations),
                       "obligations": obligations[:5],
                       "risks_count": len(risks),
                       "risks": risks[:5],
                       "terms": terms[:5] if isinstance(terms, list) else terms,
                       "analysis": str(analysis)[:500] if analysis else None,
                       "latency_ms": round(latency_ms),
                   })

    # ------------------------------------------------------------------
    # Step 10: Document Comparison
    # ------------------------------------------------------------------

    def test_document_comparison(self):
        print(f"\n{'='*72}\n  STEP 10: DOCUMENT COMPARISON\n{'='*72}")

        if len(self.doc_ids) < 2:
            self.proof("Intel.Compare", "WARN", "Need 2 documents for comparison, only have 1")
            return

        doc1_id = self.doc_ids[0]
        doc2_id = self.doc_ids[1]

        for engine in ["text", "semantic"]:
            print(f"\n{THIN_SEP}")
            print(f"  DOCUMENT COMPARISON ({engine}) — {doc1_id[:8]} vs {doc2_id[:8]}")
            print(THIN_SEP)

            t0 = time.time()
            resp = self.session.post(
                f"{self.base_url}/api/v1/intelligence/compare-documents",
                params={
                    "doc1_id": doc1_id,
                    "doc2_id": doc2_id,
                    "engine": engine,
                    "context_lines": 3,
                },
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if resp.status_code != 200:
                self.proof(f"Intel.Compare.{engine}", "FAIL",
                           f"HTTP {resp.status_code}", resp.text[:500])
                continue

            data = resp.json()

            self.proof(f"Intel.Compare.{engine}.RAW", "INFO",
                       f"Full {engine} comparison response", data)

            total_changes = data.get("total_changes", 0)
            additions = data.get("additions", 0)
            deletions = data.get("deletions", 0)
            similarity = data.get("similarity_score", 0)

            self.proof(f"Intel.Compare.{engine}.PROOF", "PASS",
                       f"engine={engine} | changes={total_changes} | adds={additions} | dels={deletions} | sim={similarity:.2f} | Latency={latency_ms:.0f}ms",
                       {
                           "doc1_id": doc1_id,
                           "doc2_id": doc2_id,
                           "engine": engine,
                           "total_changes": total_changes,
                           "additions": additions,
                           "deletions": deletions,
                           "modifications": data.get("modifications", 0),
                           "similarity_score": similarity,
                           "diff_content_preview": (data.get("diff_content") or "")[:500],
                           "latency_ms": round(latency_ms),
                       })

    # ------------------------------------------------------------------
    # Step 11: Clause Library
    # ------------------------------------------------------------------

    def test_clause_library(self):
        print(f"\n{'='*72}\n  STEP 11: CLAUSE LIBRARY\n{'='*72}")

        # Seed SaaS templates
        print(f"\n{THIN_SEP}")
        print("  CLAUSE LIBRARY — Seed SaaS Templates")
        print(THIN_SEP)

        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/intelligence/clause-library/seed/saas",
            timeout=60,
        )
        latency_ms = (time.time() - t0) * 1000

        if resp.status_code == 200:
            data = resp.json()
            self.proof("Intel.ClauseLib.Seed", "PASS",
                       f"Seeded {data.get('seeded_count', 0)} SaaS templates | Latency={latency_ms:.0f}ms",
                       data)
        else:
            self.proof("Intel.ClauseLib.Seed", "WARN",
                       f"HTTP {resp.status_code}", resp.text[:300])

        # List all clauses
        print(f"\n{THIN_SEP}")
        print("  CLAUSE LIBRARY — List All Clauses")
        print(THIN_SEP)

        resp = self.session.get(
            f"{self.base_url}/api/v1/intelligence/clause-library",
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            clauses = data.get("clauses", [])
            total = data.get("total", 0)
            self.proof("Intel.ClauseLib.List", "PASS",
                       f"Total clauses: {total}", {
                           "total": total,
                           "sample_clauses": [
                               {"title": c.get("title"), "category": c.get("category"), "industry": c.get("industry")}
                               for c in clauses[:5]
                           ],
                       })
        else:
            self.proof("Intel.ClauseLib.List", "WARN",
                       f"HTTP {resp.status_code}", resp.text[:300])

        # List by industry filter
        resp = self.session.get(
            f"{self.base_url}/api/v1/intelligence/clause-library",
            params={"industry": "saas"},
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            self.proof("Intel.ClauseLib.FilterIndustry", "PASS",
                       f"SaaS clauses: {data.get('total', 0)}", {
                           "industry_filter": "saas",
                           "count": data.get("total", 0),
                       })
        else:
            self.proof("Intel.ClauseLib.FilterIndustry", "WARN",
                       f"HTTP {resp.status_code}", resp.text[:200])

    # ------------------------------------------------------------------
    # Step 12: Entity Statistics & Search
    # ------------------------------------------------------------------

    def test_entity_statistics(self):
        print(f"\n{'='*72}\n  STEP 12: ENTITY STATISTICS & SEARCH\n{'='*72}")

        # Entity statistics
        print(f"\n{THIN_SEP}")
        print("  ENTITY STATISTICS")
        print(THIN_SEP)

        resp = self.session.get(
            f"{self.base_url}/api/v1/intelligence/entities/statistics",
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            self.proof("Intel.EntityStats", "PASS", "Entity statistics fetched", data)
        else:
            self.proof("Intel.EntityStats", "WARN",
                       f"HTTP {resp.status_code}", resp.text[:300])

        # Entity search
        print(f"\n{THIN_SEP}")
        print("  ENTITY SEARCH")
        print(THIN_SEP)

        # Search for entities in our uploaded docs
        for doc_id in self.doc_ids:
            resp = self.session.get(
                f"{self.base_url}/api/v1/intelligence/documents/{doc_id}/entities",
                params={"page": 1, "page_size": 50},
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                entities = data.get("items", data.get("entities", []))
                if not isinstance(entities, list):
                    entities = []
                total = data.get("total", len(entities))
                self.proof(f"Intel.EntitySearch.{doc_id[:8]}", "PASS",
                           f"Found {total} entities for document", {
                               "doc_id": doc_id,
                               "entity_count": total,
                               "sample_entities": entities[:5],
                           })
            else:
                self.proof(f"Intel.EntitySearch.{doc_id[:8]}", "WARN",
                           f"HTTP {resp.status_code}", resp.text[:200])

        # Global entity search
        resp = self.session.get(
            f"{self.base_url}/api/v1/intelligence/entities/search",
            params={"query": self.topic, "page": 1, "page_size": 20},
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            self.proof("Intel.EntitySearch.Global", "PASS",
                       f"Global search for '{self.topic}'", data)
        elif resp.status_code == 404:
            self.proof("Intel.EntitySearch.Global", "WARN",
                       "Global entity search endpoint not available (404)")
        else:
            self.proof("Intel.EntitySearch.Global", "WARN",
                       f"HTTP {resp.status_code}", resp.text[:200])

    # ------------------------------------------------------------------
    # Step 13: Contract Analysis History
    # ------------------------------------------------------------------

    def test_contract_history(self):
        print(f"\n{'='*72}\n  STEP 13: CONTRACT ANALYSIS HISTORY\n{'='*72}")

        resp = self.session.get(
            f"{self.base_url}/api/v1/intelligence/contract-analyses",
            params={"page": 1, "page_size": 10},
            timeout=30,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("results", [])
            total = data.get("total", 0)
            self.proof("Intel.ContractHistory", "PASS",
                       f"Contract analysis history: {total} results", {
                           "total": total,
                           "page": data.get("page"),
                           "sample_results": results[:3],
                       })
        else:
            self.proof("Intel.ContractHistory", "WARN",
                       f"HTTP {resp.status_code}", resp.text[:300])

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    def print_summary(self):
        print(f"\n\n{'='*72}")
        print("  FINAL SUMMARY — Intelligence API Test Agent")
        print(f"{'='*72}")
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns  = sum(1 for r in self.results if r["status"] == "WARN")
        infos  = sum(1 for r in self.results if r["status"] == "INFO")
        total  = len(self.results)

        print(f"  Topic:    {self.topic}")
        print(f"  Run UID:  {self.uid}")
        print(f"  Env:      {self.env} ({self.base_url})")
        print(f"  Docs:     {self.doc_ids}")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}  |  INFO: {infos}")
        print(THIN_SEP)
        for r in self.results:
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<45} {r['summary'][:55]}")
        print(SEPARATOR)

        # Save JSON
        report_path = f"report_intelligence_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump({"topic": self.topic, "uid": self.uid, "results": self.results}, f, indent=2, default=str)
        print(f"\n  JSON report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Intelligence E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(results=self.results, output_prefix="intelligence_report")
        print(f"  HTML report: {html_path}")

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    def run(self):
        self.ask_topic()
        self.authenticate()
        self.upload_documents()
        self.verify_enrichment()
        self.verify_chunks_storage()
        self.verify_r2_storage()
        self.test_entity_extraction()
        self.test_classification()
        self.test_form_extraction()
        self.test_summarization()
        self.test_contract_analysis()
        self.test_document_comparison()
        self.test_clause_library()
        self.test_entity_statistics()
        self.test_contract_history()
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai Intelligence API E2E Test Agent")
    parser.add_argument("--env", default="local", choices=["local", "prod"])
    args = parser.parse_args()

    load_env_file(".env.production")

    if args.env == "local":
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = IntelligenceTestAgent(BASE_URL, args.env)
    agent.run()
