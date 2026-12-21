#!/usr/bin/env python3
"""
Leepi.ai — Research API End-to-End Testing Agent

Tests the FULL Research pipeline with PROOF at every step:
  1. Create & upload documents (topic chosen interactively)
  2. Verify processing + show full enrichment metadata
  3. Verify chunks in Qdrant AND PostgreSQL (with proof)
  4. Verify Cloudflare R2 storage (with proof)
  5. Test Research API: create session, execute queries, verify sources
  6. Test auto-report generation + PDF download
  7. Full proof printout at every step

Usage:
    python backend/scripts/test_agent_research.py --env local
    python backend/scripts/test_agent_research.py --env prod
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

# Qdrant client (optional)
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
log = logging.getLogger("ResearchAgent")

SEPARATOR = "=" * 72
THIN_SEP  = "-" * 72

from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Document content generators (same topics as chat agent)
# ---------------------------------------------------------------------------

TOPIC_GENERATORS: Dict[str, callable] = {}

def _register(name: str):
    def decorator(fn):
        TOPIC_GENERATORS[name] = fn
        return fn
    return decorator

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

@_register("dogs")
def _gen_dogs(uid: str) -> Dict[str, str]:
    txt = (
        f"CANINE BEHAVIOR GUIDE — Marker: {uid}\n\n"
        "Dogs (Canis lupus familiaris) have 42 teeth in their adult dentition.\n"
        "A dog's sense of smell is 10,000-100,000 times more sensitive than humans.\n"
        "The Basenji is the only breed that does not bark; it yodels.\n"
        "Greyhounds can reach speeds of 72 km/h (45 mph), second only to the cheetah.\n"
        "Dogs have three eyelids: upper, lower, and a nictitating membrane.\n"
        "Border Collies are ranked #1 in intelligence among 138 breeds tested.\n"
        "A dog's nose print is unique, like a human fingerprint.\n"
        "Puppies are born deaf and blind; hearing develops by 3 weeks of age.\n"
    )
    pdf_txt = (
        f"VETERINARY MEDICINE DIGEST — Marker: {uid}\n\n"
        "Canine parvovirus has a 91% fatality rate in untreated puppies.\n"
        "Hip dysplasia affects 15-20% of large breeds; diagnosed via PennHIP scoring.\n"
        "Heartworm disease is transmitted by mosquitoes carrying Dirofilaria immitis.\n"
        "Monthly ivermectin at 6 mcg/kg prevents heartworm infection.\n"
        "Canine cognitive dysfunction affects 28% of dogs aged 11-12 and 68% aged 15-16.\n"
        "DHPP core vaccine series: 6-8, 10-12, 14-16 weeks, then annual boosters.\n"
        f"Document verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}

@_register("space")
def _gen_space(uid: str) -> Dict[str, str]:
    txt = (
        f"SOLAR SYSTEM EXPLORATION REPORT — Marker: {uid}\n\n"
        "The Sun accounts for 99.86% of the total mass of the Solar System.\n"
        "Jupiter's Great Red Spot is a storm larger than Earth, raging for 350+ years.\n"
        "Saturn's rings are made of ice and rock particles, spanning 282,000 km in diameter.\n"
        "Mars has the tallest volcano: Olympus Mons at 21.9 km (72,000 ft).\n"
        "The Voyager 1 spacecraft is 24 billion km from Earth, still transmitting data.\n"
        "Europa (Jupiter's moon) has a subsurface ocean with 2-3x more water than Earth.\n"
        "The Kuiper Belt extends from 30 to 55 AU and contains Pluto and Eris.\n"
        "Light from the Sun takes 8 minutes 20 seconds to reach Earth.\n"
    )
    pdf_txt = (
        f"ASTROPHYSICS DATA SHEET — Marker: {uid}\n\n"
        "Black holes emit Hawking radiation at temperature T = hbar*c^3 / (8*pi*G*M*k).\n"
        "The cosmic microwave background has a temperature of 2.725 K.\n"
        "Neutron stars have densities of 10^17 kg/m^3, a teaspoon weighs 6 billion tons.\n"
        "The observable universe has a diameter of 93 billion light-years.\n"
        "Dark matter makes up 27% and dark energy 68% of the universe's mass-energy.\n"
        "Gravitational waves were first detected by LIGO on September 14, 2015.\n"
        f"Document verification marker: {uid}\n"
    )
    return {"txt": txt, "pdf_txt": pdf_txt}

@_register("cooking")
def _gen_cooking(uid: str) -> Dict[str, str]:
    txt = (
        f"CULINARY SCIENCE HANDBOOK — Marker: {uid}\n\n"
        "The Maillard reaction begins at 140C (284F) between amino acids and reducing sugars.\n"
        "Caramelization of sucrose starts at 160C (320F), producing 128 distinct flavor compounds.\n"
        "Gluten formation requires hydration and mechanical agitation of glutenin and gliadin proteins.\n"
        "Egg whites denature between 62-65C; yolks set at 65-70C.\n"
        "Emulsification in mayonnaise relies on lecithin in egg yolk as the surfactant.\n"
        "Sous vide cooking at 56.5C for 1 hour produces a medium-rare steak (pasteurized).\n"
        "Brining works via osmotic equilibrium: 3-6% salt solution denatures myosin.\n"
        "Bread dough autolyse of 20-30 minutes improves extensibility by 40%.\n"
    )
    pdf_txt = (
        f"FOOD CHEMISTRY DATA — Marker: {uid}\n\n"
        "Capsaicin (8-methyl-N-vanillyl-6-nonenamide) activates TRPV1 heat receptors.\n"
        "Scoville scale: Carolina Reaper measures 2.2 million SHU.\n"
        "Lactic acid fermentation in sourdough produces pH 3.5-4.0 in 12-18 hours.\n"
        "Chocolate tempering requires Form V crystals, stable at 34C (93F).\n"
        "Smoke point of extra virgin olive oil is 191C (376F); avocado oil is 271C (520F).\n"
        "Umami taste is triggered by glutamate binding to mGluR4 receptors.\n"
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
# Research Test Agent
# ---------------------------------------------------------------------------

class ResearchTestAgent:
    """End-to-end Research API tester with proof at every step."""

    # Different query types to exercise the research pipeline
    RESEARCH_QUERIES = [
        {"label": "factual",    "template": "What are the key facts and measurements about {topic}? Include specific numbers."},
        {"label": "analytical", "template": "Analyze the relationships between different aspects of {topic}. What patterns emerge from the data?"},
        {"label": "comparative","template": "Compare and contrast the different elements discussed in the {topic} documents. What are the most significant differences?"},
        {"label": "synthesis",  "template": "Synthesize all information about {topic} into a comprehensive summary. What are the most important takeaways?"},
        {"label": "specific",   "template": "Find the document with marker {uid} and extract all numerical data points mentioned about {topic}."},
    ]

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

        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------
    # Proof helper
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "\u2753")
        entry = {"step": step, "status": status, "summary": summary, "data": data, "ts": datetime.now().isoformat()}
        self.results.append(entry)

        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(THIN_SEP)
            print("   PROOF:")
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
        print("  DOCUMENT TOPIC SELECTION (Research Agent)")
        print(f"  Available topics: {', '.join(available)}")
        print(f"  (or type a custom topic and we'll use 'cats' as fallback)")
        print(SEPARATOR)
        choice = input("  Enter topic: ").strip().lower()
        if choice not in TOPIC_GENERATORS:
            log.warning(f"Unknown topic '{choice}', falling back to 'cats'")
            choice = "cats"
        self.topic = choice
        self.uid = uuid.uuid4().hex
        print(f"  Selected: {self.topic}  |  Run UID: {self.uid}")

    # ------------------------------------------------------------------
    # Authentication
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

        txt_id = self._upload_bytes(
            filename=f"{self.topic}_research_a_{self.uid[:8]}.txt",
            data=content["txt"].encode("utf-8"),
            mime="text/plain",
            label="TXT",
        )
        if txt_id:
            self.doc_ids.append(txt_id)

        pdf_id = self._upload_bytes(
            filename=f"{self.topic}_research_b_{self.uid[:8]}.txt",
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

            # Download endpoint proof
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

            # Direct R2 verification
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
    # Step 5: Research API — Session + Queries with full proof
    # ------------------------------------------------------------------

    def test_research_queries(self):
        print(f"\n{'='*72}\n  STEP 5: RESEARCH API — QUERIES WITH FULL PROOF\n{'='*72}")

        # Create research session
        sess_resp = self.session.post(
            f"{self.base_url}/api/v1/research/sessions",
            json={
                "title": f"ResearchTest-{self.topic}-{self.uid[:8]}",
                "document_ids": self.doc_ids,
                "web_search_enabled": False,
            },
        )
        if sess_resp.status_code not in (200, 201):
            self.proof("Research.Session", "FAIL", f"HTTP {sess_resp.status_code}", sess_resp.text)
            return

        session_data = sess_resp.json()
        session_id = session_data["id"]
        self.proof("Research.Session", "PASS", f"Session created: {session_id}", session_data)

        # Execute each query type
        for i, q_info in enumerate(self.RESEARCH_QUERIES, 1):
            label = q_info["label"]
            query = q_info["template"].format(topic=self.topic, uid=self.uid)

            print(f"\n{THIN_SEP}")
            print(f"  RESEARCH QUERY {i}/{len(self.RESEARCH_QUERIES)}: {label.upper()}")
            print(THIN_SEP)

            t0 = time.time()
            resp = self.session.post(
                f"{self.base_url}/api/v1/research/sessions/{session_id}/query",
                json={
                    "query": query,
                    "document_ids": self.doc_ids,
                    "web_search_enabled": False,
                },
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if resp.status_code != 200:
                self.proof(f"Research.Query.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                continue

            data = resp.json()

            # Full raw response
            self.proof(f"Research.Query.{label}.RAW", "INFO",
                       f"Complete raw research response for query_type={label}", data)

            # Extract fields
            response_text = data.get("response") or data.get("answer") or data.get("content") or ""
            sources = data.get("sources", [])
            confidence = data.get("confidence_score")
            tokens = data.get("tokens_used")
            latency_api = data.get("latency_ms")
            has_web = data.get("has_web_results", False)

            self.proof(f"Research.Query.{label}.PROOF",
                       "PASS" if response_text else "FAIL",
                       f"type={label} | latency={latency_ms:.0f}ms | sources={len(sources)} | confidence={confidence}",
                       {
                           "query_sent": query,
                           "document_ids_sent": self.doc_ids,
                           "query_type": label,
                           "response_text": response_text,
                           "sources_full": sources,
                           "source_count": len(sources),
                           "confidence_score": confidence,
                           "tokens_used": tokens,
                           "latency_ms_measured": round(latency_ms),
                           "latency_ms_api": latency_api,
                           "has_web_results": has_web,
                       })

        # Verify message history
        self._verify_message_history(session_id)

    def _verify_message_history(self, session_id: str):
        """Verify all queries are persisted in the session."""
        resp = self.session.get(
            f"{self.base_url}/api/v1/research/sessions/{session_id}/messages",
            params={"page": 1, "page_size": 50},
        )
        if resp.status_code != 200:
            self.proof("Research.History", "FAIL", f"HTTP {resp.status_code}", resp.text[:300])
            return

        data = resp.json()
        items = data.get("items", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            items = []

        self.proof("Research.History", "PASS" if len(items) > 0 else "WARN",
                   f"{len(items)} messages in session history", {
                       "session_id": session_id,
                       "message_count": len(items),
                       "messages": [
                           {
                               "id": m.get("id"),
                               "role": m.get("role"),
                               "content_preview": (m.get("content") or m.get("query") or "")[:80],
                           }
                           for m in items
                       ],
                   })

    # ------------------------------------------------------------------
    # Step 6: Auto-report generation
    # ------------------------------------------------------------------

    def test_report_generation(self):
        print(f"\n{'='*72}\n  STEP 6: AUTO-REPORT GENERATION\n{'='*72}")

        # Check report limits first
        limits_resp = self.session.get(f"{self.base_url}/api/v1/research/reports/report-limits")
        if limits_resp.status_code == 200:
            self.proof("Research.ReportLimits", "PASS", "Report limits fetched", limits_resp.json())
        else:
            self.proof("Research.ReportLimits", "WARN", f"HTTP {limits_resp.status_code}", limits_resp.text[:200])

        # Generate report
        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/research/reports/auto-generate",
            json={
                "document_ids": self.doc_ids,
                "title": f"Research Report: {self.topic.title()} ({self.uid[:8]})",
                "num_template_queries": 2,
                "num_llm_queries": 2,
                "web_search_enabled": False,
            },
            timeout=300,  # Reports take time
        )
        latency_ms = (time.time() - t0) * 1000

        if resp.status_code not in (200, 201):
            self.proof("Research.AutoReport", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
            return

        report_data = resp.json()
        report_id = report_data.get("id")
        session_id = report_data.get("session_id")

        self.proof("Research.AutoReport.RAW", "INFO", "Full auto-report response", report_data)

        self.proof("Research.AutoReport.PROOF", "PASS",
                   f"Report generated in {latency_ms:.0f}ms | ID={report_id}",
                   {
                       "report_id": report_id,
                       "session_id": session_id,
                       "generation_time_ms": report_data.get("generation_time_ms"),
                       "file_path": report_data.get("file_path"),
                       "latency_measured_ms": round(latency_ms),
                   })

        # Try to download the PDF
        if session_id:
            dl_resp = self.session.get(
                f"{self.base_url}/api/v1/research/sessions/{session_id}/report/download",
                timeout=30,
            )
            if dl_resp.status_code == 200:
                self.proof("Research.ReportDownload", "PASS",
                           f"PDF downloaded: {len(dl_resp.content)} bytes", {
                               "size_bytes": len(dl_resp.content),
                               "content_type": dl_resp.headers.get("content-type"),
                           })
            else:
                self.proof("Research.ReportDownload", "WARN",
                           f"Download HTTP {dl_resp.status_code}", dl_resp.text[:200])

    # ------------------------------------------------------------------
    # Step 7: Research stats
    # ------------------------------------------------------------------

    def test_research_stats(self):
        print(f"\n{'='*72}\n  STEP 7: RESEARCH STATS\n{'='*72}")
        resp = self.session.get(f"{self.base_url}/api/v1/research/stats")
        if resp.status_code == 200:
            self.proof("Research.Stats", "PASS", "Research stats fetched", resp.json())
        else:
            self.proof("Research.Stats", "WARN", f"HTTP {resp.status_code}", resp.text[:200])

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    def print_summary(self):
        print(f"\n\n{'='*72}")
        print("  FINAL SUMMARY — Research API Test Agent")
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

        report_path = f"report_research_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump({"topic": self.topic, "uid": self.uid, "results": self.results}, f, indent=2, default=str)
        print(f"\n  JSON report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Research E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(results=self.results, output_prefix="research_report")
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
        self.test_research_queries()
        self.test_report_generation()
        self.test_research_stats()
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai Research API E2E Test Agent")
    parser.add_argument("--env", default="local", choices=["local", "prod"])
    args = parser.parse_args()

    load_env_file(".env.production")

    if args.env == "local":
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = ResearchTestAgent(BASE_URL, args.env)
    agent.run()
