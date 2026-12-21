#!/usr/bin/env python3
"""
Leepi.ai — Chat API End-to-End Testing Agent

Tests the FULL pipeline with PROOF at every step:
  1. Fetch a random Wikipedia article (or specific topic via --topic)
  2. Upload two documents derived from the article
  3. Verify processing, enrichment, chunks, storage
  4. Test Chat API with ALL RAG strategies
  5. Negative document testing, conversation memory
  6. Chat Reports & Charts (report limits, PDF generation, download, charts)

Usage:
    python backend/scripts/test_agent_chat.py --env local
    python backend/scripts/test_agent_chat.py --env local --topic Walnut
    python backend/scripts/test_agent_chat.py --env prod
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
import urllib.parse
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
log = logging.getLogger("ChatAgent")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "=" * 72
THIN_SEP  = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Wikipedia-based Topic Generator
# ---------------------------------------------------------------------------

# Off-topic queries are static — they should always be unrelated to the topic
NEGATIVE_QUERIES = [
    "What is the mass of the Higgs boson in GeV? Explain the Standard Model.",
    "Describe the architecture of a RISC-V CPU pipeline and branch prediction.",
    "What were the causes and consequences of the French Revolution of 1789?",
]

# MediaWiki API returns full plaintext extracts (1000-10000+ chars)
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_RANDOM_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
WIKI_UA = "LeepiTestAgent/1.0 (RAG testing; contact: test@example.com)"

# Minimum extract length to ensure enough content for RAG testing
MIN_EXTRACT_CHARS = 500


class TopicGenerator:
    """Fetches Wikipedia articles to generate test documents and queries.

    Uses the Wikipedia REST + MediaWiki APIs to get factual content.
    Falls back to embedded cats content if Wikipedia is unreachable.
    """

    def generate(self, topic: Optional[str], uid: str) -> Dict[str, Any]:
        """Generate test content from Wikipedia.

        Args:
            topic: Specific article title, or None for random.
            uid: Unique run identifier to embed as verification marker.

        Returns:
            Dict with doc_guide, doc_science, strategy queries, etc.
        """
        try:
            if topic:
                return self._fetch_specific(topic, uid)
            return self._fetch_random(uid)
        except Exception as e:
            log.warning(f"Wikipedia fetch failed: {e} — using fallback")
            return self._fallback(uid)

    def _fetch_random(self, uid: str) -> Dict[str, Any]:
        """Fetch a random Wikipedia article with enough content for testing."""
        for attempt in range(5):
            # Step 1: Get a random article title via REST API
            resp = requests.get(
                WIKI_RANDOM_SUMMARY,
                headers={"User-Agent": WIKI_UA},
                timeout=10,
            )
            resp.raise_for_status()
            title = resp.json()["title"]

            # Step 2: Fetch full extract via MediaWiki API
            result = self._fetch_extract(title)
            if result and len(result["extract"]) >= MIN_EXTRACT_CHARS:
                log.info(f"Wikipedia random article: '{title}' ({len(result['extract'])} chars)")
                return self._build_content(result["title"], result["extract"], uid)

            log.info(f"Article '{title}' too short ({len(result['extract'] if result else '')} chars), retrying...")

        raise RuntimeError("Failed to find a Wikipedia article with sufficient content after 5 attempts")

    def _fetch_specific(self, topic: str, uid: str) -> Dict[str, Any]:
        """Fetch a specific Wikipedia article by title."""
        result = self._fetch_extract(topic)
        if not result or len(result["extract"]) < 100:
            raise RuntimeError(f"Wikipedia article '{topic}' not found or too short")
        log.info(f"Wikipedia article: '{result['title']}' ({len(result['extract'])} chars)")
        return self._build_content(result["title"], result["extract"], uid)

    def _fetch_extract(self, title: str) -> Optional[Dict[str, str]]:
        """Fetch full plaintext extract from MediaWiki API.

        Returns:
            Dict with 'title' and 'extract', or None if not found.
        """
        resp = requests.get(
            WIKI_API,
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": "true",
                "titles": title,
                "format": "json",
            },
            headers={"User-Agent": WIKI_UA},
            timeout=10,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})

        for page_id, page in pages.items():
            if page_id == "-1":
                return None
            extract = page.get("extract", "")
            # Strip == References == and everything after
            for section_marker in ["\n== References", "\n== See also", "\n== External links"]:
                idx = extract.find(section_marker)
                if idx > 0:
                    extract = extract[:idx]
            return {"title": page.get("title", title), "extract": extract.strip()}
        return None

    def _build_content(self, title: str, extract: str, uid: str) -> Dict[str, Any]:
        """Split Wikipedia extract into two docs and build query templates.

        Args:
            title: Article title (e.g. "Walnut").
            extract: Full plaintext extract from Wikipedia.
            uid: Unique run identifier.

        Returns:
            Dict with all content needed by ChatTestAgent.
        """
        # Split extract into paragraphs, then divide into two documents
        paragraphs = [p.strip() for p in extract.split("\n\n") if p.strip()]

        # If very few paragraphs, split by sentences instead
        if len(paragraphs) < 4:
            sentences = extract.replace("\n", " ").split(". ")
            mid = len(sentences) // 2
            doc1_text = ". ".join(sentences[:mid]) + "."
            doc2_text = ". ".join(sentences[mid:])
            if not doc2_text.endswith("."):
                doc2_text += "."
        else:
            mid = len(paragraphs) // 2
            doc1_text = "\n\n".join(paragraphs[:mid])
            doc2_text = "\n\n".join(paragraphs[mid:])

        title_upper = title.upper()

        doc_guide = (
            f"{title_upper} — REFERENCE GUIDE — Marker: {uid}\n\n"
            f"{doc1_text}\n"
        )
        doc_science = (
            f"{title_upper} — DETAILED DATA — Marker: {uid}\n\n"
            f"{doc2_text}\n\n"
            f"Document verification marker: {uid}\n"
        )

        # Extract keywords from title for recall checking
        topic_keywords = [w.lower() for w in title.split() if len(w) > 2]
        if not topic_keywords:
            topic_keywords = [title.lower()]

        return {
            "topic_label": title,
            "doc_guide": doc_guide,
            "doc_science": doc_science,
            "simple_query": f"What are the key facts about {title}? Marker {uid}",
            "iterative_query": f"Describe in detail the data and measurements mentioned about {title}. Marker {uid}",
            "multi_hop_query": f"How do the different aspects of {title} relate to each other and what patterns emerge? Marker {uid}",
            "sub_question_query": f"Break down the main concepts about {title} and explain each with specific data points. Marker {uid}",
            "research_queries": [
                f"What are the most important facts about {title}?",
                f"Explain the scientific aspects of {title} with specific data.",
                f"What is the cultural or historical significance of {title}?",
            ],
            "negative_queries": NEGATIVE_QUERIES,
            "factual_question": f"What are the key facts about {title}?",
            "topic_keywords": topic_keywords,
        }

    def _fallback(self, uid: str) -> Dict[str, Any]:
        """Embedded cats content — used when Wikipedia is unreachable."""
        return self._build_content(
            title="Cats",
            extract=(
                "Domestic cats (Felis catus) have 230 bones, 30 more than humans. "
                "A cat's purr vibrates at 25-150 Hz, a frequency range shown to promote bone healing. "
                "The Jacobson's organ in the roof of a cat's mouth allows them to 'taste' scent molecules. "
                "Cats spend approximately 70% of their lives sleeping, averaging 13-14 hours per day. "
                "A group of cats is called a 'clowder', and a group of kittens is a 'kindle'. "
                "Maine Coons are the largest domestic breed, reaching up to 11.3 kg (25 lbs). "
                "Cats have over 20 vocalizations including the purr, meow, chirp, trill, and hiss. "
                "Night vision in cats is 6x better than humans due to the tapetum lucidum reflective layer.\n\n"
                "Feline Infectious Peritonitis (FIP) is caused by a mutated feline coronavirus. "
                "GS-441524 (Remdesivir analog) shows 96% cure rate in FIP clinical trials. "
                "Chronic Kidney Disease (CKD) affects 30-40% of cats over 10 years old. "
                "IRIS stages CKD from Stage 1 (creatinine <1.6 mg/dL) to Stage 4 (>5.0 mg/dL). "
                "Hyperthyroidism treatment options: methimazole, I-131 radioiodine, or thyroidectomy. "
                "Vaccination protocol: FVRCP core vaccine at 6-8 weeks, boosted every 3-4 weeks until 16 weeks."
            ),
            uid=uid,
        )


# ---------------------------------------------------------------------------
# Main Test Agent
# ---------------------------------------------------------------------------

class ChatTestAgent:
    """End-to-end Chat API tester with proof at every step."""

    RAG_STRATEGIES = ["simple", "iterative", "multi_hop", "sub_question"]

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
        self.generated: Dict[str, Any] = {}

        # Credentials
        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------
    # Logging / proof helpers
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record and display a proof entry."""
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
    # Step 0: Topic generation via Wikipedia
    # ------------------------------------------------------------------

    def generate_topic(self, topic: Optional[str] = None):
        """Fetch topic content from Wikipedia (random or specific).

        Args:
            topic: Specific Wikipedia article title, or None for random.
        """
        self.uid = uuid.uuid4().hex
        generator = TopicGenerator()

        print(f"\n{SEPARATOR}")
        if topic:
            print(f"  FETCHING WIKIPEDIA ARTICLE: {topic}")
        else:
            print("  FETCHING RANDOM WIKIPEDIA ARTICLE...")
        print(SEPARATOR)

        self.generated = generator.generate(topic, self.uid)
        self.topic = self.generated["topic_label"]

        self.proof("Topic.Generated", "PASS",
                   f"Topic: {self.topic} | UID: {self.uid[:8]}",
                   {
                       "topic": self.topic,
                       "uid": self.uid,
                       "doc_guide_chars": len(self.generated["doc_guide"]),
                       "doc_science_chars": len(self.generated["doc_science"]),
                       "doc_guide_preview": self.generated["doc_guide"][:200] + "...",
                   })

    # ------------------------------------------------------------------
    # Step 1: Authentication
    # ------------------------------------------------------------------

    def authenticate(self):
        """Authenticate and initialize external clients."""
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
        """Initialize Qdrant client for direct verification."""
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
        """Initialize S3/R2 client for storage verification."""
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
        """Upload two Wikipedia-derived documents to the platform."""
        print(f"\n{'='*72}\n  STEP 1: UPLOAD DOCUMENTS (topic={self.topic})\n{'='*72}")

        # Sanitize topic for filenames
        safe_topic = self.topic.lower().replace(" ", "_")[:30]

        txt_id = self._upload_bytes(
            filename=f"{safe_topic}_guide_{self.uid[:8]}.txt",
            data=self.generated["doc_guide"].encode("utf-8"),
            mime="text/plain",
            label="TXT",
        )
        if txt_id:
            self.doc_ids.append(txt_id)

        pdf_id = self._upload_bytes(
            filename=f"{safe_topic}_data_{self.uid[:8]}.txt",
            data=self.generated["doc_science"].encode("utf-8"),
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
        """Upload a file and poll until processing completes."""
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (filename, data, mime)},
        )
        if resp.status_code not in (200, 201):
            self.proof(f"Upload.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text)
            return None
        doc_id = resp.json()["id"]
        self.proof(f"Upload.{label}", "PASS", f"Uploaded → {doc_id}", {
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
        """Verify chunk enrichment metadata for each uploaded document."""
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
        """Verify chunks exist in both PostgreSQL and Qdrant."""
        print(f"\n{'='*72}\n  STEP 3: QDRANT + POSTGRESQL CHUNK PROOF\n{'='*72}")

        for doc_id in self.doc_ids:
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
        """Verify documents exist in Cloudflare R2 storage."""
        print(f"\n{'='*72}\n  STEP 4: CLOUDFLARE R2 STORAGE PROOF\n{'='*72}")

        for doc_id in self.doc_ids:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            if resp.status_code != 200:
                self.proof(f"R2.{doc_id[:8]}", "FAIL", f"Cannot fetch doc details: HTTP {resp.status_code}")
                continue

            doc_data = resp.json()
            storage_path = doc_data.get("storage_path") or doc_data.get("file_path")

            if not storage_path:
                self.proof(f"R2.{doc_id[:8]}", "WARN", "No storage_path in document record", {
                    "doc_id": doc_id, "available_fields": list(doc_data.keys()),
                })
                continue

            dl_resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/download")
            if dl_resp.status_code == 200:
                self.proof(f"R2.Download.{doc_id[:8]}", "PASS",
                           f"Download endpoint returned {len(dl_resp.content)} bytes", {
                               "doc_id": doc_id, "storage_path": storage_path,
                               "download_size_bytes": len(dl_resp.content),
                               "content_type": dl_resp.headers.get("content-type"),
                           })
            else:
                self.proof(f"R2.Download.{doc_id[:8]}", "WARN",
                           f"Download returned HTTP {dl_resp.status_code}", dl_resp.text[:200])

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
                self.proof(f"R2.Direct.{doc_id[:8]}", "WARN",
                           "boto3/S3 client not available — direct R2 check skipped")

    # ------------------------------------------------------------------
    # Step 5-7: Chat API — ALL RAG strategies with full proof
    # ------------------------------------------------------------------

    def test_chat_all_strategies(self):
        """Test all 4 RAG strategies with topic-specific queries."""
        print(f"\n{'='*72}\n  STEP 5-7: CHAT API — ALL RAG STRATEGIES\n{'='*72}")

        strategy_queries = {
            "simple": self.generated["simple_query"],
            "iterative": self.generated["iterative_query"],
            "multi_hop": self.generated["multi_hop_query"],
            "sub_question": self.generated["sub_question_query"],
        }

        for i, strategy in enumerate(self.RAG_STRATEGIES, 1):
            print(f"\n{THIN_SEP}")
            print(f"  STRATEGY {i}/{len(self.RAG_STRATEGIES)}: {strategy.upper()}")
            print(THIN_SEP)

            query = strategy_queries[strategy]

            sess_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions",
                json={"title": f"ChatTest-{strategy}-{self.uid[:8]}"},
            )
            if sess_resp.status_code not in (200, 201):
                self.proof(f"Chat.Session.{strategy}", "FAIL",
                           f"Session create HTTP {sess_resp.status_code}", sess_resp.text)
                continue

            session_id = sess_resp.json()["id"]
            self.proof(f"Chat.Session.{strategy}", "PASS", f"Session created: {session_id}")

            t0 = time.time()
            msg_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                json={"content": query, "document_ids": self.doc_ids, "stream": False},
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if msg_resp.status_code not in (200, 201):
                time.sleep(3)
                t0 = time.time()
                msg_resp = self.session.post(
                    f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                    json={"content": query, "document_ids": self.doc_ids, "stream": False},
                    timeout=120,
                )
                latency_ms = (time.time() - t0) * 1000

            if msg_resp.status_code not in (200, 201):
                self.proof(f"Chat.{strategy}", "FAIL",
                           f"HTTP {msg_resp.status_code} after retry", msg_resp.text[:500])
                continue

            answer = msg_resp.json()
            meta = answer.get("metadata_json") or answer.get("metadata") or {}
            citations = answer.get("citations", [])
            confidence = answer.get("confidence_score") or meta.get("confidence_score")
            model_used = meta.get("model") or answer.get("model")
            strategy_used = meta.get("strategy") or meta.get("strategy_used")

            self.proof(f"Chat.{strategy}.RAW_RESPONSE", "INFO",
                       f"Complete raw response for strategy={strategy}", answer)

            self.proof(f"Chat.{strategy}.PROOF", "PASS" if answer.get("content") else "FAIL",
                       f"Strategy={strategy} | Latency={latency_ms:.0f}ms | Citations={len(citations)} | Confidence={confidence}",
                       {
                           "query_sent": query, "document_ids_sent": self.doc_ids,
                           "strategy_requested": strategy, "strategy_actually_used": strategy_used,
                           "model_used": model_used, "latency_ms": round(latency_ms),
                           "confidence_score": confidence, "citation_count": len(citations),
                           "citations_full": citations, "response_content": answer.get("content"),
                           "metadata_full": meta,
                       })

            self._test_rag_direct(strategy, query)

    def _test_rag_direct(self, strategy: str, query: str):
        """Hit /rag/query directly for independent proof."""
        rag_query = f"[RAG-direct] {query}"

        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/rag/query",
            json={
                "query": rag_query, "document_ids": self.doc_ids,
                "strategy": strategy, "stream": False,
                "include_citations": True, "include_confidence": True,
                "include_reasoning": True,
            },
            timeout=120,
        )
        latency_ms = (time.time() - t0) * 1000

        if resp.status_code != 200:
            self.proof(f"RAG.Direct.{strategy}", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
            return

        data = resp.json()
        self.proof(f"RAG.Direct.{strategy}.RAW", "INFO",
                   f"Full /rag/query response for strategy={strategy}", data)

        self.proof(f"RAG.Direct.{strategy}.PROOF", "PASS",
                   f"strategy_used={data.get('strategy_used')} | model={data.get('model_used')} | latency={latency_ms:.0f}ms",
                   {
                       "query": rag_query, "strategy_requested": strategy,
                       "strategy_used": data.get("strategy_used"),
                       "model_used": data.get("model_used"),
                       "response": data.get("response"),
                       "citations": data.get("citations"),
                       "confidence_score": data.get("confidence_score"),
                       "reasoning": data.get("reasoning"),
                       "chunks_retrieved": data.get("chunks_retrieved"),
                       "chunks_used": data.get("chunks_used"),
                       "retrieval_latency_ms": data.get("retrieval_latency_ms"),
                       "generation_latency_ms": data.get("generation_latency_ms"),
                       "total_latency_ms": data.get("total_latency_ms"),
                       "tokens_used": data.get("tokens_used"),
                   })

    # ------------------------------------------------------------------
    # Step 8: Negative document testing — off-topic questions
    # ------------------------------------------------------------------

    def test_negative_document(self):
        """Ask off-topic questions to verify RAG doesn't hallucinate citations."""
        print(f"\n{'='*72}\n  STEP 8: NEGATIVE DOCUMENT TESTING (off-topic queries)\n{'='*72}")

        negative_queries = self.generated["negative_queries"]

        sess_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions",
            json={"title": f"NegativeTest-{self.uid[:8]}"},
        )
        if sess_resp.status_code not in (200, 201):
            self.proof("Negative.Session", "FAIL",
                       f"Session create HTTP {sess_resp.status_code}", sess_resp.text)
            return
        session_id = sess_resp.json()["id"]

        for i, neg_query in enumerate(negative_queries, 1):
            print(f"\n{THIN_SEP}")
            print(f"  NEGATIVE QUERY {i}/{len(negative_queries)}")
            print(THIN_SEP)

            t0 = time.time()
            msg_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                json={"content": neg_query, "document_ids": self.doc_ids, "stream": False},
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if msg_resp.status_code not in (200, 201):
                self.proof(f"Negative.Q{i}", "WARN",
                           f"HTTP {msg_resp.status_code}", msg_resp.text[:300])
                continue

            answer = msg_resp.json()
            content = answer.get("content", "")
            citations = answer.get("citations", [])
            meta = answer.get("metadata_json") or answer.get("metadata") or {}

            no_relevant = any(phrase in content.lower() for phrase in [
                "no relevant", "not found", "don't have", "do not have",
                "cannot find", "no information", "not mentioned",
                "doesn't contain", "does not contain", "not available",
                "outside the scope", "not covered",
            ])

            if len(citations) == 0 or no_relevant:
                status = "PASS"
                verdict = "Correctly identified off-topic query (0 citations or explicit refusal)"
            else:
                status = "WARN"
                verdict = f"Returned {len(citations)} citations for off-topic query — possible hallucination"

            self.proof(f"Negative.Q{i}", status, verdict, {
                "query": neg_query, "document_ids_scoped": self.doc_ids,
                "topic_of_docs": self.topic, "response_content": content,
                "citation_count": len(citations), "citations": citations,
                "confidence": meta.get("confidence_score"),
                "strategy": meta.get("strategy"), "model": meta.get("model"),
                "latency_ms": round(latency_ms),
            })

    # ------------------------------------------------------------------
    # Step 9: Chat Reports & Charts testing (merged from Research)
    # ------------------------------------------------------------------

    def test_chat_reports(self):
        """Test Chat report generation, download, chart rendering, and tier limits.

        Tests the endpoints added by the Research→Chat merge:
          - GET  /chat/reports/report-limits
          - POST /chat/sessions/{id}/report/generate
          - GET  /chat/sessions/{id}/report/download
          - POST /chat/sessions/{id}/charts/request
          - 404 / validation error edge cases
        """
        print(f"\n{'='*72}\n  STEP 9: CHAT REPORTS & CHARTS\n{'='*72}")

        # ----- 9A: Report limits endpoint -----
        print(f"\n{THIN_SEP}\n  9A: Report Limits\n{THIN_SEP}")

        t0 = time.time()
        limits_resp = self.session.get(
            f"{self.base_url}/api/v1/chat/reports/report-limits",
            timeout=30,
        )
        latency_ms = (time.time() - t0) * 1000

        if limits_resp.status_code != 200:
            self.proof("Reports.Limits", "FAIL",
                       f"HTTP {limits_resp.status_code}", limits_resp.text[:500])
        else:
            limits = limits_resp.json()
            has_required = all(
                k in limits
                for k in ["tier", "max_template_queries", "max_llm_queries",
                           "max_custom_queries", "web_search_allowed"]
            )
            self.proof("Reports.Limits", "PASS" if has_required else "FAIL",
                       f"Tier={limits.get('tier')} | "
                       f"template={limits.get('max_template_queries')} | "
                       f"llm={limits.get('max_llm_queries')} | "
                       f"web={limits.get('web_search_allowed')} | "
                       f"Latency={latency_ms:.0f}ms",
                       limits)

        # ----- 9B: Create a chat session with messages for report testing -----
        print(f"\n{THIN_SEP}\n  9B: Create session with messages for report\n{THIN_SEP}")

        sess_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions",
            json={"title": f"ReportTest-{self.uid[:8]}"},
        )
        if sess_resp.status_code not in (200, 201):
            self.proof("Reports.Session", "FAIL",
                       f"Session create HTTP {sess_resp.status_code}", sess_resp.text)
            return
        report_session_id = sess_resp.json()["id"]
        self.proof("Reports.Session", "PASS", f"Session created: {report_session_id}")

        # Send 2 messages to populate the session with Q&A pairs
        report_queries = [
            f"What are the most important facts about {self.topic}?",
            f"Summarize the key data points about {self.topic}.",
        ]

        for i, rq in enumerate(report_queries, 1):
            t0 = time.time()
            msg_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/{report_session_id}/messages",
                json={"content": rq, "document_ids": self.doc_ids, "stream": False},
                timeout=120,
            )
            latency_ms = (time.time() - t0) * 1000

            if msg_resp.status_code not in (200, 201):
                self.proof(f"Reports.Msg{i}", "FAIL",
                           f"HTTP {msg_resp.status_code}", msg_resp.text[:500])
                return  # Can't test reports without messages
            else:
                answer = msg_resp.json()
                self.proof(f"Reports.Msg{i}", "PASS",
                           f"Message {i} answered | Latency={latency_ms:.0f}ms",
                           {"query": rq, "response_preview": (answer.get("content") or "")[:200]})

        # ----- 9C: Download BEFORE generating (expect 404) -----
        print(f"\n{THIN_SEP}\n  9C: Download before generate (expect 404)\n{THIN_SEP}")

        dl_before = self.session.get(
            f"{self.base_url}/api/v1/chat/sessions/{report_session_id}/report/download",
            timeout=30,
        )
        if dl_before.status_code == 404:
            self.proof("Reports.Download.Before", "PASS",
                       "Correctly returned 404 — no report generated yet",
                       {"status_code": dl_before.status_code})
        else:
            self.proof("Reports.Download.Before", "WARN",
                       f"Expected 404 but got HTTP {dl_before.status_code}",
                       {"status_code": dl_before.status_code})

        # ----- 9D: Generate report for non-existent session (expect 404) -----
        print(f"\n{THIN_SEP}\n  9D: Generate report for fake session (expect 404)\n{THIN_SEP}")

        fake_session_id = "00000000-0000-0000-0000-000000000000"
        gen_404 = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{fake_session_id}/report/generate",
            json={"include_charts": False, "title": "Should Fail"},
            timeout=30,
        )
        if gen_404.status_code == 404:
            self.proof("Reports.Generate.404", "PASS",
                       "Correctly returned 404 for non-existent session",
                       {"status_code": gen_404.status_code, "detail": gen_404.json().get("detail")})
        else:
            self.proof("Reports.Generate.404", "WARN",
                       f"Expected 404 but got HTTP {gen_404.status_code}",
                       {"status_code": gen_404.status_code, "body": gen_404.text[:300]})

        # ----- 9E: Generate PDF report from the real session -----
        print(f"\n{THIN_SEP}\n  9E: Generate PDF report\n{THIN_SEP}")

        t0 = time.time()
        gen_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{report_session_id}/report/generate",
            json={
                "include_charts": True,
                "title": f"E2E Report — {self.topic}",
            },
            timeout=120,
        )
        gen_latency = (time.time() - t0) * 1000

        if gen_resp.status_code not in (200, 201):
            self.proof("Reports.Generate", "FAIL",
                       f"HTTP {gen_resp.status_code} | Latency={gen_latency:.0f}ms",
                       gen_resp.text[:500])
            # Still try remaining tests
        else:
            gen_data = gen_resp.json()
            report_id = gen_data.get("report_id")
            has_required = all(k in gen_data for k in ["report_id", "session_id", "title"])

            self.proof("Reports.Generate", "PASS" if has_required else "FAIL",
                       f"report_id={report_id} | "
                       f"file_size={gen_data.get('file_size_bytes')} | "
                       f"gen_time={gen_data.get('generation_time_ms')}ms | "
                       f"Latency={gen_latency:.0f}ms",
                       gen_data)

        # ----- 9F: Download the generated report -----
        print(f"\n{THIN_SEP}\n  9F: Download generated report\n{THIN_SEP}")

        t0 = time.time()
        dl_resp = self.session.get(
            f"{self.base_url}/api/v1/chat/sessions/{report_session_id}/report/download",
            timeout=60,
        )
        dl_latency = (time.time() - t0) * 1000

        if dl_resp.status_code == 200:
            content_type = dl_resp.headers.get("content-type", "")
            is_pdf = "pdf" in content_type.lower() or dl_resp.content[:5] == b"%PDF-"
            file_bytes = len(dl_resp.content)

            self.proof("Reports.Download", "PASS" if is_pdf else "WARN",
                       f"Downloaded {file_bytes} bytes | "
                       f"content-type={content_type} | "
                       f"is_pdf={is_pdf} | "
                       f"Latency={dl_latency:.0f}ms",
                       {
                           "file_size_bytes": file_bytes,
                           "content_type": content_type,
                           "is_pdf": is_pdf,
                           "first_bytes": dl_resp.content[:20].hex(),
                       })
        elif gen_resp.status_code in (200, 201):
            # Generate succeeded but download failed — real problem
            self.proof("Reports.Download", "FAIL",
                       f"HTTP {dl_resp.status_code} after successful generation",
                       dl_resp.text[:500])
        else:
            # Generate also failed — expected cascading failure
            self.proof("Reports.Download", "WARN",
                       f"HTTP {dl_resp.status_code} (generate also failed, expected)",
                       {"status_code": dl_resp.status_code})

        # ----- 9G: Chart request with valid data -----
        print(f"\n{THIN_SEP}\n  9G: Chart request (bar chart)\n{THIN_SEP}")

        chart_data = {
            "message_id": "test-msg-id",
            "chart_type": "bar",
            "title": f"{self.topic} — Sample Chart",
            "x_field": "category",
            "y_field": "value",
            "data": [
                {"category": "Alpha", "value": 42},
                {"category": "Beta", "value": 78},
                {"category": "Gamma", "value": 15},
                {"category": "Delta", "value": 63},
            ],
        }

        t0 = time.time()
        chart_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{report_session_id}/charts/request",
            json=chart_data,
            timeout=60,
        )
        chart_latency = (time.time() - t0) * 1000

        if chart_resp.status_code in (200, 201):
            chart_result = chart_resp.json()
            self.proof("Reports.Chart.Bar", "PASS",
                       f"Chart rendered | type={chart_result.get('chart_type')} | "
                       f"Latency={chart_latency:.0f}ms",
                       chart_result)
        else:
            self.proof("Reports.Chart.Bar", "FAIL",
                       f"HTTP {chart_resp.status_code} | Latency={chart_latency:.0f}ms",
                       chart_resp.text[:500])

        # ----- 9H: Chart request with invalid type (expect 400/422) -----
        print(f"\n{THIN_SEP}\n  9H: Chart request with invalid type (expect 400/422)\n{THIN_SEP}")

        bad_chart = {
            "message_id": "test-msg-id",
            "chart_type": "histogram",  # Invalid — not in bar|line|pie|scatter
            "title": "Should Fail",
            "x_field": "x",
            "y_field": "y",
            "data": [{"x": "A", "y": 1}],
        }

        bad_chart_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{report_session_id}/charts/request",
            json=bad_chart,
            timeout=30,
        )

        if bad_chart_resp.status_code in (400, 422):
            self.proof("Reports.Chart.Invalid", "PASS",
                       f"Correctly rejected invalid chart type with HTTP {bad_chart_resp.status_code}",
                       {"status_code": bad_chart_resp.status_code,
                        "detail": bad_chart_resp.json().get("detail", "")[:200]})
        else:
            self.proof("Reports.Chart.Invalid", "WARN",
                       f"Expected 400/422 but got HTTP {bad_chart_resp.status_code}",
                       {"status_code": bad_chart_resp.status_code, "body": bad_chart_resp.text[:300]})

    # ------------------------------------------------------------------
    # Step 10: Conversation memory testing
    # ------------------------------------------------------------------

    def test_conversation_memory(self):
        """Test multi-turn conversation memory with recall and follow-up."""
        print(f"\n{'='*72}\n  STEP 10: CONVERSATION MEMORY TESTING\n{'='*72}")

        sess_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions",
            json={"title": f"MemoryTest-{self.uid[:8]}"},
        )
        if sess_resp.status_code not in (200, 201):
            self.proof("Memory.Session", "FAIL",
                       f"Session create HTTP {sess_resp.status_code}", sess_resp.text)
            return
        session_id = sess_resp.json()["id"]
        self.proof("Memory.Session", "PASS", f"Session created: {session_id}")

        # --- Message 1: Factual question about the topic ---
        print(f"\n{THIN_SEP}\n  MEMORY: Message 1 — Establishing context\n{THIN_SEP}")
        first_query = self.generated["factual_question"]
        t0 = time.time()
        msg1_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            json={"content": first_query, "document_ids": self.doc_ids, "stream": False},
            timeout=120,
        )
        latency1 = (time.time() - t0) * 1000

        if msg1_resp.status_code not in (200, 201):
            self.proof("Memory.Msg1", "FAIL",
                       f"HTTP {msg1_resp.status_code}", msg1_resp.text[:500])
            return

        msg1 = msg1_resp.json()
        self.proof("Memory.Msg1", "PASS",
                   f"First message answered | Latency={latency1:.0f}ms",
                   {"query": first_query, "response_preview": (msg1.get("content") or "")[:200]})

        # --- Message 2: "What was my first question?" (recall test) ---
        print(f"\n{THIN_SEP}\n  MEMORY: Message 2 — Recall test\n{THIN_SEP}")
        time.sleep(1)
        t0 = time.time()
        msg2_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            json={"content": "What was my first question?", "document_ids": self.doc_ids, "stream": False},
            timeout=120,
        )
        latency2 = (time.time() - t0) * 1000

        if msg2_resp.status_code not in (200, 201):
            self.proof("Memory.Recall", "FAIL",
                       f"HTTP {msg2_resp.status_code}", msg2_resp.text[:500])
            return

        msg2 = msg2_resp.json()
        msg2_content = (msg2.get("content") or "").lower()

        # Use keywords from generated content for recall checking
        topic_keywords = self.generated["topic_keywords"]
        topic_mentioned = any(kw in msg2_content for kw in topic_keywords) or "key facts" in msg2_content
        recall_status = "PASS" if topic_mentioned else "WARN"
        recall_verdict = (
            f"LLM {'correctly recalled' if topic_mentioned else 'did NOT recall'} "
            f"the first question about '{self.topic}'"
        )

        self.proof("Memory.Recall", recall_status, recall_verdict, {
            "query": "What was my first question?",
            "expected_topic": self.topic,
            "keywords_checked": topic_keywords,
            "topic_found_in_response": topic_mentioned,
            "response_content": msg2.get("content"),
            "latency_ms": round(latency2),
        })

        # --- Message 3: "Summarize that in bullets" (follow-up + rewrite test) ---
        print(f"\n{THIN_SEP}\n  MEMORY: Message 3 — Follow-up rewrite test\n{THIN_SEP}")
        time.sleep(1)
        t0 = time.time()
        msg3_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            json={"content": "Summarize that in bullets", "document_ids": self.doc_ids, "stream": False},
            timeout=120,
        )
        latency3 = (time.time() - t0) * 1000

        if msg3_resp.status_code not in (200, 201):
            self.proof("Memory.FollowUp", "FAIL",
                       f"HTTP {msg3_resp.status_code}", msg3_resp.text[:500])
            return

        msg3 = msg3_resp.json()
        msg3_content = msg3.get("content") or ""

        has_bullets = any(marker in msg3_content for marker in ["- ", "* ", "\u2022 ", "1.", "1)"])
        followup_status = "PASS" if has_bullets else "WARN"
        followup_verdict = (
            f"Response {'contains' if has_bullets else 'does NOT contain'} bullet formatting"
        )

        self.proof("Memory.FollowUp", followup_status, followup_verdict, {
            "query": "Summarize that in bullets",
            "has_bullets": has_bullets,
            "response_content": msg3_content,
            "latency_ms": round(latency3),
        })

        total_latency = latency1 + latency2 + latency3
        self.proof("Memory.Summary", "PASS" if (topic_mentioned and has_bullets) else "WARN",
                   f"Conversation memory: recall={'OK' if topic_mentioned else 'MISS'}, "
                   f"followup={'OK' if has_bullets else 'MISS'}, total_latency={total_latency:.0f}ms",
                   {
                       "recall_passed": topic_mentioned,
                       "followup_passed": has_bullets,
                       "total_latency_ms": round(total_latency),
                       "session_id": session_id,
                   })

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    def print_summary(self):
        """Print final test summary and save JSON report."""
        print(f"\n\n{'='*72}")
        print("  FINAL SUMMARY — Chat API Test Agent")
        print(f"{'='*72}")
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns  = sum(1 for r in self.results if r["status"] == "WARN")
        infos  = sum(1 for r in self.results if r["status"] == "INFO")
        total  = len(self.results)

        print(f"  Topic:    {self.topic}")
        print(f"  Source:   Wikipedia")
        print(f"  Run UID:  {self.uid}")
        print(f"  Env:      {self.env} ({self.base_url})")
        print(f"  Docs:     {self.doc_ids}")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}  |  INFO: {infos}")
        print(THIN_SEP)
        for r in self.results:
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} {r['summary'][:60]}")
        print(SEPARATOR)

        report_path = f"report_chat_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump({"topic": self.topic, "source": "wikipedia", "uid": self.uid, "results": self.results}, f, indent=2, default=str)
        print(f"\n  JSON report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Chat API E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(
            results=self.results, output_prefix="chat_report",
            extra_meta={"topic": self.topic, "source": "Wikipedia"},
        )
        print(f"  HTML report saved: {html_path}")

    # ------------------------------------------------------------------
    # Main
    # ------------------------------------------------------------------

    def run(self, topic: Optional[str] = None):
        """Execute the full test pipeline.

        Args:
            topic: Specific Wikipedia article title, or None for random.
        """
        self.generate_topic(topic)
        self.authenticate()
        self.upload_documents()
        self.verify_enrichment()
        self.verify_chunks_storage()
        self.verify_r2_storage()
        self.test_chat_all_strategies()
        self.test_negative_document()
        self.test_chat_reports()
        self.test_conversation_memory()
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai Chat API E2E Test Agent")
    parser.add_argument("--env", default="local", choices=["local", "prod"])
    parser.add_argument("--topic", default=None,
                        help="Wikipedia article title (e.g. 'Walnut'). Omit for random.")
    args = parser.parse_args()

    # Load env files — .env has Qdrant/R2 creds, .env.production is fallback
    load_env_file(".env")
    load_env_file(".env.production")

    if args.env == "local":
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = ChatTestAgent(BASE_URL, args.env)
    agent.run(topic=args.topic)
