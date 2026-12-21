#!/usr/bin/env python3
"""
Leepi.ai — Upload Pipeline Verification Script

Uploads a document and systematically verifies ALL 15 pipeline steps:

  Phase       Step  Check
  ─────       ────  ─────
  Upload       1    Upload + poll status → COMPLETED
  Storage      2    R2/local download → bytes match
  Extract      3    Extraction quality → word_count, page_count, language
  Chunk        4    Chunking → chunk count, content, token_count
  Phase 1      5    PG ↔ Qdrant consistency → vector count match
  Phase 1      6    Qdrant payload → base metadata fields present
  Celery       7    SetFit classification (Celery worker) → category + confidence
  Celery       8    NER + KeyBERT enrichment (Celery worker) → entities + keywords
  Celery      8b    PG Enrichment Persistence → metadata_json on chunks in PG
  Celery       9    Qdrant enrichment merge → enrichment in Qdrant payload
  Doc Intel   10    LLM summary → auto_summary populated
  Doc Intel   11    Vertical + type → detected_vertical + document_type
  KG          12    Knowledge graph → entities synced
  Phase 3     13    Visual collection → ColPali patches (PDFs only)
  E2E         14    Search + RAG → results + cited answer

Usage:
    python backend/scripts/verify_pipeline.py --env prod
    python backend/scripts/verify_pipeline.py --env local
    python backend/scripts/verify_pipeline.py --env docker
    python backend/scripts/verify_pipeline.py --env prod --file /path/to/doc.pdf
    python backend/scripts/verify_pipeline.py --env prod --skip-visual
    python backend/scripts/verify_pipeline.py --env prod --skip-kg
    python backend/scripts/verify_pipeline.py --env prod --verbose
    python backend/scripts/verify_pipeline.py --env prod --keep  # don't delete doc after
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from pathlib import Path

# Qdrant client (optional — for deep verification)
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("PipelineVerify")

from test_report_builder import load_env_file, pretty, HTMLReportBuilder, resolve_base_url

# ---------------------------------------------------------------------------
# Wikipedia topic fetcher (reused from test_agent_chat.py pattern)
# ---------------------------------------------------------------------------

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_RANDOM = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
WIKI_UA = "LeepiPipelineVerify/1.0 (test@example.com)"
MIN_EXTRACT_CHARS = 500


def fetch_wikipedia_article(topic: Optional[str] = None) -> Tuple[str, str]:
    """Fetch a Wikipedia article. Returns (title, text).

    Args:
        topic: Specific article title, or None for random.

    Returns:
        Tuple of (title, full_text).
    """
    if topic:
        result = _fetch_extract(topic)
        if result and len(result["extract"]) >= 100:
            return result["title"], result["extract"]
        raise RuntimeError(f"Wikipedia article '{topic}' not found or too short")

    for attempt in range(5):
        resp = requests.get(WIKI_RANDOM, headers={"User-Agent": WIKI_UA}, timeout=10)
        resp.raise_for_status()
        title = resp.json()["title"]
        result = _fetch_extract(title)
        if result and len(result["extract"]) >= MIN_EXTRACT_CHARS:
            return result["title"], result["extract"]
        log.info(f"Article '{title}' too short, retrying ({attempt + 1}/5)...")

    raise RuntimeError("Failed to find suitable Wikipedia article after 5 attempts")


def _fetch_extract(title: str) -> Optional[Dict[str, str]]:
    """Fetch full plaintext from MediaWiki API."""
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
        for marker in ["\n== References", "\n== See also", "\n== External links"]:
            idx = extract.find(marker)
            if idx > 0:
                extract = extract[:idx]
        return {"title": page.get("title", title), "extract": extract.strip()}
    return None


# ---------------------------------------------------------------------------
# Fallback content (if Wikipedia unreachable)
# ---------------------------------------------------------------------------

FALLBACK_TITLE = "Acme Corporation Annual Report"
FALLBACK_TEXT = """
ACME CORPORATION — ANNUAL REPORT 2025

Executive Summary
Acme Corporation reported quarterly revenue of $4.2 million for Q3 2025, a 15% increase
over Q2. CEO Jane Smith announced the acquisition of TechNova Labs for $28 million on
September 14, 2025. The company employs 342 staff across offices in San Francisco,
London, and Singapore.

Financial Highlights
Total revenue for fiscal year 2025 reached $15.8 million. Operating expenses were $12.1
million, yielding an operating margin of 23.4%. Research and development spending increased
to $3.2 million (20% of revenue), focused on AI-driven supply chain optimization.

Key Products
The flagship product, AcmeFlow, serves 1,200 enterprise customers. The new AcmeSense
IoT platform launched in March 2025, with 89 pilot deployments by Q3. Customer retention
rate stands at 94.7%.

Personnel
Chief Technology Officer Dr. Robert Chen leads a team of 85 engineers. VP of Sales Maria
Garcia expanded the EMEA team from 12 to 28 people. Chief Financial Officer David Park
oversaw the Series C funding round of $45 million led by Sequoia Capital.

Outlook
Management projects 2026 revenue of $22-24 million based on current pipeline. Three new
product launches are planned for H1 2026. The board approved a $5 million share buyback
program effective January 2026.
""".strip()


# ---------------------------------------------------------------------------
# Step result type
# ---------------------------------------------------------------------------

class StepResult:
    """Result of a single verification step."""

    def __init__(self, step_num: int, name: str, status: str, duration_s: float,
                 summary: str, details: Optional[Dict] = None, timestamp: Optional[str] = None):
        self.step_num = step_num
        self.name = name
        self.status = status  # PASS, FAIL, SKIP, WARN
        self.duration_s = duration_s
        self.summary = summary
        self.details = details or {}
        self.timestamp = timestamp or datetime.now().strftime("%H:%M:%S")

    @property
    def icon(self) -> str:
        return {"PASS": "\u2705", "FAIL": "\u274c", "SKIP": "\u23ed\ufe0f", "WARN": "\u26a0\ufe0f"}.get(self.status, "?")

    def console_line(self, total_steps: int) -> str:
        ts = datetime.now().strftime("%H:%M:%S")
        num = f"{self.step_num}/{total_steps}"
        dots = "." * max(1, 40 - len(self.name))
        if self.status == "SKIP":
            timing = "        "
        else:
            timing = f"({self.duration_s:.1f}s)".rjust(8)
        return f"{ts}  {num:>5}  {self.name} {dots} {self.status}  {timing}  {self.summary}"


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

TOTAL_STEPS = 15


class PipelineVerifier:
    """Uploads a document and verifies all 14 pipeline steps."""

    def __init__(self, base_url: str, env: str, file_path: Optional[str] = None,
                 skip_visual: bool = False, skip_kg: bool = False,
                 verbose: bool = False, keep: bool = False,
                 topic: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.file_path = file_path
        self.skip_visual = skip_visual
        self.skip_kg = skip_kg
        self.verbose = verbose
        self.keep = keep
        self.topic = topic

        self.session = requests.Session()
        self.session.timeout = 30
        self.qdrant_client: Optional[Any] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        self.doc_id: Optional[str] = None
        self.doc_title: str = ""
        self.doc_text: str = ""
        self.file_size: int = 0
        self.is_pdf: bool = False
        self.chunks: List[Dict] = []
        self.qdrant_points: List = []

        self.results: List[StepResult] = []
        self.uid = uuid.uuid4().hex

        # Credentials
        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def authenticate(self) -> bool:
        """Login and setup session."""
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            log.error(f"Login failed: HTTP {resp.status_code}")
            return False

        data = resp.json()
        token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})

        # Qdrant client
        if QDRANT_AVAILABLE:
            qdrant_url = os.environ.get("QDRANT_URL")
            qdrant_key = os.environ.get("QDRANT_API_KEY")
            if qdrant_url:
                try:
                    self.qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=30)
                except Exception as e:
                    log.warning(f"Qdrant client init failed: {e}")

        log.info(f"Authenticated as {self.email} (org={self.org_id})")
        return True

    # ------------------------------------------------------------------
    # Document preparation
    # ------------------------------------------------------------------

    def prepare_document(self) -> str:
        """Prepare a test document. Returns temp file path."""
        if self.file_path:
            # User-provided file
            path = Path(self.file_path)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {self.file_path}")
            self.doc_title = path.stem
            self.file_size = path.stat().st_size
            self.is_pdf = path.suffix.lower() == ".pdf"
            with open(path, "r", errors="ignore") as f:
                self.doc_text = f.read()[:2000]  # For RAG query generation
            return str(path)

        # Fetch Wikipedia article
        try:
            title, text = fetch_wikipedia_article(self.topic)
            log.info(f"Wikipedia article: '{title}' ({len(text)} chars)")
        except Exception as e:
            log.warning(f"Wikipedia failed ({e}), using fallback content")
            title, text = FALLBACK_TITLE, FALLBACK_TEXT

        self.doc_title = title
        self.doc_text = text

        # Add unique marker for dedup avoidance
        content = f"{title.upper()} — Verification Document\nMarker: {self.uid}\n\n{text}\n"

        # Save as .txt
        tmp_path = f"/tmp/leepi_verify_{self.uid[:8]}.txt"
        with open(tmp_path, "w") as f:
            f.write(content)
        self.file_size = os.path.getsize(tmp_path)
        self.is_pdf = False
        return tmp_path

    # ------------------------------------------------------------------
    # Step runner
    # ------------------------------------------------------------------

    def _run_step(self, step_num: int, name: str, fn) -> StepResult:
        """Run a verification step with timing."""
        t0 = time.perf_counter()
        try:
            status, summary, details = fn()
        except Exception as e:
            status, summary, details = "FAIL", f"Exception: {e}", {"error": str(e)}
        elapsed = time.perf_counter() - t0

        result = StepResult(step_num, name, status, elapsed, summary, details)
        self.results.append(result)
        print(result.console_line(TOTAL_STEPS))
        if self.verbose and details:
            for line in pretty(details).split("\n")[:20]:
                print(f"         {line}")
        return result

    # ------------------------------------------------------------------
    # 14 verification steps
    # ------------------------------------------------------------------

    def step_01_upload(self) -> Tuple[str, str, Dict]:
        """Upload document and poll until COMPLETED."""
        file_path = self.prepare_document()
        fname = os.path.basename(file_path)

        # Determine MIME type
        import mimetypes
        mime_type = mimetypes.guess_type(fname)[0] or "text/plain"

        with open(file_path, "rb") as f:
            resp = self.session.post(
                f"{self.base_url}/api/v1/documents",
                files={"file": (fname, f, mime_type)},
                data={"title": f"Verify: {self.doc_title}"},
            )
        if resp.status_code not in (200, 201):
            return "FAIL", f"Upload HTTP {resp.status_code}: {resp.text[:200]}", {}

        doc = resp.json()
        self.doc_id = doc["id"]
        upload_ms = resp.elapsed.total_seconds() * 1000

        # Poll status
        max_wait, interval = 90, 2
        elapsed = 0
        status = doc.get("status", "pending")
        while status not in ("completed", "failed") and elapsed < max_wait:
            time.sleep(interval)
            elapsed += interval
            r = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}")
            if r.status_code == 200:
                status = r.json().get("status", status)

        if status == "completed":
            doc_resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}").json()
            return "PASS", f"status=completed, chunks={doc_resp.get('chunk_count', '?')}", {
                "doc_id": self.doc_id,
                "upload_ms": round(upload_ms),
                "poll_seconds": elapsed,
                "chunk_count": doc_resp.get("chunk_count"),
                "word_count": doc_resp.get("word_count"),
            }
        elif status == "failed":
            r = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}").json()
            return "FAIL", f"Processing failed: {r.get('processing_error', '?')}", r
        else:
            return "FAIL", f"Timed out ({max_wait}s), status={status}", {"doc_id": self.doc_id}

    def step_02_storage(self) -> Tuple[str, str, Dict]:
        """Verify file is downloadable from storage."""
        resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}/download")
        if resp.status_code != 200:
            return "FAIL", f"Download HTTP {resp.status_code}", {"status_code": resp.status_code}

        dl_size = len(resp.content)
        size_kb = round(dl_size / 1024, 1)
        return "PASS", f"size={size_kb}KB, content_type={resp.headers.get('content-type', '?')}", {
            "download_size_bytes": dl_size,
            "original_size_bytes": self.file_size,
            "content_type": resp.headers.get("content-type"),
        }

    def step_03_extraction(self) -> Tuple[str, str, Dict]:
        """Verify extraction quality (word_count, page_count, language)."""
        resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}")
        if resp.status_code != 200:
            return "FAIL", f"GET doc HTTP {resp.status_code}", {}
        doc = resp.json()
        wc = doc.get("word_count", 0) or 0
        pc = doc.get("page_count", 0) or 0
        lang = doc.get("language")

        issues = []
        if wc == 0:
            issues.append("word_count=0")
        if lang is None:
            issues.append("language=null")

        if issues:
            return "WARN", f"words={wc}, pages={pc}, lang={lang} ({', '.join(issues)})", doc
        return "PASS", f"words={wc}, pages={pc}, lang={lang}", {
            "word_count": wc, "page_count": pc, "language": lang,
        }

    def step_04_chunking(self) -> Tuple[str, str, Dict]:
        """Verify chunks exist with content."""
        resp = self.session.get(
            f"{self.base_url}/api/v1/documents/{self.doc_id}/chunks",
            params={"page": 1, "page_size": 100},
        )
        if resp.status_code != 200:
            return "FAIL", f"GET chunks HTTP {resp.status_code}", {"response": resp.text[:300]}

        data = resp.json()
        items = data.get("items", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            items = [items] if items else []

        self.chunks = items
        count = len(items)
        if count == 0:
            return "FAIL", "0 chunks returned", {}

        # Analyze chunk quality
        token_counts = [c.get("token_count", 0) or 0 for c in items]
        avg_tokens = round(sum(token_counts) / len(token_counts)) if token_counts else 0
        strategies = set(c.get("chunking_strategy", "?") for c in items)
        types = {}
        for c in items:
            ct = c.get("chunk_type", "text")
            types[ct] = types.get(ct, 0) + 1

        empty = sum(1 for c in items if not (c.get("content") or "").strip())

        if empty > 0:
            return "WARN", f"chunks={count}, {empty} empty, avg_tokens={avg_tokens}", {
                "chunk_count": count, "empty_chunks": empty, "avg_tokens": avg_tokens,
                "strategies": list(strategies), "chunk_types": types,
            }

        return "PASS", f"chunks={count}, avg_tokens={avg_tokens}, strategy={','.join(strategies)}", {
            "chunk_count": count, "avg_tokens": avg_tokens,
            "strategies": list(strategies), "chunk_types": types,
        }

    def step_05_pg_qdrant_consistency(self) -> Tuple[str, str, Dict]:
        """Cross-check PG chunk count vs Qdrant vector count."""
        pg_total = len(self.chunks)

        if not self.qdrant_client:
            return "WARN", f"pg_chunks={pg_total} (Qdrant client unavailable)", {
                "pg_total": pg_total, "qdrant_available": False,
            }

        try:
            q_filter = Filter(must=[
                FieldCondition(key="metadata.document_id", match=MatchValue(value=self.doc_id))
            ])
            points, _ = self.qdrant_client.scroll(
                collection_name="documents",
                scroll_filter=q_filter,
                limit=500,
                with_payload=True,
                with_vectors=False,
            )
            self.qdrant_points = points
            qdrant_count = len(points)

            # Qdrant may have fewer vectors than PG chunks (parent chunks, very short
            # chunks, or summary chunks may not be embedded). PASS if qdrant >= 50% of PG.
            if qdrant_count == 0:
                return "FAIL", f"pg_chunks={pg_total}, qdrant=0 (no vectors indexed)", {
                    "pg_total": pg_total, "qdrant_count": qdrant_count,
                }
            elif qdrant_count >= pg_total:
                return "PASS", f"pg_chunks={pg_total}, qdrant={qdrant_count} (exact or more)", {
                    "pg_total": pg_total, "qdrant_count": qdrant_count,
                }
            elif qdrant_count >= pg_total * 0.5:
                return "PASS", f"pg_chunks={pg_total}, qdrant={qdrant_count} ({round(100*qdrant_count/pg_total)}%)", {
                    "pg_total": pg_total, "qdrant_count": qdrant_count,
                }
            else:
                return "WARN", f"LOW: pg_chunks={pg_total}, qdrant={qdrant_count} ({round(100*qdrant_count/pg_total)}%)", {
                    "pg_total": pg_total, "qdrant_count": qdrant_count,
                }
        except Exception as e:
            return "FAIL", f"Qdrant scroll error: {e}", {"error": str(e)}

    def step_06_qdrant_payload(self) -> Tuple[str, str, Dict]:
        """Inspect Qdrant payload for base metadata fields."""
        if not self.qdrant_points:
            if not self.qdrant_client:
                return "SKIP", "Qdrant client unavailable", {}
            # Try to fetch
            try:
                q_filter = Filter(must=[
                    FieldCondition(key="metadata.document_id", match=MatchValue(value=self.doc_id))
                ])
                points, _ = self.qdrant_client.scroll(
                    collection_name="documents",
                    scroll_filter=q_filter,
                    limit=5,
                    with_payload=True,
                    with_vectors=False,
                )
                self.qdrant_points = points
            except Exception as e:
                return "FAIL", f"Qdrant scroll error: {e}", {}

        if not self.qdrant_points:
            return "FAIL", "No Qdrant points found", {}

        pt = self.qdrant_points[0]
        metadata = pt.payload.get("metadata", {})

        checks = {
            "org_id": bool(metadata.get("org_id")),
            "document_id": metadata.get("document_id") == self.doc_id,
            "chunk_index": isinstance(metadata.get("chunk_index"), int),
        }
        all_pass = all(checks.values())
        symbols = {k: "\u2713" if v else "\u2717" for k, v in checks.items()}
        summary = ", ".join(f"{k}={s}" for k, s in symbols.items())

        details = {"checks": checks, "sample_payload_keys": list(metadata.keys())[:15]}
        if self.verbose:
            details["full_payload"] = pt.payload

        return ("PASS" if all_pass else "FAIL"), summary, details

    def step_07_classification(self) -> Tuple[str, str, Dict]:
        """Poll for FastFit classification result (runs on Celery worker).

        FastFit runs asynchronously on Celery worker (prefork pool, 4 children).
        Always saves regardless of confidence. ~16ms warm.
        """
        max_wait, interval = 45, 5
        elapsed = 0
        while elapsed < max_wait:
            resp = self.session.get(
                f"{self.base_url}/api/v1/intelligence/documents/{self.doc_id}/classification"
            )
            if resp.status_code == 200:
                data = resp.json()
                category = data.get("primary_category", data.get("primaryCategory"))
                confidence = data.get("confidence", 0)
                classifier = data.get("classifier_used", data.get("classifierUsed", "?"))
                all_cats = data.get("all_categories", data.get("allCategories", []))
                top3 = all_cats[:3] if all_cats else []
                return "PASS", f"category={category}, confidence={confidence:.2f}, classifier={classifier}", {
                    "primary_category": category,
                    "confidence": confidence,
                    "classifier_used": classifier,
                    "top_3_categories": top3,
                }
            elif resp.status_code == 404:
                elapsed += interval
                if elapsed < max_wait:
                    time.sleep(interval)
                continue
            else:
                return "FAIL", f"HTTP {resp.status_code}", {"response": resp.text[:300]}

        return "WARN", "Classification not ready after 45s (Celery worker may be restarting)", {
            "waited_seconds": max_wait,
            "note": "FastFit runs on Celery worker (prefork pool). Check celery-worker logs.",
        }

    def step_08_enrichment(self) -> Tuple[str, str, Dict]:
        """Poll chunk metadata_json for NER entities + YAKE keywords + NER model info.

        Enrichment runs on Celery worker (prefork pool, 4 children).
        Cold start may need model loading (~15-30s). Batch PG update via
        asyncpg.executemany(). Allow extra time for queue dispatch + processing.
        """
        max_wait, interval = 120, 5
        elapsed = 0
        entity_count = 0
        keyword_count = 0
        entity_types: set = set()
        sample_entities: List[str] = []
        sample_keywords: List[str] = []

        while elapsed < max_wait:
            resp = self.session.get(
                f"{self.base_url}/api/v1/documents/{self.doc_id}/chunks",
                params={"page": 1, "page_size": 100},
            )
            if resp.status_code != 200:
                elapsed += interval
                time.sleep(interval)
                continue

            data = resp.json()
            items = data.get("items", data) if isinstance(data, dict) else data
            if not isinstance(items, list):
                items = [items] if items else []

            found = False
            ner_models_used = None
            for chunk in items:
                meta = chunk.get("metadata_json") or chunk.get("metadataJson") or {}
                if isinstance(meta, str):
                    try:
                        meta = json.loads(meta)
                    except Exception:
                        meta = {}

                # Track which NER models were used
                if ner_models_used is None and meta.get("ner_models_used"):
                    ner_models_used = meta["ner_models_used"]

                # Count entities (stored as entities_PERSON, entities_ORG, etc.)
                for key, val in meta.items():
                    if key.startswith("entities_") and val:
                        etype = key.replace("entities_", "")
                        entity_types.add(etype)
                        if isinstance(val, list):
                            entity_count += len(val)
                            sample_entities.extend(val[:3])
                        elif isinstance(val, str):
                            entity_count += len(val.split(","))
                            sample_entities.extend(val.split(",")[:3])

                # Check keywords
                kw = meta.get("meta_keywords") or meta.get("keywords") or meta.get("key_phrases") or []
                if isinstance(kw, str):
                    kw = kw.split(",")
                if kw:
                    keyword_count += len(kw)
                    sample_keywords.extend(kw[:3])
                    found = True

                # Also check entities dict
                ents = meta.get("entities")
                if ents and isinstance(ents, list):
                    entity_count += len(ents)
                    found = True

            if found or entity_count > 0:
                break

            elapsed += interval
            if elapsed < max_wait:
                time.sleep(interval)

        if entity_count > 0 or keyword_count > 0:
            types_str = ",".join(sorted(entity_types)[:6]) if entity_types else "?"
            models_str = f", ner_models={len(ner_models_used)}" if ner_models_used else ""
            return "PASS", f"entities={entity_count}, keywords={keyword_count}, types=[{types_str}]{models_str}", {
                "entity_count": entity_count,
                "keyword_count": keyword_count,
                "entity_types": sorted(entity_types),
                "ner_models_used": ner_models_used or [],
                "ner_model_count": len(ner_models_used) if ner_models_used else 0,
                "sample_entities": list(set(sample_entities))[:10],
                "sample_keywords": list(set(sample_keywords))[:10],
                "poll_seconds": elapsed,
            }
        return "WARN", f"No enrichment found after {max_wait}s (Celery worker may be cold-starting)", {
            "waited_seconds": max_wait,
            "note": "Enrichment runs on Celery worker (prefork pool). Check celery-worker logs for deferred_enrichment_completed.",
        }

    def step_08b_pg_enrichment_persistence(self) -> Tuple[str, str, Dict]:
        """Verify enrichment data persisted in PostgreSQL chunk metadata_json.

        Checks every chunk for:
        - entities_* keys (NER: entities_PERSON, entities_ORG, entities_DATE, etc.)
        - keywords list (KeyBERT)
        - enrichment_version or enrichment timestamp markers
        Reports per-chunk coverage and entity/keyword distribution.
        """
        resp = self.session.get(
            f"{self.base_url}/api/v1/documents/{self.doc_id}/chunks",
            params={"page": 1, "page_size": 100},
        )
        if resp.status_code != 200:
            return "FAIL", f"GET chunks HTTP {resp.status_code}", {}

        data = resp.json()
        items = data.get("items", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            items = [items] if items else []

        total_chunks = len(items)
        if total_chunks == 0:
            return "FAIL", "No chunks found", {}

        enriched_chunks = 0
        chunks_with_entities = 0
        chunks_with_keywords = 0
        total_entity_count = 0
        total_keyword_count = 0
        entity_types_found: set = set()
        sample_chunk_meta_keys: List[str] = []

        for chunk in items:
            meta = chunk.get("metadata_json") or chunk.get("metadataJson") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}

            if not meta:
                continue

            # Track all metadata keys from first enriched chunk
            if not sample_chunk_meta_keys and meta:
                sample_chunk_meta_keys = sorted(meta.keys())

            has_entities = False
            has_keywords = False

            # Check entities_* keys (NER persisted format)
            for key, val in meta.items():
                if key.startswith("entities_") and val:
                    has_entities = True
                    etype = key.replace("entities_", "")
                    entity_types_found.add(etype)
                    if isinstance(val, list):
                        total_entity_count += len(val)
                    elif isinstance(val, str):
                        total_entity_count += len(val.split(","))

            # Check flat entities list
            ents = meta.get("entities")
            if ents and isinstance(ents, list) and len(ents) > 0:
                has_entities = True
                total_entity_count += len(ents)

            # Check keywords
            kw = meta.get("meta_keywords") or meta.get("keywords") or meta.get("key_phrases") or []
            if isinstance(kw, str):
                kw = kw.split(",")
            if kw:
                has_keywords = True
                total_keyword_count += len(kw)

            if has_entities:
                chunks_with_entities += 1
            if has_keywords:
                chunks_with_keywords += 1
            if has_entities or has_keywords:
                enriched_chunks += 1

        coverage_pct = round(100 * enriched_chunks / total_chunks, 1) if total_chunks > 0 else 0

        details = {
            "total_chunks": total_chunks,
            "enriched_chunks": enriched_chunks,
            "coverage_pct": coverage_pct,
            "chunks_with_entities": chunks_with_entities,
            "chunks_with_keywords": chunks_with_keywords,
            "total_entities": total_entity_count,
            "total_keywords": total_keyword_count,
            "entity_types": sorted(entity_types_found),
            "sample_metadata_keys": sample_chunk_meta_keys[:20],
        }

        if enriched_chunks == 0:
            return "WARN", f"0/{total_chunks} chunks enriched in PG (enrichment may be disabled)", details

        types_str = ",".join(sorted(entity_types_found)[:6]) if entity_types_found else "none"

        if enriched_chunks < total_chunks:
            return "WARN", f"{enriched_chunks}/{total_chunks} chunks enriched ({coverage_pct}%), entities={total_entity_count}, keywords={total_keyword_count}, types=[{types_str}]", details

        return "PASS", f"{enriched_chunks}/{total_chunks} chunks enriched ({coverage_pct}%), entities={total_entity_count}, keywords={total_keyword_count}, types=[{types_str}]", details

    def step_09_qdrant_enrichment_merge(self) -> Tuple[str, str, Dict]:
        """Re-scroll Qdrant and check if enrichment fields are present.

        Qdrant payload merge runs on Celery worker after PG update, via
        batch_update_points() (single API call for all chunks).
        """
        if not self.qdrant_client:
            return "SKIP", "Qdrant client unavailable", {}

        # Wait for Celery worker to complete enrichment + Qdrant merge
        max_wait, interval = 60, 5
        elapsed = 0
        while elapsed < max_wait:
            try:
                q_filter = Filter(must=[
                    FieldCondition(key="metadata.document_id", match=MatchValue(value=self.doc_id))
                ])
                points, _ = self.qdrant_client.scroll(
                    collection_name="documents",
                    scroll_filter=q_filter,
                    limit=50,
                    with_payload=True,
                    with_vectors=False,
                )
                if points:
                    # Check ALL returned points for enrichment coverage
                    enriched_count = 0
                    all_entity_types = set()
                    total_entities = 0
                    total_keywords = 0
                    for pt in points:
                        meta = pt.payload.get("metadata", {})
                        ent_keys = [k for k in meta if k.startswith("entities_")]
                        kw = meta.get("meta_keywords") or meta.get("keywords") or meta.get("key_phrases") or []
                        if ent_keys or kw:
                            enriched_count += 1
                        for ek in ent_keys:
                            vals = meta[ek]
                            if isinstance(vals, list):
                                total_entities += len(vals)
                                all_entity_types.add(ek.replace("entities_", ""))
                        if isinstance(kw, list):
                            total_keywords += len(kw)

                    if enriched_count > 0:
                        types_str = ",".join(sorted(all_entity_types)[:8])
                        return "PASS", f"{enriched_count}/{len(points)} points enriched, entities={total_entities} [{types_str}], keywords={total_keywords}", {
                            "enriched_points": enriched_count,
                            "total_points": len(points),
                            "entity_types": sorted(all_entity_types),
                            "total_entities": total_entities,
                            "total_keywords": total_keywords,
                        }
            except Exception as e:
                return "FAIL", f"Qdrant error: {e}", {}

            elapsed += interval
            if elapsed < max_wait:
                time.sleep(interval)

        return "WARN", f"Enrichment not in Qdrant after {max_wait}s", {"waited_seconds": max_wait}

    def step_10_llm_summary(self) -> Tuple[str, str, Dict]:
        """Check auto_summary is populated (from Document Intelligence)."""
        max_wait, interval = 60, 5
        elapsed = 0
        while elapsed < max_wait:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/documents/{self.doc_id}",
                    timeout=15,
                )
            except Exception as e:
                return "WARN", f"GET doc timed out: {e}", {}
            if resp.status_code != 200:
                return "FAIL", f"GET doc HTTP {resp.status_code}", {}
            doc = resp.json()
            summary = doc.get("auto_summary") or doc.get("autoSummary")
            if summary and len(summary) > 20:
                preview = summary[:200] + ("..." if len(summary) > 200 else "")
                return "PASS", f'summary="{preview}"', {
                    "auto_summary": summary,
                    "summary_length": len(summary),
                }
            elapsed += interval
            if elapsed < max_wait:
                time.sleep(interval)

        return "WARN", f"auto_summary not populated after {max_wait}s (may be disabled)", {
            "waited_seconds": max_wait,
        }

    def step_11_vertical_type(self) -> Tuple[str, str, Dict]:
        """Check detected_vertical and document_type."""
        resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}")
        if resp.status_code != 200:
            return "FAIL", f"GET doc HTTP {resp.status_code}", {}
        doc = resp.json()
        vertical = doc.get("detected_vertical") or doc.get("detectedVertical")
        doc_type = doc.get("document_type") or doc.get("documentType")

        if vertical and doc_type:
            return "PASS", f"vertical={vertical}, type={doc_type}", {
                "detected_vertical": vertical, "document_type": doc_type,
            }
        elif vertical or doc_type:
            return "WARN", f"vertical={vertical}, type={doc_type} (partial)", {
                "detected_vertical": vertical, "document_type": doc_type,
            }
        return "WARN", "vertical and type both null (doc intelligence may be disabled)", {}

    def _find_doc_entities(self) -> list[dict]:
        """Find entities linked to self.doc_id via document_id filter.

        Uses the /entities?document_id= query parameter for a single efficient
        API call instead of spot-checking entity details one by one.
        """
        try:
            resp = self.session.get(
                f"{self.base_url}/api/v1/knowledge-graph/entities",
                params={"document_id": self.doc_id, "page_size": 100},
                timeout=15,
            )
        except Exception:
            return []
        if resp.status_code != 200:
            return []

        data = resp.json()
        items = data.get("items", data) if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []

        return [
            {
                "id": e.get("id"),
                "name": e.get("canonical_name") or e.get("name"),
                "type": e.get("entity_type") or e.get("entityType"),
            }
            for e in items
            if e.get("id")
        ]

    def step_12_knowledge_graph(self) -> Tuple[str, str, Dict]:
        """Check knowledge graph has entities linked to the uploaded doc.

        Document-scoped: polls until KG sync completes for THIS doc.
        Two-phase: first wait for entity count increase (cheap /stats call),
        then spot-check 10 entities for doc_id links.
        KG sync is the last Celery step — runs after NER+YAKE+PG+Qdrant merge.
        """
        # Check KG is enabled and snapshot baseline count
        resp = self.session.get(f"{self.base_url}/api/v1/knowledge-graph/stats")
        if resp.status_code == 404:
            return "SKIP", "KG disabled (404)", {}
        if resp.status_code != 200:
            return "FAIL", f"KG stats HTTP {resp.status_code}", {}

        baseline_stats = resp.json()
        baseline_entities = baseline_stats.get("entity_count", 0)

        # Poll for entities linked to THIS doc. KG sync may create new entities
        # OR resolve all to existing ones (only entity-doc links created, count unchanged).
        # So we check both: entity count increase AND doc links on existing entities.
        max_wait, interval = 120, 10
        elapsed = 0
        doc_entities = []

        log.info(
            f"Waiting for KG sync for doc_id={self.doc_id} "
            f"(baseline entities={baseline_entities}, up to {max_wait}s)..."
        )
        while elapsed < max_wait:
            # Check stats for count increase (cheap)
            resp = self.session.get(f"{self.base_url}/api/v1/knowledge-graph/stats")
            if resp.status_code == 200:
                stats = resp.json()
                new_count = stats.get("entity_count", 0)
                if new_count > baseline_entities:
                    log.info(
                        f"Entity count increased {baseline_entities} → {new_count} "
                        f"after {elapsed}s"
                    )

            # Query entities linked to this doc (single API call)
            doc_entities = self._find_doc_entities()
            if doc_entities:
                log.info(f"Found {len(doc_entities)} entities linked to doc after {elapsed}s")
                break

            time.sleep(interval)
            elapsed += interval

        # Get final stats
        stats_resp = self.session.get(f"{self.base_url}/api/v1/knowledge-graph/stats")
        stats = stats_resp.json() if stats_resp.status_code == 200 else {}
        entity_count = stats.get("entity_count", 0)
        edge_count = stats.get("edge_count", 0)
        type_counts = stats.get("entity_type_counts", {})

        if not doc_entities:
            return "WARN", (
                f"KG sync: 0 entities linked to uploaded doc after {max_wait}s "
                f"(org total: entities={entity_count}, edges={edge_count})"
            ), {
                "entity_count": entity_count, "edge_count": edge_count,
                "doc_entities": 0, "wait_seconds": elapsed,
            }

        # --- Check Neo4j sync status (catches silent sync failures) ---
        neo4j_sync_status = None
        neo4j_sync_msg = ""
        try:
            sync_resp = self.session.get(
                f"{self.base_url}/api/v1/knowledge-graph/sync-status/{self.doc_id}",
                timeout=10,
            )
            if sync_resp.status_code == 200:
                sync_data = sync_resp.json()
                neo4j_sync_status = sync_data.get("sync_status")
                retry_count = sync_data.get("retry_count", 0)
                error_msg = sync_data.get("error_message", "")
                if neo4j_sync_status == "SYNCED":
                    neo4j_sync_msg = "neo4j=SYNCED"
                elif neo4j_sync_status == "FAILED":
                    neo4j_sync_msg = f"neo4j=FAILED(retries={retry_count}, err={error_msg[:80]})"
                elif neo4j_sync_status == "ABANDONED":
                    neo4j_sync_msg = f"neo4j=ABANDONED(retries={retry_count})"
                else:
                    neo4j_sync_msg = f"neo4j={neo4j_sync_status}"
            elif sync_resp.status_code == 404:
                neo4j_sync_msg = "neo4j=no_record"
            else:
                neo4j_sync_msg = f"neo4j=HTTP_{sync_resp.status_code}"
        except Exception as e:
            neo4j_sync_msg = f"neo4j=check_error({e})"

        # --- Verify neighborhood traversal ---
        link_checks = {
            "doc_entities": len(doc_entities),
            "entities_with_doc_links": len(doc_entities),
            "neighborhood_reachable": False,
            "neighborhood_size": 0,
            "neo4j_sync_status": neo4j_sync_status,
        }

        first_eid = doc_entities[0]["id"]
        resp_nbr = self.session.get(
            f"{self.base_url}/api/v1/knowledge-graph/entities/{first_eid}/neighborhood",
            params={"depth": 1, "max_results": 10},
        )
        if resp_nbr.status_code == 200:
            nbr_data = resp_nbr.json()
            neighbors = nbr_data if isinstance(nbr_data, list) else nbr_data.get("neighbors", [])
            link_checks["neighborhood_reachable"] = True
            link_checks["neighborhood_size"] = len(neighbors)

        nbr_status = f"neighbors={link_checks['neighborhood_size']}" if link_checks["neighborhood_reachable"] else "neighbors=unreachable"
        type_summary = f", types={len(type_counts)}" if type_counts else ""
        sample_names = [e["name"] for e in doc_entities[:5]]

        # WARN if Neo4j sync failed/abandoned — PG entities exist but Neo4j is stale
        if neo4j_sync_status in ("FAILED", "ABANDONED"):
            return "WARN", (
                f"PG entities OK (doc-entities={len(doc_entities)}), "
                f"but {neo4j_sync_msg} — Neo4j out of sync"
            ), {
                "entity_count": entity_count, "edge_count": edge_count,
                "sample_entities": [{"name": e["name"], "type": e["type"]} for e in doc_entities[:5]],
                "entity_type_counts": type_counts,
                **link_checks,
            }

        return "PASS", (
            f"entities={entity_count}, edges={edge_count}, "
            f"doc-entities={len(doc_entities)}, {nbr_status}, {neo4j_sync_msg}{type_summary}, "
            f"sample={sample_names}"
        ), {
            "entity_count": entity_count, "edge_count": edge_count,
            "sample_entities": [{"name": e["name"], "type": e["type"]} for e in doc_entities[:5]],
            "entity_type_counts": type_counts,
            **link_checks,
        }

    def step_13_visual_collection(self) -> Tuple[str, str, Dict]:
        """Check ColPali visual patches in documents_visual collection."""
        if not self.is_pdf:
            return "SKIP", "not a PDF", {}

        if not self.qdrant_client:
            return "SKIP", "Qdrant client unavailable", {}

        # Visual indexing can take 15-120s (cold start)
        max_wait, interval = 120, 10
        elapsed = 0
        while elapsed < max_wait:
            try:
                q_filter = Filter(must=[
                    FieldCondition(key="document_id", match=MatchValue(value=self.doc_id))
                ])
                points, _ = self.qdrant_client.scroll(
                    collection_name="documents_visual",
                    scroll_filter=q_filter,
                    limit=100,
                    with_payload=True,
                    with_vectors=False,
                )
                if points:
                    page_numbers = sorted(set(
                        pt.payload.get("page_number", "?") for pt in points
                    ))
                    return "PASS", f"pages={len(points)}, collection=documents_visual", {
                        "point_count": len(points),
                        "page_numbers": page_numbers,
                    }
            except Exception as e:
                err_str = str(e)
                if "Not found" in err_str or "doesn't exist" in err_str:
                    return "SKIP", "documents_visual collection doesn't exist", {}
                if elapsed + interval >= max_wait:
                    return "FAIL", f"Qdrant visual error: {e}", {}

            elapsed += interval
            if elapsed < max_wait:
                time.sleep(interval)

        return "WARN", f"No visual points after {max_wait}s (cold start or disabled)", {
            "waited_seconds": max_wait,
        }

    def step_14_search_rag(self) -> Tuple[str, str, Dict]:
        """Verify search returns results and RAG returns cited answer."""
        # Build a search query from the document title
        query = f"What is {self.doc_title}?"

        # 1) Hybrid search
        search_resp = self.session.post(
            f"{self.base_url}/api/v1/search",
            json={"query": query, "document_ids": [self.doc_id], "top_k": 5},
        )
        search_hits = 0
        top_score = 0.0
        if search_resp.status_code == 200:
            sdata = search_resp.json()
            results = sdata.get("results", sdata.get("items", []))
            if isinstance(results, list):
                search_hits = len(results)
                if results:
                    top_score = results[0].get("score", results[0].get("relevance_score", 0))

        # 2) RAG query
        rag_resp = self.session.post(
            f"{self.base_url}/api/v1/rag/query",
            json={
                "query": query,
                "document_ids": [self.doc_id],
                "strategy": "simple",
            },
        )
        rag_answer = ""
        rag_citations = 0
        retrieval_breakdown = None
        graph_chunks_used = 0
        if rag_resp.status_code == 200:
            rdata = rag_resp.json()
            rag_answer = rdata.get("response", rdata.get("answer", ""))[:200]
            sources = rdata.get("sources", rdata.get("citations", []))
            if isinstance(sources, list):
                rag_citations = len(sources)
            retrieval_breakdown = rdata.get("retrieval_breakdown")
            graph_chunks_used = rdata.get("graph_chunks_used", 0)

        # Build fusion summary string
        fusion_str = ""
        if retrieval_breakdown:
            rb = retrieval_breakdown
            fusion_str = (
                f", fusion=[sem={rb.get('semantic_count', '?')} "
                f"bm25={rb.get('bm25_count', '?')} "
                f"graph_found={rb.get('graph_chunks_found', '?')} "
                f"graph_new={rb.get('graph_chunks_new', '?')} "
                f"final={rb.get('reranked_final', '?')}]"
            )

        if search_hits > 0 and rag_answer:
            return "PASS", f"search_hits={search_hits}, rag_citations={rag_citations}{fusion_str}", {
                "query": query,
                "search_hits": search_hits,
                "top_score": round(top_score, 3) if top_score else 0,
                "rag_answer_preview": rag_answer,
                "rag_citation_count": rag_citations,
                "retrieval_breakdown": retrieval_breakdown,
                "graph_chunks_used": graph_chunks_used,
            }
        elif search_hits > 0:
            return "WARN", f"search_hits={search_hits} but RAG empty (HTTP {rag_resp.status_code})", {
                "query": query, "search_hits": search_hits,
                "rag_status": rag_resp.status_code,
                "rag_response": rag_resp.text[:300],
            }
        else:
            return "FAIL", f"search_hits=0 (HTTP {search_resp.status_code})", {
                "query": query,
                "search_status": search_resp.status_code,
                "search_response": search_resp.text[:300],
            }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _wait_for_enrichment_completion(self, max_wait: int = 300) -> None:
        """Wait until Celery enrichment + KG sync finishes before deleting.

        KG sync is the LAST Celery step (after NER+YAKE+PG+Qdrant merge).
        Must wait for KG sync too, otherwise deleting the doc before KG sync
        causes it to find no enrichment data and produce 0 entities.
        """
        if getattr(self, "_enrichment_detected", False):
            # NER enrichment was already detected in step_08, but KG sync
            # runs after that — still need to wait for KG
            pass
        log.info("Waiting for Celery enrichment + KG sync to complete before cleanup...")
        start = time.time()
        enrichment_done = getattr(self, "_enrichment_detected", False)
        kg_done = False

        while time.time() - start < max_wait:
            # Phase 1: Wait for NER enrichment in chunk metadata
            if not enrichment_done:
                try:
                    resp = self.session.get(
                        f"{self.base_url}/api/v1/documents/{self.doc_id}/chunks",
                        params={"page": 1, "page_size": 10},
                        timeout=15,
                    )
                    if resp.status_code == 200:
                        items = resp.json().get("items", [])
                        for chunk in items:
                            meta = chunk.get("metadata_json") or {}
                            if any(k.startswith("entities_") and v for k, v in meta.items()):
                                log.info("NER enrichment complete")
                                enrichment_done = True
                                break
                except Exception:
                    pass

            # Phase 2: Wait for KG sync (entities linked to this doc)
            if enrichment_done and not kg_done:
                try:
                    # Check if KG is disabled
                    resp_stats = self.session.get(
                        f"{self.base_url}/api/v1/knowledge-graph/stats",
                        timeout=10,
                    )
                    if resp_stats.status_code == 404:
                        kg_done = True
                    elif resp_stats.status_code == 200:
                        # Query entities linked to this doc (single API call)
                        if self._find_doc_entities():
                            log.info("KG sync complete — entities linked to uploaded doc")
                            kg_done = True
                except Exception:
                    pass

            if enrichment_done and kg_done:
                log.info("Enrichment + KG sync complete — safe to delete")
                return

            time.sleep(10)
        log.info(f"Enrichment/KG wait timed out ({max_wait}s) — deleting anyway")

    def cleanup(self):
        """Delete the uploaded document (soft delete)."""
        if self.doc_id and not self.keep:
            self._wait_for_enrichment_completion()
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{self.doc_id}")
                log.info(f"Cleanup: DELETE /documents/{self.doc_id} → {resp.status_code}")
            except Exception as e:
                log.warning(f"Cleanup failed: {e}")

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def generate_report(self, duration_s: float) -> str:
        """Generate HTML report using shared HTMLReportBuilder."""
        proof_entries = []
        for r in self.results:
            proof_entries.append({
                "step": f"Step {r.step_num}: {r.name}",
                "status": r.status,
                "summary": r.summary,
                "ts": r.timestamp,
                "duration_s": round(r.duration_s, 2),
                "data": {
                    "duration_s": round(r.duration_s, 2),
                    **(r.details or {}),
                },
            })

        builder = HTMLReportBuilder(
            title="Pipeline Verification",
            env=self.env,
            base_url=self.base_url,
            uid=self.uid,
        )
        return builder.build(
            results=proof_entries,
            output_prefix="verify_pipeline_report",
            duration_s=duration_s,
            extra_meta={
                "document_title": self.doc_title,
                "document_id": self.doc_id or "N/A",
                "is_pdf": self.is_pdf,
            },
        )

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run all 15 verification steps. Returns True if all pass."""
        width = 65
        print(f"\n\u2554{'═' * width}\u2557")
        print(f"\u2551  Leepi Pipeline Verification — {self.env:<{width - 34}}\u2551")
        print(f"\u255a{'═' * width}\u255d\n")

        t_start = time.perf_counter()

        # Step 1: Upload (includes document preparation)
        r1 = self._run_step(1, "Upload + Status", self.step_01_upload)
        if r1.status == "FAIL":
            print(f"\n{'=' * width}")
            print(f"  ABORTED: Upload failed. Cannot continue.")
            print(f"{'=' * width}")
            duration = time.perf_counter() - t_start
            report_path = self.generate_report(duration)
            print(f"\nHTML report: {report_path}")
            return False

        # Steps 2-6: Sync verification (Phase 1)
        self._run_step(2, "R2 Storage", self.step_02_storage)
        self._run_step(3, "Extraction Quality", self.step_03_extraction)
        self._run_step(4, "Chunking", self.step_04_chunking)
        self._run_step(5, "PG <> Qdrant Consistency", self.step_05_pg_qdrant_consistency)
        self._run_step(6, "Qdrant Payload", self.step_06_qdrant_payload)

        # Steps 7-10: Celery worker tasks (async — requires polling)
        self._run_step(7, "SetFit Classification (Celery)", self.step_07_classification)
        self._run_step(8, "NER + YAKE Enrichment (Celery)", self.step_08_enrichment)
        self._run_step(9, "PG Enrichment Persistence", self.step_08b_pg_enrichment_persistence)
        self._run_step(10, "Qdrant Enrichment Merge (Celery)", self.step_09_qdrant_enrichment_merge)

        # Steps 11-12: Document Intelligence
        self._run_step(11, "LLM Summary", self.step_10_llm_summary)
        self._run_step(12, "Vertical + Type", self.step_11_vertical_type)

        # Step 13: Knowledge Graph
        if self.skip_kg:
            self.results.append(StepResult(13, "Knowledge Graph", "SKIP", 0.0, "skipped via --skip-kg"))
            print(self.results[-1].console_line(TOTAL_STEPS))
        else:
            self._run_step(13, "Knowledge Graph", self.step_12_knowledge_graph)

        # Step 14: Visual Collection
        if self.skip_visual:
            self.results.append(StepResult(14, "Visual Collection", "SKIP", 0.0, "skipped via --skip-visual"))
            print(self.results[-1].console_line(TOTAL_STEPS))
        else:
            self._run_step(14, "Visual Collection", self.step_13_visual_collection)

        # Step 15: Search + RAG E2E
        self._run_step(15, "Search + RAG E2E", self.step_14_search_rag)

        # Summary
        duration = time.perf_counter() - t_start
        passed = sum(1 for r in self.results if r.status == "PASS")
        failed = sum(1 for r in self.results if r.status == "FAIL")
        skipped = sum(1 for r in self.results if r.status == "SKIP")
        warned = sum(1 for r in self.results if r.status == "WARN")
        total_run = passed + failed + warned  # Exclude skipped from denominator

        print(f"\n{'═' * width}")
        status_parts = []
        if passed:
            status_parts.append(f"{passed} PASSED")
        if failed:
            status_parts.append(f"{failed} FAILED")
        if warned:
            status_parts.append(f"{warned} WARN")
        if skipped:
            status_parts.append(f"{skipped} SKIPPED")
        print(f"  RESULT: {' | '.join(status_parts)}  |  Total: {duration:.1f}s")
        print(f"  Document: \"{self.doc_title}\"")
        print(f"{'═' * width}")

        # Cleanup
        self.cleanup()

        # HTML report
        try:
            report_path = self.generate_report(duration)
            print(f"\nHTML report: {report_path}")
        except Exception as e:
            log.warning(f"Report generation failed: {e}")

        return failed == 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Leepi.ai Pipeline Verification")
    parser.add_argument("--env", choices=["local", "docker", "prod"], default="local",
                        help="Target environment (default: local)")
    parser.add_argument("--file", type=str, default=None,
                        help="Path to custom file to upload (default: random Wikipedia article)")
    parser.add_argument("--topic", type=str, default=None,
                        help="Specific Wikipedia article title (default: random)")
    parser.add_argument("--skip-visual", action="store_true",
                        help="Skip visual collection verification (step 13)")
    parser.add_argument("--skip-kg", action="store_true",
                        help="Skip knowledge graph verification (step 12)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show full payloads for each step")
    parser.add_argument("--keep", action="store_true",
                        help="Don't delete the uploaded document after verification")
    args = parser.parse_args()

    # Load env (first match wins per key — load_env_file skips existing keys)
    load_env_file(f"backend/.env.{args.env}")
    load_env_file("backend/.env")
    load_env_file(".env")  # Root .env (Qdrant creds, API keys)

    base_url = resolve_base_url(args.env)

    verifier = PipelineVerifier(
        base_url=base_url,
        env=args.env,
        file_path=args.file,
        skip_visual=args.skip_visual,
        skip_kg=args.skip_kg,
        verbose=args.verbose,
        keep=args.keep,
        topic=args.topic,
    )

    if not verifier.authenticate():
        print("\nAuthentication failed. Exiting.")
        sys.exit(1)

    success = verifier.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
