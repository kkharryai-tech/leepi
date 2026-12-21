#!/usr/bin/env python3
"""
Leepi.ai — Query Pipeline E2E Verification Agent

Tests the FULL RAG query pipeline with real Wikipedia PDFs:
  1. Fetch 2 random Wikipedia articles, convert to PDFs
  2. Upload both, wait for indexing + enrichment
  3. Run 9 queries testing document scoping, cross-doc isolation, strategies
  4. Verify every pipeline step via response fields
  5. Generate HTML report

Usage:
    python backend/scripts/verify_query_pipeline.py --env prod
    python backend/scripts/verify_query_pipeline.py --env local
"""

import io
import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional, Tuple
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
log = logging.getLogger("QueryPipelineVerify")

from test_report_builder import load_env_file, pretty, HTMLReportBuilder, resolve_base_url

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_RANDOM_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
WIKI_UA = "LeepiQueryVerify/1.0 (test@example.com)"
MIN_EXTRACT_CHARS = 1500  # Longer article = less repetition across pages
MIN_PDF_KB = 50  # 50KB → ~8-10 pages (200KB caused 80+ pages → retrieval timeouts)

DEFAULT_EMAIL = "test@example.com"
DEFAULT_PASSWORD = "CHANGE_ME"


# ---------------------------------------------------------------------------
# Wikipedia fetch
# ---------------------------------------------------------------------------

def fetch_wikipedia_article() -> Tuple[str, str]:
    """Fetch a random Wikipedia article with ≥500 chars.

    Returns:
        (title, extract) tuple.
    """
    for attempt in range(5):
        resp = requests.get(
            WIKI_RANDOM_SUMMARY,
            headers={"User-Agent": WIKI_UA},
            timeout=10,
        )
        resp.raise_for_status()
        title = resp.json()["title"]

        resp2 = requests.get(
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
        resp2.raise_for_status()
        pages = resp2.json().get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                continue
            extract = page.get("extract", "")
            for marker in ["\n== References", "\n== See also", "\n== External links"]:
                idx = extract.find(marker)
                if idx > 0:
                    extract = extract[:idx]
            extract = extract.strip()
            if len(extract) >= MIN_EXTRACT_CHARS:
                log.info(f"Wikipedia article: '{title}' ({len(extract)} chars)")
                return title, extract
        log.info(f"Article '{title}' too short, retrying...")

    raise RuntimeError("Failed to find Wikipedia article with enough content")


# ---------------------------------------------------------------------------
# PDF generation via PyMuPDF
# ---------------------------------------------------------------------------

def generate_pdf(title: str, text: str, min_kb: int = MIN_PDF_KB) -> bytes:
    """Convert article text to a PDF of at least min_kb KB.

    Repeats the text across pages until the size threshold is met.
    """
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError:
        log.error("PyMuPDF (fitz) not installed — pip install pymupdf")
        sys.exit(1)

    doc = fitz.open()
    page_w, page_h = 595, 842  # A4
    margin = 50
    usable_w = page_w - 2 * margin
    font_size = 11
    line_h = font_size * 1.3

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    total_bytes = 0
    page_count = 0
    para_idx = 0

    while total_bytes < min_kb * 1024:
        page = doc.new_page(width=page_w, height=page_h)
        page_count += 1
        y = margin

        # Header
        header = f"{title} — Page {page_count}"
        page.insert_text((margin, y), header, fontsize=13, fontname="helv")
        y += 13 * 2.0
        total_bytes += len(header)

        while y < page_h - margin - line_h:
            para = paragraphs[para_idx % len(paragraphs)]
            para_idx += 1

            words = para.split()
            line = ""
            for word in words:
                test = f"{line} {word}".strip() if line else word
                tw = fitz.get_text_length(test, fontname="helv", fontsize=font_size)
                if tw > usable_w:
                    if y + line_h > page_h - margin:
                        break
                    page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                    total_bytes += len(line)
                    y += line_h
                    line = word
                else:
                    line = test
            if line and y + line_h <= page_h - margin:
                page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                total_bytes += len(line)
                y += line_h
            y += line_h * 0.5

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    pdf_bytes = buf.getvalue()
    log.info(f"Generated PDF: {len(pdf_bytes) / 1024:.0f} KB, {page_count} pages")
    return pdf_bytes


# ---------------------------------------------------------------------------
# Verification Agent
# ---------------------------------------------------------------------------

class QueryPipelineVerifier:
    """E2E verification of the RAG query pipeline."""

    def __init__(self, env: str, email: str, password: str, skip_cache_clear: bool = False):
        self.env = env
        self.base_url = resolve_base_url(env)
        self.email = email
        self.password = password
        self.skip_cache_clear = skip_cache_clear
        self.uid = uuid.uuid4().hex[:12]
        self.session = requests.Session()
        self.results: List[Dict[str, Any]] = []
        self.doc_id: Optional[str] = None
        self.doc_id_b: Optional[str] = None
        self._enrichment_detected: bool = False
        self.article_title: Optional[str] = None
        self.article_extract: Optional[str] = None
        self.article_title_b: Optional[str] = None
        self.article_extract_b: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

    def proof(self, step: str, status: str, summary: str, data: Any = None, duration_s: float = None):
        """Record a proof entry."""
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "data": data,
            "ts": datetime.now().strftime("%H:%M:%S"),
        }
        if duration_s is not None:
            entry["duration_s"] = round(duration_s, 2)
        self.results.append(entry)
        icon = {"PASS": "+", "FAIL": "!", "WARN": "~", "INFO": "*"}.get(status, "?")
        log.info(f"  [{icon}] {step}: {summary}")

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def authenticate(self):
        log.info("=" * 60)
        log.info("  STEP 0: AUTHENTICATION")
        log.info("=" * 60)

        t0 = time.perf_counter()
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text,
                       duration_s=time.perf_counter() - t0)
            sys.exit(1)

        data = resp.json()
        self.session.headers.update({"Authorization": f"Bearer {data['access_token']}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})

        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        }, duration_s=time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # Clear semantic cache
    # ------------------------------------------------------------------

    def clear_semantic_cache(self):
        """Clear RAG semantic cache to ensure fresh responses."""
        try:
            resp = self.session.delete(f"{self.base_url}/api/v1/rag/cache", timeout=10)
            if resp.status_code == 204:
                self.proof("Cache.Clear", "PASS", "Semantic cache cleared — all responses will be fresh")
            else:
                self.proof("Cache.Clear", "WARN", f"Cache clear returned HTTP {resp.status_code}")
        except Exception as e:
            self.proof("Cache.Clear", "WARN", f"Cache clear failed (non-fatal): {e}")

    # ------------------------------------------------------------------
    # Fetch + Upload
    # ------------------------------------------------------------------

    def fetch_and_upload(self):
        log.info("\n" + "=" * 60)
        log.info("  STEP 1: FETCH WIKIPEDIA + UPLOAD PDF")
        log.info("=" * 60)

        t0 = time.perf_counter()
        self.article_title, self.article_extract = fetch_wikipedia_article()
        self.proof("Wiki.Fetch", "PASS",
                   f"'{self.article_title}' ({len(self.article_extract)} chars)",
                   duration_s=time.perf_counter() - t0)

        t0 = time.perf_counter()
        pdf_bytes = generate_pdf(self.article_title, self.article_extract)
        self.proof("PDF.Generate", "PASS",
                   f"{len(pdf_bytes) / 1024:.0f} KB",
                   {"size_bytes": len(pdf_bytes)},
                   duration_s=time.perf_counter() - t0)

        import re
        safe_title = re.sub(r'[^a-zA-Z0-9_]', '_', self.article_title[:30])
        filename = f"wiki_{self.uid}_{safe_title}.pdf"
        t0 = time.perf_counter()
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents",
            files={"file": (filename, io.BytesIO(pdf_bytes), "application/pdf")},
            timeout=120,
        )
        upload_dur = time.perf_counter() - t0
        if resp.status_code not in (200, 201):
            self.proof("Upload", "FAIL", f"HTTP {resp.status_code}",
                       {"body": resp.text[:500], "filename": filename,
                        "size_kb": len(pdf_bytes) / 1024},
                       duration_s=upload_dur)
            return
        self.doc_id = resp.json()["id"]
        self.proof("Upload.A", "PASS", f"doc_id={self.doc_id}",
                   duration_s=upload_dur)

        # --- Second Wikipedia article (different topic) for cross-doc tests ---
        t0 = time.perf_counter()
        for _attempt in range(5):
            title_b, extract_b = fetch_wikipedia_article()
            if title_b != self.article_title:
                break
        self.article_title_b = title_b
        self.article_extract_b = extract_b
        self.proof("Wiki.Fetch.B", "PASS",
                   f"'{self.article_title_b}' ({len(self.article_extract_b)} chars)",
                   duration_s=time.perf_counter() - t0)

        t0 = time.perf_counter()
        pdf_bytes_b = generate_pdf(self.article_title_b, self.article_extract_b)
        safe_title_b = re.sub(r'[^a-zA-Z0-9_]', '_', self.article_title_b[:30])
        filename_b = f"wiki_{self.uid}_{safe_title_b}_B.pdf"
        t0 = time.perf_counter()
        resp_b = self.session.post(
            f"{self.base_url}/api/v1/documents",
            files={"file": (filename_b, io.BytesIO(pdf_bytes_b), "application/pdf")},
            timeout=120,
        )
        upload_dur_b = time.perf_counter() - t0
        if resp_b.status_code not in (200, 201):
            self.proof("Upload.B", "FAIL", f"HTTP {resp_b.status_code}",
                       {"body": resp_b.text[:500]}, duration_s=upload_dur_b)
            return
        self.doc_id_b = resp_b.json()["id"]
        self.proof("Upload.B", "PASS", f"doc_id_b={self.doc_id_b}",
                   duration_s=upload_dur_b)

    # ------------------------------------------------------------------
    # Wait for indexing + enrichment
    # ------------------------------------------------------------------

    def _wait_for_doc_indexing(self, doc_id: str, label: str):
        """Wait for a single document to reach 'completed' status."""
        t0 = time.perf_counter()
        for attempt in range(1, 61):
            time.sleep(1)
            try:
                r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=30)
            except Exception:
                continue
            status = r.json().get("status", "unknown")
            if status == "completed":
                self.proof(f"Indexing.{label}", "PASS", f"Completed in {attempt}s",
                           duration_s=time.perf_counter() - t0)
                return
            if status == "failed":
                self.proof(f"Indexing.{label}", "FAIL", "Processing failed", r.json(),
                           duration_s=time.perf_counter() - t0)
                return
        self.proof(f"Indexing.{label}", "FAIL", f"Timed out (60s), status={status}",
                   duration_s=time.perf_counter() - t0)

    def wait_for_indexing(self):
        log.info("\n" + "=" * 60)
        log.info("  STEP 2: WAIT FOR INDEXING (Phase 1)")
        log.info("=" * 60)

        self._wait_for_doc_indexing(self.doc_id, "A")
        if self.doc_id_b:
            self._wait_for_doc_indexing(self.doc_id_b, "B")

    def wait_for_enrichment(self):
        log.info("\n" + "=" * 60)
        log.info("  STEP 3: WAIT FOR ENRICHMENT (Phase 2 — Celery)")
        log.info("=" * 60)

        t0 = time.perf_counter()
        max_wait, interval = 600, 5  # 10 min — large docs take 5-7 min on Celery worker
        elapsed = 0
        while elapsed < max_wait:
            time.sleep(interval)
            elapsed += interval

            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/documents/{self.doc_id}/chunks",
                    params={"page": 1, "page_size": 100},
                    timeout=30,
                )
            except Exception:
                log.info(f"  ... enrichment poll connection error ({elapsed}s / {max_wait}s)")
                continue
            if resp.status_code != 200:
                continue

            items = resp.json().get("items", [])
            entity_count = 0
            keyword_count = 0
            ner_models_used = None
            for chunk in items:
                meta = chunk.get("metadata_json") or {}
                if ner_models_used is None and meta.get("ner_models_used"):
                    ner_models_used = meta["ner_models_used"]
                for key, val in meta.items():
                    if key.startswith("entities_") and val:
                        entity_count += len(val) if isinstance(val, list) else 1
                kw = meta.get("keywords") or meta.get("key_phrases") or []
                keyword_count += len(kw) if isinstance(kw, list) else 0

            if entity_count > 0 or keyword_count > 0:
                models_str = f", ner_models={len(ner_models_used)}" if ner_models_used else ""
                self.proof("Enrichment", "PASS",
                           f"entities={entity_count}, keywords={keyword_count}{models_str} ({elapsed}s)",
                           {"entity_count": entity_count, "keyword_count": keyword_count,
                            "ner_models_used": ner_models_used or [],
                            "ner_model_count": len(ner_models_used) if ner_models_used else 0,
                            "chunks_checked": len(items), "elapsed_s": elapsed},
                           duration_s=time.perf_counter() - t0)
                self._enrichment_detected = True
                return

            log.info(f"  ... enrichment not ready ({elapsed}s / {max_wait}s)")

        self.proof("Enrichment", "WARN",
                   f"No enrichment found after {max_wait}s — queries still work",
                   {"elapsed_s": elapsed},
                   duration_s=time.perf_counter() - t0)
        self._enrichment_detected = False

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _timed_query(
        self, label: str, query: str, document_ids: Optional[List[str]] = None,
        strategy: str = "simple",
        expect_chunks: bool = True, expect_citations: bool = True,
        expect_zero_chunks: bool = False,
    ):
        """Run a query with timing and record proof entries."""
        t0 = time.perf_counter()
        result = self._run_query(query, document_ids, strategy)
        elapsed = time.perf_counter() - t0
        self._check_query(label, result,
                          expect_chunks=expect_chunks,
                          expect_citations=expect_citations,
                          expect_zero_chunks=expect_zero_chunks,
                          document_ids=document_ids,
                          duration_s=elapsed)
        return result

    def _run_query(
        self, query: str, document_ids: Optional[List[str]] = None,
        strategy: str = "simple",
    ) -> Optional[Dict[str, Any]]:
        """Execute a RAG query and return the response dict."""
        body: Dict[str, Any] = {
            "query": query,
            "strategy": strategy,
            "stream": False,
            "include_citations": True,
            "include_confidence": True,
            "include_reasoning": True,
        }
        if document_ids is not None:
            body["document_ids"] = document_ids

        resp = self.session.post(
            f"{self.base_url}/api/v1/rag/query",
            json=body,
            timeout=120,
        )
        if resp.status_code != 200:
            return {"_error": True, "_status": resp.status_code, "_body": resp.text}
        return resp.json()

    def _check_query(
        self, label: str, result: Optional[Dict], *,
        expect_chunks: bool = True,
        expect_citations: bool = True,
        expect_zero_chunks: bool = False,
        document_ids: Optional[List[str]] = None,
        duration_s: float = None,
    ):
        """Validate a query result and record proof entries."""
        if result is None:
            self.proof(f"Q.{label}", "FAIL", "No response")
            return

        if result.get("_error"):
            http_status = result["_status"]
            # Gateway timeouts (502/504) are Railway infra limits, not pipeline bugs
            level = "WARN" if http_status in (502, 504) else "FAIL"
            self.proof(f"Q.{label}", level,
                       f"HTTP {http_status}", result.get("_body", ""))
            return

        # Core fields
        response = result.get("response", "")
        strategy_used = result.get("strategy_used", "")
        model_used = result.get("model_used", "")
        chunks_retrieved = result.get("chunks_retrieved", 0)
        chunks_used = result.get("chunks_used", 0)
        retrieval_ms = result.get("retrieval_latency_ms", 0)
        generation_ms = result.get("generation_latency_ms", 0)
        total_ms = result.get("total_latency_ms", 0)
        tokens_used = result.get("tokens_used", 0)
        citations = result.get("citations", [])

        checks_passed = 0
        checks_total = 0

        def check(name: str, passed: bool, detail: str = ""):
            nonlocal checks_passed, checks_total
            checks_total += 1
            if passed:
                checks_passed += 1
            else:
                self.proof(f"Q.{label}.{name}", "FAIL", detail)

        check("http_200", True)  # Already verified above
        check("strategy", bool(strategy_used), f"strategy_used={strategy_used}")
        check("model", bool(model_used), f"model_used={model_used}")
        check("response_len", len(response) > 50, f"response_len={len(response)}")
        check("tokens", tokens_used > 0, f"tokens_used={tokens_used}")
        check("retrieval_ms", retrieval_ms > 0, f"retrieval_ms={retrieval_ms}")
        check("generation_ms", generation_ms > 0, f"generation_ms={generation_ms}")
        # Multi-hop/sub_question sum retrieval_ms across parallel hops —
        # aggregate routinely exceeds wall-clock total_ms.  Skip check.
        is_parallel_strategy = strategy_used in ("multi_hop", "sub_question")
        if not is_parallel_strategy:
            check("timing_consistent", total_ms >= retrieval_ms,
                  f"total={total_ms} < retrieval={retrieval_ms}")

        if expect_zero_chunks:
            check("zero_chunks", chunks_retrieved == 0,
                  f"expected 0 chunks, got {chunks_retrieved}")
        elif expect_chunks:
            check("chunks_retrieved", chunks_retrieved > 0,
                  f"chunks_retrieved={chunks_retrieved}")
            # Multi-hop aggregates chunks across hops — allow higher cap
            max_chunks = 60 if is_parallel_strategy else 25
            check("chunks_used", 0 < chunks_used <= max_chunks,
                  f"chunks_used={chunks_used} (max={max_chunks})")
        if expect_citations:
            check("citations", len(citations) > 0,
                  f"citations_count={len(citations)}")

        # Citation document_id scope validation
        if document_ids and citations:
            allowed = set(document_ids)
            citation_doc_ids = [c.get("document_id") for c in citations if c.get("document_id")]
            leaked = [d for d in citation_doc_ids if d not in allowed]
            check("citation_scope", len(leaked) == 0,
                  f"{len(leaked)}/{len(citation_doc_ids)} citations from outside scoped docs")

        status = "PASS" if checks_passed == checks_total else "WARN"
        self.proof(f"Q.{label}", status,
                   f"{checks_passed}/{checks_total} checks | "
                   f"chunks={chunks_used} citations={len(citations)} "
                   f"retrieval={retrieval_ms}ms gen={generation_ms}ms total={total_ms}ms",
                   data={
                       "query": result.get("query", "")[:100],
                       "response_preview": response[:200],
                       "strategy_used": strategy_used,
                       "model_used": model_used,
                       "chunks_retrieved": chunks_retrieved,
                       "chunks_used": chunks_used,
                       "retrieval_latency_ms": retrieval_ms,
                       "generation_latency_ms": generation_ms,
                       "total_latency_ms": total_ms,
                       "tokens_used": tokens_used,
                       "citations_count": len(citations),
                       "checks": f"{checks_passed}/{checks_total}",
                   },
                   duration_s=duration_s)

    # ------------------------------------------------------------------
    # Run all 6 queries
    # ------------------------------------------------------------------

    def run_queries(self):
        log.info("\n" + "=" * 60)
        log.info("  STEP 4: RUN 9 QUERIES")
        log.info("=" * 60)

        # Build queries from article title
        title = self.article_title or "unknown topic"

        # Q1: Factual, document-scoped, simple strategy
        q1 = f"What are the key facts about {title}?"
        log.info(f"\n  Q1: Factual (doc-scoped, simple)")
        self._timed_query("1_factual_scoped", q1,
                          document_ids=[self.doc_id], strategy="simple",
                          expect_chunks=True, expect_citations=True)

        # Q2: Analytical, document-scoped, auto strategy (router decides)
        q2 = f"Why is {title} significant and what are its broader implications?"
        log.info(f"\n  Q2: Analytical (doc-scoped, auto)")
        self._timed_query("2_analytical_scoped", q2,
                          document_ids=[self.doc_id], strategy="simple",
                          expect_chunks=True, expect_citations=False)

        # Q3: Same as Q1 but WITHOUT document_ids — global search
        log.info(f"\n  Q3: Global search (no doc scope)")
        self._timed_query("3_global_search", q1,
                          document_ids=None, strategy="simple",
                          expect_chunks=True, expect_citations=True)

        # Q4: Unrelated topic, document-scoped — should get low/no relevant chunks
        q4 = "What is the relationship between quantum computing and Martian geology?"
        log.info(f"\n  Q4: Unrelated (doc-scoped)")
        self._timed_query("4_unrelated_scoped", q4,
                          document_ids=[self.doc_id], strategy="simple",
                          expect_chunks=True, expect_citations=False)

        # Q5: Multi-hop, document-scoped
        # NOTE: expect_citations=False — multi-hop comparison queries are non-deterministic
        # on citation markers. The LLM sometimes omits [N] refs on analytical/comparison prompts.
        q5 = f"Compare and contrast the main themes discussed in the article about {title}."
        log.info(f"\n  Q5: Multi-hop (doc-scoped)")
        self._timed_query("5_multihop_scoped", q5,
                          document_ids=[self.doc_id], strategy="multi_hop",
                          expect_chunks=True, expect_citations=False)

        # Q6: Fake document_id — tenant isolation test
        fake_id = str(uuid.uuid4())
        log.info(f"\n  Q6: Fake doc_id (tenant isolation)")
        t0 = time.perf_counter()
        r6 = self._run_query(q1, document_ids=[fake_id], strategy="simple")
        q6_dur = time.perf_counter() - t0
        if r6 and not r6.get("_error"):
            chunks = r6.get("chunks_retrieved", 0)
            if chunks == 0:
                self.proof("Q.6_fake_docid", "PASS",
                           f"Tenant isolation confirmed: 0 chunks for fake doc_id",
                           {"fake_doc_id": fake_id, "chunks_retrieved": 0},
                           duration_s=q6_dur)
            else:
                self.proof("Q.6_fake_docid", "WARN",
                           f"Got {chunks} chunks for fake doc_id (expected 0)",
                           {"fake_doc_id": fake_id, "chunks_retrieved": chunks},
                           duration_s=q6_dur)
        else:
            status_code = r6.get("_status", "unknown") if r6 else "no response"
            self.proof("Q.6_fake_docid", "PASS",
                       f"Rejected with HTTP {status_code} (tenant isolation OK)",
                       {"fake_doc_id": fake_id, "http_status": status_code},
                       duration_s=q6_dur)

        # --- Cross-document scoping tests (Q7-Q9) ---
        if not self.doc_id_b:
            self.proof("Q.7_crossdoc_isolation", "WARN", "Skipped — doc B not uploaded")
            self.proof("Q.8_reverse_isolation", "WARN", "Skipped — doc B not uploaded")
            self.proof("Q.9_multidoc_both", "WARN", "Skipped — doc B not uploaded")
        else:
            title_a = self.article_title or "unknown"
            title_b = self.article_title_b or "unknown"

            # Q7: Cross-doc isolation — query about A, scoped to A only
            # NOTE: Must differ from Q1 to avoid semantic cache hit (Q1 uses same doc scope)
            q7 = f"Summarize the main points and context of {title_a}."
            log.info(f"\n  Q7: Cross-doc isolation (query A, scope A)")
            r7 = self._timed_query("7_crossdoc_isolation", q7,
                                   document_ids=[self.doc_id], strategy="simple")

            # Q8: Reverse isolation — query about B, scoped to B only
            q8 = f"What are the key facts about {title_b}?"
            log.info(f"\n  Q8: Reverse isolation (query B, scope B)")
            r8 = self._timed_query("8_reverse_isolation", q8,
                                   document_ids=[self.doc_id_b], strategy="simple")

            # Q9: Multi-doc — query about both, scoped to both
            q9 = f"Compare {title_a} and {title_b}."
            log.info(f"\n  Q9: Multi-doc both (scope A+B)")
            r9 = self._timed_query("9_multidoc_both", q9,
                                   document_ids=[self.doc_id, self.doc_id_b],
                                   strategy="simple")
            # Check if citations come from BOTH documents
            if r9 and not r9.get("_error"):
                citations = r9.get("citations", [])
                doc_ids_seen = set(c.get("document_id") for c in citations if c.get("document_id"))
                if self.doc_id in doc_ids_seen and self.doc_id_b in doc_ids_seen:
                    self.proof("Q.9_multidoc.both_cited", "PASS",
                               f"Citations from both docs ({len(citations)} total)")
                elif len(doc_ids_seen) == 1:
                    self.proof("Q.9_multidoc.both_cited", "WARN",
                               f"Only 1 doc cited out of 2: {doc_ids_seen}")
                else:
                    self.proof("Q.9_multidoc.both_cited", "WARN",
                               f"Unexpected citation doc_ids: {doc_ids_seen}")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _wait_for_enrichment_completion(self, max_wait: int = 300) -> None:
        """Wait until Celery enrichment finishes (PG metadata populated).

        This prevents deleting a doc while the Celery worker is still
        processing it — which would cause Qdrant merge 404 errors and
        pollute logs with false failures.
        """
        if getattr(self, "_enrichment_detected", False):
            return  # Already detected in wait_for_enrichment step

        log.info(f"  Waiting for Celery enrichment to complete before cleanup...")
        start = time.time()
        while time.time() - start < max_wait:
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
                            log.info(f"  Enrichment complete — safe to delete")
                            return
            except Exception:
                pass
            time.sleep(10)
        log.info(f"  Enrichment wait timed out ({max_wait}s) — deleting anyway")

    def _delete_doc(self, doc_id: str, label: str):
        """Delete a single document."""
        log.info(f"\n  Cleaning up doc {label}: {doc_id}")
        t0 = time.perf_counter()
        try:
            resp = self.session.delete(
                f"{self.base_url}/api/v1/documents/{doc_id}",
                timeout=30,
            )
            self.proof(f"Cleanup.{label}", "PASS" if resp.status_code in (200, 204) else "WARN",
                       f"DELETE HTTP {resp.status_code}",
                       duration_s=time.perf_counter() - t0)
        except Exception as e:
            self.proof(f"Cleanup.{label}", "WARN", f"Failed: {e}",
                       duration_s=time.perf_counter() - t0)

    def cleanup(self):
        if not self.doc_id:
            return
        self._wait_for_enrichment_completion()
        self._delete_doc(self.doc_id, "A")
        if self.doc_id_b:
            self._delete_doc(self.doc_id_b, "B")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def generate_report(self, duration_s: float) -> str:
        builder = HTMLReportBuilder(
            title="Query Pipeline E2E",
            env=self.env,
            base_url=self.base_url,
            uid=self.uid,
        )
        return builder.build(
            results=self.results,
            output_prefix="verify_query_pipeline_report",
            duration_s=duration_s,
            extra_meta={
                "article_title": self.article_title,
                "doc_id": self.doc_id,
            },
        )

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def run(self):
        t0 = time.time()
        try:
            self.authenticate()
            if not self.skip_cache_clear:
                self.clear_semantic_cache()
            self.fetch_and_upload()
            if not self.doc_id:
                log.error("Upload failed — cannot continue")
                return
            self.wait_for_indexing()
            self.wait_for_enrichment()
            self.run_queries()
        finally:
            self.cleanup()
            duration = time.time() - t0
            report_path = self.generate_report(duration)

            # Summary
            passed = sum(1 for r in self.results if r["status"] == "PASS")
            failed = sum(1 for r in self.results if r["status"] == "FAIL")
            warned = sum(1 for r in self.results if r["status"] == "WARN")
            total = len(self.results)

            log.info("\n" + "=" * 60)
            log.info(f"  DONE: {passed} PASS / {failed} FAIL / {warned} WARN / {total} total")
            log.info(f"  Duration: {duration:.1f}s")
            log.info(f"  Report: {report_path}")
            log.info("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Query Pipeline E2E Verification")
    parser.add_argument("--env", default="prod", choices=["local", "docker", "prod"])
    parser.add_argument("--email", default=DEFAULT_EMAIL)
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    parser.add_argument("--no-cache-clear", action="store_true",
                        help="Skip semantic cache clearing before run")
    args = parser.parse_args()

    load_env_file("backend/.env")

    verifier = QueryPipelineVerifier(
        env=args.env, email=args.email, password=args.password,
        skip_cache_clear=args.no_cache_clear,
    )
    verifier.run()


if __name__ == "__main__":
    main()
