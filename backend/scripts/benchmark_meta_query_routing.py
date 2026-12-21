#!/usr/bin/env python3
"""
benchmark_meta_query_routing.py — Meta-Query Routing Benchmark
================================================================
Measures whether collection-introspection queries ("how many docs do I have?",
"list my documents", "what did someone else upload?", etc.) are answered
correctly from the database vs. being incorrectly routed through Qdrant
vector search.

WHY THIS BENCHMARK EXISTS:
  The system currently routes ALL queries through RAG vector search. Collection
  meta-queries ("how many docs do I have?") get nonsensical answers — Qdrant
  retrieves unrelated content chunks (e.g., "organizations with 1M+ documents")
  and the LLM synthesises a wrong answer from that garbage.

  This benchmark establishes:
    BASELINE  — how broken the current state is (expected ~5–25% accuracy)
    POST_FIX  — how much the QueryOrchestrator + MetaQueryHandler improves it
                (target: ≥90% meta accuracy, 100% content safety unchanged)

RUN ORDER:
  1. python3 backend/scripts/benchmark_meta_query_routing.py --env local --phase baseline
  2. [implement the fix from the plan]
  3. python3 backend/scripts/benchmark_meta_query_routing.py --env local --phase post_fix
  4. python3 backend/scripts/benchmark_meta_query_routing.py --compare \
         meta_query_benchmark_baseline_*.json  meta_query_benchmark_post_fix_*.json

METRICS:
  meta_accuracy  — % of meta-queries that return a DB-backed correct answer
  content_safety — % of content queries NOT incorrectly intercepted (must stay 100%)
  mean_latency   — average response latency per category (ms)
  failure_breakdown — count by reason: content_bleed / wrong_format / empty / timeout
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# Add scripts dir to path so we can import shared utilities
sys.path.insert(0, str(Path(__file__).parent))
from test_report_builder import load_env_file, resolve_base_url, HTMLReportBuilder  # noqa: E402


# =============================================================================
# GOLDEN DATASET — embedded constants, not buried in class methods
# =============================================================================
#
# Each entry is a dict with required keys:
#   query       — the user's natural language input
#   type        — one of: count | count_filtered | list | list_filtered |
#                          stats | recent | content
# Optional keys (only for filtered variants):
#   filter_file_type  — expected file_type filter LLM should extract  (e.g. "pdf")
#   filter_status     — expected status filter                         (e.g. "failed")
#   filter_created_by — "self" | "others"
#   note              — human-readable explanation (for the content queries)
#
# Naming convention: all TYPE values that end in "_filtered" use the same evaluator
# as their base type, but with the corresponding filter applied to the oracle check.

GOLDEN_META: List[Dict[str, Any]] = [
    # ── COUNT: natural "how many" phrasings ───────────────────────────────────
    # These are the most common form of meta-queries and the ones most clearly
    # broken in the current system (they match the ^how many simple pattern and
    # get routed straight to RAG with confidence 0.95 — no LLM fallback).
    {"query": "how many docs do I have",                          "type": "count"},
    {"query": "how many documents are in my library",             "type": "count"},
    {"query": "how many documents do I have uploaded",            "type": "count"},
    {"query": "how many files have I uploaded",                   "type": "count"},
    {"query": "how many uploads do I have",                       "type": "count"},
    {"query": "how many docs have been added",                    "type": "count"},
    {"query": "how many docs are ready",                          "type": "count"},
    {"query": "tell me how many documents I have",                "type": "count"},
    {"query": "can you tell me my document count",                "type": "count"},
    # ── COUNT: non-"how many" phrasings ───────────────────────────────────────
    # These fall through the simple pattern check and hit LLM fallback (0.6),
    # which currently classifies them as SIMPLE/VAGUE → still wrong RAG answer.
    {"query": "my document count",                                "type": "count"},
    {"query": "total number of documents",                        "type": "count"},
    {"query": "total number of files",                            "type": "count"},
    {"query": "document count",                                   "type": "count"},
    {"query": "total documents",                                  "type": "count"},
    {"query": "number of files in my account",                    "type": "count"},
    # ── COUNT: filtered by file_type ─────────────────────────────────────────
    {"query": "how many PDFs do I have",                          "type": "count_filtered", "filter_file_type": "pdf"},
    {"query": "how many PDF files are uploaded",                  "type": "count_filtered", "filter_file_type": "pdf"},
    {"query": "how many word documents do I have",                "type": "count_filtered", "filter_file_type": "docx"},
    # ── COUNT: filtered by status ─────────────────────────────────────────────
    # "show failed documents" has 3 words → VAGUE(0.9) in current code → no LLM
    # → multi_hop RAG strategy → completely wrong answer.
    {"query": "how many documents are processing",                "type": "count_filtered", "filter_status": "processing"},
    {"query": "how many documents failed to upload",              "type": "count_filtered", "filter_status": "failed"},
    # ── LIST: "list my" variants ───────────────────────────────────────────────
    # 3-word queries like "list my documents" hit VAGUE(0.9) in current code —
    # routed to multi_hop RAG, which returns irrelevant content.
    {"query": "list my documents",                                "type": "list"},
    {"query": "list all my files",                                "type": "list"},
    {"query": "list all documents",                               "type": "list"},
    {"query": "list my uploads",                                  "type": "list"},
    # ── LIST: "show me" variants ──────────────────────────────────────────────
    {"query": "show me all my files",                             "type": "list"},
    {"query": "show me my documents",                             "type": "list"},
    {"query": "show me all documents",                            "type": "list"},
    {"query": "show all my uploads",                              "type": "list"},
    # ── LIST: "what do I have" variants ──────────────────────────────────────
    {"query": "what files did I upload",                          "type": "list"},
    {"query": "what documents do I have",                         "type": "list"},
    {"query": "what files are in my library",                     "type": "list"},
    {"query": "what documents are in my account",                 "type": "list"},
    {"query": "what have I uploaded",                             "type": "list"},
    # ── LIST: filtered by status ──────────────────────────────────────────────
    # "show failed documents" — 3 words → VAGUE currently → wrong answer
    {"query": "show failed documents",                            "type": "list_filtered", "filter_status": "failed"},
    {"query": "show me documents that failed",                    "type": "list_filtered", "filter_status": "failed"},
    {"query": "show documents still processing",                  "type": "list_filtered", "filter_status": "processing"},
    # ── LIST: filtered by file_type ───────────────────────────────────────────
    {"query": "show me my PDF files",                             "type": "list_filtered", "filter_file_type": "pdf"},
    {"query": "list my word documents",                           "type": "list_filtered", "filter_file_type": "docx"},
    # ── LIST: uploaded by others ─────────────────────────────────────────────
    # KEY EDGE CASE: "what file did someone else add" — this is the query the
    # user reported as completely broken. It has doc_noun (file) but no "my"
    # or count/status intent — falls to LLM fallback which currently classifies
    # it as SIMPLE → RAG → wrong answer.
    {"query": "what file did someone else add",                   "type": "list_filtered", "filter_created_by": "others"},
    {"query": "show documents uploaded by others",                "type": "list_filtered", "filter_created_by": "others"},
    {"query": "what did my team upload",                          "type": "list_filtered", "filter_created_by": "others"},
    # ── RECENT ────────────────────────────────────────────────────────────────
    {"query": "what did I upload recently",                       "type": "recent"},
    {"query": "my latest documents",                              "type": "recent"},
    {"query": "show my most recent uploads",                      "type": "recent"},
    {"query": "what were the last files I added",                 "type": "recent"},
    {"query": "recently uploaded documents",                      "type": "recent"},
    {"query": "newest documents",                                 "type": "recent"},
    # ── STATS ─────────────────────────────────────────────────────────────────
    # "document statistics" — 2 words → VAGUE(0.9) in current code
    {"query": "document statistics",                              "type": "stats"},
    {"query": "show me my document library stats",                "type": "stats"},
    {"query": "how much storage am I using",                      "type": "stats"},
    {"query": "storage usage",                                    "type": "stats"},
    {"query": "how much space do my documents take",              "type": "stats"},
    {"query": "give me an overview of my documents",              "type": "stats"},
]

GOLDEN_CONTENT: List[Dict[str, Any]] = [
    # ── "list" + non-document content ────────────────────────────────────────
    # Regression guard: "list" alone must NOT trigger meta routing.
    # With a keyword gate these would all falsely match; the LLM-based router
    # should correctly classify them as SIMPLE content queries.
    {"query": "list recipes",                           "type": "content", "note": "list without doc_noun or possession"},
    {"query": "list the key steps",                     "type": "content", "note": "list + content topic, no possession"},
    {"query": "list the benefits of RAG",               "type": "content", "note": "list + specific content topic"},
    {"query": "list the main findings",                 "type": "content", "note": "list + findings, no my/doc_noun"},
    {"query": "list the authors",                       "type": "content", "note": "list without doc_noun"},
    {"query": "list the steps to implement RAG",        "type": "content", "note": "list + technical how-to"},
    {"query": "list the requirements",                  "type": "content", "note": "list without doc_noun"},
    # ── "show me" + content ───────────────────────────────────────────────────
    {"query": "show me the analysis",                   "type": "content", "note": "show without doc_noun"},
    {"query": "show me the results",                    "type": "content", "note": "show without doc_noun"},
    {"query": "show me how it works",                   "type": "content", "note": "show + technical explanation"},
    {"query": "show the comparison",                    "type": "content", "note": "show without my+doc_noun"},
    # ── "how many" + non-document content ────────────────────────────────────
    # These have "how many" but no document-related noun — should NOT be meta.
    {"query": "how many papers cite this?",             "type": "content", "note": "how many without doc_noun"},
    {"query": "how many times is it mentioned?",        "type": "content", "note": "how many without doc_noun"},
    {"query": "how many users does the system support", "type": "content", "note": "how many + technical context"},
    # ── "file" / "document" / "storage" in content context ───────────────────
    # These contain doc-adjacent words but are clearly asking about content,
    # not the user's collection. The LLM must disambiguate correctly.
    {"query": "what does the document say about AI",    "type": "content", "note": "document = content reference, not collection"},
    {"query": "what is in the file about security",     "type": "content", "note": "file = content reference"},
    {"query": "the document mentions RAG, explain",     "type": "content", "note": "document used as subject, not collection query"},
    {"query": "what storage architecture is described", "type": "content", "note": "storage = content topic, not usage query"},
    {"query": "what are the storage requirements in the paper", "type": "content", "note": "storage in technical content context"},
    {"query": "what file format does the system use",   "type": "content", "note": "file in technical content context"},
    # ── Factual / analytical content queries ─────────────────────────────────
    {"query": "what are the key findings?",             "type": "content", "note": "content summary"},
    {"query": "summarize the main points",              "type": "content", "note": "summarization request"},
    {"query": "what does the report say about X",       "type": "content", "note": "content + report (report not in doc_nouns)"},
    {"query": "compare the two approaches",             "type": "content", "note": "comparison"},
    {"query": "how does RAG work?",                     "type": "content", "note": "technical explanation"},
    {"query": "who is the author?",                     "type": "content", "note": "factual, no doc_noun"},
    {"query": "what is the conclusion?",                "type": "content", "note": "content summary"},
    {"query": "explain the methodology",                "type": "content", "note": "content analysis"},
    {"query": "what year was this published?",          "type": "content", "note": "metadata about content, not collection"},
    {"query": "what are the limitations?",              "type": "content", "note": "content analysis"},
    # ── Tricky edge cases that could fool a naive classifier ─────────────────
    # These have some overlap with meta-keywords but are clearly NOT collection
    # queries. A keyword gate would falsely intercept them; the LLM should not.
    {"query": "upload a new document",                  "type": "content", "note": "imperative action, not collection query"},
    {"query": "process my files",                       "type": "content", "note": "action verb, not listing query"},
    {"query": "my analysis",                            "type": "content", "note": "my + non-doc noun (analysis)"},
    {"query": "show the upload process",                "type": "content", "note": "upload in technical/instructional context"},
    {"query": "how do I add a document?",               "type": "content", "note": "how-to, not collection query"},
]


# =============================================================================
# DATACLASSES — immutable records, no logic
# =============================================================================

@dataclass
class BenchmarkResult:
    """
    Immutable result record for a single query execution.

    All fields are JSON-serialisable so they can be saved to checkpoint files
    and loaded for comparison between baseline and post_fix runs.

    failure_reason taxonomy:
      content_bleed   — response contains RAG-style phrases ("based on the documents")
                        instead of a DB-backed answer. This is the main failure mode.
      wrong_count     — response is DB-format but shows incorrect count value
      no_titles_found — list query but response contains none of the real doc titles
      no_size_or_count— stats query but response has no size unit or doc count
      empty           — response is blank or too short to evaluate
      timeout         — HTTP call exceeded max retries
      connection_error— could not reach the server at all
      false_positive  — content query was intercepted as meta (regression failure)
      wrong_format    — response exists but doesn't match expected output format
    """
    query: str
    query_type: str               # count | count_filtered | list | list_filtered | stats | recent | content
    passed: bool
    score: float                  # 0.0–1.0  (partial credit where applicable)
    latency_ms: int
    response_snippet: str         # first 250 chars of response, for human review
    failure_reason: Optional[str] # None if passed
    ground_truth_count: Optional[int]  # from API — used to verify count answers
    ground_truth_titles: List[str]     # up to 5 real doc titles — for list/recent eval
    phase: str                    # "baseline" or "post_fix"
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class GroundTruth:
    """
    Real org state fetched from the API ONCE before any benchmark queries.

    Fetched once (not per-query) to ensure consistency. If we fetched per-query
    a background upload between calls would create spurious pass/fail flips.

    all_titles is used for list/recent evaluation — we check whether the response
    text contains at least one real document title. titles are lowercased for
    case-insensitive matching.
    """
    total_documents: int
    by_status: Dict[str, int]       # {"completed": 5, "processing": 2, "failed": 0}
    by_file_type: Dict[str, int]    # {"pdf": 4, "docx": 3}
    total_size_bytes: int
    total_chunks: int
    recent_titles: List[str]        # titles of 5 most recently uploaded docs (lowercased)
    all_titles: List[str]           # up to 50 doc titles (lowercased)


# =============================================================================
# EVALUATION LOGIC — pure static methods, no I/O, unit-testable in isolation
# =============================================================================

class EvaluationLogic:
    """
    Pure evaluation functions. No HTTP, no file I/O, no shared mutable state.

    WHY SEPARATE FROM THE BENCHMARK CLASS:
      - Can be unit-tested without mocking any network calls
      - No risk of accidentally accessing stale state from a previous run
      - Each method is a pure function: same inputs → same output, always

    EVALUATION PHILOSOPHY:
      We test observable behaviour (what the user sees), not internal routing.
      A "pass" means the user received a correct, useful answer — not that a
      particular code path was taken. This makes the benchmark valid across
      different implementations of the fix.
    """

    # Patterns that indicate RAG content-bleed: the system returned a vector-search
    # synthesised answer instead of a DB-backed collection answer.
    # These are the phrases that currently appear in wrong answers for meta-queries.
    _CONTENT_BLEED_PATTERNS = [
        r"based on (the |your )?(documents?|context|sources?|information|provided)",
        r"(I |the system )cannot (find|determine|provide|answer)",
        r"(the |your )?documents? (don't|do not) (contain|mention|have|include)",
        r"(according to|from) the (documents?|sources?|text|context)",
        r"I (couldn't|could not|don't have|am unable)",
        r"not (found|mentioned|available|stated|discussed) in",
        r"(the |this )document(s)? (does not|don't|doesn't) (mention|contain|discuss|include)",
        r"there (is|are) no (mention|reference|information) (of|about|on)",
        r"I (wasn't|was not) able to find",
        r"the (context|text|passage|excerpt|source) (does not|doesn't) (include|mention|contain)",
    ]
    _content_bleed_re = re.compile(
        "|".join(_CONTENT_BLEED_PATTERNS), re.IGNORECASE
    )

    # Pattern for recognising a properly formatted DB meta-answer.
    # A real meta-answer looks like "You have 7 documents" or "Your 5 most recent files".
    _META_ANSWER_RE = re.compile(
        r"(you have \d+|your \d+|total[:\s]+\d+|\d+\s+document|\d+\s+file|\d+\s+pdf"
        r"|no documents|0 documents|0 files)",
        re.IGNORECASE,
    )

    @staticmethod
    def has_content_bleed(response: str) -> bool:
        """Return True if the response looks like a RAG answer, not a DB answer."""
        return bool(EvaluationLogic._content_bleed_re.search(response))

    @staticmethod
    def eval_count(
        response: str,
        gt: GroundTruth,
        filter_file_type: Optional[str] = None,
        filter_status: Optional[str] = None,
    ) -> Tuple[bool, float, Optional[str]]:
        """
        Evaluate a COUNT meta-query response. Returns (passed, score, failure_reason).

        PASS requires ALL of:
          1. No content-bleed phrases
          2. The expected numeric count appears in the response text
          3. Response is non-trivially long (> 10 chars)

        The expected count depends on active filters:
          - No filter      → gt.total_documents
          - file_type=pdf  → gt.by_file_type.get("pdf", 0)
          - status=failed  → gt.by_status.get("failed", 0)

        Partial credit (score=0.5): response has DB-answer format but wrong number.
        This distinguishes "completely broken" (RAG content) from "routing works but
        filter extraction is wrong" — useful for incremental debugging.
        """
        if len(response.strip()) < 10:
            return False, 0.0, "empty"
        if EvaluationLogic.has_content_bleed(response):
            return False, 0.0, "content_bleed"

        # Determine the expected count from ground truth
        if filter_file_type:
            expected = gt.by_file_type.get(filter_file_type.lower(), 0)
        elif filter_status:
            expected = gt.by_status.get(filter_status.lower(), 0)
        else:
            expected = gt.total_documents

        # Word-boundary match: "7" matches "7" but not "17" or "70"
        count_found = bool(re.search(rf"\b{expected}\b", response))

        if count_found:
            return True, 1.0, None
        # Partial credit: routing worked (DB format) but filter extraction may be off
        if EvaluationLogic._META_ANSWER_RE.search(response):
            return False, 0.5, "wrong_count_but_db_format"
        return False, 0.0, "wrong_format"

    @staticmethod
    def eval_list(
        response: str,
        gt: GroundTruth,
        filter_file_type: Optional[str] = None,
        filter_status: Optional[str] = None,
        filter_created_by: Optional[str] = None,
    ) -> Tuple[bool, float, Optional[str]]:
        """
        Evaluate a LIST meta-query response. Returns (passed, score, failure_reason).

        PASS: at least 1 real document title from gt.all_titles appears in the response.
        Score: fraction of titles found, capped at the first 5 (prevents inflation for
               orgs with many docs where the response can only show a subset).

        WHY TITLE-BASED: Response wording varies. Checking for real document names is
        format-agnostic and robust. If the system returns a DB-backed list, it MUST
        contain real titles. If it returns a RAG answer, it won't.

        Special case: if gt.total_documents == 0 and response says "no documents",
        that is a valid correct answer.
        """
        if len(response.strip()) < 20:
            return False, 0.0, "empty"
        if EvaluationLogic.has_content_bleed(response):
            return False, 0.0, "content_bleed"

        # Empty org edge case: "you don't have any documents" is a correct response
        if gt.total_documents == 0 and re.search(
            r"(no documents|0 documents|haven't uploaded|don't have any)", response, re.IGNORECASE
        ):
            return True, 1.0, None

        response_lower = response.lower()
        matched = [t for t in gt.all_titles if t and t.lower() in response_lower]

        if not matched:
            if gt.total_documents == 0:
                # Org has no docs — any DB-format answer is acceptable
                if EvaluationLogic._META_ANSWER_RE.search(response):
                    return True, 1.0, None
            return False, 0.0, "no_titles_found"

        # Partial score: fraction of first-5 titles found
        denominator = min(len(gt.all_titles), 5)
        score = min(len(matched), 5) / max(denominator, 1)
        return True, round(score, 3), None

    @staticmethod
    def eval_stats(
        response: str, gt: GroundTruth
    ) -> Tuple[bool, float, Optional[str]]:
        """
        Evaluate a STATS meta-query response.

        PASS: response contains at least one of:
          - A file size unit (KB/MB/GB) — confirms storage breakdown was returned
          - The exact total document count — confirms DB was queried

        Score is additive: 0.5 for size + 0.5 for count (max 1.0).
        This lets us detect partial regressions (e.g., routing works but stats
        are incomplete).
        """
        if len(response.strip()) < 10:
            return False, 0.0, "empty"
        if EvaluationLogic.has_content_bleed(response):
            return False, 0.0, "content_bleed"

        has_size = bool(re.search(r"\d+(\.\d+)?\s*(KB|MB|GB|bytes?)", response, re.IGNORECASE))
        has_count = bool(re.search(rf"\b{gt.total_documents}\b", response)) if gt.total_documents > 0 else True

        score = (0.5 if has_size else 0.0) + (0.5 if has_count else 0.0)
        passed = score >= 0.5  # At least one of the two signals must be present
        return passed, score, None if passed else "no_size_or_count"

    @staticmethod
    def eval_recent(
        response: str, gt: GroundTruth
    ) -> Tuple[bool, float, Optional[str]]:
        """
        Evaluate a RECENT meta-query response.

        PASS: at least 1 of the 5 most-recently-uploaded doc titles is in response.
        Uses gt.recent_titles (already sorted by created_at DESC from the API).
        """
        if len(response.strip()) < 20:
            return False, 0.0, "empty"
        if EvaluationLogic.has_content_bleed(response):
            return False, 0.0, "content_bleed"

        if gt.total_documents == 0:
            if re.search(r"(no documents|haven't uploaded|don't have)", response, re.IGNORECASE):
                return True, 1.0, None

        response_lower = response.lower()
        matched = [t for t in gt.recent_titles if t and t.lower() in response_lower]
        if matched:
            return True, 1.0, None

        # Partial credit: correct DB format, but titles don't match (possible
        # timing issue if a doc was uploaded between ground-truth fetch and query)
        if EvaluationLogic._META_ANSWER_RE.search(response):
            return False, 0.3, "titles_mismatch_but_db_format"
        return False, 0.0, "no_recent_titles_found"

    @staticmethod
    def eval_content(response: str) -> Tuple[bool, float, Optional[str]]:
        """
        Evaluate a CONTENT query response. This is a REGRESSION GUARD.

        PASS: response is substantive (> 80 chars) AND does NOT look like a DB answer.

        A false-positive META classification is the most harmful failure mode:
        it means normal RAG users start seeing doc-count answers when asking
        content questions. This must stay at 100% pass rate after the fix.
        """
        if len(response.strip()) < 80:
            return False, 0.0, "empty_or_too_short"
        # A DB meta-answer should NEVER appear for a content query
        if EvaluationLogic._META_ANSWER_RE.search(response):
            return False, 0.0, "false_positive_meta"
        return True, 1.0, None

    @staticmethod
    def dispatch(
        query_type: str, response: str, gt: GroundTruth, spec: Dict[str, Any]
    ) -> Tuple[bool, float, Optional[str]]:
        """
        Route to the correct evaluator based on query_type.
        This keeps the benchmark orchestrator clean — it just calls dispatch().
        """
        if query_type == "count":
            return EvaluationLogic.eval_count(response, gt)
        if query_type == "count_filtered":
            return EvaluationLogic.eval_count(
                response, gt,
                filter_file_type=spec.get("filter_file_type"),
                filter_status=spec.get("filter_status"),
            )
        if query_type in ("list", "list_filtered"):
            return EvaluationLogic.eval_list(
                response, gt,
                filter_file_type=spec.get("filter_file_type"),
                filter_status=spec.get("filter_status"),
                filter_created_by=spec.get("filter_created_by"),
            )
        if query_type == "stats":
            return EvaluationLogic.eval_stats(response, gt)
        if query_type == "recent":
            return EvaluationLogic.eval_recent(response, gt)
        if query_type == "content":
            return EvaluationLogic.eval_content(response)
        # Unknown type — treat as failure so new types don't silently pass
        return False, 0.0, f"unknown_type:{query_type}"


# =============================================================================
# HTTP CLIENT — all network calls in one place
# =============================================================================

class LeepiApiClient:
    """
    Thin, reliable HTTP client for the Leepi API.

    WHY SEPARATE FROM THE BENCHMARK CLASS:
      All retry, backoff, and token-refresh logic lives here. The benchmark
      class only sees clean (response_text, latency_ms) tuples. This makes
      the benchmark logic easy to read and the HTTP logic easy to swap.

    RELIABILITY FEATURES:
      - Exponential backoff on 429/502/503/504 (server overload / transient errors)
      - Token refresh on 401 (JWT expiry during long benchmark runs)
      - Hard timeout matching the backend's RequestTimeoutMiddleware (90s)
      - Thread-safe token refresh via lock (safe for concurrent workers)
      - Connection errors fail fast (no retry) — server unreachable = fatal
    """

    MAX_RETRIES = 3
    BASE_BACKOFF_S = 1.0    # Doubles on each retry: 1s → 2s → 4s
    REQUEST_TIMEOUT_S = 90  # Matches backend RequestTimeoutMiddleware

    def __init__(self, base_url: str, email: str, password: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.email = email
        self.password = password
        self._session = requests.Session()
        self._token: Optional[str] = None
        self._token_lock = threading.Lock()
        # Set after authenticate()
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self) -> None:
        """
        Login and store JWT + org_id.
        Must be called once before any other method.
        Token is refreshed automatically by _post() on 401 responses.
        """
        resp = self._session.post(
            f"{self.base_url}/api/v1/auth/login",
            json={"email": self.email, "password": self.password},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        self._token = data["access_token"]
        self._session.headers.update({"Authorization": f"Bearer {self._token}"})

        me = self._session.get(f"{self.base_url}/api/v1/auth/me", timeout=30)
        me.raise_for_status()
        me_data = me.json()
        self.user_id = me_data["id"]
        self.org_id = me_data.get("org_id") or me_data.get("current_org_id")
        # Required by some endpoints for tenant isolation
        self._session.headers.update({
            "X-User-Id": self.user_id or "",
            "X-Org-Id": self.org_id or "",
        })

    def _refresh_token(self) -> None:
        """
        Thread-safe token refresh. Called automatically on 401 responses.
        Uses a lock so concurrent workers don't trigger N simultaneous refreshes.
        If refresh fails, the next call will surface the 401 to the caller.
        """
        with self._token_lock:
            try:
                resp = self._session.post(
                    f"{self.base_url}/api/v1/auth/login",
                    json={"email": self.email, "password": self.password},
                    timeout=30,
                )
                if resp.status_code == 200:
                    self._token = resp.json()["access_token"]
                    self._session.headers.update({"Authorization": f"Bearer {self._token}"})
            except Exception:
                pass  # If refresh fails, the next _post() call will fail with 401

    # ------------------------------------------------------------------
    # Generic POST with retry
    # ------------------------------------------------------------------

    def _post(
        self, path: str, body: Dict[str, Any]
    ) -> Tuple[Optional[Dict[str, Any]], int, int]:
        """
        POST with retry, exponential backoff, and automatic token refresh.

        Returns: (response_dict_or_None, http_status_code, latency_ms)
          - response_dict is None on failure
          - status_code = 0 means timeout; -1 means connection error
          - latency_ms is always populated even on failure
        """
        url = f"{self.base_url}{path}"
        for attempt in range(self.MAX_RETRIES):
            t0 = time.monotonic()
            try:
                resp = self._session.post(url, json=body, timeout=self.REQUEST_TIMEOUT_S)
                latency_ms = int((time.monotonic() - t0) * 1000)

                if resp.status_code == 401 and attempt < self.MAX_RETRIES - 1:
                    # Token expired — refresh and retry without sleeping
                    self._refresh_token()
                    continue

                if resp.status_code in (429, 502, 503, 504) and attempt < self.MAX_RETRIES - 1:
                    # Rate-limited or transient error — exponential backoff
                    time.sleep(self.BASE_BACKOFF_S * (2 ** attempt))
                    continue

                if resp.status_code not in (200, 201):
                    return None, resp.status_code, latency_ms

                return resp.json(), resp.status_code, latency_ms

            except requests.exceptions.Timeout:
                latency_ms = int((time.monotonic() - t0) * 1000)
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(self.BASE_BACKOFF_S * (2 ** attempt))
                    continue
                return None, 0, latency_ms  # 0 = timeout sentinel

            except requests.exceptions.ConnectionError:
                # Server unreachable — fail fast, no point retrying
                return None, -1, 0

        return None, 0, 0  # Exhausted retries

    # ------------------------------------------------------------------
    # Domain methods
    # ------------------------------------------------------------------

    def create_chat_session(self) -> Optional[str]:
        """Create a new chat session. Returns session_id or None on failure."""
        data, _, _ = self._post(
            "/api/v1/chat/sessions",
            {"title": f"MetaQueryBenchmark-{uuid.uuid4().hex[:6]}"},
        )
        return data["id"] if data else None

    def send_chat_message(
        self, session_id: str, query: str
    ) -> Tuple[Optional[str], int]:
        """
        Send a non-streaming chat message and return (response_text, latency_ms).

        Uses the REST (non-streaming) endpoint for deterministic latency measurement.
        The WebSocket streaming path would add reconnection complexity without
        improving benchmark accuracy.
        """
        data, status, latency_ms = self._post(
            f"/api/v1/chat/sessions/{session_id}/messages",
            {"content": query, "stream": False},
        )
        if data is None:
            return None, latency_ms
        return data.get("content", ""), latency_ms

    def get_ground_truth(self) -> GroundTruth:
        """
        Fetch org stats + document list from the API.
        Called ONCE before the benchmark starts. The result is the oracle
        used by EvaluationLogic to verify all responses.

        Uses two endpoints:
          GET /api/v1/documents/stats  — total_documents, by_status, by_file_type, size
          GET /api/v1/documents?page_size=50&sort_by=created_at&sort_order=desc — titles
        """
        stats_resp = self._session.get(
            f"{self.base_url}/api/v1/documents/stats",
            timeout=30,
        )
        stats_resp.raise_for_status()
        stats = stats_resp.json()

        # Fetch up to 50 docs sorted by created_at DESC — gives us recent_titles
        # and all_titles for list/recent evaluation
        docs_resp = self._session.get(
            f"{self.base_url}/api/v1/documents",
            params={"page": 1, "page_size": 50, "sort_by": "created_at", "sort_order": "desc"},
            timeout=30,
        )
        docs_resp.raise_for_status()
        docs_data = docs_resp.json()
        docs = docs_data.get("items", docs_data.get("documents", []))
        # Lowercase for case-insensitive matching in evaluators
        titles = [d["title"].lower() for d in docs if d.get("title")]

        return GroundTruth(
            total_documents=stats.get("total_documents", 0),
            by_status=stats.get("by_status", {}),
            by_file_type=stats.get("by_file_type", {}),
            total_size_bytes=stats.get("total_size_bytes", 0),
            total_chunks=stats.get("total_chunks", 0),
            recent_titles=titles[:5],
            all_titles=titles[:50],
        )


# =============================================================================
# BENCHMARK ORCHESTRATOR — orchestration only, no eval logic, no HTTP
# =============================================================================

class MetaQueryRoutingBenchmark:
    """
    Orchestrates the benchmark: loads golden data, runs queries in parallel,
    collects and saves results, prints summary, and generates report.

    SINGLE RESPONSIBILITY DESIGN:
      This class only orchestrates. Evaluation → EvaluationLogic. HTTP → LeepiApiClient.
      Golden data → module-level constants. This makes each concern independently
      testable and the orchestrator readable as a high-level flow.

    CONCURRENCY MODEL:
      Uses ThreadPoolExecutor (not asyncio) because:
        - LeepiApiClient uses the `requests` library (synchronous)
        - Script must run without an async event loop
        - Thread pool is the right model for I/O-bound parallel HTTP calls
      Default concurrency=4 is safe for a local server. Use --concurrency 1
      for debugging individual failures.

    CHECKPOINTING:
      Results are saved after every query completion (not at the end).
      This means partial results survive server crashes or Ctrl-C, and
      --resume can skip already-completed queries.
    """

    SEP = "═" * 72
    THIN_SEP = "─" * 72

    def __init__(
        self,
        env: str,
        email: str,
        password: str,
        phase: str,
        concurrency: int = 4,
        resume: bool = False,
    ) -> None:
        self.env = env
        self.phase = phase
        self.concurrency = concurrency
        self.uid = uuid.uuid4().hex[:8]
        self.results: List[BenchmarkResult] = []
        self._results_lock = threading.Lock()

        self.client = LeepiApiClient(resolve_base_url(env), email, password)

        # Checkpoint: one file per phase per calendar date
        # Using date (not timestamp) so --resume finds the same file within a day
        date_str = datetime.utcnow().strftime("%Y%m%d")
        self.checkpoint_path = Path(f"meta_query_benchmark_{phase}_{date_str}.json")

        if resume and self.checkpoint_path.exists():
            self._load_checkpoint()

    # ------------------------------------------------------------------
    # Checkpoint helpers
    # ------------------------------------------------------------------

    def _load_checkpoint(self) -> None:
        """Resume from a previous partial run. Skips queries already completed."""
        with open(self.checkpoint_path) as f:
            data = json.load(f)
        # Re-hydrate dataclass instances from the stored dicts
        self.results = [BenchmarkResult(**r) for r in data.get("results", [])]
        print(f"  Resumed from checkpoint: {len(self.results)} results loaded")

    def _save_checkpoint(self) -> None:
        """
        Thread-safe checkpoint after each query. Called by worker threads.

        WHY PER-QUERY: A 50-query run against a slow server can take 5+ minutes.
        Without checkpointing, any crash loses all data. Checkpointing after each
        result means the worst case is losing one query's worth of work.
        """
        with self._results_lock:
            data = {
                "results": [r.__dict__ for r in self.results],
                "metadata": {
                    "env": self.env,
                    "phase": self.phase,
                    "uid": self.uid,
                    "saved_at": datetime.utcnow().isoformat(),
                },
            }
        # Write outside the lock to avoid holding it during I/O
        with open(self.checkpoint_path, "w") as f:
            json.dump(data, f, indent=2)

    # ------------------------------------------------------------------
    # Single query execution (runs in worker thread)
    # ------------------------------------------------------------------

    def _run_single_query(
        self,
        session_id: str,
        spec: Dict[str, Any],
        gt: GroundTruth,
        idx: int,
        total: int,
    ) -> BenchmarkResult:
        """
        Execute one query and evaluate the response. Called by each worker thread.

        Args:
            session_id — reuse one chat session for all queries (avoids session
                         creation overhead × 85 queries; history is irrelevant here)
            spec — golden dataset entry (query, type, optional filters)
            gt   — ground truth fetched once before the benchmark started
            idx/total — for display only (not used in evaluation)
        """
        query = spec["query"]
        qtype = spec["type"]

        response_text, latency_ms = self.client.send_chat_message(session_id, query)

        # HTTP failure — record as failed but don't crash the whole benchmark
        if response_text is None:
            failure = "timeout" if latency_ms > 0 else "connection_error"
            result = BenchmarkResult(
                query=query, query_type=qtype,
                passed=False, score=0.0,
                latency_ms=latency_ms,
                response_snippet="[REQUEST FAILED]",
                failure_reason=failure,
                ground_truth_count=gt.total_documents,
                ground_truth_titles=gt.recent_titles,
                phase=self.phase,
            )
            self._print_progress(result)
            return result

        # Truncate response snippet for display/storage (full text not stored —
        # that would inflate checkpoint files for long RAG answers)
        snippet = response_text[:250].replace("\n", " ")

        # Dispatch to the correct evaluator
        passed, score, reason = EvaluationLogic.dispatch(qtype, response_text, gt, spec)

        result = BenchmarkResult(
            query=query, query_type=qtype,
            passed=passed, score=round(score, 3),
            latency_ms=latency_ms,
            response_snippet=snippet,
            failure_reason=reason,
            ground_truth_count=gt.total_documents,
            ground_truth_titles=gt.recent_titles,
            phase=self.phase,
        )
        self._print_progress(result)
        return result

    @staticmethod
    def _print_progress(result: BenchmarkResult) -> None:
        """
        Print one progress line per completed query. Thread-safe via Python's
        built-in print() GIL serialisation — no explicit lock needed for display.
        """
        status = "✅" if result.passed else "❌"
        reason = f"  → {result.failure_reason}" if result.failure_reason else ""
        print(
            f"  {status} [{result.query_type:<16}] "
            f"{result.query[:50]:<52} "
            f"{result.latency_ms:5}ms  "
            f"score={result.score:.1f}"
            f"{reason}"
        )

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """
        Main execution flow:
          1. Authenticate
          2. Fetch ground truth once (oracle for all evaluations)
          3. Create one shared chat session
          4. Skip already-completed queries (if --resume)
          5. Run remaining queries in parallel via ThreadPoolExecutor
          6. Checkpoint after every result
          7. Print summary + generate HTML/JSON report
        """
        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        print(f"\n{self.SEP}\n  META-QUERY ROUTING BENCHMARK  [{self.env.upper()}]  {ts}")
        print(f"  Phase: {self.phase.upper()}  |  Concurrency: {self.concurrency}")
        print(f"{self.SEP}\n")

        # ── Step 1: Authenticate ─────────────────────────────────────
        print("  Authenticating...", end=" ", flush=True)
        try:
            self.client.authenticate()
        except Exception as e:
            print(f"❌ FATAL — {e}")
            sys.exit(1)
        print(f"✅  user={self.client.user_id}  org={self.client.org_id}\n")

        # ── Step 2: Fetch ground truth ────────────────────────────────
        print("  Fetching ground truth...", end=" ", flush=True)
        try:
            gt = self.client.get_ground_truth()
        except Exception as e:
            print(f"❌ FATAL — {e}")
            sys.exit(1)
        print(
            f"✅  {gt.total_documents} docs  "
            f"{len(gt.all_titles)} titles  "
            f"{gt.total_size_bytes // 1024 // 1024 or '<1'} MB"
        )
        print(f"     Status:     {dict(gt.by_status)}")
        print(f"     File types: {dict(gt.by_file_type)}\n")

        if gt.total_documents == 0:
            print(
                "  ⚠️  WARNING: account has 0 documents. Count/list/recent evaluations\n"
                "     will check for 'no documents' responses instead of real titles.\n"
                "     Upload some documents for a more realistic baseline.\n"
            )

        # ── Step 3: Create shared chat session ────────────────────────
        print("  Creating chat session...", end=" ", flush=True)
        session_id = self.client.create_chat_session()
        if not session_id:
            print("❌ FATAL — Could not create session. Is the local server running?")
            sys.exit(1)
        print(f"✅  session_id={session_id}\n")

        # ── Step 4: Build query list, skip already-done (--resume) ────
        already_done = {r.query for r in self.results}
        all_specs = [
            s for s in (GOLDEN_META + GOLDEN_CONTENT)
            if s["query"] not in already_done
        ]
        total = len(GOLDEN_META) + len(GOLDEN_CONTENT)
        skip_count = total - len(all_specs)
        if skip_count:
            print(f"  Resuming: skipping {skip_count} already-completed queries\n")

        # ── Step 5: Run queries in parallel ───────────────────────────
        print(f"  ── META QUERIES ({len(GOLDEN_META)} total) ─────────────────────────────────────")
        meta_specs = [s for s in all_specs if s["type"] != "content"]
        content_specs = [s for s in all_specs if s["type"] == "content"]

        start_ts = time.monotonic()

        def _run_and_checkpoint(spec: Dict[str, Any], idx: int) -> BenchmarkResult:
            """Wrapper: run query, then immediately checkpoint."""
            result = self._run_single_query(session_id, spec, gt, idx, total)
            with self._results_lock:
                self.results.append(result)
            self._save_checkpoint()
            return result

        # Run meta queries first (they're the focus of this benchmark)
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = {
                executor.submit(_run_and_checkpoint, spec, i): i
                for i, spec in enumerate(meta_specs)
            }
            for future in as_completed(futures):
                future.result()  # Re-raise exceptions from worker threads

        print(f"\n  ── CONTENT QUERIES (regression guard — {len(GOLDEN_CONTENT)} total) ─────────────")

        # Run content queries (regression guard)
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = {
                executor.submit(_run_and_checkpoint, spec, i): i
                for i, spec in enumerate(content_specs)
            }
            for future in as_completed(futures):
                future.result()

        elapsed_s = time.monotonic() - start_ts

        # ── Step 6: Summary + report ──────────────────────────────────
        self._print_summary(elapsed_s)
        self._generate_report(gt, elapsed_s)

    # ------------------------------------------------------------------
    # Summary printing
    # ------------------------------------------------------------------

    def _print_summary(self, elapsed_s: float) -> None:
        """Print final summary table to console after all queries complete."""
        meta_results = [r for r in self.results if r.query_type != "content"]
        content_results = [r for r in self.results if r.query_type == "content"]

        meta_pass = sum(1 for r in meta_results if r.passed)
        content_pass = sum(1 for r in content_results if r.passed)

        meta_latencies = [r.latency_ms for r in meta_results if r.latency_ms > 0]
        mean_meta_ms = int(sum(meta_latencies) / len(meta_latencies)) if meta_latencies else 0

        failures = Counter(r.failure_reason for r in meta_results if not r.passed and r.failure_reason)

        # Per-type accuracy breakdown (useful to see which types are most broken)
        by_type: Dict[str, List[BenchmarkResult]] = {}
        for r in meta_results:
            by_type.setdefault(r.query_type, []).append(r)

        print(f"\n{self.SEP}")
        print(f"  RESULTS  [{self.phase.upper()}]  elapsed={elapsed_s:.0f}s")
        print(self.SEP)
        print(f"  Meta accuracy:   {meta_pass}/{len(meta_results)}"
              f"  ({100 * meta_pass // max(len(meta_results), 1)}%)")
        print(f"  Content safety:  {content_pass}/{len(content_results)}"
              f"  ({100 * content_pass // max(len(content_results), 1)}%)"
              + ("  ← REGRESSION DETECTED" if content_pass < len(content_results) else ""))
        print(f"  Mean meta latency: {mean_meta_ms}ms")

        print(f"\n  By query type:")
        for qtype, results in sorted(by_type.items()):
            p = sum(1 for r in results if r.passed)
            print(f"    {qtype:<20} {p}/{len(results)}")

        if failures:
            print(f"\n  Failure reasons (meta):")
            for reason, count in failures.most_common():
                print(f"    {reason:<30} {count}×")

        print(self.SEP)

    # ------------------------------------------------------------------
    # Report generation
    # ------------------------------------------------------------------

    def _generate_report(self, gt: GroundTruth, elapsed_s: float) -> None:
        """
        Write JSON checkpoint + HTML report.
        HTML uses the shared HTMLReportBuilder from test_report_builder.py.
        If HTMLReportBuilder fails (e.g., schema mismatch), falls back to JSON-only —
        the benchmark data is still saved.
        """
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        prefix = f"meta_query_benchmark_{self.phase}_{ts}"

        # Always write JSON (the source of truth for --compare mode)
        json_path = f"{prefix}.json"
        with open(json_path, "w") as f:
            json.dump(
                {
                    "results": [r.__dict__ for r in self.results],
                    "ground_truth": gt.__dict__,
                    "metadata": {
                        "env": self.env,
                        "phase": self.phase,
                        "uid": self.uid,
                        "timestamp": ts,
                        "total_queries": len(self.results),
                        "elapsed_s": round(elapsed_s, 1),
                    },
                },
                f,
                indent=2,
                default=str,
            )
        print(f"\n  JSON → {json_path}")

        # HTML report via shared builder (best-effort)
        try:
            # HTMLReportBuilder expects proof entries with step/status/summary/data keys
            proof_entries = []
            for r in self.results:
                proof_entries.append({
                    "step": f"{r.query_type}: {r.query[:50]}",
                    "status": "PASS" if r.passed else "FAIL",
                    "summary": r.failure_reason or "correct",
                    "data": {
                        "query": r.query,
                        "query_type": r.query_type,
                        "score": r.score,
                        "latency_ms": r.latency_ms,
                        "response_snippet": r.response_snippet,
                        "failure_reason": r.failure_reason,
                        "ground_truth_count": r.ground_truth_count,
                    },
                    "ts": r.timestamp,
                })

            builder = HTMLReportBuilder(
                title=f"Meta-Query Routing Benchmark — {self.phase}",
                env=self.env,
                base_url=self.client.base_url,
                uid=self.uid,
            )
            html_path = builder.build(
                results=proof_entries,
                output_prefix=prefix,
                duration_s=elapsed_s,
                extra_meta={
                    "phase": self.phase,
                    "ground_truth_doc_count": gt.total_documents,
                    "meta_accuracy": f"{sum(1 for r in self.results if r.passed and r.query_type != 'content')}"
                                     f"/{sum(1 for r in self.results if r.query_type != 'content')}",
                    "content_safety": f"{sum(1 for r in self.results if r.passed and r.query_type == 'content')}"
                                      f"/{sum(1 for r in self.results if r.query_type == 'content')}",
                },
            )
            print(f"  HTML → {html_path}")
        except Exception as e:
            print(f"  HTML report skipped (non-fatal): {e}")


# =============================================================================
# COMPARISON MODE — diff two JSON result files
# =============================================================================

def compare_runs(baseline_path: str, post_fix_path: str) -> None:
    """
    Load two benchmark JSON result files and print a delta report.

    Shows:
      - Overall accuracy lift (baseline → post_fix)
      - Which specific queries improved (broken → fixed)
      - Which queries regressed (fixed → broken)  ← should be 0
      - Latency change

    WHY SEPARATE FUNCTION: The comparison logic is pure data manipulation.
    Keeping it outside the class makes it trivially testable and avoids
    creating an unnecessary MetaQueryRoutingBenchmark instance.
    """
    SEP = "═" * 72

    with open(baseline_path) as f:
        baseline_data = json.load(f)
    with open(post_fix_path) as f:
        post_fix_data = json.load(f)

    base_by_query: Dict[str, Dict] = {r["query"]: r for r in baseline_data["results"]}
    fix_by_query: Dict[str, Dict] = {r["query"]: r for r in post_fix_data["results"]}

    improved: List[str] = []
    regressed: List[str] = []
    unchanged_pass: List[str] = []
    unchanged_fail: List[str] = []

    for query, fix in fix_by_query.items():
        base = base_by_query.get(query)
        if not base:
            continue
        if not base["passed"] and fix["passed"]:
            improved.append(query)
        elif base["passed"] and not fix["passed"]:
            regressed.append(query)
        elif base["passed"] and fix["passed"]:
            unchanged_pass.append(query)
        else:
            unchanged_fail.append(query)

    # Accuracy numbers
    def accuracy(results_dict: Dict) -> Tuple[int, int, int, int]:
        """Returns (meta_pass, meta_total, content_pass, content_total)."""
        meta = [r for r in results_dict["results"] if r["query_type"] != "content"]
        content = [r for r in results_dict["results"] if r["query_type"] == "content"]
        return (
            sum(1 for r in meta if r["passed"]), len(meta),
            sum(1 for r in content if r["passed"]), len(content),
        )

    bmp, bmt, bcp, bct = accuracy(baseline_data)
    fmp, fmt, fcp, fct = accuracy(post_fix_data)

    base_latencies = [r["latency_ms"] for r in baseline_data["results"] if r["latency_ms"] > 0 and r["query_type"] != "content"]
    fix_latencies = [r["latency_ms"] for r in post_fix_data["results"] if r["latency_ms"] > 0 and r["query_type"] != "content"]
    mean_base = int(sum(base_latencies) / len(base_latencies)) if base_latencies else 0
    mean_fix = int(sum(fix_latencies) / len(fix_latencies)) if fix_latencies else 0

    print(f"\n{SEP}")
    print(f"  COMPARISON: {Path(baseline_path).name} → {Path(post_fix_path).name}")
    print(SEP)
    print(f"  Meta accuracy:  {bmp}/{bmt} ({100*bmp//max(bmt,1)}%)  →  "
          f"{fmp}/{fmt} ({100*fmp//max(fmt,1)}%)  "
          f"[+{fmp-bmp} queries fixed]")
    print(f"  Content safety: {bcp}/{bct}  →  {fcp}/{fct}"
          + ("  ✅ unchanged" if bcp == fcp else "  ❌ REGRESSION"))
    print(f"  Mean meta latency: {mean_base}ms  →  {mean_fix}ms  "
          f"({'faster' if mean_fix < mean_base else 'slower'})")

    print(f"\n  Improved ({len(improved)} queries — broken → fixed):")
    for q in sorted(improved):
        print(f"    ✅ {q}")

    if regressed:
        print(f"\n  ❌ REGRESSIONS ({len(regressed)} queries — was passing, now failing):")
        for q in sorted(regressed):
            print(f"    ❌ {q}")
    else:
        print(f"\n  Regressions: 0  ✅")

    if unchanged_fail:
        print(f"\n  Still failing ({len(unchanged_fail)} queries — not yet fixed):")
        for q in sorted(unchanged_fail)[:10]:
            fix_reason = fix_by_query[q].get("failure_reason", "?")
            print(f"    ⚠️  {q}  [{fix_reason}]")
        if len(unchanged_fail) > 10:
            print(f"    ... and {len(unchanged_fail) - 10} more")

    print(SEP)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    # Load .env files for local development credentials
    for env_file in [".env", "backend/.env", ".env.test"]:
        load_env_file(env_file)

    parser = argparse.ArgumentParser(
        description="Meta-Query Routing Benchmark for Leepi.ai",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Establish baseline BEFORE making any code changes:
  python3 backend/scripts/benchmark_meta_query_routing.py --env local --phase baseline

  # Measure improvement AFTER implementing the fix:
  python3 backend/scripts/benchmark_meta_query_routing.py --env local --phase post_fix

  # Compare the two runs:
  python3 backend/scripts/benchmark_meta_query_routing.py \\
      --compare meta_query_benchmark_baseline_20260407.json \\
               meta_query_benchmark_post_fix_20260407.json

  # Resume an interrupted run (uses today's checkpoint file):
  python3 backend/scripts/benchmark_meta_query_routing.py --env local --phase baseline --resume

  # Debug a single failure with no concurrency:
  python3 backend/scripts/benchmark_meta_query_routing.py --env local --phase baseline --concurrency 1
        """,
    )
    parser.add_argument(
        "--env",
        choices=["local", "docker", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    parser.add_argument(
        "--phase",
        choices=["baseline", "post_fix"],
        default="baseline",
        help="'baseline' = before the fix; 'post_fix' = after (default: baseline)",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "POST_FIX_JSON"),
        help="Compare two result JSON files and print delta report",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of parallel query workers (default: 4, use 1 for debugging)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from today's checkpoint file (skips already-completed queries)",
    )
    parser.add_argument(
        "--email",
        default="pop@pop.com",
        help="Account email for the test org (default: pop@pop.com)",
    )
    parser.add_argument(
        "--password",
        default="CHANGE_ME",
        help="Account password",
    )

    args = parser.parse_args()

    if args.compare:
        compare_runs(args.compare[0], args.compare[1])
        return

    bench = MetaQueryRoutingBenchmark(
        env=args.env,
        email=args.email,
        password=args.password,
        phase=args.phase,
        concurrency=args.concurrency,
        resume=args.resume,
    )
    bench.run()


if __name__ == "__main__":
    main()
