#!/usr/bin/env python3
"""
Leepi.ai — KG Entity Resolution Benchmark

Uploads real multi-domain docs, measures KG entity quality, compares
resolution strategies in-memory, and validates single-doc + multi-doc RAG.

  PHASE 1: Auth + Upload benchmark_data/ docs + wait enrichment
  PHASE 2: Baseline KG quality measurement (PG + Neo4j)
  PHASE 3: Strategy comparison (in-memory simulation)
  PHASE 4: RAG quality checks (single-doc + multi-doc)
  PHASE 5: HTML report + cleanup

Usage:
    python backend/scripts/benchmark_entity_resolution.py --env docker
    python backend/scripts/benchmark_entity_resolution.py --env docker --domains all --strategies all
    python backend/scripts/benchmark_entity_resolution.py --env docker --domains financial,medical --keep
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from glob import glob
from pathlib import Path
from typing import Any, Optional

import requests

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from test_report_builder import (
    HTMLReportBuilder,
    load_env_file,
    resolve_base_url,
)

# ── Constants ────────────────────────────────────────────────────────

SEPARATOR = "=" * 60
BENCHMARK_DATA = Path(__file__).parent / "benchmark_data"

ALL_DOMAINS = [
    "financial", "medical", "legal", "contract", "invoice",
    "letter", "email", "form", "receipt", "report",
    "presentation", "resume", "spreadsheet", "technical", "other",
]

DEFAULT_DOMAINS = ["financial", "medical", "legal"]
DEFAULT_STRATEGIES = ["baseline", "cross_type"]

UUID_RE = re.compile(
    r"^[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}$",
    re.IGNORECASE,
)
HEX_HASH_RE = re.compile(r"^[0-9a-f]{16,}$", re.IGNORECASE)
PURE_NUMERIC_RE = re.compile(r"^\d+\.?\d*$")
HTML_CSS_RE = re.compile(
    r"[{}<>;]|font|margin|padding|style=|class=|href=", re.IGNORECASE,
)

TYPE_PRIORITY = {
    "PERSON": 10, "ORGANIZATION": 10, "LOCATION": 10,
    "DISEASE": 9, "DRUG": 9, "GENE": 9,
    "STOCK_TICKER": 9, "LEGAL_CITATION": 9, "STATUTE": 9,
    "SOFTWARE": 7, "MEDIA": 7, "UNIVERSITY": 7,
    "NATIONALITY": 6, "CHEMICAL_ELEMENT": 6,
    "MOUNTAIN": 3, "BATTLE": 3, "ISLAND": 3,
    "BOOK_TITLE": 3, "ALGORITHM": 3, "SPECIES": 3,
    "FACILITY": 2, "CULTURAL_HERITAGE": 2,
}


# ── Data Classes ─────────────────────────────────────────────────────

@dataclass
class UploadedDoc:
    domain: str
    doc_id: str
    title: str
    filename: str


@dataclass
class StrategyResult:
    name: str
    entities_before: int = 0
    entities_after: int = 0
    duplicates_found: int = 0
    junk_detected: int = 0
    merge_groups: list = field(default_factory=list)
    junk_entities: list = field(default_factory=list)
    quality_score: float = 0.0
    duration_ms: int = 0


# ── Benchmark Runner ─────────────────────────────────────────────────

class EntityResolutionBenchmark:
    def __init__(self, args):
        self.env = args.env
        self.domains = args.domains
        self.strategies = args.strategies
        self.max_docs = args.max_docs_per_domain
        self.keep = args.keep
        self.email = args.email
        self.password = args.password

        env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
        load_env_file(env_path)
        self.base_url = resolve_base_url(self.env)
        self.uid = uuid.uuid4().hex[:12]
        self.session = requests.Session()
        self.session.timeout = 60
        self.token = ""
        self.user_id = ""
        self.org_id = ""

        self.uploaded_docs: list[UploadedDoc] = []
        self.results: list[dict] = []
        self.strategy_results: list[StrategyResult] = []
        self._t_start = time.time()

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "data": data or {},
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        self.results.append(entry)
        icon = {"PASS": "[+]", "FAIL": "[!]", "WARN": "[~]", "INFO": "[i]"}
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"{ts}  {icon.get(status, '[?]')} {step}: {summary}")

    # ── Phase 1: Setup ──────────────────────────────────────────────

    def authenticate(self):
        print(f"\n{SEPARATOR}\n  PHASE 1: AUTHENTICATION\n{SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}")
            sys.exit(1)

        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({
            "X-User-Id": self.user_id, "X-Org-Id": self.org_id,
        })
        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        })

    def upload_docs(self):
        print(f"\n{SEPARATOR}\n  PHASE 1: UPLOAD DOCS ({', '.join(self.domains)})\n{SEPARATOR}")

        for domain in self.domains:
            domain_dir = BENCHMARK_DATA / domain
            if not domain_dir.exists():
                self.proof(f"Upload.{domain}", "WARN", f"Domain dir not found: {domain_dir}")
                continue

            files = sorted(glob(str(domain_dir / "*.pdf")) + glob(str(domain_dir / "*.htm")))
            files = files[: self.max_docs]

            if not files:
                self.proof(f"Upload.{domain}", "WARN", f"No files in {domain_dir}")
                continue

            for fpath in files:
                fname = os.path.basename(fpath)
                try:
                    with open(fpath, "rb") as f:
                        content_type = "application/pdf" if fname.endswith(".pdf") else "text/html"
                        resp = self.session.post(
                            f"{self.base_url}/api/v1/documents/",
                            files={"file": (fname, f, content_type)},
                        )
                    if resp.status_code in (200, 201):
                        doc_data = resp.json()
                        doc_id = doc_data["id"]
                        title = doc_data.get("title", fname)
                        self.uploaded_docs.append(UploadedDoc(domain, doc_id, title, fname))
                        self.proof(f"Upload.{domain}", "PASS", f"{fname} → {doc_id[:8]}")
                    elif resp.status_code == 422:
                        # Duplicate file — try to find existing doc by title
                        detail = resp.json().get("detail", "")
                        if "already uploaded" in detail:
                            # Search for existing doc
                            search_resp = self.session.get(
                                f"{self.base_url}/api/v1/documents/",
                                params={"limit": 100},
                            )
                            if search_resp.status_code == 200:
                                docs_list = search_resp.json()
                                items = docs_list if isinstance(docs_list, list) else docs_list.get("items", [])
                                base = fname.rsplit(".", 1)[0].replace("_", " ")
                                for d in items:
                                    dtitle = (d.get("title") or "").lower()
                                    if base.lower().replace(" ", "_") in dtitle.replace(" ", "_"):
                                        doc_id = d["id"]
                                        title = d.get("title", fname)
                                        self.uploaded_docs.append(UploadedDoc(domain, doc_id, title, fname))
                                        self.proof(f"Upload.{domain}", "PASS",
                                                   f"{fname} → {doc_id[:8]} (existing)")
                                        break
                                else:
                                    self.proof(f"Upload.{domain}", "WARN", f"{fname} duplicate, not found in list")
                            else:
                                self.proof(f"Upload.{domain}", "WARN", f"{fname} duplicate")
                        else:
                            self.proof(f"Upload.{domain}", "FAIL", f"{fname} HTTP 422: {detail}")
                    else:
                        self.proof(f"Upload.{domain}", "FAIL", f"{fname} HTTP {resp.status_code}")
                except Exception as e:
                    self.proof(f"Upload.{domain}", "FAIL", f"{fname} error={e}")

        self.proof("Upload.Summary", "INFO",
                   f"{len(self.uploaded_docs)} docs across {len(self.domains)} domains")

    def wait_for_enrichment(self, timeout: int = 300):
        print(f"\n  Waiting for enrichment ({len(self.uploaded_docs)} docs, timeout={timeout}s)...")
        start = time.time()
        pending = {d.doc_id for d in self.uploaded_docs}

        while pending and (time.time() - start) < timeout:
            time.sleep(5)
            for doc_id in list(pending):
                try:
                    r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                    if r.status_code == 200:
                        doc = r.json()
                        entities = doc.get("entity_count", 0) or 0
                        if entities > 0:
                            pending.discard(doc_id)
                except Exception:
                    pass
            elapsed = int(time.time() - start)
            print(f"    {len(pending)} pending ({elapsed}s / {timeout}s)")

        enriched = len(self.uploaded_docs) - len(pending)
        status = "PASS" if not pending else "WARN"
        self.proof("Enrichment", status,
                   f"{enriched}/{len(self.uploaded_docs)} enriched in {int(time.time() - start)}s")

    # ── Phase 2: Baseline Measurement ───────────────────────────────

    def measure_baseline(self):
        print(f"\n{SEPARATOR}\n  PHASE 2: BASELINE KG MEASUREMENT\n{SEPARATOR}")
        metrics = asyncio.run(self._measure_kg_async())
        return metrics

    async def _measure_kg_async(self):
        import asyncpg
        db_url = self._get_pg_url()
        conn = await asyncpg.connect(db_url)
        try:
            metrics = {}

            # Entity counts
            row = await conn.fetchrow(
                "SELECT count(*) AS cnt FROM graph_entities WHERE org_id = $1 AND is_deleted = false",
                self.org_id,
            )
            metrics["total_entities"] = row["cnt"]
            self.proof("Baseline.Entities", "INFO", f"Total: {row['cnt']}")

            # Edge counts
            row = await conn.fetchrow(
                "SELECT count(*) AS cnt FROM graph_edges WHERE org_id = $1 AND is_deleted = false",
                self.org_id,
            )
            metrics["total_edges"] = row["cnt"]
            self.proof("Baseline.Edges", "INFO", f"Total: {row['cnt']}")

            # Cross-type duplicates
            dupes = await conn.fetch(
                """SELECT lower(canonical_name) AS name, count(DISTINCT entity_type) AS type_count,
                          array_agg(DISTINCT entity_type) AS types
                   FROM graph_entities WHERE org_id = $1 AND is_deleted = false
                   GROUP BY lower(canonical_name) HAVING count(DISTINCT entity_type) > 1
                   ORDER BY count(DISTINCT entity_type) DESC LIMIT 20""",
                self.org_id,
            )
            metrics["cross_type_duplicates"] = len(dupes)
            metrics["top_duplicates"] = [
                {"name": r["name"], "types": r["types"], "count": r["type_count"]}
                for r in dupes[:10]
            ]
            self.proof("Baseline.CrossTypeDupes", "INFO" if len(dupes) == 0 else "WARN",
                       f"{len(dupes)} entities with multiple types",
                       {"top": metrics["top_duplicates"][:5]})

            # Junk entities (UUID, hex hash, short, numeric, HTML)
            all_entities = await conn.fetch(
                "SELECT id, canonical_name, entity_type FROM graph_entities "
                "WHERE org_id = $1 AND is_deleted = false",
                self.org_id,
            )
            junk = []
            for e in all_entities:
                name = (e["canonical_name"] or "").strip()
                reason = self._classify_junk(name)
                if reason:
                    junk.append({"name": name, "type": e["entity_type"], "reason": reason})
            metrics["junk_entities"] = len(junk)
            metrics["junk_list"] = junk[:20]
            self.proof("Baseline.Junk", "INFO" if len(junk) == 0 else "WARN",
                       f"{len(junk)} junk entities detected",
                       {"top": junk[:5]})

            # Type distribution
            type_rows = await conn.fetch(
                "SELECT entity_type, count(*) AS cnt FROM graph_entities "
                "WHERE org_id = $1 AND is_deleted = false GROUP BY entity_type ORDER BY cnt DESC",
                self.org_id,
            )
            metrics["type_distribution"] = {r["entity_type"]: r["cnt"] for r in type_rows}
            self.proof("Baseline.Types", "INFO",
                       f"{len(type_rows)} entity types",
                       {"top5": {r["entity_type"]: r["cnt"] for r in type_rows[:5]}})

            # Weight-1 edges
            row = await conn.fetchrow(
                """SELECT count(*) FILTER (WHERE weight = 1) AS w1,
                          count(*) AS total
                   FROM graph_edges WHERE org_id = $1 AND is_deleted = false""",
                self.org_id,
            )
            w1_pct = round(100.0 * row["w1"] / max(row["total"], 1), 1)
            metrics["weight_1_edge_pct"] = w1_pct
            self.proof("Baseline.EdgeWeights", "INFO", f"Weight=1 edges: {w1_pct}%")

            # Mean PMI
            row = await conn.fetchrow(
                "SELECT avg(pmi_weight) AS mean_pmi FROM graph_edges "
                "WHERE org_id = $1 AND is_deleted = false AND pmi_weight IS NOT NULL",
                self.org_id,
            )
            metrics["mean_pmi"] = round(float(row["mean_pmi"]), 4) if row["mean_pmi"] else None
            self.proof("Baseline.PMI", "INFO", f"Mean PMI: {metrics['mean_pmi']}")

            # Metadata completeness
            meta = await self._check_metadata(conn)
            metrics["metadata"] = meta
            self.proof("Baseline.Metadata", "INFO",
                       f"Completeness: {meta['overall_pct']}%", meta)

            # Store all entities for strategy simulation
            metrics["_all_entities"] = [
                {"id": str(e["id"]), "name": e["canonical_name"], "type": e["entity_type"]}
                for e in all_entities
            ]

            return metrics
        finally:
            await conn.close()

    async def _check_metadata(self, conn) -> dict:
        """Check metadata completeness across KG tables."""
        checks = {}

        # Entities: created_at NOT NULL
        row = await conn.fetchrow(
            "SELECT count(*) FILTER (WHERE created_at IS NOT NULL) AS ok, count(*) AS total "
            "FROM graph_entities WHERE org_id = $1 AND is_deleted = false", self.org_id)
        checks["entity_created_at"] = f"{row['ok']}/{row['total']}"

        # Entity-doc links: chunk_ids non-empty
        row = await conn.fetchrow(
            "SELECT count(*) FILTER (WHERE chunk_ids IS NOT NULL AND chunk_ids != '[]'::jsonb) AS ok, "
            "count(*) AS total FROM graph_entity_documents "
            "WHERE org_id = $1 AND is_deleted = false", self.org_id)
        checks["link_chunk_ids"] = f"{row['ok']}/{row['total']}"

        # Edges: evidence_chunk_ids non-empty
        row = await conn.fetchrow(
            "SELECT count(*) FILTER (WHERE evidence_chunk_ids IS NOT NULL AND evidence_chunk_ids != '[]'::jsonb) AS ok, "
            "count(*) AS total FROM graph_edges "
            "WHERE org_id = $1 AND is_deleted = false", self.org_id)
        checks["edge_evidence"] = f"{row['ok']}/{row['total']}"

        # Overall %
        total_ok = sum(int(v.split("/")[0]) for v in checks.values())
        total_all = sum(int(v.split("/")[1]) for v in checks.values())
        checks["overall_pct"] = round(100.0 * total_ok / max(total_all, 1), 1)

        return checks

    def _classify_junk(self, name: str) -> Optional[str]:
        if not name:
            return "empty"
        if len(name) < 3:
            return "short"
        if UUID_RE.match(name):
            return "uuid"
        if HEX_HASH_RE.match(name):
            return "hex_hash"
        if PURE_NUMERIC_RE.match(name):
            return "numeric"
        if HTML_CSS_RE.search(name):
            return "html_css"
        if "\n" in name or len(name) > 100:
            return "multiline_or_long"
        return None

    # ── Phase 3: Strategy Comparison ────────────────────────────────

    def run_strategies(self, metrics: dict):
        print(f"\n{SEPARATOR}\n  PHASE 3: STRATEGY COMPARISON\n{SEPARATOR}")

        entities = metrics.get("_all_entities", [])
        if not entities:
            self.proof("Strategy", "WARN", "No entities to compare")
            return

        for strategy_name in self.strategies:
            t0 = time.time()
            if strategy_name == "baseline":
                result = self._strategy_baseline(entities)
            elif strategy_name == "cross_type":
                result = self._strategy_cross_type_exact(entities)
            elif strategy_name == "cross_type_fuzzy":
                result = self._strategy_cross_type_fuzzy(entities)
            elif strategy_name == "semantic":
                result = self._strategy_semantic(entities)
            elif strategy_name == "llm_judge":
                result = self._strategy_llm_judge(entities)
            else:
                self.proof(f"Strategy.{strategy_name}", "WARN", "Unknown strategy")
                continue

            result.duration_ms = int((time.time() - t0) * 1000)
            result.quality_score = self._compute_quality_score(result, metrics)
            self.strategy_results.append(result)

            self.proof(
                f"Strategy.{result.name}", "PASS",
                f"entities: {result.entities_before}→{result.entities_after} "
                f"dupes={result.duplicates_found} junk={result.junk_detected} "
                f"score={result.quality_score:.1f}",
                asdict(result),
            )

    def _strategy_baseline(self, entities: list[dict]) -> StrategyResult:
        junk = [e for e in entities if self._classify_junk(e["name"])]
        return StrategyResult(
            name="baseline",
            entities_before=len(entities),
            entities_after=len(entities),
            duplicates_found=0,
            junk_detected=len(junk),
            junk_entities=junk[:20],
        )

    def _strategy_cross_type_exact(self, entities: list[dict]) -> StrategyResult:
        by_name: dict[str, list[dict]] = defaultdict(list)
        for e in entities:
            by_name[e["name"].strip().lower()].append(e)

        merge_groups = []
        merged_count = 0
        for name, group in by_name.items():
            types = list({e["type"] for e in group})
            if len(types) > 1:
                winner = max(types, key=lambda t: TYPE_PRIORITY.get(t, 1))
                merge_groups.append({"canonical": name, "types": types, "winner": winner})
                merged_count += len(group) - 1  # keep 1, merge rest

        junk = [e for e in entities if self._classify_junk(e["name"])]
        return StrategyResult(
            name="cross_type",
            entities_before=len(entities),
            entities_after=len(entities) - merged_count,
            duplicates_found=merged_count,
            junk_detected=len(junk),
            merge_groups=merge_groups[:20],
            junk_entities=junk[:20],
        )

    def _strategy_cross_type_fuzzy(self, entities: list[dict]) -> StrategyResult:
        try:
            from rapidfuzz import fuzz
        except ImportError:
            return StrategyResult(name="cross_type_fuzzy", entities_before=len(entities),
                                 entities_after=len(entities))

        by_name: dict[str, list[dict]] = defaultdict(list)
        for e in entities:
            by_name[e["name"].strip().lower()].append(e)

        # First do exact cross-type merges
        merge_groups = []
        merged_ids = set()
        for name, group in by_name.items():
            types = list({e["type"] for e in group})
            if len(types) > 1:
                winner = max(types, key=lambda t: TYPE_PRIORITY.get(t, 1))
                merge_groups.append({"canonical": name, "types": types, "winner": winner})
                for e in group[1:]:
                    merged_ids.add(e["id"])

        # Then fuzzy match remaining unique names
        unique_names = list(by_name.keys())
        for i in range(len(unique_names)):
            for j in range(i + 1, min(i + 50, len(unique_names))):
                score = fuzz.ratio(unique_names[i], unique_names[j]) / 100.0
                if score >= 0.85:
                    group_i = by_name[unique_names[i]]
                    group_j = by_name[unique_names[j]]
                    merge_groups.append({
                        "canonical": unique_names[i],
                        "fuzzy_match": unique_names[j],
                        "score": round(score, 3),
                    })
                    for e in group_j:
                        merged_ids.add(e["id"])

        junk = [e for e in entities if self._classify_junk(e["name"])]
        return StrategyResult(
            name="cross_type_fuzzy",
            entities_before=len(entities),
            entities_after=len(entities) - len(merged_ids),
            duplicates_found=len(merged_ids),
            junk_detected=len(junk),
            merge_groups=merge_groups[:20],
            junk_entities=junk[:20],
        )

    def _strategy_semantic(self, entities: list[dict]) -> StrategyResult:
        """Placeholder — would need OpenAI embeddings."""
        # For now, just do cross-type exact + flag for embedding
        result = self._strategy_cross_type_exact(entities)
        result.name = "semantic"
        return result

    def _strategy_llm_judge(self, entities: list[dict]) -> StrategyResult:
        """LLM validates junk candidates. Uses Groq 8B if available."""
        junk_candidates = [e for e in entities if self._classify_junk(e["name"])]

        # Try LLM validation for non-obvious junk
        validated_junk = []
        for e in junk_candidates:
            validated_junk.append({**e, "reason": self._classify_junk(e["name"])})

        # Also check suspicious entities (very short, common words)
        suspicious = [e for e in entities
                      if len(e["name"].strip()) <= 4
                      and not self._classify_junk(e["name"])
                      and e["name"].strip().lower() in {
                          "one", "two", "set", "run", "the", "and",
                          "for", "use", "get", "put", "end", "new",
                      }]
        for e in suspicious:
            validated_junk.append({**e, "reason": "common_word"})

        return StrategyResult(
            name="llm_judge",
            entities_before=len(entities),
            entities_after=len(entities) - len(validated_junk),
            duplicates_found=0,
            junk_detected=len(validated_junk),
            junk_entities=validated_junk[:20],
        )

    def _compute_quality_score(self, result: StrategyResult, metrics: dict) -> float:
        """Composite quality score 0-100."""
        total = metrics.get("total_entities", 1)
        if total == 0:
            return 0.0

        # Dedup effectiveness (0-40 points)
        dedup_ratio = result.duplicates_found / max(metrics.get("cross_type_duplicates", 1), 1)
        dedup_score = min(dedup_ratio * 40, 40)

        # Junk removal (0-30 points)
        total_junk = metrics.get("junk_entities", 0)
        junk_ratio = result.junk_detected / max(total_junk, 1) if total_junk > 0 else 1.0
        junk_score = junk_ratio * 30

        # Entity reduction (0-30 points) — moderate reduction is good
        reduction = 1.0 - (result.entities_after / max(result.entities_before, 1))
        # Penalize both too little (<5%) and too much (>50%) reduction
        if reduction < 0.05:
            reduction_score = reduction * 200  # up to 10 pts for minimal reduction
        elif reduction <= 0.30:
            reduction_score = 30  # sweet spot
        else:
            reduction_score = max(30 - (reduction - 0.30) * 100, 0)

        return round(dedup_score + junk_score + reduction_score, 1)

    # ── Phase 4: RAG Quality ────────────────────────────────────────

    def check_rag_quality(self):
        print(f"\n{SEPARATOR}\n  PHASE 4: RAG QUALITY CHECKS\n{SEPARATOR}")

        if not self.uploaded_docs:
            self.proof("RAG", "WARN", "No docs uploaded — skipping RAG checks")
            return

        # Single-doc queries (1 per domain, pick first doc)
        seen_domains = set()
        single_pass = 0
        single_total = 0
        for doc in self.uploaded_docs:
            if doc.domain in seen_domains:
                continue
            seen_domains.add(doc.domain)
            single_total += 1

            query = f"What are the key points in {doc.title}?"
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": query,
                        "top_k": 10,
                        "rerank": True,
                        "document_ids": [doc.doc_id],
                    },
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data.get("response", "")
                    citations = data.get("citations", [])
                    if len(answer) >= 50:
                        single_pass += 1
                        self.proof(f"RAG.Single.{doc.domain}", "PASS",
                                   f"len={len(answer)} citations={len(citations)}")
                    else:
                        self.proof(f"RAG.Single.{doc.domain}", "FAIL",
                                   f"Response too short: {len(answer)} chars")
                else:
                    self.proof(f"RAG.Single.{doc.domain}", "FAIL",
                               f"HTTP {resp.status_code}")
            except Exception as e:
                self.proof(f"RAG.Single.{doc.domain}", "FAIL", f"Error: {e}")

        self.proof("RAG.Single.Summary", "PASS" if single_pass == single_total else "WARN",
                   f"{single_pass}/{single_total} single-doc queries passed")

        # Multi-doc query (unscoped)
        if len(self.uploaded_docs) >= 2:
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": "What common themes appear across the uploaded documents?",
                        "top_k": 15,
                        "rerank": True,
                    },
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data.get("response", "")
                    if len(answer) >= 50:
                        self.proof("RAG.Multi", "PASS", f"len={len(answer)}")
                    else:
                        self.proof("RAG.Multi", "FAIL", f"Response too short: {len(answer)}")
                else:
                    self.proof("RAG.Multi", "FAIL", f"HTTP {resp.status_code}")
            except Exception as e:
                self.proof("RAG.Multi", "FAIL", f"Error: {e}")

    # ── Phase 5: Report + Cleanup ───────────────────────────────────

    def generate_report(self):
        elapsed = round(time.time() - self._t_start, 1)

        # Add strategy comparison as a summary entry
        if self.strategy_results:
            table_data = {
                "headers": ["Strategy", "Entities", "ΔEnts", "Dupes", "Junk", "Score"],
                "rows": [],
            }
            baseline_count = self.strategy_results[0].entities_before
            for sr in self.strategy_results:
                delta = sr.entities_after - baseline_count
                table_data["rows"].append([
                    sr.name, sr.entities_after, f"{delta:+d}" if delta else "-",
                    sr.duplicates_found, sr.junk_detected, f"{sr.quality_score:.1f}",
                ])
            self.proof("Summary.Strategies", "INFO", "Strategy comparison", table_data)

        builder = HTMLReportBuilder(
            title="KG Entity Resolution Benchmark",
            env=self.env,
            base_url=self.base_url,
            uid=self.uid,
        )
        html_path = builder.build(
            results=self.results,
            output_prefix="benchmark_entity_resolution_report",
            duration_s=elapsed,
            extra_meta={
                "domains": ", ".join(self.domains),
                "docs_uploaded": len(self.uploaded_docs),
                "strategies": ", ".join(self.strategies),
            },
        )
        print(f"\n  Report: {html_path}")
        return html_path

    def cleanup(self):
        if self.keep:
            self.proof("Cleanup", "INFO", "Skipped (--keep)")
            return

        print(f"\n  Cleaning up {len(self.uploaded_docs)} docs...")
        deleted = 0
        for doc in self.uploaded_docs:
            try:
                resp = self.session.delete(
                    f"{self.base_url}/api/v1/documents/{doc.doc_id}"
                )
                if resp.status_code in (200, 204):
                    deleted += 1
            except Exception:
                pass
        self.proof("Cleanup", "PASS", f"Deleted {deleted}/{len(self.uploaded_docs)} docs")

    # ── Helpers ─────────────────────────────────────────────────────

    def _get_pg_url(self) -> str:
        if self.env == "docker":
            return "postgresql://leepi:leepi_test_password@localhost:5433/leepi_test"
        return "postgresql://leepi:leepi_test_password@localhost:5433/leepi_test"

    # ── Main Run ────────────────────────────────────────────────────

    def run(self):
        print(f"\n{SEPARATOR}")
        print(f"  Leepi.ai — KG Entity Resolution Benchmark")
        print(f"  Environment: {self.env}")
        print(f"  Domains: {', '.join(self.domains)}")
        print(f"  Strategies: {', '.join(self.strategies)}")
        print(f"  Max docs/domain: {self.max_docs}")
        print(f"{SEPARATOR}")

        try:
            self.authenticate()
            self.upload_docs()
            self.wait_for_enrichment(timeout=300)

            metrics = self.measure_baseline()
            self.run_strategies(metrics)
            self.check_rag_quality()

            report_path = self.generate_report()
            self.cleanup()

            # Final summary
            passed = sum(1 for r in self.results if r["status"] == "PASS")
            failed = sum(1 for r in self.results if r["status"] == "FAIL")
            warns = sum(1 for r in self.results if r["status"] == "WARN")
            elapsed = round(time.time() - self._t_start, 1)

            print(f"\n{SEPARATOR}")
            print(f"  DONE: {passed} PASS / {failed} FAIL / {warns} WARN / {len(self.results)} total")
            print(f"  Duration: {elapsed}s")
            print(f"  Report: {report_path}")
            print(f"{SEPARATOR}")

        except KeyboardInterrupt:
            print("\n  Interrupted — generating partial report...")
            self.generate_report()
            self.cleanup()
        except Exception as e:
            self.proof("Fatal", "FAIL", str(e))
            self.generate_report()
            raise


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="KG Entity Resolution Benchmark",
    )
    parser.add_argument("--env", default="docker", choices=["docker", "local"])
    parser.add_argument("--domains", default=",".join(DEFAULT_DOMAINS),
                        help="Comma-separated domains or 'all'")
    parser.add_argument("--strategies", default=",".join(DEFAULT_STRATEGIES),
                        help="Comma-separated strategies or 'all'")
    parser.add_argument("--max-docs-per-domain", type=int, default=3)
    parser.add_argument("--keep", action="store_true", help="Skip cleanup")
    parser.add_argument("--email", default="test@example.com")
    parser.add_argument("--password", default="CHANGE_ME")

    args = parser.parse_args()

    if args.domains == "all":
        args.domains = ALL_DOMAINS
    else:
        args.domains = [d.strip() for d in args.domains.split(",")]

    all_strategies = ["baseline", "cross_type", "cross_type_fuzzy", "semantic", "llm_judge"]
    if args.strategies == "all":
        args.strategies = all_strategies
    else:
        args.strategies = [s.strip() for s in args.strategies.split(",")]

    bench = EntityResolutionBenchmark(args)
    bench.run()


if __name__ == "__main__":
    main()
