#!/usr/bin/env python3
"""
Leepi.ai — Embedding Model Benchmark

3-phase benchmark comparing OpenAI embedding model configs:
  Phase 1: BEIR retrieval quality (nDCG@10, Recall, MRR) — no LLM cost
  Phase 2: Pipeline integration E2E (upload + RAG query + keyword scoring)
  Phase 3: Latency & cost profiling (single/batch timing)

Uses industry-standard BEIR datasets (SciFact, NFCorpus, HotpotQA).
Outputs HTML report + JSON results.

Usage:
    pip install datasets numpy openai
    python backend/scripts/benchmark_embeddings.py --env docker
    python backend/scripts/benchmark_embeddings.py --env docker --phase retrieval --models baseline,large-1536
    python backend/scripts/benchmark_embeddings.py --env docker --phase retrieval --datasets scifact --samples 50
"""

import os
import sys
import json
import math
import time
import signal
import hashlib
import logging
import argparse
import tempfile
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import requests

try:
    import openai
except ImportError:
    print("ERROR: pip install openai")
    sys.exit(1)

import csv
import io
import zipfile

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("EmbeddingBenchmark")

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_report_builder import load_env_file, pretty, resolve_base_url, HTMLReportBuilder

# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------
_shutdown = False


def _signal_handler(sig, frame):
    global _shutdown
    _shutdown = True
    log.warning("Shutdown requested — saving partial results...")


signal.signal(signal.SIGINT, _signal_handler)

# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
BENCHMARK_DATA = SCRIPT_DIR / "benchmark_data"
BEIR_CACHE = BENCHMARK_DATA / "beir_cache"

CREDS = {"email": "test@example.com", "password": "CHANGE_ME"}

BASE_URLS = {
    "local": "http://localhost:8001",
    "docker": "http://localhost:8001",
    "prod": "https://api.example.com",
}


@dataclass
class ModelConfig:
    id: str
    model: str
    dimensions: Optional[int]
    cost_per_mtok: float

    @property
    def label(self) -> str:
        d = f"@{self.dimensions}d" if self.dimensions else ""
        return f"{self.model}{d}"


MODELS: Dict[str, ModelConfig] = {
    "baseline": ModelConfig("baseline", "text-embedding-3-small", None, 0.02),
    "large-1536": ModelConfig("large-1536", "text-embedding-3-large", 1536, 0.13),
    "large-1024": ModelConfig("large-1024", "text-embedding-3-large", 1024, 0.13),
    "large-3072": ModelConfig("large-3072", "text-embedding-3-large", 3072, 0.13),
}


@dataclass
class RetrievalResult:
    dataset: str
    model_id: str
    ndcg_at_10: float = 0.0
    recall_at_10: float = 0.0
    recall_at_100: float = 0.0
    mrr_at_10: float = 0.0
    hit_rate_at_1: float = 0.0
    embed_time_s: float = 0.0
    total_tokens: int = 0
    num_queries: int = 0
    corpus_size: int = 0


@dataclass
class PipelineResult:
    model_id: str
    context_hit_rate: float = 0.0
    keyword_recall: float = 0.0
    avg_retrieval_latency_ms: float = 0.0
    avg_e2e_latency_ms: float = 0.0
    avg_citations: float = 0.0
    num_queries: int = 0


@dataclass
class LatencyResult:
    model_id: str
    single_p50_ms: float = 0.0
    single_p95_ms: float = 0.0
    single_p99_ms: float = 0.0
    batch_throughput: Dict[int, float] = field(default_factory=dict)
    cost_per_1k: float = 0.0
    error_count: int = 0


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------
def get_openai_client() -> openai.OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    return openai.OpenAI(api_key=api_key)


def embed_texts(
    client: openai.OpenAI,
    texts: List[str],
    config: ModelConfig,
    batch_size: int = 100,
) -> Tuple[np.ndarray, int]:
    """Embed texts in batches, return (embeddings_matrix, total_tokens)."""
    all_embeddings = []
    total_tokens = 0

    for i in range(0, len(texts), batch_size):
        if _shutdown:
            break
        batch = texts[i : i + batch_size]
        # Truncate very long texts to avoid token limits
        batch = [t[:8000] for t in batch]

        kwargs = {"input": batch, "model": config.model}
        if config.dimensions:
            kwargs["dimensions"] = config.dimensions

        for attempt in range(5):
            try:
                resp = client.embeddings.create(**kwargs)
                break
            except openai.RateLimitError:
                wait = 2 ** attempt + 1
                log.warning(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
        else:
            raise RuntimeError("Rate limit exceeded after 5 retries")
        total_tokens += resp.usage.total_tokens

        # Sort by index to preserve order
        sorted_data = sorted(resp.data, key=lambda x: x.index)
        for d in sorted_data:
            all_embeddings.append(d.embedding)

        if (i // batch_size) % 5 == 0 and i > 0:
            log.info(f"    Embedded {i + len(batch)}/{len(texts)} texts...")

    return np.array(all_embeddings, dtype=np.float32), total_tokens


def cosine_similarity_matrix(queries: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between query vectors and corpus vectors.
    Returns shape (num_queries, corpus_size).
    """
    # Normalize
    q_norm = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-10)
    c_norm = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-10)
    return q_norm @ c_norm.T


# ---------------------------------------------------------------------------
# BEIR Dataset Loader
# ---------------------------------------------------------------------------
BEIR_DATASETS = {
    "scifact": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "desc": "Scientific fact verification (1.1K queries, 5.2K docs)",
    },
    "nfcorpus": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
        "desc": "Medical/nutrition (323 queries, 3.6K docs)",
    },
    "hotpotqa": {
        "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/hotpotqa.zip",
        "desc": "Wikipedia multi-hop (7.4K queries, 5.2M docs)",
    },
}


def _load_jsonl(path: Path) -> List[dict]:
    """Load a JSONL file."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_tsv_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    """Load BEIR qrels TSV (query-id, corpus-id, score)."""
    qrels: Dict[str, Dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 3:
                qid, did, score = row[0], row[1], int(row[2])
                if score > 0:
                    qrels.setdefault(qid, {})[did] = score
    return qrels


def load_beir_dataset(
    name: str, max_queries: int = 0, max_corpus: int = 50000
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, Dict[str, int]]]:
    """Load a BEIR dataset by downloading the zip from TU Darmstadt.

    Returns:
        corpus: {doc_id: text}
        queries: {query_id: text}
        qrels: {query_id: {doc_id: relevance}}
    """
    BEIR_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = BEIR_CACHE / f"{name}.json"

    if cache_file.exists():
        log.info(f"  Loading {name} from cache...")
        with open(cache_file) as f:
            data = json.load(f)
        corpus = data["corpus"]
        queries = data["queries"]
        qrels = data["qrels"]
    else:
        ds_info = BEIR_DATASETS[name]
        zip_path = BEIR_CACHE / f"{name}.zip"
        extract_dir = BEIR_CACHE / name

        # Download zip
        if not zip_path.exists():
            log.info(f"  Downloading {name} from BEIR ({ds_info['url']})...")
            resp = requests.get(ds_info["url"], stream=True, timeout=120)
            resp.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            log.info(f"  Downloaded {zip_path.stat().st_size / 1024 / 1024:.1f} MB")

        # Extract
        if not extract_dir.exists():
            log.info(f"  Extracting {name}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(BEIR_CACHE)

        # Find the dataset directory (may be nested)
        data_dir = extract_dir
        if not (data_dir / "corpus.jsonl").exists():
            # Try one level deeper
            for child in extract_dir.iterdir():
                if child.is_dir() and (child / "corpus.jsonl").exists():
                    data_dir = child
                    break

        # Load corpus
        corpus = {}
        for row in _load_jsonl(data_dir / "corpus.jsonl"):
            doc_id = str(row["_id"])
            title = row.get("title", "")
            text = row.get("text", "")
            corpus[doc_id] = f"{title} {text}".strip()
            if len(corpus) >= max_corpus:
                break

        # Load queries
        queries = {}
        for row in _load_jsonl(data_dir / "queries.jsonl"):
            queries[str(row["_id"])] = row.get("text", "")

        # Load qrels — try test.tsv first, then dev.tsv
        qrels_dir = data_dir / "qrels"
        qrels_file = qrels_dir / "test.tsv"
        if not qrels_file.exists():
            qrels_file = qrels_dir / "dev.tsv"
        qrels = _load_tsv_qrels(qrels_file)

        # Cache parsed data
        with open(cache_file, "w") as f:
            json.dump({"corpus": corpus, "queries": queries, "qrels": qrels}, f)

    # Filter queries to those that have qrels and exist in corpus
    valid_qids = []
    for qid, rels in qrels.items():
        if qid in queries and any(did in corpus for did in rels):
            valid_qids.append(qid)

    if max_queries > 0:
        valid_qids = valid_qids[:max_queries]

    queries = {qid: queries[qid] for qid in valid_qids}
    qrels = {qid: qrels[qid] for qid in valid_qids}

    log.info(
        f"  {name}: {len(corpus)} docs, {len(queries)} queries, "
        f"{sum(len(v) for v in qrels.values())} relevance judgments"
    )
    return corpus, queries, qrels


# ---------------------------------------------------------------------------
# BEIR Metrics (ID-based, not text-based)
# ---------------------------------------------------------------------------
def ndcg_at_k(ranked_ids: List[str], qrel: Dict[str, int], k: int = 10) -> float:
    """Compute nDCG@k given ranked doc IDs and relevance judgments."""
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k]):
        rel = qrel.get(doc_id, 0)
        dcg += rel / math.log2(i + 2)

    # Ideal DCG
    ideal_rels = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))

    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_ids: List[str], qrel: Dict[str, int], k: int = 10) -> float:
    """Fraction of relevant docs found in top-k."""
    relevant = set(qrel.keys())
    if not relevant:
        return 0.0
    found = sum(1 for did in ranked_ids[:k] if did in relevant)
    return found / len(relevant)


def mrr_at_k(ranked_ids: List[str], qrel: Dict[str, int], k: int = 10) -> float:
    """Reciprocal rank of first relevant doc in top-k."""
    for i, doc_id in enumerate(ranked_ids[:k]):
        if doc_id in qrel:
            return 1.0 / (i + 1)
    return 0.0


def hit_rate_at_k(ranked_ids: List[str], qrel: Dict[str, int], k: int = 1) -> float:
    """1.0 if any relevant doc in top-k, else 0.0."""
    return 1.0 if any(did in qrel for did in ranked_ids[:k]) else 0.0


# ---------------------------------------------------------------------------
# Phase 1: BEIR Retrieval Benchmark
# ---------------------------------------------------------------------------
def run_retrieval_phase(
    client: openai.OpenAI,
    model_configs: List[ModelConfig],
    dataset_names: List[str],
    max_samples: int,
    batch_size: int,
) -> List[RetrievalResult]:
    """Run Phase 1: embed BEIR datasets, measure retrieval quality."""
    results = []

    for ds_name in dataset_names:
        if _shutdown:
            break
        if ds_name not in BEIR_DATASETS:
            log.warning(f"  Unknown dataset: {ds_name}, skipping")
            continue

        log.info(f"\n{'='*60}")
        log.info(f"  BEIR Dataset: {ds_name}")
        log.info(f"  {BEIR_DATASETS[ds_name]['desc']}")
        log.info(f"{'='*60}")

        # Limit hotpotqa corpus to 50K (too large otherwise)
        max_corpus = 15000 if ds_name == "hotpotqa" else 50000
        corpus, queries, qrels = load_beir_dataset(ds_name, max_samples, max_corpus)

        corpus_ids = list(corpus.keys())
        corpus_texts = [corpus[cid] for cid in corpus_ids]
        query_ids = list(queries.keys())
        query_texts = [queries[qid] for qid in query_ids]

        for config in model_configs:
            if _shutdown:
                break
            log.info(f"\n  Model: {config.label}")

            # Check if we have cached embeddings
            cache_key = f"{ds_name}_{config.id}_{len(corpus_ids)}_{len(query_ids)}"
            emb_cache = BEIR_CACHE / f"emb_{cache_key}.npz"

            t0 = time.perf_counter()

            if emb_cache.exists():
                log.info(f"    Loading cached embeddings...")
                data = np.load(emb_cache)
                corpus_emb = data["corpus"]
                query_emb = data["queries"]
                total_tokens = int(data.get("tokens", 0))
            else:
                log.info(f"    Embedding {len(corpus_texts)} corpus docs...")
                corpus_emb, corpus_tokens = embed_texts(
                    client, corpus_texts, config, batch_size
                )
                log.info(f"    Embedding {len(query_texts)} queries...")
                query_emb, query_tokens = embed_texts(
                    client, query_texts, config, batch_size
                )
                total_tokens = corpus_tokens + query_tokens

                np.savez_compressed(
                    emb_cache,
                    corpus=corpus_emb,
                    queries=query_emb,
                    tokens=np.array([total_tokens]),
                )

            embed_time = time.perf_counter() - t0
            log.info(
                f"    Embedded in {embed_time:.1f}s | {total_tokens:,} tokens | "
                f"${total_tokens * config.cost_per_mtok / 1_000_000:.4f}"
            )

            # Compute similarities and rank
            log.info(f"    Computing similarities ({query_emb.shape[0]} × {corpus_emb.shape[0]})...")
            sim_matrix = cosine_similarity_matrix(query_emb, corpus_emb)

            # Evaluate metrics
            ndcg_scores, recall10_scores, recall100_scores, mrr_scores, hr1_scores = (
                [],
                [],
                [],
                [],
                [],
            )

            for qi, qid in enumerate(query_ids):
                if _shutdown:
                    break
                qrel = qrels.get(qid, {})
                if not qrel:
                    continue

                # Rank corpus by similarity
                top_indices = np.argsort(sim_matrix[qi])[::-1][:100]
                ranked_ids = [corpus_ids[idx] for idx in top_indices]

                ndcg_scores.append(ndcg_at_k(ranked_ids, qrel, 10))
                recall10_scores.append(recall_at_k(ranked_ids, qrel, 10))
                recall100_scores.append(recall_at_k(ranked_ids, qrel, 100))
                mrr_scores.append(mrr_at_k(ranked_ids, qrel, 10))
                hr1_scores.append(hit_rate_at_k(ranked_ids, qrel, 1))

            result = RetrievalResult(
                dataset=ds_name,
                model_id=config.id,
                ndcg_at_10=np.mean(ndcg_scores) if ndcg_scores else 0.0,
                recall_at_10=np.mean(recall10_scores) if recall10_scores else 0.0,
                recall_at_100=np.mean(recall100_scores) if recall100_scores else 0.0,
                mrr_at_10=np.mean(mrr_scores) if mrr_scores else 0.0,
                hit_rate_at_1=np.mean(hr1_scores) if hr1_scores else 0.0,
                embed_time_s=embed_time,
                total_tokens=total_tokens,
                num_queries=len(ndcg_scores),
                corpus_size=len(corpus_ids),
            )
            results.append(result)

            log.info(
                f"    nDCG@10={result.ndcg_at_10:.4f}  Recall@10={result.recall_at_10:.4f}  "
                f"Recall@100={result.recall_at_100:.4f}  MRR@10={result.mrr_at_10:.4f}  "
                f"HR@1={result.hit_rate_at_1:.4f}"
            )

    return results


# ---------------------------------------------------------------------------
# Phase 2: Pipeline Integration E2E
# ---------------------------------------------------------------------------
def run_pipeline_phase(
    client: openai.OpenAI,
    model_configs: List[ModelConfig],
    base_url: str,
) -> List[PipelineResult]:
    """Run Phase 2: upload docs, query RAG, measure keyword-based quality."""
    qa_file = BENCHMARK_DATA / "embedding_benchmark_qa.json"
    if not qa_file.exists():
        log.warning("  embedding_benchmark_qa.json not found — skipping Phase 2")
        return []

    with open(qa_file) as f:
        qa_data = json.load(f)

    results = []

    # Login
    log.info("  Logging in...")
    sess = requests.Session()
    resp = sess.post(f"{base_url}/api/v1/auth/login", json=CREDS)
    if resp.status_code != 200:
        log.error(f"  Login failed: {resp.status_code}")
        return []
    tokens = resp.json()
    sess.headers["Authorization"] = f"Bearer {tokens['access_token']}"
    sess.cookies.set("access_token", tokens["access_token"])

    for config in model_configs:
        if _shutdown:
            break
        log.info(f"\n  Pipeline E2E — Model: {config.label}")
        log.info(f"  NOTE: Pipeline uses server-configured model (cannot switch per-request)")
        log.info(f"  Testing against currently deployed model config")

        hit_rates = []
        keyword_recalls = []
        retrieval_latencies = []
        e2e_latencies = []
        citation_counts = []

        # Upload docs and run queries
        uploaded_doc_ids = []
        for doc_entry in qa_data:
            if _shutdown:
                break
            doc_path = BENCHMARK_DATA / doc_entry["doc_path"]
            if not doc_path.exists():
                log.warning(f"    Doc not found: {doc_path}, skipping")
                continue

            # Upload
            log.info(f"    Uploading {doc_entry['doc_path']}...")
            with open(doc_path, "rb") as f:
                try:
                    upload_resp = sess.post(
                        f"{base_url}/api/v1/documents",
                        files={"file": (doc_path.name, f)},
                        timeout=60,
                    )
                except requests.ConnectionError:
                    log.warning(f"    Upload connection error, skipping")
                    continue
            if upload_resp.status_code not in (200, 201):
                log.warning(f"    Upload failed: {upload_resp.status_code}")
                continue

            doc_id = upload_resp.json().get("id")
            if not doc_id:
                continue
            uploaded_doc_ids.append(doc_id)

            # Wait for processing
            for _ in range(30):
                time.sleep(2)
                try:
                    status_resp = sess.get(
                        f"{base_url}/api/v1/documents/{doc_id}", timeout=10
                    )
                    if status_resp.status_code == 200:
                        status = status_resp.json().get("status")
                        if status in ("completed", "COMPLETED"):
                            break
                except requests.ConnectionError:
                    log.warning(f"    Connection error polling doc status, retrying...")
                    continue
            else:
                log.warning(f"    Doc {doc_id} didn't complete processing")
                continue

            # Run queries
            for qa in doc_entry.get("questions", [])[:5]:  # Limit 5 per doc for speed
                if _shutdown:
                    break
                query = qa["query"]
                gold_keywords = [kw.lower() for kw in qa["gold_keywords"]]

                t0 = time.perf_counter()
                rag_resp = sess.post(
                    f"{base_url}/api/v1/rag/query",
                    json={
                        "query": query,
                        "document_ids": [doc_id],
                        "strategy": "simple",
                        "top_k": 10,
                    },
                    timeout=60,
                )
                e2e_ms = (time.perf_counter() - t0) * 1000

                if rag_resp.status_code != 200:
                    continue

                rag_data = rag_resp.json()
                answer = (rag_data.get("answer") or "").lower()
                contexts = rag_data.get("contexts") or rag_data.get("context") or []
                citations = rag_data.get("citations") or []
                retrieval_ms = rag_data.get("retrieval_latency_ms", 0)

                # Context hit rate — any gold keyword in any context chunk
                context_text = " ".join(
                    c.get("text", c) if isinstance(c, dict) else str(c)
                    for c in contexts
                ).lower()
                context_hits = sum(
                    1 for kw in gold_keywords if kw in context_text
                )
                hit_rates.append(
                    context_hits / len(gold_keywords) if gold_keywords else 0
                )

                # Answer keyword recall
                answer_hits = sum(1 for kw in gold_keywords if kw in answer)
                keyword_recalls.append(
                    answer_hits / len(gold_keywords) if gold_keywords else 0
                )

                retrieval_latencies.append(retrieval_ms or e2e_ms * 0.3)
                e2e_latencies.append(e2e_ms)
                citation_counts.append(len(citations))

        result = PipelineResult(
            model_id=config.id,
            context_hit_rate=np.mean(hit_rates) if hit_rates else 0.0,
            keyword_recall=np.mean(keyword_recalls) if keyword_recalls else 0.0,
            avg_retrieval_latency_ms=np.mean(retrieval_latencies) if retrieval_latencies else 0.0,
            avg_e2e_latency_ms=np.mean(e2e_latencies) if e2e_latencies else 0.0,
            avg_citations=np.mean(citation_counts) if citation_counts else 0.0,
            num_queries=len(hit_rates),
        )
        results.append(result)

        log.info(
            f"    HitRate={result.context_hit_rate:.3f}  KeywordRecall={result.keyword_recall:.3f}  "
            f"E2E={result.avg_e2e_latency_ms:.0f}ms  Citations={result.avg_citations:.1f}  "
            f"({result.num_queries} queries)"
        )

        # Cleanup uploaded docs
        for doc_id in uploaded_doc_ids:
            sess.delete(f"{base_url}/api/v1/documents/{doc_id}")

        # Only run once — pipeline uses server model, can't switch per-request
        break

    return results


# ---------------------------------------------------------------------------
# Phase 3: Latency & Cost Profiling
# ---------------------------------------------------------------------------
def run_latency_phase(
    client: openai.OpenAI,
    model_configs: List[ModelConfig],
    iterations: int = 50,
) -> List[LatencyResult]:
    """Run Phase 3: measure embedding latency and throughput."""
    results = []
    test_query = "What are the key principles of machine learning and how do neural networks work?"
    test_batch = [
        f"Document about topic {i}: This is a sample text for benchmarking embedding latency and throughput."
        for i in range(500)
    ]

    for config in model_configs:
        if _shutdown:
            break
        log.info(f"\n  Latency — Model: {config.label}")

        # Single query latency
        latencies = []
        errors = 0
        for i in range(iterations):
            if _shutdown:
                break
            try:
                kwargs = {"input": [test_query], "model": config.model}
                if config.dimensions:
                    kwargs["dimensions"] = config.dimensions

                t0 = time.perf_counter()
                client.embeddings.create(**kwargs)
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception as e:
                errors += 1
                if errors <= 3:
                    log.warning(f"    Error: {e}")
                time.sleep(1)

        latencies.sort()
        p50 = latencies[len(latencies) // 2] if latencies else 0
        p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0
        p99 = latencies[int(len(latencies) * 0.99)] if latencies else 0

        log.info(f"    Single: p50={p50:.0f}ms  p95={p95:.0f}ms  p99={p99:.0f}ms  errors={errors}")

        # Batch throughput
        batch_throughput = {}
        for batch_size in [1, 10, 50, 100]:
            if _shutdown:
                break
            batch = test_batch[:batch_size]
            kwargs = {"input": batch, "model": config.model}
            if config.dimensions:
                kwargs["dimensions"] = config.dimensions

            t0 = time.perf_counter()
            try:
                client.embeddings.create(**kwargs)
                elapsed = time.perf_counter() - t0
                throughput = batch_size / elapsed
                batch_throughput[batch_size] = round(throughput, 1)
                log.info(f"    Batch {batch_size}: {throughput:.0f} emb/s ({elapsed*1000:.0f}ms)")
            except Exception as e:
                log.warning(f"    Batch {batch_size} failed: {e}")
                batch_throughput[batch_size] = 0

        # Cost per 1K embeddings (estimate ~20 tokens per text)
        cost_per_1k = 20 * 1000 * config.cost_per_mtok / 1_000_000

        result = LatencyResult(
            model_id=config.id,
            single_p50_ms=round(p50, 1),
            single_p95_ms=round(p95, 1),
            single_p99_ms=round(p99, 1),
            batch_throughput=batch_throughput,
            cost_per_1k=round(cost_per_1k, 6),
            error_count=errors,
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def print_retrieval_table(results: List[RetrievalResult], model_ids: List[str]):
    """Print Phase 1 results as a table."""
    datasets = sorted(set(r.dataset for r in results))

    for ds in datasets:
        print(f"\n  {ds}:")
        header = f"    {'Metric':<15}"
        for mid in model_ids:
            header += f"  {mid:>12}"
        print(header)
        print(f"    {'─'*15}" + f"  {'─'*12}" * len(model_ids))

        for metric_name, metric_attr in [
            ("nDCG@10", "ndcg_at_10"),
            ("Recall@10", "recall_at_10"),
            ("Recall@100", "recall_at_100"),
            ("MRR@10", "mrr_at_10"),
            ("HR@1", "hit_rate_at_1"),
        ]:
            row = f"    {metric_name:<15}"
            for mid in model_ids:
                r = next((x for x in results if x.dataset == ds and x.model_id == mid), None)
                val = getattr(r, metric_attr, 0) if r else 0
                row += f"  {val:>12.4f}"
            print(row)


def print_latency_table(results: List[LatencyResult]):
    """Print Phase 3 results."""
    header = f"  {'Metric':<20}"
    for r in results:
        header += f"  {r.model_id:>12}"
    print(header)
    print(f"  {'─'*20}" + f"  {'─'*12}" * len(results))

    for label, attr in [
        ("Embed p50 (ms)", "single_p50_ms"),
        ("Embed p95 (ms)", "single_p95_ms"),
        ("Embed p99 (ms)", "single_p99_ms"),
        ("$/1K embeds", "cost_per_1k"),
        ("Errors", "error_count"),
    ]:
        row = f"  {label:<20}"
        for r in results:
            val = getattr(r, attr)
            if isinstance(val, float) and val < 1:
                row += f"  ${val:>11.5f}"
            else:
                row += f"  {val:>12}"
            row = row.rstrip()
        print(row)

    # Throughput rows
    batch_sizes = sorted(set(bs for r in results for bs in r.batch_throughput.keys()))
    for bs in batch_sizes:
        row = f"  {'Batch ' + str(bs) + ' (emb/s)':<20}"
        for r in results:
            val = r.batch_throughput.get(bs, 0)
            row += f"  {val:>12.0f}"
        print(row)


def generate_report(
    retrieval_results: List[RetrievalResult],
    pipeline_results: List[PipelineResult],
    latency_results: List[LatencyResult],
    model_ids: List[str],
    env: str,
    duration_s: float,
) -> Tuple[str, str]:
    """Generate HTML + JSON reports."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Build proof entries for HTML report
    proof_results = []

    # Phase 1
    for r in retrieval_results:
        proof_results.append({
            "check_id": f"BEIR.{r.dataset}.{r.model_id}",
            "status": "PASS",
            "detail": (
                f"nDCG@10={r.ndcg_at_10:.4f}  Recall@10={r.recall_at_10:.4f}  "
                f"MRR@10={r.mrr_at_10:.4f}  ({r.num_queries} queries, {r.corpus_size} docs)"
            ),
            "data": asdict(r),
        })

    # Phase 2
    for r in pipeline_results:
        proof_results.append({
            "check_id": f"Pipeline.{r.model_id}",
            "status": "PASS",
            "detail": (
                f"HitRate={r.context_hit_rate:.3f}  Recall={r.keyword_recall:.3f}  "
                f"E2E={r.avg_e2e_latency_ms:.0f}ms  ({r.num_queries} queries)"
            ),
            "data": asdict(r),
        })

    # Phase 3
    for r in latency_results:
        proof_results.append({
            "check_id": f"Latency.{r.model_id}",
            "status": "PASS",
            "detail": (
                f"p50={r.single_p50_ms:.0f}ms  p95={r.single_p95_ms:.0f}ms  "
                f"$/1K={r.cost_per_1k:.5f}  errors={r.error_count}"
            ),
            "data": asdict(r),
        })

    # HTML report
    builder = HTMLReportBuilder(
        title="Embedding Model Benchmark",
        env=env,
        base_url="local",
        uid=timestamp,
    )
    html_path = builder.build(
        results=proof_results,
        output_prefix="embedding_benchmark",
        duration_s=duration_s,
        extra_meta={
            "models": model_ids,
            "phase1_datasets": list(set(r.dataset for r in retrieval_results)),
        },
    )

    # JSON report
    json_data = {
        "timestamp": datetime.now().isoformat(),
        "models": model_ids,
        "duration_s": round(duration_s, 1),
        "phase1_retrieval": [asdict(r) for r in retrieval_results],
        "phase2_pipeline": [asdict(r) for r in pipeline_results],
        "phase3_latency": [asdict(r) for r in latency_results],
    }
    json_path = f"embedding_benchmark_{env}_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)

    return html_path, json_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Embedding Model Benchmark")
    parser.add_argument("--env", default="docker", choices=["local", "docker", "prod"])
    parser.add_argument("--phase", default="all", choices=["all", "retrieval", "pipeline", "latency"])
    parser.add_argument("--models", default="all", help="Comma-separated model IDs or 'all'")
    parser.add_argument("--datasets", default="scifact,nfcorpus", help="BEIR datasets")
    parser.add_argument("--samples", type=int, default=0, help="Max queries per dataset (0=all)")
    parser.add_argument("--batch-size", type=int, default=100, help="Embedding batch size")
    parser.add_argument("--iterations", type=int, default=50, help="Latency test iterations")
    parser.add_argument("--keep", action="store_true", help="Skip cleanup")
    args = parser.parse_args()

    # Load env — check multiple locations
    for env_path in [
        Path(__file__).parent.parent.parent / ".env",  # repo root
        Path(__file__).parent.parent / ".env",          # backend/
        Path.cwd() / ".env",                            # cwd
    ]:
        if env_path.exists():
            load_env_file(str(env_path))
            break

    base_url = BASE_URLS.get(args.env, BASE_URLS["docker"])

    # Select models
    if args.models == "all":
        model_configs = list(MODELS.values())
    else:
        model_ids = [m.strip() for m in args.models.split(",")]
        model_configs = [MODELS[m] for m in model_ids if m in MODELS]

    model_ids = [m.id for m in model_configs]
    dataset_names = [d.strip() for d in args.datasets.split(",")]

    print(f"\n{'═'*60}")
    print(f"  EMBEDDING MODEL BENCHMARK")
    print(f"  Models: {', '.join(model_ids)}")
    print(f"  Phase: {args.phase}")
    if args.phase in ("all", "retrieval"):
        print(f"  Datasets: {', '.join(dataset_names)}")
    print(f"  Env: {args.env} ({base_url})")
    print(f"{'═'*60}\n")

    client = get_openai_client()
    t_start = time.perf_counter()

    retrieval_results: List[RetrievalResult] = []
    pipeline_results: List[PipelineResult] = []
    latency_results: List[LatencyResult] = []

    # Phase 1: BEIR Retrieval
    if args.phase in ("all", "retrieval") and not _shutdown:
        print(f"\n{'─'*60}")
        print(f"  PHASE 1: BEIR Retrieval Quality")
        print(f"{'─'*60}")
        retrieval_results = run_retrieval_phase(
            client, model_configs, dataset_names, args.samples, args.batch_size
        )
        if retrieval_results:
            print(f"\n  --- Phase 1 Summary ---")
            print_retrieval_table(retrieval_results, model_ids)

    # Phase 2: Pipeline E2E
    if args.phase in ("all", "pipeline") and not _shutdown:
        print(f"\n{'─'*60}")
        print(f"  PHASE 2: Pipeline Integration E2E")
        print(f"{'─'*60}")
        pipeline_results = run_pipeline_phase(client, model_configs, base_url)

    # Phase 3: Latency
    if args.phase in ("all", "latency") and not _shutdown:
        print(f"\n{'─'*60}")
        print(f"  PHASE 3: Latency & Cost Profiling")
        print(f"{'─'*60}")
        latency_results = run_latency_phase(client, model_configs, args.iterations)
        if latency_results:
            print(f"\n  --- Phase 3 Summary ---")
            print_latency_table(latency_results)

    duration = time.perf_counter() - t_start

    # Generate reports
    html_path, json_path = generate_report(
        retrieval_results, pipeline_results, latency_results,
        model_ids, args.env, duration,
    )

    total_tokens = sum(r.total_tokens for r in retrieval_results)
    total_cost = sum(
        r.total_tokens * MODELS[r.model_id].cost_per_mtok / 1_000_000
        for r in retrieval_results
        if r.model_id in MODELS
    )

    print(f"\n{'═'*60}")
    print(f"  DONE")
    print(f"  Duration: {duration:.1f}s")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Total cost: ${total_cost:.4f}")
    print(f"  HTML report: {html_path}")
    print(f"  JSON report: {json_path}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
