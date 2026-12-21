#!/usr/bin/env python3
"""
Benchmark query router options A-G on Wiki-NFQA (Typed-RAG) dataset.

Wiki-NFQA: 945 real Wikipedia questions with 6 non-factoid types (NAACL 2025 SRW).
Maps NFQ types → Leepi's 4 categories (simple/comparison/complex/vague).

Options:
  A. Rules-only (0MB, regex/keyword)
  B. MiniLM-L6-v2 cosine-sim (87MB)
  C. mpnet+LogReg trained classifier (418MB) — current prod
  D. DeBERTa NLI zero-shot (135MB)
  E. spaCy POS + NER heuristics (13MB) — NEW
  F. Structural regex patterns (0MB) — NEW
  G. spaCy + Structural combined (13MB) — NEW

Usage:
    python3 backend/scripts/benchmark_router_wiki_nfqa.py
    python3 backend/scripts/benchmark_router_wiki_nfqa.py --skip B,D
    python3 backend/scripts/benchmark_router_wiki_nfqa.py --no-open
"""

import argparse
import gc
import json
import os
import re
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

# ---------------------------------------------------------------------------
# NFQ type → Leepi category mapping
# ---------------------------------------------------------------------------
# Wiki-NFQA has 6 non-factoid types from the NF-CATS taxonomy (Bolotova, SIGIR 2022).
# We map them to Leepi's 4 routing categories based on RAG strategy requirements:
#
#   EVIDENCE-BASED → simple    (clarify definitions/characteristics — single retrieval)
#   COMPARISON     → comparison (identify differences/similarities — decompose per entity)
#   EXPERIENCE     → complex   (seek advice/recommendations — needs diverse perspectives)
#   REASON         → complex   (explore causes — causal chain, multi-step reasoning)
#   INSTRUCTION    → complex   (procedural steps — ordered multi-step retrieval)
#   DEBATE         → comparison (multiple perspectives — decompose per viewpoint)

# Full mapping — includes FACTOID (which Wiki-NFQA filters, but Leepi handles as "simple")
NFQ_TO_LEEPI = {
    "FACTOID": "simple",
    "EVIDENCE-BASED": "simple",
    "NOT-A-QUESTION": "vague",
    "COMPARISON": "comparison",
    "EXPERIENCE": "complex",
    "REASON": "complex",
    "INSTRUCTION": "complex",
    "DEBATE": "comparison",
}

# Exemplars for cosine-sim options (reuse from existing benchmark)
EXEMPLARS = {
    "simple": [
        "What is machine learning?",
        "Who is the CEO?",
        "When was the company founded?",
        "Where is the headquarters?",
        "How much revenue did we make?",
        "How many employees are there?",
        "List the key findings",
        "Show me the balance sheet",
        "What was the dividend payout?",
        "Find the executive summary",
        "What does the report say about costs?",
        "Tell me about the methodology",
        "What is the interest rate?",
        "Give me the conclusion",
        "What percentage came from sales?",
    ],
    "comparison": [
        "Compare Q1 and Q2 revenue",
        "What are the differences between plan A and plan B?",
        "Pros and cons of the approach",
        "Which option is better?",
        "Evaluate the strengths and weaknesses",
        "What are the tradeoffs?",
        "Remote work vs in-office",
        "What are the alternatives?",
        "Contrast the old and new policies",
        "Assess the risk profiles of both",
    ],
    "complex": [
        "How did the Industrial Revolution lead to urbanization?",
        "Why did revenue decline?",
        "Explain how the algorithm works",
        "What caused the system failure?",
        "How does inflation impact bond yields?",
        "What factors led to the decision?",
        "What was the impact on revenue?",
        "Explain the relationship between X and Y",
        "What went wrong with the project?",
        "Why is the error rate increasing?",
    ],
    "vague": [
        "it",
        "tell me more",
        "AI",
        "what about that thing",
        "can you help with this",
        "the thing from yesterday",
        "more details please",
        "show me those results again",
        "huh",
        "go on",
    ],
}

NLI_HYPOTHESES = {
    "simple": "This is a simple factual question asking for a specific piece of information like a name, number, date, or location.",
    "comparison": "This query asks to compare, contrast, evaluate, or analyze multiple options, alternatives, or aspects side by side.",
    "complex": "This is a complex analytical question asking about causes, effects, explanations, relationships, or reasoning that requires multi-step thinking.",
    "vague": "This query is vague, ambiguous, or underspecified, using pronouns or lacking clear intent, and needs clarification or context.",
}


# ---------------------------------------------------------------------------
# NF-CATS classifier (same as Wiki-NFQA paper, Lurunchik/nf-cats)
# ---------------------------------------------------------------------------
_nfcats_model = None
_nfcats_tokenizer = None


def _load_nfcats():
    """Load NF-CATS RoBERTa classifier (public, MIT license).

    Uses the custom RobertaNFQAClassification class from the HuggingFace repo
    (auto_map format is non-standard, so we load manually via importlib).
    """
    global _nfcats_model, _nfcats_tokenizer
    if _nfcats_model is not None:
        return
    import importlib.util
    from transformers import AutoTokenizer, AutoConfig
    from huggingface_hub import hf_hub_download

    print("  Loading NF-CATS classifier (Lurunchik/nf-cats)...")
    t0 = time.perf_counter()

    # Download and import the custom model class
    model_py = hf_hub_download("Lurunchik/nf-cats", "nfqa_model.py")
    spec = importlib.util.spec_from_file_location("nfqa_model", model_py)
    nfqa_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nfqa_mod)

    config = AutoConfig.from_pretrained("Lurunchik/nf-cats")
    _nfcats_model = nfqa_mod.RobertaNFQAClassification.from_pretrained(
        "Lurunchik/nf-cats", config=config,
    )
    _nfcats_tokenizer = AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
    _nfcats_model.eval()
    print(f"  NF-CATS loaded ({time.perf_counter() - t0:.1f}s)")


def classify_nfcats(question: str) -> str:
    """Classify a question into NFQ type using NF-CATS."""
    import torch
    inputs = _nfcats_tokenizer(question, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output = _nfcats_model(**inputs)
    idx = int(output.logits.argmax())
    return _nfcats_model.config.id2label[idx].upper()


# ---------------------------------------------------------------------------
# Load dataset: SQuAD + HotpotQA → NF-CATS typing → Leepi mapping
# ---------------------------------------------------------------------------
def load_wiki_nfqa(sample_size: int = 1000) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    """Build a Wiki-NFQA-equivalent benchmark from public datasets.

    Pipeline (same as Wiki-NFQA paper, NAACL 2025 SRW):
      1. Pull questions from SQuAD + HotpotQA (public, same sources as Wiki-NFQA)
      2. Classify ALL with NF-CATS (Lurunchik/nf-cats, RoBERTa)
      3. Stratified sample: equal per NFQ type (natural labels, no Leepi mapping)

    Returns (queries, nfq_type_counts).
    Ground truth labels are raw NF-CATS types (FACTOID, EVIDENCE-BASED, etc.)
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: `datasets` package required. Run: pip install datasets")
        sys.exit(1)

    # --- Step 1: Collect diverse questions from public datasets ---
    print("  Loading SQuAD + HotpotQA (public datasets)...")
    raw_questions: List[str] = []

    # SQuAD 1.1 validation (10,570 questions)
    try:
        squad = load_dataset("rajpurkar/squad", split="validation")
        seen = set()
        for row in squad:
            q = row["question"].strip()
            if q not in seen:
                seen.add(q)
                raw_questions.append(q)
        print(f"    SQuAD: {len(seen)} unique questions")
    except Exception as e:
        print(f"    SQuAD failed: {e}")

    # HotpotQA validation (7,405 questions — mix of bridge + comparison)
    try:
        hotpot = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="validation")
        seen_h = set()
        for row in hotpot:
            q = row["question"].strip()
            if q not in seen_h:
                seen_h.add(q)
                raw_questions.append(q)
        print(f"    HotpotQA: {len(seen_h)} unique questions")
    except Exception as e:
        print(f"    HotpotQA failed: {e}")

    print(f"  Total raw questions: {len(raw_questions)}")

    # --- Step 2: Classify ALL questions with NF-CATS ---
    import random
    random.seed(42)
    random.shuffle(raw_questions)

    _load_nfcats()

    # Bucket by NFQ type
    buckets: Dict[str, List[str]] = {}
    total_classified = 0

    print(f"  Classifying all {len(raw_questions)} questions with NF-CATS...")
    for i, q in enumerate(raw_questions):
        if i > 0 and i % 2000 == 0:
            bucket_summary = {t: len(qs) for t, qs in buckets.items()}
            print(f"    {i}/{len(raw_questions)} classified — {bucket_summary}")
            # Early stop: if all buckets have enough samples
            per_type_target = sample_size // 8 + 1
            if all(len(qs) >= per_type_target for qs in buckets.values()) and len(buckets) >= 6:
                print(f"    Early stop: all buckets have >= {per_type_target} samples")
                break

        nfq_type = classify_nfcats(q)
        total_classified += 1
        if nfq_type not in buckets:
            buckets[nfq_type] = []
        buckets[nfq_type].append(q)

    # --- Step 3: Stratified sample — equal per NFQ type ---
    nfq_counts: Dict[str, int] = {t: len(qs) for t, qs in buckets.items()}
    print(f"\n  NF-CATS full classification ({total_classified} questions):")
    for t, c in sorted(nfq_counts.items(), key=lambda x: -x[1]):
        print(f"    {t:<20s} {c:>6d}")

    # Find min bucket size, cap per-type samples
    active_types = [t for t, qs in buckets.items() if len(qs) > 0]
    per_type = min(sample_size // len(active_types), min(len(qs) for qs in buckets.values()))
    per_type = max(per_type, 1)

    queries = []
    for nfq_type in sorted(active_types):
        sampled = buckets[nfq_type][:per_type]
        for q in sampled:
            queries.append((q, nfq_type))

    random.shuffle(queries)

    print(f"\n  Stratified sample: {per_type} per type × {len(active_types)} types = {len(queries)} total")
    final_counts: Dict[str, int] = {}
    for _, t in queries:
        final_counts[t] = final_counts.get(t, 0) + 1
    for t in sorted(final_counts):
        print(f"    {t:<20s} {final_counts[t]:>5d}")

    return queries, nfq_counts


# ---------------------------------------------------------------------------
# Router option implementations (same as benchmark_router_all_options.py)
# ---------------------------------------------------------------------------

# A: Rules-only
def classify_rules(query: str) -> str:
    from app.business.rag.optimization.query_router import QueryRouter
    from unittest.mock import Mock
    router = QueryRouter(
        llm_provider=Mock(), use_llm_fallback=False,
        model_enabled=False, confidence_threshold=1.0,
    )
    result = router._classify_rule_based(query)
    label = result["complexity"]
    return "simple" if label == "multi_term" else label


# B: MiniLM cosine-sim exemplar
def load_cosine_minilm():
    from sentence_transformers import SentenceTransformer
    print("  Loading all-MiniLM-L6-v2...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    load_time = time.perf_counter() - t0
    label_embeddings = {}
    for label, qs in EXEMPLARS.items():
        label_embeddings[label] = encoder.encode(qs, normalize_embeddings=True)
    size_mb = sum(p.nelement() * p.element_size() for p in encoder[0].auto_model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return encoder, label_embeddings, size_mb, load_time


def classify_cosine(query: str, encoder, label_embeddings: dict) -> str:
    emb = encoder.encode([query], normalize_embeddings=True)
    best_label, best_score = "simple", -1.0
    for label, exemplar_embs in label_embeddings.items():
        score = float(np.max(np.dot(exemplar_embs, emb.T).flatten()))
        if score > best_score:
            best_score, best_label = score, label
    return best_label


# C: mpnet + LogReg (pre-trained)
def load_mpnet_logreg():
    import pickle
    from sentence_transformers import SentenceTransformer
    print("  Loading all-mpnet-base-v2 + LogReg...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer("all-mpnet-base-v2")
    load_time = time.perf_counter() - t0
    model_dir = str(ROOT / "backend" / "models" / "query_router" / "all-mpnet-base-v2_logistic")
    with open(os.path.join(model_dir, "classifier.pkl"), "rb") as f:
        classifier = pickle.load(f)
    size_mb = sum(p.nelement() * p.element_size() for p in encoder[0].auto_model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return encoder, classifier, size_mb, load_time


def classify_mpnet_logreg(query: str, encoder, classifier) -> str:
    ID2LABEL = {0: "simple", 1: "complex", 2: "comparison", 3: "vague", 4: "debate"}
    emb = encoder.encode([query])
    pred = classifier.predict(emb)[0]
    return ID2LABEL.get(pred, "simple")


# D: DeBERTa NLI zero-shot
def load_nli_deberta():
    from transformers import pipeline
    print("  Loading deberta-v3-xsmall-zeroshot...")
    t0 = time.perf_counter()
    classifier = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
        device=-1,
    )
    load_time = time.perf_counter() - t0
    size_mb = sum(p.nelement() * p.element_size() for p in classifier.model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return classifier, size_mb, load_time


def classify_nli_deberta(query: str, classifier) -> str:
    hypotheses = list(NLI_HYPOTHESES.values())
    result = classifier(query, hypotheses, hypothesis_template="{}")
    top_hyp = result["labels"][0]
    for label, hyp in NLI_HYPOTHESES.items():
        if hyp == top_hyp:
            return label
    return "simple"


# E: spaCy POS-based classifier
_spacy_nlp = None


def load_spacy_pos():
    global _spacy_nlp
    import spacy
    print("  Loading en_core_web_sm (POS+NER only)...")
    t0 = time.perf_counter()
    _spacy_nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    load_time = time.perf_counter() - t0
    # Approximate model size from vocab + pipeline
    size_mb = 13.0  # en_core_web_sm is ~13MB on disk
    print(f"  Loaded (~{size_mb:.0f}MB, {load_time:.1f}s)")
    return size_mb, load_time


def classify_spacy_pos(query: str) -> str:
    """Classify using spaCy POS tags + NER entity patterns."""
    query_lower = query.lower()
    words = query_lower.split()

    # Very short → vague
    if len(words) <= 3:
        return "vague"

    doc = _spacy_nlp(query)

    # --- COMPARISON scoring ---
    score = 0
    comparative_tags = {"JJR", "RBR"}  # larger, more
    superlative_tags = {"JJS", "RBS"}  # fastest, best

    has_comparative = any(t.tag_ in comparative_tags for t in doc)
    has_superlative = any(t.tag_ in superlative_tags for t in doc)

    entities = list(doc.ents)
    has_dual_entities = (
        len(entities) >= 2
        and (" and " in query_lower or " or " in query_lower)
    )

    implicit_phrases = [
        "in common", "both", "each", "whereas", "the same",
        "different", "distinction", "on the other hand",
    ]
    has_implicit = any(p in query_lower for p in implicit_phrases)

    if has_comparative:
        score += 2
    if has_superlative:
        score += 1
    if has_dual_entities:
        score += 1
    if has_implicit:
        score += 1

    if score >= 2:
        return "comparison"

    # --- COMPLEX: causal patterns ---
    causal_indicators = [
        "how did", "how was", "how were", "why is", "why did",
        "why does", "why do", "why was", "why were", "why has", "why have",
        "explain how", "explain why", "how does", "how do",
        "what went wrong", "what caused", "what led to",
        "what drove", "drove the", "relationship between",
        "influence", "impact", "cause", "effect",
        "led to", "resulted in", "contribute to", "contributed to",
        "connection",
    ]
    if any(ind in query_lower for ind in causal_indicators):
        return "complex"

    # --- VAGUE: pronouns ---
    vague_words = {"it", "this", "that", "they", "those", "these", "he", "she", "him", "her", "them"}
    if any(w in vague_words for w in words):
        return "vague"

    # --- SIMPLE: factual patterns ---
    simple_patterns = [
        r"^what is ", r"^who is ", r"^when was ", r"^when is ",
        r"^where is ", r"^define ", r"^what are ", r"^who are ",
        r"^how much ", r"^how many ", r"^how fast ",
        r"^how large ", r"^how long ", r"^how often ",
        r"^how old ", r"^how tall ", r"^how far ",
    ]
    if len(words) <= 10:
        if any(re.match(p, query_lower) for p in simple_patterns):
            return "simple"

    return "simple"  # default


# F: Structural regex patterns
def classify_structural(query: str) -> str:
    """Classify using enhanced structural regex patterns (0MB, <1ms)."""
    q = query.lower()
    words = q.split()

    if len(words) <= 3:
        return "vague"

    # --- COMPARISON structural patterns ---
    comparison_patterns = [
        # Comparative adjective/adverb + than/or
        r"\b(more|less|larger|smaller|faster|slower|better|worse|higher|lower|greater|fewer|longer|shorter|bigger|taller|deeper|wider|closer|further|easier|harder|stronger|weaker)\b.{0,30}\b(than|or)\b",
        # Implicit comparison phrases
        r"\b(in common|both|each|either|neither|same as)\b",
        # "which" + alternatives
        r"\bwhich\b.{0,50}\b(or|,)\b",
        # Superlative + set reference
        r"\b(most|least|biggest|smallest|longest|shortest|tallest|fastest|slowest|highest|lowest|best|worst)\b.{0,20}\b(of|among|between)\b",
        # Decision/preference
        r"\b(should|prefer|recommend)\b.{0,30}\b(or)\b",
        # Explicit comparison keywords (same as current rules)
        r"\b(compare|contrast|differ|versus|vs\.?)\b",
        r"\b(pros and cons|advantages and disadvantages|strengths and weaknesses|tradeoffs|trade-offs)\b",
        r"\b(difference between|differences between|similar to|similarities)\b",
    ]
    if any(re.search(p, q) for p in comparison_patterns):
        return "comparison"

    # --- COMPLEX: causal ---
    causal_indicators = [
        "how did", "how was", "how were", "why is", "why did",
        "why does", "why do", "why was", "why were", "why has", "why have",
        "explain how", "explain why", "how does", "how do",
        "what went wrong", "what caused", "what led to",
        "what drove", "relationship between",
        "influence", "impact", "cause", "effect",
        "led to", "resulted in", "contribute to", "contributed to",
        "connection",
    ]
    if any(ind in q for ind in causal_indicators):
        return "complex"

    # --- VAGUE ---
    vague_words = {"it", "this", "that", "they", "those", "these", "he", "she", "him", "her", "them"}
    if any(w in vague_words for w in words):
        return "vague"

    # --- SIMPLE ---
    simple_patterns = [
        r"^what is ", r"^who is ", r"^when was ", r"^when is ",
        r"^where is ", r"^define ", r"^what are ", r"^who are ",
        r"^how much ", r"^how many ", r"^how fast ",
        r"^how large ", r"^how long ", r"^how often ",
    ]
    if len(words) <= 10:
        if any(re.match(p, q) for p in simple_patterns):
            return "simple"

    return "simple"


# G: spaCy + Structural combined (structural regex first, spaCy for rest)
def classify_combined(query: str) -> str:
    """Structural regex first (0ms), then spaCy for queries regex didn't catch."""
    structural = classify_structural(query)
    if structural == "comparison":
        return "comparison"  # regex caught it — skip spaCy
    # For non-comparison structural results, let spaCy re-evaluate everything
    return classify_spacy_pos(query)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
def run_option(name: str, classify_fn, queries: List[Tuple[str, str]]) -> Dict:
    """Run a router option. Record raw prediction distribution per NFQ type.

    No "correct/incorrect" — we just observe what each router predicts
    for each NF-CATS question type. The data speaks for itself.
    """
    total = len(queries)
    latencies = []
    predictions = []  # (query, nfq_type, predicted_leepi)

    # Per NFQ type → prediction distribution
    # e.g. {"FACTOID": {"simple": 60, "complex": 10, "comparison": 2}, ...}
    per_nfq: Dict[str, Dict[str, int]] = {}

    for query, nfq_type in queries:
        t0 = time.perf_counter()
        predicted = classify_fn(query)
        lat_ms = (time.perf_counter() - t0) * 1000
        latencies.append(lat_ms)

        predicted_norm = "simple" if predicted == "multi_term" else predicted
        predictions.append((query, nfq_type, predicted_norm))

        if nfq_type not in per_nfq:
            per_nfq[nfq_type] = {}
        per_nfq[nfq_type][predicted_norm] = per_nfq[nfq_type].get(predicted_norm, 0) + 1

    return {
        "name": name,
        "total": total,
        "avg_latency_ms": float(np.mean(latencies)),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "predictions": predictions,
        "per_nfq_type": per_nfq,  # NFQ type → {leepi_label: count}
    }


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
def generate_html(results: List[Dict], timestamp: str, nfq_dist: Dict[str, int]) -> str:
    def _color(acc: float) -> str:
        if acc >= 0.80: return "#16a34a"
        if acc >= 0.60: return "#d97706"
        return "#dc2626"

    # Summary table (latency only — no accuracy since we're not grading)
    summary_rows = ""
    for r in results:
        summary_rows += (
            f"<tr>"
            f"<td><b>{r['name']}</b></td>"
            f"<td style='font-size:11px;color:#6b7280'>{r.get('size_mb', 0):.0f}MB</td>"
            f"<td>{r['total']}</td>"
            f"<td>{r['avg_latency_ms']:.1f}ms</td>"
            f"<td>{r['p50_latency_ms']:.1f}ms</td>"
            f"<td>{r['p95_latency_ms']:.1f}ms</td>"
            f"<td>{r.get('load_time_s', 0):.1f}s</td>"
            f"</tr>"
        )

    # Per-option confusion matrix: NFQ type → Leepi prediction distribution
    leepi_labels = ["simple", "comparison", "complex", "vague"]
    all_nfq_types = sorted(set(
        t for r in results for t in r.get("per_nfq_type", {})
    ))

    option_sections = ""
    for r in results:
        rows = ""
        for nfq_type in all_nfq_types:
            dist = r.get("per_nfq_type", {}).get(nfq_type, {})
            total_for_type = sum(dist.values())
            if total_for_type == 0:
                continue
            rows += f"<tr><td><b>{nfq_type}</b></td><td>{total_for_type}</td>"
            for lbl in leepi_labels:
                count = dist.get(lbl, 0)
                pct = count / total_for_type if total_for_type else 0
                # Highlight the dominant prediction
                style = ""
                if pct >= 0.5:
                    style = "font-weight:700;color:#16a34a"
                elif pct >= 0.25:
                    style = "color:#d97706"
                rows += f"<td style='{style}'>{count} ({pct:.0%})</td>"
            rows += "</tr>"

        option_sections += f"""
        <h2>{r['name']} — Prediction Distribution</h2>
        <table>
        <thead><tr><th>NFQ Type (input)</th><th>N</th>
        {''.join(f"<th>→ {l}</th>" for l in leepi_labels)}
        </tr></thead>
        <tbody>{rows}</tbody>
        </table>"""

    # Combined heatmap: for each NFQ type, show dominant prediction per option
    heatmap_rows = ""
    for nfq_type in all_nfq_types:
        heatmap_rows += f"<tr><td><b>{nfq_type}</b></td>"
        for r in results:
            dist = r.get("per_nfq_type", {}).get(nfq_type, {})
            total_for_type = sum(dist.values())
            if total_for_type == 0:
                heatmap_rows += "<td>—</td>"
                continue
            # Find dominant
            dominant = max(dist, key=dist.get) if dist else "?"
            pct = dist[dominant] / total_for_type
            color = "#16a34a" if pct >= 0.6 else "#d97706" if pct >= 0.4 else "#dc2626"
            heatmap_rows += f"<td style='color:{color};font-weight:700'>{dominant} ({pct:.0%})</td>"
        heatmap_rows += "</tr>"

    # Full pool distribution
    pool_rows = ""
    for nfq_type, count in sorted(nfq_dist.items(), key=lambda x: -x[1]):
        pool_rows += f"<tr><td>{nfq_type}</td><td>{count}</td></tr>"

    option_headers = "".join(f"<th>{r['name']}</th>" for r in results)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Wiki-NFQA Router Benchmark — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px;max-width:1400px;margin:0 auto}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:9px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
  .winner{{background:#f0fdf4;border:2px solid #16a34a;border-radius:8px;padding:14px 20px;font-size:16px;font-weight:700;color:#166534;margin-bottom:24px}}
  .note{{background:#eff6ff;border:1px solid #93c5fd;border-radius:8px;padding:12px 16px;font-size:13px;color:#1e40af;margin-bottom:24px}}
</style>
</head>
<body>
<h1>Wiki-NFQA Router Benchmark (Typed-RAG)</h1>
<div class="meta">{timestamp} &nbsp;|&nbsp; {results[0]['total']} questions (stratified) &nbsp;|&nbsp; 8 NFQ types from NF-CATS</div>

<div class="note">
  <b>Pipeline:</b> SQuAD + HotpotQA questions typed by NF-CATS (Lurunchik/nf-cats, RoBERTa, SIGIR 2022).
  Stratified: equal samples per NFQ type. <b>No grading</b> — just observing what each router predicts for each question type.
</div>

<h2>Router Options</h2>
<table>
<thead><tr>
  <th>Option</th><th>Size</th><th>Queries</th><th>Avg Lat</th><th>P50 Lat</th><th>P95 Lat</th><th>Load</th>
</tr></thead>
<tbody>{summary_rows}</tbody>
</table>

<h2>Dominant Prediction per NFQ Type (heatmap)</h2>
<p style="font-size:12px;color:#6b7280;margin-bottom:12px">What each router predicts most often for each NF-CATS question type</p>
<table>
<thead><tr><th>NFQ Type</th>{option_headers}</tr></thead>
<tbody>{heatmap_rows}</tbody>
</table>

{option_sections}

<h2>Full Pool Distribution (before stratification)</h2>
<table>
<thead><tr><th>NFQ Type</th><th>Total in Pool</th></tr></thead>
<tbody>{pool_rows}</tbody>
</table>

</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Benchmark router options on Wiki-NFQA")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--skip", type=str, default="",
                        help="Comma-separated options to skip: A,B,C,D,E,F,G")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit to first N samples (0 = all)")
    args = parser.parse_args()

    skip = set(args.skip.upper().split(",")) if args.skip else set()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 65)
    print("Wiki-NFQA Router Benchmark (Typed-RAG)")
    print("=" * 65)

    sample_size = args.limit if args.limit > 0 else 1000
    queries, nfq_dist = load_wiki_nfqa(sample_size=sample_size)
    if not queries:
        print("ERROR: No questions loaded")
        sys.exit(1)

    all_results = []

    # ── A: Rules-only ──
    if "A" not in skip:
        print(f"\n[A] Rules-only (0MB) — {len(queries)} queries...")
        r = run_option("A. Rules-only", classify_rules, queries)
        r["size_mb"] = 0
        r["load_time_s"] = 0
        all_results.append(r)
        print(f"    Avg: {r['avg_latency_ms']:.2f}ms  P95: {r['p95_latency_ms']:.1f}ms")

    # ── B: MiniLM cosine-sim exemplar ──
    if "B" not in skip:
        print(f"\n[B] MiniLM-L6-v2 cosine exemplar — {len(queries)} queries...")
        encoder_b, label_embs_b, size_b, load_b = load_cosine_minilm()
        r = run_option("B. MiniLM cosine-sim",
                       lambda q: classify_cosine(q, encoder_b, label_embs_b), queries)
        r["size_mb"] = size_b
        r["load_time_s"] = load_b
        all_results.append(r)
        print(f"    Avg: {r['avg_latency_ms']:.1f}ms  P95: {r['p95_latency_ms']:.1f}ms")
        del encoder_b
        gc.collect()

    # ── C: mpnet + LogReg (pre-trained) ──
    if "C" not in skip:
        print(f"\n[C] mpnet-base-v2 + LogReg — {len(queries)} queries...")
        encoder_c, clf_c, size_c, load_c = load_mpnet_logreg()
        r = run_option("C. mpnet+LogReg",
                       lambda q: classify_mpnet_logreg(q, encoder_c, clf_c), queries)
        r["size_mb"] = size_c
        r["load_time_s"] = load_c
        all_results.append(r)
        print(f"    Avg: {r['avg_latency_ms']:.1f}ms  P95: {r['p95_latency_ms']:.1f}ms")
        del encoder_c, clf_c
        gc.collect()

    # ── D: DeBERTa NLI zero-shot ──
    if "D" not in skip:
        print(f"\n[D] DeBERTa-v3-xsmall-zeroshot NLI — {len(queries)} queries...")
        try:
            clf_d, size_d, load_d = load_nli_deberta()
            r = run_option("D. DeBERTa NLI",
                           lambda q: classify_nli_deberta(q, clf_d), queries)
            r["size_mb"] = size_d
            r["load_time_s"] = load_d
            all_results.append(r)
            print(f"    Avg: {r['avg_latency_ms']:.1f}ms  P95: {r['p95_latency_ms']:.1f}ms")
            del clf_d
            gc.collect()
        except Exception as e:
            print(f"    SKIPPED: {e}")

    # ── E: spaCy POS ──
    if "E" not in skip:
        print(f"\n[E] spaCy POS (en_core_web_sm) — {len(queries)} queries...")
        try:
            size_e, load_e = load_spacy_pos()
            r = run_option("E. spaCy POS", classify_spacy_pos, queries)
            r["size_mb"] = size_e
            r["load_time_s"] = load_e
            all_results.append(r)
            print(f"    Avg: {r['avg_latency_ms']:.1f}ms  P95: {r['p95_latency_ms']:.1f}ms")
        except Exception as e:
            print(f"    SKIPPED: {e}")

    # ── F: Structural regex ──
    if "F" not in skip:
        print(f"\n[F] Structural regex patterns — {len(queries)} queries...")
        r = run_option("F. Structural regex", classify_structural, queries)
        r["size_mb"] = 0
        r["load_time_s"] = 0
        all_results.append(r)
        print(f"    Avg: {r['avg_latency_ms']:.2f}ms  P95: {r['p95_latency_ms']:.1f}ms")

    # ── G: spaCy + Structural combined ──
    if "G" not in skip:
        if _spacy_nlp is None and "E" in skip:
            # Need spaCy loaded for G
            try:
                load_spacy_pos()
            except Exception as e:
                print(f"    [G] SKIPPED (spaCy unavailable): {e}")
        if _spacy_nlp is not None:
            print(f"\n[G] spaCy + Structural combined — {len(queries)} queries...")
            r = run_option("G. spaCy+Structural", classify_combined, queries)
            r["size_mb"] = 13.0  # same spaCy model
            r["load_time_s"] = 0  # already loaded
            all_results.append(r)
            print(f"    Avg: {r['avg_latency_ms']:.1f}ms  P95: {r['p95_latency_ms']:.1f}ms")

    # ── Final Results ──
    print(f"\n{'=' * 65}")
    print(f"RESULTS — {len(queries)} questions (stratified across NFQ types)")
    print(f"{'=' * 65}")
    print(f"  {'Option':<30s} {'Size':>6s} {'Avg Lat':>8s} {'P95 Lat':>8s}")
    print(f"  {'-'*30} {'-'*6} {'-'*8} {'-'*8}")
    for r in all_results:
        print(f"  {r['name']:<30s} {r['size_mb']:>5.0f}MB {r['avg_latency_ms']:>6.1f}ms {r['p95_latency_ms']:>6.1f}ms")

    # Dominant prediction per NFQ type (heatmap)
    all_nfq_types = sorted(set(
        t for r in all_results for t in r.get("per_nfq_type", {})
    ))
    print(f"\n  Dominant prediction per NFQ type:")
    header = f"  {'NFQ Type':<20s}"
    for r in all_results:
        header += f" {r['name'][:15]:>16s}"
    print(header)
    print(f"  {'-'*20}" + f" {'-'*16}" * len(all_results))
    for nfq_type in all_nfq_types:
        row = f"  {nfq_type:<20s}"
        for r in all_results:
            dist = r.get("per_nfq_type", {}).get(nfq_type, {})
            total_n = sum(dist.values())
            if total_n == 0:
                row += f" {'—':>16s}"
            else:
                dominant = max(dist, key=dist.get)
                pct = dist[dominant] / total_n
                row += f" {dominant:>10s} {pct:>4.0%}"
        print(row)

    # Save JSON
    json_path = str(ROOT / f"wiki_nfqa_router_benchmark_{timestamp}.json")
    save_results = []
    for r in all_results:
        save_r = {k: v for k, v in r.items() if k != "predictions"}
        # Include sample predictions for inspection
        save_r["predictions_sample"] = [
            {"query": q[:80], "nfq_type": t, "predicted": p}
            for q, t, p in r.get("predictions", [])[:30]
        ]
        save_results.append(save_r)
    with open(json_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"\nJSON: {json_path}")

    # Save HTML
    html_path = str(ROOT / f"wiki_nfqa_router_benchmark_{timestamp}.html")
    html = generate_html(all_results, timestamp, nfq_dist)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


if __name__ == "__main__":
    main()
