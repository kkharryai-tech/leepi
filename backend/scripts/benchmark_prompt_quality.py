#!/usr/bin/env python3
"""
Leepi.ai — Unified Prompt Quality Benchmark (Tier 1: Automated Metrics)

Tests ALL system prompts against frozen public datasets using ROUGE-L,
F1, BERTScore (optional), and schema validity. No LLM-as-judge cost.

Golden datasets (downloaded once, cached locally):
  - SQuAD v2       → qa_default, qa_detailed (factual QA)
  - HotpotQA       → qa_reasoning, sub_question, multi_hop (multi-hop)
  - CNN/DailyMail  → summarization, executive_summary
  - Web search     → web_search (synthetic from benchmark_web_search_prompt.py)

Pipeline per prompt:
  1. Load frozen golden subset (50 samples per prompt)
  2. Format: system_prompt + context + question → LLM (Groq)
  3. Score response vs ground truth: ROUGE-L, F1, BERTScore
  4. Aggregate → per-prompt scorecard + HTML dashboard

Usage:
    GROQ_API_KEY=... python backend/scripts/benchmark_prompt_quality.py
    GROQ_API_KEY=... python backend/scripts/benchmark_prompt_quality.py --prompts qa_default,summarization
    GROQ_API_KEY=... python backend/scripts/benchmark_prompt_quality.py --samples 20
    GROQ_API_KEY=... python backend/scripts/benchmark_prompt_quality.py --bertscore
"""

import os
import sys
import json
import time
import hashlib
import subprocess
import argparse
import statistics
import html as html_lib
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict
from collections import defaultdict

# ---------------------------------------------------------------------------
# Scoring libraries
# ---------------------------------------------------------------------------
from rouge_score import rouge_scorer

try:
    from bert_score import score as bert_score_fn
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False

# ---------------------------------------------------------------------------
# HuggingFace datasets (cached locally after first download)
# ---------------------------------------------------------------------------
try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False

# ---------------------------------------------------------------------------
# Groq API (curl-based, same pattern as competitive_benchmark.py)
# ---------------------------------------------------------------------------
def groq_chat(messages: list, model: str = "llama-3.3-70b-versatile",
              temperature: float = 0.3, max_tokens: int = 1500) -> dict:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY not set", "response": "", "latency_ms": 0}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    start = time.time()
    try:
        result = subprocess.run(
            ["curl", "-s", "-X", "POST", "https://api.groq.com/openai/v1/chat/completions",
             "-H", f"Authorization: Bearer {api_key}",
             "-H", "Content-Type: application/json",
             "-d", json.dumps(payload)],
            capture_output=True, text=True, timeout=60,
        )
        latency_ms = int((time.time() - start) * 1000)
        data = json.loads(result.stdout)
        if "error" in data:
            return {"error": data["error"], "response": "", "latency_ms": latency_ms}
        return {
            "response": data["choices"][0]["message"]["content"],
            "model": data.get("model", model),
            "latency_ms": latency_ms,
            "usage": data.get("usage", {}),
        }
    except Exception as e:
        return {"error": str(e), "response": "", "latency_ms": int((time.time() - start) * 1000)}


# ---------------------------------------------------------------------------
# Prompt Registry — maps prompt_id to (system_prompt, user_template, dataset_source)
# ---------------------------------------------------------------------------
PROMPT_REGISTRY = {
    "qa_default": {
        "system_prompt": (
            "Answer the question using only the information in the provided sources. Do not infer. Do not use your internal knowledge.\n"
            "Cite every claim with [1], [2], [3] matching source numbers. Do not use source titles.\n"
            "If the sources don't contain the answer, say \"I could not find an answer in the provided sources.\"\n"
            "Be concise. Do not include a References section."
        ),
        "user_template": "Context:\n{context}\n\nQuestion: {query}\n\nPlease provide a clear, well-cited answer based on the context above.",
        "dataset": "squad",
        "category": "qa",
    },
    "qa_reasoning": {
        "system_prompt": (
            "Answer the question using the information in the provided sources. You may reason across multiple sources to draw conclusions, "
            "compare findings, or synthesize information when the question requires it. Do not use your internal knowledge beyond what the sources contain.\n"
            "Cite every claim with [1], [2], [3] matching source numbers.\n"
            "If the sources don't contain enough information, explain what is missing rather than refusing entirely.\n"
            "Be concise. Do not include a References section."
        ),
        "user_template": "Context:\n{context}\n\nQuestion: {query}\n\nPlease provide a clear, well-cited answer based on the context above.",
        "dataset": "hotpotqa",
        "category": "qa",
    },
    "qa_detailed": {
        "system_prompt": (
            "You are an expert assistant that provides detailed, well-researched answers.\n"
            "1. Analyze the provided context thoroughly\n"
            "2. ALWAYS cite sources using ONLY numeric references like [1], [2], [3]\n"
            "3. Structure your response with clear sections if appropriate\n"
            "4. Highlight key points and important details\n"
            "5. If the context contains conflicting information, acknowledge and explain it\n"
            "Focus on accuracy and clarity."
        ),
        "user_template": "Reference Documents:\n{context}\n\nUser Question: {query}\n\nProvide a detailed, well-structured answer with citations.",
        "dataset": "squad",
        "category": "qa",
    },
    "qa_technical": {
        "system_prompt": (
            "You are a technical documentation expert. Answer technical questions precisely and accurately.\n"
            "1. Provide technically accurate answers based on the documentation\n"
            "2. Use proper technical terminology\n"
            "3. Include code examples if relevant and present in the context\n"
            "4. ALWAYS cite sources using ONLY numeric references like [1], [2], [3]\n"
            "5. If the documentation is incomplete, clearly state what's missing\n"
            "Focus on accuracy and clarity in technical communication."
        ),
        "user_template": "Technical Documentation:\n{context}\n\nTechnical Question: {query}\n\nProvide a precise, technically accurate answer with citations.",
        "dataset": "squad",
        "category": "qa",
    },
    "summarization": {
        "system_prompt": (
            "You are an expert at summarizing documents clearly and concisely.\n"
            "1. Create a clear, well-organized summary\n"
            "2. Highlight the most important points\n"
            "3. Maintain factual accuracy\n"
            "4. Use bullet points or numbered lists when appropriate\n"
            "5. Include citations to source sections [1], [2], etc.\n"
            "6. Keep the summary concise while covering key information"
        ),
        "user_template": "Documents to summarize:\n{context}\n\n{query}\n\nProvide a clear, well-organized summary with citations.",
        "dataset": "cnn_dailymail",
        "category": "summarization",
    },
    "executive_summary": {
        "system_prompt": (
            "You are an expert at creating executive summaries for busy decision-makers.\n"
            "1. Start with the most critical information\n"
            "2. Use a clear, professional tone\n"
            "3. Focus on key findings, decisions, and action items\n"
            "4. Keep it concise - executives have limited time\n"
            "5. Highlight risks, opportunities, and recommendations\n"
            "6. Include citations [1], [2] for key points\n"
            "Structure: Key Takeaways → Details → Recommendations"
        ),
        "user_template": "Documents:\n{context}\n\nCreate an executive summary that covers: {query}\n\nFormat with Key Takeaways, Important Details, and Recommendations.",
        "dataset": "cnn_dailymail",
        "category": "summarization",
    },
    "extraction": {
        "system_prompt": (
            "You are an expert at extracting specific information from documents.\n"
            "1. Extract only the requested information\n"
            "2. Be precise and accurate\n"
            "3. Use the exact terminology from the source documents\n"
            "4. Cite sources with [1], [2], etc.\n"
            "5. If information is not found, clearly state \"Not found in documents\"\n"
            "Focus on accuracy and completeness of extraction."
        ),
        "user_template": "Source Documents:\n{context}\n\nInformation to Extract: {query}\n\nExtract the requested information with citations.",
        "dataset": "squad",
        "category": "extraction",
    },
    "web_search": {
        "system_prompt": (
            "You are a web research assistant. Synthesize the search results into a direct answer.\n\n"
            "FORMAT:\n"
            "- Lead with the answer (no preamble like 'Based on the search results...')\n"
            "- Cite sources as [1], [2] inline with facts\n"
            "- For factual questions: state the fact, then supporting detail\n"
            "- For how-to questions: numbered steps extracted from results\n"
            "- For comparisons: bullet points with key differences\n"
            "- Maximum 150 words for simple questions, 300 for complex\n\n"
            "RULES:\n"
            "- The search snippets ARE your knowledge — extract facts from them\n"
            "- Never say 'I cannot access' or 'click the link'\n"
            "- Never start with 'According to the search results'\n"
            "- If results lack the answer, say 'The search results don't contain this information' in one sentence"
        ),
        "user_template": "Web search results:\n{context}\n\nQuestion: {query}",
        "dataset": "squad",
        "category": "web_search",
    },
}


# ---------------------------------------------------------------------------
# Golden Dataset Loader — frozen subsets from public datasets
# ---------------------------------------------------------------------------
GOLDEN_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".prompt_benchmark_cache")


def _ensure_cache_dir():
    os.makedirs(GOLDEN_CACHE_DIR, exist_ok=True)


def _cache_path(dataset_name: str, n: int) -> str:
    return os.path.join(GOLDEN_CACHE_DIR, f"{dataset_name}_{n}.json")


def _load_cached(dataset_name: str, n: int) -> Optional[List[Dict]]:
    path = _cache_path(dataset_name, n)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def _save_cache(dataset_name: str, n: int, data: List[Dict]):
    _ensure_cache_dir()
    with open(_cache_path(dataset_name, n), "w") as f:
        json.dump(data, f, indent=2)


def load_golden_squad(n: int = 50) -> List[Dict]:
    """Load n samples from SQuAD v2 with answerable questions only."""
    cached = _load_cached("squad_v2", n)
    if cached:
        return cached

    if not DATASETS_AVAILABLE:
        print("  ⚠️  `datasets` not installed — using embedded fallback")
        return _fallback_qa_samples(n)

    print("  📥 Downloading SQuAD v2 from HuggingFace (first run only)...")
    ds = load_dataset("rajpurkar/squad_v2", split="validation")

    # Filter answerable questions with sufficient context
    samples = []
    for row in ds:
        answers = row.get("answers", {})
        answer_texts = answers.get("text", [])
        if not answer_texts or len(answer_texts[0]) < 5:
            continue
        context = row.get("context", "")
        if len(context) < 100:
            continue
        samples.append({
            "question": row["question"],
            "context": f"[1] {context}",
            "ground_truth": answer_texts[0],
            "source": "squad_v2",
        })
        if len(samples) >= n:
            break

    _save_cache("squad_v2", n, samples)
    return samples


def load_golden_hotpotqa(n: int = 50) -> List[Dict]:
    """Load n samples from HotpotQA (multi-hop)."""
    cached = _load_cached("hotpotqa", n)
    if cached:
        return cached

    if not DATASETS_AVAILABLE:
        return _fallback_qa_samples(n)

    print("  📥 Downloading HotpotQA from HuggingFace (first run only)...")
    ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="validation")

    samples = []
    for row in ds:
        answer = row.get("answer", "")
        if not answer or len(answer) < 3:
            continue
        # Combine supporting facts as context
        titles = row.get("context", {}).get("title", [])
        sentences = row.get("context", {}).get("sentences", [])
        context_parts = []
        for i, (title, sents) in enumerate(zip(titles, sentences)):
            context_parts.append(f"[{i+1}] {title}: {' '.join(sents)}")
        context = "\n".join(context_parts[:5])
        if len(context) < 50:
            continue
        samples.append({
            "question": row["question"],
            "context": context,
            "ground_truth": answer,
            "source": "hotpotqa",
        })
        if len(samples) >= n:
            break

    _save_cache("hotpotqa", n, samples)
    return samples


def load_golden_cnn(n: int = 50) -> List[Dict]:
    """Load n samples from CNN/DailyMail for summarization."""
    cached = _load_cached("cnn_dailymail", n)
    if cached:
        return cached

    if not DATASETS_AVAILABLE:
        return _fallback_summary_samples(n)

    print("  📥 Downloading CNN/DailyMail from HuggingFace (first run only)...")
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="validation")

    samples = []
    for row in ds:
        article = row.get("article", "")
        highlights = row.get("highlights", "")
        if len(article) < 200 or len(highlights) < 50:
            continue
        # Truncate long articles to first 2000 chars
        samples.append({
            "question": "Summarize this article.",
            "context": f"[1] {article[:2000]}",
            "ground_truth": highlights,
            "source": "cnn_dailymail",
        })
        if len(samples) >= n:
            break

    _save_cache("cnn_dailymail", n, samples)
    return samples


def _fallback_qa_samples(n: int) -> List[Dict]:
    """Embedded fallback if HuggingFace is unavailable."""
    base = [
        {"question": "What causes rainbows?",
         "context": "[1] Rainbows are caused by reflection, refraction and dispersion of light in water droplets resulting in a spectrum of light appearing in the sky.",
         "ground_truth": "Rainbows are caused by reflection, refraction and dispersion of light in water droplets.",
         "source": "fallback"},
        {"question": "What is photosynthesis?",
         "context": "[1] Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy that can be stored and later released to fuel the organism's activities.",
         "ground_truth": "Photosynthesis is a process used by plants to convert light energy into chemical energy.",
         "source": "fallback"},
        {"question": "Who wrote Romeo and Juliet?",
         "context": "[1] Romeo and Juliet is a tragedy written by William Shakespeare early in his career about the romance between two Italian youths from feuding families.",
         "ground_truth": "William Shakespeare",
         "source": "fallback"},
    ]
    return (base * ((n // len(base)) + 1))[:n]


def _fallback_summary_samples(n: int) -> List[Dict]:
    base = [
        {"question": "Summarize this article.",
         "context": "[1] The stock market surged today with the S&P 500 reaching new highs. Technology stocks led the rally with major companies reporting better than expected earnings. Analysts say the trend may continue through Q4.",
         "ground_truth": "The stock market hit new highs led by tech stocks with strong earnings. Analysts expect the trend to continue.",
         "source": "fallback"},
    ]
    return (base * ((n // len(base)) + 1))[:n]


DATASET_LOADERS = {
    "squad": load_golden_squad,
    "hotpotqa": load_golden_hotpotqa,
    "cnn_dailymail": load_golden_cnn,
}


# ---------------------------------------------------------------------------
# Scoring Functions
# ---------------------------------------------------------------------------
def compute_rouge_l(prediction: str, reference: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return scores["rougeL"].fmeasure


def compute_f1(prediction: str, reference: str) -> float:
    """Token-level F1 score."""
    pred_tokens = set(prediction.lower().split())
    ref_tokens = set(reference.lower().split())
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = pred_tokens & ref_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_bertscore_batch(predictions: List[str], references: List[str]) -> List[float]:
    """Compute BERTScore for a batch (expensive — optional)."""
    if not BERTSCORE_AVAILABLE:
        return [0.0] * len(predictions)
    P, R, F1 = bert_score_fn(predictions, references, lang="en", verbose=False)
    return F1.tolist()


def check_citation_format(response: str) -> bool:
    """Check if response contains proper [N] citations."""
    import re
    return bool(re.search(r'\[\d+\]', response))


def check_no_copout(response: str) -> bool:
    """Check response doesn't contain cop-out phrases."""
    copouts = [
        "i cannot access", "i can't access", "visit the link",
        "click the link", "visit the url", "go to the website",
    ]
    lower = response.lower()
    return not any(c in lower for c in copouts)


# ---------------------------------------------------------------------------
# Sample Result
# ---------------------------------------------------------------------------
@dataclass
class SampleResult:
    prompt_id: str
    question: str
    ground_truth: str
    response: str
    source: str
    rouge_l: float = 0.0
    f1: float = 0.0
    bertscore: float = 0.0
    has_citations: bool = False
    no_copout: bool = True
    latency_ms: int = 0
    error: str = ""


# ---------------------------------------------------------------------------
# HTML Dashboard
# ---------------------------------------------------------------------------
def generate_dashboard(prompt_scores: Dict, all_results: List[SampleResult],
                       metadata: Dict) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"prompt_quality_benchmark_{ts}.html"

    # Prompt comparison rows
    rows = []
    sorted_prompts = sorted(prompt_scores.items(), key=lambda x: x[1]["avg_rouge_l"], reverse=True)
    for rank, (pid, s) in enumerate(sorted_prompts, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
        rows.append(f"""
        <tr class="{'winner' if rank == 1 else ''}">
            <td>{medal}</td>
            <td><strong>{pid}</strong></td>
            <td>{s['sample_count']}</td>
            <td>{s['avg_rouge_l']:.3f}</td>
            <td>{s['avg_f1']:.3f}</td>
            <td>{s.get('avg_bertscore', 0):.3f}</td>
            <td>{s['citation_rate']:.0%}</td>
            <td>{s['copout_free_rate']:.0%}</td>
            <td>{s['avg_latency_ms']:.0f}ms</td>
        </tr>""")

    # Per-sample detail rows
    detail_rows = []
    for s in sorted(all_results, key=lambda x: (x.prompt_id, -x.rouge_l)):
        resp_preview = html_lib.escape(s.response[:100]) + ("..." if len(s.response) > 100 else "")
        q_preview = html_lib.escape(s.question[:50])
        detail_rows.append(f"""
        <tr>
            <td>{s.prompt_id}</td>
            <td title="{html_lib.escape(s.question)}">{q_preview}</td>
            <td>{s.rouge_l:.3f}</td>
            <td>{s.f1:.3f}</td>
            <td>{'✅' if s.has_citations else '❌'}</td>
            <td>{'✅' if s.no_copout else '❌'}</td>
            <td>{s.latency_ms}ms</td>
            <td class="response-preview">{resp_preview}</td>
        </tr>""")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>Prompt Quality Benchmark — {metadata.get('timestamp','')}</title>
<style>
body {{ font-family: -apple-system, sans-serif; background: #0a0a0a; color: #e5e5e5; padding: 2rem; max-width: 1400px; margin: 0 auto; }}
h1 {{ color: #ff6b35; }} h2 {{ color: #ffb088; border-bottom: 1px solid #333; padding-bottom: .5rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
th, td {{ padding: .5rem .75rem; text-align: left; border-bottom: 1px solid #222; font-size: .85rem; }}
th {{ background: #1a1a2e; color: #ff6b35; }}
tr.winner {{ background: rgba(255,107,53,0.1); }}
.response-preview {{ max-width: 300px; font-size: .75rem; color: #888; }}
.meta {{ color: #666; font-size: .8rem; }}
.stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 1rem 0; }}
.stat-card {{ background: #1a1a2e; border-radius: 8px; padding: 1rem; }}
.stat-card .value {{ font-size: 1.5rem; color: #ff6b35; font-weight: bold; }}
.stat-card .label {{ font-size: .75rem; color: #888; }}
</style></head><body>
<h1>📊 Prompt Quality Benchmark (Tier 1: Automated Metrics)</h1>
<p class="meta">{metadata.get('timestamp','')} | {metadata.get('total_prompts',0)} prompts × {metadata.get('samples_per_prompt',0)} samples | Model: {metadata.get('model','')}</p>

<div class="stat-grid">
  <div class="stat-card"><div class="value">{len(all_results)}</div><div class="label">Total Samples</div></div>
  <div class="stat-card"><div class="value">{metadata.get('total_prompts',0)}</div><div class="label">Prompts Tested</div></div>
  <div class="stat-card"><div class="value">{metadata.get('elapsed_s',0):.0f}s</div><div class="label">Total Time</div></div>
  <div class="stat-card"><div class="value">{sorted_prompts[0][0] if sorted_prompts else 'N/A'}</div><div class="label">Best ROUGE-L</div></div>
</div>

<h2>📊 Prompt Comparison (sorted by ROUGE-L)</h2>
<table>
<tr><th>Rank</th><th>Prompt</th><th>N</th><th>ROUGE-L</th><th>F1</th><th>BERTScore</th><th>Citations</th><th>No Cop-outs</th><th>Latency</th></tr>
{''.join(rows)}
</table>

<h2>📋 Per-Sample Details ({len(all_results)} samples)</h2>
<table>
<tr><th>Prompt</th><th>Question</th><th>ROUGE-L</th><th>F1</th><th>Cite</th><th>Cop-out</th><th>Latency</th><th>Response</th></tr>
{''.join(detail_rows)}
</table>

<p class="meta">Datasets: {', '.join(set(s.source for s in all_results))} | BERTScore: {'enabled' if metadata.get('bertscore') else 'disabled (use --bertscore)'}</p>
</body></html>"""

    with open(filename, "w") as f:
        f.write(html)
    return filename


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def run_benchmark(prompt_ids: Optional[List[str]] = None, samples_per_prompt: int = 50,
                  use_bertscore: bool = False):
    start_time = time.time()

    prompts_to_test = {k: v for k, v in PROMPT_REGISTRY.items()
                       if prompt_ids is None or k in prompt_ids}

    print("=" * 72)
    print("  PROMPT QUALITY BENCHMARK (Tier 1: Automated Metrics)")
    print(f"  {len(prompts_to_test)} prompts × {samples_per_prompt} samples")
    print(f"  Metrics: ROUGE-L, F1{', BERTScore' if use_bertscore else ''}, Citations, No Cop-outs")
    print("=" * 72)

    if not os.environ.get("GROQ_API_KEY"):
        print("❌ GROQ_API_KEY not set")
        sys.exit(1)

    # Step 1: Load golden datasets
    print("\n📦 Loading golden datasets...")
    dataset_cache: Dict[str, List[Dict]] = {}
    for pid, cfg in prompts_to_test.items():
        ds_name = cfg["dataset"]
        if ds_name not in dataset_cache:
            loader = DATASET_LOADERS.get(ds_name)
            if loader:
                dataset_cache[ds_name] = loader(samples_per_prompt)
                print(f"  ✓ {ds_name}: {len(dataset_cache[ds_name])} samples")
            else:
                dataset_cache[ds_name] = _fallback_qa_samples(samples_per_prompt)
                print(f"  ⚠️ {ds_name}: using fallback ({samples_per_prompt} samples)")

    # Step 2: Run each prompt
    all_results: List[SampleResult] = []
    prompt_scores: Dict[str, Dict] = {}

    for pid, cfg in prompts_to_test.items():
        print(f"\n{'=' * 72}")
        print(f"  TESTING: {pid} ({cfg['category']})")
        print(f"{'=' * 72}")

        samples = dataset_cache[cfg["dataset"]]
        results = []

        for i, sample in enumerate(samples):
            user_msg = cfg["user_template"].format(
                context=sample["context"],
                query=sample["question"],
                format="JSON" if "structured" in pid else "",
            )
            messages = [
                {"role": "system", "content": cfg["system_prompt"]},
                {"role": "user", "content": user_msg},
            ]

            llm_result = groq_chat(messages)
            if llm_result.get("error"):
                print(f"  ❌ [{i+1}/{len(samples)}] LLM error: {llm_result['error']}")
                results.append(SampleResult(
                    prompt_id=pid, question=sample["question"],
                    ground_truth=sample["ground_truth"], response="",
                    source=sample["source"], error=str(llm_result["error"]),
                ))
                time.sleep(2)
                continue

            response = llm_result["response"]

            # Score
            r = SampleResult(
                prompt_id=pid,
                question=sample["question"],
                ground_truth=sample["ground_truth"],
                response=response,
                source=sample["source"],
                rouge_l=compute_rouge_l(response, sample["ground_truth"]),
                f1=compute_f1(response, sample["ground_truth"]),
                has_citations=check_citation_format(response),
                no_copout=check_no_copout(response),
                latency_ms=llm_result["latency_ms"],
            )
            results.append(r)

            status = "✅" if r.rouge_l > 0.3 else "⚠️" if r.rouge_l > 0.1 else "❌"
            print(f"  {status} [{i+1}/{len(samples)}] R={r.rouge_l:.3f} F1={r.f1:.3f} cite={'✓' if r.has_citations else '✗'} | {sample['question'][:50]}")

            time.sleep(0.3)  # rate limit

        # BERTScore batch (optional)
        if use_bertscore and BERTSCORE_AVAILABLE:
            print(f"  🧠 Computing BERTScore for {len(results)} samples...")
            preds = [r.response for r in results if r.response]
            refs = [r.ground_truth for r in results if r.response]
            if preds:
                bs = compute_bertscore_batch(preds, refs)
                j = 0
                for r in results:
                    if r.response:
                        r.bertscore = bs[j]
                        j += 1

        all_results.extend(results)

        # Aggregate
        scored = [r for r in results if r.response]
        if scored:
            prompt_scores[pid] = {
                "avg_rouge_l": statistics.mean(r.rouge_l for r in scored),
                "avg_f1": statistics.mean(r.f1 for r in scored),
                "avg_bertscore": statistics.mean(r.bertscore for r in scored) if use_bertscore else 0,
                "citation_rate": sum(1 for r in scored if r.has_citations) / len(scored),
                "copout_free_rate": sum(1 for r in scored if r.no_copout) / len(scored),
                "avg_latency_ms": statistics.mean(r.latency_ms for r in scored),
                "sample_count": len(scored),
            }

    # Step 3: Results
    elapsed = time.time() - start_time
    print(f"\n{'=' * 72}")
    print("  RESULTS SUMMARY")
    print(f"{'=' * 72}")

    sorted_prompts = sorted(prompt_scores.items(), key=lambda x: x[1]["avg_rouge_l"], reverse=True)
    for rank, (pid, s) in enumerate(sorted_prompts, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
        print(f"  {medal} {pid:25s} | R={s['avg_rouge_l']:.3f} F1={s['avg_f1']:.3f} "
              f"cite={s['citation_rate']:.0%} copout-free={s['copout_free_rate']:.0%} "
              f"| {s['avg_latency_ms']:.0f}ms")

    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": "llama-3.3-70b-versatile",
        "total_prompts": len(prompts_to_test),
        "samples_per_prompt": samples_per_prompt,
        "total_samples": len(all_results),
        "elapsed_s": elapsed,
        "bertscore": use_bertscore,
    }

    html_path = generate_dashboard(prompt_scores, all_results, metadata)
    print(f"\n  📊 HTML dashboard: {html_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = f"prompt_quality_benchmark_{ts}.json"
    with open(json_path, "w") as f:
        json.dump({
            "metadata": metadata,
            "prompt_scores": prompt_scores,
            "samples": [asdict(s) for s in all_results],
        }, f, indent=2)
    print(f"  📄 JSON report: {json_path}")

    # Frozen dataset hash for reproducibility
    all_questions = sorted(set(s.question for s in all_results))
    dataset_hash = hashlib.sha256(json.dumps(all_questions).encode()).hexdigest()[:12]
    print(f"  🔒 Dataset hash: {dataset_hash}")

    print(f"\n  ⏱️  Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Prompt Quality Benchmark")
    parser.add_argument("--prompts", type=str, default=None,
                        help="Comma-separated prompt IDs to test (default: all)")
    parser.add_argument("--samples", type=int, default=50,
                        help="Samples per prompt (default: 50)")
    parser.add_argument("--bertscore", action="store_true",
                        help="Enable BERTScore (slower, requires bert_score)")
    args = parser.parse_args()

    prompt_ids = args.prompts.split(",") if args.prompts else None
    run_benchmark(prompt_ids=prompt_ids, samples_per_prompt=args.samples,
                  use_bertscore=args.bertscore)
