#!/usr/bin/env python3
"""
Benchmark Groq LLM directly (no RAG) against the golden benchmark questions.
Sends the same 507 questions to llama-3.3-70b-versatile without any context,
then runs RAGAS evaluation to compare raw LLM knowledge vs RAG pipeline.

Usage:
    python3 backend/scripts/benchmark_groq_baseline.py --evaluator groq
    python3 backend/scripts/benchmark_groq_baseline.py --evaluator groq --samples 50
    python3 backend/scripts/benchmark_groq_baseline.py --evaluator groq --resume
"""

import argparse
import json
import logging
import math
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Load .env from project root
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent.parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

_shutdown = False
def _handle_signal(sig, frame):
    global _shutdown
    _shutdown = True
    log.warning("Shutdown requested — saving progress...")
signal.signal(signal.SIGINT, _handle_signal)


def load_golden_qa(golden_file: str, max_samples: Optional[int] = None) -> List[Dict]:
    """Load QA pairs from golden_benchmark_500.json."""
    path = Path(golden_file)
    if not path.exists():
        log.error(f"Golden file not found: {path}")
        sys.exit(1)
    with open(path) as f:
        data = json.load(f)
    questions = data.get("questions", [])
    log.info(f"Loaded {len(questions)} golden QA pairs (v{data.get('version')}, seed={data.get('seed')})")
    if max_samples and max_samples < len(questions):
        questions = questions[:max_samples]
        log.info(f"  Truncated to {len(questions)} samples")
    return questions


def query_groq(question: str, model: str = "llama-3.3-70b-versatile") -> Dict:
    """Send a question directly to Groq LLM (no context/RAG)."""
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    system_prompt = (
        "You are a knowledgeable assistant. Answer the question directly and concisely. "
        "If you don't know the answer, say 'I don't know' — do not make up information."
    )

    start = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            max_tokens=500,
            temperature=0.1,
        )
        elapsed_ms = (time.time() - start) * 1000
        answer = resp.choices[0].message.content.strip()
        tokens_in = resp.usage.prompt_tokens if resp.usage else 0
        tokens_out = resp.usage.completion_tokens if resp.usage else 0
        return {
            "answer": answer,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_input": tokens_in,
            "tokens_output": tokens_out,
            "model": model,
            "error": None,
        }
    except Exception as e:
        elapsed_ms = (time.time() - start) * 1000
        return {
            "answer": None,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_input": 0,
            "tokens_output": 0,
            "model": model,
            "error": str(e),
        }


def is_refusal(answer: str) -> bool:
    """Check if the answer is a refusal/don't-know response."""
    if not answer:
        return True
    lower = answer.lower()
    refusal_phrases = [
        "i don't know", "i do not know", "i'm not sure", "i am not sure",
        "insufficient information", "cannot determine", "not enough information",
        "i cannot answer", "i can't answer", "no information available",
        "unable to determine", "beyond my knowledge",
    ]
    return any(p in lower for p in refusal_phrases)


def run_ragas_evaluation(samples: List[Dict], evaluator: str = "groq") -> Dict:
    """Run RAGAS evaluation on the collected samples."""
    try:
        from ragas import evaluate
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            FactualCorrectness,
        )
        from ragas import EvaluationDataset, SingleTurnSample
    except ImportError:
        log.error("ragas not installed — pip install ragas")
        return {}

    # Build evaluation dataset
    eval_samples = []
    for s in samples:
        if not s.get("answer") or s.get("error"):
            continue
        eval_samples.append(SingleTurnSample(
            user_input=s["question"],
            response=s["answer"],
            reference=s["ground_truth"],
            # No retrieved_contexts for raw LLM — empty list
            retrieved_contexts=[],
        ))

    if not eval_samples:
        log.warning("No valid samples for RAGAS evaluation")
        return {}

    dataset = EvaluationDataset(samples=eval_samples)
    log.info(f"Running RAGAS evaluation on {len(eval_samples)} samples...")

    # Build evaluator LLM
    if evaluator == "groq":
        from langchain_groq import ChatGroq
        eval_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=os.getenv("GROQ_API_KEY"),
            request_timeout=60, max_retries=3,
        )
    else:
        from langchain_openai import ChatOpenAI
        eval_llm = ChatOpenAI(
            model="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY"),
            request_timeout=60, max_retries=3,
        )

    # Only use metrics that make sense for no-context scenario:
    # - Faithfulness: N/A (no context to be faithful to)
    # - Context Precision: N/A (no contexts)
    # - Context Recall: N/A (no contexts)
    # - Factual Correctness: YES — compares answer to ground truth
    metrics = [FactualCorrectness()]

    try:
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=eval_llm,
            batch_size=5,
            show_progress=True,
        )
        # EvaluationResult → pandas DataFrame → aggregate
        df = result.to_pandas()
        scores = {}
        per_sample_scores = []
        for metric in metrics:
            name = metric.name
            if name in df.columns:
                vals = df[name].dropna().tolist()
                if vals:
                    scores[name] = round(sum(vals) / len(vals), 4)
        # Attach per-sample factual correctness back to samples
        if "factual_correctness(mode=f1)" in df.columns:
            fc_col = "factual_correctness(mode=f1)"
        elif "factual_correctness" in df.columns:
            fc_col = "factual_correctness"
        else:
            fc_col = None
        if fc_col and len(df) == len(samples):
            for idx, s in enumerate(samples):
                val = df.iloc[idx][fc_col]
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    s["factual_correctness"] = round(float(val), 4)
        return scores
    except Exception as e:
        log.error(f"RAGAS evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return {}


def compute_bertscore(samples: List[Dict]) -> Dict:
    """Compute BERTScore comparing answers to ground truth."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        log.warning("bert-score not installed — skipping")
        return {}

    valid = [(s["answer"], s["ground_truth"]) for s in samples if s.get("answer") and not s.get("error")]
    if not valid:
        return {}

    predictions, references = zip(*valid)
    log.info(f"Computing BERTScore on {len(predictions)} samples...")
    P, R, F1 = bert_score_fn(
        list(predictions), list(references),
        model_type="microsoft/deberta-xlarge-mnli",
        verbose=False,
    )
    p_vals = P.tolist()
    r_vals = R.tolist()
    f1_vals = F1.tolist()

    # Attach per-sample scores
    idx = 0
    for s in samples:
        if s.get("answer") and not s.get("error"):
            s["bertscore_p"] = round(p_vals[idx], 4)
            s["bertscore_r"] = round(r_vals[idx], 4)
            s["bertscore_f1"] = round(f1_vals[idx], 4)
            idx += 1

    return {
        "precision": round(sum(p_vals) / len(p_vals), 4),
        "recall": round(sum(r_vals) / len(r_vals), 4),
        "f1": round(sum(f1_vals) / len(f1_vals), 4),
    }


def generate_dashboard(samples: List[Dict], ragas_scores: Dict, bertscore: Dict, elapsed_s: float) -> str:
    """Generate dark-themed dashboard HTML report."""
    ok = [s for s in samples if s.get("answer") and not s.get("error")]
    refusals = len([s for s in ok if s.get("is_refusal")])

    js_data = json.dumps({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "total": len(ok),
        "total_qa": len(samples),
        "elapsed_s": round(elapsed_s, 1),
        "refusals": refusals,
        "ragas": ragas_scores,
        "bertscore": bertscore,
        "samples": [{
            "question": (s.get("question", "")[:120] + "...") if len(s.get("question", "")) > 120 else s.get("question", ""),
            "source": s.get("dataset", "unknown"),
            "question_type": s.get("question_type"),
            "is_refusal": s.get("is_refusal", False),
            "latency_ms": s.get("latency_ms"),
            "bertscore_f1": s.get("bertscore_f1"),
            "is_answerable": s.get("is_answerable", True),
        } for s in ok],
    }, default=str, separators=(",", ":"))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"groq_baseline_dashboard_{ts}.html"

    html = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Groq Baseline Benchmark (No RAG)</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
:root {{ --bg:#0f172a; --card:#1e293b; --card2:#283548; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#3b82f6; --accent2:#8b5cf6; --success:#10b981; --danger:#ef4444; --warn:#f59e0b; }}
*{{ box-sizing:border-box; margin:0; padding:0; }}
body{{ background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:14px; }}
.header{{ background:var(--card); border-bottom:1px solid var(--border); padding:16px 24px; }}
.header h1{{ font-size:20px; font-weight:600; }}
.header p{{ color:var(--muted); font-size:12px; margin-top:4px; }}
.content{{ padding:24px; max-width:1200px; margin:0 auto; }}
.card{{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:20px; margin-bottom:16px; }}
.card h2{{ font-size:16px; font-weight:600; margin-bottom:12px; }}
.grid{{ display:grid; gap:16px; }}
.grid-2{{ grid-template-columns:1fr 1fr; }}
.grid-3{{ grid-template-columns:1fr 1fr 1fr; }}
.grid-4{{ grid-template-columns:1fr 1fr 1fr 1fr; }}
.stat{{ text-align:center; padding:12px; }}
.stat .val{{ font-size:28px; font-weight:700; }}
.stat .lbl{{ font-size:11px; color:var(--muted); margin-top:2px; }}
table{{ width:100%; border-collapse:collapse; font-size:13px; }}
th{{ text-align:left; padding:8px 10px; border-bottom:2px solid var(--border); color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; }}
td{{ padding:8px 10px; border-bottom:1px solid var(--border); }}
tr:hover{{ background:var(--card2); }}
.chart-container{{ position:relative; height:320px; }}
.chart-container-lg{{ position:relative; height:420px; }}
.disclaimer{{ background:#1c1917; border:1px solid #78350f; border-radius:6px; padding:10px 14px; margin-bottom:16px; font-size:12px; color:#fbbf24; }}
</style></head><body>
<div class="header">
  <h1>Groq LLM Baseline Benchmark (No RAG)</h1>
  <p>llama-3.3-70b-versatile — direct Q&A without retrieval or context</p>
</div>
<div class="content">
<div class="disclaimer">This benchmark sends questions directly to the LLM with <strong>no retrieved context</strong>. Compare against RAG benchmark to measure retrieval value-add. Faithfulness/Context metrics are N/A — only Factual Correctness and BERTScore apply.</div>
<div id="dashboard"></div>
</div>
<script>
const D = {js_data};
Chart.defaults.color='#94a3b8'; Chart.defaults.borderColor='#334155';
const COLORS=['#3b82f6','#8b5cf6','#ec4899','#f97316','#14b8a6','#84cc16','#f43f5e','#6b7280','#a855f7'];

function avg(arr,f){{ const v=arr.map(r=>r[f]).filter(v=>v!=null&&!isNaN(v)); return v.length?v.reduce((a,b)=>a+b,0)/v.length:null; }}
function pct(v){{ return v!=null?(v*100).toFixed(1)+'%':'N/A'; }}
function fmt(v,d=3){{ return v!=null?v.toFixed(d):'N/A'; }}
function fmtMs(v){{ return v!=null?Math.round(v)+'ms':'N/A'; }}
function groupBy(arr,f){{ const m={{}}; arr.forEach(r=>{{ const k=r[f]||'unknown'; (m[k]=m[k]||[]).push(r); }}); return m; }}

let h='';

// Headline stats
h+='<div class="card"><h2>Headline Scores</h2><div class="grid grid-4">';
const fc=D.ragas['factual_correctness(mode=f1)']||D.ragas.factual_correctness;
h+=`<div class="stat"><div class="val" style="color:var(--accent)">${{pct(fc)}}</div><div class="lbl">Factual Correctness (RAGAS)</div></div>`;
h+=`<div class="stat"><div class="val" style="color:var(--success)">${{D.bertscore.f1?fmt(D.bertscore.f1):'N/A'}}</div><div class="lbl">BERTScore F1</div></div>`;
h+=`<div class="stat"><div class="val">${{D.refusals}}</div><div class="lbl">Refusals (${{(D.refusals/D.total*100).toFixed(1)}}%)</div></div>`;
h+=`<div class="stat"><div class="val">${{fmtMs(avg(D.samples,'latency_ms'))}}</div><div class="lbl">Avg Latency</div></div>`;
h+='</div></div>';

// BERTScore detail
if(D.bertscore && D.bertscore.f1){{
  h+='<div class="card"><h2>BERTScore</h2><div class="grid grid-3">';
  h+=`<div class="stat"><div class="val">${{fmt(D.bertscore.precision)}}</div><div class="lbl">Precision</div></div>`;
  h+=`<div class="stat"><div class="val">${{fmt(D.bertscore.recall)}}</div><div class="lbl">Recall</div></div>`;
  h+=`<div class="stat"><div class="val">${{fmt(D.bertscore.f1)}}</div><div class="lbl">F1</div></div>`;
  h+='</div></div>';
}}

// By dataset/source
const bySrc=groupBy(D.samples,'source');
const sources=Object.keys(bySrc).sort();
h+='<div class="card"><h2>By Dataset</h2><div class="chart-container-lg"><canvas id="chartSrc"></canvas></div>';
h+='<table style="margin-top:16px"><thead><tr><th>Dataset</th><th>N</th><th>Refusal%</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
sources.forEach(s=>{{
  const rows=bySrc[s]; const refs=rows.filter(r=>r.is_refusal).length;
  h+=`<tr><td><strong>${{s}}</strong></td><td>${{rows.length}}</td><td>${{(refs/rows.length*100).toFixed(1)}}%</td><td>${{fmt(avg(rows,'bertscore_f1'))}}</td><td>${{fmtMs(avg(rows,'latency_ms'))}}</td></tr>`;
}});
h+='</tbody></table></div>';

// By question type
const byType=groupBy(D.samples,'question_type');
const types=Object.keys(byType).filter(t=>t!=='null'&&t!=='unknown').sort();
if(types.length>1){{
  h+='<div class="card"><h2>By Question Type</h2><div class="chart-container-lg"><canvas id="chartType"></canvas></div>';
  h+='<table style="margin-top:16px"><thead><tr><th>Type</th><th>N</th><th>Refusal%</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
  types.forEach(t=>{{
    const rows=byType[t]; const refs=rows.filter(r=>r.is_refusal).length;
    h+=`<tr><td><strong>${{t}}</strong></td><td>${{rows.length}}</td><td>${{(refs/rows.length*100).toFixed(1)}}%</td><td>${{fmt(avg(rows,'bertscore_f1'))}}</td><td>${{fmtMs(avg(rows,'latency_ms'))}}</td></tr>`;
  }});
  h+='</tbody></table></div>';
}}

// Refusal analysis: answerable vs unanswerable
const unans=D.samples.filter(r=>!r.is_answerable);
const ans=D.samples.filter(r=>r.is_answerable);
const unansRefused=unans.filter(r=>r.is_refusal).length;
const ansRefused=ans.filter(r=>r.is_refusal).length;
h+='<div class="card"><h2>Refusal Correctness</h2><div class="grid grid-3">';
h+=`<div class="stat"><div class="val" style="color:var(--success)">${{unansRefused}}/${{unans.length}}</div><div class="lbl">Unanswerable Correctly Refused (${{unans.length?(unansRefused/unans.length*100).toFixed(1):0}}%)</div></div>`;
h+=`<div class="stat"><div class="val" style="color:var(--danger)">${{ansRefused}}/${{ans.length}}</div><div class="lbl">Answerable Incorrectly Refused (${{ans.length?(ansRefused/ans.length*100).toFixed(1):0}}%)</div></div>`;
h+=`<div class="stat"><div class="val">${{D.total}}</div><div class="lbl">Total Queries</div></div>`;
h+='</div></div>';

// BERTScore histogram
const bsVals=D.samples.map(r=>r.bertscore_f1).filter(v=>v!=null).sort((a,b)=>a-b);
if(bsVals.length){{
  h+=`<div class="card"><h2>BERTScore F1 Distribution</h2><div class="chart-container"><canvas id="chartBert"></canvas></div></div>`;
}}

document.getElementById('dashboard').innerHTML=h;

// Charts
if(document.getElementById('chartSrc')){{
  new Chart(document.getElementById('chartSrc'),{{
    type:'bar',data:{{ labels:sources, datasets:[{{ label:'BERTScore F1',data:sources.map(s=>avg(bySrc[s],'bertscore_f1')),backgroundColor:'#3b82f699',borderColor:'#3b82f6',borderWidth:1 }}] }},
    options:{{ responsive:true,maintainAspectRatio:false,scales:{{ y:{{beginAtZero:true,max:1}} }} }}
  }});
}}
if(types.length>1 && document.getElementById('chartType')){{
  new Chart(document.getElementById('chartType'),{{
    type:'bar',data:{{ labels:types, datasets:[{{ label:'BERTScore F1',data:types.map(t=>avg(byType[t],'bertscore_f1')),backgroundColor:'#8b5cf699',borderColor:'#8b5cf6',borderWidth:1 }}] }},
    options:{{ responsive:true,maintainAspectRatio:false,scales:{{ y:{{beginAtZero:true,max:1}} }} }}
  }});
}}
if(bsVals.length && document.getElementById('chartBert')){{
  const bins=Array.from({{length:20}},(_,i)=>i*0.05);
  const bc=bins.map(b=>bsVals.filter(v=>v>=b&&v<b+0.05).length);
  new Chart(document.getElementById('chartBert'),{{
    type:'bar',data:{{ labels:bins.map(b=>b.toFixed(2)),datasets:[{{ label:'Count',data:bc,backgroundColor:'#3b82f699',borderColor:'#3b82f6',borderWidth:1 }}] }},
    options:{{ responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true}}}} }}
  }});
}}
</script></body></html>'''

    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def main():
    parser = argparse.ArgumentParser(description="Groq LLM Baseline Benchmark (No RAG)")
    parser.add_argument("--golden-file", default="backend/scripts/golden_benchmark_500.json")
    parser.add_argument("--samples", type=int, default=None, help="Limit to N samples")
    parser.add_argument("--evaluator", choices=["groq", "openai"], default="groq")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--model", default="llama-3.3-70b-versatile")
    parser.add_argument("--no-bertscore", action="store_true")
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        log.error("GROQ_API_KEY not set")
        sys.exit(1)

    questions = load_golden_qa(args.golden_file, args.samples)
    checkpoint_path = "groq_baseline_checkpoint.json"

    # Resume from checkpoint
    results = []
    completed_ids = set()
    if args.resume and os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            results = json.load(f)
        completed_ids = {r["id"] for r in results}
        log.info(f"Resumed from checkpoint: {len(results)} completed")

    start_time = time.time()

    print(f"\n{'='*70}")
    print(f"  GROQ BASELINE BENCHMARK (No RAG)")
    print(f"  Model: {args.model}")
    print(f"  Questions: {len(questions)}")
    print(f"  Already completed: {len(completed_ids)}")
    print(f"{'='*70}\n")

    for i, q in enumerate(questions):
        if _shutdown:
            break
        if q["id"] in completed_ids:
            continue

        resp = query_groq(q["question"], model=args.model)

        result = {
            "id": q["id"],
            "question": q["question"],
            "ground_truth": q["ground_truth"],
            "dataset": q.get("dataset", "unknown"),
            "question_type": q.get("question_type"),
            "is_answerable": q.get("is_answerable", True),
            "answer": resp["answer"],
            "latency_ms": resp["latency_ms"],
            "tokens_input": resp["tokens_input"],
            "tokens_output": resp["tokens_output"],
            "model": resp["model"],
            "error": resp["error"],
            "is_refusal": is_refusal(resp["answer"]) if resp["answer"] else True,
        }
        results.append(result)
        completed_ids.add(q["id"])

        # Progress
        done = len(results)
        if done % 50 == 0 or done == len(questions):
            ok = len([r for r in results if r["answer"] and not r["error"]])
            refs = len([r for r in results if r.get("is_refusal")])
            avg_lat = sum(r["latency_ms"] for r in results if r["answer"]) / max(ok, 1)
            log.info(f"  {done}/{len(questions)} — {ok} OK, {refs} refusals, avg {avg_lat:.0f}ms")

        # Checkpoint every 100
        if done % 100 == 0:
            with open(checkpoint_path, "w") as f:
                json.dump(results, f, default=str)

        # Rate limit: Groq has 30 RPM on free tier
        time.sleep(0.5)

    # Final checkpoint
    with open(checkpoint_path, "w") as f:
        json.dump(results, f, default=str)

    elapsed = time.time() - start_time
    ok_results = [r for r in results if r["answer"] and not r["error"]]
    log.info(f"\nQueries complete: {len(ok_results)}/{len(questions)} OK in {elapsed:.0f}s")

    # BERTScore
    bertscore = {}
    if not args.no_bertscore and ok_results:
        bertscore = compute_bertscore(ok_results)
        if bertscore:
            log.info(f"BERTScore: P={bertscore['precision']:.3f} R={bertscore['recall']:.3f} F1={bertscore['f1']:.3f}")

    # RAGAS evaluation (factual correctness only)
    ragas_scores = {}
    if ok_results:
        ragas_scores = run_ragas_evaluation(ok_results, evaluator=args.evaluator)
        if ragas_scores:
            for k, v in ragas_scores.items():
                log.info(f"RAGAS {k}: {v:.4f}")

    # Save JSON report
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = f"groq_baseline_{ts}.json"
    with open(json_path, "w") as f:
        json.dump({
            "model": args.model,
            "date": datetime.now().isoformat(),
            "total_questions": len(questions),
            "total_ok": len(ok_results),
            "elapsed_s": round(elapsed, 1),
            "ragas_scores": ragas_scores,
            "bertscore": bertscore,
            "refusals": len([r for r in ok_results if r.get("is_refusal")]),
            "refusal_rate": round(len([r for r in ok_results if r.get("is_refusal")]) / max(len(ok_results), 1) * 100, 1),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in ok_results) / max(len(ok_results), 1), 0),
            "results": results,
        }, f, indent=2, default=str)
    log.info(f"JSON report: {json_path}")

    # Dashboard HTML
    dash_path = generate_dashboard(ok_results, ragas_scores, bertscore, elapsed)
    log.info(f"Dashboard: {dash_path}")

    # Print comparison table
    print(f"\n{'='*70}")
    print(f"  GROQ BASELINE vs RAG COMPARISON")
    print(f"{'='*70}")
    print(f"  {'Metric':<30s} {'Groq Raw':>15s} {'RAG (Docker)':>15s}")
    print(f"  {'-'*60}")

    # Load RAG results for comparison
    rag_json = "ragas_benchmark_docker_20260327_015039.json"
    rag_data = {}
    if os.path.exists(rag_json):
        with open(rag_json) as f:
            rag_data = json.load(f)

    rag_ragas = rag_data.get("ragas_scores", {})
    rag_bert = rag_data.get("bertscore", {})

    fc_key = next((k for k in ragas_scores if "factual" in k), None)
    rag_fc_key = next((k for k in rag_ragas if "factual" in k), None)

    comparisons = [
        ("Factual Correctness", ragas_scores.get(fc_key) if fc_key else None, rag_ragas.get(rag_fc_key) if rag_fc_key else None),
        ("BERTScore F1", bertscore.get("f1"), rag_bert.get("f1")),
        ("BERTScore Precision", bertscore.get("precision"), rag_bert.get("precision")),
        ("BERTScore Recall", bertscore.get("recall"), rag_bert.get("recall")),
        ("Faithfulness", "N/A (no ctx)", rag_ragas.get("faithfulness")),
        ("Context Recall", "N/A (no ctx)", rag_ragas.get("context_recall")),
        ("Refusal Rate", f"{len([r for r in ok_results if r.get('is_refusal')])/max(len(ok_results),1)*100:.1f}%", "10.3%"),
        ("Avg Latency", f"{sum(r['latency_ms'] for r in ok_results)/max(len(ok_results),1):.0f}ms", "8174ms"),
    ]

    for label, groq_val, rag_val in comparisons:
        gv = f"{groq_val*100:.1f}%" if isinstance(groq_val, float) else str(groq_val or "N/A")
        rv = f"{rag_val*100:.1f}%" if isinstance(rag_val, float) else str(rag_val or "N/A")
        print(f"  {label:<30s} {gv:>15s} {rv:>15s}")

    print(f"\n  Open dashboard: {dash_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
