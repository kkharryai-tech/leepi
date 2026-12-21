#!/usr/bin/env python3
"""Generate a self-contained HTML dashboard for RAG benchmark analysis."""

import csv
import json
import math
import os
from pathlib import Path

# ── Run definitions ──────────────────────────────────────────────────────────

RUNS = [
    # Group A: Golden Benchmark
    {
        "id": "docker_20260327",
        "csv": "ragas_per_sample_docker_20260327_015039.csv",
        "json": "ragas_benchmark_docker_20260327_015039.json",
        "group": "A",
        "label": "Golden 507Q",
        "env": "docker",
        "date": "2026-03-27",
    },
    # Group B: MultiHop Trend
    {
        "id": "docker_20260326",
        "csv": "ragas_per_sample_docker_20260326_144540.csv",
        "json": "ragas_benchmark_docker_20260326_144540.json",
        "group": "B",
        "label": "MultiHop Mar26",
        "env": "docker",
        "date": "2026-03-26",
    },
    {
        "id": "docker_20260325b",
        "csv": "ragas_per_sample_docker_20260325_204220.csv",
        "json": "ragas_benchmark_docker_20260325_204220.json",
        "group": "B",
        "label": "MultiHop Mar25b",
        "env": "docker",
        "date": "2026-03-25",
    },
    {
        "id": "docker_20260325a",
        "csv": "ragas_per_sample_docker_20260325_193831.csv",
        "json": "ragas_benchmark_docker_20260325_193831.json",
        "group": "B",
        "label": "MultiHop Mar25a",
        "env": "docker",
        "date": "2026-03-25",
    },
    {
        "id": "prod_20260315",
        "csv": "ragas_per_sample_prod_20260315_212151.csv",
        "json": "ragas_benchmark_prod_20260315_212151.json",
        "group": "B",
        "label": "MultiHop Prod",
        "env": "prod",
        "date": "2026-03-15",
    },
    # Group C: Prod SQuAD+Custom
    {
        "id": "prod_20260310",
        "csv": "reports/benchmarks/ragas_per_sample_prod_20260310_193612.csv",
        "json": "reports/benchmarks/ragas_benchmark_prod_20260310_193612.json",
        "group": "C",
        "label": "Prod SQuAD Mar10",
        "env": "prod",
        "date": "2026-03-10",
    },
    {
        "id": "prod_20260309",
        "csv": "reports/benchmarks/ragas_per_sample_prod_20260309_181842.csv",
        "json": "reports/benchmarks/ragas_benchmark_prod_20260309_181842.json",
        "group": "C",
        "label": "Prod SQuAD Mar9",
        "env": "prod",
        "date": "2026-03-09",
    },
]

TEXT_COLS_TO_DROP = {"retrieved_contexts", "response", "reference"}
TRUNCATE_COLS = {"user_input": 120}

NUMERIC_FIELDS = {
    "faithfulness", "llm_context_precision_with_reference", "context_recall",
    "factual_correctness", "routing_confidence", "chunks_after_filter",
    "retrieval_min_score", "retrieval_max_score", "retrieval_avg_score",
    "context_tokens", "tokens_input", "tokens_output",
    "latency_retrieval_ms", "latency_synthesis_ms", "latency_guard_ms",
    "latency_spell_ms", "latency_rewrite_ms", "latency_route_ms",
    "latency_cache_ms", "latency_optimization_ms", "latency_strategy_ms",
    "latency_guardrail_ms", "latency_citation_ms", "latency_total_ms",
    "context_chunks_count", "query_variants_count",
    "mrr", "ndcg", "hit_rate_at_1", "hit_rate_at_3", "hit_rate_at_5",
    "hit_rate_at_10", "recall_at_1", "recall_at_3", "recall_at_5",
    "recall_at_10", "bertscore_p", "bertscore_r", "bertscore_f1",
    "evidence_mrr", "evidence_hit_at_1", "evidence_hit_at_3",
    "evidence_hit_at_5", "evidence_hit_at_10", "evidence_recall_at_3",
    "evidence_recall_at_5", "evidence_recall_at_10",
}

BOOL_FIELDS = {
    "spell_corrected", "retrieval_is_fallback", "context_truncated",
    "retrieval_reranked", "guardrail_passed", "is_refusal",
}


def parse_value(key, val):
    if val == "" or val is None:
        return None
    k = key.replace("factual_correctness(mode=f1)", "factual_correctness")
    if k in NUMERIC_FIELDS:
        try:
            v = float(val)
            return None if math.isnan(v) else v
        except (ValueError, TypeError):
            return None
    if k in BOOL_FIELDS:
        return val.lower() in ("true", "1", "yes")
    return val


def load_csv(path, run_id):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {"_run": run_id}
            for k, v in row.items():
                k2 = k.replace("factual_correctness(mode=f1)", "factual_correctness")
                if k2 in TEXT_COLS_TO_DROP:
                    continue
                if k2 in TRUNCATE_COLS:
                    parsed[k2] = (v[:TRUNCATE_COLS[k2]] + "...") if v and len(v) > TRUNCATE_COLS[k2] else v
                else:
                    parsed[k2] = parse_value(k, v)
            rows.append(parsed)
    return rows


def load_json_meta(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "ragas_scores": data.get("ragas_scores", {}),
        "retrieval_scores": data.get("retrieval_scores", {}),
        "bertscore": data.get("bertscore", {}),
    }


def build_data(base_dir):
    runs_data = {}
    for run in RUNS:
        csv_path = base_dir / run["csv"]
        json_path = base_dir / run["json"]
        if not csv_path.exists():
            print(f"  SKIP {run['id']}: CSV not found at {csv_path}")
            continue
        print(f"  Loading {run['id']}...")
        samples = load_csv(csv_path, run["id"])
        meta = load_json_meta(json_path) if json_path.exists() else {}
        runs_data[run["id"]] = {
            "id": run["id"],
            "group": run["group"],
            "label": run["label"],
            "env": run["env"],
            "date": run["date"],
            "n_samples": len(samples),
            "samples": samples,
            "meta": meta,
        }
    return runs_data


# ── HTML Template ────────────────────────────────────────────────────────────

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG Benchmark Analysis Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
:root {
  --bg: #0f172a; --card: #1e293b; --card2: #283548; --border: #334155;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #3b82f6; --accent2: #8b5cf6;
  --success: #10b981; --danger: #ef4444; --warn: #f59e0b;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 14px; }
.header { background: var(--card); border-bottom: 1px solid var(--border); padding: 16px 24px; }
.header h1 { font-size: 20px; font-weight: 600; }
.header p { color: var(--muted); font-size: 12px; margin-top: 4px; }
.tabs { display: flex; gap: 0; background: var(--card); border-bottom: 2px solid var(--border); padding: 0 24px; overflow-x: auto; }
.tab { padding: 10px 20px; cursor: pointer; color: var(--muted); font-size: 13px; font-weight: 500; border-bottom: 2px solid transparent; margin-bottom: -2px; white-space: nowrap; transition: all 0.15s; }
.tab:hover { color: var(--text); }
.tab.active { color: var(--accent); border-bottom-color: var(--accent); }
.content { padding: 24px; max-width: 1400px; margin: 0 auto; }
.section { display: none; }
.section.active { display: block; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 20px; margin-bottom: 16px; }
.card h2 { font-size: 16px; font-weight: 600; margin-bottom: 12px; }
.card h3 { font-size: 14px; font-weight: 500; color: var(--muted); margin-bottom: 8px; }
.grid { display: grid; gap: 16px; }
.grid-2 { grid-template-columns: 1fr 1fr; }
.grid-3 { grid-template-columns: 1fr 1fr 1fr; }
.grid-4 { grid-template-columns: 1fr 1fr 1fr 1fr; }
@media (max-width: 900px) { .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; } }
.stat { text-align: center; padding: 12px; }
.stat .val { font-size: 28px; font-weight: 700; }
.stat .lbl { font-size: 11px; color: var(--muted); margin-top: 2px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.badge-a { background: #1e3a5f; color: #60a5fa; }
.badge-b { background: #3b1f5e; color: #a78bfa; }
.badge-c { background: #3f2c1a; color: #fbbf24; }
.badge-prod { background: #1a3f2c; color: #34d399; }
.badge-docker { background: #1e293b; color: #94a3b8; }
.disclaimer { background: #1c1917; border: 1px solid #78350f; border-radius: 6px; padding: 10px 14px; margin-bottom: 16px; font-size: 12px; color: #fbbf24; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; padding: 8px 10px; border-bottom: 2px solid var(--border); color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }
td { padding: 8px 10px; border-bottom: 1px solid var(--border); }
tr:hover { background: var(--card2); }
.heatmap-cell { padding: 6px 8px; text-align: center; font-weight: 600; font-size: 12px; border-radius: 3px; }
.chart-container { position: relative; height: 320px; }
.chart-container-lg { position: relative; height: 420px; }
.sub-tabs { display: flex; gap: 2px; margin-bottom: 16px; background: var(--card2); border-radius: 6px; padding: 3px; overflow-x: auto; }
.sub-tab { padding: 6px 14px; cursor: pointer; color: var(--muted); font-size: 12px; border-radius: 4px; transition: all 0.15s; white-space: nowrap; }
.sub-tab.active { background: var(--accent); color: white; }
.filters { display: flex; gap: 10px; margin-bottom: 12px; align-items: center; flex-wrap: wrap; }
.filters select { background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 4px; padding: 5px 10px; font-size: 12px; }
.filters label { font-size: 12px; color: var(--muted); }
.page-nav { display: flex; gap: 8px; align-items: center; margin-top: 12px; justify-content: center; }
.page-nav button { background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 4px; padding: 4px 12px; cursor: pointer; font-size: 12px; }
.page-nav button:disabled { opacity: 0.4; cursor: default; }
.page-nav span { font-size: 12px; color: var(--muted); }
.explorer-table { overflow-x: auto; }
</style>
</head>
<body>

<div class="header">
  <h1>RAG Benchmark Analysis Dashboard</h1>
  <p>Apples-to-apples comparison across 3 benchmark groups &mdash; generated from per-sample data</p>
</div>

<div class="tabs" id="mainTabs">
  <div class="tab active" data-tab="overview">Overview</div>
  <div class="tab" data-tab="golden">Golden Deep Dive</div>
  <div class="tab" data-tab="multihop">MultiHop Trend</div>
  <div class="tab" data-tab="prod">Prod Trend</div>
  <div class="tab" data-tab="explorer">Sample Explorer</div>
</div>

<div class="content">
  <div class="section active" id="sec-overview"></div>
  <div class="section" id="sec-golden"></div>
  <div class="section" id="sec-multihop"></div>
  <div class="section" id="sec-prod"></div>
  <div class="section" id="sec-explorer"></div>
</div>

<script>
const RUNS = __DATA_PLACEHOLDER__;

const COLORS = {
  factual:'#3b82f6', bridge:'#8b5cf6', comparison:'#ec4899',
  comparison_query:'#f43f5e', inference_query:'#f97316', null_query:'#6b7280',
  temporal_query:'#14b8a6', analytical:'#84cc16', unanswerable:'#a855f7',
  _default:['#3b82f6','#8b5cf6','#ec4899','#f97316','#14b8a6','#84cc16','#f43f5e','#6b7280','#a855f7','#06b6d4','#eab308']
};
const GROUP_LABELS = {A:'Golden Benchmark',B:'MultiHop Trend',C:'Prod SQuAD+Custom'};
const GROUP_BADGE = {A:'badge-a',B:'badge-b',C:'badge-c'};

function avg(arr, field) {
  const vals = arr.map(r=>r[field]).filter(v=>v!=null&&!isNaN(v));
  return vals.length ? vals.reduce((a,b)=>a+b,0)/vals.length : null;
}
function pct(v) { return v!=null ? (v*100).toFixed(1)+'%' : 'N/A'; }
function fmt(v,d=3) { return v!=null ? v.toFixed(d) : 'N/A'; }
function fmtMs(v) { return v!=null ? Math.round(v)+'ms' : 'N/A'; }
function groupBy(arr, field) {
  const m = {};
  arr.forEach(r => { const k = r[field]||'unknown'; (m[k]=m[k]||[]).push(r); });
  return m;
}
function heatColor(v) {
  if(v==null) return 'background:#1e293b;color:#64748b';
  const g = Math.round(60 + 195 * v);
  const r = Math.round(60 + 100 * (1 - v));
  return `background:rgba(${r}, ${g}, 80, 0.35);color:#e2e8f0`;
}

Chart.defaults.color = '#94a3b8';
Chart.defaults.borderColor = '#334155';
Chart.defaults.plugins.legend.labels.boxWidth = 12;
Chart.defaults.plugins.legend.labels.padding = 12;

// ── Tab Navigation ───────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
    document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('sec-'+tab.dataset.tab).classList.add('active');
    if(tab.dataset.tab==='golden' && !window._goldenRendered) renderGolden();
    if(tab.dataset.tab==='multihop' && !window._multihopRendered) renderMultihop();
    if(tab.dataset.tab==='prod' && !window._prodRendered) renderProd();
    if(tab.dataset.tab==='explorer' && !window._explorerRendered) renderExplorer();
  });
});

// ══════════════════════════════════════════════════════════════════════════
// TAB 1: OVERVIEW
// ══════════════════════════════════════════════════════════════════════════
function renderOverview() {
  const el = document.getElementById('sec-overview');
  let html = '<div class="disclaimer">Runs from different groups (A/B/C) are <strong>NOT directly comparable</strong>. They use different question sets, schemas, and measure different things. Only compare within the same group.</div>';
  html += '<div class="card"><h2>All Benchmark Runs</h2><table><thead><tr><th>Run</th><th>Group</th><th>Env</th><th>Date</th><th>Samples</th><th>Faithfulness</th><th>Ctx Precision</th><th>Ctx Recall</th><th>MRR</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
  for(const [id,run] of Object.entries(RUNS)) {
    const s = run.samples;
    html += `<tr><td><strong>${run.label}</strong></td><td><span class="badge ${GROUP_BADGE[run.group]}">${run.group}: ${GROUP_LABELS[run.group]}</span></td><td><span class="badge badge-${run.env}">${run.env}</span></td><td>${run.date}</td><td>${run.n_samples}</td><td>${pct(avg(s,'faithfulness'))}</td><td>${pct(avg(s,'llm_context_precision_with_reference'))}</td><td>${pct(avg(s,'context_recall'))}</td><td>${fmt(avg(s,'mrr'))}</td><td>${fmt(avg(s,'bertscore_f1'))}</td><td>${fmtMs(avg(s,'latency_total_ms'))}</td></tr>`;
  }
  html += '</tbody></table></div>';

  const golden = RUNS['docker_20260327'];
  if(golden) {
    const s = golden.samples;
    const refusals = s.filter(r=>r.is_refusal).length;
    html += `<div class="card"><h2>Golden Benchmark Headline (507 Questions)</h2><div class="grid grid-4"><div class="stat"><div class="val" style="color:var(--accent)">${pct(avg(s,'faithfulness'))}</div><div class="lbl">Faithfulness</div></div><div class="stat"><div class="val" style="color:var(--accent2)">${pct(avg(s,'llm_context_precision_with_reference'))}</div><div class="lbl">Context Precision</div></div><div class="stat"><div class="val" style="color:var(--success)">${pct(avg(s,'context_recall'))}</div><div class="lbl">Context Recall</div></div><div class="stat"><div class="val" style="color:var(--warn)">${fmt(avg(s,'mrr'))}</div><div class="lbl">MRR</div></div></div><div class="grid grid-4" style="margin-top:12px"><div class="stat"><div class="val">${fmt(avg(s,'bertscore_f1'))}</div><div class="lbl">BERTScore F1</div></div><div class="stat"><div class="val">${fmtMs(avg(s,'latency_total_ms'))}</div><div class="lbl">Avg Latency</div></div><div class="stat"><div class="val">${refusals}</div><div class="lbl">Refusals (${(refusals/s.length*100).toFixed(1)}%)</div></div><div class="stat"><div class="val">${s.length}</div><div class="lbl">Total Questions</div></div></div></div>`;
  }
  el.innerHTML = html;
}
renderOverview();

// ══════════════════════════════════════════════════════════════════════════
// TAB 2: GOLDEN DEEP DIVE
// ══════════════════════════════════════════════════════════════════════════
function renderGolden() {
  window._goldenRendered = true;
  const run = RUNS['docker_20260327'];
  if(!run) { document.getElementById('sec-golden').innerHTML='<p>No golden run data.</p>'; return; }
  const s = run.samples;
  const el = document.getElementById('sec-golden');
  const subtabs = ['RAGAS by Type','RAGAS by Source','Retrieval Heatmap','Latency','Refusal Analysis','BERTScore','Confidence vs Quality','Flag Analysis'];
  let html = '<div class="sub-tabs" id="goldenSubTabs">';
  subtabs.forEach((t,i) => { html += `<div class="sub-tab ${i===0?'active':''}" data-gsub="${i}">${t}</div>`; });
  html += '</div>';
  subtabs.forEach((_,i) => { html += `<div class="golden-sub" id="gsub-${i}" style="${i>0?'display:none':''}"></div>`; });
  el.innerHTML = html;
  document.querySelectorAll('#goldenSubTabs .sub-tab').forEach(st => {
    st.addEventListener('click', () => {
      document.querySelectorAll('#goldenSubTabs .sub-tab').forEach(x=>x.classList.remove('active'));
      document.querySelectorAll('.golden-sub').forEach(x=>x.style.display='none');
      st.classList.add('active');
      document.getElementById('gsub-'+st.dataset.gsub).style.display='block';
    });
  });

  const byType = groupBy(s, 'question_type');
  const types = Object.keys(byType).sort();
  const bySrc = groupBy(s, 'source');
  const sources = Object.keys(bySrc).sort();
  const ragasMetrics = ['faithfulness','llm_context_precision_with_reference','context_recall'];
  const ragasLabels = ['Faithfulness','Context Precision','Context Recall'];

  // ── Sub 0: RAGAS by Type ──
  let g0 = '<div class="card"><h2>RAGAS Scores by Question Type</h2><div class="chart-container-lg"><canvas id="chartRagasType"></canvas></div>';
  g0 += '<table style="margin-top:16px"><thead><tr><th>Question Type</th><th>N</th>';
  ragasLabels.forEach(l => { g0 += `<th>${l}</th>`; });
  g0 += '<th>Refusal Rate</th><th>Avg Latency</th></tr></thead><tbody>';
  types.forEach(t => {
    const rows = byType[t]; const refs = rows.filter(r=>r.is_refusal).length;
    g0 += `<tr><td><strong>${t}</strong></td><td>${rows.length}</td>`;
    ragasMetrics.forEach(m => { g0 += `<td>${pct(avg(rows,m))}</td>`; });
    g0 += `<td>${(refs/rows.length*100).toFixed(1)}%</td><td>${fmtMs(avg(rows,'latency_total_ms'))}</td></tr>`;
  });
  g0 += '</tbody></table></div>';
  document.getElementById('gsub-0').innerHTML = g0;
  new Chart(document.getElementById('chartRagasType'), {
    type:'bar', data:{ labels:types, datasets:ragasMetrics.map((m,i) => ({ label:ragasLabels[i], data:types.map(t=>avg(byType[t],m)), backgroundColor:COLORS._default[i]+'99', borderColor:COLORS._default[i], borderWidth:1 })) },
    options:{ responsive:true, maintainAspectRatio:false, plugins:{legend:{position:'top'}}, scales:{ y:{beginAtZero:true, max:1, ticks:{callback:v=>(v*100)+'%'}} } }
  });

  // ── Sub 1: RAGAS by Source ──
  let g1 = '<div class="card"><h2>RAGAS Scores by Source</h2><div class="chart-container-lg"><canvas id="chartRagasSrc"></canvas></div>';
  g1 += '<table style="margin-top:16px"><thead><tr><th>Source</th><th>N</th>';
  ragasLabels.forEach(l => { g1 += `<th>${l}</th>`; });
  g1 += '<th>MRR</th><th>Avg Latency</th></tr></thead><tbody>';
  sources.forEach(src => {
    const rows = bySrc[src];
    g1 += `<tr><td><strong>${src.replace('golden_','')}</strong></td><td>${rows.length}</td>`;
    ragasMetrics.forEach(m => { g1 += `<td>${pct(avg(rows,m))}</td>`; });
    g1 += `<td>${fmt(avg(rows,'mrr'))}</td><td>${fmtMs(avg(rows,'latency_total_ms'))}</td></tr>`;
  });
  g1 += '</tbody></table></div>';
  document.getElementById('gsub-1').innerHTML = g1;
  new Chart(document.getElementById('chartRagasSrc'), {
    type:'bar', data:{ labels:sources.map(s=>s.replace('golden_','')), datasets:ragasMetrics.map((m,i) => ({ label:ragasLabels[i], data:sources.map(src=>avg(bySrc[src],m)), backgroundColor:COLORS._default[i]+'99', borderColor:COLORS._default[i], borderWidth:1 })) },
    options:{ responsive:true, maintainAspectRatio:false, plugins:{legend:{position:'top'}}, scales:{ y:{beginAtZero:true, max:1, ticks:{callback:v=>(v*100)+'%'}} } }
  });

  // ── Sub 2: Retrieval Heatmap ──
  const retMetrics = ['mrr','ndcg','hit_rate_at_1','hit_rate_at_3','hit_rate_at_5','hit_rate_at_10','recall_at_1','recall_at_3','recall_at_5','recall_at_10'];
  const retLabels = ['MRR','NDCG','Hit@1','Hit@3','Hit@5','Hit@10','Rcl@1','Rcl@3','Rcl@5','Rcl@10'];
  let g2 = '<div class="card"><h2>Retrieval Metrics Heatmap (by Source)</h2><div style="overflow-x:auto"><table><thead><tr><th>Source</th><th>N</th>';
  retLabels.forEach(l => { g2 += `<th style="text-align:center">${l}</th>`; });
  g2 += '</tr></thead><tbody>';
  sources.forEach(src => {
    const rows = bySrc[src];
    g2 += `<tr><td><strong>${src.replace('golden_','')}</strong></td><td>${rows.length}</td>`;
    retMetrics.forEach(m => { const v = avg(rows,m); g2 += `<td><div class="heatmap-cell" style="${heatColor(v)}">${v!=null?v.toFixed(2):'—'}</div></td>`; });
    g2 += '</tr>';
  });
  g2 += `<tr style="font-weight:600"><td>OVERALL</td><td>${s.length}</td>`;
  retMetrics.forEach(m => { const v = avg(s,m); g2 += `<td><div class="heatmap-cell" style="${heatColor(v)}">${v!=null?v.toFixed(2):'—'}</div></td>`; });
  g2 += '</tr></tbody></table></div></div>';
  document.getElementById('gsub-2').innerHTML = g2;

  // ── Sub 3: Latency ──
  const latParts = ['latency_retrieval_ms','latency_synthesis_ms','latency_rewrite_ms','latency_route_ms','latency_spell_ms','latency_guard_ms','latency_citation_ms','latency_guardrail_ms'];
  const latLabels = ['Retrieval','Synthesis','Rewrite','Route','Spell','Guard','Citation','Guardrail'];
  const latColors = ['#3b82f6','#8b5cf6','#f97316','#14b8a6','#84cc16','#ec4899','#eab308','#6b7280'];
  let g3 = '<div class="card"><h2>Latency Breakdown by Source</h2><div class="chart-container-lg"><canvas id="chartLatency"></canvas></div>';
  g3 += '<table style="margin-top:16px"><thead><tr><th>Source</th><th>Total</th>';
  latLabels.forEach(l => { g3 += `<th>${l}</th>`; });
  g3 += '</tr></thead><tbody>';
  sources.forEach(src => {
    const rows = bySrc[src];
    g3 += `<tr><td><strong>${src.replace('golden_','')}</strong></td><td>${fmtMs(avg(rows,'latency_total_ms'))}</td>`;
    latParts.forEach(m => { g3 += `<td>${fmtMs(avg(rows,m))}</td>`; });
    g3 += '</tr>';
  });
  g3 += '</tbody></table></div>';
  document.getElementById('gsub-3').innerHTML = g3;
  new Chart(document.getElementById('chartLatency'), {
    type:'bar', data:{ labels:sources.map(s=>s.replace('golden_','')), datasets:latParts.map((m,i) => ({ label:latLabels[i], data:sources.map(src=>avg(bySrc[src],m)), backgroundColor:latColors[i]+'99', borderColor:latColors[i], borderWidth:1 })) },
    options:{ responsive:true, maintainAspectRatio:false, plugins:{legend:{position:'top'}}, scales:{ x:{stacked:true}, y:{stacked:true, ticks:{callback:v=>v+'ms'}} } }
  });

  // ── Sub 4: Refusal Analysis ──
  const unanswerableSources = ['golden_squad_unanswerable','golden_multihop_null'];
  let g4 = '<div class="card"><h2>Refusal Analysis</h2><div class="grid grid-2"><div>';
  g4 += '<h3>Refusal Rate by Source</h3><table><thead><tr><th>Source</th><th>Total</th><th>Refusals</th><th>Rate</th><th>Expected?</th></tr></thead><tbody>';
  sources.forEach(src => {
    const rows = bySrc[src]; const refs = rows.filter(r=>r.is_refusal).length;
    const isUA = unanswerableSources.includes(src);
    const expected = isUA ? 'Yes (unanswerable)' : 'No (answerable)';
    const color = isUA ? (refs>0?'var(--success)':'var(--danger)') : (refs>0?'var(--warn)':'var(--success)');
    g4 += `<tr><td>${src.replace('golden_','')}</td><td>${rows.length}</td><td>${refs}</td><td style="color:${color}">${(refs/rows.length*100).toFixed(1)}%</td><td>${expected}</td></tr>`;
  });
  g4 += '</tbody></table></div><div>';
  const allRefusals = s.filter(r=>r.is_refusal);
  const correctRefusals = allRefusals.filter(r=>unanswerableSources.includes(r.source));
  const incorrectRefusals = allRefusals.filter(r=>!unanswerableSources.includes(r.source));
  const unansAll = s.filter(r=>unanswerableSources.includes(r.source));
  const unansRefused = unansAll.filter(r=>r.is_refusal);
  g4 += `<h3>Refusal Correctness</h3><div class="stat"><div class="val" style="color:var(--success)">${correctRefusals.length}/${allRefusals.length}</div><div class="lbl">Correct Refusals (unanswerable Qs refused)</div></div><div class="stat"><div class="val" style="color:var(--danger)">${incorrectRefusals.length}/${allRefusals.length}</div><div class="lbl">Incorrect Refusals (answerable Qs refused)</div></div><div class="stat"><div class="val" style="color:var(--warn)">${unansRefused.length}/${unansAll.length}</div><div class="lbl">Unanswerable Qs Correctly Refused (${(unansRefused.length/unansAll.length*100).toFixed(1)}%)</div></div>`;
  g4 += '</div></div></div>';
  document.getElementById('gsub-4').innerHTML = g4;

  // ── Sub 5: BERTScore ──
  const bsVals = s.map(r=>r.bertscore_f1).filter(v=>v!=null).sort((a,b)=>a-b);
  const bins = Array.from({length:20}, (_,i) => i*0.05);
  const binCounts = bins.map(b => bsVals.filter(v => v>=b && v<b+0.05).length);
  const bsMean = avg(s,'bertscore_f1');
  const bsMedian = bsVals.length ? bsVals[Math.floor(bsVals.length/2)] : null;
  const bsStd = bsMean!=null && bsVals.length ? Math.sqrt(bsVals.reduce((a,v)=>a+Math.pow(v-bsMean,2),0)/bsVals.length) : null;
  let g5 = `<div class="card"><h2>BERTScore F1 Distribution (N=${bsVals.length})</h2><div class="grid grid-3" style="margin-bottom:12px"><div class="stat"><div class="val">${fmt(bsMean)}</div><div class="lbl">Mean</div></div><div class="stat"><div class="val">${fmt(bsMedian)}</div><div class="lbl">Median</div></div><div class="stat"><div class="val">${fmt(bsStd)}</div><div class="lbl">Std Dev</div></div></div><div class="chart-container"><canvas id="chartBertHist"></canvas></div></div>`;
  document.getElementById('gsub-5').innerHTML = g5;
  new Chart(document.getElementById('chartBertHist'), {
    type:'bar', data:{ labels:bins.map(b=>b.toFixed(2)), datasets:[{ label:'Count', data:binCounts, backgroundColor:'#3b82f699', borderColor:'#3b82f6', borderWidth:1 }] },
    options:{ responsive:true, maintainAspectRatio:false, plugins:{legend:{display:false}}, scales:{ y:{beginAtZero:true} } }
  });

  // ── Sub 6: Confidence vs Quality ──
  const scatterData = s.filter(r=>r.routing_confidence!=null && r.bertscore_f1!=null);
  const scatterByType = groupBy(scatterData, 'question_type');
  let g6 = '<div class="card"><h2>Routing Confidence vs BERTScore F1</h2><div class="chart-container-lg"><canvas id="chartScatter"></canvas></div></div>';
  document.getElementById('gsub-6').innerHTML = g6;
  new Chart(document.getElementById('chartScatter'), {
    type:'scatter', data:{ datasets:Object.entries(scatterByType).map(([type,pts]) => ({ label:type, data:pts.map(p=>({x:p.routing_confidence, y:p.bertscore_f1})), backgroundColor:(COLORS[type]||'#3b82f6')+'88', pointRadius:3 })) },
    options:{ responsive:true, maintainAspectRatio:false, scales:{ x:{title:{display:true,text:'Routing Confidence'}}, y:{title:{display:true,text:'BERTScore F1'}, beginAtZero:true} } }
  });

  // ── Sub 7: Flag Analysis ──
  const flags = [['spell_corrected','Spell Corrected'],['retrieval_reranked','Reranked'],['guardrail_passed','Guardrail Passed']];
  let g7 = '<div class="card"><h2>Flag Impact Analysis</h2><p style="color:var(--muted);font-size:12px;margin-bottom:12px">Comparing metric averages when a flag is True vs False</p>';
  g7 += '<table><thead><tr><th>Flag</th><th>Value</th><th>N</th><th>Faithfulness</th><th>Ctx Precision</th><th>Ctx Recall</th><th>MRR</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
  flags.forEach(([field, label]) => {
    [['True', s.filter(r=>r[field]===true)], ['False', s.filter(r=>r[field]===false)]].forEach(([val, rows]) => {
      if(!rows.length) return;
      g7 += `<tr><td>${val==='True'?'<strong>'+label+'</strong>':''}</td><td>${val}</td><td>${rows.length}</td><td>${pct(avg(rows,'faithfulness'))}</td><td>${pct(avg(rows,'llm_context_precision_with_reference'))}</td><td>${pct(avg(rows,'context_recall'))}</td><td>${fmt(avg(rows,'mrr'))}</td><td>${fmt(avg(rows,'bertscore_f1'))}</td><td>${fmtMs(avg(rows,'latency_total_ms'))}</td></tr>`;
    });
  });
  const byStrat = groupBy(s, 'strategy_requested');
  Object.entries(byStrat).forEach(([strat, rows]) => {
    g7 += `<tr><td><strong>Strategy</strong></td><td>${strat}</td><td>${rows.length}</td><td>${pct(avg(rows,'faithfulness'))}</td><td>${pct(avg(rows,'llm_context_precision_with_reference'))}</td><td>${pct(avg(rows,'context_recall'))}</td><td>${fmt(avg(rows,'mrr'))}</td><td>${fmt(avg(rows,'bertscore_f1'))}</td><td>${fmtMs(avg(rows,'latency_total_ms'))}</td></tr>`;
  });
  const byOpt = groupBy(s, 'optimization_used');
  Object.entries(byOpt).forEach(([opt, rows]) => {
    g7 += `<tr><td><strong>Optimization</strong></td><td>${opt||'none'}</td><td>${rows.length}</td><td>${pct(avg(rows,'faithfulness'))}</td><td>${pct(avg(rows,'llm_context_precision_with_reference'))}</td><td>${pct(avg(rows,'context_recall'))}</td><td>${fmt(avg(rows,'mrr'))}</td><td>${fmt(avg(rows,'bertscore_f1'))}</td><td>${fmtMs(avg(rows,'latency_total_ms'))}</td></tr>`;
  });
  g7 += '</tbody></table></div>';
  document.getElementById('gsub-7').innerHTML = g7;
}

// ══════════════════════════════════════════════════════════════════════════
// TAB 3: MULTIHOP TREND
// ══════════════════════════════════════════════════════════════════════════
function renderMultihop() {
  window._multihopRendered = true;
  const el = document.getElementById('sec-multihop');
  const runIds = ['docker_20260325a','docker_20260325b','docker_20260326','prod_20260315'];
  const runs = runIds.map(id => RUNS[id]).filter(Boolean);
  if(!runs.length) { el.innerHTML='<p>No MultiHop runs found.</p>'; return; }

  let html = '<div class="disclaimer">Group B: All runs use MultiHop-RAG dataset with balanced question types. Docker vs Prod noted but same question schema.</div>';
  html += '<div class="card"><h2>Context Precision & Recall Trend</h2><div class="chart-container"><canvas id="chartMHTrend"></canvas></div></div>';
  html += '<div class="card"><h2>Retrieval MRR & NDCG Trend</h2><div class="chart-container"><canvas id="chartMHRetTrend"></canvas></div></div>';
  html += '<div class="card"><h2>Context Recall by Question Type Across Runs</h2><div class="chart-container-lg"><canvas id="chartMHByType"></canvas></div></div>';
  html += '<div class="card"><h2>Run Comparison Table</h2><table><thead><tr><th>Run</th><th>Env</th><th>Date</th><th>N</th><th>Ctx Precision</th><th>Ctx Recall</th><th>MRR</th><th>NDCG</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
  runs.forEach(r => {
    const ss = r.samples;
    html += `<tr><td><strong>${r.label}</strong></td><td><span class="badge badge-${r.env}">${r.env}</span></td><td>${r.date}</td><td>${r.n_samples}</td><td>${pct(avg(ss,'llm_context_precision_with_reference'))}</td><td>${pct(avg(ss,'context_recall'))}</td><td>${fmt(avg(ss,'mrr'))}</td><td>${fmt(avg(ss,'ndcg'))}</td><td>${fmt(avg(ss,'bertscore_f1'))}</td><td>${fmtMs(avg(ss,'latency_total_ms'))}</td></tr>`;
  });
  html += '</tbody></table></div>';
  el.innerHTML = html;

  const labels = runs.map(r => r.label);
  new Chart(document.getElementById('chartMHTrend'), {
    type:'line', data:{ labels, datasets:[
      { label:'Context Precision', data:runs.map(r=>avg(r.samples,'llm_context_precision_with_reference')), borderColor:'#3b82f6', backgroundColor:'#3b82f633', tension:0.2, fill:true },
      { label:'Context Recall', data:runs.map(r=>avg(r.samples,'context_recall')), borderColor:'#10b981', backgroundColor:'#10b98133', tension:0.2, fill:true },
    ]}, options:{ responsive:true, maintainAspectRatio:false, scales:{ y:{beginAtZero:true, max:1, ticks:{callback:v=>(v*100)+'%'}} } }
  });
  new Chart(document.getElementById('chartMHRetTrend'), {
    type:'line', data:{ labels, datasets:[
      { label:'MRR', data:runs.map(r=>avg(r.samples,'mrr')), borderColor:'#f97316', backgroundColor:'#f9731633', tension:0.2, fill:true },
      { label:'NDCG', data:runs.map(r=>avg(r.samples,'ndcg')), borderColor:'#8b5cf6', backgroundColor:'#8b5cf633', tension:0.2, fill:true },
    ]}, options:{ responsive:true, maintainAspectRatio:false, scales:{ y:{beginAtZero:true, max:1} } }
  });
  const allTypes = [...new Set(runs.flatMap(r => r.samples.map(ss=>ss.question_type).filter(Boolean)))].sort();
  new Chart(document.getElementById('chartMHByType'), {
    type:'bar', data:{ labels:allTypes, datasets:runs.map((r,i) => ({ label:r.label, data:allTypes.map(t=>avg(r.samples.filter(ss=>ss.question_type===t),'context_recall')), backgroundColor:COLORS._default[i]+'99', borderColor:COLORS._default[i], borderWidth:1 })) },
    options:{ responsive:true, maintainAspectRatio:false, scales:{ y:{beginAtZero:true, max:1, ticks:{callback:v=>(v*100)+'%'}} } }
  });
}

// ══════════════════════════════════════════════════════════════════════════
// TAB 4: PROD TREND
// ══════════════════════════════════════════════════════════════════════════
function renderProd() {
  window._prodRendered = true;
  const el = document.getElementById('sec-prod');
  const runIds = ['prod_20260309','prod_20260310'];
  const runs = runIds.map(id => RUNS[id]).filter(Boolean);
  if(!runs.length) { el.innerHTML='<p>No Prod runs found.</p>'; return; }

  let html = '<div class="disclaimer">Group C: Production SQuAD+Custom runs with limited metadata. No question_type breakdown. Only RAGAS aggregates comparable.</div>';
  html += '<div class="card"><h2>RAGAS Score Comparison</h2><div class="chart-container"><canvas id="chartProdComp"></canvas></div></div>';
  html += '<div class="card"><h2>By Source</h2>';
  runs.forEach(r => {
    const bySrc = groupBy(r.samples, 'source');
    html += `<h3>${r.label} (${r.date})</h3><table><thead><tr><th>Source</th><th>N</th><th>Faithfulness</th><th>Ctx Precision</th><th>Ctx Recall</th></tr></thead><tbody>`;
    Object.entries(bySrc).sort().forEach(([src, rows]) => {
      html += `<tr><td>${src}</td><td>${rows.length}</td><td>${pct(avg(rows,'faithfulness'))}</td><td>${pct(avg(rows,'llm_context_precision_with_reference'))}</td><td>${pct(avg(rows,'context_recall'))}</td></tr>`;
    });
    html += '</tbody></table>';
  });
  html += '</div>';
  html += '<div class="card"><h2>Run Summary</h2><table><thead><tr><th>Run</th><th>Date</th><th>N</th><th>Faithfulness</th><th>Ctx Precision</th><th>Ctx Recall</th><th>Factual Corr.</th></tr></thead><tbody>';
  runs.forEach(r => {
    const ss = r.samples;
    html += `<tr><td><strong>${r.label}</strong></td><td>${r.date}</td><td>${r.n_samples}</td><td>${pct(avg(ss,'faithfulness'))}</td><td>${pct(avg(ss,'llm_context_precision_with_reference'))}</td><td>${pct(avg(ss,'context_recall'))}</td><td>${pct(avg(ss,'factual_correctness'))}</td></tr>`;
  });
  html += '</tbody></table></div>';
  el.innerHTML = html;

  const metrics = ['faithfulness','llm_context_precision_with_reference','context_recall','factual_correctness'];
  const mLabels = ['Faithfulness','Context Precision','Context Recall','Factual Correctness'];
  new Chart(document.getElementById('chartProdComp'), {
    type:'bar', data:{ labels:mLabels, datasets:runs.map((r,i) => ({ label:r.label, data:metrics.map(m=>avg(r.samples,m)), backgroundColor:COLORS._default[i]+'99', borderColor:COLORS._default[i], borderWidth:1 })) },
    options:{ responsive:true, maintainAspectRatio:false, scales:{ y:{beginAtZero:true, max:1, ticks:{callback:v=>(v*100)+'%'}} } }
  });
}

// ══════════════════════════════════════════════════════════════════════════
// TAB 5: SAMPLE EXPLORER
// ══════════════════════════════════════════════════════════════════════════
let explorerState = { page:0, perPage:50, run:'docker_20260327', source:'all', qtype:'all', refusal:'all', sort:'latency_total_ms', sortDir:'desc' };

function renderExplorer() {
  window._explorerRendered = true;
  const el = document.getElementById('sec-explorer');
  const allRuns = Object.entries(RUNS).map(([id,r]) => `<option value="${id}">${r.label} (${r.n_samples})</option>`).join('');
  const run = RUNS[explorerState.run];
  const allSources = run ? [...new Set(run.samples.map(s=>s.source).filter(Boolean))].sort() : [];
  const allTypes = run ? [...new Set(run.samples.map(s=>s.question_type).filter(Boolean))].sort() : [];
  let html = `<div class="card"><h2>Sample Explorer</h2><div class="filters"><label>Run: <select id="expRun">${allRuns}</select></label><label>Source: <select id="expSource"><option value="all">All</option>${allSources.map(s=>`<option value="${s}">${s.replace('golden_','')}</option>`).join('')}</select></label><label>Type: <select id="expType"><option value="all">All</option>${allTypes.map(t=>`<option value="${t}">${t}</option>`).join('')}</select></label><label>Refusal: <select id="expRefusal"><option value="all">All</option><option value="true">Yes</option><option value="false">No</option></select></label></div><div class="explorer-table" id="expTable"></div><div class="page-nav" id="expNav"></div></div>`;
  el.innerHTML = html;
  document.getElementById('expRun').value = explorerState.run;
  ['expRun','expSource','expType','expRefusal'].forEach(id => {
    document.getElementById(id).addEventListener('change', () => {
      explorerState.run = document.getElementById('expRun').value;
      explorerState.source = document.getElementById('expSource').value;
      explorerState.qtype = document.getElementById('expType').value;
      explorerState.refusal = document.getElementById('expRefusal').value;
      explorerState.page = 0;
      if(id === 'expRun') renderExplorer();
      else renderExplorerTable();
    });
  });
  renderExplorerTable();
}

function renderExplorerTable() {
  const run = RUNS[explorerState.run]; if(!run) return;
  let filtered = run.samples;
  if(explorerState.source !== 'all') filtered = filtered.filter(r => r.source === explorerState.source);
  if(explorerState.qtype !== 'all') filtered = filtered.filter(r => r.question_type === explorerState.qtype);
  if(explorerState.refusal !== 'all') filtered = filtered.filter(r => String(r.is_refusal) === explorerState.refusal);
  filtered.sort((a,b) => {
    const va = a[explorerState.sort], vb = b[explorerState.sort];
    if(va == null && vb == null) return 0;
    if(va == null) return 1; if(vb == null) return -1;
    return explorerState.sortDir === 'asc' ? (va > vb ? 1 : -1) : (va < vb ? 1 : -1);
  });
  const start = explorerState.page * explorerState.perPage;
  const page = filtered.slice(start, start + explorerState.perPage);
  const totalPages = Math.ceil(filtered.length / explorerState.perPage);
  const cols = [['user_input','Question'],['source','Source'],['question_type','Type'],['is_refusal','Refusal'],['faithfulness','Faith'],['llm_context_precision_with_reference','CtxPrec'],['context_recall','CtxRecall'],['mrr','MRR'],['bertscore_f1','BERT F1'],['latency_total_ms','Latency'],['chunks_after_filter','Chunks']];
  let html = `<p style="color:var(--muted);font-size:12px;margin-bottom:8px">${filtered.length} samples</p><table><thead><tr>`;
  cols.forEach(([field, label]) => {
    const arrow = explorerState.sort === field ? (explorerState.sortDir === 'asc' ? ' ▲' : ' ▼') : '';
    html += `<th style="cursor:pointer" data-sort="${field}">${label}${arrow}</th>`;
  });
  html += '</tr></thead><tbody>';
  page.forEach(r => {
    html += '<tr>';
    cols.forEach(([field]) => {
      let v = r[field];
      if(field === 'user_input') v = `<span title="${(v||'').replace(/"/g,'&quot;')}" style="max-width:250px;display:inline-block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${v||''}</span>`;
      else if(field === 'source') v = (v||'').replace('golden_','');
      else if(field === 'is_refusal') v = v ? '<span style="color:var(--warn)">Yes</span>' : 'No';
      else if(field === 'latency_total_ms') v = fmtMs(v);
      else if(typeof v === 'number') v = v.toFixed(3);
      else v = v ?? '—';
      html += `<td>${v}</td>`;
    });
    html += '</tr>';
  });
  html += '</tbody></table>';
  document.getElementById('expTable').innerHTML = html;
  document.querySelectorAll('#expTable th[data-sort]').forEach(th => {
    th.addEventListener('click', () => {
      const field = th.dataset.sort;
      if(explorerState.sort === field) explorerState.sortDir = explorerState.sortDir === 'asc' ? 'desc' : 'asc';
      else { explorerState.sort = field; explorerState.sortDir = 'desc'; }
      renderExplorerTable();
    });
  });
  let nav = `<button ${explorerState.page===0?'disabled':''} id="expPrev">← Prev</button><span>Page ${explorerState.page+1} of ${totalPages}</span><button ${explorerState.page>=totalPages-1?'disabled':''} id="expNext">Next →</button>`;
  document.getElementById('expNav').innerHTML = nav;
  document.getElementById('expPrev')?.addEventListener('click', () => { explorerState.page--; renderExplorerTable(); });
  document.getElementById('expNext')?.addEventListener('click', () => { explorerState.page++; renderExplorerTable(); });
}
</script>
</body>
</html>"""


def main():
    base_dir = Path(__file__).parent
    print("Building RAG Analysis Dashboard...")
    runs_data = build_data(base_dir)
    print(f"  Loaded {len(runs_data)} runs, {sum(r['n_samples'] for r in runs_data.values())} total samples")

    data_json = json.dumps(runs_data, default=str, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__DATA_PLACEHOLDER__", data_json)

    out_path = base_dir / "rag_analysis_dashboard.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Dashboard written to {out_path}")
    print(f"  File size: {os.path.getsize(out_path) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
