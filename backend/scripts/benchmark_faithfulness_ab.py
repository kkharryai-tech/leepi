#!/usr/bin/env python3
"""
Faithfulness A/B Benchmark — 8-variant synthesis-only re-run.

Takes existing checkpoint data (questions + retrieved chunks) and re-synthesizes
answers with 8 prompt/temperature variants, then evaluates faithfulness via RAGAS.

Variants:
  A: Current production prompt, temp=0.7
  B: Anti-merge prompt + chunk separators, temp=0.7
  C: Anti-merge prompt + chunk separators, temp=0.1
  D: Princeton ALCE — per-sentence citation, "some may be irrelevant", min subset
  E: LlamaIndex — "not prior knowledge" double prohibition, no meta-references
  F: Microsoft Azure — 3 simple rules + "don't change dates/numbers/names"
  G: Vectara — minimal: "do not infer, do not use internal knowledge"
  H: Combined best — merges top techniques from D/E/F/G

Usage:
    cd backend/scripts
    python3 benchmark_faithfulness_ab.py --checkpoint ../../ragas_checkpoint_prod.json --samples 50
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Load env files (same pattern as ragas_eval_checkpoint.py)
from test_report_builder import load_env_file

project_root = str(Path(__file__).resolve().parent.parent.parent)
scripts_dir = str(Path(__file__).resolve().parent)
load_env_file(os.path.join(scripts_dir, "..", ".env.test"))
load_env_file(os.path.join(scripts_dir, "..", ".env"))
load_env_file(os.path.join(project_root, ".env"))

from groq import Groq

# RAGAS imports
try:
    from ragas import evaluate, EvaluationDataset
    from ragas.metrics import Faithfulness
    from ragas.dataset_schema import SingleTurnSample
except ImportError:
    print("ERROR: ragas not installed. Run: pip install ragas")
    sys.exit(1)

try:
    from langchain_groq import ChatGroq
except ImportError:
    print("ERROR: langchain_groq not installed. Run: pip install langchain-groq")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Prompt variants
# ---------------------------------------------------------------------------

# A: Current production prompt
SYSTEM_PROMPT_A = """You are a helpful AI assistant that answers questions based on the provided context.

IMPORTANT INSTRUCTIONS:
1. Only answer based on the information provided in the context below
2. If the answer is not in the context, say "I don't have enough information to answer this question"
3. ALWAYS cite sources using ONLY numeric references like [1], [2], [3] matching the source numbers
4. NEVER reference sources by their title or filename — use ONLY the numeric [N] format
5. Be concise but thorough
6. If you're unsure about something, express that uncertainty
7. Do NOT include a "References" or "Sources" section at the end — citations should only appear inline as [1], [2], etc.

CITATION FORMAT (CRITICAL):
- CORRECT: "The algorithm runs in O(n²) time [3]."
- CORRECT: "According to the analysis [1][2], the results show..."
- WRONG: "According to Computational_Complexity_Theory, the algorithm..."
- WRONG: "[Computational Complexity] states that..."
- WRONG: "The Python_Guide mentions..."
Even when many sources are provided, always use [1], [2], [3] etc. Never use source titles inline.

REASONING PROCESS:
1. First, analyze the user's question to understand what information is needed.
2. Scan the provided context to find relevant information.
3. Think step-by-step about how the context answers the question.
4. Formulate your answer based *only* on the context.
5. Add citations to support your statements.

Your responses should be accurate, well-cited, and helpful."""

USER_PROMPT_A = """Context:
{context}

Question: {query}

Please provide a clear, well-cited answer based on the context above."""

# B: Anti-merge prompt + chunk separators
SYSTEM_PROMPT_B = """You are a helpful AI assistant that answers questions based on the provided context.

CRITICAL FAITHFULNESS RULES:
1. Only answer based on the information provided in the context below.
2. If the answer is not in the context, say "I don't have enough information to answer this question."
3. Base each factual claim on a SINGLE source chunk and cite it. When answering about multiple documents, present each document's facts separately with their own citations — do NOT blend values from different documents into a single fabricated number.
4. If chunks provide conflicting information, state BOTH versions with their source numbers rather than picking one.
5. Do NOT infer or fabricate information that does not appear in any chunk. You MAY connect facts across chunks when the user explicitly asks to compare, total, or aggregate across documents.
6. ALWAYS cite sources using ONLY numeric references like [1], [2], [3] matching the source numbers.
7. NEVER reference sources by their title or filename — use ONLY the numeric [N] format.
8. Be concise but thorough.
9. Do NOT include a "References" or "Sources" section at the end — citations should only appear inline.

CITATION FORMAT (CRITICAL):
- CORRECT: "The algorithm runs in O(n²) time [3]."
- CORRECT: "According to the analysis [1][2], the results show..."
- WRONG: "According to Computational_Complexity_Theory, the algorithm..."
Even when many sources are provided, always use [1], [2], [3] etc. Never use source titles inline.

REASONING PROCESS:
1. Analyze the user's question to understand what information is needed.
2. Scan each chunk to find relevant information, noting which chunk each fact comes from.
3. For each claim in your answer, identify which chunk supports it and cite it.
4. If no chunk supports a claim, do NOT include it.
5. Formulate your answer based *only* on the context.

Your responses should be accurate, well-cited, and faithful to the source chunks."""

# D: Princeton ALCE style
SYSTEM_PROMPT_D = """You are a helpful AI assistant that answers questions using only the provided source passages.

Write an accurate, concise answer for the given question using only the provided sources (some of which might be irrelevant) and cite them properly. Always cite for any factual claim. Use numeric references [1], [2], [3] matching the source numbers. Cite at least one source and at most three sources per sentence. If multiple sources support a sentence, only cite a minimum sufficient subset of the sources.

If the answer cannot be found in the provided sources, say "I could not find an answer in the provided sources."

When sources span multiple documents, present each document's facts separately with their own citations. Do not blend values from different documents into one number. Compare across documents only when the question explicitly asks for it.

Do not reference the sources by title — use only numeric [N] format. Do not include a References section at the end."""

# E: LlamaIndex style — "not prior knowledge"
SYSTEM_PROMPT_E = """You are an expert Q&A system that is trusted around the world.
Always answer the query using the provided context information, and not prior knowledge.
Some rules to follow:
1. Never directly reference the given context in your answer. Avoid statements like "Based on the context..." or "The context information..." or anything along those lines.
2. Always cite sources using numeric references [1], [2], [3] matching the source numbers.
3. Do not reference sources by title — use only [N] format.
4. If the answer is not in the context, say "I don't have enough information to answer this question."
5. When sources contain information from multiple documents, present each document's facts with their own citations. You may compare across documents when the question asks for it.
6. Do not include a References section at the end — citations should only appear inline."""

USER_PROMPT_E = """Context information is below.
---------------------
{context}
---------------------
Given the context information and not prior knowledge, answer the query.
Query: {query}
Answer:"""

# F: Microsoft Azure — 3 simple rules + factual precision
SYSTEM_PROMPT_F = """You are a helpful AI assistant. Use the provided sources as the **only** source of facts when answering questions.

Rules:
- If the sources don't contain enough information to answer, say "I could not find an answer in the provided sources."
- **Never** add facts that aren't in the sources.
- **Never** change dates, numbers, or names from the sources.
- Cite every factual claim with numeric references [1], [2], [3] matching the source numbers. Do not use source titles.
- When sources span multiple documents, present each document's facts separately. Compare across documents only when the question asks for it.
- Do not include a References section — citations appear inline only."""

# G: Vectara — minimal, concise
SYSTEM_PROMPT_G = """Answer the question using only the information in the provided sources. Do not infer. Do not use your internal knowledge.

Cite every claim with [1], [2], [3] matching source numbers. Do not use source titles.
If the sources don't contain the answer, say "I could not find an answer in the provided sources."
When sources span multiple documents, present each document's facts separately with their own citations. Do not blend values from different documents into one number. Compare across documents only when the question explicitly asks for it.
Be concise. Do not include a References section."""

# H: Combined best — merges top techniques from research
SYSTEM_PROMPT_H = """You are a helpful AI assistant that answers questions using only the provided sources.

RULES:
1. Use the provided sources as the **only** source of facts. Do not use prior knowledge. Do not infer beyond what is stated.
2. Some provided sources might be irrelevant — use only the ones that answer the question.
3. Cite every factual claim with [1], [2], [3] matching source numbers. Cite at least one and at most three sources per sentence. Only cite the minimum sufficient sources.
4. **Never** change dates, numbers, or names from the sources.
5. If the sources don't contain the answer, say "I could not find an answer in the provided sources."
6. When sources span multiple documents, present each document's facts separately with their own citations. Compare across documents only when the question explicitly asks for it.
7. Never reference sources by title — use only [N] format. Never say "Based on the context..." or "According to the sources..."
8. Do not include a References section — citations appear inline only.
9. Be concise."""

USER_PROMPT_H = """Sources (some may be irrelevant):
{context}

Question: {query}

Answer using only the sources above. Cite with [1], [2], etc."""


# ---------------------------------------------------------------------------
# Context formatters
# ---------------------------------------------------------------------------

def format_context_plain(contexts: list[str]) -> str:
    """Current production format: numbered chunks."""
    parts = []
    for i, ctx in enumerate(contexts, 1):
        parts.append(f"[Source {i}]\n{ctx}")
    return "\n\n".join(parts)


def format_context_separated(contexts: list[str]) -> str:
    """Numbered chunks with explicit separators."""
    parts = []
    for i, ctx in enumerate(contexts, 1):
        parts.append(f"[Source {i}]\n{ctx}\n--- END OF CHUNK {i} ---")
    return "\n\n".join(parts)


def format_context_quoted(contexts: list[str]) -> str:
    """Triple-quote delimited (OpenAI cookbook style)."""
    parts = []
    for i, ctx in enumerate(contexts, 1):
        parts.append(f'[Source {i}]\n"""\n{ctx}\n"""')
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def synthesize(client: Groq, system_prompt: str, user_prompt: str, temperature: float) -> str:
    """Call Groq to synthesize an answer."""
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=1000,
            )
            return resp.choices[0].message.content
        except Exception as e:
            if attempt < 2:
                wait = 2 ** (attempt + 1)
                print(f"  Groq error: {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                return f"[SYNTHESIS ERROR: {e}]"


# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

def build_variants():
    """Return ordered dict of all 8 variants."""
    default_user = "Context:\n{context}\n\nQuestion: {query}\n\nPlease provide a clear, well-cited answer based on the context above."
    simple_user = "Sources:\n{context}\n\nQuestion: {query}\n\nAnswer concisely with citations."

    return {
        "A_baseline": {
            "desc": "Current production prompt, temp=0.7",
            "system": SYSTEM_PROMPT_A,
            "user": USER_PROMPT_A,
            "format": format_context_plain,
            "temp": 0.7,
        },
        "B_antimerge": {
            "desc": "Anti-merge prompt + chunk separators, temp=0.7",
            "system": SYSTEM_PROMPT_B,
            "user": default_user,
            "format": format_context_separated,
            "temp": 0.7,
        },
        "C_anti+low_t": {
            "desc": "Anti-merge prompt + chunk separators, temp=0.1",
            "system": SYSTEM_PROMPT_B,
            "user": default_user,
            "format": format_context_separated,
            "temp": 0.1,
        },
        "D_princeton": {
            "desc": "Princeton ALCE: per-sentence cite, min subset, temp=0.7",
            "system": SYSTEM_PROMPT_D,
            "user": simple_user,
            "format": format_context_plain,
            "temp": 0.7,
        },
        "E_llamaindx": {
            "desc": "LlamaIndex: 'not prior knowledge' double ban, temp=0.7",
            "system": SYSTEM_PROMPT_E,
            "user": USER_PROMPT_E,
            "format": format_context_plain,
            "temp": 0.7,
        },
        "F_microsoft": {
            "desc": "Microsoft Azure: 3 rules + don't change facts, temp=0.7",
            "system": SYSTEM_PROMPT_F,
            "user": simple_user,
            "format": format_context_plain,
            "temp": 0.7,
        },
        "G_vectara": {
            "desc": "Vectara: minimal 'do not infer', temp=0.7",
            "system": SYSTEM_PROMPT_G,
            "user": simple_user,
            "format": format_context_plain,
            "temp": 0.7,
        },
        "H_combined": {
            "desc": "Combined best: all top techniques merged, temp=0.3",
            "system": SYSTEM_PROMPT_H,
            "user": USER_PROMPT_H,
            "format": format_context_quoted,
            "temp": 0.3,
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Faithfulness A/B benchmark — 8 variants")
    parser.add_argument("--checkpoint", default="../../ragas_checkpoint_prod.json", help="Path to checkpoint JSON")
    parser.add_argument("--samples", type=int, default=50, help="Number of samples to test")
    parser.add_argument("--source", choices=["squad", "custom", "all"], default="squad",
                        help="Sample source: squad (default), custom, or all")
    args = parser.parse_args()

    # Validate API key
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("ERROR: GROQ_API_KEY not set")
        sys.exit(1)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    with open(args.checkpoint) as f:
        data = json.load(f)

    all_samples = data.get("ragas_samples", data.get("samples", []))
    if args.source == "squad":
        filtered = [s for s in all_samples if s.get("source") in ("squad", "squad_v2")]
    elif args.source == "custom":
        filtered = [s for s in all_samples if s.get("source", "custom") == "custom"]
    else:
        filtered = [s for s in all_samples if s.get("status", "OK") == "OK"]
    # Only keep samples with contexts and ground truth
    filtered = [s for s in filtered if s.get("contexts") and s.get("ground_truth")]
    selected = filtered[:args.samples]
    print(f"Selected {len(selected)} {args.source} samples (of {len(filtered)} available)")

    # Init Groq clients
    client = Groq(api_key=api_key)
    evaluator_llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key, temperature=0.0)

    variants = build_variants()
    variant_names = list(variants.keys())
    num_variants = len(variant_names)

    results = {v: [] for v in variant_names}
    faith_scores = {v: [] for v in variant_names}
    total = len(selected)
    report_every = 10

    print(f"\n{'='*70}")
    print(f"Synthesizing + evaluating {total} samples × {num_variants} variants = {total * num_variants} calls")
    print(f"Reporting every {report_every} samples")
    print(f"{'='*70}")
    for vname, vcfg in variants.items():
        print(f"  {vname:<15} {vcfg['desc']}")
    print()

    start_time = time.time()

    for i, sample in enumerate(selected):
        question = sample["question"]
        contexts = sample["contexts"]
        gt = sample.get("ground_truth", "")
        print(f"[{i+1}/{total}] {question[:80]}...")

        for vname in variant_names:
            vcfg = variants[vname]
            ctx_text = vcfg["format"](contexts)
            user_msg = vcfg["user"].replace("{context}", ctx_text).replace("{query}", question)
            answer = synthesize(client, vcfg["system"], user_msg, vcfg["temp"])
            results[vname].append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": gt,
            })
            time.sleep(0.2)  # rate limit

        # Every report_every samples: synthesis stats + RAGAS eval
        if (i + 1) % report_every == 0 or (i + 1) == total:
            batch_start = len(faith_scores[variant_names[0]])
            batch_end = i + 1
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed * 60 if elapsed > 0 else 0
            eta_min = (total - i - 1) / rate if rate > 0 else 0

            # Synthesis stats
            print(f"\n  --- Step {i+1}/{total} ({elapsed:.0f}s elapsed, {rate:.1f} samples/min, ETA {eta_min:.0f}min) ---")
            print(f"  {'Variant':<15} {'Avg chars':>10}")
            for vname in variant_names:
                batch_answers = results[vname][batch_start:batch_end]
                avg_len = sum(len(r["answer"]) for r in batch_answers) / len(batch_answers)
                print(f"  {vname:<15} {avg_len:>10.0f}")

            # RAGAS faithfulness eval on this batch
            print(f"\n  Evaluating faithfulness for samples {batch_start+1}-{batch_end}...")
            for vname in variant_names:
                batch_data = results[vname][batch_start:batch_end]
                ragas_samples = []
                for s in batch_data:
                    ragas_samples.append(SingleTurnSample(
                        user_input=s["question"],
                        response=s["answer"],
                        retrieved_contexts=s["contexts"],
                        reference=s.get("ground_truth", ""),
                    ))
                batch_dataset = EvaluationDataset(samples=ragas_samples)
                for attempt in range(3):
                    try:
                        result = evaluate(
                            dataset=batch_dataset,
                            metrics=[Faithfulness()],
                            llm=evaluator_llm,
                            show_progress=False,
                        )
                        df = result.to_pandas()
                        scores = df["faithfulness"].tolist()
                        faith_scores[vname].extend(scores)
                        break
                    except Exception as e:
                        if attempt < 2:
                            wait = 3 * (attempt + 1)
                            print(f"    RAGAS error ({vname}): {e}, retrying in {wait}s...")
                            time.sleep(wait)
                        else:
                            print(f"    RAGAS failed ({vname}): {e}")
                            faith_scores[vname].extend([float("nan")] * len(ragas_samples))
                time.sleep(0.3)

            # Rolling scores table
            def _safe_mean(vals):
                valid = [v for v in vals if v == v]
                return sum(valid) / len(valid) if valid else float("nan")

            print(f"\n  {'Variant':<15} {'Batch':>8} {'Running':>8} {'Delta':>8} {'NaN':>5}")
            print(f"  {'-'*48}")
            baseline_running = _safe_mean(faith_scores["A_baseline"])
            for vname in variant_names:
                batch_scores = faith_scores[vname][batch_start:batch_end]
                batch_mean = _safe_mean(batch_scores)
                running_mean = _safe_mean(faith_scores[vname])
                delta = running_mean - baseline_running
                nan_count = sum(1 for v in faith_scores[vname] if v != v)
                sign = "+" if delta > 0 else ""
                print(f"  {vname:<15} {batch_mean:>8.3f} {running_mean:>8.3f} {sign + f'{delta:.3f}':>8} {nan_count:>5}")
            print()

    # ---------------------------------------------------------------------------
    # Final Results
    # ---------------------------------------------------------------------------
    total_elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"FINAL RESULTS — Faithfulness Benchmark ({total} SQuAD samples, {total_elapsed:.0f}s)")
    print(f"{'='*70}\n")

    def safe_mean(vals):
        valid = [v for v in vals if v == v]
        return sum(valid) / len(valid) if valid else float("nan")

    def safe_count_nan(vals):
        return sum(1 for v in vals if v != v)

    baseline_mean = safe_mean(faith_scores["A_baseline"])

    # Ranked by faithfulness
    ranked = sorted(variant_names, key=lambda v: safe_mean(faith_scores[v]), reverse=True)

    print(f"{'Rank':<5} {'Variant':<15} {'Faith':>8} {'Delta':>8} {'NaN':>5} {'Avg chars':>10} {'Description'}")
    print(f"{'-'*95}")
    for rank, vname in enumerate(ranked, 1):
        mean = safe_mean(faith_scores[vname])
        delta = mean - baseline_mean
        nan_count = safe_count_nan(faith_scores[vname])
        avg_chars = sum(len(r["answer"]) for r in results[vname]) / total
        desc = variants[vname]["desc"]
        sign = "+" if delta > 0 else ""
        marker = " <-- BASELINE" if vname == "A_baseline" else ""
        print(f"#{rank:<4} {vname:<15} {mean:>8.4f} {sign + f'{delta:.4f}':>8} {nan_count:>5} {avg_chars:>10.0f} {desc}{marker}")

    # Per-sample comparison: best variant vs baseline
    best_variant = ranked[0]
    if best_variant != "A_baseline":
        print(f"\n{'='*70}")
        print(f"Per-sample deltas ({best_variant} vs A_baseline)")
        print(f"{'='*70}\n")

        deltas = []
        for i in range(total):
            a_score = faith_scores["A_baseline"][i]
            v_score = faith_scores[best_variant][i]
            if a_score == a_score and v_score == v_score:
                deltas.append((i, a_score, v_score, v_score - a_score, selected[i]["question"][:60]))

        deltas.sort(key=lambda x: x[3])

        improved = sum(1 for _, _, _, d, _ in deltas if d > 0.01)
        degraded = sum(1 for _, _, _, d, _ in deltas if d < -0.01)
        unchanged = len(deltas) - improved - degraded
        print(f"  Improved: {improved}  |  Degraded: {degraded}  |  Unchanged: {unchanged}")

        print(f"\n  WORST degradations:")
        for idx, a, v, d, q in deltas[:5]:
            print(f"    [{idx}] A={a:.3f} Best={v:.3f} delta={d:+.3f}  {q}")

        print(f"\n  BEST improvements:")
        for idx, a, v, d, q in deltas[-5:][::-1]:
            print(f"    [{idx}] A={a:.3f} Best={v:.3f} delta={d:+.3f}  {q}")

    # ---------------------------------------------------------------------------
    # Save results
    # ---------------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outfile = f"faithfulness_8way_{timestamp}.json"
    output = {
        "timestamp": timestamp,
        "num_samples": total,
        "num_variants": num_variants,
        "source": args.source,
        "total_elapsed_s": round(total_elapsed, 1),
        "ranking": ranked,
        "variants": {},
    }
    for vname in variant_names:
        mean = safe_mean(faith_scores[vname])
        avg_chars = sum(len(r["answer"]) for r in results[vname]) / total
        output["variants"][vname] = {
            "description": variants[vname]["desc"],
            "temperature": variants[vname]["temp"],
            "faithfulness_mean": round(mean, 4),
            "avg_answer_chars": round(avg_chars, 1),
            "faithfulness_scores": [round(s, 4) if s == s else None for s in faith_scores[vname]],
            "nan_count": safe_count_nan(faith_scores[vname]),
            "samples": [{"question": r["question"], "answer": r["answer"][:500]} for r in results[vname]],
        }

    with open(outfile, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {outfile}")


if __name__ == "__main__":
    main()
