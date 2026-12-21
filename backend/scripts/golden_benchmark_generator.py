#!/usr/bin/env python3
"""
Golden Benchmark Generator — Creates a frozen 500-question benchmark set
from 3 industry-standard academic datasets.

Datasets (all verified to include matching source documents):
  1. SQuAD v2 (answerable + unanswerable) — single-doc factual + refusal
  2. HotpotQA (bridge + comparison) — multi-hop reasoning with supporting facts
  3. MultiHop-RAG — cross-doc retrieval at scale (609 news articles)
  + Built-in custom docs (5 domains × 10 factual + 5 analytical)

Output:
  golden_benchmark_500.json — frozen QA pairs with metadata
  golden_benchmark_docs.json — documents to upload (deduped)

Usage:
  pip install datasets
  python3 backend/scripts/golden_benchmark_generator.py
  python3 backend/scripts/golden_benchmark_generator.py --output-dir backend/scripts/
"""

import json
import hashlib
import random
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("GoldenGenerator")

SEED = 42
VERSION = "1.0"

# ─────────────────────────────────────────────────────────────
# Built-in custom QA pairs (from ragas_benchmark.py)
# Import inline to avoid path issues
# ─────────────────────────────────────────────────────────────

CUSTOM_ANALYTICAL_QA = [
    {"doc_id": "solar_system", "question": "How does Venus's retrograde rotation affect its day-night cycle compared to Earth?",
     "ground_truth": "Venus rotates in the opposite direction to most planets (retrograde rotation), and a day on Venus (243 Earth days) is longer than its year (225 Earth days). This means the Sun rises in the west and sets in the east, unlike Earth."},
    {"doc_id": "solar_system", "question": "Why is Mercury not the hottest planet despite being closest to the Sun?",
     "ground_truth": "Despite being closest to the Sun, Mercury is not the hottest planet because it has no atmosphere to trap heat. Venus holds that distinction due to a runaway greenhouse effect from its thick atmosphere of carbon dioxide, reaching 465°C."},
    {"doc_id": "solar_system", "question": "How does Saturn's density compare to water and what makes this possible?",
     "ground_truth": "Saturn's density is less than water — it would float if placed in a sufficiently large body of water. This is possible because Saturn is a gas giant composed primarily of hydrogen and helium."},
    {"doc_id": "solar_system", "question": "Why is Triton's orbit around Neptune considered unusual?",
     "ground_truth": "Triton orbits Neptune in the opposite direction (retrograde), suggesting it was captured from the Kuiper Belt rather than forming alongside Neptune."},
    {"doc_id": "solar_system", "question": "How did radar technology and code-breaking contribute to the Battle of Britain?",
     "ground_truth": "The RAF's use of radar technology and the cracking of German Enigma codes by Alan Turing's team at Bletchley Park proved decisive, allowing Britain to detect and respond to Luftwaffe attacks despite being outnumbered."},
    {"doc_id": "world_war_2", "question": "Why was the Battle of Stalingrad considered a turning point in World War II?",
     "ground_truth": "The Soviet victory at Stalingrad cost Germany approximately 800,000 casualties and marked the beginning of the German retreat from the Eastern Front, shifting the war's momentum toward the Allies."},
    {"doc_id": "world_war_2", "question": "How did the atomic bombings of Hiroshima and Nagasaki differ in their immediate casualties?",
     "ground_truth": "The bombing of Hiroshima on August 6 killed approximately 80,000 people immediately, while Nagasaki on August 9 killed approximately 40,000 immediately."},
    {"doc_id": "human_biology", "question": "How does the body's immune system distinguish between self and non-self cells?",
     "ground_truth": "White blood cells (leukocytes) identify foreign invaders through antigens on cell surfaces. The immune system learns to recognize the body's own cells during development, attacking anything that doesn't match."},
    {"doc_id": "machine_learning", "question": "Why might a random forest outperform a single decision tree?",
     "ground_truth": "Random forests reduce overfitting by training multiple decision trees on random subsets of data and features, then combining their predictions through voting. Individual trees may overfit, but their errors cancel out in aggregate."},
    {"doc_id": "machine_learning", "question": "How does gradient descent find the optimal parameters in a neural network?",
     "ground_truth": "Gradient descent iteratively adjusts model parameters in the direction that reduces the loss function. It computes the gradient (partial derivatives) of the loss with respect to each parameter, then takes a step proportional to the learning rate in the negative gradient direction."},
    {"doc_id": "economics", "question": "Why does the Federal Reserve raise interest rates during periods of high inflation?",
     "ground_truth": "Raising interest rates makes borrowing more expensive, which reduces consumer spending and business investment. This decreased demand puts downward pressure on prices, helping to control inflation."},
    {"doc_id": "economics", "question": "How does GDP differ from GDP per capita as a measure of economic wellbeing?",
     "ground_truth": "GDP measures total economic output of a country, while GDP per capita divides that by population. A country can have high GDP but low GDP per capita if its population is large, meaning individual living standards may be lower than the headline number suggests."},
    {"doc_id": "economics", "question": "Why do economists consider deflation potentially more dangerous than moderate inflation?",
     "ground_truth": "Deflation (falling prices) can lead to a deflationary spiral where consumers delay purchases expecting lower prices, reducing demand, causing businesses to cut production and jobs, further reducing demand. Moderate inflation encourages spending and investment."},
    {"doc_id": "human_biology", "question": "How do red blood cells differ from most other human cells?",
     "ground_truth": "Red blood cells (erythrocytes) are unique because they lack a nucleus when mature, giving them more space to carry hemoglobin for oxygen transport. They have a biconcave disc shape and a lifespan of about 120 days."},
    {"doc_id": "human_biology", "question": "Why is the liver considered essential for metabolism?",
     "ground_truth": "The liver processes nutrients absorbed from the digestive system, detoxifies harmful substances, produces bile for fat digestion, stores glycogen for energy, and synthesizes proteins needed for blood clotting and other functions."},
    {"doc_id": "human_biology", "question": "How does the nervous system transmit signals between neurons?",
     "ground_truth": "Neurons transmit signals as electrical impulses along axons. At synapses, the electrical signal triggers release of neurotransmitters (chemical messengers) that cross the synaptic gap and bind to receptors on the next neuron, continuing the signal."},
    {"doc_id": "world_war_2", "question": "How did Operation Barbarossa's initial success turn into a strategic failure for Germany?",
     "ground_truth": "Operation Barbarossa was initially successful with rapid advances, but the invasion stalled due to harsh Russian winter, overextended supply lines, and fierce Soviet resistance. The Battle of Stalingrad became a turning point with approximately 800,000 German casualties."},
    {"doc_id": "world_war_2", "question": "Why was D-Day significant beyond its military objectives?",
     "ground_truth": "D-Day (June 6, 1944) was the largest seaborne invasion in history with over 156,000 troops. Beyond liberating Western Europe, it opened a second front that forced Germany to fight on two fronts simultaneously, accelerating the war's end."},
    {"doc_id": "machine_learning", "question": "How does overfitting differ from underfitting in machine learning?",
     "ground_truth": "Overfitting occurs when a model learns noise in training data and performs poorly on new data (high variance, low bias). Underfitting occurs when a model is too simple to capture underlying patterns (high bias, low variance). The goal is to find the right balance."},
    {"doc_id": "machine_learning", "question": "Why are convolutional neural networks particularly effective for image recognition?",
     "ground_truth": "CNNs use convolutional layers that apply filters to detect local patterns (edges, textures) and pooling layers that reduce spatial dimensions. This hierarchical feature extraction — from simple edges to complex objects — mirrors how the visual cortex processes images."},
    {"doc_id": "solar_system", "question": "How does Jupiter's mass influence the Solar System?",
     "ground_truth": "Jupiter's mass is 318 times that of Earth, making it the largest planet. Its enormous gravity influences asteroid trajectories, may have prevented a planet from forming in the asteroid belt, and acts as a cosmic shield by deflecting some comets away from the inner Solar System."},
    {"doc_id": "economics", "question": "How do supply and demand interact to determine market prices?",
     "ground_truth": "When demand exceeds supply, prices rise as buyers compete for limited goods. When supply exceeds demand, prices fall as sellers compete for buyers. The equilibrium price is where supply equals demand, and both producers and consumers are satisfied."},
    {"doc_id": "economics", "question": "Why might a country choose to run a trade deficit?",
     "ground_truth": "A trade deficit means a country imports more than it exports. This can indicate strong consumer demand and a growing economy where citizens can afford foreign goods. It can also reflect capital inflows from foreign investors who see the country as a good investment destination."},
    {"doc_id": "human_biology", "question": "How does the digestive system break down food for nutrient absorption?",
     "ground_truth": "Digestion begins with mechanical breakdown in the mouth. The stomach uses hydrochloric acid and enzymes for chemical digestion. The small intestine (about 6 meters) is where most nutrient absorption occurs through villi. The large intestine absorbs water and forms waste."},
    {"doc_id": "world_war_2", "question": "How did the Nuremberg Trials establish new principles in international law?",
     "ground_truth": "The Nuremberg Trials (1945-1946) prosecuted Nazi leaders for war crimes and crimes against humanity. They established that following orders is not a defense for atrocities, and that individuals — not just states — can be held accountable under international law."},
]


def load_squad_v2(rng: random.Random, n_answerable: int = 100, n_unanswerable: int = 25) -> tuple[list, list]:
    """Load SQuAD v2 and sample answerable + unanswerable questions with their context docs."""
    from datasets import load_dataset

    log.info(f"Loading SQuAD v2 validation set...")
    ds = load_dataset("rajpurkar/squad_v2", split="validation")
    log.info(f"  Total examples: {len(ds)}")

    answerable = [ex for ex in ds if len(ex["answers"]["text"]) > 0]
    unanswerable = [ex for ex in ds if len(ex["answers"]["text"]) == 0]
    log.info(f"  Answerable: {len(answerable)}, Unanswerable: {len(unanswerable)}")

    # Group answerable by article title for balanced sampling
    by_title: Dict[str, List] = {}
    for ex in answerable:
        by_title.setdefault(ex["title"], []).append(ex)

    sorted_articles = sorted(by_title.items(), key=lambda x: len(x[1]), reverse=True)
    n_articles = min(20, len(sorted_articles))
    per_article = max(3, n_answerable // n_articles)

    sampled_answerable = []
    for title, examples in sorted_articles:
        if len(sampled_answerable) >= n_answerable:
            break
        take = min(per_article, len(examples), n_answerable - len(sampled_answerable))
        sampled_answerable.extend(rng.sample(examples, take))

    sampled_unanswerable = rng.sample(unanswerable, min(n_unanswerable, len(unanswerable)))

    log.info(f"  Sampled: {len(sampled_answerable)} answerable from {n_articles} articles, {len(sampled_unanswerable)} unanswerable")

    # Build QA pairs
    qa_pairs = []
    docs: Dict[str, Dict] = {}  # title → doc

    for ex in sampled_answerable:
        title = ex["title"]
        qa_pairs.append({
            "id": f"squad_ans_{len(qa_pairs):03d}",
            "question": ex["question"],
            "ground_truth": ex["answers"]["text"][0],
            "dataset": "squad_answerable",
            "question_type": "factual",
            "is_answerable": True,
            "source_doc_title": title,
            "supporting_facts": None,
            "evidence_titles": None,
            "metadata": {"squad_id": ex["id"]},
        })
        if title not in docs:
            docs[title] = {
                "id": f"golden_squad_{title.lower().replace(' ', '_')[:50]}",
                "title": title,
                "content": ex["context"],
                "source_dataset": "squad_v2",
            }
        else:
            # Append additional context paragraphs from same article
            if ex["context"] not in docs[title]["content"]:
                docs[title]["content"] += "\n\n" + ex["context"]

    for ex in sampled_unanswerable:
        title = ex["title"]
        qa_pairs.append({
            "id": f"squad_unans_{len(qa_pairs):03d}",
            "question": ex["question"],
            "ground_truth": "",
            "dataset": "squad_unanswerable",
            "question_type": "unanswerable",
            "is_answerable": False,
            "source_doc_title": title,
            "supporting_facts": None,
            "evidence_titles": None,
            "metadata": {"squad_id": ex["id"]},
        })
        if title not in docs:
            docs[title] = {
                "id": f"golden_squad_{title.lower().replace(' ', '_')[:50]}",
                "title": title,
                "content": ex["context"],
                "source_dataset": "squad_v2",
            }

    return qa_pairs, list(docs.values())


def load_hotpotqa(rng: random.Random, n_bridge: int = 100, n_comparison: int = 75) -> tuple[list, list]:
    """Load HotpotQA distractor and sample bridge + comparison questions with context paragraphs."""
    from datasets import load_dataset

    log.info(f"Loading HotpotQA (distractor) validation set...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    log.info(f"  Total examples: {len(ds)}")

    bridge = [ex for ex in ds if ex["type"] == "bridge"]
    comparison = [ex for ex in ds if ex["type"] == "comparison"]
    log.info(f"  Bridge: {len(bridge)}, Comparison: {len(comparison)}")

    sampled_bridge = rng.sample(bridge, min(n_bridge, len(bridge)))
    sampled_comparison = rng.sample(comparison, min(n_comparison, len(comparison)))

    log.info(f"  Sampled: {len(sampled_bridge)} bridge, {len(sampled_comparison)} comparison")

    qa_pairs = []
    docs: Dict[str, Dict] = {}  # title → doc (deduped across questions)

    for subset, dataset_name, qtype in [
        (sampled_bridge, "hotpotqa_bridge", "bridge"),
        (sampled_comparison, "hotpotqa_comparison", "comparison"),
    ]:
        for ex in subset:
            # Build supporting facts
            sf_titles = ex["supporting_facts"]["title"]
            sf_sent_ids = ex["supporting_facts"]["sent_id"]
            supporting_facts = [
                {"title": t, "sent_id": s}
                for t, s in zip(sf_titles, sf_sent_ids)
            ]

            qa_pairs.append({
                "id": f"hotpot_{qtype}_{len(qa_pairs):03d}",
                "question": ex["question"],
                "ground_truth": ex["answer"],
                "dataset": dataset_name,
                "question_type": qtype,
                "is_answerable": True,
                "source_doc_title": None,
                "supporting_facts": supporting_facts,
                "evidence_titles": list(set(sf_titles)),
                "metadata": {"hotpot_id": ex["id"], "level": ex["level"]},
            })

            # Extract all 10 context paragraphs as documents
            ctx_titles = ex["context"]["title"]
            ctx_sentences = ex["context"]["sentences"]
            for title, sentences in zip(ctx_titles, ctx_sentences):
                if title not in docs:
                    content = " ".join(sentences)
                    docs[title] = {
                        "id": f"golden_hotpot_{title.lower().replace(' ', '_')[:50]}",
                        "title": title,
                        "content": content,
                        "source_dataset": "hotpotqa",
                    }

    return qa_pairs, list(docs.values())


def load_multihop_rag(rng: random.Random, n_per_type: int = 25) -> tuple[list, list]:
    """Load MultiHop-RAG and sample balanced by question type. Docs already uploaded separately."""
    from datasets import load_dataset

    log.info(f"Loading MultiHop-RAG queries...")
    queries = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")
    log.info(f"  Total queries: {len(queries)}")

    by_type: Dict[str, List] = {}
    for q in queries:
        by_type.setdefault(q["question_type"], []).append(q)

    log.info(f"  Types: {', '.join(f'{k}={len(v)}' for k, v in sorted(by_type.items()))}")

    qa_pairs = []
    for qtype in sorted(by_type.keys()):
        pool = by_type[qtype]
        take = min(n_per_type, len(pool))
        sampled = rng.sample(pool, take)

        for q in sampled:
            evidence_titles = [e["title"] for e in q["evidence_list"]] if q.get("evidence_list") else []
            is_null = qtype == "null_query"

            qa_pairs.append({
                "id": f"multihop_{qtype}_{len(qa_pairs):03d}",
                "question": q["query"],
                "ground_truth": q["answer"],
                "dataset": "multihop_null" if is_null else "multihop_rag",
                "question_type": qtype,
                "is_answerable": not is_null,
                "source_doc_title": None,
                "supporting_facts": None,
                "evidence_titles": evidence_titles,
                "metadata": {},
            })

    log.info(f"  Sampled: {len(qa_pairs)} queries ({n_per_type} per type)")

    # MultiHop-RAG docs are uploaded separately (609 articles)
    # Return empty docs list — they're managed by the benchmark script
    return qa_pairs, []


def build_custom_qa() -> tuple[list, list]:
    """Build custom QA pairs from built-in benchmark documents."""
    # Import the built-in QA pairs and documents
    sys.path.insert(0, str(Path(__file__).parent))
    from ragas_benchmark import BENCHMARK_DOCUMENTS, BENCHMARK_QA_PAIRS

    qa_pairs = []
    for qa in BENCHMARK_QA_PAIRS:
        qa_pairs.append({
            "id": f"custom_fact_{len(qa_pairs):03d}",
            "question": qa["question"],
            "ground_truth": qa["ground_truth"],
            "dataset": "custom_factual",
            "question_type": "factual",
            "is_answerable": True,
            "source_doc_title": qa["doc_id"],
            "supporting_facts": None,
            "evidence_titles": None,
            "metadata": {"doc_id": qa["doc_id"]},
        })

    for qa in CUSTOM_ANALYTICAL_QA:
        qa_pairs.append({
            "id": f"custom_anal_{len(qa_pairs):03d}",
            "question": qa["question"],
            "ground_truth": qa["ground_truth"],
            "dataset": "custom_analytical",
            "question_type": "analytical",
            "is_answerable": True,
            "source_doc_title": qa["doc_id"],
            "supporting_facts": None,
            "evidence_titles": None,
            "metadata": {"doc_id": qa["doc_id"]},
        })

    docs = [
        {
            "id": f"golden_custom_{d['id']}",
            "title": d["title"],
            "content": d["content"],
            "source_dataset": "custom",
        }
        for d in BENCHMARK_DOCUMENTS
    ]

    return qa_pairs, docs


def main():
    parser = argparse.ArgumentParser(description="Generate Golden Benchmark Set (500 Qs)")
    parser.add_argument("--output-dir", type=str, default="backend/scripts",
                        help="Output directory for JSON files")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"=== Golden Benchmark Generator v{VERSION} ===")
    log.info(f"Seed: {args.seed}")
    log.info(f"Output: {output_dir}")
    log.info("")

    all_qa: List[Dict] = []
    all_docs: List[Dict] = []
    dataset_meta: Dict[str, Dict] = {}

    # 1. Custom (built-in) — 50 factual + 13 analytical = 63
    log.info("─── Loading Custom QA ───")
    custom_qa, custom_docs = build_custom_qa()
    all_qa.extend(custom_qa)
    all_docs.extend(custom_docs)
    factual_count = sum(1 for q in custom_qa if q["dataset"] == "custom_factual")
    analytical_count = sum(1 for q in custom_qa if q["dataset"] == "custom_analytical")
    dataset_meta["custom_factual"] = {"count": factual_count, "source": "built-in"}
    dataset_meta["custom_analytical"] = {"count": analytical_count, "source": "built-in"}
    log.info(f"  → {factual_count} factual + {analytical_count} analytical")

    # 2. SQuAD v2 — 100 answerable + 25 unanswerable = 125
    log.info("─── Loading SQuAD v2 ───")
    squad_qa, squad_docs = load_squad_v2(rng, n_answerable=100, n_unanswerable=25)
    all_qa.extend(squad_qa)
    all_docs.extend(squad_docs)
    ans_count = sum(1 for q in squad_qa if q["dataset"] == "squad_answerable")
    unans_count = sum(1 for q in squad_qa if q["dataset"] == "squad_unanswerable")
    dataset_meta["squad_answerable"] = {"count": ans_count, "hf_dataset": "rajpurkar/squad_v2"}
    dataset_meta["squad_unanswerable"] = {"count": unans_count, "hf_dataset": "rajpurkar/squad_v2"}
    log.info(f"  → {ans_count} answerable + {unans_count} unanswerable, {len(squad_docs)} docs")

    # 3. HotpotQA — 100 bridge + 75 comparison = 175
    log.info("─── Loading HotpotQA ───")
    hotpot_qa, hotpot_docs = load_hotpotqa(rng, n_bridge=100, n_comparison=75)
    all_qa.extend(hotpot_qa)
    all_docs.extend(hotpot_docs)
    bridge_count = sum(1 for q in hotpot_qa if q["dataset"] == "hotpotqa_bridge")
    comp_count = sum(1 for q in hotpot_qa if q["dataset"] == "hotpotqa_comparison")
    dataset_meta["hotpotqa_bridge"] = {"count": bridge_count, "hf_dataset": "hotpotqa/hotpot_qa"}
    dataset_meta["hotpotqa_comparison"] = {"count": comp_count, "hf_dataset": "hotpotqa/hotpot_qa"}
    log.info(f"  → {bridge_count} bridge + {comp_count} comparison, {len(hotpot_docs)} docs")

    # 4. MultiHop-RAG — 25 per type × 4 = 100 (+ 25 null separate)
    log.info("─── Loading MultiHop-RAG ───")
    multihop_qa, multihop_docs = load_multihop_rag(rng, n_per_type=33)
    all_qa.extend(multihop_qa)
    all_docs.extend(multihop_docs)
    mh_count = sum(1 for q in multihop_qa if q["dataset"] == "multihop_rag")
    null_count = sum(1 for q in multihop_qa if q["dataset"] == "multihop_null")
    dataset_meta["multihop_rag"] = {"count": mh_count, "hf_dataset": "yixuantt/MultiHopRAG"}
    dataset_meta["multihop_null"] = {"count": null_count, "hf_dataset": "yixuantt/MultiHopRAG"}
    log.info(f"  → {mh_count} answerable + {null_count} null, docs managed separately (609 articles)")

    # ─── Summary ───
    log.info("")
    log.info(f"=== TOTAL: {len(all_qa)} questions, {len(all_docs)} documents ===")
    log.info("")
    for ds_name, meta in sorted(dataset_meta.items()):
        log.info(f"  {ds_name}: {meta['count']} Qs")

    # ─── Reassign sequential IDs ───
    for i, qa in enumerate(all_qa):
        qa["id"] = f"golden_{i+1:03d}"

    # ─── Build golden JSON ───
    golden = {
        "version": VERSION,
        "created": datetime.now().isoformat()[:10],
        "seed": args.seed,
        "total": len(all_qa),
        "datasets": dataset_meta,
        "questions": all_qa,
    }

    # Compute file hash for reproducibility verification
    golden_json = json.dumps(golden, indent=2, ensure_ascii=False, default=str)
    golden_hash = hashlib.sha256(golden_json.encode()).hexdigest()[:16]
    golden["file_hash"] = golden_hash

    qa_path = output_dir / "golden_benchmark_500.json"
    with open(qa_path, "w") as f:
        json.dump(golden, f, indent=2, ensure_ascii=False, default=str)
    log.info(f"Saved: {qa_path} ({len(golden_json)} bytes, hash={golden_hash})")

    # ─── Build docs JSON ───
    # Add question references to each doc
    doc_to_qs: Dict[str, List[str]] = {}
    for qa in all_qa:
        doc_title = qa.get("source_doc_title")
        if doc_title:
            doc_to_qs.setdefault(doc_title, []).append(qa["id"])
        for ev in qa.get("evidence_titles") or []:
            doc_to_qs.setdefault(ev, []).append(qa["id"])
        for sf in qa.get("supporting_facts") or []:
            doc_to_qs.setdefault(sf["title"], []).append(qa["id"])

    for doc in all_docs:
        doc["questions_referencing"] = list(set(doc_to_qs.get(doc["title"], [])))

    docs_data = {
        "version": VERSION,
        "created": datetime.now().isoformat()[:10],
        "total": len(all_docs),
        "documents": all_docs,
    }

    docs_path = output_dir / "golden_benchmark_docs.json"
    docs_json = json.dumps(docs_data, indent=2, ensure_ascii=False, default=str)
    with open(docs_path, "w") as f:
        f.write(docs_json)
    log.info(f"Saved: {docs_path} ({len(docs_json)} bytes, {len(all_docs)} docs)")

    # ─── Final summary ───
    log.info("")
    log.info("=" * 60)
    log.info(f"  GOLDEN BENCHMARK GENERATED")
    log.info(f"  Questions: {len(all_qa)}")
    log.info(f"  Documents: {len(all_docs)} (+ 609 MultiHop-RAG managed separately)")
    log.info(f"  QA file:   {qa_path}")
    log.info(f"  Docs file: {docs_path}")
    log.info(f"  Hash:      {golden_hash}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
