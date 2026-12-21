#!/usr/bin/env python3
"""
Train a 4-class query complexity classifier using sentence embeddings + sklearn.

Approach: sentence-transformers encodes queries → LogisticRegression/SVM classifies.
Fast on CPU (<2 min), no GPU needed, ~90MB model.

Run: python3 backend/scripts/train_router_classifier.py
     python3 backend/scripts/train_router_classifier.py --sweep
"""

import os
import sys
import time
import random
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

random.seed(42)
np.random.seed(42)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

LABEL2ID = {"simple": 0, "comparison": 1, "complex": 2, "vague": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "query_complexity_4class.csv")
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "query_router")

# Golden benchmark queries (same as benchmark_router.py)
GOLDEN_QUERIES: List[Tuple[str, str]] = [
    ("What is machine learning?", "simple"),
    ("Who is Alan Turing?", "simple"),
    ("When was Python created?", "simple"),
    ("Where is the headquarters located?", "simple"),
    ("How much did Q1 revenue increase?", "simple"),
    ("How many employees are listed?", "simple"),
    ("What was the dividend pay out?", "simple"),
    ("What were the total earnings?", "simple"),
    ("What was the 1b qualified dividends?", "simple"),
    ("Who was the CEO in 2023?", "simple"),
    ("Where was the company incorporated?", "simple"),
    ("When did the merger complete?", "simple"),
    ("What is box 1a on the 1099?", "simple"),
    ("What was the gross income?", "simple"),
    ("How much was the tax withholding?", "simple"),
    ("What is the total distribution amount?", "simple"),
    ("What was the interest rate?", "simple"),
    ("Show me the balance sheet totals", "simple"),
    ("List all the authors", "simple"),
    ("Name the key findings", "simple"),
    ("Find the executive summary", "simple"),
    ("Tell me about the methodology", "simple"),
    ("Give me the conclusion", "simple"),
    ("Summarize the key points", "simple"),
    ("What does the report say about costs?", "simple"),
    ("Compare Q1 and Q2 revenue", "comparison"),
    ("What are the differences between plan A and plan B?", "comparison"),
    ("Pros and cons of the proposed approach", "comparison"),
    ("Which option is better for cost reduction?", "comparison"),
    ("Evaluate the strengths and weaknesses", "comparison"),
    ("What are the tradeoffs between speed and accuracy?", "comparison"),
    ("How did the Industrial Revolution lead to urbanization?", "complex"),
    ("Why did revenue decline in Q3?", "complex"),
    ("Explain how the algorithm works step by step", "complex"),
    ("What caused the system failure?", "complex"),
    ("How does inflation impact bond yields?", "complex"),
    ("Why is the error rate increasing over time?", "complex"),
    ("Explain the relationship between X and Y", "complex"),
    ("it", "vague"),
    ("AI", "vague"),
    ("tell me more", "vague"),
    ("what about that thing", "vague"),
    ("can you help with this", "vague"),
    ("What was the impact on revenue?", "complex"),
    ("How did they calculate the dividend?", "complex"),
    ("What is the difference between A and B?", "comparison"),
    ("What factors led to the decision?", "complex"),
    ("What are the types of investments mentioned?", "simple"),
    ("How long did the project take?", "simple"),
    ("What is the outlook for next quarter?", "simple"),
]


def train_embedding_classifier(
    data_path: str,
    output_dir: str,
    encoder_name: str = "all-MiniLM-L6-v2",
    classifier_type: str = "logistic",
    n_train: int = 0,
) -> Dict:
    """Train sentence embedding + sklearn classifier.

    Args:
        n_train: Max training samples (0 = use all)
        classifier_type: 'logistic' or 'svm'
    """
    from sentence_transformers import SentenceTransformer
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    print(f"\n{'=' * 60}")
    print(f"  Training: {encoder_name} + {classifier_type}")
    print(f"{'=' * 60}")

    # Load data
    df = pd.read_csv(data_path)
    df["label_id"] = df["label"].map(LABEL2ID)

    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.1, stratify=df["label"], random_state=42,
    )

    if n_train > 0:
        # Subsample train set (balanced)
        parts = []
        per_class = n_train // len(LABEL2ID)
        for label in LABEL2ID:
            class_df = train_df[train_df["label"] == label]
            parts.append(class_df.sample(min(len(class_df), per_class), random_state=42))
        train_df = pd.concat(parts, ignore_index=True)

    print(f"  Train: {len(train_df)} / Val: {len(val_df)}")

    # Encode with sentence-transformers
    print(f"  Loading encoder: {encoder_name}...")
    encoder = SentenceTransformer(encoder_name)

    print(f"  Encoding train set...")
    t0 = time.perf_counter()
    X_train = encoder.encode(train_df["question"].tolist(), show_progress_bar=True, batch_size=128)
    encode_train_time = time.perf_counter() - t0

    print(f"  Encoding val set...")
    X_val = encoder.encode(val_df["question"].tolist(), show_progress_bar=True, batch_size=128)

    y_train = train_df["label_id"].values
    y_val = val_df["label_id"].values

    # Train classifier
    print(f"  Training {classifier_type}...")
    t0 = time.perf_counter()
    if classifier_type == "logistic":
        clf = LogisticRegression(max_iter=1000, C=10.0, random_state=42)
    else:
        clf = LinearSVC(max_iter=2000, C=1.0, random_state=42)
    clf.fit(X_train, y_train)
    clf_train_time = time.perf_counter() - t0

    # Evaluate
    y_pred = clf.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average="macro")

    print(f"\n  Results:")
    print(f"    accuracy:       {accuracy:.4f}")
    print(f"    f1_macro:       {f1:.4f}")
    print(f"    encode_time:    {encode_train_time:.1f}s")
    print(f"    clf_train_time: {clf_train_time:.1f}s")

    print(f"\n  Classification Report:")
    print(classification_report(
        y_val, y_pred,
        target_names=list(LABEL2ID.keys()),
        digits=4,
    ))

    # Save
    model_dir = os.path.join(output_dir, f"{encoder_name.replace('/', '_')}_{classifier_type}")
    os.makedirs(model_dir, exist_ok=True)

    with open(os.path.join(model_dir, "classifier.pkl"), "wb") as f:
        pickle.dump(clf, f)
    with open(os.path.join(model_dir, "config.pkl"), "wb") as f:
        pickle.dump({
            "encoder_name": encoder_name,
            "classifier_type": classifier_type,
            "label2id": LABEL2ID,
            "id2label": ID2LABEL,
        }, f)

    print(f"  Saved to: {model_dir}")

    # Golden benchmark
    print(f"\n  Golden benchmark ({len(GOLDEN_QUERIES)} queries):")
    golden_texts = [q for q, _ in GOLDEN_QUERIES]
    golden_labels = [LABEL2ID[l] for _, l in GOLDEN_QUERIES]

    X_golden = encoder.encode(golden_texts, batch_size=128)

    latencies = []
    correct = 0
    for i, (q, expected) in enumerate(GOLDEN_QUERIES):
        t0 = time.perf_counter()
        pred = clf.predict(X_golden[i:i+1])[0]
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)

        pred_label = ID2LABEL[pred]
        ok = pred_label == expected
        if ok:
            correct += 1

    golden_accuracy = correct / len(GOLDEN_QUERIES)
    avg_lat = np.mean(latencies)
    print(f"    Golden accuracy: {correct}/{len(GOLDEN_QUERIES)} ({golden_accuracy*100:.1f}%)")
    print(f"    Avg clf latency: {avg_lat:.2f}ms (excludes encoding)")

    # Show misclassified
    misses = []
    preds_golden = clf.predict(X_golden)
    for i, (q, expected) in enumerate(GOLDEN_QUERIES):
        pred_label = ID2LABEL[preds_golden[i]]
        if pred_label != expected:
            misses.append((q, expected, pred_label))

    if misses:
        print(f"\n    Misclassified ({len(misses)}):")
        for q, expected, pred in misses:
            print(f"      \"{q[:55]:55s}\"  expected={expected:12s} got={pred}")

    # End-to-end latency (encode + predict)
    print(f"\n  End-to-end inference test:")
    test_queries = [
        ("What was the dividend payout?", "simple"),
        ("Compare Q1 and Q2 revenue", "comparison"),
        ("Why did revenue decline in Q3?", "complex"),
        ("tell me more", "vague"),
        ("What is box 1a on the 1099?", "simple"),
    ]
    e2e_latencies = []
    for q, expected in test_queries:
        t0 = time.perf_counter()
        emb = encoder.encode([q])
        pred = clf.predict(emb)[0]
        lat = (time.perf_counter() - t0) * 1000
        e2e_latencies.append(lat)
        pred_label = ID2LABEL[pred]
        mark = "+" if pred_label == expected else "X"
        print(f"    [{mark}] [{pred_label:12s}] {lat:6.1f}ms  \"{q}\"")

    print(f"    Avg e2e latency: {np.mean(e2e_latencies):.1f}ms")

    return {
        "encoder": encoder_name,
        "classifier": classifier_type,
        "val_accuracy": accuracy,
        "val_f1_macro": f1,
        "golden_accuracy": golden_accuracy,
        "encode_time_s": encode_train_time,
        "clf_train_time_s": clf_train_time,
        "avg_clf_latency_ms": avg_lat,
        "avg_e2e_latency_ms": np.mean(e2e_latencies),
        "output_dir": model_dir,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Train query complexity classifier")
    parser.add_argument("--encoder", type=str, default="all-MiniLM-L6-v2",
                        help="Sentence-transformers encoder model")
    parser.add_argument("--classifier", type=str, default="logistic",
                        choices=["logistic", "svm"])
    parser.add_argument("--sweep", action="store_true", help="Sweep encoders and classifiers")
    parser.add_argument("--n-train", type=int, default=0, help="Max training samples (0=all)")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    data_path = os.path.abspath(args.data)
    output_dir = os.path.abspath(args.output)

    if not os.path.exists(data_path):
        print(f"Dataset not found: {data_path}")
        print("Run: python3 backend/scripts/build_router_dataset.py")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    if args.sweep:
        configs = [
            ("all-MiniLM-L6-v2", "logistic"),
            ("all-MiniLM-L6-v2", "svm"),
            ("all-mpnet-base-v2", "logistic"),
        ]
        results = []
        for enc, clf_type in configs:
            r = train_embedding_classifier(data_path, output_dir, enc, clf_type)
            results.append(r)

        print(f"\n{'=' * 60}")
        print(f"  SWEEP RESULTS")
        print(f"{'=' * 60}")
        print(f"  {'Config':40s} | {'Val Acc':>7s} | {'Golden':>7s} | {'E2E Lat':>8s}")
        print(f"  {'-' * 40}-+-{'-' * 7}-+-{'-' * 7}-+-{'-' * 8}")
        for r in results:
            name = f"{r['encoder']}+{r['classifier']}"
            print(f"  {name:40s} | {r['val_accuracy']:>6.4f} | {r['golden_accuracy']:>6.4f} | {r['avg_e2e_latency_ms']:>6.1f}ms")
    else:
        train_embedding_classifier(
            data_path, output_dir, args.encoder, args.classifier, args.n_train,
        )


if __name__ == "__main__":
    main()
