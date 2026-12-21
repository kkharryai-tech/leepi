#!/usr/bin/env python3
"""
Fine-tune NLI model for query complexity zero-shot classification.

Converts 4-class labels → NLI premise/hypothesis pairs, then fine-tunes
tasksource/deberta-small-long-nli for query complexity classification.

This approach preserves zero-shot flexibility — at inference, we score each
query against 4 hypotheses and pick the best match.

Run: python3 backend/scripts/train_router_nli.py
"""

import os
import sys
import time
import random
import numpy as np
import pandas as pd
from typing import Dict, List

random.seed(42)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Hypotheses for each class — used at both training and inference time
HYPOTHESES = {
    "simple": "This is a direct factual question asking for a specific value, name, date, or definition.",
    "comparison": "This question asks to compare, contrast, or evaluate differences between multiple things.",
    "complex": "This question requires multi-step causal reasoning or explanation of how or why something happened.",
    "vague": "This question is ambiguous, very short, or uses pronouns without clear context.",
}

DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "query_complexity_4class.csv")
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "query_router_nli")
NLI_MODEL = "tasksource/deberta-small-long-nli"


def convert_to_nli(df: pd.DataFrame) -> pd.DataFrame:
    """Convert classification dataset to NLI pairs.

    For each question:
    - 1 ENTAILMENT pair (question + correct hypothesis)
    - 1 CONTRADICTION pair (question + random wrong hypothesis)
    """
    labels = list(HYPOTHESES.keys())
    nli_rows: List[Dict] = []

    for _, row in df.iterrows():
        correct_label = row["label"]

        # Entailment pair
        nli_rows.append({
            "premise": row["question"],
            "hypothesis": HYPOTHESES[correct_label],
            "label": 0,  # entailment
        })

        # Contradiction pair (random wrong label)
        wrong_labels = [la for la in labels if la != correct_label]
        wrong_label = random.choice(wrong_labels)
        nli_rows.append({
            "premise": row["question"],
            "hypothesis": HYPOTHESES[wrong_label],
            "label": 2,  # contradiction
        })

    return pd.DataFrame(nli_rows)


def train_nli(data_path: str, output_dir: str, epochs: int = 3) -> Dict:
    """Fine-tune NLI model on query complexity pairs."""
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score

    print(f"\n{'=' * 60}")
    print(f"  Training NLI: {NLI_MODEL}")
    print(f"{'=' * 60}")

    # Load and convert data
    df = pd.read_csv(data_path)
    print(f"  Source dataset: {len(df)} samples")

    nli_df = convert_to_nli(df)
    print(f"  NLI pairs: {len(nli_df)} ({nli_df['label'].value_counts().to_dict()})")

    # Split
    train_df, val_df = train_test_split(
        nli_df, test_size=0.1, stratify=nli_df["label"], random_state=42,
    )
    print(f"  Train: {len(train_df)} / Val: {len(val_df)}")

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df.reset_index(drop=True))

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)

    def preprocess(examples: Dict) -> Dict:
        enc = tokenizer(
            examples["premise"],
            examples["hypothesis"],
            truncation=True,
            padding="max_length",
            max_length=256,
        )
        enc["labels"] = examples["label"]
        return enc

    train_ds = train_ds.map(preprocess, batched=True, remove_columns=["premise", "hypothesis", "label"])
    val_ds = val_ds.map(preprocess, batched=True, remove_columns=["premise", "hypothesis", "label"])

    # Model (3-class NLI: entailment=0, neutral=1, contradiction=2)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL, num_labels=3)

    # Training args
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=1e-5,  # Lower LR for fine-tuning pre-trained NLI
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=100,
        report_to="none",
        save_total_limit=2,
    )

    def compute_metrics(pred: object) -> Dict:
        labels = pred.label_ids
        preds = np.argmax(pred.predictions, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    start = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - start

    results = trainer.evaluate()
    print(f"\n  NLI Results:")
    print(f"    accuracy:   {results['eval_accuracy']:.4f}")
    print(f"    f1_macro:   {results['eval_f1_macro']:.4f}")
    print(f"    train_time: {train_time:.1f}s")

    # Save best model
    best_dir = os.path.join(output_dir, "best")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"  Saved best model to: {best_dir}")

    # Test zero-shot classification using the fine-tuned model
    print(f"\n  Zero-shot classification test:")
    from sentence_transformers import CrossEncoder
    nli_model = CrossEncoder(best_dir)

    categories = list(HYPOTHESES.keys())
    hypothesis_texts = list(HYPOTHESES.values())

    test_queries = [
        ("What is machine learning?", "simple"),
        ("Compare Python and Java", "comparison"),
        ("How did the Industrial Revolution lead to urbanization?", "complex"),
        ("tell me more", "vague"),
        ("What was the dividend payout?", "simple"),
        ("What are the pros and cons?", "comparison"),
        ("it", "vague"),
        ("Why did revenue decline?", "complex"),
    ]

    correct = 0
    latencies = []
    for query, expected in test_queries:
        pairs = [(query, h) for h in hypothesis_texts]

        t0 = time.perf_counter()
        scores = nli_model.predict(pairs)
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)

        scores_array = np.array(scores)
        entailment_scores = scores_array[:, 0]  # entailment is index 0
        best_idx = int(np.argmax(entailment_scores))
        predicted = categories[best_idx]

        is_correct = predicted == expected
        if is_correct:
            correct += 1
        mark = "+" if is_correct else "X"

        print(f"    [{mark}] [{predicted:12s} {entailment_scores[best_idx]:.3f}] {lat:6.1f}ms  \"{query}\"")

    print(f"\n  Test accuracy: {correct}/{len(test_queries)} ({correct/len(test_queries)*100:.0f}%)")
    print(f"  Avg inference latency: {np.mean(latencies):.1f}ms")

    return {
        "model": NLI_MODEL,
        "nli_accuracy": results["eval_accuracy"],
        "nli_f1_macro": results["eval_f1_macro"],
        "train_time_s": train_time,
        "test_accuracy": correct / len(test_queries),
        "avg_latency_ms": np.mean(latencies),
        "output_dir": best_dir,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Train NLI model for query routing")
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH, help="Path to dataset CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    args = parser.parse_args()

    data_path = os.path.abspath(args.data)
    output_dir = os.path.abspath(args.output)

    if not os.path.exists(data_path):
        print(f"Dataset not found: {data_path}")
        print("Run: python3 backend/scripts/build_router_dataset.py")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    result = train_nli(data_path, output_dir, args.epochs)

    print(f"\n{'=' * 60}")
    print(f"  DONE")
    print(f"{'=' * 60}")
    print(f"  NLI accuracy:   {result['nli_accuracy']:.4f}")
    print(f"  NLI F1 macro:   {result['nli_f1_macro']:.4f}")
    print(f"  Test accuracy:  {result['test_accuracy']:.0%}")
    print(f"  Avg latency:    {result['avg_latency_ms']:.1f}ms")
    print(f"  Model saved to: {result['output_dir']}")
    print()


if __name__ == "__main__":
    main()
