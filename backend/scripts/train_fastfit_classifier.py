#!/usr/bin/env python3
"""
Train FastFit document classifier on real benchmark docs.

Trains on extracted text from benchmark_data/, saves model + tokenizer + labels.json
to models/doc_classifier_fastfit/. Optionally uploads to HuggingFace.

Usage:
    python3 backend/scripts/train_fastfit_classifier.py
    python3 backend/scripts/train_fastfit_classifier.py --upload
    python3 backend/scripts/train_fastfit_classifier.py --output-dir models/doc_classifier_fastfit
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Force CPU — MPS causes OOM on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["DISABLE_MPS"] = "1"

import torch
torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False

# Patch datasets.load_metric (removed in newer datasets, but fastfit imports it)
import datasets
if not hasattr(datasets, "load_metric"):
    datasets.load_metric = lambda *a, **k: None

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
BACKEND_DIR = SCRIPT_DIR.parent
BENCHMARK_DIR = SCRIPT_DIR / "benchmark_data"
CACHE_FILE = BENCHMARK_DIR / "_extracted_cache.json"
DEFAULT_OUTPUT = BACKEND_DIR / "models" / "doc_classifier_fastfit"
BASE_MODEL = "BAAI/bge-small-en-v1.5"


def load_ground_truth() -> dict:
    gt_path = BENCHMARK_DIR / "ground_truth.json"
    if not gt_path.exists():
        print(f"ERROR: {gt_path} not found")
        sys.exit(1)
    with open(gt_path) as f:
        return json.load(f)


def load_cached_texts() -> dict:
    if not CACHE_FILE.exists():
        print(f"ERROR: {CACHE_FILE} not found. Run benchmark_real_docs_h2h.py first to extract texts.")
        sys.exit(1)
    with open(CACHE_FILE) as f:
        return json.load(f)


def train(texts: list, labels: list, output_dir: Path):
    """Train FastFit and save model + tokenizer + labels.json."""
    import datasets
    from fastfit.modeling import FastFit
    from fastfit.train import FastFitTrainer
    from transformers import AutoTokenizer
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    ds = datasets.Dataset.from_dict({"text": texts, "label": labels})
    # FastFit requires a test dataset
    test_ds = datasets.Dataset.from_dict({"text": texts[:10], "label": labels[:10]})

    tmp_dir = tempfile.mkdtemp(prefix="fastfit_train_")
    print(f"\nTraining FastFit on {len(texts)} samples...")
    print(f"  Base model: {BASE_MODEL}")
    t0 = time.perf_counter()

    trainer = FastFitTrainer(
        train_dataset=ds,
        test_dataset=test_ds,
        model_name_or_path=BASE_MODEL,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        max_text_length=256,
        output_dir=tmp_dir,
        overwrite_output_dir=True,
        save_strategy="no",
        report_to="none",
        logging_steps=50,
        dataloader_drop_last=False,
        label_column_name="label",
        text_column_name="text",
        no_cuda=True,
        use_mps_device=False,
    )
    trainer.train()
    train_time = time.perf_counter() - t0
    print(f"  Trained in {train_time:.1f}s")

    model = trainer.model

    # Save model + tokenizer + labels
    # FastFit config can't create default instances (requires encoder kwarg),
    # breaking transformers' save_pretrained. Save weights + config manually.
    output_dir.mkdir(parents=True, exist_ok=True)

    from safetensors.torch import save_file as safetensors_save
    safetensors_save(model.state_dict(), str(output_dir / "model.safetensors"))

    config_dict = model.config.to_dict()
    with open(output_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2, default=str)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.save_pretrained(str(output_dir))

    # Save ordered labels
    unique_labels = sorted(set(labels))
    labels_path = output_dir / "labels.json"
    with open(labels_path, "w") as f:
        json.dump(unique_labels, f, indent=2)

    print(f"\n  Model saved to {output_dir}")
    print(f"  Labels ({len(unique_labels)}): {unique_labels}")

    # Sanity check — predict on training data
    print("\n  Running sanity check on training data...")
    tokenizer_check = AutoTokenizer.from_pretrained(str(output_dir))
    doc_tokens = tokenizer_check(unique_labels, padding=True, truncation=True,
                                  max_length=256, return_tensors="pt")
    model.set_documetns((doc_tokens["input_ids"], doc_tokens["attention_mask"]))
    model.eval()

    predicted = []
    for i in range(0, len(texts), 32):
        batch = texts[i:i + 32]
        tokens = tokenizer_check(batch, padding=True, truncation=True,
                                  max_length=256, return_tensors="pt")
        logits = model.inference_forward(tokens["input_ids"], tokens["attention_mask"])
        pred_indices = logits.argmax(dim=-1).tolist()
        predicted.extend([unique_labels[idx] for idx in pred_indices])

    acc = accuracy_score(labels, predicted)
    f1 = f1_score(labels, predicted, average="macro", zero_division=0)
    print(f"  Accuracy: {acc:.3f}  Macro F1: {f1:.3f}")
    print(classification_report(labels, predicted, zero_division=0))

    return output_dir


def upload_to_hf(output_dir: Path):
    """Upload model files to HuggingFace."""
    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = "kkharry/leepi-models"
    prefix = "doc_classifier_fastfit"

    print(f"\nUploading to HuggingFace: {repo_id}/{prefix}/")

    for file_path in sorted(output_dir.iterdir()):
        if file_path.is_file() and not file_path.name.startswith("."):
            path_in_repo = f"{prefix}/{file_path.name}"
            print(f"  Uploading {file_path.name} ({file_path.stat().st_size / 1024:.0f} KB)...")
            api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
            )

    print(f"  Done! Files at https://huggingface.co/{repo_id}/tree/main/{prefix}")


def main():
    parser = argparse.ArgumentParser(description="Train FastFit document classifier")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--upload", action="store_true", help="Upload to HuggingFace after training")
    args = parser.parse_args()

    # Load ground truth and cached extracted texts
    gt = load_ground_truth()
    cache = load_cached_texts()
    cached_texts = cache.get("texts", [])
    cached_files = cache.get("files", [])
    cached_expected = cache.get("expected", [])

    if not cached_texts:
        print("ERROR: No cached texts found. Run benchmark_real_docs_h2h.py first.")
        sys.exit(1)

    print(f"Loaded {len(cached_texts)} cached extracted texts")
    print(f"Labels: {sorted(set(cached_expected))}")

    # Train
    output_dir = train(cached_texts, cached_expected, args.output_dir)

    # Upload if requested
    if args.upload:
        upload_to_hf(output_dir)


if __name__ == "__main__":
    main()
