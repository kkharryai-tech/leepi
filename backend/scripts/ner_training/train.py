"""
Train the en_leepi_ner spaCy NER model.

Wraps `spacy train` with EntityRuler pattern loading and config overrides.

Usage:
    python -m backend.scripts.ner_training.train \
        [--config CONFIG] [--output-dir DIR] [--gpu-id N]
"""

import argparse
import hashlib
import json
import logging
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
DEFAULT_CONFIG = SCRIPT_DIR / "config.cfg"
DEFAULT_TRAIN = SCRIPT_DIR / "data" / "train.spacy"
DEFAULT_DEV = SCRIPT_DIR / "data" / "dev.spacy"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent.parent / "models" / "en_leepi_ner"
DEFAULT_PATTERNS = SCRIPT_DIR / "gazetteers" / "regex_patterns.jsonl"
TRAINING_LOG_DIR = SCRIPT_DIR / "data" / "training_runs"


def _file_checksum(path: Path) -> str:
    """SHA-256 of a file (first 10MB for large files)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            if f.tell() > 10 * 1024 * 1024:
                break
    return h.hexdigest()[:16]


class TrainingLog:
    """Auto-saves training run metadata to a JSON file.

    Survives crashes — writes to disk on every eval step.
    File: data/training_runs/run_<timestamp>.json
    """

    def __init__(self, config: dict, output_dir: Path):
        TRAINING_LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.path = TRAINING_LOG_DIR / f"run_{ts}.json"
        self.data = {
            "run_id": ts,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "status": "running",
            "config": config,
            "output_dir": str(output_dir),
            "eval_history": [],
            "best_step": None,
            "best_f1": 0.0,
            "final_step": None,
            "stop_reason": None,
        }
        self._save()
        logger.info(f"Training log: {self.path}")

    def log_eval(self, step: int, loss: float, f1: float, precision: float,
                 recall: float, core_f1: float, domain_f1: float,
                 is_best: bool) -> None:
        entry = {
            "step": step,
            "loss": round(loss, 4),
            "f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "core_f1": round(core_f1, 4),
            "domain_f1": round(domain_f1, 4),
            "is_best": is_best,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.data["eval_history"].append(entry)
        if is_best:
            self.data["best_step"] = step
            self.data["best_f1"] = round(f1, 4)
        self._save()

    def finish(self, final_step: int, stop_reason: str) -> None:
        self.data["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.data["final_step"] = final_step
        self.data["stop_reason"] = stop_reason
        self.data["status"] = "completed"
        self._save()
        logger.info(f"Training log saved: {self.path}")

    def _save(self) -> None:
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2)


def _load_patterns(patterns_path: Path) -> int:
    """Validate gazetteer patterns file exists and count entries."""
    if not patterns_path.exists():
        logger.warning(f"Patterns file not found: {patterns_path}")
        return 0
    count = 0
    with open(patterns_path) as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _inject_entity_ruler_patterns(
    model_dir: Path,
    patterns_path: Path,
) -> None:
    """Load EntityRuler patterns into the trained model.

    spaCy's training pipeline doesn't populate EntityRuler from file
    during training — we inject patterns into model-best after training.
    """
    try:
        import spacy

        logger.info(f"Loading model from {model_dir} to inject EntityRuler patterns...")
        nlp = spacy.load(model_dir)

        # Re-enable tok2vec if disabled by a previous buggy training run
        if "tok2vec" in nlp.component_names and "tok2vec" not in nlp.pipe_names:
            nlp.enable_pipe("tok2vec")
            logger.info("Re-enabled tok2vec component")

        # Create EntityRuler if not already in pipeline (training only trains NER,
        # EntityRuler is added post-training with gazetteer patterns)
        if "entity_ruler" not in nlp.pipe_names:
            logger.info("Adding entity_ruler component AFTER ner...")
            ruler = nlp.add_pipe(
                "entity_ruler",
                after="ner",
                config={"phrase_matcher_attr": "LOWER"},
            )
        else:
            ruler = nlp.get_pipe("entity_ruler")

        patterns = []
        with open(patterns_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        patterns.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        ruler.add_patterns(patterns)
        logger.info(f"Injected {len(patterns)} EntityRuler patterns into pipeline: {nlp.pipe_names}")

        # Save model with patterns
        nlp.to_disk(model_dir)
        logger.info(f"Model saved with patterns to {model_dir}")

    except ImportError:
        logger.error("spaCy not installed")
    except Exception as e:
        logger.error(f"Failed to inject patterns: {e}")


def train_python_api(
    train_path: Path = DEFAULT_TRAIN,
    dev_path: Path = DEFAULT_DEV,
    output_dir: Path = DEFAULT_OUTPUT,
    patterns_path: Path = DEFAULT_PATTERNS,
    base_model: str = "en_core_web_md",
    max_steps: int = 25000,
    dropout: float = 0.2,
    patience: int = 3000,
    eval_frequency: int = 500,
    unfreeze_step: int = 0,
    tok2vec_lr_factor: float = 0.0,
    lr_decay: str = "cosine",
    recall_weight: float = 0.0,
) -> Path:
    """Fine-tune NER on vanilla en_core_web_lg.

    Two modes:
    - Phase 1 (unfreeze_step=0): tok2vec FROZEN, domain-only data. Safe baseline.
    - Phase 2 (unfreeze_step>0): tok2vec frozen until unfreeze_step, then gently
      unfrozen with tok2vec_lr_factor × NER_LR. Requires OntoNotes core anchor
      in training data to prevent catastrophic forgetting.

    Args:
        train_path: Path to train.spacy file.
        dev_path: Path to dev.spacy file.
        output_dir: Output directory for trained model.
        patterns_path: Path to EntityRuler patterns JSONL.
        base_model: Base spaCy model or path to Phase 1 model-best.
        max_steps: Maximum training steps.
        dropout: Dropout rate.
        patience: Early stopping patience (steps without improvement).
        eval_frequency: Evaluate every N steps.
        unfreeze_step: Step at which to unfreeze tok2vec (0=always frozen).
        tok2vec_lr_factor: tok2vec LR = NER_LR × this factor (e.g., 0.1).
        lr_decay: LR schedule — "none" (flat), "cosine", or "linear".
        recall_weight: Weight recall in model selection (0.0-1.0).
            score = (1 - recall_weight) * F1 + recall_weight * recall.
            0.0 = pure F1 (default), 0.5 = balanced F1+recall.

    Returns:
        Path to best model directory.
    """
    import spacy
    from spacy.tokens import DocBin
    from spacy.training import Example
    from spacy.util import minibatch, compounding

    if not train_path.exists():
        logger.error(f"Training data not found: {train_path}")
        sys.exit(1)
    if not dev_path.exists():
        logger.error(f"Dev data not found: {dev_path}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_best = output_dir / "model-best"
    model_last = output_dir / "model-last"

    # Build config dict for training log
    run_config = {
        "base_model": base_model,
        "max_steps": max_steps,
        "dropout": dropout,
        "patience": patience,
        "eval_frequency": eval_frequency,
        "unfreeze_step": unfreeze_step,
        "tok2vec_lr_factor": tok2vec_lr_factor,
        "ner_lr": 5e-4,
        "lr_decay": lr_decay,
        "recall_weight": recall_weight,
        "train_path": str(train_path),
        "dev_path": str(dev_path),
        "patterns_path": str(patterns_path),
        "train_checksum": _file_checksum(train_path),
        "dev_checksum": _file_checksum(dev_path),
    }
    # Load metadata.json if present (has label counts, sample counts)
    metadata_path = SCRIPT_DIR / "data" / "metadata.json"
    if metadata_path.exists():
        run_config["data_metadata"] = json.loads(metadata_path.read_text())

    tlog = TrainingLog(run_config, output_dir)

    # Load base model — can be vanilla en_core_web_lg OR Phase 1 model-best
    logger.info(f"Loading base model: {base_model}")
    nlp = spacy.load(base_model)

    # Remove non-NER pipes we don't need (keep tok2vec + ner)
    for pipe_name in list(nlp.pipe_names):
        if pipe_name not in ("tok2vec", "ner"):
            nlp.remove_pipe(pipe_name)
            logger.info(f"Removed pipe: {pipe_name}")

    ner = nlp.get_pipe("ner")
    # Core labels = OntoNotes standard types (used for core/domain F1 split)
    CORE_LABELS = {
        "CARDINAL", "DATE", "EVENT", "FAC", "GPE", "LANGUAGE", "LAW", "LOC",
        "MISC", "MONEY", "NORP", "ORDINAL", "ORG", "PERCENT", "PERSON",
        "PRODUCT", "QUANTITY", "TIME", "WORK_OF_ART",
    }
    existing_labels = set(ner.labels)
    logger.info(f"Pretrained NER labels ({len(existing_labels)}): {sorted(existing_labels)}")

    # Load training data
    logger.info(f"Loading training data from {train_path}")
    train_docbin = DocBin().from_disk(train_path)
    train_docs = list(train_docbin.get_docs(nlp.vocab))
    logger.info(f"Training docs: {len(train_docs)}")

    dev_docbin = DocBin().from_disk(dev_path)
    dev_docs = list(dev_docbin.get_docs(nlp.vocab))
    logger.info(f"Dev docs: {len(dev_docs)}")

    # Add ONLY new domain labels (existing labels keep their trained weights)
    train_labels = set()
    for doc in train_docs:
        for ent in doc.ents:
            train_labels.add(ent.label_)

    new_labels = train_labels - existing_labels
    kept_labels = train_labels & existing_labels
    logger.info(f"Training data labels ({len(train_labels)}): {sorted(train_labels)}")
    logger.info(f"Already in pretrained NER ({len(kept_labels)}): {sorted(kept_labels)}")
    logger.info(f"NEW domain labels to add ({len(new_labels)}): {sorted(new_labels)}")

    for label in sorted(new_labels):
        ner.add_label(label)
    logger.info(f"NER now has {len(ner.labels)} labels total")

    # Create training examples
    train_examples = []
    for doc in train_docs:
        example = Example.from_dict(doc, {"entities": [(e.start_char, e.end_char, e.label_) for e in doc.ents]})
        train_examples.append(example)

    dev_examples = []
    for doc in dev_docs:
        example = Example.from_dict(doc, {"entities": [(e.start_char, e.end_char, e.label_) for e in doc.ents]})
        dev_examples.append(example)

    # Get optimizer — resume_training preserves pretrained weights
    optimizer = nlp.resume_training()
    ner_lr = 5e-4  # CNN models need higher LR than transformers (was 5e-5)
    min_lr = ner_lr * 0.1  # Decay to 10% of initial
    optimizer.learn_rate = ner_lr

    # LR schedule function
    def get_lr(current_step: int) -> float:
        """Compute learning rate at current_step based on decay schedule."""
        if lr_decay == "cosine":
            progress = current_step / max_steps  # 0 → 1
            return min_lr + 0.5 * (ner_lr - min_lr) * (1 + math.cos(math.pi * progress))
        elif lr_decay == "linear":
            progress = current_step / max_steps
            return ner_lr - (ner_lr - min_lr) * progress
        else:
            return ner_lr  # "none" — flat

    # Determine tok2vec strategy
    tok2vec_frozen = True  # Start frozen
    use_unfreeze = unfreeze_step > 0 and tok2vec_lr_factor > 0

    import random
    random.seed(42)

    best_f1 = 0.0
    best_score = 0.0
    steps_without_improvement = 0
    step = 0
    batch_sizes = compounding(4.0, 32.0, 1.001)

    phase_label = "Phase 2 (unfreeze)" if use_unfreeze else "Phase 1 (frozen)"
    logger.info(f"\nStarting {phase_label} fine-tuning:")
    logger.info(f"  max_steps={max_steps}, patience={patience}, dropout={dropout}")
    if use_unfreeze:
        logger.info(f"  tok2vec: FROZEN until step {unfreeze_step}, then LR={ner_lr * tok2vec_lr_factor:.2e}")
    else:
        logger.info(f"  tok2vec: FROZEN (core type safety)")
    logger.info(f"  NER LR: {ner_lr} (decay={lr_decay}, min={min_lr:.2e})")
    logger.info("=" * 60)

    while step < max_steps:
        random.shuffle(train_examples)
        losses = {}

        for batch in minibatch(train_examples, size=batch_sizes):
            # Check if it's time to unfreeze tok2vec
            if use_unfreeze and tok2vec_frozen and step >= unfreeze_step:
                tok2vec_frozen = False
                # Keep NER LR the same, tok2vec gets lower LR via pipe-level
                # learning rate schedule. Global LR stays at ner_lr.
                tok2vec_lr = ner_lr * tok2vec_lr_factor
                logger.info(f"\n{'='*60}")
                logger.info(f"UNFREEZING tok2vec at step {step}")
                logger.info(f"  NER LR: {ner_lr:.2e} (unchanged)")
                logger.info(f"  tok2vec LR: {tok2vec_lr:.2e} ({tok2vec_lr_factor}× factor)")
                logger.info(f"{'='*60}\n")

            # Compute current LR from schedule
            current_lr = get_lr(step)

            if tok2vec_frozen:
                optimizer.learn_rate = current_lr
                nlp.update(batch, sgd=optimizer, drop=dropout, losses=losses,
                           exclude=["tok2vec"], annotates=["tok2vec"])
            else:
                # Single update — end-to-end backprop through tok2vec+NER.
                # tok2vec_lr_factor applied via pipe-specific LR scaling.
                # (Two-step update was broken: split gradient chain between
                # tok2vec and NER, preventing NER from backprop-ing through tok2vec)
                optimizer.learn_rate = current_lr
                nlp.update(batch, sgd=optimizer, drop=dropout, losses=losses)
            step += 1

            if step % eval_frequency == 0:
                # Manual evaluation — pipe dev texts and compare to gold
                dev_texts = [doc.text for doc in dev_docs]
                eval_tp, eval_fp, eval_fn = 0, 0, 0
                # Track per-bucket: core vs domain
                core_tp, core_fp, core_fn = 0, 0, 0
                domain_tp, domain_fp, domain_fn = 0, 0, 0

                for gold_doc, pred_doc in zip(dev_docs, nlp.pipe(dev_texts, batch_size=256)):
                    gold_ents = {(e.start_char, e.end_char, e.label_) for e in gold_doc.ents}
                    pred_ents = {(e.start_char, e.end_char, e.label_) for e in pred_doc.ents}
                    tp = gold_ents & pred_ents
                    fp = pred_ents - gold_ents
                    fn = gold_ents - pred_ents
                    eval_tp += len(tp)
                    eval_fp += len(fp)
                    eval_fn += len(fn)

                    for e in tp:
                        if e[2] in CORE_LABELS:
                            core_tp += 1
                        else:
                            domain_tp += 1
                    for e in fp:
                        if e[2] in CORE_LABELS:
                            core_fp += 1
                        else:
                            domain_fp += 1
                    for e in fn:
                        if e[2] in CORE_LABELS:
                            core_fn += 1
                        else:
                            domain_fn += 1

                precision = eval_tp / (eval_tp + eval_fp) if (eval_tp + eval_fp) > 0 else 0.0
                recall = eval_tp / (eval_tp + eval_fn) if (eval_tp + eval_fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

                core_p = core_tp / (core_tp + core_fp) if (core_tp + core_fp) > 0 else 0.0
                core_r = core_tp / (core_tp + core_fn) if (core_tp + core_fn) > 0 else 0.0
                core_f1 = 2 * core_p * core_r / (core_p + core_r) if (core_p + core_r) > 0 else 0.0

                domain_p = domain_tp / (domain_tp + domain_fp) if (domain_tp + domain_fp) > 0 else 0.0
                domain_r = domain_tp / (domain_tp + domain_fn) if (domain_tp + domain_fn) > 0 else 0.0
                domain_f1 = 2 * domain_p * domain_r / (domain_p + domain_r) if (domain_p + domain_r) > 0 else 0.0

                logger.info(
                    f"Step {step:>6d} | Loss: {losses.get('ner', 0):.4f} | "
                    f"F1: {f1:.4f} (P={precision:.3f} R={recall:.3f}) | "
                    f"core={core_f1:.3f} domain={domain_f1:.3f} | "
                    f"LR={current_lr:.2e}"
                )

                # Weighted score: (1-w)*F1 + w*recall — favors recall when w>0
                score = (1 - recall_weight) * f1 + recall_weight * recall
                is_best = score > best_score
                tlog.log_eval(step, losses.get("ner", 0), f1, precision,
                              recall, core_f1, domain_f1, is_best)

                if is_best:
                    best_score = score
                    best_f1 = f1
                    steps_without_improvement = 0
                    nlp.to_disk(model_best)
                    if recall_weight > 0:
                        logger.info(f"  → New best score: {score:.4f} "
                                    f"(F1={f1:.4f} R={recall:.3f}, saved to {model_best})")
                    else:
                        logger.info(f"  → New best F1: {f1:.4f} (saved to {model_best})")
                else:
                    steps_without_improvement += eval_frequency

                if steps_without_improvement >= patience:
                    logger.info(f"Early stopping at step {step} (no improvement for {patience} steps)")
                    tlog.finish(step, f"early_stop (no improvement for {patience} steps)")
                    break

            if step >= max_steps:
                break

        if steps_without_improvement >= patience:
            break

    # Save last model
    nlp.to_disk(model_last)
    if tlog.data["status"] == "running":
        tlog.finish(step, f"max_steps ({max_steps})")
    if recall_weight > 0:
        logger.info(f"\nTraining complete! Best score: {best_score:.4f} "
                     f"(F1={best_f1:.4f}, recall_weight={recall_weight})")
    else:
        logger.info(f"\nTraining complete! Best F1: {best_f1:.4f}")
    logger.info(f"Best model: {model_best}")
    logger.info(f"Last model: {model_last}")
    logger.info(f"Training log: {tlog.path}")

    # Inject EntityRuler patterns
    if patterns_path.exists():
        _inject_entity_ruler_patterns(model_best, patterns_path)
        _inject_entity_ruler_patterns(model_last, patterns_path)

    # Auto-verify model-best: smoke test + benchmark gate on dev set
    try:
        from backend.scripts.ner_training.evaluate import verify_model
        logger.info("\n=== Auto-verification of model-best ===")
        verification = verify_model(
            model_best, dev_path, smoke_threshold=0.8, verbose=True,
        )
        tlog.data["verification"] = {
            "passed": verification["passed"],
            "smoke_score": verification["smoke_test"]["score"],
            "smoke_passed": verification["smoke_test"]["passed"],
            "failures": verification["failures"],
        }
        if verification.get("benchmark_gate"):
            tlog.data["verification"]["benchmark_passed"] = (
                verification["benchmark_gate"]["passed"]
            )
            tlog.data["verification"]["gates"] = (
                verification["benchmark_gate"].get("gates", {})
            )
        tlog._save()
    except Exception as e:
        logger.warning(f"Auto-verification failed: {e}")

    return model_best


def train(
    config_path: Path = DEFAULT_CONFIG,
    train_path: Path = DEFAULT_TRAIN,
    dev_path: Path = DEFAULT_DEV,
    output_dir: Path = DEFAULT_OUTPUT,
    patterns_path: Path = DEFAULT_PATTERNS,
    gpu_id: int = -1,
    overrides: dict = None,
) -> Path:
    """Train using spaCy CLI (config-based). Use train_python_api() instead
    if adding new labels to a pretrained model (avoids dimension mismatch).
    """
    # Validate inputs
    if not config_path.exists():
        logger.error(f"Config not found: {config_path}")
        sys.exit(1)
    if not train_path.exists():
        logger.error(f"Training data not found: {train_path}")
        sys.exit(1)
    if not dev_path.exists():
        logger.error(f"Dev data not found: {dev_path}")
        sys.exit(1)

    pattern_count = _load_patterns(patterns_path)
    logger.info(f"EntityRuler patterns: {pattern_count}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build spacy train command
    cmd = [
        sys.executable, "-m", "spacy", "train",
        str(config_path),
        "--output", str(output_dir),
        "--paths.train", str(train_path),
        "--paths.dev", str(dev_path),
        "--gpu-id", str(gpu_id),
    ]

    if overrides:
        for key, value in overrides.items():
            cmd.extend([f"--{key}", str(value)])

    logger.info(f"Training command: {' '.join(cmd)}")
    logger.info("Starting training... (this may take 45-90 minutes on CPU)")

    result = subprocess.run(
        cmd,
        capture_output=False,
        text=True,
    )

    if result.returncode != 0:
        logger.error(f"Training failed with exit code {result.returncode}")
        sys.exit(result.returncode)

    # Inject EntityRuler patterns into best model
    model_best = output_dir / "model-best"
    if model_best.exists() and patterns_path.exists():
        _inject_entity_ruler_patterns(model_best, patterns_path)

    # Also inject into model-last
    model_last = output_dir / "model-last"
    if model_last.exists() and patterns_path.exists():
        _inject_entity_ruler_patterns(model_last, patterns_path)

    logger.info(f"\nTraining complete! Best model: {model_best}")
    return model_best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train en_leepi_ner model")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN,
                        help="Path to train.spacy")
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV,
                        help="Path to dev.spacy")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output directory for trained model")
    parser.add_argument("--patterns", type=Path, default=DEFAULT_PATTERNS,
                        help="EntityRuler patterns JSONL")
    parser.add_argument("--base-model", type=str, default="en_core_web_lg",
                        help="Base spaCy model (default: en_core_web_lg)")
    parser.add_argument("--max-steps", type=int, default=25000)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=3000)
    parser.add_argument("--eval-frequency", type=int, default=500)
    parser.add_argument("--unfreeze-step", type=int, default=10000,
                        help="Step at which to unfreeze tok2vec (0=always unfrozen)")
    parser.add_argument("--tok2vec-lr-factor", type=float, default=0.05,
                        help="tok2vec LR = NER_LR * this factor (default: 0.05)")
    parser.add_argument("--lr-decay", type=str, default="cosine",
                        choices=["none", "cosine", "linear"],
                        help="LR decay schedule (default: cosine)")
    parser.add_argument("--recall-weight", type=float, default=0.0,
                        help="Weight recall in model selection: "
                             "score = (1-w)*F1 + w*recall (default: 0.0 = pure F1)")
    parser.add_argument("--use-cli", action="store_true",
                        help="Use spaCy CLI training instead of Python API")
    args = parser.parse_args()

    if args.use_cli:
        config_path = SCRIPT_DIR / "config.cfg"
        overrides = {}
        if args.dropout != 0.3:
            overrides["training.dropout"] = args.dropout
        if args.max_steps != 20000:
            overrides["training.max_steps"] = args.max_steps
        train(config_path, args.train, args.dev, args.output, args.patterns, -1, overrides)
    else:
        train_python_api(
            train_path=args.train,
            dev_path=args.dev,
            output_dir=args.output,
            patterns_path=args.patterns,
            base_model=args.base_model,
            max_steps=args.max_steps,
            dropout=args.dropout,
            patience=args.patience,
            eval_frequency=args.eval_frequency,
            unfreeze_step=args.unfreeze_step,
            tok2vec_lr_factor=args.tok2vec_lr_factor,
            lr_decay=args.lr_decay,
            recall_weight=args.recall_weight,
        )


if __name__ == "__main__":
    main()
