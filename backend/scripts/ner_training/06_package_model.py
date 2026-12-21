"""
Step 6: Package the trained model for later deployment.

Creates a pip-installable spaCy model package from the trained model.
Also generates a summary report of model capabilities.

This script is LOCAL ONLY. It packages the model but does NOT deploy it.
Railway deployment is a separate future step.

Requirements:
  pip install spacy
  Run 04_train.py and 05_evaluate.py first.
"""

import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import spacy

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "custom_ner_v1" / "model-best"
PACKAGES_DIR = MODELS_DIR / "packages"


def get_model_info(model_path: Path) -> dict:
    """Get model metadata and capabilities."""
    nlp = spacy.load(str(model_path))

    ner = nlp.get_pipe("ner")
    labels = sorted(ner.labels)

    # Categorize labels
    standard_labels = {"PERSON", "ORG", "GPE", "LOC", "DATE", "MONEY",
                       "PRODUCT", "EVENT", "QUANTITY", "CARDINAL", "ORDINAL",
                       "NORP", "FAC", "WORK_OF_ART", "LAW", "LANGUAGE",
                       "TIME", "PERCENT"}
    new_labels = [l for l in labels if l not in standard_labels]
    existing_labels = [l for l in labels if l in standard_labels]

    # Model size
    model_size = sum(f.stat().st_size for f in model_path.rglob("*") if f.is_file())

    return {
        "pipeline": nlp.pipe_names,
        "all_labels": labels,
        "standard_labels": existing_labels,
        "new_labels": new_labels,
        "total_labels": len(labels),
        "model_size_bytes": model_size,
        "model_size_mb": round(model_size / (1024 * 1024), 1),
        "lang": nlp.lang,
    }


def package_model(model_path: Path, name: str = "custom_ner", version: str = "1.0.0"):
    """Package the model using spacy package."""
    PACKAGES_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "spacy", "package",
        str(model_path),
        str(PACKAGES_DIR),
        "--name", name,
        "--version", version,
        "--force",
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"spacy package failed: {result.stderr}")
        return None

    # Find the created package
    package_dir = None
    for d in PACKAGES_DIR.iterdir():
        if d.is_dir() and name in d.name:
            package_dir = d
            break

    return package_dir


def create_deployment_readme(model_path: Path, info: dict):
    """Create a README with deployment instructions for future Railway use."""
    readme = f"""# Custom NER Model: {model_path.parent.name}

Generated: {datetime.now().isoformat()}

## Model Info

- Pipeline: {', '.join(info['pipeline'])}
- Total labels: {info['total_labels']}
- Model size: {info['model_size_mb']} MB
- Language: {info['lang']}

## Entity Labels

### Standard (preserved from en_core_web_sm):
{chr(10).join(f'- {l}' for l in info['standard_labels'])}

### New (trained in this model):
{chr(10).join(f'- {l}' for l in info['new_labels'])}

## Local Testing

```bash
python -c "
import spacy
nlp = spacy.load('{model_path}')
doc = nlp('Patient has diabetes and was prescribed metformin. The 2BHK flat costs Rs. 45 lakhs.')
for ent in doc.ents:
    print(f'{{ent.text:30s}} → {{ent.label_}}')
"
```

## Future Railway Deployment (NOT part of this training)

When ready to deploy to Railway:

1. Copy model files into the repo:
   ```bash
   cp -r {model_path} backend/models/custom_ner_v1_deploy/
   ```

2. Add to Dockerfile:
   ```dockerfile
   COPY models/custom_ner_v1_deploy /app/models/custom_ner_v1
   ```

3. Set Railway env var:
   ```
   SPACY_MODEL=./models/custom_ner_v1
   ```

4. Update spacy_ner_adapter.py LABEL_MAP with new labels:
   ```python
   LABEL_MAP = {{
       # Existing
       "PERSON": "person",
       "ORG": "organization",
       "GPE": "location",
       "LOC": "location",
       "DATE": "date",
       "MONEY": "money",
       "PRODUCT": "product",
       "EVENT": "event",
       "QUANTITY": "quantity",
       # New
       "DISEASE": "disease",
       "CHEMICAL": "drug",
       "FOOD": "food",
       "NUTRIENT": "nutrient",
       "INR_AMOUNT": "money",
       "PROPERTY_TYPE": "property",
       "RERA_TERM": "legal_term",
       "FIN_ENTITY": "financial_entity",
   }}
   ```

5. Push to trigger Railway deploy.
"""
    readme_path = model_path.parent / "DEPLOYMENT_README.md"
    with open(readme_path, "w") as f:
        f.write(readme)
    return readme_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Package trained NER model")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH),
                        help="Path to trained model")
    parser.add_argument("--name", type=str, default="custom_ner",
                        help="Package name (default: custom_ner)")
    parser.add_argument("--version", type=str, default="1.0.0",
                        help="Package version (default: 1.0.0)")
    parser.add_argument("--skip-package", action="store_true",
                        help="Skip spacy package step, just create readme")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Run 04_train.py first.")
        sys.exit(1)

    print(f"Model: {model_path}")
    print()

    # Get model info
    info = get_model_info(model_path)

    print(f"Pipeline:       {', '.join(info['pipeline'])}")
    print(f"Total labels:   {info['total_labels']}")
    print(f"Standard:       {len(info['standard_labels'])} ({', '.join(info['standard_labels'][:5])}...)")
    print(f"New:            {len(info['new_labels'])} ({', '.join(info['new_labels'])})")
    print(f"Model size:     {info['model_size_mb']} MB")

    # Package
    if not args.skip_package:
        print(f"\nPackaging model as '{args.name}' v{args.version}...")
        pkg_dir = package_model(model_path, name=args.name, version=args.version)
        if pkg_dir:
            print(f"  Package created: {pkg_dir}")

            # Show package contents
            print(f"\n  Package contents:")
            for f in sorted(pkg_dir.rglob("*")):
                if f.is_file():
                    size_kb = f.stat().st_size / 1024
                    rel = f.relative_to(pkg_dir)
                    print(f"    {rel}  ({size_kb:.0f} KB)")
        else:
            print("  Package creation failed (non-critical, model still usable directly)")

    # Create deployment readme
    readme_path = create_deployment_readme(model_path, info)
    print(f"\nDeployment README: {readme_path}")

    # Save model info
    info_path = model_path.parent / "model_info.json"
    info["packaged_at"] = datetime.now().isoformat()
    info["version"] = args.version
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"Model info:      {info_path}")

    # Final summary
    print(f"\n{'=' * 60}")
    print("PACKAGING COMPLETE")
    print(f"{'=' * 60}")
    print(f"\n  Model ready at: {model_path}")
    print(f"  Size: {info['model_size_mb']} MB")
    print(f"  Labels: {info['total_labels']} ({len(info['new_labels'])} new)")
    print(f"\n  To test locally:")
    print(f"    python -c \"import spacy; nlp = spacy.load('{model_path}'); \\")
    print(f"      doc = nlp('Patient has diabetes. The flat costs Rs. 45 lakhs.'); \\")
    print(f"      print([(e.text, e.label_) for e in doc.ents])\"")
    print(f"\n  Railway deployment is a SEPARATE future step.")
    print(f"  See: {readme_path}")


if __name__ == "__main__":
    main()
