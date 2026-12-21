"""
Package the trained en_leepi_ner model as an installable spaCy package.

Creates a pip-installable .tar.gz that can be installed via:
    pip install en_leepi_ner-2.0.0.tar.gz

Usage:
    python -m backend.scripts.ner_training.package_model \
        [--input MODEL_DIR] [--output PACKAGE_DIR] [--version VERSION]
"""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
DEFAULT_INPUT = SCRIPT_DIR.parent.parent / "models" / "en_leepi_ner" / "model-best"
DEFAULT_OUTPUT = SCRIPT_DIR.parent.parent / "models" / "packages"


def _get_model_meta(model_dir: Path) -> dict:
    """Read model meta.json if it exists."""
    meta_path = model_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            return json.loads(f.read())
    return {}


def _update_meta(model_dir: Path, version: str, name: str) -> None:
    """Update model meta.json with package info."""
    meta_path = model_dir / "meta.json"
    meta = _get_model_meta(model_dir)

    meta.update({
        "name": name,
        "version": version,
        "lang": "en",
        "description": (
            "Universal NER model for Leepi.ai — 200 entity types across "
            "medical, science, tech, legal, financial, education, geography, "
            "history, chemistry, biology, India-specific, US-specific, and more. "
            "Hybrid: EntityRuler (gazetteer patterns) + trained NER (en_core_web_lg base)."
        ),
        "author": "Leepi.ai",
        "email": "dev@leepi.ai",
        "url": "https://leepi.ai",
        "license": "Proprietary",
    })

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Updated meta.json: name={name}, version={version}")


def package(
    input_dir: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT,
    version: str = "2.0.0",
    name: str = "en_leepi_ner",
    create_tarball: bool = True,
) -> Path:
    """Package trained model as installable spaCy package.

    Args:
        input_dir: Path to trained model (model-best directory).
        output_dir: Output directory for package.
        version: Package version string.
        name: Package name.
        create_tarball: Whether to create .tar.gz distribution.

    Returns:
        Path to the packaged model directory.
    """
    if not input_dir.exists():
        logger.error(f"Model not found: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Update meta
    _update_meta(input_dir, version, name)

    # Use spacy package command
    # Note: spacy package prepends lang_ to the name, so strip "en_" prefix
    # to avoid "en_en_leepi_ner" double prefix
    spacy_name = name[3:] if name.startswith("en_") else name
    cmd = [
        sys.executable, "-m", "spacy", "package",
        str(input_dir),
        str(output_dir),
        "--name", spacy_name,
        "--version", version,
        "--force",
    ]

    if create_tarball:
        cmd.append("--build")
        cmd.append("sdist")

    logger.info(f"Packaging: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"Packaging failed:\n{result.stderr}")
        # Try manual packaging approach
        logger.info("Falling back to manual packaging...")
        return _manual_package(input_dir, output_dir, version, name)

    package_dir = output_dir / f"{name}-{version}"
    if not package_dir.exists():
        # spaCy sometimes uses different naming conventions
        candidates = list(output_dir.glob(f"*{name}*{version}*"))
        if not candidates:
            candidates = list(output_dir.glob(f"*{name}*"))
        if candidates:
            package_dir = candidates[0]

    logger.info(f"Package created: {package_dir}")

    # Report package size
    if package_dir.exists():
        total_size = sum(f.stat().st_size for f in package_dir.rglob("*") if f.is_file())
        logger.info(f"Package size: {total_size / 1024 / 1024:.1f} MB")

        # Check for .tar.gz
        dist_dir = package_dir / "dist"
        if dist_dir.exists():
            for tarball in dist_dir.glob("*.tar.gz"):
                logger.info(f"Tarball: {tarball} ({tarball.stat().st_size / 1024 / 1024:.1f} MB)")

    return package_dir


def _validate_package_name(name: str) -> str:
    """Validate package name contains only safe characters."""
    import re
    if not re.match(r'^[a-z][a-z0-9_-]*$', name):
        raise ValueError(f"Invalid package name: {name!r} (must be lowercase alphanumeric + hyphens/underscores)")
    return name


def _validate_version(version: str) -> str:
    """Validate version string is a valid semver-like version."""
    import re
    if not re.match(r'^\d+\.\d+\.\d+([a-z0-9.+-]*)?$', version):
        raise ValueError(f"Invalid version: {version!r} (must be semver-like, e.g. 2.0.0)")
    return version


def _manual_package(
    input_dir: Path,
    output_dir: Path,
    version: str,
    name: str,
) -> Path:
    """Manual packaging fallback when spacy package fails."""
    import shutil

    # Validate inputs to prevent code injection in generated Python files
    name = _validate_package_name(name)
    version = _validate_version(version)

    package_name = f"{name}-{version}"
    package_dir = output_dir / package_name
    model_dir = package_dir / name / name.replace("-", "_")

    # Clean old
    if package_dir.exists():
        shutil.rmtree(package_dir)

    # Copy model
    shutil.copytree(input_dir, model_dir)

    # Create __init__.py
    init_path = package_dir / name / "__init__.py"
    init_path.parent.mkdir(parents=True, exist_ok=True)
    model_subdir = name.replace("-", "_")
    init_path.write_text(
        f'"""spaCy model package: {name} v{version}"""\n'
        f'from pathlib import Path\n\n'
        f'def load(**kwargs):\n'
        f'    import spacy\n'
        f'    return spacy.load(Path(__file__).parent / "{model_subdir}", **kwargs)\n'
    )

    # Create setup.py
    setup_path = package_dir / "setup.py"
    setup_path.write_text(
        f'from setuptools import setup, find_packages\n\n'
        f'setup(\n'
        f'    name="{name}",\n'
        f'    version="{version}",\n'
        f'    description="Universal NER model - 200 entity types",\n'
        f'    author="Leepi.ai",\n'
        f'    packages=find_packages(),\n'
        f'    package_data={{"{name}": ["*", "**/*"]}},\n'
        f'    install_requires=["spacy>=3.5.0"],\n'
        f'    entry_points={{"spacy_models": ["{name} = {name}"]}},\n'
        f')\n'
    )

    # Create MANIFEST.in
    manifest_path = package_dir / "MANIFEST.in"
    manifest_path.write_text(f"recursive-include {name} *\n")

    # Build tarball
    result = subprocess.run(
        [sys.executable, "setup.py", "sdist"],
        cwd=str(package_dir),
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        logger.info("Created sdist successfully")
    else:
        logger.warning(f"sdist creation failed: {result.stderr}")

    logger.info(f"Manual package created: {package_dir}")
    return package_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Package en_leepi_ner model")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Path to trained model directory (model-best)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output directory for package")
    parser.add_argument("--version", type=str, default="2.0.0",
                        help="Package version (default: 2.0.0)")
    parser.add_argument("--name", type=str, default="en_leepi_ner",
                        help="Package name (default: en_leepi_ner)")
    args = parser.parse_args()

    package(args.input, args.output, args.version, args.name)


if __name__ == "__main__":
    main()
