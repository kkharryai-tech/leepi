"""One-time conversion script: YAML workflow definitions → JSON.

Walks the workflows/ directory, converts each .yaml file to .json,
and optionally removes the originals after verification.

Usage:
    python backend/scripts/convert_yaml_to_json.py                # dry-run
    python backend/scripts/convert_yaml_to_json.py --execute       # convert + keep yaml
    python backend/scripts/convert_yaml_to_json.py --execute --rm  # convert + delete yaml
"""

import argparse
import json
import os
import sys

import yaml


WORKFLOWS_DIR = os.path.join(
    os.path.dirname(__file__),
    "..", "app", "features", "agents", "workflows",
)
WORKFLOWS_DIR = os.path.abspath(WORKFLOWS_DIR)

# Only convert YAML in vertical subdirs, not schemas/checklists/prompts
SKIP_DIRS = {"schemas", "checklists", "prompts", "reference", "__pycache__"}


def find_yaml_files(base: str) -> list[str]:
    """Find all YAML workflow files in vertical subdirectories."""
    result = []
    for root, dirs, files in os.walk(base):
        # Skip non-workflow directories
        relative = os.path.relpath(root, base)
        top_level = relative.split(os.sep)[0]
        if top_level in SKIP_DIRS:
            continue

        for filename in files:
            if filename.endswith((".yaml", ".yml")):
                result.append(os.path.join(root, filename))
    return sorted(result)


def convert_one(yaml_path: str, remove_yaml: bool = False) -> str:
    """Convert a single YAML file to JSON.

    Args:
        yaml_path: Path to the .yaml file.
        remove_yaml: If True, delete the YAML file after conversion.

    Returns:
        Path to the created .json file.
    """
    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    json_path = yaml_path.rsplit(".", 1)[0] + ".json"

    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if remove_yaml:
        os.remove(yaml_path)

    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YAML workflows to JSON")
    parser.add_argument("--execute", action="store_true", help="Actually perform conversion (dry-run by default)")
    parser.add_argument("--rm", action="store_true", help="Remove YAML originals after conversion")
    args = parser.parse_args()

    yaml_files = find_yaml_files(WORKFLOWS_DIR)

    if not yaml_files:
        print("No YAML workflow files found.")
        return

    print(f"Found {len(yaml_files)} YAML workflow files:\n")
    for path in yaml_files:
        relative = os.path.relpath(path, WORKFLOWS_DIR)
        print(f"  {relative}")

    if not args.execute:
        print(f"\nDry run. Use --execute to convert. Use --execute --rm to also delete YAML originals.")
        return

    print(f"\nConverting...")
    converted = 0
    for yaml_path in yaml_files:
        json_path = convert_one(yaml_path, remove_yaml=args.rm)
        relative_yaml = os.path.relpath(yaml_path, WORKFLOWS_DIR)
        relative_json = os.path.relpath(json_path, WORKFLOWS_DIR)
        action = "converted + removed" if args.rm else "converted"
        print(f"  {action}: {relative_yaml} -> {relative_json}")
        converted += 1

    print(f"\nDone. {converted} files converted.")


if __name__ == "__main__":
    main()
