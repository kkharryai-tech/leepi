#!/usr/bin/env python3
"""
Type checking and interface mismatch detection script.

Usage:
    python scripts/check_types.py              # Check all modules
    python scripts/check_types.py rag          # Check specific module
    python scripts/check_types.py --fix        # Show fix suggestions
"""

import subprocess
import sys
import re
from pathlib import Path
from typing import List, Dict, Tuple
import ast


def run_mypy(module_path: str = "app") -> List[str]:
    """Run mypy and return errors."""
    result = subprocess.run(
        [
            "mypy",
            module_path,
            "--ignore-missing-imports",
            "--no-error-summary",
            "--show-error-codes",
        ],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip().split("\n") if result.stdout else []


def find_event_mismatches(events_file: Path, service_file: Path) -> List[Dict]:
    """Find mismatches between event definitions and their usages."""
    mismatches = []

    # Parse event class definitions
    if not events_file.exists():
        return mismatches

    event_classes = {}
    with open(events_file) as f:
        tree = ast.parse(f.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Get __init__ parameters
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    params = [
                        arg.arg for arg in item.args.args
                        if arg.arg != "self"
                    ]
                    event_classes[node.name] = params

    # Search for usages in service file
    if service_file.exists():
        with open(service_file) as f:
            service_content = f.read()

        for event_name, expected_params in event_classes.items():
            # Find all instantiations of this event
            pattern = rf"{event_name}\s*\(([\s\S]*?)\)"
            matches = re.finditer(pattern, service_content)

            for match in matches:
                call_args = match.group(1)
                # Extract keyword argument names
                used_params = re.findall(r"(\w+)\s*=", call_args)

                # Check for mismatches
                for param in used_params:
                    if param not in expected_params:
                        mismatches.append({
                            "event": event_name,
                            "wrong_param": param,
                            "expected_params": expected_params,
                            "file": str(service_file),
                        })

    return mismatches


def find_repo_mismatches(repo_file: Path, service_file: Path) -> List[Dict]:
    """Find mismatches between repository methods and service calls."""
    mismatches = []

    if not repo_file.exists() or not service_file.exists():
        return mismatches

    # Parse repository method signatures
    repo_methods = {}
    with open(repo_file) as f:
        tree = ast.parse(f.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            params = [
                arg.arg for arg in node.args.args
                if arg.arg != "self"
            ]
            repo_methods[node.name] = params

    # Search for method calls in service
    with open(service_file) as f:
        service_content = f.read()

    for method_name, expected_params in repo_methods.items():
        pattern = rf"\.{method_name}\s*\(([\s\S]*?)\)"
        matches = re.finditer(pattern, service_content)

        for match in matches:
            call_args = match.group(1)
            used_params = re.findall(r"(\w+)\s*=", call_args)

            for param in used_params:
                if param not in expected_params and param not in ["self"]:
                    mismatches.append({
                        "method": method_name,
                        "wrong_param": param,
                        "expected_params": expected_params,
                        "file": str(service_file),
                    })

    return mismatches


def check_module(module_name: str) -> None:
    """Check a specific module for mismatches."""
    base_path = Path("app/business") / module_name

    if not base_path.exists():
        print(f"Module not found: {module_name}")
        return

    print(f"\n{'='*60}")
    print(f"Checking module: {module_name}")
    print(f"{'='*60}")

    # Check event mismatches
    events_file = base_path / "events.py"
    service_file = base_path / "service.py"

    event_mismatches = find_event_mismatches(events_file, service_file)
    if event_mismatches:
        print(f"\n❌ EVENT MISMATCHES FOUND:")
        for m in event_mismatches:
            print(f"  - {m['event']}: unexpected param '{m['wrong_param']}'")
            print(f"    Expected: {m['expected_params']}")
    else:
        print(f"\n✅ No event mismatches")

    # Check repository mismatches
    repo_file = base_path / "repository.py"

    repo_mismatches = find_repo_mismatches(repo_file, service_file)
    if repo_mismatches:
        print(f"\n❌ REPOSITORY MISMATCHES FOUND:")
        for m in repo_mismatches:
            print(f"  - {m['method']}: unexpected param '{m['wrong_param']}'")
            print(f"    Expected: {m['expected_params']}")
    else:
        print(f"\n✅ No repository mismatches")

    # Run mypy
    print(f"\n📝 Running mypy on {base_path}...")
    errors = run_mypy(str(base_path))

    # Filter to relevant errors
    arg_errors = [e for e in errors if "argument" in e.lower() or "keyword" in e.lower()]
    if arg_errors:
        print(f"\n❌ MYPY ARGUMENT ERRORS:")
        for error in arg_errors[:10]:  # Limit output
            print(f"  {error}")
    else:
        print(f"\n✅ No mypy argument errors")


def main():
    modules_to_check = ["rag", "chat", "documents", "search"]

    if len(sys.argv) > 1:
        if sys.argv[1] == "--all":
            pass  # Check all
        else:
            modules_to_check = [sys.argv[1]]

    for module in modules_to_check:
        check_module(module)

    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
