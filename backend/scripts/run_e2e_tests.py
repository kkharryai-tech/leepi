#!/usr/bin/env python3
"""
E2E Test Runner for Leepi.ai

Usage:
    python scripts/run_e2e_tests.py --prod              # All tests on Railway
    python scripts/run_e2e_tests.py --local             # All tests on Docker
    python scripts/run_e2e_tests.py --prod -m chat      # Chat tests only
    python scripts/run_e2e_tests.py --html-report       # Generate HTML report
    python scripts/run_e2e_tests.py --json-report       # Generate JSON report
"""

import os
import sys
import subprocess
import argparse
from datetime import datetime


# Configuration
RAILWAY_URL = "https://api.example.com"
LOCAL_URL = "http://localhost:8001"

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.join(BACKEND_DIR, "tests", "e2e")
REPORTS_DIR = os.path.join(BACKEND_DIR, "reports")


def ensure_reports_dir():
    """Ensure reports directory exists."""
    os.makedirs(REPORTS_DIR, exist_ok=True)


def build_pytest_command(args: argparse.Namespace) -> list:
    """Build the pytest command based on arguments."""
    cmd = ["python", "-m", "pytest", TESTS_DIR, "-v"]
    
    # Environment selection
    if args.local:
        cmd.extend(["--local"])
        os.environ["TEST_API_URL"] = LOCAL_URL
        print(f"🐳 Running against LOCAL Docker environment: {LOCAL_URL}")
    else:
        cmd.extend(["--prod"])
        os.environ["TEST_API_URL"] = RAILWAY_URL
        print(f"🚀 Running against PRODUCTION: {RAILWAY_URL}")
    
    # Marker selection
    if args.markers:
        cmd.extend(["-m", args.markers])
        print(f"📌 Running tests with markers: {args.markers}")
    
    # Report generation
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    if args.html_report:
        ensure_reports_dir()
        html_path = os.path.join(REPORTS_DIR, f"e2e_report_{timestamp}.html")
        cmd.extend([f"--html={html_path}", "--self-contained-html"])
        print(f"📊 HTML report: {html_path}")
    
    if args.json_report:
        ensure_reports_dir()
        json_path = os.path.join(REPORTS_DIR, f"e2e_report_{timestamp}.json")
        cmd.extend(["--json-report", f"--json-report-file={json_path}"])
        print(f"📋 JSON report: {json_path}")
    
    # Timeout for slow tests
    if args.timeout:
        cmd.extend([f"--timeout={args.timeout}"])
    
    # Skip slow tests unless explicitly included
    if args.skip_slow:
        if args.markers:
            cmd[-1] = f"{args.markers} and not slow"
        else:
            cmd.extend(["-m", "not slow"])
    
    # Verbose output
    if args.verbose:
        cmd.append("-vv")
    
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="E2E Test Runner for Leepi.ai",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_e2e_tests.py --prod                  # All tests on Railway
  python scripts/run_e2e_tests.py --local                 # All tests on Docker
  python scripts/run_e2e_tests.py --prod -m chat          # Chat tests only
  python scripts/run_e2e_tests.py --prod -m "auth or documents"  # Multiple markers
  python scripts/run_e2e_tests.py --html-report --json-report    # Generate reports
  python scripts/run_e2e_tests.py --skip-slow             # Skip slow tests
        """
    )
    
    # Environment
    env_group = parser.add_mutually_exclusive_group()
    env_group.add_argument(
        "--prod", 
        action="store_true", 
        default=True,
        help="Run tests against Railway production (default)"
    )
    env_group.add_argument(
        "--local", 
        action="store_true",
        help="Run tests against local Docker environment"
    )
    
    # Test selection
    parser.add_argument(
        "-m", "--markers",
        type=str,
        help="Pytest markers to filter tests (e.g., 'auth', 'chat', 'auth or documents')"
    )
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="Skip tests marked as 'slow'"
    )
    
    # Reporting
    parser.add_argument(
        "--html-report",
        action="store_true",
        help="Generate HTML report in reports/ directory"
    )
    parser.add_argument(
        "--json-report",
        action="store_true",
        help="Generate JSON report in reports/ directory"
    )
    
    # Other options
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout in seconds for each test (default: 120)"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Extra verbose output"
    )
    
    args = parser.parse_args()
    
    # Build and run command
    print("\n" + "=" * 60)
    print("Leepi.ai - E2E Test Runner")
    print("=" * 60 + "\n")
    
    cmd = build_pytest_command(args)
    
    print(f"\n📝 Command: {' '.join(cmd)}\n")
    print("=" * 60 + "\n")
    
    # Run pytest
    result = subprocess.run(cmd, cwd=BACKEND_DIR)
    
    print("\n" + "=" * 60)
    if result.returncode == 0:
        print("✅ All tests passed!")
    else:
        print(f"❌ Tests failed with exit code: {result.returncode}")
    print("=" * 60 + "\n")
    
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
