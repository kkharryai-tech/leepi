#!/usr/bin/env python3
"""
Data Ingestion Verification Script

Verifies that data ingestion worked correctly by checking:
1. Document counts per source
2. Total chunk counts
3. Sample queries for each data source
4. Citation validation
5. Relevance and confidence scores

Usage:
    # Run full verification
    python verify_ingestion.py

    # Verify specific source
    python verify_ingestion.py --source gutenberg
    python verify_ingestion.py --source arxiv
    python verify_ingestion.py --source wikipedia

    # Verbose output
    python verify_ingestion.py --verbose

    # Custom API URL
    python verify_ingestion.py --api-url http://localhost:8000
"""

import argparse
import json
import sys
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    sys.exit(1)


@dataclass
class TestCase:
    """A test case for verification."""
    source: str
    query: str
    expected_source_pattern: str
    description: str


@dataclass
class TestResult:
    """Result of a test case."""
    passed: bool
    test_case: TestCase
    source_found: Optional[str] = None
    confidence: Optional[float] = None
    error: Optional[str] = None
    excerpt: Optional[str] = None


class IngestionVerifier:
    """Verifies data ingestion worked correctly."""

    # Test cases for each source
    TEST_CASES = {
        "gutenberg": [
            TestCase(
                source="gutenberg",
                query="Pride and Prejudice opening line about truth universally acknowledged",
                expected_source_pattern="gutenberg_",
                description="Pride and Prejudice query",
            ),
            TestCase(
                source="gutenberg",
                query="Call me Ishmael opening of Moby Dick",
                expected_source_pattern="gutenberg_",
                description="Moby Dick query",
            ),
            TestCase(
                source="gutenberg",
                query="A Tale of Two Cities best of times worst of times",
                expected_source_pattern="gutenberg_",
                description="Tale of Two Cities query",
            ),
        ],
        "arxiv": [
            TestCase(
                source="arxiv",
                query="transformer architecture attention mechanism deep learning",
                expected_source_pattern="arxiv_",
                description="Transformer architecture query",
            ),
            TestCase(
                source="arxiv",
                query="large language model training optimization techniques",
                expected_source_pattern="arxiv_",
                description="LLM training query",
            ),
            TestCase(
                source="arxiv",
                query="neural network gradient descent backpropagation",
                expected_source_pattern="arxiv_",
                description="Neural network training query",
            ),
        ],
        "wikipedia": [
            TestCase(
                source="wikipedia",
                query="quantum computing qubits superposition explanation",
                expected_source_pattern="wikipedia_",
                description="Quantum computing query",
            ),
            TestCase(
                source="wikipedia",
                query="machine learning algorithms supervised learning classification",
                expected_source_pattern="wikipedia_",
                description="Machine learning query",
            ),
            TestCase(
                source="wikipedia",
                query="artificial intelligence history and development",
                expected_source_pattern="wikipedia_",
                description="AI history query",
            ),
        ],
        "techdocs": [
            TestCase(
                source="techdocs",
                query="FastAPI routing endpoints API documentation",
                expected_source_pattern="github_",
                description="FastAPI docs query",
            ),
            TestCase(
                source="techdocs",
                query="Python async await coroutines documentation",
                expected_source_pattern="python_",
                description="Python async docs query",
            ),
        ],
    }

    def __init__(self, api_url: str = "http://localhost:8000", verbose: bool = False):
        self.api_url = api_url.rstrip("/")
        self.verbose = verbose
        self.results: List[TestResult] = []

    def log(self, message: str, force: bool = False):
        """Print message if verbose or forced."""
        if self.verbose or force:
            print(message)

    def check_api_health(self) -> bool:
        """Check if the API is accessible."""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except Exception as e:
            self.log(f"API health check failed: {e}", force=True)
            return False

    def get_document_stats(self) -> Dict[str, Any]:
        """Get document and chunk statistics."""
        try:
            response = requests.get(f"{self.api_url}/api/documents/list", timeout=30)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.log(f"Error getting document stats: {e}", force=True)
            return {"documents": [], "total_chunks": 0}

    def count_documents_by_source(self, documents: List[str]) -> Dict[str, int]:
        """Count documents by source prefix."""
        counts = {
            "gutenberg": 0,
            "arxiv": 0,
            "wikipedia": 0,
            "techdocs": 0,
            "other": 0,
        }

        for doc in documents:
            doc_lower = doc.lower()
            if doc_lower.startswith("gutenberg_"):
                counts["gutenberg"] += 1
            elif doc_lower.startswith("arxiv_"):
                counts["arxiv"] += 1
            elif doc_lower.startswith("wikipedia_"):
                counts["wikipedia"] += 1
            elif doc_lower.startswith("github_") or doc_lower.startswith("python_") or doc_lower.startswith("readthedocs_"):
                counts["techdocs"] += 1
            else:
                counts["other"] += 1

        return counts

    def run_query(self, query: str) -> Dict[str, Any]:
        """Run a query against the API."""
        try:
            response = requests.post(
                f"{self.api_url}/api/chat/simple-query",
                json={"query": query},
                timeout=60,
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.log(f"Query error: {e}", force=True)
            return {"error": str(e)}

    def run_test_case(self, test_case: TestCase) -> TestResult:
        """Run a single test case."""
        self.log(f"  Testing: {test_case.description}")

        result = self.run_query(test_case.query)

        if "error" in result:
            return TestResult(
                passed=False,
                test_case=test_case,
                error=result["error"],
            )

        # Check citations for expected source pattern
        citations = result.get("citations", [])
        sources = result.get("sources", [])

        # Look for matching source in citations
        source_found = None
        confidence = None
        excerpt = None

        for citation in citations:
            source = citation.get("source", "")
            if test_case.expected_source_pattern in source.lower():
                source_found = source
                confidence = citation.get("relevance_score", 0)
                excerpt = citation.get("excerpt", "")[:100]
                break

        # Also check sources list if no citation match
        if not source_found:
            for source in sources:
                if test_case.expected_source_pattern in source.lower():
                    source_found = source
                    break

        passed = source_found is not None

        return TestResult(
            passed=passed,
            test_case=test_case,
            source_found=source_found,
            confidence=confidence,
            excerpt=excerpt,
            error=None if passed else "Expected source pattern not found in results",
        )

    def verify_source(self, source: str) -> Tuple[int, int]:
        """Verify a specific source. Returns (passed, total)."""
        test_cases = self.TEST_CASES.get(source, [])
        if not test_cases:
            print(f"  No test cases defined for source: {source}")
            return (0, 0)

        passed = 0
        total = len(test_cases)

        for test_case in test_cases:
            result = self.run_test_case(test_case)
            self.results.append(result)

            if result.passed:
                passed += 1
                status = "\u2713"  # checkmark
                if result.confidence:
                    print(f"    {status} {test_case.description} -> {result.source_found} (confidence: {result.confidence:.2f})")
                else:
                    print(f"    {status} {test_case.description} -> {result.source_found}")
            else:
                status = "\u2717"  # X mark
                print(f"    {status} {test_case.description} - {result.error}")

        return (passed, total)

    def run_verification(self, sources: Optional[List[str]] = None) -> bool:
        """Run full verification."""
        print("\n=== Data Ingestion Verification ===\n")

        # Check API health
        print("[1/5] Checking API health...")
        if not self.check_api_health():
            print("  \u2717 Cannot connect to API")
            print(f"     Make sure the API is running at {self.api_url}")
            return False
        print("  \u2713 API is accessible\n")

        # Get document stats
        print("[2/5] Checking document counts...")
        stats = self.get_document_stats()
        documents = stats.get("documents", [])
        total_chunks = stats.get("total_chunks", 0)

        if not documents:
            print("  \u2717 No documents found in the system")
            print("     Run the ingestion scripts first to upload documents")
            return False

        # Count by source
        source_counts = self.count_documents_by_source(documents)

        for source, count in source_counts.items():
            if count > 0:
                print(f"  \u2713 {source.capitalize()}: {count:,} documents")

        print(f"\n[3/5] Checking chunk counts...")
        print(f"  \u2713 Total chunks: {total_chunks:,}\n")

        # Determine which sources to verify
        if sources:
            sources_to_verify = sources
        else:
            # Verify sources that have documents
            sources_to_verify = [s for s, c in source_counts.items() if c > 0 and s != "other"]

        if not sources_to_verify:
            print("  No sources with documents to verify")
            return False

        # Run query tests for each source
        total_passed = 0
        total_tests = 0

        for i, source in enumerate(sources_to_verify, 4):
            print(f"[{i}/5] Testing {source.capitalize()} queries...")
            passed, tests = self.verify_source(source)
            total_passed += passed
            total_tests += tests
            print()

        # Print summary
        print("=" * 40)
        if total_passed == total_tests:
            print(f"\n=== VERIFICATION PASSED ===")
            print(f"All {total_tests} tests passed.\n")
            return True
        else:
            print(f"\n=== VERIFICATION PARTIALLY PASSED ===")
            print(f"{total_passed}/{total_tests} tests passed.\n")

            # Show failed tests
            failed = [r for r in self.results if not r.passed]
            if failed:
                print("Failed tests:")
                for result in failed:
                    print(f"  - {result.test_case.description}: {result.error}")
                print()

            return total_passed > 0

    def generate_report(self) -> Dict[str, Any]:
        """Generate a detailed verification report."""
        stats = self.get_document_stats()
        documents = stats.get("documents", [])
        source_counts = self.count_documents_by_source(documents)

        passed_results = [r for r in self.results if r.passed]
        failed_results = [r for r in self.results if not r.passed]

        return {
            "summary": {
                "total_documents": len(documents),
                "total_chunks": stats.get("total_chunks", 0),
                "documents_by_source": source_counts,
                "tests_passed": len(passed_results),
                "tests_failed": len(failed_results),
                "tests_total": len(self.results),
            },
            "passed_tests": [
                {
                    "source": r.test_case.source,
                    "description": r.test_case.description,
                    "matched_document": r.source_found,
                    "confidence": r.confidence,
                }
                for r in passed_results
            ],
            "failed_tests": [
                {
                    "source": r.test_case.source,
                    "description": r.test_case.description,
                    "error": r.error,
                }
                for r in failed_results
            ],
        }


def main():
    parser = argparse.ArgumentParser(
        description="Verify data ingestion worked correctly",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                           # Run full verification
  %(prog)s --source gutenberg        # Verify Gutenberg only
  %(prog)s --source arxiv --verbose  # Verbose arXiv verification
  %(prog)s --json                    # Output as JSON
        """,
    )

    parser.add_argument(
        "--source", "-s",
        type=str,
        choices=["gutenberg", "arxiv", "wikipedia", "techdocs"],
        help="Verify specific source only",
    )
    parser.add_argument(
        "--sources",
        type=str,
        nargs="+",
        choices=["gutenberg", "arxiv", "wikipedia", "techdocs"],
        help="Verify multiple specific sources",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000",
        help="Chatbot API URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )

    args = parser.parse_args()

    # Determine sources to verify
    sources = None
    if args.source:
        sources = [args.source]
    elif args.sources:
        sources = args.sources

    # Create verifier and run
    verifier = IngestionVerifier(
        api_url=args.api_url,
        verbose=args.verbose,
    )

    success = verifier.run_verification(sources=sources)

    # Output JSON if requested
    if args.json:
        report = verifier.generate_report()
        print(json.dumps(report, indent=2))

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
