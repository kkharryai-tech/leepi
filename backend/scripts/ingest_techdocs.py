#!/usr/bin/env python3
"""
Technical Documentation Ingester

Downloads technical documentation from various sources and uploads to the RAG chatbot.

Usage:
    # Download from predefined source
    python ingest_techdocs.py --source python

    # Download from GitHub repo docs folder
    python ingest_techdocs.py --github langchain-ai/langchain --path docs/

    # Download ReadTheDocs project
    python ingest_techdocs.py --readthedocs requests

    # Download multiple predefined sources
    python ingest_techdocs.py --sources python fastapi langchain
"""

import argparse
import re
import zipfile
import io
import os
from pathlib import Path
from typing import List, Optional, Dict, Any
from base_ingester import BaseIngester, add_common_args

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    print("Please install dependencies: pip install requests beautifulsoup4")
    exit(1)


class TechDocsIngester(BaseIngester):
    """Ingester for technical documentation."""

    # Predefined documentation sources
    SOURCES = {
        "python": {
            "name": "Python Documentation",
            "type": "pdf_zip",
            "url": "https://docs.python.org/3/archives/python-3.12.0-docs-pdf-a4.zip",
            "description": "Official Python 3.12 documentation",
        },
        "fastapi": {
            "name": "FastAPI Documentation",
            "type": "github",
            "repo": "tiangolo/fastapi",
            "path": "docs/en/docs",
            "description": "FastAPI framework documentation",
        },
        "langchain": {
            "name": "LangChain Documentation",
            "type": "github",
            "repo": "langchain-ai/langchain",
            "path": "docs/docs",
            "description": "LangChain framework documentation",
        },
        "react": {
            "name": "React Documentation",
            "type": "github",
            "repo": "reactjs/react.dev",
            "path": "src/content/learn",
            "description": "React.js learning documentation",
        },
        "flask": {
            "name": "Flask Documentation",
            "type": "github",
            "repo": "pallets/flask",
            "path": "docs",
            "description": "Flask web framework documentation",
        },
        "django": {
            "name": "Django Documentation",
            "type": "readthedocs",
            "project": "django",
            "description": "Django web framework documentation",
        },
        "numpy": {
            "name": "NumPy Documentation",
            "type": "github",
            "repo": "numpy/numpy",
            "path": "doc/source",
            "description": "NumPy scientific computing documentation",
        },
        "pandas": {
            "name": "Pandas Documentation",
            "type": "github",
            "repo": "pandas-dev/pandas",
            "path": "doc/source",
            "description": "Pandas data analysis documentation",
        },
        "scikit-learn": {
            "name": "Scikit-learn Documentation",
            "type": "github",
            "repo": "scikit-learn/scikit-learn",
            "path": "doc",
            "description": "Scikit-learn machine learning documentation",
        },
        "pytorch": {
            "name": "PyTorch Tutorials",
            "type": "github",
            "repo": "pytorch/tutorials",
            "path": "beginner_source",
            "description": "PyTorch beginner tutorials",
        },
    }

    GITHUB_API_URL = "https://api.github.com"
    GITHUB_RAW_URL = "https://raw.githubusercontent.com"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "RAGChatbotIngester/1.0 (Educational purposes)",
            "Accept": "application/vnd.github.v3+json",
        })

        # Add GitHub token if available
        github_token = os.environ.get("GITHUB_TOKEN")
        if github_token:
            self.session.headers["Authorization"] = f"token {github_token}"

    def list_sources(self) -> None:
        """Print available predefined sources."""
        print("\nAvailable documentation sources:\n")
        for key, source in self.SOURCES.items():
            print(f"  {key:15} - {source['name']}")
            print(f"                   {source['description']}")
        print()

    def download_github_docs(
        self,
        repo: str,
        path: str = "docs",
        branch: str = "main",
        limit: int = 50,
    ) -> List[Path]:
        """Download documentation files from a GitHub repository."""
        downloaded = []

        # Get contents of the docs directory
        api_url = f"{self.GITHUB_API_URL}/repos/{repo}/contents/{path}"
        params = {"ref": branch}

        try:
            response = self.session.get(api_url, params=params, timeout=30)

            # Try 'master' branch if 'main' fails
            if response.status_code == 404 and branch == "main":
                params["ref"] = "master"
                response = self.session.get(api_url, params=params, timeout=30)

            response.raise_for_status()
            contents = response.json()

            if not isinstance(contents, list):
                self.log(f"Unexpected response format from GitHub", force=True)
                return []

            # Filter for markdown and rst files
            doc_files = [
                f for f in contents
                if f.get("type") == "file" and
                f.get("name", "").lower().endswith((".md", ".rst", ".txt"))
            ][:limit]

            if not doc_files:
                self.log(f"No documentation files found in {path}", force=True)
                return []

            total = len(doc_files)
            for i, file_info in enumerate(doc_files, 1):
                name = file_info.get("name", "unknown")
                self.log_progress(i, total, name[:30])

                # Download raw file
                raw_url = file_info.get("download_url")
                if raw_url:
                    safe_name = self._sanitize_filename(repo, name)
                    file_path = self.download_text(raw_url, safe_name)
                    if file_path:
                        downloaded.append(file_path)

                self.rate_limit(0.5)

            print()  # New line after progress

        except requests.RequestException as e:
            self.log(f"Error accessing GitHub: {e}", force=True)

        return downloaded

    def download_pdf_zip(self, url: str, source_name: str) -> List[Path]:
        """Download and extract PDFs from a zip file."""
        downloaded = []

        try:
            self.log(f"Downloading zip from {url}")
            response = self.session.get(url, timeout=120)
            response.raise_for_status()

            # Extract PDFs from zip
            with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
                pdf_files = [f for f in zf.namelist() if f.endswith(".pdf")]

                total = len(pdf_files)
                for i, pdf_name in enumerate(pdf_files, 1):
                    self.log_progress(i, total, os.path.basename(pdf_name)[:30])

                    # Extract file
                    content = zf.read(pdf_name)
                    safe_name = f"{source_name}_{os.path.basename(pdf_name)}"
                    file_path = self.download_dir / safe_name

                    with open(file_path, "wb") as f:
                        f.write(content)

                    self.downloaded_files.append(file_path)
                    downloaded.append(file_path)

                print()  # New line after progress

        except Exception as e:
            self.log(f"Error downloading zip: {e}", force=True)

        return downloaded

    def download_readthedocs(self, project: str) -> List[Path]:
        """Download documentation from ReadTheDocs as PDF."""
        downloaded = []

        # RTD PDF download URL pattern
        pdf_url = f"https://{project}.readthedocs.io/_/downloads/en/stable/pdf/"

        try:
            self.log(f"Downloading from ReadTheDocs: {project}")
            response = self.session.get(pdf_url, timeout=120, allow_redirects=True)
            response.raise_for_status()

            filename = f"readthedocs_{project}.pdf"
            file_path = self.download_dir / filename

            with open(file_path, "wb") as f:
                f.write(response.content)

            self.downloaded_files.append(file_path)
            downloaded.append(file_path)
            self.log(f"Downloaded: {filename}")

        except Exception as e:
            self.log(f"Error downloading from ReadTheDocs: {e}", force=True)
            self.log("Note: Not all RTD projects have PDF downloads enabled", force=True)

        return downloaded

    def _sanitize_filename(self, repo: str, filename: str) -> str:
        """Create a safe filename from repo and file name."""
        repo_part = repo.replace("/", "_")
        safe = re.sub(r'[<>:"/\\|?*]', "_", filename)
        # Convert .md and .rst to .txt for API compatibility
        if safe.endswith(".md"):
            safe = safe[:-3] + ".txt"
        elif safe.endswith(".rst"):
            safe = safe[:-4] + ".txt"
        return f"github_{repo_part}_{safe}"

    def _convert_markdown_to_text(self, content: str) -> str:
        """Convert markdown to plain text (basic conversion)."""
        # Remove code blocks
        content = re.sub(r"```[\s\S]*?```", "", content)
        content = re.sub(r"`[^`]+`", "", content)

        # Convert headers
        content = re.sub(r"#{1,6}\s*", "", content)

        # Remove links but keep text
        content = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", content)

        # Remove images
        content = re.sub(r"!\[([^\]]*)\]\([^)]+\)", "", content)

        # Remove bold/italic markers
        content = re.sub(r"\*\*([^*]+)\*\*", r"\1", content)
        content = re.sub(r"\*([^*]+)\*", r"\1", content)
        content = re.sub(r"__([^_]+)__", r"\1", content)
        content = re.sub(r"_([^_]+)_", r"\1", content)

        # Remove HTML tags
        content = re.sub(r"<[^>]+>", "", content)

        # Clean up whitespace
        content = re.sub(r"\n{3,}", "\n\n", content)

        return content.strip()

    def download(
        self,
        sources: Optional[List[str]] = None,
        github: Optional[str] = None,
        github_path: str = "docs",
        readthedocs: Optional[str] = None,
        limit: int = 50,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download technical documentation.

        Args:
            sources: List of predefined source names
            github: GitHub repo in format "owner/repo"
            github_path: Path within the GitHub repo
            readthedocs: ReadTheDocs project name
            limit: Maximum number of files per source
            dry_run: If True, only show what would be downloaded

        Returns:
            List of downloaded file paths
        """
        downloaded = []

        # Collect all download tasks
        tasks = []

        if sources:
            for source_name in sources:
                if source_name in self.SOURCES:
                    tasks.append(("predefined", source_name, self.SOURCES[source_name]))
                else:
                    self.log(f"Unknown source: {source_name}. Use --list to see available sources.", force=True)

        if github:
            tasks.append(("github", github, {"path": github_path}))

        if readthedocs:
            tasks.append(("readthedocs", readthedocs, {}))

        # Default: download FastAPI docs
        if not tasks:
            tasks.append(("predefined", "fastapi", self.SOURCES["fastapi"]))

        if dry_run:
            print(f"\nDry run - would download from {len(tasks)} source(s):")
            for task_type, name, config in tasks:
                if task_type == "predefined":
                    print(f"  - {config.get('name', name)}: {config.get('description', '')}")
                elif task_type == "github":
                    print(f"  - GitHub: {name}/{config.get('path', 'docs')}")
                elif task_type == "readthedocs":
                    print(f"  - ReadTheDocs: {name}")
            return []

        # Execute download tasks
        for task_type, name, config in tasks:
            self.log(f"\nDownloading from {name}...", force=True)

            if task_type == "predefined":
                source_type = config.get("type")

                if source_type == "github":
                    files = self.download_github_docs(
                        repo=config["repo"],
                        path=config.get("path", "docs"),
                        limit=limit,
                    )
                    downloaded.extend(files)

                elif source_type == "pdf_zip":
                    files = self.download_pdf_zip(config["url"], name)
                    downloaded.extend(files)

                elif source_type == "readthedocs":
                    files = self.download_readthedocs(config["project"])
                    downloaded.extend(files)

            elif task_type == "github":
                files = self.download_github_docs(
                    repo=name,
                    path=config.get("path", "docs"),
                    limit=limit,
                )
                downloaded.extend(files)

            elif task_type == "readthedocs":
                files = self.download_readthedocs(name)
                downloaded.extend(files)

        self.log(f"\nTotal downloaded: {len(downloaded)} files", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download technical documentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --sources python fastapi
  %(prog)s --github langchain-ai/langchain --path docs/docs
  %(prog)s --readthedocs requests
  %(prog)s --list
        """,
    )

    # Tech docs-specific arguments
    parser.add_argument(
        "--sources",
        type=str,
        nargs="+",
        help="Predefined source names (use --list to see available)",
    )
    parser.add_argument(
        "--source",
        type=str,
        help="Single predefined source name",
    )
    parser.add_argument(
        "--github",
        type=str,
        help="GitHub repository (format: owner/repo)",
    )
    parser.add_argument(
        "--path",
        type=str,
        default="docs",
        help="Path within GitHub repo (default: docs)",
    )
    parser.add_argument(
        "--readthedocs",
        type=str,
        help="ReadTheDocs project name",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available predefined sources",
    )

    # Add common arguments
    add_common_args(parser)

    args = parser.parse_args()

    # Create ingester (needed for list)
    ingester = TechDocsIngester(
        api_url=args.api_url,
        download_dir=Path(args.output) if args.output else None,
        auto_upload=not args.no_upload,
        cleanup_after_upload=not args.no_cleanup,
        verbose=args.verbose,
    )

    # List sources if requested
    if args.list:
        ingester.list_sources()
        return

    # Combine --source and --sources
    sources = args.sources or []
    if args.source:
        sources.append(args.source)

    # Check API health if uploading
    if not args.no_upload and not args.dry_run:
        if not ingester.check_api_health():
            print(f"Warning: Cannot connect to API at {args.api_url}")
            print("Files will be downloaded but not uploaded.")
            ingester.auto_upload = False

    # Run ingester
    result = ingester.run(
        sources=sources if sources else None,
        github=args.github,
        github_path=args.path,
        readthedocs=args.readthedocs,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    # Print summary
    if result.get("success"):
        print(f"\nSuccess! Downloaded {result.get('files_downloaded', 0)} files.")
        if "upload_result" in result:
            upload = result["upload_result"]
            print(f"Uploaded: {upload.get('files_processed', 0)} files, {upload.get('total_chunks', 0)} chunks")
    else:
        print(f"\nFailed: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
