"""
Base ingester class with shared functionality for all data ingesters.
"""

import os
import sys
import time
import shutil
import requests
from pathlib import Path
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod


class BaseIngester(ABC):
    """Base class for all data ingesters."""

    def __init__(
        self,
        api_url: str = "http://localhost:8000",
        download_dir: Optional[Path] = None,
        auto_upload: bool = True,
        cleanup_after_upload: bool = True,
        verbose: bool = False,
    ):
        self.api_url = api_url.rstrip("/")
        self.download_dir = download_dir or Path(__file__).parent / "downloads"
        self.auto_upload = auto_upload
        self.cleanup_after_upload = cleanup_after_upload
        self.verbose = verbose

        # Ensure download directory exists
        self.download_dir.mkdir(parents=True, exist_ok=True)

        # Track downloaded files
        self.downloaded_files: List[Path] = []

    def log(self, message: str, force: bool = False):
        """Print log message if verbose mode is enabled."""
        if self.verbose or force:
            print(message)

    def log_progress(self, current: int, total: int, item: str = ""):
        """Print progress bar."""
        bar_length = 40
        filled = int(bar_length * current / total) if total > 0 else 0
        bar = "=" * filled + "-" * (bar_length - filled)
        percent = (current / total * 100) if total > 0 else 0
        item_str = f" - {item}" if item else ""
        sys.stdout.write(f"\r[{bar}] {percent:.1f}% ({current}/{total}){item_str}")
        sys.stdout.flush()
        if current == total:
            print()  # New line when complete

    def rate_limit(self, seconds: float):
        """Sleep to respect rate limits."""
        time.sleep(seconds)

    def download_file(
        self,
        url: str,
        filename: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> Optional[Path]:
        """Download a file from URL and save to download directory."""
        try:
            self.log(f"Downloading: {url}")
            response = requests.get(url, headers=headers, timeout=60)
            response.raise_for_status()

            file_path = self.download_dir / filename
            with open(file_path, "wb") as f:
                f.write(response.content)

            self.downloaded_files.append(file_path)
            self.log(f"Saved: {file_path}")
            return file_path

        except requests.RequestException as e:
            self.log(f"Error downloading {url}: {e}", force=True)
            return None

    def download_text(
        self,
        url: str,
        filename: str,
        headers: Optional[Dict[str, str]] = None,
        encoding: str = "utf-8",
    ) -> Optional[Path]:
        """Download text content and save to file."""
        try:
            self.log(f"Downloading: {url}")
            response = requests.get(url, headers=headers, timeout=60)
            response.raise_for_status()
            response.encoding = encoding

            file_path = self.download_dir / filename
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(response.text)

            self.downloaded_files.append(file_path)
            self.log(f"Saved: {file_path}")
            return file_path

        except requests.RequestException as e:
            self.log(f"Error downloading {url}: {e}", force=True)
            return None

    def save_text(self, content: str, filename: str) -> Path:
        """Save text content to a file."""
        file_path = self.download_dir / filename
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        self.downloaded_files.append(file_path)
        self.log(f"Saved: {file_path}")
        return file_path

    def upload_file(self, file_path: Path) -> Dict[str, Any]:
        """Upload a single file to the chatbot API."""
        upload_url = f"{self.api_url}/api/documents/upload"

        try:
            with open(file_path, "rb") as f:
                files = {"files": (file_path.name, f)}
                response = requests.post(upload_url, files=files, timeout=120)
                response.raise_for_status()
                result = response.json()
                self.log(f"Uploaded: {file_path.name} -> {result}")
                return result
        except requests.RequestException as e:
            self.log(f"Error uploading {file_path}: {e}", force=True)
            return {"error": str(e)}

    def upload_batch(self, file_paths: List[Path]) -> Dict[str, Any]:
        """Upload multiple files to the chatbot API in one request."""
        if not file_paths:
            return {"message": "No files to upload", "files_processed": 0}

        upload_url = f"{self.api_url}/api/documents/upload"

        try:
            files = []
            file_handles = []

            for path in file_paths:
                f = open(path, "rb")
                file_handles.append(f)
                files.append(("files", (path.name, f)))

            response = requests.post(upload_url, files=files, timeout=1800)
            response.raise_for_status()
            result = response.json()

            # Close all file handles
            for f in file_handles:
                f.close()

            self.log(f"Batch upload complete: {result}", force=True)
            return result

        except requests.RequestException as e:
            # Close any open file handles
            for f in file_handles:
                try:
                    f.close()
                except:
                    pass
            self.log(f"Error in batch upload: {e}", force=True)
            return {"error": str(e)}

    def cleanup(self):
        """Remove downloaded files after upload."""
        for file_path in self.downloaded_files:
            try:
                if file_path.exists():
                    file_path.unlink()
                    self.log(f"Cleaned up: {file_path}")
            except Exception as e:
                self.log(f"Error cleaning up {file_path}: {e}")
        self.downloaded_files.clear()

    def run(self, **kwargs) -> Dict[str, Any]:
        """
        Main entry point for running the ingester.
        Downloads data, optionally uploads, and optionally cleans up.
        """
        try:
            # Download data (implemented by subclass)
            self.log(f"Starting download...", force=True)
            downloaded = self.download(**kwargs)

            if not downloaded:
                return {
                    "success": False,
                    "message": "No files downloaded",
                    "files_downloaded": 0,
                }

            result = {
                "success": True,
                "files_downloaded": len(downloaded),
                "files": [str(f) for f in downloaded],
            }

            # Upload if enabled
            if self.auto_upload:
                self.log(f"\nUploading {len(downloaded)} files...", force=True)
                upload_result = self.upload_batch(downloaded)
                result["upload_result"] = upload_result

            # Cleanup if enabled
            if self.cleanup_after_upload and self.auto_upload:
                self.log("Cleaning up temporary files...", force=True)
                self.cleanup()
                result["cleaned_up"] = True

            return result

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    @abstractmethod
    def download(self, **kwargs) -> List[Path]:
        """
        Download data from the source.
        Must be implemented by subclasses.
        Returns list of downloaded file paths.
        """
        pass

    def check_api_health(self) -> bool:
        """Check if the chatbot API is accessible."""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False


def add_common_args(parser):
    """Add common CLI arguments to an argument parser."""
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=10,
        help="Maximum number of items to download (default: 10)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Custom download directory"
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Download only, don't upload to chatbot"
    )
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="Keep downloaded files after upload"
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000",
        help="Chatbot API URL (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be downloaded without actually downloading"
    )
    return parser
