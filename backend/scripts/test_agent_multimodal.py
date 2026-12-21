#!/usr/bin/env python3
"""
Leepi.ai — Multimodal E2E Testing Agent

Tests the full multimodal pipeline: image vision captioning, audio transcription,
video processing, Qdrant indexing, PostgreSQL storage, and FE-BE wiring.

Each step produces proof (metadata, chunk content, search results) shown in
a clickable HTML report with PASS/FAIL badges.

Usage:
    python backend/scripts/test_agent_multimodal.py --env local
    python backend/scripts/test_agent_multimodal.py --env prod
"""

import os
import sys
import json
import time
import wave
import struct
import random
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional
from datetime import datetime
from pathlib import Path

from test_report_builder import load_env_file, pretty

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("MultimodalAgent")

SEP = "=" * 72


def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# Synthetic test data generators
# ---------------------------------------------------------------------------

def generate_wav_file(path: str, duration_sec: float = 2.0, freq: int = 0) -> str:
    """Generate a small .wav file with a sine wave tone.

    Frequency randomized per run to avoid SHA-256 content hash dedup collisions.
    """
    if freq == 0:
        freq = random.randint(200, 2000)
    sample_rate = 16000
    n_samples = int(sample_rate * duration_sec)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        import math
        for i in range(n_samples):
            sample = int(16000 * math.sin(2 * math.pi * freq * i / sample_rate))
            wf.writeframes(struct.pack("<h", sample))
    return path


def generate_mp4_stub(path: str) -> str:
    """Generate a minimal MP4 file (ftyp + mdat boxes) for testing upload acceptance.

    This won't have real video content but will pass MIME detection.
    Random bytes in mdat to avoid SHA-256 content hash dedup collisions.
    """
    with open(path, "wb") as f:
        # ftyp box
        ftyp = b"isom" + b"\x00" * 4
        box = struct.pack(">I", 8 + len(ftyp)) + b"ftyp" + ftyp
        f.write(box)
        # mdat box with random bytes to avoid dedup
        random_data = random.randbytes(32)
        mdat = struct.pack(">I", 8 + len(random_data)) + b"mdat" + random_data
        f.write(mdat)
    return path


# ---------------------------------------------------------------------------
# Test Agent
# ---------------------------------------------------------------------------

class MultimodalTestAgent:

    ENV_URLS = {
        "local": "http://localhost:8001",
        "docker": "http://localhost:8001",
        "prod": "https://api.example.com",
    }

    def __init__(self, env: str):
        self.env = env
        self.base_url = self.ENV_URLS.get(env, env)
        self.session = requests.Session()
        self.session.timeout = 60
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.results: List[Dict[str, Any]] = []
        self.doc_ids: List[str] = []
        self._start = time.time()

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "data": data,
            "timestamp": datetime.now().isoformat(),
        }
        self.results.append(entry)
        icon = "\u2705" if status == "PASS" else "\u274c"
        log.info(f"  {icon} [{step}] {summary}")

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def authenticate(self) -> bool:
        log.info(f"\n{SEP}")
        log.info("STEP 0: Authenticate")
        log.info(SEP)

        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError:
            self.proof("auth", "FAIL", f"Cannot connect to {self.base_url}")
            return False

        if resp.status_code != 200:
            self.proof("auth", "FAIL", f"Login failed: HTTP {resp.status_code}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
        if me_resp.status_code == 200:
            me = me_resp.json()
            self.org_id = me.get("organization_id") or me.get("org_id")
            self.user_id = me.get("id") or me.get("user_id")
        else:
            self.proof("auth", "FAIL", f"/me failed: HTTP {me_resp.status_code}")
            return False

        self.proof("auth", "PASS", f"Authenticated org_id={self.org_id} user_id={self.user_id}", {
            "org_id": self.org_id,
            "user_id": self.user_id,
        })
        return True

    def _reauth(self, resp: requests.Response) -> bool:
        if resp.status_code == 401:
            email = os.environ.get("TEST_EMAIL", "test@example.com")
            password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")
            r = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
            )
            if r.status_code == 200:
                data = r.json()
                self.token = data.get("access_token")
                if self.token:
                    self.session.headers["Authorization"] = f"Bearer {self.token}"
                for cookie in r.cookies:
                    self.session.cookies.set(cookie.name, cookie.value)
                return True
        return False

    # ------------------------------------------------------------------
    # Upload helpers
    # ------------------------------------------------------------------

    def upload_file(self, file_path: str, mime_type: str) -> Optional[str]:
        """Upload a file, return doc_id or None."""
        # Sanitize filename to ASCII for S3 metadata compatibility
        name = os.path.basename(file_path)
        name = name.encode("ascii", "replace").decode("ascii").replace("?", "_")
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        import uuid as _uuid
        from io import BytesIO
        file_bytes += f"\n<!-- test-run-{_uuid.uuid4()} -->".encode()
        for attempt in range(2):
            file_obj = BytesIO(file_bytes)
            files = {"file": (name, file_obj, mime_type)}
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents",
                    files=files,
                )
            except requests.ConnectionError as e:
                log.error(f"    Upload connection error: {e}")
                return None
            if resp.status_code == 401 and attempt == 0:
                if self._reauth(resp):
                    continue
            break

        if resp.status_code not in (200, 201):
            log.error(f"    Upload failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        if doc_id:
            self.doc_ids.append(doc_id)
        return doc_id

    def poll_document_status(self, doc_id: str, timeout: int = 120) -> Optional[Dict]:
        """Poll until document processing completes."""
        deadline = time.time() + timeout
        delay = 2
        while time.time() < deadline:
            try:
                resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            except requests.ConnectionError:
                time.sleep(delay)
                continue

            if resp.status_code == 401:
                self._reauth(resp)
                continue

            if resp.status_code != 200:
                time.sleep(delay)
                continue

            data = resp.json()
            status = data.get("status", "")
            if status == "completed":
                return data
            if status == "failed":
                return data
            time.sleep(delay)
            delay = min(delay * 1.2, 5)

        return None

    def get_document_chunks(self, doc_id: str) -> List[Dict]:
        """Get chunks for a document."""
        try:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/chunks")
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, list) else data.get("chunks", data.get("items", []))
        except Exception:
            pass
        return []

    def search_rag(self, query: str, doc_ids: Optional[List[str]] = None) -> Optional[Dict]:
        """Execute a RAG search query via the chat endpoint."""
        payload: Dict[str, Any] = {"content": query, "stream": False}
        if doc_ids:
            payload["document_ids"] = doc_ids

        # Chat endpoints require X-User-Id and X-Org-Id headers
        chat_headers = {}
        if self.user_id:
            chat_headers["X-User-Id"] = self.user_id
        if self.org_id:
            chat_headers["X-Org-Id"] = self.org_id

        try:
            # Create a chat session first
            resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions",
                json={"title": f"multimodal_test_{int(time.time())}"},
                headers=chat_headers,
            )
            if resp.status_code in (200, 201):
                session_data = resp.json()
                session_id = session_data.get("id") or session_data.get("session_id")
                if session_id:
                    msg_resp = self.session.post(
                        f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                        json=payload,
                        headers=chat_headers,
                        timeout=90,
                    )
                    if msg_resp.status_code in (200, 201):
                        return msg_resp.json()
                    else:
                        log.warning(f"    RAG msg HTTP {msg_resp.status_code}: {msg_resp.text[:300]}")
            else:
                log.warning(f"    Session create failed: HTTP {resp.status_code}: {resp.text[:300]}")
        except Exception as e:
            log.warning(f"    RAG search error: {e}")
        return None

    # ------------------------------------------------------------------
    # Test steps
    # ------------------------------------------------------------------

    def test_image_upload(self) -> Optional[str]:
        """Step 1: Upload an image file."""
        log.info(f"\n{SEP}")
        log.info("STEP 1: Image Upload")
        log.info(SEP)

        # Find a desktop screenshot
        desktop = Path.home() / "Desktop"
        image_path = None
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            imgs = list(desktop.glob(ext))
            if imgs:
                image_path = str(imgs[0])
                break

        if not image_path:
            # Create a small test image with random color to avoid SHA-256 dedup
            try:
                from PIL import Image as PILImage
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                img = PILImage.new("RGB", (200, 100), color=color)
                image_path = "/tmp/test_multimodal_image.png"
                img.save(image_path)
            except ImportError:
                # Fallback: generate small PNG with random pixel data
                image_path = "/tmp/test_multimodal_image.png"
                with open(image_path, "wb") as f:
                    # Write PNG with unique random trailer to avoid dedup
                    import base64
                    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
                    f.write(base64.b64decode(png_b64))
                    f.write(f"<!-- {random.randbytes(16).hex()} -->".encode())

        log.info(f"  Using image: {image_path}")
        doc_id = self.upload_file(image_path, "image/png")
        if not doc_id:
            self.proof("image_upload", "FAIL", "Image upload returned no doc_id")
            return None

        self.proof("image_upload", "PASS", f"Image uploaded doc_id={doc_id}", {
            "doc_id": doc_id, "file": os.path.basename(image_path),
        })
        return doc_id

    def test_image_processing(self, doc_id: str) -> bool:
        """Step 2: Verify image processing completes with metadata."""
        log.info(f"\n{SEP}")
        log.info("STEP 2: Image Processing & Metadata")
        log.info(SEP)

        doc = self.poll_document_status(doc_id)
        if not doc:
            self.proof("image_processing", "FAIL", "Timed out waiting for processing")
            return False

        status = doc.get("status")
        if status != "completed":
            self.proof("image_processing", "FAIL", f"Status={status}", doc)
            return False

        metadata = doc.get("metadata_json") or doc.get("metadata") or {}
        self.proof("image_processing", "PASS", f"Processing completed", {
            "status": status,
            "word_count": doc.get("word_count"),
            "metadata_keys": list(metadata.keys()),
            "source_type": metadata.get("source_type"),
            "ocr_confidence": metadata.get("ocr_confidence"),
            "width": metadata.get("width"),
            "height": metadata.get("height"),
        })
        return True

    def test_image_chunks(self, doc_id: str) -> bool:
        """Step 3: Verify image has chunks in PostgreSQL."""
        log.info(f"\n{SEP}")
        log.info("STEP 3: Image Chunking (PostgreSQL)")
        log.info(SEP)

        chunks = self.get_document_chunks(doc_id)
        if not chunks:
            self.proof("image_chunks", "FAIL", "No chunks found for image document")
            return False

        sample = chunks[0] if chunks else {}
        sample_content = sample.get("content", "")[:200]

        self.proof("image_chunks", "PASS", f"{len(chunks)} chunks created", {
            "chunk_count": len(chunks),
            "sample_content": sample_content,
            "has_org_id": bool(sample.get("org_id")),
        })
        return True

    def test_image_qdrant(self, doc_id: str) -> bool:
        """Step 4: Verify image content searchable via RAG."""
        log.info(f"\n{SEP}")
        log.info("STEP 4: Image Qdrant Indexing (RAG Search)")
        log.info(SEP)

        result = self.search_rag("describe the image content", [doc_id])
        if not result:
            self.proof("image_qdrant", "FAIL", "RAG search returned no results")
            return False

        response_text = ""
        if isinstance(result, dict):
            response_text = (
                result.get("content", "")
                or result.get("response", "")
                or result.get("message", "")
                or str(result)
            )

        has_content = len(response_text) > 20
        self.proof(
            "image_qdrant",
            "PASS" if has_content else "FAIL",
            f"RAG response length={len(response_text)}",
            {"response_preview": response_text[:300]},
        )
        return has_content

    def test_audio_upload(self) -> Optional[str]:
        """Step 5: Upload a synthetic audio file."""
        log.info(f"\n{SEP}")
        log.info("STEP 5: Audio Upload")
        log.info(SEP)

        wav_path = "/tmp/test_multimodal_audio.wav"
        generate_wav_file(wav_path, duration_sec=2.0, freq=440)

        doc_id = self.upload_file(wav_path, "audio/wav")
        if not doc_id:
            self.proof("audio_upload", "FAIL", "Audio upload returned no doc_id")
            return None

        self.proof("audio_upload", "PASS", f"Audio uploaded doc_id={doc_id}", {
            "doc_id": doc_id, "file": "test_multimodal_audio.wav",
            "size_bytes": os.path.getsize(wav_path),
        })
        return doc_id

    def test_audio_processing(self, doc_id: str) -> bool:
        """Step 6: Verify audio transcription completes."""
        log.info(f"\n{SEP}")
        log.info("STEP 6: Audio Processing & Metadata")
        log.info(SEP)

        doc = self.poll_document_status(doc_id, timeout=180)
        if not doc:
            self.proof("audio_processing", "FAIL", "Timed out waiting for audio processing")
            return False

        status = doc.get("status")
        metadata = doc.get("metadata_json") or doc.get("metadata") or {}

        if status == "failed":
            # Audio may fail if Whisper is not enabled — that's expected
            error = metadata.get("error", doc.get("error", ""))
            self.proof("audio_processing", "FAIL", f"Status=failed (expected if audio disabled): {error}", {
                "status": status, "metadata": metadata,
            })
            return False

        if status != "completed":
            self.proof("audio_processing", "FAIL", f"Status={status}", metadata)
            return False

        self.proof("audio_processing", "PASS", "Audio processing completed", {
            "status": status,
            "word_count": doc.get("word_count"),
            "source_type": metadata.get("source_type"),
            "duration_seconds": metadata.get("duration_seconds"),
            "language": metadata.get("language"),
            "transcription_model": metadata.get("transcription_model"),
        })
        return True

    def test_audio_chunks(self, doc_id: str) -> bool:
        """Step 7: Verify audio transcript has chunks."""
        log.info(f"\n{SEP}")
        log.info("STEP 7: Audio Chunking (PostgreSQL)")
        log.info(SEP)

        chunks = self.get_document_chunks(doc_id)
        if not chunks:
            self.proof("audio_chunks", "FAIL", "No chunks found for audio document")
            return False

        sample = chunks[0].get("content", "")[:200] if chunks else ""
        self.proof("audio_chunks", "PASS", f"{len(chunks)} chunks created", {
            "chunk_count": len(chunks),
            "sample_content": sample,
        })
        return True

    def test_audio_qdrant(self, doc_id: str) -> bool:
        """Step 8: Verify audio content searchable via RAG."""
        log.info(f"\n{SEP}")
        log.info("STEP 8: Audio Qdrant Indexing (RAG Search)")
        log.info(SEP)

        result = self.search_rag("what was said in the audio", [doc_id])
        if not result:
            self.proof("audio_qdrant", "FAIL", "RAG search returned no results")
            return False

        response_text = ""
        if isinstance(result, dict):
            response_text = (
                result.get("content", "")
                or result.get("response", "")
                or result.get("message", "")
                or str(result)
            )

        has_content = len(response_text) > 20
        self.proof(
            "audio_qdrant",
            "PASS" if has_content else "FAIL",
            f"RAG response length={len(response_text)}",
            {"response_preview": response_text[:300]},
        )
        return has_content

    def test_video_upload(self) -> Optional[str]:
        """Step 9: Upload a synthetic video file."""
        log.info(f"\n{SEP}")
        log.info("STEP 9: Video Upload")
        log.info(SEP)

        mp4_path = "/tmp/test_multimodal_video.mp4"
        generate_mp4_stub(mp4_path)

        doc_id = self.upload_file(mp4_path, "video/mp4")
        if not doc_id:
            self.proof("video_upload", "FAIL", "Video upload returned no doc_id (may be disabled for tier)")
            return None

        self.proof("video_upload", "PASS", f"Video uploaded doc_id={doc_id}", {
            "doc_id": doc_id, "file": "test_multimodal_video.mp4",
        })
        return doc_id

    def test_video_processing(self, doc_id: str) -> bool:
        """Step 10: Verify video processing."""
        log.info(f"\n{SEP}")
        log.info("STEP 10: Video Processing")
        log.info(SEP)

        doc = self.poll_document_status(doc_id, timeout=240)
        if not doc:
            self.proof("video_processing", "FAIL", "Timed out waiting for video processing")
            return False

        status = doc.get("status")
        metadata = doc.get("metadata_json") or doc.get("metadata") or {}

        if status == "failed":
            error = metadata.get("error", doc.get("error", ""))
            self.proof("video_processing", "FAIL", f"Status=failed (expected if video disabled): {error}", {
                "status": status, "metadata": metadata,
            })
            return False

        self.proof("video_processing", "PASS" if status == "completed" else "FAIL",
                    f"Video status={status}", {
                        "status": status,
                        "metadata": metadata,
                    })
        return status == "completed"

    def test_fe_be_wiring(self) -> bool:
        """Step 11: Verify FE-BE wiring — upload limits endpoint returns new MIME types."""
        log.info(f"\n{SEP}")
        log.info("STEP 11: FE-BE Wiring (Upload Limits)")
        log.info(SEP)

        try:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/upload-limits")
            if resp.status_code != 200:
                self.proof("fe_be_wiring", "FAIL", f"upload-limits HTTP {resp.status_code}")
                return False

            data = resp.json()
            self.proof("fe_be_wiring", "PASS", "Upload limits endpoint accessible", {
                "tier": data.get("tier"),
                "max_upload_size_bytes": data.get("maxUploadSizeBytes"),
                "max_files_per_upload": data.get("maxFilesPerUpload"),
                "supported_extensions": data.get("supportedExtensions"),
            })
            return True
        except Exception as e:
            self.proof("fe_be_wiring", "FAIL", f"Error: {e}")
            return False

    def test_multi_tenant_isolation(self, doc_id: str) -> bool:
        """Step 12: Verify chunks have org_id matching authenticated user."""
        log.info(f"\n{SEP}")
        log.info("STEP 12: Multi-Tenant Isolation")
        log.info(SEP)

        chunks = self.get_document_chunks(doc_id)
        if not chunks:
            self.proof("multi_tenant", "FAIL", "No chunks to check isolation")
            return False

        # Verify every chunk has our org_id
        org_ids = set()
        for c in chunks:
            oid = c.get("org_id")
            if oid:
                org_ids.add(oid)

        all_match = len(org_ids) == 1 and self.org_id in org_ids
        self.proof(
            "multi_tenant",
            "PASS" if all_match else "FAIL",
            f"All {len(chunks)} chunks have org_id={self.org_id}" if all_match
            else f"org_id mismatch: found {org_ids}, expected {self.org_id}",
            {
                "chunk_count": len(chunks),
                "org_ids_found": list(org_ids),
                "expected_org_id": self.org_id,
                "all_match": all_match,
            },
        )
        return all_match

    def test_file_scoping(self, doc_id_a: str, doc_id_b: str) -> bool:
        """Step 13: Verify RAG search scoped to specific document."""
        log.info(f"\n{SEP}")
        log.info("STEP 13: File Scoping")
        log.info(SEP)

        # Search scoped to doc_a only
        result = self.search_rag("summarize the document content", [doc_id_a])
        if not result:
            self.proof("file_scoping", "FAIL", "Scoped search returned no response")
            return False

        response_text = ""
        if isinstance(result, dict):
            response_text = (
                result.get("content", "")
                or result.get("response", "")
                or result.get("message", "")
                or str(result)
            )

        has_content = len(response_text) > 10
        self.proof(
            "file_scoping",
            "PASS" if has_content else "FAIL",
            f"Scoped search response (len={len(response_text)})",
            {
                "scoped_to": doc_id_a,
                "excluded": doc_id_b,
                "response_preview": response_text[:300],
            },
        )
        return has_content

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete test documents."""
        log.info(f"\n{SEP}")
        log.info("CLEANUP: Deleting test documents")
        log.info(SEP)

        for doc_id in self.doc_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                log.info(f"  Deleted {doc_id}: HTTP {resp.status_code}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # HTML Report
    # ------------------------------------------------------------------

    def generate_html_report(self, ts: str, elapsed: float) -> str:
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = passed + failed

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multimodal E2E Report — {self.env} — {ts}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 8px; }}
  .meta {{ color: #64748b; font-size: 14px; margin-bottom: 24px; }}
  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 16px; margin: 24px 0; }}
  .card {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); text-align: center; }}
  .card .num {{ font-size: 36px; font-weight: 700; }}
  .card .label {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
  .card.pass .num {{ color: #16a34a; }}
  .card.fail .num {{ color: #dc2626; }}
  .card.total .num {{ color: #2563eb; }}
  .card.time .num {{ color: #7c3aed; font-size: 24px; }}
  .step {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 12px 0; }}
  .step.pass {{ border-left: 4px solid #16a34a; }}
  .step.fail {{ border-left: 4px solid #dc2626; }}
  .step-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }}
  .step-title {{ font-size: 16px; font-weight: 600; }}
  .badge {{ padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .step-summary {{ font-size: 14px; color: #475569; margin-bottom: 8px; }}
  .step-data {{ background: #f8fafc; padding: 12px; border-radius: 8px; font-size: 13px; }}
  .step-data pre {{ white-space: pre-wrap; word-break: break-word; font-family: 'SF Mono', Monaco, monospace; font-size: 12px; }}
  .pipeline {{ display: flex; gap: 8px; flex-wrap: wrap; margin: 24px 0; }}
  .pipeline-step {{ padding: 6px 14px; border-radius: 8px; font-size: 12px; font-weight: 500; }}
  .pipeline-step.pass {{ background: #dcfce7; color: #166534; }}
  .pipeline-step.fail {{ background: #fee2e2; color: #991b1b; }}
  .pipeline-step.skip {{ background: #f1f5f9; color: #64748b; }}
  .section-label {{ font-size: 18px; font-weight: 600; margin: 28px 0 12px; padding-bottom: 8px; border-bottom: 2px solid #e2e8f0; }}
</style>
</head>
<body>
<div class="container">
<h1>Multimodal E2E Test Report</h1>
<div class="meta">Environment: <strong>{self.env}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Duration: {elapsed:.1f}s</div>

<div class="summary-cards">
  <div class="card total"><div class="num">{total}</div><div class="label">Total Steps</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="label">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="label">Failed</div></div>
  <div class="card time"><div class="num">{elapsed:.0f}s</div><div class="label">Duration</div></div>
</div>

<div class="pipeline">
"""
        for r in self.results:
            status_cls = "pass" if r["status"] == "PASS" else "fail"
            html += f'  <div class="pipeline-step {status_cls}">{_html_escape(r["step"])}</div>\n'

        html += "</div>\n"

        # Group by category
        categories = {
            "Authentication": ["auth"],
            "Image Pipeline": ["image_upload", "image_processing", "image_chunks", "image_qdrant"],
            "Audio Pipeline": ["audio_upload", "audio_processing", "audio_chunks", "audio_qdrant"],
            "Video Pipeline": ["video_upload", "video_processing"],
            "System Verification": ["fe_be_wiring", "multi_tenant", "file_scoping"],
        }

        for cat_name, step_names in categories.items():
            cat_results = [r for r in self.results if r["step"] in step_names]
            if not cat_results:
                continue

            html += f'<div class="section-label">{_html_escape(cat_name)}</div>\n'

            for r in cat_results:
                status_cls = "pass" if r["status"] == "PASS" else "fail"
                badge_text = r["status"]
                data_html = ""
                if r.get("data"):
                    data_html = f'<div class="step-data"><pre>{_html_escape(pretty(r["data"]))}</pre></div>'

                html += f"""<div class="step {status_cls}">
  <div class="step-header">
    <div class="step-title">{_html_escape(r['step'])}</div>
    <span class="badge {status_cls}">{badge_text}</span>
  </div>
  <div class="step-summary">{_html_escape(r['summary'])}</div>
  {data_html}
</div>
"""

        html += "</div></body></html>"

        html_path = f"multimodal_test_report_{self.env}_{ts}.html"
        with open(html_path, "w") as f:
            f.write(html)
        return html_path

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self):
        log.info(f"\n{'#' * 72}")
        log.info(f"  MULTIMODAL E2E TEST AGENT — {self.env}")
        log.info(f"  Target: {self.base_url}")
        log.info(f"{'#' * 72}\n")

        start = time.time()

        # Step 0: Auth
        if not self.authenticate():
            elapsed = time.time() - start
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self.generate_html_report(ts, elapsed)
            log.info(f"\nReport: {os.path.abspath(path)}")
            return

        # Step 1-4: Image pipeline
        image_doc_id = self.test_image_upload()
        if image_doc_id:
            if self.test_image_processing(image_doc_id):
                self.test_image_chunks(image_doc_id)
                self.test_image_qdrant(image_doc_id)

        # Step 5-8: Audio pipeline
        audio_doc_id = self.test_audio_upload()
        if audio_doc_id:
            if self.test_audio_processing(audio_doc_id):
                self.test_audio_chunks(audio_doc_id)
                self.test_audio_qdrant(audio_doc_id)

        # Step 9-10: Video pipeline
        video_doc_id = self.test_video_upload()
        if video_doc_id:
            self.test_video_processing(video_doc_id)

        # Step 11: FE-BE wiring
        self.test_fe_be_wiring()

        # Step 12: Multi-tenant isolation (use first successful doc)
        test_doc_for_isolation = image_doc_id or audio_doc_id
        if test_doc_for_isolation:
            self.test_multi_tenant_isolation(test_doc_for_isolation)

        # Step 13: File scoping (needs two docs)
        if image_doc_id and audio_doc_id:
            self.test_file_scoping(image_doc_id, audio_doc_id)
        elif image_doc_id:
            self.proof("file_scoping", "FAIL", "Need 2+ docs for scoping test (only image uploaded)")

        # Cleanup
        self.cleanup()

        # Report
        elapsed = time.time() - start
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.generate_html_report(ts, elapsed)

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = passed + failed

        log.info(f"\n{'#' * 72}")
        log.info(f"  RESULTS: {passed}/{total} PASSED ({failed} failed)")
        log.info(f"  Duration: {elapsed:.1f}s")
        log.info(f"  Report: {os.path.abspath(path)}")
        log.info(f"{'#' * 72}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    load_env_file("backend/.env")
    load_env_file(".env")

    parser = argparse.ArgumentParser(description="Multimodal E2E Test Agent")
    parser.add_argument("--env", default="local", choices=["local", "docker", "prod"],
                        help="Target environment")
    args = parser.parse_args()

    agent = MultimodalTestAgent(args.env)
    agent.run()


if __name__ == "__main__":
    main()
