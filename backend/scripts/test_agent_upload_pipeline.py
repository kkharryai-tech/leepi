#!/usr/bin/env python3
"""
E2E Upload Pipeline Test Agent
================================
Tests the full upload → process → chunks → enrichment pipeline for 5 file types:
  1. PDF   (100KB+ synthetic, text-rich)
  2. TXT   (100KB+ synthetic prose)
  3. Audio (100KB+ WAV, sine-wave tone)
  4. Video (100KB+ MP4 with real audio+video tracks via ffmpeg)
  5. URL   (Wikipedia article via URL ingestion)

For each file type:
  - Measures upload latency (ms)
  - Polls until processing completes (or fails)
  - Measures total processing time (ms)
  - Retrieves chunks + enrichment metadata (entities, keywords)
  - Verifies document metadata (status, chunk_count, word_count, detected_vertical)
  - Optionally runs a RAG chat query scoped to the uploaded document

Outputs a clickable HTML report with per-file-type results.

Usage:
  python backend/scripts/test_agent_upload_pipeline.py --env prod
  python backend/scripts/test_agent_upload_pipeline.py --env docker
  python backend/scripts/test_agent_upload_pipeline.py --env prod --skip-chat
"""

from __future__ import annotations

import argparse
import html as html_mod
import io
import json
import logging
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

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
log = logging.getLogger("UploadPipelineAgent")

SEP = "=" * 72
THIN = "-" * 72


# ---------------------------------------------------------------------------
# Synthetic file generators — each produces >= 100 KB
# ---------------------------------------------------------------------------

def generate_pdf_bytes(min_kb: int = 120) -> Tuple[bytes, int]:
    """Generate a synthetic PDF with enough text to exceed min_kb.

    Returns (pdf_bytes, page_count).
    Uses PyMuPDF (fitz) for reliable PDF generation.
    """
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError:
        log.error("PyMuPDF (fitz) not installed — cannot generate PDF")
        sys.exit(1)

    doc = fitz.open()
    page_width, page_height = 595, 842  # A4
    margin = 50
    usable_width = page_width - 2 * margin
    font_size = 11
    line_height = font_size * 1.3

    # Substantial text corpus — will be repeated as needed
    corpus_paragraphs = [
        "The theory of general relativity, proposed by Albert Einstein in 1915, fundamentally changed our "
        "understanding of gravity. Rather than viewing gravity as a force acting between masses, Einstein "
        "described it as a curvature of spacetime caused by the presence of mass and energy. This elegant "
        "framework unified space and time into a single four-dimensional manifold.",

        "Photosynthesis is the process by which green plants and certain other organisms transform light "
        "energy into chemical energy. During photosynthesis in green plants, light energy is captured and "
        "used to convert water, carbon dioxide, and minerals into oxygen and energy-rich organic compounds. "
        "The overall equation for photosynthesis is: 6CO2 + 6H2O + light energy → C6H12O6 + 6O2.",

        "The Renaissance was a fervent period of European cultural, artistic, political and economic rebirth "
        "following the Middle Ages. Generally described as taking place from the 14th century to the 17th "
        "century, the Renaissance promoted the rediscovery of classical philosophy, literature and art. "
        "Some of the greatest thinkers, authors, statesmen, scientists and artists in human history thrived "
        "during this era.",

        "Machine learning is a subset of artificial intelligence that provides systems the ability to "
        "automatically learn and improve from experience without being explicitly programmed. Machine "
        "learning focuses on the development of computer programs that can access data and use it to learn "
        "for themselves. The process of learning begins with observations or data, such as examples, direct "
        "experience, or instruction, in order to look for patterns in data.",

        "The human cardiovascular system consists of the heart, blood vessels, and approximately five liters "
        "of blood. The heart pumps oxygenated blood from the lungs to the rest of the body through a "
        "network of arteries, arterioles, and capillaries. Deoxygenated blood returns to the heart through "
        "venules and veins. The average adult heart beats 60 to 100 times per minute at rest.",

        "Quantum computing harnesses the phenomena of quantum mechanics to deliver a huge leap forward in "
        "computation. Unlike classical bits that are either 0 or 1, quantum bits (qubits) can exist in "
        "superposition — simultaneously representing both 0 and 1. This property, combined with entanglement "
        "and interference, allows quantum computers to solve certain problems exponentially faster than "
        "classical machines.",

        "The Amazon rainforest, also known as Amazonia, is a moist broadleaf tropical rainforest in the "
        "Amazon biome that covers most of the Amazon basin of South America. This basin encompasses "
        "7,000,000 square kilometers, of which 5,500,000 square kilometers are covered by the rainforest. "
        "This region includes territory belonging to nine nations and 3,344 formally acknowledged "
        "indigenous territories.",

        "Blockchain technology is a decentralized, distributed ledger that records transactions across "
        "many computers in such a way that the registered transactions cannot be altered retroactively. "
        "This allows the participants to verify and audit transactions independently and relatively "
        "inexpensively. A blockchain database is managed autonomously using a peer-to-peer network and "
        "a distributed timestamping server.",
    ]

    page_count = 0
    total_text_bytes = 0
    para_cycle = 0

    # Generate pages until we exceed min_kb
    while total_text_bytes < min_kb * 1024:
        page = doc.new_page(width=page_width, height=page_height)
        page_count += 1
        y = margin

        # Page header
        run_id = f"{random.randint(100000, 999999):06d}"
        header = f"Upload Pipeline Test Document — Page {page_count} — Run {run_id}"
        page.insert_text((margin, y), header, fontsize=14, fontname="helv")
        y += 14 * 2.0
        total_text_bytes += len(header)

        while y < page_height - margin - line_height:
            para = corpus_paragraphs[para_cycle % len(corpus_paragraphs)]
            para_cycle += 1

            # Word-wrap paragraph
            words = para.split()
            line = ""
            for word in words:
                test = f"{line} {word}".strip() if line else word
                tw = fitz.get_text_length(test, fontname="helv", fontsize=font_size)
                if tw > usable_width:
                    if y + line_height > page_height - margin:
                        break
                    page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                    total_text_bytes += len(line)
                    y += line_height
                    line = word
                else:
                    line = test
            if line:
                if y + line_height <= page_height - margin:
                    page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                    total_text_bytes += len(line)
                    y += line_height

            y += line_height * 0.5  # paragraph spacing

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue(), page_count


def generate_txt_bytes(min_kb: int = 120) -> bytes:
    """Generate a plain text file with substantial prose, exceeding min_kb."""
    paragraphs = [
        "Climate change refers to long-term shifts in temperatures and weather patterns. These shifts may "
        "be natural, such as through variations in the solar cycle, but since the 1800s, human activities "
        "have been the main driver of climate change, primarily due to burning fossil fuels like coal, oil "
        "and gas. Burning fossil fuels generates greenhouse gas emissions that act like a blanket wrapped "
        "around the Earth, trapping the sun's heat and raising temperatures.\n\n",

        "The global economy is an interconnected system of production, trade, and consumption that spans "
        "national borders. International trade allows countries to specialize in goods and services where "
        "they have a comparative advantage, leading to increased efficiency and economic growth. Major "
        "institutions like the World Trade Organization, International Monetary Fund, and World Bank play "
        "crucial roles in facilitating global economic cooperation.\n\n",

        "Neuroscience is the scientific study of the nervous system. It is a multidisciplinary science that "
        "combines physiology, anatomy, molecular biology, developmental biology, cytology, psychology, "
        "physics, computer science, chemistry, medicine, statistics, and mathematical modeling to "
        "understand the fundamental and emergent properties of neurons, glia, and neural circuits.\n\n",

        "The Industrial Revolution, which began in Britain in the late 18th century, was a period of "
        "significant economic and technological transformation. It marked a shift from agrarian economies "
        "to industrial manufacturing, powered by innovations such as the steam engine, spinning jenny, "
        "and power loom. This era fundamentally altered social structures, working conditions, and "
        "urbanization patterns across Europe and North America.\n\n",

        "Cryptography is the practice and study of techniques for secure communication in the presence "
        "of adversarial behavior. More generally, cryptography is about constructing and analyzing "
        "protocols that prevent third parties from reading private messages. Modern cryptography exists "
        "at the intersection of mathematics, computer science, electrical engineering, communication "
        "science, and physics. Applications include electronic commerce, chip-based payment cards, "
        "digital currencies, computer passwords, and military communications.\n\n",

        "Marine biology is the scientific study of the biology of marine life, organisms in the sea. "
        "Given that in biology many phyla, families and genera have some species that live in the sea "
        "and others that live on land, marine biology classifies species based on the environment rather "
        "than on taxonomy. A large proportion of all life on Earth lives in the ocean. The exact size of "
        "this proportion is unknown, since many ocean species are still undiscovered.\n\n",

        "Artificial neural networks are computing systems inspired by the biological neural networks that "
        "constitute animal brains. An ANN is based on a collection of connected units or nodes called "
        "artificial neurons, which loosely model the neurons in a biological brain. Each connection, like "
        "the synapses in a biological brain, can transmit a signal to other neurons. An artificial neuron "
        "receives signals then processes them and can signal neurons connected to it.\n\n",

        "The theory of plate tectonics describes the large-scale motion of seven large plates and the "
        "movements of a larger number of smaller plates of Earth's lithosphere. Tectonic plates are able "
        "to move because the Earth's lithosphere has greater mechanical strength than the underlying "
        "asthenosphere. Lateral density variations in the mantle result in convection currents, and the "
        "relatively thin plates ride on these convection currents.\n\n",
    ]

    run_id = random.randint(100000, 999999)
    text = f"[Test Run: {run_id}]\n\n"
    cycle = 0
    while len(text.encode("utf-8")) < min_kb * 1024:
        para = paragraphs[cycle % len(paragraphs)]
        text += f"[Section {cycle + 1}] {para}"
        cycle += 1

    return text.encode("utf-8")


def generate_wav_bytes(min_kb: int = 120, duration_sec: float = 5.0, freq: int = 0) -> bytes:
    """Generate a WAV file with a sine wave tone, exceeding min_kb.

    Uses 16kHz sample rate, 16-bit mono. 5 seconds at 16kHz = ~160KB.
    Frequency randomized per run to avoid SHA-256 dedup.
    """
    import random
    if freq == 0:
        freq = random.randint(200, 800)
    sample_rate = 16000
    # Ensure we exceed min_kb: 2 bytes/sample * sample_rate * duration
    min_duration = (min_kb * 1024) / (2 * sample_rate) + 1
    actual_duration = max(duration_sec, min_duration)
    n_samples = int(sample_rate * actual_duration)

    buf = io.BytesIO()
    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            sample = int(16000 * math.sin(2 * math.pi * freq * i / sample_rate))
            wf.writeframes(struct.pack("<h", sample))

    return buf.getvalue()


def generate_mp4_bytes(min_kb: int = 120) -> bytes:
    """Generate a real MP4 file with audio + video tracks via ffmpeg.

    Creates a 15s video (blue screen + 440Hz sine tone) that ffmpeg on the
    server can actually extract audio/keyframes from. Falls back to a minimal
    stub if ffmpeg is not available locally.
    """
    # Calculate duration needed for min_kb (roughly 9KB/sec at these settings)
    duration = max(15, (min_kb // 9) + 1)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            mp4_path = os.path.join(tmp, "test.mp4")
            result = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", f"color=c=0x{random.randint(0, 0xFFFFFF):06x}:s=320x240:d={duration}",
                    "-f", "lavfi", "-i", f"sine=frequency={random.randint(200, 800)}:duration={duration}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                    "-c:a", "aac", "-b:a", "64k",
                    "-shortest", mp4_path,
                ],
                capture_output=True,
                timeout=60,
            )
            if result.returncode == 0 and os.path.exists(mp4_path):
                data = Path(mp4_path).read_bytes()
                if len(data) >= min_kb * 1024:
                    return data
                # If too small, try with longer duration
                log.warning(f"  MP4 only {len(data)//1024}KB, retrying with longer duration...")
                longer = duration * 3
                mp4_path2 = os.path.join(tmp, "test2.mp4")
                result2 = subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-f", "lavfi", "-i", f"color=c=0x{random.randint(0, 0xFFFFFF):06x}:s=320x240:d={longer}",
                        "-f", "lavfi", "-i", f"sine=frequency={random.randint(200, 800)}:duration={longer}",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                        "-c:a", "aac", "-b:a", "64k",
                        "-shortest", mp4_path2,
                    ],
                    capture_output=True,
                    timeout=60,
                )
                if result2.returncode == 0 and os.path.exists(mp4_path2):
                    return Path(mp4_path2).read_bytes()
                return data  # Return whatever we got
            else:
                log.warning(f"  ffmpeg failed: {result.stderr.decode()[:200]}")
    except FileNotFoundError:
        log.warning("  ffmpeg not found — generating minimal MP4 stub (video processing may fail)")
    except subprocess.TimeoutExpired:
        log.warning("  ffmpeg timed out — generating minimal MP4 stub")
    except Exception as e:
        log.warning(f"  ffmpeg error: {e} — generating minimal MP4 stub")

    # Fallback: minimal MP4 stub (will fail ffmpeg extraction on server)
    return _generate_mp4_stub_bytes(min_kb)


def _generate_mp4_stub_bytes(min_kb: int = 120) -> bytes:
    """Fallback: generate a minimal MP4 stub that passes MIME detection."""
    buf = io.BytesIO()
    ftyp_data = b"isom" + b"\x00\x00\x00\x00" + b"isom" + b"iso2" + b"mp41"
    buf.write(struct.pack(">I", 8 + len(ftyp_data)))
    buf.write(b"ftyp")
    buf.write(ftyp_data)
    # Pad mdat to reach min_kb
    needed = max(0, (min_kb * 1024) - buf.tell() - 8)
    pad = b"\x00" * needed
    buf.write(struct.pack(">I", 8 + len(pad)))
    buf.write(b"mdat")
    buf.write(pad)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Wikipedia URL for URL ingestion test
# ---------------------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {"User-Agent": "LeepiTestBot/1.0 (test@example.com)"}


def get_wikipedia_url(min_text_len: int = 5000) -> Tuple[str, str]:
    """Get a Wikipedia article URL with substantial text content.

    Returns (url, title). Tries random articles first, then falls back to curated list.
    """
    fallback_titles = [
        "History_of_the_United_States",
        "Solar_System",
        "World_War_II",
        "Human_body",
        "Python_(programming_language)",
    ]

    # Try random articles
    try:
        resp = requests.get(
            WIKI_API,
            params={"action": "query", "list": "random", "rnnamespace": 0, "rnlimit": 10, "format": "json"},
            timeout=10,
            headers=WIKI_HEADERS,
        )
        if resp.status_code == 200:
            candidates = resp.json().get("query", {}).get("random", [])
            for c in candidates:
                title = c["title"]
                # Skip non-ASCII titles — S3 metadata rejects them
                if not title.isascii():
                    continue
                text_resp = requests.get(
                    WIKI_API,
                    params={"action": "query", "titles": title, "prop": "extracts", "explaintext": True, "format": "json"},
                    timeout=10,
                    headers=WIKI_HEADERS,
                )
                if text_resp.status_code == 200:
                    pages = text_resp.json().get("query", {}).get("pages", {})
                    for page in pages.values():
                        text = page.get("extract", "")
                        if len(text) >= min_text_len:
                            url_title = title.replace(" ", "_")
                            return f"https://en.wikipedia.org/wiki/{url_title}", title
    except Exception as e:
        log.warning(f"  Wikipedia random API failed: {e}")

    # Fallback to curated
    for title in fallback_titles:
        url = f"https://en.wikipedia.org/wiki/{title}"
        return url, title.replace("_", " ")

    return f"https://en.wikipedia.org/wiki/{fallback_titles[0]}", fallback_titles[0].replace("_", " ")


# ---------------------------------------------------------------------------
# Test Agent
# ---------------------------------------------------------------------------

class UploadPipelineAgent:
    """E2E test agent for the upload pipeline across 5 file types."""

    ENV_URLS = {
        "local": "http://localhost:8001",
        "docker": "http://localhost:8001",
        "prod": "https://api.example.com",
    }

    def __init__(self, env: str, skip_chat: bool = False):
        self.env = env
        self.base_url = self.ENV_URLS.get(env, env)
        self.skip_chat = skip_chat
        self.session = requests.Session()
        self.session.timeout = 180

        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None

        self.results: List[Dict[str, Any]] = []
        self.doc_ids: List[str] = []
        self._start = time.perf_counter()

    # ------------------------------------------------------------------
    # Proof logging
    # ------------------------------------------------------------------
    def proof(self, step: str, status: str, summary: str, data: Any = None) -> None:
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "data": data,
            "timestamp": datetime.now().isoformat(),
        }
        self.results.append(entry)
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "?")
        log.info(f"  {icon} [{step}] {summary}")

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------
    def authenticate(self) -> bool:
        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
                timeout=15,
            )
        except requests.ConnectionError as e:
            self.proof("auth", "FAIL", f"Cannot connect to {self.base_url}: {e}")
            return False

        if resp.status_code != 200:
            self.proof("auth", "FAIL", f"Login failed: HTTP {resp.status_code} — {resp.text[:200]}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        # Copy cookies (httpOnly cookie auth)
        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        # Get user context
        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me", timeout=15)
        if me_resp.status_code == 200:
            me = me_resp.json()
            self.org_id = me.get("organization_id") or me.get("org_id") or me.get("current_org_id")
            self.user_id = me.get("id") or me.get("user_id")
            self.session.headers["X-User-Id"] = str(self.user_id)
            self.session.headers["X-Org-Id"] = str(self.org_id)

        self.proof("auth", "PASS", f"Authenticated as {email}, org_id={self.org_id}")
        return True

    def _reauth(self) -> bool:
        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")
        try:
            r = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
                timeout=15,
            )
            if r.status_code == 200:
                data = r.json()
                self.token = data.get("access_token")
                if self.token:
                    self.session.headers["Authorization"] = f"Bearer {self.token}"
                for cookie in r.cookies:
                    self.session.cookies.set(cookie.name, cookie.value)
                return True
        except Exception:
            pass
        return False

    # ------------------------------------------------------------------
    # Upload file
    # ------------------------------------------------------------------
    def upload_file(self, filename: str, content: bytes, mime_type: str) -> Tuple[Optional[str], float]:
        """Upload a file. Returns (doc_id, upload_latency_ms)."""
        for attempt in range(2):
            try:
                start = time.perf_counter()
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents",
                    files={"file": (filename, io.BytesIO(content), mime_type)},
                    timeout=120,
                )
                latency_ms = (time.perf_counter() - start) * 1000
            except requests.ConnectionError as e:
                log.error(f"  Upload connection error: {e}")
                return None, 0

            if resp.status_code == 401 and attempt == 0:
                if self._reauth():
                    continue
            break

        if resp.status_code not in (200, 201):
            log.error(f"  Upload failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None, latency_ms

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        return doc_id, latency_ms

    # ------------------------------------------------------------------
    # Ingest URL
    # ------------------------------------------------------------------
    def ingest_url(self, url: str) -> Tuple[Optional[str], float]:
        """Ingest a URL. Returns (doc_id, upload_latency_ms)."""
        for attempt in range(2):
            try:
                start = time.perf_counter()
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/from-url",
                    json={"url": url},
                    timeout=120,
                )
                latency_ms = (time.perf_counter() - start) * 1000
            except requests.ConnectionError as e:
                log.error(f"  URL ingest connection error: {e}")
                return None, 0

            if resp.status_code == 401 and attempt == 0:
                if self._reauth():
                    continue
            break

        if resp.status_code not in (200, 201):
            log.error(f"  URL ingest failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None, latency_ms

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        return doc_id, latency_ms

    # ------------------------------------------------------------------
    # Poll document status
    # ------------------------------------------------------------------
    def poll_document(self, doc_id: str, timeout_sec: int = 300) -> Tuple[Optional[Dict], float]:
        """Poll until completed/failed. Returns (doc_data, processing_ms)."""
        start = time.perf_counter()
        delay = 3.0
        deadline = start + timeout_sec

        while time.perf_counter() < deadline:
            try:
                resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=30)
            except requests.ConnectionError:
                time.sleep(delay)
                continue

            if resp.status_code == 401:
                self._reauth()
                continue

            if resp.status_code != 200:
                time.sleep(delay)
                continue

            data = resp.json()
            status = data.get("status", "")

            if status == "completed":
                elapsed_ms = (time.perf_counter() - start) * 1000
                return data, elapsed_ms
            if status == "failed":
                elapsed_ms = (time.perf_counter() - start) * 1000
                return data, elapsed_ms

            time.sleep(delay)
            delay = min(delay * 1.2, 8)

        elapsed_ms = (time.perf_counter() - start) * 1000
        return None, elapsed_ms

    # ------------------------------------------------------------------
    # Get chunks
    # ------------------------------------------------------------------
    def get_chunks(self, doc_id: str, page_size: int = 100) -> List[Dict]:
        """Get chunks for a document (first page, up to page_size)."""
        try:
            resp = self.session.get(
                f"{self.base_url}/api/v1/documents/{doc_id}/chunks",
                params={"page_size": page_size},
                timeout=30,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list):
                    return data
                return data.get("chunks", data.get("items", []))
        except Exception as e:
            log.warning(f"  Failed to get chunks: {e}")
        return []

    # ------------------------------------------------------------------
    # RAG chat query
    # ------------------------------------------------------------------
    def chat_query(self, query: str, doc_id: str) -> Optional[Dict]:
        """Send a RAG chat query scoped to a document."""
        try:
            # Create session
            sess_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions",
                json={"title": f"pipeline_test_{int(time.time())}"},
                timeout=30,
            )
            if sess_resp.status_code not in (200, 201):
                return None

            session_id = sess_resp.json().get("id", "")

            # Send message
            start = time.perf_counter()
            msg_resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
                json={"content": query, "document_ids": [doc_id], "stream": False},
                timeout=120,
            )
            latency_ms = (time.perf_counter() - start) * 1000

            if msg_resp.status_code in (200, 201):
                data = msg_resp.json()
                return {
                    "response": data.get("content") or data.get("response") or data.get("message", ""),
                    "latency_ms": round(latency_ms),
                    "sources": data.get("sources", []),
                    "confidence_score": data.get("confidence_score"),
                }
        except Exception as e:
            log.warning(f"  Chat query error: {e}")
        return None

    # ------------------------------------------------------------------
    # Test a single file type
    # ------------------------------------------------------------------
    def test_file_type(
        self,
        label: str,
        filename: str,
        content: bytes,
        mime_type: str,
        chat_query_text: str,
        is_url: bool = False,
        url: str = "",
    ) -> Dict[str, Any]:
        """Run the full pipeline test for one file type. Returns result dict."""
        log.info(f"\n{THIN}")
        log.info(f"  TESTING: {label}")
        log.info(f"  File: {filename} ({len(content) / 1024:.1f} KB) | MIME: {mime_type}")
        log.info(f"{THIN}")

        result: Dict[str, Any] = {
            "label": label,
            "filename": filename,
            "file_size_kb": round(len(content) / 1024, 1),
            "mime_type": mime_type,
        }

        # Step 1: Upload / Ingest
        if is_url:
            doc_id, upload_ms = self.ingest_url(url)
            result["source_url"] = url
        else:
            doc_id, upload_ms = self.upload_file(filename, content, mime_type)

        result["upload_ms"] = round(upload_ms)

        if not doc_id:
            result["status"] = "UPLOAD_FAILED"
            self.proof(f"{label}:upload", "FAIL", f"Upload failed ({upload_ms:.0f}ms)", result)
            return result

        result["doc_id"] = doc_id
        self.doc_ids.append(doc_id)
        self.proof(f"{label}:upload", "PASS", f"Uploaded in {upload_ms:.0f}ms → doc_id={doc_id[:12]}...")

        # Step 2: Poll until processing completes
        doc_data, processing_ms = self.poll_document(doc_id, timeout_sec=300)
        result["processing_ms"] = round(processing_ms)
        result["total_ms"] = round(upload_ms + processing_ms)

        if not doc_data:
            result["status"] = "POLL_TIMEOUT"
            self.proof(f"{label}:process", "FAIL", f"Polling timed out after {processing_ms:.0f}ms", result)
            return result

        doc_status = doc_data.get("status", "unknown")
        result["status"] = doc_status

        if doc_status == "failed":
            result["processing_error"] = doc_data.get("processing_error", "")
            self.proof(
                f"{label}:process",
                "FAIL",
                f"Processing FAILED in {processing_ms:.0f}ms: {result['processing_error'][:100]}",
                result,
            )
            return result

        # Document metadata
        result["chunk_count"] = doc_data.get("chunk_count", 0)
        result["word_count"] = doc_data.get("word_count", 0)
        result["page_count"] = doc_data.get("page_count")
        result["source_type"] = doc_data.get("source_type", "")
        result["auto_summary"] = doc_data.get("auto_summary", "")
        result["detected_vertical"] = doc_data.get("detected_vertical", "")
        result["document_type"] = doc_data.get("document_type", "")
        result["language"] = doc_data.get("language", "")
        result["metadata"] = doc_data.get("metadata", {})

        self.proof(
            f"{label}:process",
            "PASS",
            f"Completed in {processing_ms:.0f}ms — {result['chunk_count']} chunks, "
            f"{result['word_count']} words, vertical={result['detected_vertical']}",
            {
                "status": doc_status,
                "chunk_count": result["chunk_count"],
                "word_count": result["word_count"],
                "page_count": result["page_count"],
                "processing_ms": round(processing_ms),
            },
        )

        # Step 3: Wait for deferred enrichment (Phase 2 runs after COMPLETED)
        # Two-phase pipeline: Phase 1 = embed+Qdrant → COMPLETED immediately.
        # Phase 2 = background classify→NER→enrich→PG update→Qdrant merge→KG.
        # Poll chunks until we see enrichment metadata (entities/keywords) or timeout.
        log.info(f"  Waiting for deferred enrichment (up to 90s)...")
        enrich_start = time.perf_counter()
        enrich_timeout = 90  # seconds
        enrichment_found = False

        while (time.perf_counter() - enrich_start) < enrich_timeout:
            chunks = self.get_chunks(doc_id)
            if chunks:
                # Check if any chunk has enrichment metadata
                for chunk in chunks:
                    meta = chunk.get("metadata_json") or chunk.get("metadata", {})
                    if meta.get("entities") or meta.get("keywords"):
                        enrichment_found = True
                        break
                # Also check if embeddings are present
                if enrichment_found or all(c.get("has_embedding", False) for c in chunks):
                    break
            time.sleep(5)

        enrich_elapsed_ms = (time.perf_counter() - enrich_start) * 1000
        result["enrichment_wait_ms"] = round(enrich_elapsed_ms)

        # Re-fetch document to get updated metadata after enrichment
        try:
            doc_refresh = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=15)
            if doc_refresh.status_code == 200:
                refreshed = doc_refresh.json()
                result["auto_summary"] = refreshed.get("auto_summary") or result.get("auto_summary")
                result["detected_vertical"] = refreshed.get("detected_vertical") or result.get("detected_vertical")
                result["document_type"] = refreshed.get("document_type") or result.get("document_type")
        except Exception:
            pass

        # Fetch final chunks with enrichment
        chunks = self.get_chunks(doc_id)
        result["chunks_retrieved"] = len(chunks)

        if not chunks:
            self.proof(f"{label}:chunks", "FAIL", "No chunks retrieved")
        else:
            # Collect enrichment metadata across chunks
            all_entities: List[str] = []
            all_keywords: List[str] = []
            all_chunk_types: List[str] = []
            sample_chunks: List[Dict] = []

            for i, chunk in enumerate(chunks):
                meta = chunk.get("metadata_json") or chunk.get("metadata", {})
                entities = meta.get("entities", [])
                keywords = meta.get("keywords", [])
                all_entities.extend(entities if isinstance(entities, list) else [])
                all_keywords.extend(keywords if isinstance(keywords, list) else [])
                all_chunk_types.append(chunk.get("chunk_type", "text"))

                # Sample first 3 chunks for the report
                if i < 3:
                    sample_chunks.append({
                        "index": chunk.get("chunk_index", i),
                        "content_preview": chunk.get("content", "")[:200],
                        "token_count": chunk.get("token_count", 0),
                        "chunk_type": chunk.get("chunk_type", ""),
                        "has_embedding": chunk.get("has_embedding", False),
                        "start_page": chunk.get("start_page"),
                        "entity_count": len(entities) if isinstance(entities, list) else 0,
                        "keyword_count": len(keywords) if isinstance(keywords, list) else 0,
                        "entities_sample": (entities[:5] if isinstance(entities, list) else []),
                        "keywords_sample": (keywords[:5] if isinstance(keywords, list) else []),
                    })

            # Deduplicate entities/keywords
            unique_entities = list(set(str(e) if not isinstance(e, str) else e for e in all_entities))
            unique_keywords = list(set(str(k) if not isinstance(k, str) else k for k in all_keywords))

            result["unique_entity_count"] = len(unique_entities)
            result["unique_keyword_count"] = len(unique_keywords)
            result["entities_sample"] = unique_entities[:15]
            result["keywords_sample"] = unique_keywords[:15]
            result["chunk_types"] = list(set(all_chunk_types))
            result["sample_chunks"] = sample_chunks
            result["all_have_embeddings"] = all(c.get("has_embedding", False) for c in chunks)

            self.proof(
                f"{label}:chunks",
                "PASS",
                f"{len(chunks)} chunks — {len(unique_entities)} entities, "
                f"{len(unique_keywords)} keywords, embeddings={result['all_have_embeddings']}",
                {
                    "chunk_count": len(chunks),
                    "unique_entities": len(unique_entities),
                    "unique_keywords": len(unique_keywords),
                    "entities_sample": unique_entities[:10],
                    "keywords_sample": unique_keywords[:10],
                },
            )

        # Step 4: RAG chat (optional)
        if not self.skip_chat and doc_status == "completed" and result.get("chunk_count", 0) > 0:
            chat_result = self.chat_query(chat_query_text, doc_id)
            if chat_result and chat_result.get("response"):
                result["chat_response"] = chat_result["response"][:500]
                result["chat_latency_ms"] = chat_result["latency_ms"]
                result["chat_sources_count"] = len(chat_result.get("sources", []))
                result["chat_confidence"] = chat_result.get("confidence_score")
                self.proof(
                    f"{label}:chat",
                    "PASS",
                    f"RAG response in {chat_result['latency_ms']}ms "
                    f"({result['chat_sources_count']} sources)",
                )
            else:
                self.proof(f"{label}:chat", "WARN", "Chat returned no response")

        return result

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def cleanup(self) -> None:
        log.info(f"\n{SEP}\n  CLEANUP: Deleting {len(self.doc_ids)} test documents\n{SEP}")
        for doc_id in self.doc_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=15)
                log.info(f"  Deleted {doc_id[:12]}... → HTTP {resp.status_code}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # HTML report
    # ------------------------------------------------------------------
    def generate_html_report(
        self, ts: str, elapsed: float, file_results: List[Dict[str, Any]]
    ) -> Tuple[str, str]:
        """Generate HTML + JSON reports. Returns (html_path, json_path)."""
        def esc(val: Any) -> str:
            """HTML-escape, handling None values."""
            if val is None:
                return "\u2014"
            return html_mod.escape(str(val))

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warned = sum(1 for r in self.results if r["status"] == "WARN")
        total = passed + failed

        # Determine overall verdict
        file_statuses = [r.get("status", "") for r in file_results]
        completed_count = sum(1 for s in file_statuses if s == "completed")
        overall = "PASS" if completed_count == len(file_results) else "PARTIAL" if completed_count > 0 else "FAIL"

        rows_html = ""
        for r in self.results:
            status = r["status"]
            badge_color = {
                "PASS": "#22c55e",
                "FAIL": "#ef4444",
                "WARN": "#f59e0b",
                "INFO": "#3b82f6",
            }.get(status, "#94a3b8")
            badge = f'<span style="background:{badge_color};color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600;">{status}</span>'

            data_html = ""
            if r.get("data"):
                try:
                    data_json = json.dumps(r["data"], indent=2, default=str)
                    data_html = f'<details><summary style="cursor:pointer;color:#94a3b8;font-size:12px;">Show data</summary><pre style="background:#1e293b;padding:8px;border-radius:4px;font-size:11px;overflow-x:auto;margin-top:4px;color:#e2e8f0;">{esc(data_json)}</pre></details>'
                except Exception:
                    pass

            rows_html += f"""<tr>
                <td style="font-weight:600;white-space:nowrap;">{esc(r['step'])}</td>
                <td>{badge}</td>
                <td>{esc(r['summary'])}{data_html}</td>
            </tr>"""

        # Per-file-type summary cards
        file_cards_html = ""
        for fr in file_results:
            st = fr.get("status", "unknown")
            st_color = "#22c55e" if st == "completed" else "#ef4444" if st in ("failed", "UPLOAD_FAILED", "POLL_TIMEOUT") else "#f59e0b"
            st_badge = f'<span style="background:{st_color};color:#fff;padding:2px 8px;border-radius:4px;font-size:12px;">{esc(st.upper())}</span>'

            # Chunk + enrichment details
            chunk_html = ""
            if fr.get("sample_chunks"):
                for sc in fr["sample_chunks"]:
                    ent_str = ", ".join(str(e) for e in sc.get("entities_sample", []))
                    kw_str = ", ".join(str(k) for k in sc.get("keywords_sample", []))
                    chunk_html += f"""
                    <div style="background:#0f172a;border:1px solid #334155;border-radius:6px;padding:10px;margin:6px 0;">
                        <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:6px;">
                            <span style="color:#f97316;font-weight:600;">Chunk #{sc['index']}</span>
                            <span style="color:#94a3b8;">type: {esc(sc.get('chunk_type',''))}</span>
                            <span style="color:#94a3b8;">tokens: {sc.get('token_count',0)}</span>
                            <span style="color:#94a3b8;">page: {sc.get('start_page','—')}</span>
                            <span style="color:{'#22c55e' if sc.get('has_embedding') else '#ef4444'};">
                                embedding: {'yes' if sc.get('has_embedding') else 'NO'}
                            </span>
                        </div>
                        <div style="color:#cbd5e1;font-size:12px;line-height:1.5;margin-bottom:6px;">
                            {esc(sc.get('content_preview','')[:200])}...
                        </div>
                        {'<div style="font-size:11px;color:#38bdf8;">Entities: ' + esc(ent_str) + '</div>' if ent_str else ''}
                        {'<div style="font-size:11px;color:#a78bfa;">Keywords: ' + esc(kw_str) + '</div>' if kw_str else ''}
                    </div>
                    """

            # Chat result
            chat_html = ""
            if fr.get("chat_response"):
                chat_html = f"""
                <div style="background:#0f172a;border:1px solid #334155;border-radius:6px;padding:10px;margin:6px 0;">
                    <div style="color:#f97316;font-weight:600;margin-bottom:4px;">RAG Chat Response ({fr.get('chat_latency_ms',0)}ms, {fr.get('chat_sources_count',0)} sources)</div>
                    <div style="color:#cbd5e1;font-size:12px;line-height:1.5;">{esc(fr['chat_response'][:400])}</div>
                </div>
                """

            # Summary line
            summary_text = fr.get("auto_summary") or ""
            summary_html = f'<div style="color:#94a3b8;font-size:12px;font-style:italic;margin:4px 0;">{esc(summary_text[:300])}</div>' if summary_text else ""

            file_cards_html += f"""
            <div style="background:#1e293b;border-radius:8px;padding:16px;margin:12px 0;border-left:4px solid {st_color};">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                    <h3 style="margin:0;color:#f8fafc;font-size:18px;">{esc(fr['label'])}</h3>
                    {st_badge}
                </div>
                <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin-bottom:8px;">
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#f97316;font-size:20px;font-weight:700;">{fr.get('file_size_kb',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">KB file size</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#38bdf8;font-size:20px;font-weight:700;">{fr.get('upload_ms',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">ms upload</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#a78bfa;font-size:20px;font-weight:700;">{fr.get('processing_ms',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">ms processing</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#22c55e;font-size:20px;font-weight:700;">{fr.get('total_ms',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">ms total</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#fb923c;font-size:20px;font-weight:700;">{fr.get('chunk_count',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">chunks</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#f472b6;font-size:20px;font-weight:700;">{fr.get('word_count',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">words</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#2dd4bf;font-size:20px;font-weight:700;">{fr.get('unique_entity_count',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">entities</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#818cf8;font-size:20px;font-weight:700;">{fr.get('unique_keyword_count',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">keywords</div>
                    </div>
                    <div style="background:#0f172a;padding:8px;border-radius:4px;text-align:center;">
                        <div style="color:#fbbf24;font-size:20px;font-weight:700;">{fr.get('enrichment_wait_ms',0)}</div>
                        <div style="color:#94a3b8;font-size:11px;">ms enrichment</div>
                    </div>
                </div>
                <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:#94a3b8;margin-bottom:4px;">
                    <span>MIME: {esc(fr.get('mime_type',''))}</span>
                    <span>Pages: {fr.get('page_count','—')}</span>
                    <span>Vertical: {esc(fr.get('detected_vertical','—'))}</span>
                    <span>Type: {esc(fr.get('document_type','—'))}</span>
                    <span>Lang: {esc(fr.get('language','—'))}</span>
                    <span>Source: {esc(fr.get('source_type',''))}</span>
                    {'<span>URL: ' + esc(fr.get('source_url','')) + '</span>' if fr.get('source_url') else ''}
                </div>
                {summary_html}
                {'<div style="font-size:12px;color:#94a3b8;margin:4px 0;">Entities: ' + esc(", ".join(str(e) for e in fr.get("entities_sample",[]))) + '</div>' if fr.get("entities_sample") else ''}
                {'<div style="font-size:12px;color:#94a3b8;margin:4px 0;">Keywords: ' + esc(", ".join(str(k) for k in fr.get("keywords_sample",[]))) + '</div>' if fr.get("keywords_sample") else ''}
                {'<h4 style="color:#e2e8f0;margin:12px 0 4px;">Sample Chunks</h4>' if chunk_html else ''}
                {chunk_html}
                {chat_html}
                {'<div style="color:#ef4444;font-size:13px;margin-top:8px;">Error: ' + esc((fr.get("processing_error") or "")[:200]) + '</div>' if fr.get("processing_error") else ''}
            </div>
            """

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Upload Pipeline E2E — {esc(self.env)} — {ts}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; padding: 24px; line-height: 1.6; }}
  h1 {{ font-size: 28px; margin-bottom: 4px; color: #f97316; }}
  h2 {{ font-size: 20px; margin: 32px 0 12px; color: #38bdf8;
       border-bottom: 1px solid #334155; padding-bottom: 8px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
  .meta strong {{ color: #e2e8f0; }}
  .summary-box {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
                 gap: 12px; background: #1e293b; border-radius: 8px; padding: 16px; margin-bottom: 24px; }}
  .stat {{ text-align: center; }}
  .stat .num {{ font-size: 28px; font-weight: bold; }}
  .stat .label {{ font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th {{ background: #1e293b; color: #f97316; padding: 10px 8px; text-align: left; position: sticky; top: 0; }}
  td {{ padding: 8px; border-bottom: 1px solid #1e293b; vertical-align: top; }}
  tr:hover {{ background: #1e293b; }}
  pre {{ white-space: pre-wrap; word-break: break-all; }}
</style>
</head>
<body>
<h1>Upload Pipeline E2E Report</h1>
<div class="meta">
    Environment: <strong>{esc(self.env)}</strong> &nbsp;|&nbsp;
    Target: <strong>{esc(self.base_url)}</strong> &nbsp;|&nbsp;
    Generated: <strong>{ts}</strong> &nbsp;|&nbsp;
    Duration: <strong>{elapsed:.1f}s</strong> &nbsp;|&nbsp;
    Overall: <strong style="color:{'#22c55e' if overall == 'PASS' else '#ef4444'}">{overall}</strong>
</div>

<div class="summary-box">
    <div class="stat"><div class="num" style="color:#f97316;">{len(file_results)}</div><div class="label">File Types</div></div>
    <div class="stat"><div class="num" style="color:#22c55e;">{completed_count}</div><div class="label">Completed</div></div>
    <div class="stat"><div class="num" style="color:#22c55e;">{passed}</div><div class="label">Steps Passed</div></div>
    <div class="stat"><div class="num" style="color:#ef4444;">{failed}</div><div class="label">Steps Failed</div></div>
    <div class="stat"><div class="num" style="color:#f59e0b;">{warned}</div><div class="label">Warnings</div></div>
</div>

<h2>File Type Results</h2>
{file_cards_html}

<h2>All Test Steps ({len(self.results)})</h2>
<table>
<tr><th>Step</th><th>Status</th><th>Details</th></tr>
{rows_html}
</table>

<div style="margin-top:32px;padding-top:16px;border-top:1px solid #334155;color:#64748b;font-size:12px;text-align:center;">
    Upload Pipeline E2E Agent — Leepi.ai &nbsp;|&nbsp; {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
</div>
</body>
</html>"""

        # Save HTML
        html_path = f"upload_pipeline_report_{self.env}_{ts}.html"
        with open(html_path, "w") as f:
            f.write(html)

        # Save JSON
        json_path = f"upload_pipeline_report_{self.env}_{ts}.json"
        json_data = {
            "env": self.env,
            "base_url": self.base_url,
            "timestamp": ts,
            "elapsed_seconds": round(elapsed, 1),
            "overall": overall,
            "passed": passed,
            "failed": failed,
            "file_results": file_results,
            "steps": self.results,
        }
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2, default=str)

        return html_path, json_path

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------
    def run(self) -> None:
        log.info(f"\n{'#' * 72}")
        log.info(f"  UPLOAD PIPELINE E2E TEST AGENT")
        log.info(f"  Environment: {self.env}")
        log.info(f"  Target: {self.base_url}")
        log.info(f"  Skip chat: {self.skip_chat}")
        log.info(f"{'#' * 72}\n")

        start = time.perf_counter()

        # ------ Auth ------
        if not self.authenticate():
            elapsed = time.perf_counter() - start
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            html_path, json_path = self.generate_html_report(ts, elapsed, [])
            log.info(f"\n  Report: {os.path.abspath(html_path)}")
            return

        file_results: List[Dict[str, Any]] = []

        # ------ 1. PDF ------
        log.info(f"\n{SEP}\n  GENERATING TEST FILES\n{SEP}")

        log.info("  Generating PDF (100KB+)...")
        pdf_bytes, pdf_pages = generate_pdf_bytes(min_kb=120)
        log.info(f"  PDF: {len(pdf_bytes) / 1024:.1f} KB, {pdf_pages} pages")

        result = self.test_file_type(
            label="PDF",
            filename="pipeline_test_document.pdf",
            content=pdf_bytes,
            mime_type="application/pdf",
            chat_query_text="What are the main topics discussed in this document? Summarize the key scientific concepts.",
        )
        file_results.append(result)

        # ------ 2. TXT ------
        log.info("\n  Generating TXT (100KB+)...")
        txt_bytes = generate_txt_bytes(min_kb=120)
        log.info(f"  TXT: {len(txt_bytes) / 1024:.1f} KB")

        result = self.test_file_type(
            label="TXT",
            filename="pipeline_test_prose.txt",
            content=txt_bytes,
            mime_type="text/plain",
            chat_query_text="What topics are covered in this text? Summarize the main themes.",
        )
        file_results.append(result)

        # ------ 3. Audio (WAV) ------
        log.info("\n  Generating WAV audio (100KB+)...")
        wav_bytes = generate_wav_bytes(min_kb=120)
        log.info(f"  WAV: {len(wav_bytes) / 1024:.1f} KB")

        result = self.test_file_type(
            label="Audio (WAV)",
            filename="pipeline_test_audio.wav",
            content=wav_bytes,
            mime_type="audio/wav",
            chat_query_text="What is the content of this audio recording?",
        )
        file_results.append(result)

        # ------ 4. Video (MP4) ------
        log.info("\n  Generating MP4 video (100KB+)...")
        mp4_bytes = generate_mp4_bytes(min_kb=120)
        log.info(f"  MP4: {len(mp4_bytes) / 1024:.1f} KB")

        result = self.test_file_type(
            label="Video (MP4)",
            filename="pipeline_test_video.mp4",
            content=mp4_bytes,
            mime_type="video/mp4",
            chat_query_text="What is shown in this video?",
        )
        file_results.append(result)

        # ------ 5. URL (Wikipedia) ------
        log.info("\n  Finding Wikipedia article for URL ingestion...")
        wiki_url, wiki_title = get_wikipedia_url()
        log.info(f"  URL: {wiki_url} ({wiki_title})")

        # For URL, we don't have content bytes — use a placeholder size
        result = self.test_file_type(
            label="URL (Wikipedia)",
            filename=wiki_title,
            content=b"",  # URL ingestion doesn't send file bytes
            mime_type="text/html",
            chat_query_text=f"What is {wiki_title} about? Give a comprehensive summary.",
            is_url=True,
            url=wiki_url,
        )
        # URL file_size_kb is 0 since it's server-side fetch — update with actual doc size
        if result.get("doc_id"):
            try:
                doc_resp = self.session.get(f"{self.base_url}/api/v1/documents/{result['doc_id']}", timeout=15)
                if doc_resp.status_code == 200:
                    result["file_size_kb"] = round(doc_resp.json().get("file_size", 0) / 1024, 1)
            except Exception:
                pass
        file_results.append(result)

        # ------ Cleanup ------
        self.cleanup()

        # ------ Report ------
        elapsed = time.perf_counter() - start
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        html_path, json_path = self.generate_html_report(ts, elapsed, file_results)

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        completed_count = sum(1 for r in file_results if r.get("status") == "completed")
        total = passed + failed

        log.info(f"\n{'#' * 72}")
        log.info(f"  RESULTS: {passed}/{total} steps PASSED, {completed_count}/{len(file_results)} file types completed")
        log.info(f"  Duration: {elapsed:.1f}s")
        log.info(f"  HTML Report: {os.path.abspath(html_path)}")
        log.info(f"  JSON Report: {os.path.abspath(json_path)}")
        log.info(f"{'#' * 72}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    load_env_file("backend/.env")
    load_env_file(".env")

    parser = argparse.ArgumentParser(
        description="E2E Upload Pipeline Test Agent — tests PDF, TXT, Audio, Video, URL upload and processing"
    )
    parser.add_argument("--env", default="prod", choices=["local", "docker", "prod"])
    parser.add_argument("--skip-chat", action="store_true", help="Skip RAG chat verification step")
    args = parser.parse_args()

    agent = UploadPipelineAgent(env=args.env, skip_chat=args.skip_chat)
    agent.run()


if __name__ == "__main__":
    main()
