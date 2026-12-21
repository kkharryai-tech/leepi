#!/usr/bin/env python3
"""
Leepi.ai — Flashcard Generator E2E Testing Agent

Full end-to-end test that exercises the complete Leepi.ai pipeline:

  1. Register a brand-new user account
  2. Login and obtain auth tokens
  3. Download a small Spanish-English PDF from the web (with fallback)
  4. Upload the PDF to the backend
  5. Wait for document processing (extraction → chunking → embedding)
  6. Generate a flashcard workflow via NL prompt (POST /workflows/generate)
  7. Save the AI-generated definition as a custom workflow
  8. Execute the custom workflow against the uploaded document
  9. Poll until completion, extract structured flashcard output
  10. Generate a detailed HTML report with an interactive flashcard gallery

This validates: Auth, Upload pipeline, RAG processing, NL workflow generation,
Custom workflow CRUD, Workflow orchestration, LLM structured output — all in one test.

Usage:
    python backend/scripts/test_agent_e2e_flashcard.py --env local
    python backend/scripts/test_agent_e2e_flashcard.py --env prod
"""

import os
import sys
import json
import time
import re
import logging
import argparse
import tempfile
import uuid
import requests
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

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
log = logging.getLogger("FlashcardE2EAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72
SNAKE_CASE_RE = re.compile(r"^[a-z]+(_[a-z]+)+$")


def _html_escape(text: str) -> str:
    """Escape HTML special characters."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# PDF download URLs (priority order)
# ---------------------------------------------------------------------------
MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB (free plan limit)

PDF_SOURCES = [
    {
        "name": "Fluent in 3 Months Phrasebook",
        "url": "https://www.fluentin3months.com/wp-content/uploads/2023/04/Spanish-Phrasebook.pdf",
        "timeout": 30,
    },
    {
        "name": "Peace Corps Spanish Manual",
        "url": "https://files.peacecorps.gov/multimedia/pdf/library/M0064.pdf",
        "timeout": 45,
    },
]

# ---------------------------------------------------------------------------
# Inline fallback content if all PDF downloads fail
# ---------------------------------------------------------------------------
SPANISH_FALLBACK_CONTENT = """SPANISH-ENGLISH VOCABULARY AND GRAMMAR GUIDE
A Comprehensive Study Resource for Beginners

=== SECTION 1: GREETINGS AND COMMON PHRASES ===

Spanish          English              Usage Notes
Hola             Hello                Informal, universal
Buenos días      Good morning         Formal, until noon
Buenas tardes    Good afternoon       Formal, noon to evening
Buenas noches    Good evening/night   Formal, after sunset
¿Cómo estás?    How are you?         Informal (tú)
¿Cómo está?     How are you?         Formal (usted)
Muy bien         Very well            Standard response
Gracias          Thank you            Universal
De nada          You're welcome       Literally "of nothing"
Por favor        Please               Essential politeness
Lo siento        I'm sorry            Expressing regret
Con permiso      Excuse me            Passing by someone
Adiós            Goodbye              Universal farewell
Hasta luego      See you later        Common informal goodbye
Mucho gusto      Nice to meet you     First introductions

=== SECTION 2: FOOD AND DRINK VOCABULARY ===

La comida        Food/Meal            General term
El desayuno      Breakfast            First meal of the day
El almuerzo      Lunch                Midday meal
La cena          Dinner               Evening meal
El agua          Water                Note: masculine "el" despite -a ending
El café          Coffee               Very popular in Latin America
La leche         Milk                 Feminine noun
El pan           Bread                Staple in many countries
La fruta         Fruit                General term
La manzana       Apple                Red or green variety
El plátano       Banana               Also "la banana" in some regions
El pollo         Chicken              Most common meat
La carne         Meat/Beef            General or specifically beef
El pescado       Fish (for eating)    Different from "pez" (live fish)
El arroz         Rice                 Staple side dish
Los frijoles     Beans                Staple in Latin American cuisine
La ensalada      Salad                Fresh vegetables
La sopa          Soup                 Hot or cold varieties
El postre        Dessert              End of meal course
La cuenta        The bill/check       "La cuenta, por favor" at restaurants

=== SECTION 3: PRESENT TENSE VERB CONJUGATIONS ===

HABLAR (to speak) — Regular -AR verb:
  Yo hablo           I speak
  Tú hablas          You speak (informal)
  Él/Ella habla      He/She speaks
  Usted habla        You speak (formal)
  Nosotros hablamos  We speak
  Ellos/Ellas hablan They speak

COMER (to eat) — Regular -ER verb:
  Yo como             I eat
  Tú comes            You eat (informal)
  Él/Ella come        He/She eats
  Usted come          You eat (formal)
  Nosotros comemos    We eat
  Ellos/Ellas comen   They eat

VIVIR (to live) — Regular -IR verb:
  Yo vivo             I live
  Tú vives            You live (informal)
  Él/Ella vive        He/She lives
  Usted vive          You live (formal)
  Nosotros vivimos    We live
  Ellos/Ellas viven   They live

SER (to be — permanent) — Irregular verb:
  Yo soy              I am
  Tú eres             You are (informal)
  Él/Ella es          He/She is
  Usted es            You are (formal)
  Nosotros somos      We are
  Ellos/Ellas son     They are

ESTAR (to be — temporary) — Irregular verb:
  Yo estoy            I am (location/state)
  Tú estás            You are
  Él/Ella está        He/She is
  Usted está          You are (formal)
  Nosotros estamos    We are
  Ellos/Ellas están   They are

Key difference: SER = identity, profession, origin (Yo soy estudiante)
                ESTAR = location, emotion, condition (Yo estoy cansado)

=== SECTION 4: NUMBERS AND TIME ===

Uno/Una      1        Diez       10
Dos          2        Once       11
Tres         3        Doce       12
Cuatro       4        Veinte     20
Cinco        5        Treinta    30
Seis         6        Cuarenta   40
Siete        7        Cincuenta  50
Ocho         8        Cien       100
Nueve        9        Mil        1000

Days of the week:
  Lunes (Monday), Martes (Tuesday), Miércoles (Wednesday),
  Jueves (Thursday), Viernes (Friday), Sábado (Saturday), Domingo (Sunday)

Months:
  Enero, Febrero, Marzo, Abril, Mayo, Junio,
  Julio, Agosto, Septiembre, Octubre, Noviembre, Diciembre

Telling time:
  ¿Qué hora es?          What time is it?
  Es la una              It's one o'clock
  Son las dos            It's two o'clock
  Son las tres y media   It's three thirty
  Son las cuatro menos cuarto   It's quarter to four

=== SECTION 5: TRAVEL AND DIRECTIONS ===

El aeropuerto    Airport              Starting point for travel
El hotel         Hotel                Accommodation
La estación      Station (train/bus)  Transportation hub
El taxi          Taxi                 On-demand transport
El autobús       Bus                  Public transit
El tren          Train                Long-distance travel
A la derecha     To the right         Direction
A la izquierda   To the left          Direction
Derecho/Recto    Straight ahead       Direction
La calle         Street               General road
La avenida       Avenue               Major road
¿Dónde está...?  Where is...?         Asking for location
¿Cuánto cuesta?  How much does it cost?  Shopping essential
El pasaporte     Passport             Travel document
La maleta        Suitcase             Luggage
El mapa          Map                  Navigation aid

Common travel phrases:
  "¿Dónde está el baño?"              Where is the bathroom?
  "Necesito un taxi, por favor."       I need a taxi, please.
  "¿Cuánto cuesta el boleto?"         How much is the ticket?
  "No hablo mucho español."            I don't speak much Spanish.
  "¿Puede hablar más despacio?"        Can you speak more slowly?
  "Quisiera una habitación."           I would like a room.
  "¿A qué hora sale el tren?"         What time does the train leave?
"""


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------

class FlashcardE2ETestAgent:
    """E2E test: register user, upload Spanish PDF, generate flashcard workflow via NL, render HTML report."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 60
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.test_email: Optional[str] = None
        self.test_password = "TestFlash1@"
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()

        # Document tracking
        self.doc_id: Optional[str] = None
        self.doc_details: Dict[str, Any] = {}
        self._pdf_path: Optional[str] = None
        self._pdf_source: str = "none"

        # Workflow generation tracking
        self.generated_definition: Optional[Dict[str, Any]] = None
        self.generated_workflow_name: Optional[str] = None
        self.custom_workflow_ids: List[str] = []
        self.generate_details: Dict[str, Any] = {}

        # Workflow execution tracking
        self.exec_id: Optional[str] = None
        self.workflow_details: Dict[str, Any] = {}
        self.sections: List[Dict[str, Any]] = []
        self.flashcards: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a proof entry."""
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        }
        if data is not None:
            entry["data"] = data
        self.results.append(entry)

        icon = {"PASS": "\u2705", "FAIL": "\u274c", "SKIP": "\u26a0\ufe0f", "INFO": "\u2139\ufe0f"}.get(status, "?")
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status}] {step}")
        log.info(f"     {summary}")
        if data:
            log.info(f"{THIN_SEP}")
            text = pretty(data)
            if len(text) > 800:
                text = text[:800] + "\n  ... (truncated)"
            log.info(f"   PROOF:\n{text}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 1: Register new user
    # ------------------------------------------------------------------

    def register_user(self) -> bool:
        """Register a brand-new test user."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 1: Register New User")
        log.info('#' * 72)

        ts = int(time.time())
        self.test_email = f"test_flash_{ts}@test.leepi.ai"

        payload = {
            "email": self.test_email,
            "password": self.test_password,
            "full_name": "Flashcard Test User",
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/register",
                json=payload,
            )
        except requests.ConnectionError as e:
            self.proof("register", "FAIL", f"Cannot connect to {self.base_url}: {e}")
            return False

        if resp.status_code == 409:
            # Email collision — append random suffix and retry
            self.test_email = f"test_flash_{ts}_r@test.leepi.ai"
            payload["email"] = self.test_email
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/auth/register",
                    json=payload,
                )
            except requests.ConnectionError as e:
                self.proof("register", "FAIL", f"Retry connection error: {e}")
                return False

        if resp.status_code not in (200, 201):
            self.proof(
                "register", "FAIL",
                f"Registration failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.proof(
            "register", "PASS",
            f"Registered {self.test_email}",
            {"user_id": data.get("id"), "email": self.test_email},
        )
        return True

    # ------------------------------------------------------------------
    # Step 2: Login
    # ------------------------------------------------------------------

    def login(self) -> bool:
        """Login as the registered user and fetch org context."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Login")
        log.info('#' * 72)

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": self.test_email, "password": self.test_password},
            )
        except requests.ConnectionError as e:
            self.proof("login", "FAIL", f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self.proof("login", "FAIL", f"Login failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        # Copy cookies
        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        # Fetch user context
        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
        if me_resp.status_code != 200:
            self.proof("login", "FAIL", f"/me failed: HTTP {me_resp.status_code}")
            return False

        me = me_resp.json()
        self.user_id = me.get("id")
        self.org_id = me.get("organization_id") or me.get("org_id") or me.get("current_org_id")

        # Set required headers for chat/workflow dependencies
        if self.user_id:
            self.session.headers["X-User-Id"] = self.user_id
        if self.org_id:
            self.session.headers["X-Org-Id"] = self.org_id

        self.proof(
            "login", "PASS",
            f"Logged in as {self.test_email}",
            {"user_id": self.user_id, "org_id": self.org_id},
        )
        return True

    # ------------------------------------------------------------------
    # Step 3: Download PDF
    # ------------------------------------------------------------------

    def download_pdf(self) -> bool:
        """Download a Spanish-English PDF. Falls back to inline content."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 3: Download Spanish-English PDF")
        log.info('#' * 72)

        headers = {
            "User-Agent": "Mozilla/5.0 (Leepi.ai E2E Test Agent) requests/2.31",
        }

        for source in PDF_SOURCES:
            name = source["name"]
            url = source["url"]
            timeout = source["timeout"]
            log.info(f"  Trying: {name} ({url[:60]}...)")

            try:
                resp = requests.get(url, timeout=timeout, headers=headers, stream=True)
                if resp.status_code != 200:
                    log.info(f"    HTTP {resp.status_code}, skipping")
                    continue

                content = resp.content

                # Verify it's a PDF
                if not content[:5] == b"%PDF-":
                    log.info(f"    Not a PDF (starts with {content[:20]}), skipping")
                    continue

                # Check size against free plan limit
                if len(content) > MAX_UPLOAD_SIZE_BYTES:
                    log.info(f"    Too large ({len(content) / 1024 / 1024:.1f} MB > 5 MB free plan limit), skipping")
                    continue

                # Save to temp file
                tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                tmp.write(content)
                tmp.close()
                self._pdf_path = tmp.name
                self._pdf_source = name

                size_kb = len(content) / 1024
                self.doc_details["file_size_bytes"] = len(content)
                self.doc_details["file_size_display"] = (
                    f"{size_kb:.0f} KB" if size_kb < 1024
                    else f"{size_kb / 1024:.1f} MB"
                )
                self.doc_details["source_url"] = url
                self.doc_details["source_name"] = name

                self.proof(
                    "download", "PASS",
                    f"Downloaded {name} ({self.doc_details['file_size_display']})",
                    {"source": name, "url": url, "size_bytes": len(content)},
                )
                return True

            except requests.RequestException as e:
                log.info(f"    Error: {e}")
                continue

        # Fallback: use inline Spanish content
        log.info("  All PDF downloads failed, using inline Spanish fallback content")
        tmp = tempfile.NamedTemporaryFile(suffix=".txt", delete=False, mode="w", encoding="utf-8")
        tmp.write(SPANISH_FALLBACK_CONTENT)
        tmp.close()
        self._pdf_path = tmp.name
        self._pdf_source = "inline_fallback"

        size_bytes = len(SPANISH_FALLBACK_CONTENT.encode("utf-8"))
        self.doc_details["file_size_bytes"] = size_bytes
        self.doc_details["file_size_display"] = f"{size_bytes / 1024:.1f} KB"
        self.doc_details["source_url"] = "inline"
        self.doc_details["source_name"] = "Spanish-English Vocabulary Guide (inline fallback)"

        self.proof(
            "download", "PASS",
            f"Using inline fallback ({self.doc_details['file_size_display']})",
            {"source": "inline_fallback", "size_bytes": size_bytes},
        )
        return True

    # ------------------------------------------------------------------
    # Step 4: Upload document
    # ------------------------------------------------------------------

    def upload_document(self) -> bool:
        """Upload the downloaded PDF/text to the backend."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 4: Upload Document")
        log.info('#' * 72)

        if not self._pdf_path or not os.path.exists(self._pdf_path):
            self.proof("upload", "FAIL", "No file to upload")
            return False

        is_pdf = self._pdf_path.endswith(".pdf")
        filename = "spanish_english_guide.pdf" if is_pdf else "spanish_english_guide.txt"
        mime_type = "application/pdf" if is_pdf else "text/plain"

        with open(self._pdf_path, "rb") as f:
            file_bytes = f.read()

        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        file_bytes += f"\n<!-- test-run-{uuid.uuid4()} -->".encode()

        files = {"file": (filename, file_bytes, mime_type)}

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files=files,
                )
            except requests.ConnectionError as e:
                self.proof("upload", "FAIL", f"Connection error: {e}")
                return False

            if resp.status_code == 401 and attempt == 0:
                log.info("    Token expired, re-authenticating...")
                if self.login():
                    continue
            break

        if resp.status_code not in (200, 201):
            self.proof("upload", "FAIL", f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        self.doc_id = data.get("id") or data.get("document_id")
        if not self.doc_id:
            self.proof("upload", "FAIL", f"No document ID in response: {data}")
            return False

        self.doc_details["doc_id"] = self.doc_id
        self.doc_details["filename"] = filename
        self.doc_details["mime_type"] = mime_type

        self.proof(
            "upload", "PASS",
            f"Uploaded {filename} → doc_id={self.doc_id}",
            {"doc_id": self.doc_id, "filename": filename},
        )
        return True

    # ------------------------------------------------------------------
    # Step 5: Poll document processing
    # ------------------------------------------------------------------

    def poll_document_status(self, timeout: int = 120) -> bool:
        """Poll until document processing completes."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 5: Poll Document Processing")
        log.info('#' * 72)

        if not self.doc_id:
            self.proof("doc_processing", "FAIL", "No doc_id to poll")
            return False

        t0 = time.time()
        deadline = t0 + timeout
        last_status = "unknown"

        while time.time() < deadline:
            try:
                resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}")
            except requests.ConnectionError:
                time.sleep(3)
                continue

            if resp.status_code != 200:
                time.sleep(3)
                continue

            data = resp.json()
            status = data.get("status", "unknown")
            last_status = status
            log.info(f"    status={status} (elapsed={time.time() - t0:.0f}s)")

            if status == "completed":
                processing_ms = int((time.time() - t0) * 1000)
                self.doc_details["processing_time_ms"] = processing_ms
                self.doc_details["chunk_count"] = data.get("chunk_count", "?")
                self.doc_details["page_count"] = data.get("page_count", "?")
                self.doc_details["word_count"] = data.get("word_count", "?")
                self.doc_details["title"] = data.get("title", "?")

                self.proof(
                    "doc_processing", "PASS",
                    f"Processing completed in {processing_ms}ms — "
                    f"chunks={self.doc_details['chunk_count']}, pages={self.doc_details['page_count']}",
                    self.doc_details,
                )
                return True

            if status == "failed":
                error = data.get("processing_error") or data.get("error_message") or "Unknown error"
                self.proof("doc_processing", "FAIL", f"Processing failed: {error}")
                return False

            time.sleep(3)

        self.proof(
            "doc_processing", "FAIL",
            f"Timeout after {timeout}s. Last status: {last_status}",
        )
        return False

    # ------------------------------------------------------------------
    # Step 6: Generate workflow via NL prompt
    # ------------------------------------------------------------------

    def generate_workflow(self) -> bool:
        """Use the AI prompt bar to generate a flashcard workflow dynamically."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 6: Generate Flashcard Workflow via NL Prompt")
        log.info('#' * 72)

        prompt = (
            "Extract key vocabulary, grammar concepts, and common phrases from my "
            "Spanish-English study material, then generate interactive Q&A flashcards "
            "organized by topic with difficulty levels"
        )
        log.info(f'  Prompt: "{prompt}"')

        t0 = time.time()
        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/generate",
                    json={"prompt": prompt, "vertical_hint": "student"},
                )
            except requests.ConnectionError as e:
                self.proof("generate_workflow", "FAIL", f"Connection error: {e}")
                return False

            if resp.status_code == 401 and attempt == 0:
                log.info("    Token expired, re-authenticating...")
                if self.login():
                    continue
            break

        gen_ms = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self.proof(
                "generate_workflow", "FAIL",
                f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        definition = data.get("definition")
        if not definition:
            self.proof("generate_workflow", "FAIL", f"No definition in response: {list(data.keys())}")
            return False

        steps = definition.get("steps", [])
        agent_types = [s.get("agent") for s in steps]
        has_generator = "generator" in agent_types

        self.generated_definition = definition
        self.generate_details = {
            "prompt": prompt,
            "latency_ms": gen_ms,
            "workflow_name": definition.get("name"),
            "vertical": definition.get("vertical"),
            "agent_types": agent_types,
            "step_count": len(steps),
        }

        log.info(f"    Generated: {definition.get('name')} — {len(steps)} steps — {agent_types}")
        log.info(f"    Generation time: {gen_ms}ms")

        if not has_generator:
            self.proof(
                "generate_workflow", "FAIL",
                f"No generator step in AI-generated workflow. Steps: {agent_types}",
                self.generate_details,
            )
            return False

        self.proof(
            "generate_workflow", "PASS",
            f"Generated {len(steps)}-step workflow [{' → '.join(agent_types)}] in {gen_ms}ms",
            self.generate_details,
        )
        return True

    # ------------------------------------------------------------------
    # Step 7: Save as custom workflow
    # ------------------------------------------------------------------

    def save_as_custom(self) -> bool:
        """Save the AI-generated definition as a custom workflow."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7: Save as Custom Workflow")
        log.info('#' * 72)

        if not self.generated_definition:
            self.proof("save_custom", "FAIL", "No generated definition to save")
            return False

        uid = uuid.uuid4().hex[:8]
        name = f"flashcard_e2e_{uid}"

        payload = {
            "name": name,
            "vertical": self.generated_definition.get("vertical", "student"),
            "description": "AI-generated flashcard workflow (E2E test)",
            "definition": self.generated_definition,
        }

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/custom",
                    json=payload,
                )
            except requests.ConnectionError as e:
                self.proof("save_custom", "FAIL", f"Connection error: {e}")
                return False

            if resp.status_code == 401 and attempt == 0:
                log.info("    Token expired, re-authenticating...")
                if self.login():
                    continue
            break

        if resp.status_code not in (200, 201):
            self.proof("save_custom", "FAIL", f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        wf_id = data.get("id")
        if wf_id:
            self.custom_workflow_ids.append(wf_id)

        self.generated_workflow_name = name
        log.info(f"    Saved: {name} (id={wf_id})")

        self.proof(
            "save_custom", "PASS",
            f"Saved custom workflow: {name}",
            {"workflow_name": name, "workflow_id": wf_id},
        )
        return True

    # ------------------------------------------------------------------
    # Step 8: Execute the custom workflow
    # ------------------------------------------------------------------

    def execute_workflow(self) -> bool:
        """Execute the saved custom flashcard workflow."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 8: Execute Custom Flashcard Workflow")
        log.info('#' * 72)

        if not self.doc_id or not self.generated_workflow_name:
            self.proof("execute", "FAIL", "Missing doc_id or workflow_name")
            return False

        payload = {
            "query": (
                "Generate Spanish-English flashcards covering vocabulary, "
                "grammar, verb conjugations, and common phrases from this study material"
            ),
            "workflow_name": self.generated_workflow_name,
            "document_ids": [self.doc_id],
            "output_format": "structured_json",
        }

        for attempt in range(6):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/execute",
                    json=payload,
                )
            except requests.ConnectionError as e:
                self.proof("execute", "FAIL", f"Connection error: {e}")
                return False

            if resp.status_code == 401 and attempt == 0:
                log.info("    Token expired, re-authenticating...")
                if self.login():
                    continue

            if resp.status_code == 429 and attempt < 5:
                wait = 10 * (attempt + 1)
                log.info(f"    429 rate limit, retrying in {wait}s (attempt {attempt + 1}/5)")
                time.sleep(wait)
                continue
            break

        if resp.status_code != 202:
            self.proof("execute", "FAIL", f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        self.exec_id = data.get("execution_id")
        if not self.exec_id:
            self.proof("execute", "FAIL", f"No execution_id in response: {data}")
            return False

        self.proof(
            "execute", "PASS",
            f"Workflow '{self.generated_workflow_name}' started: execution_id={self.exec_id}",
            {"execution_id": self.exec_id, "workflow_name": self.generated_workflow_name},
        )
        return True

    # ------------------------------------------------------------------
    # Step 9: Poll workflow + extract flashcards
    # ------------------------------------------------------------------

    def poll_workflow(self, timeout: int = 180) -> bool:
        """Poll workflow execution until complete, then extract flashcards."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 9: Poll Workflow & Extract Flashcards")
        log.info('#' * 72)

        if not self.exec_id:
            self.proof("workflow_results", "FAIL", "No exec_id to poll")
            return False

        t0 = time.time()
        deadline = t0 + timeout
        last_status = "unknown"

        while time.time() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{self.exec_id}"
                )
            except requests.ConnectionError:
                time.sleep(3)
                continue

            if resp.status_code == 401:
                self.login()
                time.sleep(1)
                continue

            if resp.status_code != 200:
                time.sleep(3)
                continue

            data = resp.json()
            status = data.get("status", "")
            steps_done = data.get("steps_completed", "?")
            steps_total = data.get("steps_total", "?")
            last_status = status
            log.info(f"    status={status} steps={steps_done}/{steps_total} (elapsed={time.time() - t0:.0f}s)")

            if status == "completed":
                exec_ms = int((time.time() - t0) * 1000)
                self.workflow_details = {
                    "status": "completed",
                    "execution_time_ms": data.get("execution_time_ms", exec_ms),
                    "poll_time_ms": exec_ms,
                    "steps_completed": steps_done,
                    "steps_total": steps_total,
                }

                # Extract flashcards
                checkpoint = data.get("checkpoint_state") or {}
                self.sections, self.flashcards = self._extract_flashcards(checkpoint)

                # Compute stats
                topics = sorted(set(c.get("topic", "General") for c in self.flashcards))
                difficulties = {}
                for c in self.flashcards:
                    d = c.get("difficulty", "unknown")
                    difficulties[d] = difficulties.get(d, 0) + 1

                self.workflow_details["section_count"] = len(self.sections)
                self.workflow_details["flashcard_count"] = len(self.flashcards)
                self.workflow_details["topics"] = topics
                self.workflow_details["difficulty_distribution"] = difficulties
                self.workflow_details["checkpoint_keys"] = list(checkpoint.keys())

                if self.flashcards:
                    self.proof(
                        "workflow_results", "PASS",
                        f"{len(self.flashcards)} flashcards across {len(topics)} topics "
                        f"in {self.workflow_details['execution_time_ms']}ms",
                        {
                            "flashcard_count": len(self.flashcards),
                            "topics": topics,
                            "difficulties": difficulties,
                            "section_count": len(self.sections),
                            "sample_card": self.flashcards[0] if self.flashcards else None,
                        },
                    )
                    return True
                elif self.sections:
                    self.proof(
                        "workflow_results", "PASS",
                        f"Workflow completed with {len(self.sections)} sections but no flashcard-type sections",
                        {"section_types": [s.get("type") for s in self.sections]},
                    )
                    return True
                else:
                    self.proof(
                        "workflow_results", "FAIL",
                        f"Workflow completed but no output found. Checkpoint keys: {list(checkpoint.keys())}",
                    )
                    return False

            if status in ("failed", "cancelled"):
                error = data.get("error_message", "Unknown error")
                self.proof("workflow_results", "FAIL", f"Workflow {status}: {error}")
                return False

            time.sleep(3)

        self.proof(
            "workflow_results", "FAIL",
            f"Timeout after {timeout}s. Last status: {last_status}",
        )
        return False

    def _extract_flashcards(
        self, checkpoint: Dict[str, Any]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Extract structured sections and flashcard cards from checkpoint state."""
        sections: List[Dict[str, Any]] = []

        # Primary: look in known generator step
        for step_name in ("generate_flashcards", "generate_summary"):
            step_data = checkpoint.get(step_name, {})
            if isinstance(step_data, dict):
                s = step_data.get("structured_sections")
                if s and isinstance(s, list):
                    sections = s
                    break

        # Fallback: scan all keys
        if not sections:
            for key, value in checkpoint.items():
                if isinstance(value, dict):
                    s = value.get("structured_sections")
                    if s and isinstance(s, list):
                        sections = s
                        break

        # Extract flashcard items from flashcard-type sections
        cards: List[Dict[str, Any]] = []
        for section in sections:
            if section.get("type") == "flashcard":
                data = section.get("data", {})
                section_cards = data.get("cards", [])
                if isinstance(section_cards, list):
                    cards.extend(section_cards)

        return sections, cards

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete test document, custom workflow, and temp file."""
        log.info("\n  Cleaning up...")

        if self.doc_id:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{self.doc_id}")
                log.info(f"    Deleted document {self.doc_id}")
            except Exception:
                pass

        for wf_id in self.custom_workflow_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/workflows/custom/{wf_id}")
                log.info(f"    Deleted custom workflow {wf_id}")
            except Exception:
                pass

        if self._pdf_path and os.path.exists(self._pdf_path):
            try:
                os.unlink(self._pdf_path)
                log.info(f"    Removed temp file {self._pdf_path}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # HTML Report
    # ------------------------------------------------------------------

    def generate_html_report(self, ts: str, elapsed: float) -> str:
        """Generate a detailed HTML report with flashcard gallery."""
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = len(self.results)
        fc_count = len(self.flashcards)
        topic_count = len(self.workflow_details.get("topics", []))

        html: List[str] = []
        html.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Flashcard E2E Report — {self.env} — {ts}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 8px; }}
  h2 {{ font-size: 22px; font-weight: 600; margin: 32px 0 16px; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }}
  h3 {{ font-size: 18px; font-weight: 600; margin: 16px 0 8px; }}
  .meta {{ color: #64748b; font-size: 14px; margin-bottom: 24px; }}
  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 16px; margin: 24px 0; }}
  .card {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); text-align: center; }}
  .card .num {{ font-size: 36px; font-weight: 700; }}
  .card .label {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
  .card.pass .num {{ color: #16a34a; }}
  .card.fail .num {{ color: #dc2626; }}
  .card.total .num {{ color: #2563eb; }}
  .card.time .num {{ color: #7c3aed; font-size: 24px; }}
  .card.fc .num {{ color: #0891b2; }}
  .card.topic .num {{ color: #059669; }}

  .info-card {{ background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 24px 0; }}
  .info-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
  .info-item {{ }}
  .info-label {{ font-size: 12px; font-weight: 600; color: #64748b; text-transform: uppercase; margin-bottom: 2px; }}
  .info-value {{ font-size: 15px; font-weight: 600; }}

  .step-table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  .step-table th {{ background: #f1f5f9; text-align: left; padding: 10px 12px; font-size: 13px; border-bottom: 2px solid #e2e8f0; }}
  .step-table td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; font-size: 14px; }}
  .step-table tr.pass td {{ background: #f0fdf4; }}
  .step-table tr.fail td {{ background: #fef2f2; }}
  .badge {{ padding: 3px 10px; border-radius: 12px; font-size: 11px; font-weight: 600; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .badge.info {{ background: #dbeafe; color: #1e40af; }}

  .pipeline {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; align-items: center; }}
  .pipeline-step {{ background: #dbeafe; color: #1e40af; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 600; }}
  .pipeline-arrow {{ color: #94a3b8; font-size: 18px; }}

  /* Flashcard gallery */
  .fc-stats {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0; }}
  .diff-pill {{ padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }}
  .diff-pill.basic, .diff-pill.easy {{ background: #dcfce7; color: #166534; }}
  .diff-pill.intermediate, .diff-pill.medium {{ background: #fef3c7; color: #92400e; }}
  .diff-pill.advanced, .diff-pill.hard {{ background: #fee2e2; color: #991b1b; }}
  .diff-pill.unknown {{ background: #f1f5f9; color: #64748b; }}

  .fc-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; margin-top: 16px; }}
  .fc-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; overflow: hidden; transition: box-shadow 0.2s; }}
  .fc-card:hover {{ box-shadow: 0 4px 12px rgba(0,0,0,.1); }}
  .fc-meta {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 16px; background: #f8fafc; border-bottom: 1px solid #f1f5f9; }}
  .fc-topic {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; background: #dbeafe; color: #1e40af; }}
  .fc-diff {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; }}
  .fc-diff.basic, .fc-diff.easy {{ background: #dcfce7; color: #166534; }}
  .fc-diff.intermediate, .fc-diff.medium {{ background: #fef3c7; color: #92400e; }}
  .fc-diff.advanced, .fc-diff.hard {{ background: #fee2e2; color: #991b1b; }}
  .fc-question {{ padding: 16px; background: #fafbfc; border-bottom: 1px solid #f1f5f9; }}
  .fc-question .qlabel {{ font-size: 11px; font-weight: 700; color: #3b82f6; text-transform: uppercase; margin-bottom: 4px; }}
  .fc-answer {{ padding: 16px; }}
  .fc-answer .alabel {{ font-size: 11px; font-weight: 700; color: #16a34a; text-transform: uppercase; margin-bottom: 4px; }}

  /* Section rendering */
  .section {{ border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; margin: 8px 0; }}
  .section-header {{ background: #f1f5f9; padding: 10px 16px; display: flex; justify-content: space-between; align-items: center; }}
  .section-type {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; background: #dbeafe; color: #1e40af; }}
  .section-body {{ padding: 12px 16px; font-size: 14px; }}
  .section-body pre {{ background: #f8fafc; padding: 8px; border-radius: 4px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; }}

  details {{ margin: 16px 0; }}
  summary {{ cursor: pointer; font-weight: 600; padding: 8px; background: #f1f5f9; border-radius: 8px; }}
  details pre {{ background: #1e293b; color: #e2e8f0; padding: 16px; border-radius: 8px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; margin-top: 8px; }}
</style>
</head>
<body>
<div class="container">
<h1>Flashcard Generator E2E Test Report</h1>
<p class="meta">
  Environment: <strong>{self.env}</strong> |
  Email: <strong>{_html_escape(self.test_email or '?')}</strong> |
  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
  Duration: {elapsed:.1f}s
</p>

<div class="summary-cards">
  <div class="card total"><div class="num">{total}</div><div class="label">Test Steps</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="label">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="label">Failed</div></div>
  <div class="card time"><div class="num">{elapsed:.0f}s</div><div class="label">Duration</div></div>
  <div class="card fc"><div class="num">{fc_count}</div><div class="label">Flashcards</div></div>
  <div class="card topic"><div class="num">{topic_count}</div><div class="label">Topics</div></div>
</div>
""")

        # Test Steps Table
        html.append('<h2>Test Steps</h2>')
        html.append('<table class="step-table"><thead><tr>')
        html.append('<th>#</th><th>Step</th><th>Status</th><th>Summary</th>')
        html.append('</tr></thead><tbody>')
        for i, r in enumerate(self.results, 1):
            status_class = r["status"].lower()
            badge_class = "pass" if r["status"] == "PASS" else "fail" if r["status"] == "FAIL" else "info"
            html.append(
                f'<tr class="{status_class}">'
                f'<td>{i}</td>'
                f'<td><strong>{_html_escape(r["step"])}</strong></td>'
                f'<td><span class="badge {badge_class}">{r["status"]}</span></td>'
                f'<td>{_html_escape(r["summary"][:200])}</td>'
                f'</tr>'
            )
        html.append('</tbody></table>')

        # Upload Statistics
        if self.doc_details:
            html.append('<h2>Upload Statistics</h2>')
            html.append('<div class="info-card"><div class="info-grid">')
            info_items = [
                ("Source", self.doc_details.get("source_name", "?")),
                ("File Name", self.doc_details.get("filename", "?")),
                ("File Size", self.doc_details.get("file_size_display", "?")),
                ("MIME Type", self.doc_details.get("mime_type", "?")),
                ("Document Title", self.doc_details.get("title", "?")),
                ("Processing Time", f"{self.doc_details.get('processing_time_ms', '?')}ms"),
                ("Chunks", str(self.doc_details.get("chunk_count", "?"))),
                ("Pages", str(self.doc_details.get("page_count", "?"))),
            ]
            for label, value in info_items:
                html.append(
                    f'<div class="info-item">'
                    f'<div class="info-label">{label}</div>'
                    f'<div class="info-value">{_html_escape(str(value))}</div>'
                    f'</div>'
                )
            html.append('</div></div>')

        # NL Generation
        if self.generate_details:
            html.append('<h2>AI Workflow Generation</h2>')
            html.append('<div class="info-card">')
            prompt = self.generate_details.get("prompt", "")
            html.append(f'<p style="background:#fff7ed;border:1px solid #fed7aa;border-radius:10px;padding:12px 16px;font-style:italic;color:#92400e;margin-bottom:16px;">'
                         f'\U0001F4AC {_html_escape(prompt)}</p>')
            html.append('<div class="info-grid">')
            gen_items = [
                ("Generated Name", self.generate_details.get("workflow_name", "?")),
                ("Vertical", self.generate_details.get("vertical", "?")),
                ("Steps", str(self.generate_details.get("step_count", "?"))),
                ("Agent Types", " → ".join(self.generate_details.get("agent_types", []))),
                ("Generation Time", f"{self.generate_details.get('latency_ms', '?')}ms"),
                ("Saved As", self.generated_workflow_name or "?"),
            ]
            for label, value in gen_items:
                html.append(
                    f'<div class="info-item">'
                    f'<div class="info-label">{label}</div>'
                    f'<div class="info-value">{_html_escape(str(value))}</div>'
                    f'</div>'
                )
            html.append('</div></div>')

        # Workflow Execution
        if self.workflow_details:
            html.append('<h2>Workflow Execution</h2>')
            html.append('<div class="info-card">')

            # Pipeline visualization (from AI-generated definition)
            agent_types = self.generate_details.get("agent_types", [])
            if agent_types:
                html.append('<div class="pipeline">')
                for i, agent in enumerate(agent_types):
                    if i > 0:
                        html.append('<span class="pipeline-arrow">\u2192</span>')
                    html.append(f'<span class="pipeline-step">{_html_escape(agent)}</span>')
                html.append('</div>')
            else:
                html.append('<div class="pipeline">')
                html.append('<span class="pipeline-step">extractor</span>')
                html.append('<span class="pipeline-arrow">\u2192</span>')
                html.append('<span class="pipeline-step">generator</span>')
                html.append('</div>')

            html.append('<div class="info-grid" style="margin-top:16px;">')
            wf_items = [
                ("Status", self.workflow_details.get("status", "?")),
                ("Execution Time", f"{self.workflow_details.get('execution_time_ms', '?')}ms"),
                ("Steps", f"{self.workflow_details.get('steps_completed', '?')}/{self.workflow_details.get('steps_total', '?')}"),
                ("Sections", str(self.workflow_details.get("section_count", 0))),
                ("Flashcards", str(self.workflow_details.get("flashcard_count", 0))),
                ("Topics", str(len(self.workflow_details.get("topics", [])))),
            ]
            for label, value in wf_items:
                html.append(
                    f'<div class="info-item">'
                    f'<div class="info-label">{label}</div>'
                    f'<div class="info-value">{_html_escape(str(value))}</div>'
                    f'</div>'
                )
            html.append('</div></div>')

        # Flashcard Gallery
        if self.flashcards:
            html.append('<h2>Flashcard Gallery</h2>')

            # Difficulty distribution pills
            difficulties = self.workflow_details.get("difficulty_distribution", {})
            if difficulties:
                html.append('<div class="fc-stats">')
                for diff, count in sorted(difficulties.items()):
                    css = diff.lower()
                    html.append(f'<span class="diff-pill {css}">{_html_escape(diff.title())}: {count}</span>')
                html.append('</div>')

            # Topic list
            topics = self.workflow_details.get("topics", [])
            if topics:
                html.append(f'<p style="color:#64748b;font-size:13px;margin:8px 0;">Topics: {_html_escape(", ".join(topics))}</p>')

            # Flashcard grid
            html.append('<div class="fc-grid">')
            for i, card in enumerate(self.flashcards):
                topic = card.get("topic", "General")
                diff = card.get("difficulty", "unknown")
                question = card.get("question", "No question")
                answer = card.get("answer", "No answer")
                diff_css = diff.lower()

                html.append(f'<div class="fc-card">')
                html.append(f'<div class="fc-meta">')
                html.append(f'<span class="fc-topic">{_html_escape(topic)}</span>')
                html.append(f'<span class="fc-diff {diff_css}">{_html_escape(diff.title())}</span>')
                html.append('</div>')
                html.append(f'<div class="fc-question">')
                html.append(f'<div class="qlabel">Question</div>')
                html.append(f'{_html_escape(question)}')
                html.append('</div>')
                html.append(f'<div class="fc-answer">')
                html.append(f'<div class="alabel">Answer</div>')
                html.append(f'{_html_escape(answer)}')
                html.append('</div>')
                html.append('</div>')
            html.append('</div>')

        # Non-flashcard sections
        non_fc_sections = [s for s in self.sections if s.get("type") != "flashcard"]
        if non_fc_sections:
            html.append('<h2>Other Output Sections</h2>')
            for section in non_fc_sections:
                stype = section.get("type", "unknown")
                title = section.get("title", "Untitled")
                data = section.get("data", {})
                html.append('<div class="section">')
                html.append(f'<div class="section-header">')
                html.append(f'<strong>{_html_escape(title)}</strong>')
                html.append(f'<span class="section-type">{stype}</span>')
                html.append('</div>')
                html.append(f'<div class="section-body">')
                html.append(f'<pre>{_html_escape(json.dumps(data, indent=2, default=str)[:2000])}</pre>')
                html.append('</div></div>')

        # Raw JSON (collapsible)
        html.append('<h2>Debug</h2>')
        html.append('<details><summary>Raw Checkpoint JSON</summary>')
        raw_data = {
            "doc_details": self.doc_details,
            "workflow_details": self.workflow_details,
            "section_count": len(self.sections),
            "flashcard_count": len(self.flashcards),
            "sections_preview": self.sections[:3] if self.sections else [],
        }
        html.append(f'<pre>{_html_escape(json.dumps(raw_data, indent=2, default=str)[:5000])}</pre>')
        html.append('</details>')

        html.append("</div></body></html>")

        html_path = f"flashcard_e2e_report_{self.env}_{ts}.html"
        with open(html_path, "w") as f:
            f.write("\n".join(html))
        return html_path

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def print_summary(self) -> bool:
        """Print summary and save JSON + HTML reports."""
        elapsed = time.time() - self.start_time

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = len(self.results)

        log.info(f"\n\n{'=' * 72}")
        log.info("FLASHCARD E2E TEST SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment:   {self.env}")
        log.info(f"  Test email:    {self.test_email}")
        log.info(f"  Total steps:   {total}")
        log.info(f"  \u2705 PASS:        {passed}")
        log.info(f"  \u274c FAIL:        {failed}")
        log.info(f"  Flashcards:    {len(self.flashcards)}")
        log.info(f"  Topics:        {len(self.workflow_details.get('topics', []))}")
        log.info(f"  Duration:      {elapsed:.1f}s")

        failures = [r for r in self.results if r["status"] == "FAIL"]
        if failures:
            log.info(f"\n  Failures:")
            for r in failures:
                log.info(f"    \u274c {r['step']}: {r['summary'][:100]}")

        log.info(f"\n{'=' * 72}")

        # JSON report
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            "agent": "flashcard_e2e",
            "env": self.env,
            "test_email": self.test_email,
            "timestamp": datetime.now().isoformat(),
            "duration_s": round(elapsed, 1),
            "summary": {
                "total": total,
                "passed": passed,
                "failed": failed,
                "flashcard_count": len(self.flashcards),
                "topic_count": len(self.workflow_details.get("topics", [])),
            },
            "doc_details": self.doc_details,
            "workflow_details": self.workflow_details,
            "results": self.results,
        }
        json_path = f"flashcard_e2e_report_{self.env}_{ts}.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"  JSON report: {json_path}")

        # HTML report
        html_path = self.generate_html_report(ts, elapsed)
        log.info(f"  HTML report: {html_path}")

        return failed == 0

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Execute the full E2E test flow."""
        # Step 1: Register
        if not self.register_user():
            return self.print_summary()

        # Step 2: Login
        if not self.login():
            return self.print_summary()

        # Step 3: Download PDF
        if not self.download_pdf():
            return self.print_summary()

        # Step 4: Upload
        if not self.upload_document():
            self.cleanup()
            return self.print_summary()

        # Step 5: Wait for processing
        if not self.poll_document_status():
            self.cleanup()
            return self.print_summary()

        # Step 6: Generate workflow via NL prompt
        if not self.generate_workflow():
            self.cleanup()
            return self.print_summary()

        # Step 7: Save as custom workflow
        if not self.save_as_custom():
            self.cleanup()
            return self.print_summary()

        # Step 8: Execute the custom workflow
        if not self.execute_workflow():
            self.cleanup()
            return self.print_summary()

        # Step 9: Poll + extract
        self.poll_workflow()

        # Cleanup + report
        self.cleanup()
        return self.print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai — Flashcard Generator E2E Testing Agent"
    )
    parser.add_argument(
        "--env",
        choices=["local", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    args = parser.parse_args()

    load_env_file("backend/.env")

    if args.env == "local":
        base_url = os.environ.get("TEST_LOCAL_URL", "http://localhost:8001")
    else:
        base_url = os.environ.get(
            "TEST_PROD_URL",
            "https://api.example.com",
        )

    log.info(f"\n{SEPARATOR}")
    log.info("Leepi.ai — Flashcard Generator E2E Testing Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Base URL:    {base_url}")
    log.info(SEPARATOR)

    agent = FlashcardE2ETestAgent(base_url=base_url, env=args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
