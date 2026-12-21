#!/usr/bin/env python3
"""
Leepi.ai — Competitive RAG Benchmark (configurable platforms + judge)

Uploads documents to selected platforms, sends identical queries,
captures exact responses + latency, runs LLM judge scoring,
and does automated fact-check scoring.

4 domains: Tax, Research Papers, Medical Guidelines, Legal Documents.
Platforms: Leepi, OpenAI (GPT-4o), Claude (Sonnet), Groq (llama-3.3-70b).
Judge: OpenAI GPT-4o (default) or Groq llama-3.3-70b.

Usage:
    python backend/scripts/competitive_benchmark.py --env prod                                  # all platforms, all domains
    python backend/scripts/competitive_benchmark.py --env prod --platforms Leepi,OpenAI,Claude   # 3-way (no Groq competitor)
    python backend/scripts/competitive_benchmark.py --env prod --judge groq                     # Groq as judge
    python backend/scripts/competitive_benchmark.py --env prod --platforms Leepi,OpenAI,Claude --judge groq  # 3-way, Groq judges
    python backend/scripts/competitive_benchmark.py --env prod --domain research                # single domain
"""

import os
import sys
import json
import time
import base64
import subprocess
import argparse
import logging
from datetime import datetime
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("CompBenchmark")

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_report_builder import load_env_file, HTMLReportBuilder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEP = "=" * 72
THIN = "-" * 72

ALL_PLATFORMS = ["Leepi", "OpenAI", "Claude", "Groq"]

BASE_URLS = {
    "prod": "https://api.example.com",
    "local": "http://localhost:8001",
    "docker": "http://localhost:8001",
}

CREDS = {"email": "test@example.com", "password": "CHANGE_ME"}

# ---------------------------------------------------------------------------
# Domain configurations — docs + queries + system prompts
# ---------------------------------------------------------------------------
DOMAINS = {
    "tax": {
        "label": "Tax / Finance",
        "doc_subdir": "tax",
        "private_docs": True,  # uses sample_* PDFs, not public download
        "docs": [
            "sample_w2_pitt.pdf",
            "sample_schwab_1099.pdf",
            "sample_brokerage_statement.pdf",
            "sample_bank_statement.pdf",
        ],
        "system_prompt": "You are a tax document analyst. Answer questions accurately based on the provided documents. Always cite specific numbers from the documents.",
        "queries": [
            {
                "id": "tax_q1",
                "query": "What are the total wages reported on the W-2 and how much federal income tax was withheld?",
                "target_doc": "sample_w2_pitt.pdf",
                "required_facts": ["44,629.35", "7,631.62", "University of Pittsburgh"],
            },
            {
                "id": "tax_q2",
                "query": "What are the total ordinary dividends, qualified dividends, and capital gain distributions reported on the 1099-DIV?",
                "target_doc": "sample_schwab_1099.pdf",
                "required_facts": ["5,805", "2,380", "1,575"],
            },
            {
                "id": "tax_q3",
                "query": "What is the ending portfolio value, and what are the top 5 holdings by value in the brokerage account?",
                "target_doc": "sample_brokerage_statement.pdf",
                "required_facts": ["274,222", "Johnson & Johnson", "Apple", "47,113", "28,892"],
            },
            {
                "id": "tax_q4",
                "query": "What is the beginning balance, ending balance, and list all deposits and withdrawals on the bank statement?",
                "target_doc": "sample_bank_statement.pdf",
                "required_facts": ["7,126.11", "10,521.19", "3,615.08", "20.00"],
            },
            {
                "id": "tax_q5",
                "query": "Across all tax documents, summarize the total taxable income, total taxes withheld, and total investment gains or losses.",
                "target_doc": None,
                "required_facts": ["44,629", "7,631", "5,805", "274,222"],
            },
        ],
    },
    "research": {
        "label": "Research Papers",
        "doc_subdir": "research",
        "private_docs": False,
        "docs": [
            "attention_is_all_you_need.pdf",
            "bert.pdf",
            "covid19_systematic_review.pdf",
        ],
        "system_prompt": "You are a research paper analyst. Answer questions accurately based on the provided academic papers. Always cite specific numbers, equations, and results from the papers.",
        "queries": [
            {
                "id": "research_q1",
                "query": "In the Transformer paper, what are the key components of the model architecture? How many encoder and decoder layers are used, what is the model dimension, and how many attention heads?",
                "target_doc": "attention_is_all_you_need.pdf",
                "required_facts": ["6", "512", "8", "Scaled Dot-Product Attention", "Multi-Head Attention"],
            },
            {
                "id": "research_q2",
                "query": "What BLEU scores did the Transformer achieve on the WMT 2014 English-to-German and English-to-French translation tasks, and how did this compare to previous state-of-the-art models?",
                "target_doc": "attention_is_all_you_need.pdf",
                "required_facts": ["28.4", "41.0", "English-to-German", "English-to-French"],
            },
            {
                "id": "research_q3",
                "query": "What are the two pre-training objectives used in BERT, and what are the parameter counts for BERT-Base and BERT-Large?",
                "target_doc": "bert.pdf",
                "required_facts": ["masked language model", "next sentence prediction", "110M", "340M"],
            },
            {
                "id": "research_q4",
                "query": "How does BERT's approach to pre-training differ from GPT and ELMo? What is the key architectural difference that makes BERT bidirectional?",
                "target_doc": "bert.pdf",
                "required_facts": ["bidirectional", "left-to-right", "masked", "Transformer"],
            },
            {
                "id": "research_q5",
                "query": "Across the Transformer and BERT papers, compare the attention mechanisms used. What are the training costs reported in each paper?",
                "target_doc": None,
                "required_facts": ["self-attention", "multi-head", "Transformer", "BERT"],
            },
        ],
    },
    "medical": {
        "label": "Medical Guidelines",
        "doc_subdir": "medical",
        "private_docs": False,
        "docs": [
            "who_hypertension_guidelines.pdf",
            "nih_hypertension_jnc7.pdf",
            "cdc_hand_hygiene.pdf",
            "nih_cholesterol_guidelines.pdf",
        ],
        "system_prompt": "You are a medical guidelines analyst. Answer questions accurately based on the provided clinical guidelines. Always cite specific thresholds, drug classes, and recommendations from the documents.",
        "queries": [
            {
                "id": "medical_q1",
                "query": "According to the WHO hypertension guidelines, what blood pressure thresholds define hypertension, and what are the first-line pharmacological treatments recommended?",
                "target_doc": "who_hypertension_guidelines.pdf",
                "required_facts": ["140", "90", "thiazide", "ACE inhibitor"],
            },
            {
                "id": "medical_q2",
                "query": "According to JNC 7, what are the blood pressure classifications (normal, prehypertension, Stage 1, Stage 2) and their corresponding systolic/diastolic ranges?",
                "target_doc": "nih_hypertension_jnc7.pdf",
                "required_facts": ["120", "80", "140", "160", "prehypertension", "Stage 1", "Stage 2"],
            },
            {
                "id": "medical_q3",
                "query": "What does the CDC hand hygiene guideline recommend regarding alcohol-based hand rubs vs handwashing with soap and water? When is each method preferred?",
                "target_doc": "cdc_hand_hygiene.pdf",
                "required_facts": ["alcohol-based", "soap and water", "visibly soiled"],
            },
            {
                "id": "medical_q4",
                "query": "According to the ATP III cholesterol guidelines, what are the LDL cholesterol classification levels (optimal, near optimal, borderline high, high, very high) and their mg/dL ranges?",
                "target_doc": "nih_cholesterol_guidelines.pdf",
                "required_facts": ["100", "130", "160", "190", "optimal", "borderline high"],
            },
            {
                "id": "medical_q5",
                "query": "Across the WHO hypertension and JNC 7 guidelines, compare their blood pressure classification systems and first-line drug recommendations. Where do they agree and disagree?",
                "target_doc": None,
                "required_facts": ["140", "90", "thiazide", "ACE"],
            },
        ],
    },
    "legal": {
        "label": "Legal Documents",
        "doc_subdir": "legal",
        "private_docs": False,
        "docs": [
            "brown_v_board_of_education.pdf",
            "commercial_lease_agreement.htm",
            "fda_approval_letter.pdf",
        ],
        "system_prompt": "You are a legal document analyst. Answer questions accurately based on the provided court opinions, lease agreements, and regulatory documents. Always cite specific sections, holdings, parties, and terms from the documents.",
        "queries": [
            {
                "id": "legal_q1",
                "query": "What constitutional amendment was central to the Brown v. Board of Education decision, and what doctrine did it overturn?",
                "target_doc": "brown_v_board_of_education.pdf",
                "required_facts": ["fourteenth amendment", "equal protection", "separate but equal"],
            },
            {
                "id": "legal_q2",
                "query": "In Brown v. Board of Education, what was the Court's unanimous holding regarding segregation in public schools?",
                "target_doc": "brown_v_board_of_education.pdf",
                "required_facts": ["segregation", "equal protection"],
            },
            {
                "id": "legal_q3",
                "query": "Who are the landlord and tenant in the commercial lease agreement, and where is the leased property located?",
                "target_doc": "commercial_lease_agreement.htm",
                "required_facts": ["temple cb", "okra energy", "el monte"],
            },
            {
                "id": "legal_q4",
                "query": "What is the monthly rent schedule in the commercial lease, and when does the lease terminate?",
                "target_doc": "commercial_lease_agreement.htm",
                "required_facts": ["30,000", "may 31, 2020"],
            },
            {
                "id": "legal_q5",
                "query": "What is the security deposit amount in the commercial lease, and what is the early termination penalty?",
                "target_doc": "commercial_lease_agreement.htm",
                "required_facts": ["20,000", "300,000"],
            },
            {
                "id": "legal_q6",
                "query": "What drug was approved in the FDA approval letter, and what is its generic name?",
                "target_doc": "fda_approval_letter.pdf",
                "required_facts": ["sunlenca", "lenacapavir"],
            },
            {
                "id": "legal_q7",
                "query": "Who is the sponsor of the SUNLENCA drug application, and what was the approval date?",
                "target_doc": "fda_approval_letter.pdf",
                "required_facts": ["gilead", "december 22, 2022"],
            },
            {
                "id": "legal_q8",
                "query": "What medical condition is SUNLENCA indicated to treat, and what patient population is it approved for?",
                "target_doc": "fda_approval_letter.pdf",
                "required_facts": ["hiv", "treatment-experienced"],
            },
            {
                "id": "legal_q9",
                "query": "What is the NDA application number for SUNLENCA, and what is the expiry dating period for the injection?",
                "target_doc": "fda_approval_letter.pdf",
                "required_facts": ["215973", "24 months"],
            },
            {
                "id": "legal_q10",
                "query": "Was the SUNLENCA application referred to an FDA advisory committee? Why or why not?",
                "target_doc": "fda_approval_letter.pdf",
                "required_facts": ["advisory committee", "not referred"],
            },
            {
                "id": "legal_q11",
                "query": "What is the late fee percentage in the commercial lease agreement, and by when must rent be paid to avoid it?",
                "target_doc": "commercial_lease_agreement.htm",
                "required_facts": ["5%", "tenth day"],
            },
            {
                "id": "legal_q12",
                "query": "How many renewal terms does the commercial lease allow, and what is the monthly rent during renewal periods?",
                "target_doc": "commercial_lease_agreement.htm",
                "required_facts": ["five", "100,000"],
            },
            {
                "id": "legal_q13",
                "query": "In Brown v. Board of Education, what prior Supreme Court precedent regarding 'separate but equal' was discussed, and from what year?",
                "target_doc": "brown_v_board_of_education.pdf",
                "required_facts": ["plessy", "ferguson"],
            },
            {
                "id": "legal_q14",
                "query": "Under what section of the Federal Food, Drug, and Cosmetic Act was the SUNLENCA NDA submitted?",
                "target_doc": "fda_approval_letter.pdf",
                "required_facts": ["505"],
            },
            {
                "id": "legal_q15",
                "query": "Across all three legal documents, compare the types of legal authority involved: constitutional law, contract law, and regulatory law.",
                "target_doc": None,
                "required_facts": ["fourteenth amendment", "lease", "fda"],
            },
        ],
    },
}

# Backward compat aliases
TAX_DOCS = DOMAINS["tax"]["docs"]
QUERIES = DOMAINS["tax"]["queries"]


# ---------------------------------------------------------------------------
# Automated Fact-Check Scoring
# ---------------------------------------------------------------------------
def fact_check(response: str, required_facts: list) -> dict:
    """Check how many required facts appear in the response. Pure string matching."""
    if not required_facts:
        return {"matched": 0, "total": 0, "recall": None, "details": []}

    matched = 0
    details = []
    resp_lower = response.lower()
    for fact in required_facts:
        found = fact.lower() in resp_lower
        if found:
            matched += 1
        details.append({"fact": fact, "found": found})

    return {
        "matched": matched,
        "total": len(required_facts),
        "recall": matched / len(required_facts) if required_facts else 0,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Groq API helper (curl-based, urllib blocked by Groq)
# ---------------------------------------------------------------------------
def groq_chat(messages: list, model: str = "llama-3.3-70b-versatile",
              temperature: float = 0.3, max_tokens: int = 2000) -> dict:
    """Call Groq API via curl (urllib blocked by Groq cloudflare)."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY not set", "response": "", "latency_ms": 0}

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    start = time.time()
    try:
        result = subprocess.run(
            ["curl", "-s", "-X", "POST", "https://api.groq.com/openai/v1/chat/completions",
             "-H", f"Authorization: Bearer {api_key}",
             "-H", "Content-Type: application/json",
             "-d", json.dumps(payload)],
            capture_output=True, text=True, timeout=60,
        )
        latency_ms = int((time.time() - start) * 1000)
        data = json.loads(result.stdout)
        if "error" in data:
            return {"error": data["error"], "response": "", "latency_ms": latency_ms}
        return {
            "response": data["choices"][0]["message"]["content"],
            "model": data.get("model", model),
            "latency_ms": latency_ms,
            "usage": data.get("usage", {}),
        }
    except Exception as e:
        return {"error": str(e), "response": "", "latency_ms": int((time.time() - start) * 1000)}


# ---------------------------------------------------------------------------
# Claude API helper (Anthropic Messages API with PDF support)
# ---------------------------------------------------------------------------
class ClaudeBenchmark:
    """Uses Anthropic Messages API with native PDF support."""

    def __init__(self):
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            log.error("ANTHROPIC_API_KEY not set")
        self.pdf_data = {}  # filename -> base64 data

    def load_files(self, doc_paths: list) -> bool:
        """Load PDF files as base64 for Claude's native PDF support."""
        for path in doc_paths:
            name = Path(path).name
            with open(path, "rb") as f:
                data = base64.standard_b64encode(f.read()).decode("utf-8")
            self.pdf_data[name] = data
            log.info(f"  Claude: Loaded {name} ({len(data) // 1024}KB base64)")
        return True

    def query(self, query_text: str, doc_names: list = None, system_prompt: str = None) -> dict:
        """Query Claude with PDF documents attached."""
        if not self.api_key:
            return {"error": "ANTHROPIC_API_KEY not set", "response": "", "latency_ms": 0}

        sys_prompt = system_prompt or "You are a document analyst. Answer questions accurately based on the provided documents. Always cite specific numbers from the documents."

        # Build content blocks: PDFs first, then the query
        content = []
        names_to_use = doc_names or list(self.pdf_data.keys())
        for name in names_to_use:
            if name in self.pdf_data:
                content.append({
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": self.pdf_data[name],
                    },
                })

        content.append({"type": "text", "text": query_text})

        payload = {
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 2000,
            "temperature": 0.3,
            "messages": [{"role": "user", "content": content}],
            "system": sys_prompt,
        }

        start = time.time()
        try:
            # Retry with exponential backoff on 429 rate limits
            max_retries = 4
            for attempt in range(max_retries + 1):
                resp = requests.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                        "anthropic-beta": "pdfs-2024-09-25",
                        "content-type": "application/json",
                    },
                    json=payload,
                    timeout=120,
                )
                if resp.status_code == 429 and attempt < max_retries:
                    retry_after = int(resp.headers.get("retry-after", 0))
                    wait = max(retry_after, 2 ** (attempt + 1))  # 2, 4, 8, 16s
                    print(f"  Claude: rate limited, retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait)
                    continue
                break

            latency_ms = int((time.time() - start) * 1000)

            if resp.status_code != 200:
                return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "response": "", "latency_ms": latency_ms}

            data = resp.json()
            response_text = ""
            for block in data.get("content", []):
                if block.get("type") == "text":
                    response_text += block["text"]

            return {
                "response": response_text,
                "model": data.get("model", "claude-sonnet-4-20250514"),
                "latency_ms": latency_ms,
                "usage": data.get("usage", {}),
            }
        except Exception as e:
            return {"error": str(e), "response": "", "latency_ms": int((time.time() - start) * 1000)}


# ---------------------------------------------------------------------------
# OpenAI Assistants API helper
# ---------------------------------------------------------------------------
class OpenAIBenchmark:
    """Uses OpenAI Assistants API with file_search (SDK v2.x)."""

    def __init__(self):
        try:
            import openai
            self.client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            self.openai = openai
        except ImportError:
            log.error("openai package not installed. Run: pip install openai")
            self.client = None

    def upload_files(self, doc_paths: list) -> list:
        """Upload files for use with Assistants API."""
        if not self.client:
            return []

        file_ids = []
        for path in doc_paths:
            file_size = os.path.getsize(path)
            name = Path(path).name
            if file_size > 512 * 1024 * 1024:
                log.warning(f"  OpenAI: Skipping {name} (too large)")
                continue
            log.info(f"  OpenAI: Uploading {name} ({file_size / 1024:.0f}KB)...")
            with open(path, "rb") as f:
                file_obj = self.client.files.create(file=f, purpose="assistants")
            file_ids.append(file_obj.id)
            log.info(f"  OpenAI: {name} → {file_obj.id}")

        return file_ids

    def query(self, file_ids: list, query: str, system_prompt: str = None) -> dict:
        """Query using OpenAI Assistants API with file_search."""
        if not self.client or not file_ids:
            return {"error": "No client or files", "response": "", "latency_ms": 0}

        instructions = system_prompt or "You are a document analyst. Answer questions accurately based on the uploaded documents. Always cite specific numbers."

        start = time.time()
        try:
            attachments = [{"file_id": fid, "tools": [{"type": "file_search"}]} for fid in file_ids]

            assistant = self.client.beta.assistants.create(
                name="Benchmark Assistant",
                instructions=instructions,
                model="gpt-4o",
                tools=[{"type": "file_search"}],
            )

            thread = self.client.beta.threads.create()
            self.client.beta.threads.messages.create(
                thread_id=thread.id, role="user", content=query,
                attachments=attachments,
            )
            run = self.client.beta.threads.runs.create_and_poll(
                thread_id=thread.id, assistant_id=assistant.id,
            )
            latency_ms = int((time.time() - start) * 1000)

            if run.status != "completed":
                try:
                    self.client.beta.assistants.delete(assistant.id)
                except Exception:
                    pass
                return {"error": f"Run status: {run.status}", "response": "", "latency_ms": latency_ms}

            messages = self.client.beta.threads.messages.list(thread_id=thread.id)
            response_text = ""
            citations = 0
            for msg in messages.data:
                if msg.role == "assistant":
                    for block in msg.content:
                        if block.type == "text":
                            response_text = block.text.value
                            if hasattr(block.text, "annotations"):
                                citations = len(block.text.annotations)
                    break

            try:
                self.client.beta.assistants.delete(assistant.id)
            except Exception:
                pass

            return {
                "response": response_text,
                "model": "gpt-4o",
                "latency_ms": latency_ms,
                "citations": citations,
            }
        except Exception as e:
            return {"error": str(e), "response": "", "latency_ms": int((time.time() - start) * 1000)}

    def cleanup(self, file_ids):
        """Delete uploaded files."""
        if not self.client:
            return
        for fid in file_ids:
            try:
                self.client.files.delete(fid)
            except Exception:
                pass
        log.info(f"  OpenAI: Cleaned up {len(file_ids)} files")


# ---------------------------------------------------------------------------
# Leepi API helper
# ---------------------------------------------------------------------------
class LeepiBenchmark:
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.timeout = 90
        self.token = None
        self.user_id = None
        self.org_id = None
        self.doc_ids = {}
        self._token_time = 0  # epoch when token was obtained

    def authenticate(self):
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": CREDS["email"], "email": CREDS["email"], "password": CREDS["password"],
        })
        if resp.status_code != 200:
            log.error(f"  Leepi auth failed: {resp.status_code} {resp.text[:200]}")
            return False

        data = resp.json()
        self.token = data["access_token"]
        self._token_time = time.time()
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})
        log.info(f"  Leepi: Authenticated as {CREDS['email']}")
        return True

    def _ensure_token(self):
        """Proactively refresh token if older than 20 minutes (JWT TTL is ~30 min)."""
        if time.time() - self._token_time > 1200:  # 20 min
            log.info("  Leepi: Token nearing expiry — refreshing...")
            self.authenticate()

    def clear_semantic_cache(self):
        """Clear RAG semantic cache to ensure fresh responses."""
        try:
            resp = self.session.delete(f"{self.base_url}/api/v1/rag/cache", timeout=10)
            if resp.status_code == 204:
                log.info("  Semantic cache cleared — all responses will be fresh")
            else:
                log.warning(f"  Cache clear returned HTTP {resp.status_code}")
        except Exception as e:
            log.warning(f"  Cache clear failed (non-fatal): {e}")

        # Verify
        try:
            resp = self.session.get(f"{self.base_url}/api/v1/rag/cache/stats", timeout=10)
            if resp.status_code == 200:
                stats = resp.json()
                log.info(f"  Cache size after clear: {stats.get('current_size', '?')}")
        except Exception:
            pass

    def upload_docs(self, doc_dir: str, doc_names: list) -> dict:
        uploaded = {}
        for name in doc_names:
            path = os.path.join(doc_dir, name)
            if not os.path.exists(path):
                log.warning(f"  Leepi: File not found: {path}")
                continue

            with open(path, "rb") as f:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (name, f, "application/pdf")},
                )
            if resp.status_code in (200, 201):
                doc_id = resp.json()["id"]
                uploaded[name] = doc_id
                log.info(f"  Leepi: Uploaded {name} → {doc_id[:12]}...")
            else:
                log.error(f"  Leepi: Upload failed {name}: {resp.status_code} {resp.text[:200]}")

        if uploaded:
            self._wait_for_docs(list(uploaded.values()))
        self.doc_ids = uploaded
        return uploaded

    def _wait_for_docs(self, doc_ids: list, timeout: int = 180):
        pending = set(doc_ids)
        start = time.time()
        while pending and (time.time() - start) < timeout:
            time.sleep(3)
            for doc_id in list(pending):
                try:
                    r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                    status = r.json().get("status", "unknown")
                    if status == "completed":
                        pending.discard(doc_id)
                        log.info(f"  Leepi: {doc_id[:8]} completed ({len(pending)} remaining)")
                    elif status == "failed":
                        pending.discard(doc_id)
                        log.warning(f"  Leepi: {doc_id[:8]} FAILED")
                except Exception as e:
                    log.warning(f"  Leepi: Poll error {doc_id[:8]}: {e}")

        if pending:
            log.error(f"  Leepi: {len(pending)} docs still pending after {timeout}s")

    def query(self, query_text: str, doc_ids: list = None, uid: str = "") -> dict:
        """Query Leepi RAG API with automatic token refresh."""
        self._ensure_token()

        payload = {
            "query": f"{query_text} [bench:{uid}]" if uid else query_text,
            "top_k": 20,
            "rerank": True,
            "model": "llama-3.3-70b-versatile",
            "temperature": 0.3,
        }
        if doc_ids:
            payload["document_ids"] = doc_ids

        start = time.time()
        try:
            resp = self.session.post(f"{self.base_url}/api/v1/rag/query", json=payload)
            latency_ms = int((time.time() - start) * 1000)

            # Auto-retry on 401 (token expired mid-request)
            if resp.status_code == 401:
                log.info("  Leepi: Got 401 — refreshing token and retrying...")
                self.authenticate()
                start = time.time()
                resp = self.session.post(f"{self.base_url}/api/v1/rag/query", json=payload)
                latency_ms = int((time.time() - start) * 1000)

            if resp.status_code != 200:
                return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}", "response": "", "latency_ms": latency_ms}

            data = resp.json()
            return {
                "response": data.get("response", ""),
                "model": data.get("model", "unknown"),
                "latency_ms": latency_ms,
                "server_ms": data.get("total_latency_ms", 0),
                "chunks_retrieved": data.get("chunks_retrieved", 0),
                "chunks_used": data.get("chunks_used", 0),
                "citations": data.get("citations", 0),
                "strategy": data.get("strategy", "unknown"),
            }
        except Exception as e:
            return {"error": str(e), "response": "", "latency_ms": int((time.time() - start) * 1000)}

    def cleanup(self, doc_ids: list):
        """Delete uploaded benchmark docs."""
        for doc_id in doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            except Exception:
                pass
        log.info(f"  Leepi: Cleaned up {len(doc_ids)} docs")


# ---------------------------------------------------------------------------
# LLM Judge (configurable: OpenAI GPT-4o or Groq llama-3.3-70b)
# ---------------------------------------------------------------------------
def judge_responses(query: str, responses: dict, domain_label: str = "document",
                    judge_backend: str = "openai") -> dict:
    """Judge all platform responses using the selected LLM backend."""
    platform_names = list(responses.keys())
    n = len(platform_names)

    platform_texts = []
    for platform, result in responses.items():
        text = result.get("response", "(no response)")[:3000]
        platform_texts.append(f"### {platform}\n{text}")

    # Build score JSON template dynamically from active platforms
    score_template = ",\n    ".join(
        f'"{p}": {{"completeness": X, "accuracy": X, "grounding": X, "clarity": X, "specificity": X, "total": X}}'
        for p in platform_names
    )

    prompt = f"""You are an expert evaluator comparing answers from {n} different AI systems to a {domain_label} question.
IMPORTANT: Be completely objective. Score each response strictly on its merits. Do NOT favor any platform.

QUESTION: {query}

RESPONSES:
{chr(10).join(platform_texts)}

Score each response on these criteria (1-10 each, use the FULL range):
1. **Completeness** — Does it answer all parts of the question with specific details?
2. **Accuracy** — Are the specific numbers, names, and facts correct?
3. **Grounding** — Does it stick to document content (no hallucination from training data)?
4. **Clarity** — Is the answer well-organized and easy to understand?
5. **Specificity** — Does it cite specific values, dates, amounts from the documents?

SCORING RULES:
- A response that says "I don't have access to the documents" gets 1/10 on all criteria
- A response with wrong numbers gets max 3/10 on Accuracy
- Total = sum of all 5 scores (max 50 per platform)

Output EXACTLY this JSON format (no other text):
{{
  "scores": {{
    {score_template}
  }},
  "winner": "platform_name",
  "reasoning": "1-2 sentence explanation"
}}"""

    if judge_backend == "groq":
        messages = [{"role": "user", "content": prompt}]
        start = time.time()
        result = groq_chat(messages, temperature=0.1, max_tokens=1000)
        latency_ms = int((time.time() - start) * 1000)

        if result.get("error"):
            return {"error": f"Judge failed: {result['error']}"}

        text = result.get("response", "")
        model_label = "groq-llama-3.3-70b"
    else:
        # OpenAI GPT-4o
        try:
            import openai
            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        except (ImportError, Exception) as e:
            return {"error": f"OpenAI judge unavailable: {e}"}

        start = time.time()
        try:
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1000,
            )
            latency_ms = int((time.time() - start) * 1000)
            text = resp.choices[0].message.content
        except Exception as e:
            return {"error": f"Judge failed: {e}"}
        model_label = "gpt-4o"

    try:
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start >= 0 and json_end > json_start:
            parsed = json.loads(text[json_start:json_end])
            parsed["judge_model"] = model_label
            parsed["judge_latency_ms"] = latency_ms
            return parsed
    except Exception as e:
        return {"error": f"Judge JSON parse failed: {e}"}

    return {"error": "No JSON in judge response"}


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark(args):
    env = args.env
    base_url = BASE_URLS.get(env)
    if not base_url:
        log.error(f"Unknown env: {env}")
        sys.exit(1)

    env_path = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
    load_env_file(env_path)

    # Resolve which domains to run
    if args.domain == "all":
        domain_keys = list(DOMAINS.keys())
    else:
        domain_keys = [args.domain]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = datetime.now().strftime("%H%M%S")
    benchmark_docs_root = os.path.join(os.path.dirname(__file__), "benchmark_data")

    # Resolve active platforms and judge from flags
    PLATFORMS = args.active_platforms
    judge_name = "GPT-4o" if args.judge == "openai" else "Groq llama-3.3-70b"

    # Aggregate across all domains
    all_results = []
    grand_totals = {p: 0 for p in PLATFORMS}
    fact_totals = {p: {"matched": 0, "total": 0} for p in PLATFORMS}
    all_domain_labels = []
    all_docs_used = {}

    total_queries = sum(len(DOMAINS[dk]["queries"]) for dk in domain_keys)

    print(f"\n{SEP}")
    print(f"  COMPETITIVE RAG BENCHMARK — {', '.join(DOMAINS[dk]['label'] for dk in domain_keys)}")
    print(f"  Platforms: {' vs '.join(PLATFORMS)}")
    print(f"  Judge: {judge_name}")
    print(f"  Fact-check: automated | Env: {env}")
    print(f"  Domains: {len(domain_keys)} | Total queries: {total_queries}")
    print(f"{SEP}\n")

    # ── Authenticate Leepi once ──
    leepi = None
    if "Leepi" in PLATFORMS:
        print(f"\n{SEP}\n  LEEPI — Auth\n{SEP}")
        leepi = LeepiBenchmark(base_url)
        if not leepi.authenticate():
            log.error("Leepi authentication failed")
            sys.exit(1)

        # Clear semantic cache for fresh results
        if not getattr(args, "no_cache_clear", False):
            leepi.clear_semantic_cache()

    openai_bench = OpenAIBenchmark() if "OpenAI" in PLATFORMS else None
    claude_bench = ClaudeBenchmark() if "Claude" in PLATFORMS else None

    query_counter = 0

    for domain_key in domain_keys:
        domain = DOMAINS[domain_key]
        domain_label = domain["label"]
        doc_names = domain["docs"]
        queries = domain["queries"]
        system_prompt = domain["system_prompt"]
        all_domain_labels.append(domain_label)

        # Resolve doc directory
        if domain.get("private_docs"):
            doc_dir = os.path.join(benchmark_docs_root, domain["doc_subdir"])
        else:
            doc_dir = os.path.join(benchmark_docs_root, domain["doc_subdir"])

        # Check docs exist
        missing = [d for d in doc_names if not os.path.exists(os.path.join(doc_dir, d))]
        if missing:
            log.warning(f"  Missing docs for {domain_label}: {missing}")
            log.info(f"  Run: bash backend/scripts/benchmark_data/download_docs.sh")
            if len(missing) == len(doc_names):
                log.error(f"  ALL docs missing for {domain_label} — skipping domain")
                continue

        doc_paths = [os.path.join(doc_dir, name) for name in doc_names
                     if os.path.exists(os.path.join(doc_dir, name))]

        print(f"\n{'=' * 72}")
        print(f"  DOMAIN: {domain_label} ({len(doc_names)} docs, {len(queries)} queries)")
        print(f"{'=' * 72}")

        # ── Upload to Leepi ──
        leepi_doc_id_list = []
        if leepi:
            print(f"\n  → Leepi: Uploading {len(doc_names)} docs...")
            if args.skip_upload and args.leepi_doc_ids and domain_key == "tax":
                ids = args.leepi_doc_ids.split(",")
                leepi.doc_ids = {doc_names[i]: ids[i] for i in range(min(len(doc_names), len(ids)))}
            else:
                leepi.upload_docs(doc_dir, doc_names)
            leepi_doc_id_list = list(leepi.doc_ids.values())
            all_docs_used[domain_key] = dict(leepi.doc_ids)

        # ── Upload to OpenAI ──
        oai_file_ids = []
        if openai_bench:
            print(f"  → OpenAI: Uploading {len(doc_paths)} docs...")
            oai_file_ids = openai_bench.upload_files(doc_paths)

        # ── Load files for Claude ──
        if claude_bench:
            print(f"  → Claude: Loading {len(doc_paths)} docs...")
            claude_bench.pdf_data = {}  # reset per domain
            # Only load PDFs (Claude can't handle .htm)
            pdf_paths = [p for p in doc_paths if p.endswith(".pdf")]
            if pdf_paths:
                claude_bench.load_files(pdf_paths)
            htm_paths = [p for p in doc_paths if p.endswith(".htm")]
            if htm_paths:
                log.info(f"  Claude: Skipping {len(htm_paths)} .htm files (PDF-only API)")

        # ── Run queries ──
        for i, q in enumerate(queries):
            query_counter += 1
            query_text = q["query"]
            required_facts = q.get("required_facts", [])
            print(f"\n{THIN}")
            print(f"  [{domain_label}] Q{i+1}/{len(queries)} (overall {query_counter}/{total_queries})")
            print(f"  {query_text[:100]}...")
            print(f"{THIN}")

            responses = {}

            # ── Leepi ──
            if "Leepi" in PLATFORMS and leepi:
                print(f"  → Leepi...", end=" ", flush=True)
                target_ids = None
                if q["target_doc"] and q["target_doc"] in leepi.doc_ids:
                    target_ids = [leepi.doc_ids[q["target_doc"]]]
                else:
                    target_ids = leepi_doc_id_list

                leepi_result = leepi.query(query_text, doc_ids=target_ids, uid=uid)
                responses["Leepi"] = leepi_result
                if leepi_result.get("error"):
                    print(f"ERROR: {leepi_result['error'][:80]}")
                else:
                    print(f"{leepi_result['latency_ms']}ms (server: {leepi_result.get('server_ms', '?')}ms, "
                          f"chunks: {leepi_result.get('chunks_retrieved', '?')})")

            # ── OpenAI ──
            if "OpenAI" in PLATFORMS and openai_bench:
                print(f"  → OpenAI...", end=" ", flush=True)
                oai_result = openai_bench.query(oai_file_ids, query_text, system_prompt=system_prompt)
                responses["OpenAI"] = oai_result
                if oai_result.get("error"):
                    print(f"ERROR: {oai_result['error'][:80]}")
                else:
                    print(f"{oai_result['latency_ms']}ms (citations: {oai_result.get('citations', 0)})")

            # ── Claude ──
            if "Claude" in PLATFORMS and claude_bench:
                print(f"  → Claude...", end=" ", flush=True)
                if claude_bench.pdf_data:
                    if q["target_doc"] and q["target_doc"] in claude_bench.pdf_data:
                        claude_docs = [q["target_doc"]]
                    else:
                        claude_docs = list(claude_bench.pdf_data.keys())
                    claude_result = claude_bench.query(query_text, doc_names=claude_docs, system_prompt=system_prompt)
                else:
                    claude_result = {"error": "No PDF docs loaded for Claude", "response": "", "latency_ms": 0}
                responses["Claude"] = claude_result
                if claude_result.get("error"):
                    print(f"ERROR: {claude_result['error'][:80]}")
                else:
                    print(f"{claude_result['latency_ms']}ms")

            # ── Groq (no file upload — general knowledge only) ──
            if "Groq" in PLATFORMS:
                print(f"  → Groq...", end=" ", flush=True)
                groq_sys = system_prompt.replace("based on the provided", "based on your training knowledge about")
                groq_messages = [
                    {"role": "system", "content": groq_sys + " If you don't have specific document data, say so clearly."},
                    {"role": "user", "content": query_text},
                ]
                groq_result = groq_chat(groq_messages)
                responses["Groq"] = groq_result
                if groq_result.get("error"):
                    print(f"ERROR: {groq_result['error']}")
                else:
                    print(f"{groq_result['latency_ms']}ms")

            # ── Automated Fact-Check ──
            print(f"\n  ── FACT CHECK ({len(required_facts)} required facts) ──")
            fact_results = {}
            for platform in PLATFORMS:
                resp_text = responses[platform].get("response", "")
                fc = fact_check(resp_text, required_facts)
                fact_results[platform] = fc
                fact_totals[platform]["matched"] += fc["matched"]
                fact_totals[platform]["total"] += fc["total"]

                if required_facts:
                    hits = "".join(["✓" if d["found"] else "✗" for d in fc["details"]])
                    print(f"  {platform:<12} {fc['matched']}/{fc['total']} facts  [{hits}]  recall={fc['recall']:.0%}")

            # ── Show responses side-by-side ──
            print(f"\n  {'─' * 68}")
            for platform in PLATFORMS:
                result = responses[platform]
                resp_text = result.get("response", "(error)")
                display = resp_text[:500] + "..." if len(resp_text) > 500 else resp_text
                print(f"\n  ┌─ {platform} ({result.get('latency_ms', '?')}ms)")
                for line in display.split("\n"):
                    print(f"  │ {line}")
                print(f"  └─")

            # ── LLM Judge ──
            judgment = {}
            if not args.no_judge:
                print(f"\n  → {judge_name} Judge scoring...", end=" ", flush=True)
                judgment = judge_responses(query_text, responses, domain_label=domain_label,
                                           judge_backend=args.judge)
                if "error" in judgment:
                    print(f"ERROR: {judgment['error'][:80]}")
                else:
                    scores = judgment.get("scores", {})
                    winner = judgment.get("winner", "?")
                    reasoning = judgment.get("reasoning", "")

                    print(f"Winner: {winner}")
                    print(f"\n  {'Platform':<12} {'Comp':>5} {'Acc':>5} {'Grnd':>5} {'Clr':>5} {'Spec':>5} {'TOTAL':>7}")
                    print(f"  {'─' * 50}")
                    for platform in PLATFORMS:
                        s = scores.get(platform, {})
                        if isinstance(s, dict):
                            total = s.get("total", sum(v for v in s.values() if isinstance(v, (int, float))))
                            grand_totals[platform] += total
                            print(f"  {platform:<12} {s.get('completeness','?'):>5} {s.get('accuracy','?'):>5} "
                                  f"{s.get('grounding','?'):>5} {s.get('clarity','?'):>5} {s.get('specificity','?'):>5} "
                                  f"{total:>7}")
                    print(f"\n  Reasoning: {reasoning}")

                    judgment["query_id"] = q["id"]

            all_results.append({
                "domain": domain_key,
                "domain_label": domain_label,
                "query_id": q["id"],
                "query": query_text,
                "responses": {p: {k: v for k, v in r.items() if k != "response"} for p, r in responses.items()},
                "full_responses": {p: r.get("response", "") for p, r in responses.items()},
                "fact_check": fact_results,
                "judgment": judgment if not args.no_judge else None,
            })

        # ── Cleanup domain docs ──
        if not args.keep_docs:
            print(f"\n  Cleaning up {domain_label} docs...")
            if openai_bench and oai_file_ids:
                openai_bench.cleanup(oai_file_ids)
            if leepi and not args.skip_upload and leepi_doc_id_list:
                leepi.cleanup(leepi_doc_id_list)

    # ── Final Summary ──
    print(f"\n\n{SEP}")
    print(f"  FINAL RESULTS — {total_queries} queries × {len(PLATFORMS)} platforms × {len(domain_keys)} domains")
    print(f"  Judge: {judge_name}")
    print(f"{SEP}")

    # LLM Judge scores
    if not args.no_judge:
        print(f"\n  LLM JUDGE SCORES ({judge_name}, scale 1-10 × 5 criteria = 50 max/query)")
        print(f"  {'Platform':<12} {'Total':>8} {'Avg/Q':>8} {'Wins':>6}")
        print(f"  {'─' * 40}")

        # Count wins
        wins = {p: 0 for p in PLATFORMS}
        for r in all_results:
            j = r.get("judgment", {})
            w = j.get("winner", "")
            for p in PLATFORMS:
                if p.lower() in w.lower():
                    wins[p] += 1

        max_total = max(grand_totals.values()) if grand_totals else 0
        for platform in PLATFORMS:
            total = grand_totals.get(platform, 0)
            avg = total / total_queries if total_queries else 0
            marker = " ← WINNER" if total == max_total and total > 0 else ""
            print(f"  {platform:<12} {total:>8.0f} {avg:>8.1f} {wins[platform]:>6}{marker}")

    # Per-domain breakdown
    if len(domain_keys) > 1:
        print(f"\n  PER-DOMAIN BREAKDOWN")
        header = f"  {'Domain':<20}" + "".join(f" {p:>8}" for p in PLATFORMS)
        print(header)
        print(f"  {'─' * (20 + 9 * len(PLATFORMS))}")
        for dk in domain_keys:
            domain_results = [r for r in all_results if r["domain"] == dk]
            domain_scores = {p: 0 for p in PLATFORMS}
            for r in domain_results:
                j = r.get("judgment", {})
                scores = j.get("scores", {})
                for p in PLATFORMS:
                    s = scores.get(p, {})
                    if isinstance(s, dict):
                        domain_scores[p] += s.get("total", 0)
            row = f"  {DOMAINS[dk]['label']:<20}" + "".join(f" {domain_scores[p]:>8.0f}" for p in PLATFORMS)
            print(row)

    # Fact-check scores
    print(f"\n  AUTOMATED FACT-CHECK (binary match against known document values)")
    print(f"  {'Platform':<12} {'Matched':>8} {'Total':>8} {'Recall':>8}")
    print(f"  {'─' * 40}")
    for platform in PLATFORMS:
        m = fact_totals[platform]["matched"]
        t = fact_totals[platform]["total"]
        recall = m / t if t > 0 else 0
        marker = " ← BEST" if m == max(ft["matched"] for ft in fact_totals.values()) and m > 0 else ""
        print(f"  {platform:<12} {m:>8} {t:>8} {recall:>7.0%}{marker}")

    # ── Save results ──
    domains_label = "_".join(domain_keys)
    report = {
        "metadata": {
            "timestamp": timestamp,
            "env": env,
            "domains": domain_keys,
            "domain_labels": all_domain_labels,
            "total_queries": total_queries,
            "platforms": PLATFORMS,
            "judge": judge_name,
            "docs": all_docs_used,
        },
        "results": all_results,
        "grand_totals": grand_totals,
        "fact_totals": {p: {**ft, "recall": ft["matched"] / ft["total"] if ft["total"] > 0 else 0}
                        for p, ft in fact_totals.items()},
    }

    results_dir = Path(__file__).parent / "benchmark_data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / f"competitive_benchmark_{domains_label}_{env}_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved: {json_path}")

    # ── Generate HTML report ──
    html_path = results_dir / f"competitive_benchmark_{domains_label}_{env}_{timestamp}.html"
    _generate_html_report(report, str(html_path))
    print(f"  HTML report: {html_path}")

    # Auto-update RAG_BENCHMARK.md
    md_path = Path(__file__).parent.parent.parent / "RAG_BENCHMARK.md"
    _update_benchmark_md(report, md_path)

    print(f"\n{SEP}\n  BENCHMARK COMPLETE\n{SEP}")


def _update_benchmark_md(report: dict, md_path: Path) -> None:
    """Auto-append competitive benchmark results to RAG_BENCHMARK.md."""
    import re as re_mod

    gt = report.get("grand_totals", {})
    ft = report.get("fact_totals", {})
    meta = report["metadata"]
    ts = meta["timestamp"]
    env = meta["env"]
    platforms = meta.get("platforms", ALL_PLATFORMS)
    domains = meta.get("domain_labels", [])
    domains_str = ", ".join(domains)
    n_queries = meta.get("total_queries", 0)

    if not md_path.exists():
        log.warning(f"RAG_BENCHMARK.md not found at {md_path}")
        return

    # Build leaderboard sorted by judge score desc
    rows: list[tuple[str, float, float, float]] = []
    for p in platforms:
        score = gt.get(p, 0)
        avg = score / n_queries if n_queries else 0
        f_info = ft.get(p, {"matched": 0, "total": 0})
        recall = f_info["matched"] / f_info["total"] if f_info["total"] > 0 else 0
        rows.append((p, score, avg, recall))
    rows.sort(key=lambda x: x[1], reverse=True)

    lines = [
        f"\n### Competitive: {domains_str} — {ts} ({env})\n",
        f"| Rank | Platform | Judge Total | Avg/Q | Fact Recall |",
        f"|------|----------|-------------|-------|-------------|",
    ]
    for i, (p, score, avg, recall) in enumerate(rows):
        bold = "**" if i == 0 else ""
        lines.append(
            f"| {i+1} | {bold}{p}{bold} "
            f"| {bold}{score:.0f}{bold} "
            f"| {avg:.1f} "
            f"| {recall:.0%} |"
        )
    judge_label = meta.get("judge", "GPT-4o")
    lines.append(f"\n> {n_queries} queries, judge: {judge_label}")
    lines.append("")
    block = "\n".join(lines)

    content = md_path.read_text()

    # Update "Last Updated" line
    today = datetime.now().strftime("%B %d, %Y")
    content = re_mod.sub(
        r"\*\*Last Updated\*\*:.*",
        f"**Last Updated**: {today} (competitive: {domains_str})",
        content, count=1,
    )

    # Append under "## Latest Results" or before "## A/B Testing"
    results_marker = "## Latest Results"
    ab_marker = "## A/B Testing"
    if results_marker in content:
        idx = content.index(results_marker) + len(results_marker)
        nl = content.index("\n", idx)
        content = content[:nl + 1] + block + content[nl + 1:]
    elif ab_marker in content:
        idx = content.index(ab_marker)
        content = content[:idx] + block + "\n" + content[idx:]
    else:
        content += "\n" + block

    md_path.write_text(content)
    log.info(f"  Updated {md_path.name} with competitive results")


def _generate_html_report(report: dict, path: str):
    """Investor-grade competitive benchmark report — platform comparison."""
    import html as html_mod
    ts = report['metadata']['timestamp']
    domain_labels = report['metadata'].get('domain_labels', ['Tax / Finance'])
    domains_str = ", ".join(domain_labels)
    judge = report['metadata'].get('judge', 'GPT-4o')
    n_queries = report["metadata"]["total_queries"]
    PLATFORMS = report['metadata'].get('platforms', ALL_PLATFORMS)
    totals = report.get("grand_totals", {})
    fact_totals = report.get("fact_totals", {})
    max_score = max(totals.values()) if totals else 0
    winner_platform = max(totals, key=totals.get) if totals else "?"

    # Platform colors
    P_COLORS = {"Leepi": "#3b82f6", "OpenAI": "#10b981", "Claude": "#8b5cf6", "Groq": "#f59e0b"}

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Leepi.ai — Competitive RAG Benchmark — {ts}</title>
<style>
:root {{
  --bg: #fafbfc; --card: #ffffff; --border: #e5e7eb;
  --text: #111827; --muted: #6b7280; --accent: #3b82f6;
  --success: #059669; --danger: #dc2626; --warn: #d97706;
  --dark: #0f172a; --darker: #1e293b;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: var(--bg); color: var(--text);
  max-width: 1400px; margin: 0 auto; padding: 0 24px 40px;
  line-height: 1.5; font-size: 14px; }}
.report-header {{
  background: linear-gradient(135deg, var(--dark) 0%, var(--darker) 100%);
  color: white; padding: 32px 40px; margin: 0 -24px 32px;
  border-radius: 0 0 16px 16px; }}
.report-header h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 4px; }}
.report-header .subtitle {{ color: #94a3b8; font-size: 14px; }}
.report-header .brand {{ color: var(--accent); font-weight: 700; font-size: 13px;
  text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }}
.section {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 24px 28px; margin-bottom: 24px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
.section h2 {{ font-size: 18px; margin-bottom: 16px; padding-bottom: 8px;
  border-bottom: 2px solid var(--border); }}
.platform-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 16px 0; }}
.platform-card {{ background: var(--card); border: 2px solid var(--border); border-radius: 12px;
  padding: 20px; text-align: center; position: relative; }}
.platform-card.winner {{ border-color: var(--success); background: #f0fdf4; }}
.platform-card .p-name {{ font-size: 18px; font-weight: 700; }}
.platform-card .p-score {{ font-size: 40px; font-weight: 800; margin: 8px 0; }}
.platform-card .p-avg {{ color: var(--muted); font-size: 13px; }}
.platform-card .p-facts {{ color: var(--success); font-size: 14px; font-weight: 600; margin-top: 8px; }}
.winner-badge {{ position: absolute; top: -10px; right: -10px; background: var(--success);
  color: white; padding: 4px 10px; border-radius: 12px; font-size: 11px; font-weight: 700; }}
table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }}
th {{ background: var(--dark); color: white; padding: 10px 14px; text-align: center;
  font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
td {{ padding: 10px 14px; text-align: center; border-bottom: 1px solid var(--border); }}
tr:hover {{ background: #f9fafb; }}
.winner-cell {{ background: #ecfdf5; font-weight: 700; }}
.query-box {{ background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; padding: 16px 20px; margin: 10px 0; }}
.query-text {{ font-weight: 600; color: var(--text); margin-bottom: 8px; }}
.domain-tag {{ display: inline-block; background: var(--dark); color: white;
  padding: 2px 8px; border-radius: 4px; font-size: 11px; margin-right: 8px; }}
.fact-check {{ margin: 10px 0; padding: 12px; background: #f8fafc; border-radius: 8px;
  font-size: 12px; border: 1px solid var(--border); }}
.fact-hit {{ color: var(--success); font-weight: 600; }}
.fact-miss {{ color: var(--danger); font-weight: 600; }}
details {{ margin: 6px 0; }}
summary {{ cursor: pointer; font-weight: 600; color: var(--accent); font-size: 13px; }}
.responses {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin: 10px 0; }}
.response {{ background: #f8f9fa; border-radius: 8px; padding: 12px; font-size: 12px; }}
.response h4 {{ margin: 0 0 8px; font-size: 13px; }}
.response .meta {{ color: var(--muted); font-size: 11px; margin-top: 8px; }}
.response pre {{ white-space: pre-wrap; word-break: break-word; max-height: 250px;
  overflow-y: auto; font-size: 12px; line-height: 1.5; font-family: inherit; }}
.methodology {{ background: #f1f5f9; border-radius: 8px; padding: 16px 20px;
  font-size: 12px; color: var(--muted); margin-top: 16px; }}
.methodology h4 {{ color: var(--text); margin-bottom: 6px; }}
.report-footer {{ text-align: center; padding: 24px; color: var(--muted); font-size: 12px;
  border-top: 1px solid var(--border); margin-top: 32px; }}
@media print {{ body {{ max-width: 100%; }} .report-header {{ background: var(--dark); }} }}
</style></head><body>
"""

    # ── Header ──
    html += f"""
<div class="report-header">
  <div class="brand">Leepi.ai Competitive Benchmark</div>
  <h1>RAG Platform Comparison — {domains_str}</h1>
  <div class="subtitle">{' vs '.join(report['metadata']['platforms'])} &mdash;
    {n_queries} queries &mdash; Judge: {judge} &mdash; {ts}</div>
</div>
"""

    # ── Platform Score Cards ──
    html += f'<div class="section"><h2>Overall Scores ({n_queries} queries)</h2>'
    html += '<div class="platform-grid">'
    for platform in PLATFORMS:
        score = totals.get(platform, 0)
        is_winner = score == max_score and score > 0
        ft = fact_totals.get(platform, {})
        fact_recall = ft.get("recall", 0)
        fact_matched = ft.get("matched", 0)
        fact_total = ft.get("total", 0)
        color = P_COLORS.get(platform, "#6b7280")
        cls = " winner" if is_winner else ""
        html += f'<div class="platform-card{cls}">'
        if is_winner:
            html += '<div class="winner-badge">WINNER</div>'
        html += f'<div class="p-name" style="color:{color}">{platform}</div>'
        html += f'<div class="p-score" style="color:{color}">{score:.0f}</div>'
        html += f'<div class="p-avg">Avg: {score/max(n_queries,1):.1f} / 50 per query</div>'
        html += f'<div class="p-facts">Facts: {fact_matched}/{fact_total} ({fact_recall:.0%})</div>'
        html += '</div>'
    html += '</div>'

    html += """<div class="methodology">
      <h4>Scoring</h4>
      <p><strong>Judge</strong>: LLM judge scores each platform independently — 5 criteria (1-10), max 50/query.
      <strong>Fact-check</strong>: Binary string match against known document values (no LLM).
      <strong>Note</strong>: Groq (if included) has NO document access — answers from training knowledge only.</p>
    </div></div>"""

    # ── Per-Query Details ──
    html += '<div class="section"><h2>Per-Query Results</h2>'
    for result in report.get("results", []):
        domain_tag = result.get("domain_label", "")
        html += f'<div class="query-box">'
        html += f'<span class="domain-tag">{html_mod.escape(domain_tag)}</span>'
        html += f'<span class="query-text">{html_mod.escape(result["query"])}</span>'

        html += '<details><summary>Show scores &amp; responses</summary>'

        # Fact check
        fc = result.get("fact_check", {})
        if any(f.get("total", 0) > 0 for f in fc.values()):
            html += '<div class="fact-check"><strong>Fact Check:</strong>'
            for platform in PLATFORMS:
                pfc = fc.get(platform, {})
                if pfc.get("total", 0) > 0:
                    hits = " ".join([
                        f'<span class="{"fact-hit" if d["found"] else "fact-miss"}">'
                        f'{"&#10003;" if d["found"] else "&#10007;"} {html_mod.escape(str(d["fact"]))}</span>'
                        for d in pfc.get("details", [])
                    ])
                    html += f'<br><strong>{platform}</strong>: {pfc["matched"]}/{pfc["total"]} &mdash; {hits}'
            html += '</div>'

        # Judgment scores table
        judgment = result.get("judgment", {})
        if judgment and "scores" in judgment:
            w_name = judgment.get("winner", "?")
            html += f'<p style="margin:8px 0;font-size:13px"><strong>Winner: {html_mod.escape(w_name)}</strong></p>'
            html += '<table><tr><th>Platform</th><th>Completeness</th><th>Accuracy</th>'
            html += '<th>Grounding</th><th>Clarity</th><th>Specificity</th><th>Total</th></tr>'
            scores = judgment["scores"]
            for platform in PLATFORMS:
                s = scores.get(platform, {})
                if isinstance(s, dict):
                    total = s.get("total", 0)
                    is_w = platform.lower() in w_name.lower()
                    cls = ' class="winner-cell"' if is_w else ''
                    html += (f'<tr{cls}><td style="font-weight:600">{platform}</td>'
                             f'<td>{s.get("completeness","?")}</td>'
                             f'<td>{s.get("accuracy","?")}</td>'
                             f'<td>{s.get("grounding","?")}</td>'
                             f'<td>{s.get("clarity","?")}</td>'
                             f'<td>{s.get("specificity","?")}</td>'
                             f'<td><strong>{total}</strong></td></tr>')
            html += '</table>'

        # Full responses
        html += '<div class="responses">'
        for platform in PLATFORMS:
            resp = result.get("full_responses", {}).get(platform, "(no response)")
            meta = result.get("responses", {}).get(platform, {})
            latency = meta.get("latency_ms", "?")
            color = P_COLORS.get(platform, "#6b7280")
            safe_resp = html_mod.escape(resp[:2000])
            html += f'<div class="response" style="border-left:3px solid {color}">'
            html += f'<h4 style="color:{color}">{platform} ({latency}ms)</h4>'
            html += f'<pre>{safe_resp}</pre>'
            if meta.get("chunks_retrieved"):
                html += f'<div class="meta">Chunks: {meta["chunks_retrieved"]} retrieved, {meta.get("chunks_used", "?")} used</div>'
            html += '</div>'
        html += '</div></details></div>'

    html += '</div>'

    # ── Footer ──
    html += f"""<div class="report-footer">
      Generated by Leepi.ai Benchmark Suite &mdash; {ts}<br>
      Environment: {report['metadata']['env']} | Domains: {domains_str} | Judge: {judge}
    </div>"""

    html += '</body></html>'

    with open(path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Competitive RAG Benchmark")
    parser.add_argument("--env", default="prod", choices=["prod", "local", "docker"])
    parser.add_argument("--domain", default="all",
                        choices=["tax", "research", "medical", "legal", "all"],
                        help="Domain to benchmark (default: all)")
    parser.add_argument("--platforms", type=str, default="Leepi,OpenAI,Claude,Groq",
                        help="Comma-separated competitor platforms (default: Leepi,OpenAI,Claude,Groq)")
    parser.add_argument("--judge", type=str, default="openai",
                        choices=["openai", "groq"],
                        help="Which LLM to use as judge: openai (GPT-4o) or groq (llama-3.3-70b). "
                             "Default: openai")
    parser.add_argument("--skip-upload", action="store_true", help="Skip Leepi upload, use existing docs")
    parser.add_argument("--leepi-doc-ids", type=str, help="Comma-separated Leepi doc IDs (with --skip-upload)")
    parser.add_argument("--keep-docs", action="store_true", help="Don't delete docs after benchmark")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM judge scoring")
    parser.add_argument("--no-cache-clear", action="store_true",
                        help="Skip semantic cache clearing before run")
    args = parser.parse_args()

    # Resolve platforms from flag
    args.active_platforms = [p.strip() for p in args.platforms.split(",") if p.strip() in ALL_PLATFORMS]
    if not args.active_platforms:
        log.error(f"No valid platforms. Choose from: {ALL_PLATFORMS}")
        sys.exit(1)

    # Warn if judge is also a competitor
    judge_platform = "OpenAI" if args.judge == "openai" else "Groq"
    if judge_platform in args.active_platforms:
        log.warning(f"  NOTE: {judge_platform} is both judge AND competitor — results may be biased. "
                    f"Consider removing it from --platforms or switching --judge.")

    run_benchmark(args)
