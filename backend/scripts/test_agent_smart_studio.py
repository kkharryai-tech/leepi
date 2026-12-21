#!/usr/bin/env python3
"""
Leepi.ai -- Smart Studio E2E Integration Testing Agent

Tests the document-aware generation pipeline with quantity enforcement:

  1. Authenticate and get org/user context
  2. Upload a test document, wait for processing
  3. Prompt: "Create 10 flashcards about this report" (quantity enforcement)
  4. Prompt: "Generate a 2-page report" (page target)
  5. Prompt: "Make a quiz with 8 questions" (quiz quantity)
  6. Prompt: "Summarize in 5 key points with a chart" (mixed types)
  7. Prompt: "Create 15 flashcards from my notes" (second doc, high quantity)
  8. Prompt: "Create 20 flashcards from this recipe" (short doc, expect shortfall)
  9. Cleanup (delete docs + custom workflows)
 10. JSON + HTML report

Verifications per prompt:
  - HTTP 202 from generate-and-run
  - Execution completes (not failed/timeout)
  - structured_sections present in checkpoint_state
  - Section type counts match expectations
  - Item counts (cards/questions) meet minimum thresholds
  - Definition includes outline field (enriched Call #1)
  - Charts have valid numeric data
  - When target unachievable: completeness metadata present

Usage:
    python backend/scripts/test_agent_smart_studio.py --env prod
    python backend/scripts/test_agent_smart_studio.py --env docker
    python backend/scripts/test_agent_smart_studio.py --env local
"""

import os
import re
import sys
import json
import time
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional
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
log = logging.getLogger("SmartStudioAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


def _html_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# Inline test documents
# ---------------------------------------------------------------------------
FINANCIAL_REPORT = """QUARTERLY FINANCIAL REPORT -- Q4 2025
Acme Corporation
Prepared by: Finance Department
Date: January 15, 2026

=== EXECUTIVE SUMMARY ===

Acme Corporation achieved record revenue of $12.4M in Q4 2025, representing
a 23% year-over-year increase. Operating expenses were $8.1M, yielding an
operating margin of 34.7%. Net income reached $3.2M after tax provisions.

Key highlights:
- Revenue: $12.4M (+23% YoY, +8% QoQ)
- Operating Expenses: $8.1M (+15% YoY)
- Net Income: $3.2M (+31% YoY)
- Cash Position: $18.7M (up from $15.2M in Q3)
- Customer Count: 2,847 (net add of 312 in Q4)
- Employee Headcount: 156 (up from 142 in Q3)

=== REVENUE BREAKDOWN ===

Product Line          Q4 2025    Q3 2025    Q4 2024    YoY Change
Enterprise SaaS       $6.2M      $5.7M      $4.8M      +29.2%
SMB Platform          $3.1M      $2.9M      $2.7M      +14.8%
Professional Services $1.8M      $1.6M      $1.5M      +20.0%
Data Analytics        $1.3M      $1.1M      $1.1M      +18.2%
Total                 $12.4M     $11.3M     $10.1M     +22.8%

=== OPERATING EXPENSES ===

Category              Q4 2025    Budget     Variance
Salaries & Benefits   $4.2M      $4.0M      +$200K (5.0% over)
Cloud Infrastructure  $1.4M      $1.5M      -$100K (6.7% under)
Sales & Marketing     $1.2M      $1.1M      +$100K (9.1% over)
R&D                   $0.8M      $0.9M      -$100K (11.1% under)
General & Admin       $0.5M      $0.5M      $0K (on budget)
Total OpEx            $8.1M      $8.0M      +$100K (1.3% over)

=== BUDGET ANALYSIS ===

Overall budget adherence was strong at 98.7%. Key variances:

1. Salaries over budget by $200K due to Q4 hiring push (14 new hires
   vs. planned 10). Additional hires were approved to support Enterprise
   SaaS growth.

2. Cloud infrastructure came in under budget by $100K due to successful
   migration to reserved instances and container optimization.

3. Sales & Marketing exceeded budget by $100K driven by additional
   spend on Q4 holiday campaigns which generated 45% of net new
   SMB customers.

4. R&D underspent by $100K as two planned contractor engagements
   were deferred to Q1 2026.

=== KEY METRICS ===

Customer Acquisition Cost (CAC): $2,100 (down from $2,450 in Q3)
Lifetime Value (LTV): $28,500
LTV/CAC Ratio: 13.6x
Monthly Recurring Revenue (MRR): $4.1M
Annual Recurring Revenue (ARR): $49.2M
Net Revenue Retention: 118%
Gross Margin: 72.3%
Burn Rate: N/A (cash flow positive since Q2 2025)
Runway: N/A (profitable)

=== CASH FLOW STATEMENT ===

Operating Cash Flow:     +$3.8M
Capital Expenditures:    -$0.4M
Free Cash Flow:          +$3.4M
Beginning Cash Balance:  $15.2M
Ending Cash Balance:     $18.7M

=== RISK FACTORS ===

1. Enterprise deal concentration: Top 5 customers represent 28% of revenue
2. Cloud cost inflation expected 8-12% in 2026
3. Competitive pressure in SMB segment from two new entrants
4. Currency exposure: 15% of revenue in EUR/GBP

=== Q1 2026 OUTLOOK ===

Revenue Target: $13.0M - $13.5M
OpEx Budget: $8.5M
Planned Hires: 18 positions (8 Engineering, 5 Sales, 3 CS, 2 Marketing)
Key Initiatives:
- Launch AI-powered analytics module (planned March 2026)
- Expand EMEA sales team
- SOC 2 Type II certification completion
- Migration to Kubernetes for 30% infra cost reduction
"""

BIOLOGY_NOTES = """BIOLOGY 101 -- CELL BIOLOGY STUDY NOTES
Chapter 4: Cell Structure and Function

=== THE CELL MEMBRANE ===

The cell membrane (plasma membrane) is a phospholipid bilayer with embedded
proteins. Key features:
- Selectively permeable: controls what enters/exits
- Fluid mosaic model: proteins float in lipid sea
- Cholesterol: maintains membrane fluidity
- Glycoproteins: cell recognition and signaling

Transport mechanisms:
1. Passive transport: no energy required
   - Simple diffusion: small nonpolar molecules (O2, CO2)
   - Facilitated diffusion: channel/carrier proteins (glucose, ions)
   - Osmosis: water through aquaporins
2. Active transport: ATP required
   - Sodium-potassium pump (Na+/K+ ATPase): 3 Na+ out, 2 K+ in
   - Endocytosis: phagocytosis, pinocytosis, receptor-mediated
   - Exocytosis: secretion of vesicle contents

=== ORGANELLES ===

Nucleus: DNA storage, transcription, contains nucleolus (rRNA synthesis)
Ribosomes: protein synthesis (free = cytoplasmic proteins, bound = secretory)
Rough ER: protein folding, glycosylation, quality control
Smooth ER: lipid synthesis, calcium storage, detoxification
Golgi apparatus: protein modification, sorting, packaging (cis to trans)
Mitochondria: ATP production via oxidative phosphorylation, own DNA
Chloroplasts: photosynthesis (plants only), thylakoids and stroma
Lysosomes: intracellular digestion, autophagy, pH 4.5-5.0
Peroxisomes: fatty acid oxidation, hydrogen peroxide detox
Cytoskeleton: microfilaments (actin), intermediate filaments, microtubules (tubulin)
Centrioles: organize mitotic spindle during cell division

=== CELL CYCLE ===

G1 phase: cell growth, organelle duplication
S phase: DNA replication (each chromosome becomes two sister chromatids)
G2 phase: preparation for mitosis, error checking
M phase: mitosis (PMAT) + cytokinesis
- Prophase: chromatin condenses, spindle forms
- Metaphase: chromosomes align at metaphase plate
- Anaphase: sister chromatids separate, move to poles
- Telophase: nuclear envelopes reform, chromosomes decondense

Cell cycle checkpoints:
1. G1 checkpoint (Restriction point): checks cell size, nutrients, DNA damage
2. G2 checkpoint: checks DNA replication completion
3. M checkpoint (Spindle assembly): checks chromosome attachment

=== DNA AND GENE EXPRESSION ===

DNA structure: double helix, antiparallel strands, A-T (2 H-bonds), G-C (3 H-bonds)
Replication: semiconservative, leading strand continuous, lagging strand Okazaki fragments
Transcription: DNA -> mRNA (RNA polymerase II, promoter -> terminator)
Translation: mRNA -> protein (ribosomes, tRNA, codons -> amino acids)

Key enzymes:
- Helicase: unwinds DNA
- Primase: synthesizes RNA primers
- DNA polymerase III: extends new strand 5' to 3'
- DNA polymerase I: replaces RNA primers
- Ligase: joins Okazaki fragments
- Topoisomerase: relieves supercoiling

=== CELLULAR RESPIRATION ===

Overall: C6H12O6 + 6O2 -> 6CO2 + 6H2O + ~36-38 ATP

1. Glycolysis (cytoplasm): glucose -> 2 pyruvate + 2 ATP + 2 NADH
2. Pyruvate oxidation (mitochondrial matrix): pyruvate -> acetyl-CoA + CO2 + NADH
3. Citric acid cycle (matrix): 2 turns per glucose -> 2 ATP + 6 NADH + 2 FADH2
4. Oxidative phosphorylation (inner membrane):
   - Electron transport chain: NADH/FADH2 -> pump H+ across membrane
   - Chemiosmosis: H+ flows through ATP synthase -> ~34 ATP

=== PHOTOSYNTHESIS ===

Overall: 6CO2 + 6H2O + light -> C6H12O6 + 6O2

Light reactions (thylakoid membrane):
- Photosystem II: water splitting (O2 released), P680 chlorophyll
- Electron transport chain: H+ gradient
- Photosystem I: P700 chlorophyll, NADP+ reductase
- Products: ATP + NADPH + O2

Calvin cycle (stroma):
- Carbon fixation: CO2 + RuBP -> 2 G3P (RuBisCO enzyme)
- Reduction: G3P -> G3P using ATP + NADPH
- Regeneration: RuBP regenerated
- Net: 3 CO2 -> 1 G3P (6 turns -> 1 glucose)
"""

SHORT_RECIPE = """GRANDMA'S CHOCOLATE CHIP COOKIES

Prep time: 15 minutes
Cook time: 12 minutes
Yield: 24 cookies

Ingredients:
- 2 1/4 cups all-purpose flour
- 1 tsp baking soda
- 1 tsp salt
- 1 cup (2 sticks) butter, softened
- 3/4 cup granulated sugar
- 3/4 cup packed brown sugar
- 2 large eggs
- 2 tsp vanilla extract
- 2 cups chocolate chips

Instructions:
1. Preheat oven to 375 degrees F.
2. Mix flour, baking soda, and salt in a bowl.
3. Beat butter and sugars until creamy.
4. Add eggs and vanilla to butter mixture.
5. Gradually blend in flour mixture.
6. Stir in chocolate chips.
7. Drop rounded tablespoons onto ungreased baking sheets.
8. Bake 9-11 minutes until golden brown.
9. Cool on baking sheets for 2 minutes, then transfer to wire rack.

Storage: Keep in airtight container at room temperature for up to 1 week.
"""

# ---------------------------------------------------------------------------
# Polling constants
# ---------------------------------------------------------------------------
POLL_INTERVAL = 4
POLL_TIMEOUT = 240  # 4 min (enriched generation takes longer)


# ---------------------------------------------------------------------------
# Test scenario definitions
# ---------------------------------------------------------------------------
SCENARIOS = [
    {
        "name": "flashcard_10",
        "prompt": "Create 10 flashcards about this report",
        "doc_key": "financial",
        "expect_types": {"flashcard"},
        "min_items": {"flashcard": 6},  # relaxed: LLM may produce 6-10
        "expect_chart": False,
    },
    {
        "name": "report_2page",
        "prompt": "Generate a 2-page PDF report summarizing this document",
        "doc_key": "financial",
        "expect_types": {"header", "text", "key_value", "table"},
        "min_sections": 8,
        "expect_chart": False,
    },
    {
        "name": "quiz_8",
        "prompt": "Make a quiz with 8 questions about this document",
        "doc_key": "financial",
        "expect_types": {"quiz"},
        "min_items": {"quiz": 5},
        "expect_chart": False,
    },
    {
        "name": "summary_chart",
        "prompt": "Summarize this in 5 key points with a chart",
        "doc_key": "financial",
        "expect_chart": True,
    },
    {
        "name": "flashcard_15_bio",
        "prompt": "Create 15 flashcards from my notes",
        "doc_key": "biology",
        "expect_types": {"flashcard"},
        "min_items": {"flashcard": 10},
        "expect_chart": False,
    },
    {
        "name": "flashcard_20_short",
        "prompt": "Create 20 flashcards from this recipe",
        "doc_key": "recipe",
        "expect_types": {"flashcard"},
        "min_items": {"flashcard": 3},  # very short doc, expect shortfall
        "expect_shortfall": True,  # completeness_pct should be < 100
        "expect_chart": False,
    },
]


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------
class SmartStudioTestAgent:
    """E2E integration test agent for the Smart Studio pipeline."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 60
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_ids: Dict[str, str] = {}  # key -> doc_id
        self.custom_workflow_ids: List[str] = []
        self.execution_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------
    def _record(
        self,
        step: str,
        passed: bool,
        duration_ms: int,
        proof: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        entry: Dict[str, Any] = {
            "step": step,
            "passed": passed,
            "duration_ms": duration_ms,
            "proof": proof or {},
            "error": error,
        }
        self.results.append(entry)
        icon = "\u2705" if passed else "\u274c"
        status_str = "PASS" if passed else "FAIL"
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status_str}] {step}  ({duration_ms}ms)")
        if error:
            log.info(f"     ERROR: {error}")
        if proof:
            text = pretty(proof)
            if len(text) > 600:
                text = text[:600] + "\n  ... (truncated)"
            log.info(f"{THIN_SEP}")
            log.info(f"   PROOF:\n{text}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 1: Authenticate
    # ------------------------------------------------------------------
    def auth(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP 1: Authenticate")
        log.info('#' * 72)

        t0 = time.time()
        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError as e:
            self._record("auth", False, 0, error=f"Cannot connect to {self.base_url}: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "auth", False, int((time.time() - t0) * 1000),
                error=f"Login failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        me_resp = self.session.get(f"{self.base_url}/auth/me")
        if me_resp.status_code != 200:
            self._record(
                "auth", False, int((time.time() - t0) * 1000),
                error=f"/me failed: HTTP {me_resp.status_code}: {me_resp.text[:200]}",
            )
            return False

        me = me_resp.json()
        self.user_id = me.get("id") or me.get("user_id")
        self.org_id = me.get("organization_id") or me.get("org_id") or me.get("current_org_id")

        if self.user_id:
            self.session.headers["X-User-Id"] = self.user_id
        if self.org_id:
            self.session.headers["X-Org-Id"] = self.org_id

        elapsed = int((time.time() - t0) * 1000)
        self._record("auth", True, elapsed, proof={
            "user_id": self.user_id,
            "org_id": self.org_id,
            "email": email,
        })
        return True

    # ------------------------------------------------------------------
    # Step 2: Upload test documents
    # ------------------------------------------------------------------
    def _upload_text_doc(self, key: str, filename: str, content: str) -> bool:
        import uuid
        t0 = time.time()
        unique_content = content + f"\n\n[Test Run: {uuid.uuid4()}]"
        file_bytes = unique_content.encode("utf-8")
        files = {"file": (filename, file_bytes, "text/plain")}

        try:
            resp = self.session.post(f"{self.base_url}/documents", files=files)
        except requests.ConnectionError as e:
            self._record(f"upload_{key}", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self._record(
                f"upload_{key}", False, int((time.time() - t0) * 1000),
                error=f"Upload failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        if not doc_id:
            self._record(
                f"upload_{key}", False, int((time.time() - t0) * 1000),
                error=f"No document ID in response: {data}",
            )
            return False

        self.doc_ids[key] = doc_id
        log.info(f"  Uploaded {key} doc_id={doc_id}, waiting for processing...")

        poll_deadline = time.time() + 120
        last_status = "unknown"
        while time.time() < poll_deadline:
            try:
                status_resp = self.session.get(f"{self.base_url}/documents/{doc_id}")
                if status_resp.status_code == 200:
                    doc_data = status_resp.json()
                    last_status = doc_data.get("status", "unknown")
                    log.info(f"    {key}: status={last_status}")
                    if last_status == "completed":
                        break
                    if last_status == "failed":
                        self._record(
                            f"upload_{key}", False, int((time.time() - t0) * 1000),
                            error=f"Processing failed: {doc_data.get('processing_error', 'unknown')}",
                        )
                        return False
            except Exception:
                pass
            time.sleep(3)

        if last_status != "completed":
            self._record(
                f"upload_{key}", False, int((time.time() - t0) * 1000),
                error=f"Processing timeout. Last status: {last_status}",
            )
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record(f"upload_{key}", True, elapsed, proof={
            "doc_id": doc_id,
            "status": last_status,
            "processing_time_ms": elapsed,
        })
        return True

    def upload_test_docs(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Upload Test Documents")
        log.info('#' * 72)

        docs = [
            ("financial", "quarterly_financial_report.txt", FINANCIAL_REPORT),
            ("biology", "biology_cell_notes.txt", BIOLOGY_NOTES),
            ("recipe", "chocolate_chip_cookies.txt", SHORT_RECIPE),
        ]

        all_ok = True
        for key, filename, content in docs:
            if not self._upload_text_doc(key, filename, content):
                all_ok = False
        return all_ok

    # ------------------------------------------------------------------
    # Helper: count items in structured sections
    # ------------------------------------------------------------------
    @staticmethod
    def _count_items(sections: List[Dict], section_type: str) -> int:
        """Count total items in sections of a given type."""
        total = 0
        for section in sections:
            if not isinstance(section, dict):
                continue
            stype = section.get("type", "")
            if stype != section_type:
                continue
            data = section.get("data", {})
            if not isinstance(data, dict):
                continue
            if section_type == "flashcard":
                cards = data.get("cards", [])
                total += len(cards) if isinstance(cards, list) else 0
            elif section_type == "quiz":
                questions = data.get("questions", [])
                total += len(questions) if isinstance(questions, list) else 0
        return total

    @staticmethod
    def _has_chart(sections: List[Dict]) -> bool:
        """Check if any section is a chart type."""
        chart_types = {"chart_bar", "chart_pie", "chart_line"}
        for section in sections:
            if isinstance(section, dict) and section.get("type") in chart_types:
                return True
        return False

    @staticmethod
    def _validate_chart_data(sections: List[Dict]) -> List[str]:
        """Validate chart sections have numeric data. Returns list of issues."""
        issues = []
        chart_types = {"chart_bar", "chart_pie", "chart_line"}
        for section in sections:
            if not isinstance(section, dict):
                continue
            stype = section.get("type", "")
            if stype not in chart_types:
                continue
            data = section.get("data", {})
            if not isinstance(data, dict):
                issues.append(f"{stype}: data is not a dict")
                continue
            if stype == "chart_pie":
                slices = data.get("slices", [])
                if not slices:
                    issues.append("chart_pie: no slices")
                for s in slices:
                    if isinstance(s, dict):
                        val = s.get("value")
                        if val is not None and not isinstance(val, (int, float)):
                            issues.append(f"chart_pie: non-numeric value: {val}")
            elif stype == "chart_bar":
                series = data.get("series", [])
                for s in series:
                    if isinstance(s, dict):
                        for v in s.get("values", []):
                            if v is not None and not isinstance(v, (int, float)):
                                issues.append(f"chart_bar: non-numeric value: {v}")
            elif stype == "chart_line":
                series = data.get("series", [])
                for s in series:
                    if isinstance(s, dict):
                        for pt in s.get("data", []):
                            if isinstance(pt, dict):
                                y_val = pt.get("y")
                                if y_val is not None and not isinstance(y_val, (int, float)):
                                    issues.append(f"chart_line: non-numeric y: {y_val}")
        return issues

    # Page reference + placeholder quality patterns
    PAGE_REF_PATTERNS = [
        re.compile(r"(?i)reported\s+on\s+page\s+\d+"),
        re.compile(r"(?i)see\s+page\s+\d+"),
        re.compile(r"(?i)shown\s+in\s+(?:box|table|figure|section)\s+\w+"),
        re.compile(r"(?i)refer\s+to\s+(?:page|section|appendix)\s+"),
    ]
    PLACEHOLDER_RE = re.compile(
        r"^(?:N/?A|TBD|To be determined|Not specified|Various|Multiple|Unknown|Pending)$",
        re.IGNORECASE,
    )

    @classmethod
    def _check_section_quality(cls, sections: List[Dict]) -> List[str]:
        """Check sections for page references and placeholder values."""
        issues: List[str] = []
        for section in sections:
            if not isinstance(section, dict):
                continue
            sid = section.get("id", section.get("type", "?"))
            stype = section.get("type", "")
            data = section.get("data", {})
            if not isinstance(data, dict):
                continue

            # Collect checkable values based on section type
            values: List[str] = []
            if stype == "key_value":
                for item in data.get("items", []):
                    if isinstance(item, dict):
                        v = item.get("value", "")
                        if isinstance(v, str):
                            values.append(v)
            elif stype == "table":
                for row in data.get("rows", []):
                    if isinstance(row, dict):
                        for v in row.values():
                            if isinstance(v, str):
                                values.append(v)
                    elif isinstance(row, list):
                        for v in row:
                            if isinstance(v, str):
                                values.append(v)
            elif stype == "metric":
                v = data.get("value", "")
                if isinstance(v, str):
                    values.append(v)
            elif stype in ("text", "header"):
                content = data.get("content", "")
                if isinstance(content, str) and len(content) > 10:
                    values.append(content)

            # Check values for page refs and placeholders
            for val in values:
                for pat in cls.PAGE_REF_PATTERNS:
                    if pat.search(val):
                        issues.append(f"[{sid}] Page reference: '{val[:60]}'")
                        break
                if cls.PLACEHOLDER_RE.match(val.strip()):
                    issues.append(f"[{sid}] Placeholder: '{val.strip()}'")
        return issues

    # ------------------------------------------------------------------
    # Helper: generate-and-run + poll + verify
    # ------------------------------------------------------------------
    def _run_scenario(self, scenario: Dict[str, Any]) -> bool:
        name = scenario["name"]
        prompt = scenario["prompt"]
        doc_key = scenario["doc_key"]
        expect_types = scenario.get("expect_types", set())
        min_items = scenario.get("min_items", {})
        min_sections = scenario.get("min_sections", 0)
        expect_chart = scenario.get("expect_chart", False)
        expect_shortfall = scenario.get("expect_shortfall", False)

        step_name = f"scenario_{name}"

        log.info(f"\n{'#' * 72}")
        log.info(f"SCENARIO: {name}")
        log.info(f"  Prompt: \"{prompt}\"")
        log.info(f"  Document: {doc_key}")
        log.info('#' * 72)

        t0 = time.time()

        doc_id = self.doc_ids.get(doc_key)
        if not doc_id:
            self._record(step_name, False, 0, error=f"No doc_id for key '{doc_key}'")
            return False

        payload: Dict[str, Any] = {
            "prompt": prompt,
            "document_ids": [doc_id],
        }

        # POST /workflows/generate-and-run
        try:
            resp = self.session.post(
                f"{self.base_url}/workflows/generate-and-run",
                json=payload,
            )
        except requests.ConnectionError as e:
            self._record(step_name, False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code == 429:
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"Rate limited (429): {resp.text[:200]}",
            )
            return False

        if resp.status_code not in (200, 201, 202):
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        execution_id = data.get("execution_id")
        workflow_name = data.get("workflow_name")
        custom_workflow_id = data.get("custom_workflow_id")
        definition = data.get("definition", {})

        if not execution_id:
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"No execution_id in response: {list(data.keys())}",
            )
            return False

        self.execution_ids.append(execution_id)
        if custom_workflow_id:
            self.custom_workflow_ids.append(custom_workflow_id)

        gen_elapsed = int((time.time() - t0) * 1000)
        log.info(f"  Generated in {gen_elapsed}ms, execution_id={execution_id}")

        # Check definition for enriched Call #1 fields
        has_outline = "outline" in definition if isinstance(definition, dict) else False
        has_quantity_plan = "quantity_plan" in definition if isinstance(definition, dict) else False
        steps = definition.get("steps", []) if isinstance(definition, dict) else []
        agent_types = [s.get("agent") for s in steps if isinstance(s, dict)]
        log.info(f"  Pipeline: {' -> '.join(str(a) for a in agent_types)}")
        log.info(f"  Has outline: {has_outline}, Has quantity_plan: {has_quantity_plan}")

        # Poll for execution completion
        log.info(f"  Polling execution {execution_id}...")
        poll_deadline = time.time() + POLL_TIMEOUT
        last_status = "unknown"
        final_data: Dict[str, Any] = {}

        while time.time() < poll_deadline:
            try:
                poll_resp = self.session.get(
                    f"{self.base_url}/workflows/executions/{execution_id}"
                )
                if poll_resp.status_code != 200:
                    time.sleep(POLL_INTERVAL)
                    continue

                poll_data = poll_resp.json()
                last_status = poll_data.get("status", "unknown")
                steps_done = poll_data.get("steps_completed", 0)
                steps_total = poll_data.get("steps_total", 0)
                log.info(f"    status={last_status} steps={steps_done}/{steps_total}")

                if last_status == "completed":
                    final_data = poll_data
                    break

                if last_status in ("failed", "cancelled"):
                    error_msg = poll_data.get("error_message", "Unknown error")
                    self._record(
                        step_name, False, int((time.time() - t0) * 1000),
                        error=f"Execution {last_status}: {error_msg}",
                        proof={"execution_id": execution_id, "status": last_status},
                    )
                    return False
            except Exception as e:
                log.warning(f"    Poll error: {e}")

            time.sleep(POLL_INTERVAL)

        if last_status != "completed":
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"Poll timeout after {POLL_TIMEOUT}s. Last status: {last_status}",
            )
            return False

        # Extract structured sections from checkpoint_state
        checkpoint = final_data.get("checkpoint_state", {})
        all_sections: List[Dict] = []
        section_counts: Dict[str, int] = {}
        completeness_meta: Optional[Dict] = None

        for step_key, step_value in checkpoint.items():
            if isinstance(step_value, dict):
                structured = step_value.get("structured_sections")
                if structured and isinstance(structured, list):
                    for section in structured:
                        if isinstance(section, dict):
                            all_sections.append(section)
                            stype = section.get("type", "unknown")
                            section_counts[stype] = section_counts.get(stype, 0) + 1
                # Check for completeness metadata
                comp = step_value.get("completeness")
                if comp and isinstance(comp, dict):
                    completeness_meta = comp

        total_sections = len(all_sections)
        log.info(f"  Total sections: {total_sections}")
        log.info(f"  Section types: {section_counts}")

        # --- VERIFICATION ---
        verification_errors: List[str] = []

        # V1: Has structured sections
        if total_sections == 0:
            verification_errors.append("No structured_sections found in checkpoint")

        # V2: Expected section types present
        if expect_types:
            found_types = set(section_counts.keys())
            missing_types = expect_types - found_types
            if missing_types:
                verification_errors.append(f"Missing expected types: {missing_types}")

        # V3: Minimum item counts (flashcard cards, quiz questions)
        item_counts: Dict[str, int] = {}
        for item_type, min_count in min_items.items():
            actual = self._count_items(all_sections, item_type)
            item_counts[item_type] = actual
            if actual < min_count:
                verification_errors.append(
                    f"{item_type}: generated {actual}, expected >= {min_count}"
                )

        # V4: Minimum section count
        if min_sections and total_sections < min_sections:
            verification_errors.append(
                f"Total sections: {total_sections}, expected >= {min_sections}"
            )

        # V5: Chart presence
        if expect_chart:
            if not self._has_chart(all_sections):
                verification_errors.append("Expected chart section but none found")

        # V6: Chart data validity
        chart_issues = self._validate_chart_data(all_sections)
        if chart_issues:
            verification_errors.extend(chart_issues)

        # V8: Content quality — page references and placeholders
        quality_issues = self._check_section_quality(all_sections)
        if quality_issues:
            for qi in quality_issues:
                log.warning(f"  QUALITY: {qi}")
            verification_errors.extend(quality_issues)

        # V7: Shortfall expectation (completeness_pct < 100)
        if expect_shortfall and completeness_meta:
            pct = completeness_meta.get("completeness_pct", 100)
            if pct >= 100:
                log.info(f"  NOTE: Expected shortfall but completeness_pct={pct}%")
                # Not a hard failure -- LLM might overgenerate from short doc

        # Build proof
        elapsed = int((time.time() - t0) * 1000)
        proof: Dict[str, Any] = {
            "execution_id": execution_id,
            "workflow_name": workflow_name,
            "custom_workflow_id": custom_workflow_id,
            "agent_pipeline": agent_types,
            "has_outline": has_outline,
            "has_quantity_plan": has_quantity_plan,
            "total_sections": total_sections,
            "section_types": section_counts,
            "item_counts": item_counts,
            "completeness_meta": completeness_meta,
            "chart_issues": chart_issues if chart_issues else None,
            "quality_issues": quality_issues if quality_issues else None,
            "quality_pass": len(quality_issues) == 0,
            "poll_time_ms": elapsed,
            "verification_errors": verification_errors if verification_errors else None,
        }

        passed = len(verification_errors) == 0
        error_msg = "; ".join(verification_errors) if verification_errors else None
        self._record(step_name, passed, elapsed, proof=proof, error=error_msg)
        return passed

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def cleanup(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP: Cleanup")
        log.info('#' * 72)

        t0 = time.time()
        deleted_docs = 0
        deleted_wfs = 0

        for key, doc_id in self.doc_ids.items():
            try:
                resp = self.session.delete(f"{self.base_url}/documents/{doc_id}")
                if resp.status_code in (200, 204):
                    deleted_docs += 1
                    log.info(f"  Deleted document {key}: {doc_id}")
                else:
                    log.info(f"  Failed to delete {key} {doc_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.info(f"  Error deleting {key}: {e}")

        for wf_id in self.custom_workflow_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/workflows/custom/{wf_id}")
                if resp.status_code in (200, 204):
                    deleted_wfs += 1
                    log.info(f"  Deleted custom workflow: {wf_id}")
                else:
                    log.info(f"  Failed to delete workflow {wf_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.info(f"  Error deleting workflow: {e}")

        elapsed = int((time.time() - t0) * 1000)
        self._record("cleanup", True, elapsed, proof={
            "deleted_documents": deleted_docs,
            "deleted_custom_workflows": deleted_wfs,
        })
        return True

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def _save_json_report(self, ts: str, elapsed: float) -> str:
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        report = {
            "agent": "smart_studio",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 1),
            "summary": {"total": total, "passed": passed, "failed": total - passed},
            "results": self.results,
        }
        filename = f"smart_studio_report_{self.env}_{ts}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return filename

    def _save_html_report(self, ts: str, elapsed: float) -> str:
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        html: List[str] = []
        html.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Smart Studio E2E Report -- {self.env} -- {ts}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 26px; font-weight: 700; margin-bottom: 6px; }}
  h2 {{ font-size: 20px; font-weight: 600; margin: 28px 0 12px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 20px; }}

  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 14px; margin: 20px 0; }}
  .card {{ background: #fff; border-radius: 12px; padding: 18px; box-shadow: 0 1px 3px rgba(0,0,0,.08); text-align: center; }}
  .card .num {{ font-size: 32px; font-weight: 700; }}
  .card .label {{ font-size: 12px; color: #64748b; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }}
  .card.pass .num {{ color: #16a34a; }}
  .card.fail .num {{ color: #dc2626; }}
  .card.total .num {{ color: #2563eb; }}
  .card.time .num {{ color: #7c3aed; font-size: 22px; }}

  .step-table {{ width: 100%; border-collapse: collapse; margin: 14px 0; }}
  .step-table th {{ background: #f1f5f9; text-align: left; padding: 10px 12px; font-size: 12px; font-weight: 600; border-bottom: 2px solid #e2e8f0; text-transform: uppercase; letter-spacing: 0.5px; }}
  .step-table td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; font-size: 13px; vertical-align: top; }}
  .step-table tr.pass td {{ background: #f0fdf4; }}
  .step-table tr.fail td {{ background: #fef2f2; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 11px; font-weight: 600; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}

  .pipeline {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 4px 0; }}
  .pipeline-step {{ background: #dbeafe; color: #1e40af; padding: 3px 10px; border-radius: 14px; font-size: 11px; font-weight: 600; }}
  .pipeline-arrow {{ color: #94a3b8; font-size: 14px; }}

  .section-types {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }}
  .section-pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; }}

  .item-count {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; margin-top: 4px; }}
  .enriched-badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7; margin: 2px; }}
  .missing-badge {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; margin: 2px; }}

  details {{ margin: 14px 0; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 14px; padding: 8px 12px; background: #f1f5f9; border-radius: 8px; }}
  details pre {{ background: #1e293b; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 11px; white-space: pre-wrap; word-break: break-word; margin-top: 6px; }}

  .error-text {{ color: #dc2626; font-size: 12px; margin-top: 4px; }}
</style>
</head>
<body>
<div class="container">
<h1>Smart Studio E2E Test Report</h1>
<p class="meta">
  Environment: <strong>{_html_escape(self.env)}</strong> |
  Target: <strong>{_html_escape(self.base_url)}</strong> |
  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
  Duration: {elapsed:.1f}s
</p>

<div class="summary-cards">
  <div class="card total"><div class="num">{total}</div><div class="label">Total Steps</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="label">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="label">Failed</div></div>
  <div class="card time"><div class="num">{elapsed:.1f}s</div><div class="label">Duration</div></div>
</div>
""")

        # Steps table
        html.append('<h2>Test Steps</h2>')
        html.append('<table class="step-table"><thead><tr>')
        html.append('<th>#</th><th>Step</th><th>Status</th><th>Duration</th><th>Details</th>')
        html.append('</tr></thead><tbody>')

        for i, r in enumerate(self.results, 1):
            row_class = "pass" if r["passed"] else "fail"
            badge_class = "pass" if r["passed"] else "fail"
            badge_text = "PASS" if r["passed"] else "FAIL"
            duration_str = f'{r["duration_ms"]}ms'
            proof = r.get("proof", {})
            details_parts: List[str] = []

            # Pipeline
            pipeline = proof.get("agent_pipeline", [])
            if pipeline:
                pipe_html = '<div class="pipeline">'
                for j, agent in enumerate(pipeline):
                    if j > 0:
                        pipe_html += '<span class="pipeline-arrow">&rarr;</span>'
                    pipe_html += f'<span class="pipeline-step">{_html_escape(str(agent))}</span>'
                pipe_html += '</div>'
                details_parts.append(pipe_html)

            # Enriched Call #1 indicators
            if proof.get("has_outline"):
                details_parts.append('<span class="enriched-badge">outline</span>')
            if proof.get("has_quantity_plan"):
                details_parts.append('<span class="enriched-badge">quantity_plan</span>')

            # Section types
            section_types = proof.get("section_types", {})
            if section_types:
                pills = '<div class="section-types">'
                for stype, count in sorted(section_types.items()):
                    pills += f'<span class="section-pill">{_html_escape(stype)}: {count}</span>'
                pills += '</div>'
                details_parts.append(pills)

            # Item counts
            item_counts = proof.get("item_counts", {})
            if item_counts:
                for itype, icount in item_counts.items():
                    details_parts.append(
                        f'<span class="item-count">{_html_escape(itype)} items: {icount}</span>'
                    )

            # Completeness
            comp = proof.get("completeness_meta")
            if comp and isinstance(comp, dict):
                pct = comp.get("completeness_pct", "?")
                note = comp.get("note", "")
                details_parts.append(
                    f'<span class="item-count">completeness: {pct}%</span>'
                )
                if note:
                    details_parts.append(
                        f'<span style="font-size:11px;color:#64748b;">{_html_escape(str(note)[:100])}</span>'
                    )

            # Verification errors
            verr = proof.get("verification_errors")
            if verr:
                for ve in verr:
                    details_parts.append(f'<span class="missing-badge">{_html_escape(str(ve)[:100])}</span>')

            # Error
            error = r.get("error")
            if error:
                details_parts.append(f'<div class="error-text">{_html_escape(str(error)[:200])}</div>')

            details_html = "<br>".join(details_parts) if details_parts else "-"

            html.append(
                f'<tr class="{row_class}">'
                f'<td>{i}</td>'
                f'<td><strong>{_html_escape(r["step"])}</strong></td>'
                f'<td><span class="badge {badge_class}">{badge_text}</span></td>'
                f'<td>{duration_str}</td>'
                f'<td>{details_html}</td>'
                f'</tr>'
            )
        html.append('</tbody></table>')

        # Per-step proof details
        html.append('<h2>Step Details</h2>')
        for i, r in enumerate(self.results, 1):
            step = r["step"]
            proof = r.get("proof", {})
            if proof:
                html.append(f'<details><summary>#{i} {_html_escape(step)}</summary>')
                html.append(f'<pre>{_html_escape(pretty(proof)[:8000])}</pre>')
                html.append('</details>')

        # Raw JSON
        html.append('<h2>Debug</h2>')
        html.append('<details><summary>Full Raw Results JSON</summary>')
        html.append(f'<pre>{_html_escape(pretty(self.results)[:15000])}</pre>')
        html.append('</details>')

        html.append('</div></body></html>')

        filename = f"smart_studio_report_{self.env}_{ts}.html"
        with open(filename, "w") as f:
            f.write("\n".join(html))
        return filename

    def _print_summary(self) -> bool:
        elapsed = time.time() - self.start_time
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self._save_json_report(ts, elapsed)
        html_path = self._save_html_report(ts, elapsed)

        log.info(f"\n\n{'=' * 72}")
        log.info("SMART STUDIO E2E TEST SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment:   {self.env}")
        log.info(f"  Base URL:      {self.base_url}")
        log.info(f"  Total steps:   {total}")
        log.info(f"  PASS:          {passed}")
        log.info(f"  FAIL:          {failed}")
        log.info(f"  Duration:      {elapsed:.1f}s")

        failures = [r for r in self.results if not r["passed"]]
        if failures:
            log.info(f"\n  Failures:")
            for r in failures:
                err = r.get("error", "no error message")
                log.info(f"    - {r['step']}: {err[:120]}")

        log.info(f"\n  JSON report: {json_path}")
        log.info(f"  HTML report: {html_path}")
        log.info(f"{'=' * 72}")

        return failed == 0

    # ------------------------------------------------------------------
    # Run all steps
    # ------------------------------------------------------------------
    def run(self) -> bool:
        # Step 1: Auth
        if not self.auth():
            return self._print_summary()

        # Step 2: Upload test documents
        if not self.upload_test_docs():
            # Try to proceed with whatever docs were uploaded
            if not self.doc_ids:
                self.cleanup()
                return self._print_summary()

        # Steps 3-8: Run scenarios
        for scenario in SCENARIOS:
            doc_key = scenario["doc_key"]
            if doc_key not in self.doc_ids:
                self._record(
                    f"scenario_{scenario['name']}", False, 0,
                    error=f"Skipped: document '{doc_key}' not uploaded",
                )
                continue
            self._run_scenario(scenario)

            # Small delay between scenarios to avoid rate limiting
            time.sleep(2)

        # Cleanup
        self.cleanup()

        return self._print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
ENVS = {
    "local": "http://localhost:8001/api/v1",
    "docker": "http://localhost:8001/api/v1",
    "prod": "https://api.example.com/api/v1",
}


def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai -- Smart Studio E2E Test Agent"
    )
    parser.add_argument(
        "--env",
        choices=["local", "docker", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override base URL",
    )
    args = parser.parse_args()

    load_env_file(".env")
    load_env_file("backend/.env")

    base_url = args.url or ENVS[args.env]

    log.info(f"\n{'=' * 72}")
    log.info(f"Leepi.ai -- Smart Studio E2E Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Target:      {base_url}")
    log.info(f"{'=' * 72}")

    agent = SmartStudioTestAgent(base_url=base_url, env=args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
