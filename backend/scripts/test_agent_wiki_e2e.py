#!/usr/bin/env python3
"""
E2E test: 5 users × 5 Wikipedia PDFs → upload → process → chat → HTML report.

Downloads 5 random Wikipedia articles, converts to PDF (>120KB each),
uploads one per user, polls to completion, sends document-specific chat queries,
and generates a detailed HTML report with real timestamps, citations, and scores.

Usage:
    PYTHONUNBUFFERED=1 python3 backend/scripts/test_agent_wiki_e2e.py --env prod
"""

import argparse
import json
import os
import re
import sys
import time
import uuid
import html as html_mod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# ---------------------------------------------------------------------------
# Wikipedia helpers
# ---------------------------------------------------------------------------

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {"User-Agent": "LeepiTestBot/1.0 (test@example.com)"}

# Curated fallback articles guaranteed to be long enough for >120KB PDFs
FALLBACK_ARTICLES = [
    "History of the United States",
    "World War II",
    "Solar System",
    "Human body",
    "History of mathematics",
    "Classical music",
    "Renaissance",
    "Theory of relativity",
    "Industrial Revolution",
    "Ancient Rome",
]


def fetch_random_wiki_articles(count: int = 5) -> List[Dict[str, str]]:
    """Fetch `count` random Wikipedia articles with substantial text."""
    articles = []
    attempts = 0
    max_attempts = count * 6

    while len(articles) < count and attempts < max_attempts:
        attempts += 1
        try:
            # Get random article titles
            resp = requests.get(WIKI_API, params={
                "action": "query",
                "list": "random",
                "rnnamespace": 0,
                "rnlimit": 5,
                "format": "json",
            }, timeout=10, headers=WIKI_HEADERS)
            candidates = resp.json().get("query", {}).get("random", [])

            for c in candidates:
                if len(articles) >= count:
                    break
                title = c["title"]
                text = _fetch_article_text(title)
                if text and len(text) > 5000:
                    articles.append({"title": title, "text": text})
                    print(f"   Fetched: {title} ({len(text):,} chars)")
        except Exception as e:
            print(f"   Wiki API error: {e}")

    # Fill with fallbacks if needed
    idx = 0
    while len(articles) < count and idx < len(FALLBACK_ARTICLES):
        title = FALLBACK_ARTICLES[idx]
        idx += 1
        if any(a["title"] == title for a in articles):
            continue
        text = _fetch_article_text(title)
        if text and len(text) > 5000:
            articles.append({"title": title, "text": text})
            print(f"   Fallback: {title} ({len(text):,} chars)")

    return articles


def _fetch_article_text(title: str) -> Optional[str]:
    """Fetch plain text extract for a Wikipedia article."""
    try:
        resp = requests.get(WIKI_API, params={
            "action": "query",
            "titles": title,
            "prop": "extracts",
            "explaintext": True,
            "exlimit": 1,
            "format": "json",
        }, timeout=15, headers=WIKI_HEADERS)
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            return page.get("extract", "")
    except Exception:
        return None


def create_pdf_from_text(title: str, text: str, output_path: Path, min_kb: int = 120) -> int:
    """Create a PDF from text content. Returns file size in KB."""
    import fitz  # PyMuPDF

    doc = fitz.open()
    page_width, page_height = 595, 842  # A4
    margin = 50
    usable_width = page_width - 2 * margin
    font_size = 11
    line_height = font_size * 1.3
    title_size = 18

    # Title page
    page = doc.new_page(width=page_width, height=page_height)
    y = margin + 60
    page.insert_text((margin, y), title, fontsize=title_size, fontname="helv")
    y += title_size * 2
    page.insert_text((margin, y), f"Source: Wikipedia", fontsize=10, fontname="helv",
                      color=(0.4, 0.4, 0.4))
    y += line_height * 3

    # Body text
    paragraphs = text.split("\n")
    for para in paragraphs:
        para = para.strip()
        if not para:
            y += line_height
            continue

        # Word-wrap
        words = para.split()
        line = ""
        for word in words:
            test = f"{line} {word}".strip() if line else word
            tw = fitz.get_text_length(test, fontname="helv", fontsize=font_size)
            if tw > usable_width:
                if y + line_height > page_height - margin:
                    page = doc.new_page(width=page_width, height=page_height)
                    y = margin
                page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                y += line_height
                line = word
            else:
                line = test
        if line:
            if y + line_height > page_height - margin:
                page = doc.new_page(width=page_width, height=page_height)
                y = margin
            page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
            y += line_height

    doc.save(str(output_path))
    size_kb = output_path.stat().st_size // 1024

    # If too small, pad with more content
    if size_kb < min_kb:
        padding = f"\n\nAdditional context about {title}:\n"
        padding += (text[:3000] + "\n") * ((min_kb - size_kb) // 10 + 1)
        paragraphs_extra = padding.split("\n")
        for para in paragraphs_extra:
            para = para.strip()
            if not para:
                continue
            words = para.split()
            line = ""
            for word in words:
                test = f"{line} {word}".strip() if line else word
                tw = fitz.get_text_length(test, fontname="helv", fontsize=font_size)
                if tw > usable_width:
                    if y + line_height > page_height - margin:
                        page = doc.new_page(width=page_width, height=page_height)
                        y = margin
                    page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                    y += line_height
                    line = word
                else:
                    line = test
            if line:
                if y + line_height > page_height - margin:
                    page = doc.new_page(width=page_width, height=page_height)
                    y = margin
                page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                y += line_height

        doc.save(str(output_path))
        size_kb = output_path.stat().st_size // 1024

    page_count = len(doc)
    doc.close()
    return size_kb, page_count


def generate_chat_queries(title: str, text: str) -> List[str]:
    """Generate 2 chat queries specific to the article content."""
    # Extract first meaningful sentence for context
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 30]

    queries = [
        f"What are the key facts about {title}?",
        f"Summarize the most important information about {title} from the uploaded document.",
    ]
    return queries


# ---------------------------------------------------------------------------
# HTML Report
# ---------------------------------------------------------------------------

def generate_html_report(results: List[Dict], env: str, base_url: str) -> str:
    """Generate detailed HTML report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    rows_upload = ""
    rows_chat = ""

    for r in results:
        user = html_mod.escape(r["user_email"])
        doc_title = html_mod.escape(r["doc_title"])
        doc_id = r.get("doc_id", "N/A")
        upload_ms = r.get("upload_ms", 0)
        processing_ms = r.get("processing_ms", 0)
        total_ms = upload_ms + processing_ms
        status = r.get("status", "unknown")
        file_size_kb = r.get("file_size_kb", 0)
        page_count = r.get("page_count", 0)
        chunk_count = r.get("chunk_count", 0)
        word_count = r.get("word_count", 0)
        upload_started = r.get("upload_started_at", "")
        processing_done = r.get("processing_done_at", "")

        status_color = "#22c55e" if status == "completed" else "#ef4444"
        rows_upload += f"""
        <tr>
            <td><strong>{user}</strong></td>
            <td>{doc_title}</td>
            <td>{file_size_kb} KB / {page_count} pg</td>
            <td>{upload_ms:,}ms</td>
            <td>{processing_ms:,}ms</td>
            <td><strong>{total_ms:,}ms</strong></td>
            <td style="color:{status_color};font-weight:bold">{status.upper()}</td>
            <td>{chunk_count} chunks / {word_count:,} words</td>
            <td style="font-size:11px">{upload_started}<br/>{processing_done}</td>
        </tr>"""

        # Chat results
        for chat in r.get("chat_results", []):
            query = html_mod.escape(chat["query"])
            response_text = html_mod.escape(chat.get("response", "")[:500])
            latency = chat.get("latency_ms", 0)
            citations = chat.get("citations", [])
            confidence = chat.get("confidence", "")
            num_citations = len(citations) if isinstance(citations, list) else citations

            # Format citations
            cit_html = ""
            if isinstance(citations, list) and citations:
                for c in citations[:10]:
                    if isinstance(c, dict):
                        c_title = html_mod.escape(str(c.get("title", c.get("document_title", "Unknown"))))
                        c_page = c.get("page", c.get("page_number", ""))
                        c_score = c.get("score", c.get("relevance_score", ""))
                        c_snippet = html_mod.escape(str(c.get("snippet", c.get("text", "")))[:150])
                        score_str = f" (score: {c_score:.3f})" if isinstance(c_score, (int, float)) else ""
                        page_str = f" p.{c_page}" if c_page else ""
                        cit_html += f'<div class="citation"><strong>[{c_title}{page_str}]{score_str}</strong><br/><em>{c_snippet}...</em></div>'
                    else:
                        cit_html += f'<div class="citation">{html_mod.escape(str(c))}</div>'
            else:
                cit_html = f'<div class="citation">{num_citations} citation(s)</div>'

            rows_chat += f"""
            <tr>
                <td><strong>{user}</strong></td>
                <td>{html_mod.escape(r['doc_title'])}</td>
                <td class="query">{query}</td>
                <td class="response">{response_text}</td>
                <td>{latency:,}ms</td>
                <td>{num_citations if isinstance(num_citations, int) else len(citations)}</td>
                <td>{confidence}</td>
                <td>{cit_html}</td>
            </tr>"""

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Wiki E2E Test Report — {env} — {timestamp}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f172a; color: #e2e8f0; padding: 24px; }}
  h1 {{ font-size: 28px; margin-bottom: 8px; color: #f97316; }}
  h2 {{ font-size: 20px; margin: 32px 0 16px; color: #38bdf8; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
  .meta span {{ margin-right: 20px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; font-size: 13px; }}
  th {{ background: #1e293b; color: #f97316; padding: 10px 8px; text-align: left; position: sticky; top: 0; }}
  td {{ padding: 8px; border-bottom: 1px solid #1e293b; vertical-align: top; }}
  tr:hover {{ background: #1e293b; }}
  .query {{ color: #38bdf8; font-weight: 500; max-width: 250px; }}
  .response {{ max-width: 400px; line-height: 1.5; color: #cbd5e1; }}
  .citation {{ background: #1e293b; border-radius: 6px; padding: 6px 10px; margin: 4px 0;
               font-size: 12px; border-left: 3px solid #f97316; }}
  .citation strong {{ color: #f97316; }}
  .citation em {{ color: #94a3b8; }}
  .summary-box {{ background: #1e293b; border-radius: 8px; padding: 20px; margin-bottom: 24px;
                   display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; }}
  .stat {{ text-align: center; }}
  .stat .num {{ font-size: 32px; font-weight: bold; color: #f97316; }}
  .stat .label {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
  .pass {{ color: #22c55e; }} .fail {{ color: #ef4444; }}
</style>
</head><body>
<h1>Wikipedia E2E Test Report</h1>
<div class="meta">
  <span>Environment: <strong>{env}</strong></span>
  <span>URL: {base_url}</span>
  <span>Generated: {timestamp}</span>
  <span>Run ID: {run_id}</span>
</div>

<div class="summary-box">
  <div class="stat"><div class="num">{len(results)}</div><div class="label">Users Tested</div></div>
  <div class="stat"><div class="num">{sum(1 for r in results if r.get('status')=='completed')}</div><div class="label">Uploads OK</div></div>
  <div class="stat"><div class="num">{sum(len(r.get('chat_results',[])) for r in results)}</div><div class="label">Chat Queries</div></div>
  <div class="stat"><div class="num">{sum(r.get('processing_ms',0) for r in results)//1000}s</div><div class="label">Total Processing</div></div>
  <div class="stat"><div class="num">{sum(r.get('chunk_count',0) for r in results)}</div><div class="label">Total Chunks</div></div>
</div>

<h2>Upload &amp; Processing Results</h2>
<table>
<tr><th>User</th><th>Document</th><th>Size</th><th>Upload</th><th>Processing</th><th>Total</th><th>Status</th><th>Output</th><th>Timestamps</th></tr>
{rows_upload}
</table>

<h2>Chat Queries &amp; Responses (with Citations)</h2>
<table>
<tr><th>User</th><th>Document</th><th>Query</th><th>Response</th><th>Latency</th><th>Citations</th><th>Confidence</th><th>Citation Details</th></tr>
{rows_chat}
</table>

</body></html>"""
    return html, run_id


# ---------------------------------------------------------------------------
# Main test runner
# ---------------------------------------------------------------------------

class WikiE2ETest:
    def __init__(self, env: str):
        self.env = env
        urls = {
            "prod": "https://api.example.com",
            "docker": "http://localhost:8001",
            "local": "http://localhost:8001",
        }
        self.base_url = urls.get(env, urls["prod"])
        self.uid = uuid.uuid4().hex[:8]
        self.results: List[Dict] = []
        self.temp_files: List[Path] = []

    def run(self):
        print("=" * 72)
        print("  WIKIPEDIA E2E TEST — Real Documents × Real Users × Real Chat")
        print("=" * 72)
        print(f"  Env: {self.env} ({self.base_url})")
        print(f"  UID: {self.uid}")
        print()

        # Step 1: Login as primary + get test users
        print("=" * 72)
        print("  STEP 1: Authenticate test users")
        print("=" * 72)
        users = self._setup_users()
        if len(users) < 3:
            print(f"  ERROR: Only {len(users)} users available, need at least 3")
            return
        num_users = len(users)
        print(f"  Got {num_users} users")

        # Step 2: Fetch Wikipedia articles
        print(f"\n{'=' * 72}")
        print("  STEP 2: Fetch 5 random Wikipedia articles")
        print("=" * 72)
        articles = fetch_random_wiki_articles(num_users)
        if len(articles) < num_users:
            print(f"  ERROR: Only got {len(articles)} articles, need {num_users}")
            return

        # Step 3: Create PDFs
        print(f"\n{'=' * 72}")
        print("  STEP 3: Convert to PDF (>120KB each)")
        print("=" * 72)
        pdfs = []
        for i, article in enumerate(articles):
            # ASCII-safe filename (strip accents + special chars)
            import unicodedata
            normalized = unicodedata.normalize("NFKD", article["title"]).encode("ascii", "ignore").decode()
            safe_title = re.sub(r'[^\w\s-]', '', normalized)[:40].strip().replace(" ", "_")
            path = Path(f"/tmp/wiki_{self.uid}_{i}_{safe_title}.pdf")
            size_kb, page_count = create_pdf_from_text(
                article["title"], article["text"], path, min_kb=120
            )
            pdfs.append({"path": path, "title": article["title"], "text": article["text"],
                         "size_kb": size_kb, "page_count": page_count})
            self.temp_files.append(path)
            print(f"   [{i+1}] {article['title']}: {size_kb} KB, {page_count} pages")

        # Step 4: Upload — one PDF per user
        print(f"\n{'=' * 72}")
        print("  STEP 4: Upload (1 PDF per user, serial)")
        print("=" * 72)
        for i, (user, pdf) in enumerate(zip(users, pdfs)):
            print(f"\n   [{i+1}/5] User: {user['email']}")
            print(f"          Doc:  {pdf['title']} ({pdf['size_kb']} KB, {pdf['page_count']} pg)")
            result = self._upload_and_poll(user, pdf)
            result["user_email"] = user["email"]
            result["doc_title"] = pdf["title"]
            result["file_size_kb"] = pdf["size_kb"]
            result["page_count"] = pdf["page_count"]
            result["article_text"] = pdf["text"]
            self.results.append(result)
            status = result.get("status", "unknown")
            emoji = "+" if status == "completed" else "X"
            print(f"          [{emoji}] {status} | upload={result.get('upload_ms',0)}ms | "
                  f"processing={result.get('processing_ms',0)}ms | "
                  f"chunks={result.get('chunk_count',0)}")

        # Step 5: Chat queries per user
        print(f"\n{'=' * 72}")
        print("  STEP 5: Chat queries (2 per user, document-scoped)")
        print("=" * 72)
        for i, (user, result) in enumerate(zip(users, self.results)):
            if result.get("status") != "completed":
                print(f"   [{i+1}] SKIP {user['email']} — upload not completed")
                continue
            doc_id = result.get("doc_id")
            title = result["doc_title"]
            text = result.get("article_text", "")
            queries = generate_chat_queries(title, text)
            chat_results = []

            print(f"\n   [{i+1}] User: {user['email']} | Doc: {title}")
            for q in queries:
                cr = self._send_chat(user, q, doc_id)
                chat_results.append(cr)
                resp_preview = (cr.get("response", "")[:100] + "...") if cr.get("response") else "No response"
                cit_count = len(cr.get("citations", [])) if isinstance(cr.get("citations"), list) else cr.get("citations", 0)
                print(f"       Q: {q[:60]}...")
                print(f"       A: {resp_preview}")
                print(f"       Latency: {cr.get('latency_ms',0)}ms | Citations: {cit_count}")

            result["chat_results"] = chat_results

        # Step 6: Generate report
        print(f"\n{'=' * 72}")
        print("  STEP 6: Generate HTML report")
        print("=" * 72)
        html_content, run_id = generate_html_report(self.results, self.env, self.base_url)
        report_name = f"wiki_e2e_report_{self.env}_{run_id}"
        html_path = Path(f"{report_name}.html")
        json_path = Path(f"{report_name}.json")

        html_path.write_text(html_content)
        # Strip article_text from JSON (too large)
        json_results = []
        for r in self.results:
            jr = {k: v for k, v in r.items() if k != "article_text"}
            json_results.append(jr)
        json_path.write_text(json.dumps(json_results, indent=2, default=str))

        print(f"   HTML: {html_path}")
        print(f"   JSON: {json_path}")

        # Cleanup temp PDFs
        for f in self.temp_files:
            try:
                f.unlink()
            except Exception:
                pass

        # Open in browser
        print(f"\n   Opening report in browser...")
        os.system(f"open {html_path}")

        # Summary
        completed = sum(1 for r in self.results if r.get("status") == "completed")
        total_chats = sum(len(r.get("chat_results", [])) for r in self.results)
        chats_with_citations = sum(
            1 for r in self.results
            for c in r.get("chat_results", [])
            if (isinstance(c.get("citations"), list) and len(c.get("citations", [])) > 0)
               or (isinstance(c.get("citations"), int) and c.get("citations", 0) > 0)
        )

        print(f"\n{'=' * 72}")
        print(f"  SUMMARY")
        print(f"{'=' * 72}")
        print(f"  Uploads:    {completed}/5 completed")
        print(f"  Chat:       {total_chats} queries, {chats_with_citations} with citations")
        print(f"  Report:     {html_path}")
        print(f"{'=' * 72}")

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _setup_users(self) -> List[Dict]:
        """Try to log in as existing batch test users, create if needed."""
        users = []
        primary_session = requests.Session()
        primary_session.timeout = 60

        # Login primary user first
        resp = primary_session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": "test@example.com", "email": "test@example.com",
            "password": "CHANGE_ME",
        })
        if resp.status_code != 200:
            print(f"   Primary login failed: {resp.status_code}")
            return users

        print(f"   Primary user: test@example.com")

        # Try 5 test users (with delay to avoid rate limiting)
        for i in range(5):
            email = f"wikitest_{self.uid}_{i}@test.com"
            password = "WikiTest1234@"

            # Register (with retry on 429)
            for attempt in range(3):
                reg_resp = requests.post(f"{self.base_url}/api/v1/auth/register", json={
                    "email": email, "password": password, "full_name": f"Wiki User {i}",
                }, timeout=15)
                if reg_resp.status_code != 429:
                    break
                wait = 5 * (attempt + 1)
                print(f"   Rate limited on register, waiting {wait}s...")
                time.sleep(wait)

            # Login (with retry on 429)
            s = requests.Session()
            s.timeout = 180
            login_resp = None
            for attempt in range(3):
                login_resp = s.post(f"{self.base_url}/api/v1/auth/login", json={
                    "username": email, "email": email, "password": password,
                }, timeout=15)
                if login_resp.status_code != 429:
                    break
                wait = 5 * (attempt + 1)
                print(f"   Rate limited on login, waiting {wait}s...")
                time.sleep(wait)

            if login_resp.status_code != 200:
                print(f"   WARN: Cannot login {email}: {login_resp.status_code}")
                continue

            # Get user context and set required headers
            me_resp = s.get(f"{self.base_url}/api/v1/auth/me", timeout=15)
            if me_resp.status_code != 200:
                print(f"   WARN: Cannot get /me for {email}: {me_resp.status_code}")
                continue
            me = me_resp.json()
            uid = me.get("id", "")
            oid = me.get("org_id") or me.get("current_org_id", "")
            s.headers.update({"X-User-Id": uid, "X-Org-Id": oid})

            users.append({"email": email, "password": password, "session": s,
                          "user_id": uid, "org_id": oid})
            print(f"   User {i}: {email} (org: {oid[:8]}...)")
            time.sleep(2)  # Avoid rate limiting

        return users

    def _upload_and_poll(self, user: Dict, pdf: Dict) -> Dict:
        """Upload PDF and poll until processed. Returns timing data."""
        session = user["session"]
        path = pdf["path"]
        result = {
            "doc_id": None, "status": "unknown",
            "upload_ms": 0, "processing_ms": 0,
            "chunk_count": 0, "word_count": 0,
            "upload_started_at": "", "processing_done_at": "",
        }

        # Upload — append unique suffix to avoid SHA-256 content hash dedup
        upload_start = time.time()
        result["upload_started_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        try:
            with open(path, "rb") as f:
                file_bytes = f.read()
            file_bytes += f"\n<!-- test-run-{uuid.uuid4()} -->".encode()
            from io import BytesIO
            resp = session.post(
                f"{self.base_url}/api/v1/documents",
                files={"file": (path.name, BytesIO(file_bytes), "application/pdf")},
                timeout=120,
            )
        except Exception as e:
            result["status"] = f"upload_error: {e}"
            return result

        upload_ms = int((time.time() - upload_start) * 1000)
        result["upload_ms"] = upload_ms

        if resp.status_code not in (200, 201):
            result["status"] = f"upload_http_{resp.status_code}"
            return result

        doc_data = resp.json()
        doc_id = doc_data.get("id", "")
        result["doc_id"] = doc_id

        # Poll for processing completion
        poll_start = time.time()
        max_polls = 60
        for attempt in range(max_polls):
            time.sleep(5)
            try:
                poll_resp = session.get(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=30)
                if poll_resp.status_code == 200:
                    doc = poll_resp.json()
                    status = doc.get("status", "unknown")
                    if status in ("completed", "failed"):
                        result["status"] = status
                        result["processing_ms"] = int((time.time() - poll_start) * 1000)
                        result["processing_done_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                        result["chunk_count"] = doc.get("chunk_count", 0)
                        result["word_count"] = doc.get("word_count", 0)
                        break
            except Exception:
                pass
        else:
            result["status"] = "timeout"
            result["processing_ms"] = int((time.time() - poll_start) * 1000)

        return result

    def _send_chat(self, user: Dict, query: str, doc_id: Optional[str]) -> Dict:
        """Send a chat query and return the full response with citations."""
        session = user["session"]
        result = {"query": query, "response": "", "latency_ms": 0, "citations": [], "confidence": ""}

        # Create chat session
        try:
            session_resp = session.post(f"{self.base_url}/api/v1/chat/sessions", json={
                "title": f"Wiki test: {query[:30]}",
            }, timeout=30)
            if session_resp.status_code not in (200, 201):
                result["response"] = f"Session creation failed: {session_resp.status_code}"
                return result
            chat_session_id = session_resp.json().get("id", "")
        except Exception as e:
            result["response"] = f"Session error: {e}"
            return result

        # Send message (stream=False for synchronous JSON response)
        payload = {"content": query, "stream": False}
        if doc_id:
            payload["document_ids"] = [doc_id]

        start = time.time()
        try:
            msg_resp = session.post(
                f"{self.base_url}/api/v1/chat/sessions/{chat_session_id}/messages",
                json=payload, timeout=120,
            )
            latency = int((time.time() - start) * 1000)
            result["latency_ms"] = latency

            if msg_resp.status_code in (200, 201):
                data = msg_resp.json()

                # Handle response format — could be direct or nested
                if isinstance(data, dict):
                    result["response"] = data.get("content", data.get("response", data.get("message", "")))
                    result["confidence"] = data.get("confidence_score", data.get("confidence", ""))

                    # Extract citations from sources array
                    sources = data.get("sources", data.get("citations", []))
                    if isinstance(sources, list) and sources:
                        result["citations"] = sources
                    else:
                        # Count citation markers [N] in response text
                        resp_text = result.get("response", "")
                        cit_markers = re.findall(r'\[(\d+)\]', resp_text)
                        result["citations"] = len(set(cit_markers))

                    # Also check metadata for confidence
                    meta = data.get("metadata", {})
                    if isinstance(meta, dict):
                        result["confidence"] = result["confidence"] or meta.get("confidence_score", "")
            else:
                result["response"] = f"HTTP {msg_resp.status_code}: {msg_resp.text[:200]}"
        except Exception as e:
            result["response"] = f"Error: {e}"
            result["latency_ms"] = int((time.time() - start) * 1000)

        return result


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wiki E2E test — 5 users × 5 Wikipedia PDFs")
    parser.add_argument("--env", default="prod", choices=["prod", "docker", "local"])
    args = parser.parse_args()

    test = WikiE2ETest(env=args.env)
    test.run()
