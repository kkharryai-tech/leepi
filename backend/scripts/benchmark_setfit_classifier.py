#!/usr/bin/env python3
"""
SetFit Document Classifier Benchmark

Evaluates the SetFit model against real held-out public datasets.
All 15 categories use authentic text — no synthetic content.

Public data sources:
  medical      → PubMed abstracts (NCBI E-utilities API)
  legal        → ECtHR court decisions (lex_glue/ecthr_a, HuggingFace)
  contract     → LEDGAR contract provisions (lex_glue/ledgar, HuggingFace)
  financial    → AG News business news, label=Business (HuggingFace)
  email        → Enron corpus ham emails (SetFit/enron_spam, HuggingFace)
  technical    → Stack Exchange programming Q&A (lvwerra/stack-exchange-paired, HuggingFace)
  report       → Wikipedia featured articles (Wikipedia API)
  resume       → Wikipedia biographies — career/education text (Wikipedia API)
  receipt      → CORD-v2 receipt OCR (naver-clova-ix/cord-v2, HuggingFace)
  invoice      → FUNSD form text, train split (nielsr/funsd, HuggingFace)
  form         → Wikipedia articles about government/tax forms (W-2, 1040, I-9 etc.)
  letter       → AESLC business correspondence (aeslc, HuggingFace)
  presentation → arXiv paper abstracts (export.arxiv.org API)
  spreadsheet  → Wikipedia "List of" articles — tabular data (Wikipedia API)
  other        → AG News world/sports news (ag_news, label=0/1, HuggingFace)

Usage:
    python3 backend/scripts/benchmark_setfit_classifier.py
    python3 backend/scripts/benchmark_setfit_classifier.py --model models/doc_classifier_v2
    python3 backend/scripts/benchmark_setfit_classifier.py --min-samples 30 --no-open
"""

import argparse
import json
import os
import re
import sys
import time
import webbrowser
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

PASS_THRESHOLD = 0.80  # macro F1 >= 0.80 → PASS
MAX_TEXT_CHARS = 1000  # truncate long samples (model trained on ~400 chars)
MIN_TEXT_CHARS = 50    # skip trivially short samples
SEED = 42

CATEGORY_ORDER = [
    "medical", "legal", "contract", "financial", "email",
    "technical", "report", "resume", "receipt", "invoice",
    "form", "letter", "presentation", "spreadsheet", "other",
]

DATA_SOURCES = {
    "medical":      "PubMed abstracts — NCBI E-utilities API",
    "legal":        "ECtHR court decisions — lex_glue/ecthr_a (HuggingFace)",
    "contract":     "LEDGAR contract provisions — lex_glue/ledgar (HuggingFace)",
    "financial":    "AG News business news — ag_news label=Business (HuggingFace)",
    "email":        "Enron ham emails — SetFit/enron_spam (HuggingFace)",
    "technical":    "Stack Exchange programming Q&A — lvwerra/stack-exchange-paired (HuggingFace)",
    "report":       "Wikipedia featured articles (Wikipedia API)",
    "resume":       "Wikipedia biographies — career/education text (Wikipedia API)",
    "receipt":      "CORD-v2 receipt OCR — naver-clova-ix/cord-v2 (HuggingFace)",
    "invoice":      "FUNSD form text, train split — nielsr/funsd (HuggingFace)",
    "form":         "FUNSD form text, test split — nielsr/funsd (HuggingFace)",
    "letter":       "AESLC business correspondence — aeslc (HuggingFace)",
    "presentation": "arXiv paper abstracts — export.arxiv.org API",
    "spreadsheet":  "Wikipedia 'List of' articles — tabular data (Wikipedia API)",
    "other":        "Wikipedia random articles (Wikipedia API)",
}


# ---------------------------------------------------------------------------
# Env fixes — must run before any HF dataset import
# ---------------------------------------------------------------------------
def _fix_torch_shm_perms() -> None:
    """Fix missing execute bit on torch_shm_manager (broken pip install state)."""
    try:
        import torch
        shm = Path(torch.__file__).parent / "bin" / "torch_shm_manager"
        if shm.exists() and not os.access(str(shm), os.X_OK):
            shm.chmod(shm.stat().st_mode | 0o111)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# HTTP session with retry + backoff
# ---------------------------------------------------------------------------
_SESSION: Optional[requests.Session] = None


def _get_session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        s = requests.Session()
        retry = Retry(
            total=3, backoff_factor=1.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.mount("http://", HTTPAdapter(max_retries=retry))
        s.headers["User-Agent"] = "leepi-setfit-benchmark/1.0 (nlp-research; https://leepi.ai)"
        _SESSION = s
    return _SESSION


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ---------------------------------------------------------------------------
# Data fetchers — all return List[str] of real text samples
# ---------------------------------------------------------------------------

def fetch_medical(n: int) -> List[str]:
    """PubMed abstracts via NCBI E-utilities (free, no auth required)."""
    sess = _get_session()
    queries = [
        "clinical trial randomized controlled treatment outcome",
        "patient diagnosis symptoms disease",
        "drug therapy efficacy adverse effects",
    ]
    pmids: List[str] = []
    for q in queries:
        try:
            r = sess.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": q, "retmax": max(n, 60), "retmode": "json"},
                timeout=20,
            )
            r.raise_for_status()
            pmids.extend(r.json()["esearchresult"]["idlist"])
        except Exception:
            continue
    pmids = list(dict.fromkeys(pmids))  # dedup, preserve order

    texts: List[str] = []
    for i in range(0, len(pmids), 20):
        if len(texts) >= n:
            break
        chunk = pmids[i : i + 20]
        try:
            r = sess.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(chunk), "retmode": "text", "rettype": "abstract"},
                timeout=30,
            )
            r.raise_for_status()
            for block in r.text.split("\n\n\n"):
                t = _clean(block)
                if len(t) >= MIN_TEXT_CHARS:
                    texts.append(t[:MAX_TEXT_CHARS])
                if len(texts) >= n:
                    break
        except Exception:
            pass
        time.sleep(0.35)  # NCBI: max 3 req/s without API key
    return texts[:n]


def fetch_legal(n: int) -> List[str]:
    """ECtHR court decisions from lex_glue/ecthr_a (HuggingFace)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("lex_glue", "ecthr_a", split="train", streaming=True)
        texts = []
        for item in ds:
            # text is a list of paragraph strings
            raw = item.get("text", [])
            if isinstance(raw, list):
                joined = " ".join(p for p in raw if p)
            else:
                joined = str(raw)
            t = _clean(joined)
            if len(t) >= MIN_TEXT_CHARS:
                texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] legal/lex_glue ecthr_a: {e}")
        return []


def fetch_contract(n: int) -> List[str]:
    """LEDGAR contract provisions from lex_glue/ledgar (HuggingFace)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("lex_glue", "ledgar", split="train", streaming=True)
        texts = []
        for item in ds:
            t = _clean(item.get("text", ""))
            if len(t) >= MIN_TEXT_CHARS:
                texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] contract/lex_glue ledgar: {e}")
        return []


def fetch_financial(n: int) -> List[str]:
    """Business news from AG News, label=2 (Business)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("ag_news", split="test", streaming=True)
        texts = []
        for item in ds:
            if item["label"] == 2:  # 2 = Business
                t = _clean(item["text"])
                if len(t) >= MIN_TEXT_CHARS:
                    texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] financial/ag_news: {e}")
        return []


def fetch_email(n: int) -> List[str]:
    """Real Enron ham emails from SetFit/enron_spam (label=0)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("SetFit/enron_spam", split="test", streaming=True)
        texts = []
        for item in ds:
            if item.get("label") == 0:  # 0 = ham (real email, not spam)
                t = _clean(item.get("text", ""))
                if len(t) >= MIN_TEXT_CHARS:
                    texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] email/enron_spam: {e}")
        return []


def fetch_technical(n: int) -> List[str]:
    """Stack Exchange programming Q&A from lvwerra/stack-exchange-paired."""
    try:
        from datasets import load_dataset
        ds = load_dataset("lvwerra/stack-exchange-paired", split="test", streaming=True)
        texts = []
        for item in ds:
            q = _clean(item.get("question", ""))
            a = _clean(item.get("response_j", ""))
            # Combine question + top answer for richer context
            combined = (q + " " + a).strip()
            if len(combined) >= MIN_TEXT_CHARS:
                texts.append(combined[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] technical/stack-exchange-paired: {e}")
        return []


def _wiki_extract(title: str) -> Optional[str]:
    """Fetch plain-text intro of a Wikipedia article."""
    try:
        r = _get_session().get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": title,
                "prop": "extracts",
                "exintro": True,
                "explaintext": True,
                "format": "json",
            },
            timeout=10,
        )
        for page in r.json()["query"]["pages"].values():
            t = _clean(page.get("extract", ""))
            if len(t) >= MIN_TEXT_CHARS:
                return t[:MAX_TEXT_CHARS]
    except Exception:
        pass
    return None


def _wiki_category_texts(category: str, n: int) -> List[str]:
    """Fetch intro texts from Wikipedia category members."""
    sess = _get_session()
    try:
        r = sess.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{category}",
                "cmlimit": min(n * 4, 500),
                "cmtype": "page",
                "format": "json",
            },
            timeout=20,
        )
        members = r.json()["query"]["categorymembers"]
    except Exception as e:
        return []
    texts = []
    for m in members:
        if len(texts) >= n:
            break
        t = _wiki_extract(m["title"])
        if t:
            texts.append(t)
    return texts


def fetch_report(n: int) -> List[str]:
    """Wikipedia featured articles — encyclopedic report-style content."""
    texts = _wiki_category_texts("Featured_articles", n)
    if not texts:
        print("  [WARN] report/wikipedia featured articles: empty")
    return texts[:n]


def fetch_resume(n: int) -> List[str]:
    """Wikipedia biographies from technology/science people (career/education text)."""
    sess = _get_session()
    # Multiple categories to get diverse biographies
    bio_categories = [
        "American_computer_scientists",
        "American_businesspeople",
        "American_engineers",
        "Women_in_technology",
    ]
    texts: List[str] = []
    for cat in bio_categories:
        if len(texts) >= n:
            break
        batch = _wiki_category_texts(cat, n - len(texts))
        texts.extend(batch)
    if not texts:
        print("  [WARN] resume/wikipedia biographies: empty")
    return texts[:n]


def fetch_receipt(n: int) -> List[str]:
    """Receipt OCR text from CORD-v2 (ground_truth is JSON string)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("naver-clova-ix/cord-v2", split="train", streaming=True)
        texts = []
        for item in ds:
            gt_raw = item.get("ground_truth", "{}")
            try:
                gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
            except json.JSONDecodeError:
                continue
            words = []
            for line in gt.get("valid_line", []):
                for word in line.get("words", []):
                    w = word.get("text", "").strip()
                    if w:
                        words.append(w)
            t = _clean(" ".join(words))
            if len(t) >= MIN_TEXT_CHARS:
                texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] receipt/cord-v2: {e}")
        return []


def fetch_invoice(n: int) -> List[str]:
    """Form/invoice text from FUNSD train split (flat words list)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("nielsr/funsd", split="train", streaming=True)
        texts = []
        for item in ds:
            words = item.get("words", [])
            # FUNSD words is a flat list of strings
            t = _clean(" ".join(str(w) for w in words))
            if len(t) >= MIN_TEXT_CHARS:
                texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] invoice/funsd train: {e}")
        return []


def fetch_form(n: int) -> List[str]:
    """Wikipedia articles about government/tax forms (W-2, 1040, I-9 etc.) — clearly distinct from invoices."""
    sess = _get_session()
    form_titles = [
        "Form W-2", "Form 1040", "Form I-9", "Form W-4", "Form SS-4",
        "Free Application for Federal Student Aid", "Form 1099",
        "IRS tax forms", "Application form", "Questionnaire",
        "Building permit", "Passport application", "Driver's license",
        "Birth certificate", "Marriage certificate",
    ]
    texts: List[str] = []
    for title in form_titles:
        if len(texts) >= n:
            break
        t = _wiki_extract(title)
        if t and len(t) >= MIN_TEXT_CHARS:
            texts.append(t)
    return texts[:n]


def fetch_letter(n: int) -> List[str]:
    """Business correspondence from AESLC corpus (email_body field)."""
    try:
        from datasets import load_dataset
        ds = load_dataset("aeslc", split="test", streaming=True)
        texts = []
        for item in ds:
            t = _clean(item.get("email_body", ""))
            if len(t) >= MIN_TEXT_CHARS:
                texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] letter/aeslc: {e}")
        return []


def fetch_presentation(n: int) -> List[str]:
    """arXiv paper abstracts — overview/introduction style text (free API)."""
    sess = _get_session()
    # Mix of domains for diverse presentation-style summaries
    queries = [
        "ti:introduction OR ti:overview cat:physics",
        "ti:survey OR ti:tutorial cat:cs.AI",
        "ti:review OR ti:overview cat:q-bio",
    ]
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    texts: List[str] = []
    per_query = max(n // len(queries) + 5, 20)
    for q in queries:
        if len(texts) >= n:
            break
        try:
            r = sess.get(
                "https://export.arxiv.org/api/query",
                params={"search_query": q, "start": 0, "max_results": per_query},
                timeout=20,
            )
            r.raise_for_status()
            root = ET.fromstring(r.text)
            for entry in root.findall("atom:entry", ns):
                summary_el = entry.find("atom:summary", ns)
                title_el = entry.find("atom:title", ns)
                if summary_el is None:
                    continue
                title = _clean(title_el.text if title_el is not None else "")
                summary = _clean(summary_el.text)
                combined = (title + ". " + summary).strip() if title else summary
                if len(combined) >= MIN_TEXT_CHARS:
                    texts.append(combined[:MAX_TEXT_CHARS])
                if len(texts) >= n:
                    break
            time.sleep(0.5)  # arXiv rate limit courtesy
        except Exception as e:
            print(f"  [WARN] presentation/arxiv ({q[:30]}): {e}")
    return texts[:n]


def fetch_spreadsheet(n: int) -> List[str]:
    """Wikipedia 'List of' articles — tabular/structured data as plain text."""
    sess = _get_session()
    search_terms = [
        "List of countries by",
        "List of largest companies",
        "List of cities by",
        "Timeline of",
    ]
    titles: List[str] = []
    for term in search_terms:
        try:
            r = sess.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": term,
                    "srnamespace": 0,
                    "srlimit": max(n // len(search_terms) + 5, 20),
                    "format": "json",
                },
                timeout=10,
            )
            for res in r.json()["query"]["search"]:
                if res["title"].startswith("List of") or res["title"].startswith("Timeline"):
                    titles.append(res["title"])
        except Exception:
            continue

    texts: List[str] = []
    for title in titles:
        if len(texts) >= n:
            break
        t = _wiki_extract(title)
        if t and len(t) >= MIN_TEXT_CHARS:
            texts.append(t)
    return texts[:n]


def fetch_other(n: int) -> List[str]:
    """AG News world/sports news — label 0 (World) and 1 (Sports), clearly non-domain."""
    try:
        from datasets import load_dataset
        texts: List[str] = []
        # Use test split (benchmark); label 0=World, 1=Sports — clearly non-domain
        ds = load_dataset("ag_news", split="test", streaming=True)
        for item in ds:
            if item.get("label") not in (0, 1):
                continue
            t = _clean(item.get("text", ""))
            if len(t) >= MIN_TEXT_CHARS:
                texts.append(t[:MAX_TEXT_CHARS])
            if len(texts) >= n:
                break
        return texts
    except Exception as e:
        print(f"  [WARN] other/ag_news: {e}")
        return []


# ---------------------------------------------------------------------------
# Fetcher registry
# ---------------------------------------------------------------------------
FETCHERS: Dict[str, callable] = {
    "medical":      fetch_medical,
    "legal":        fetch_legal,
    "contract":     fetch_contract,
    "financial":    fetch_financial,
    "email":        fetch_email,
    "technical":    fetch_technical,
    "report":       fetch_report,
    "resume":       fetch_resume,
    "receipt":      fetch_receipt,
    "invoice":      fetch_invoice,
    "form":         fetch_form,
    "letter":       fetch_letter,
    "presentation": fetch_presentation,
    "spreadsheet":  fetch_spreadsheet,
    "other":        fetch_other,
}


# ---------------------------------------------------------------------------
# Data loading — sequential (avoids any HF/torch multiprocessing contention)
# ---------------------------------------------------------------------------
def load_all_data(min_samples: int) -> Dict[str, List[str]]:
    print(f"\nFetching data for {len(CATEGORY_ORDER)} categories ({min_samples} samples each)...")
    results: Dict[str, List[str]] = {}

    for cat in CATEGORY_ORDER:
        t0 = time.perf_counter()
        texts = FETCHERS[cat](min_samples)
        elapsed = time.perf_counter() - t0
        status = f"✓ {len(texts)} samples" if texts else "✗ 0 samples (skipped)"
        print(f"  {cat:<14} {status}  ({elapsed:.1f}s)")
        results[cat] = texts

    skipped = [c for c in CATEGORY_ORDER if not results.get(c)]
    if skipped:
        print(f"\n  [WARN] No data for: {', '.join(skipped)}")

    return results


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model(model_path: str):
    try:
        from setfit import SetFitModel
        print(f"\nLoading SetFit model from: {model_path}")
        model = SetFitModel.from_pretrained(model_path)
        print("  Model loaded.")
        return model
    except ImportError:
        print("ERROR: setfit not installed. Run: pip install setfit")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Failed to load model from {model_path!r}: {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------
def run_predictions(model, categories_data: Dict[str, List[str]], batch_size: int = 32) -> Dict:
    """Flatten all texts, run batch predictions, return raw results."""
    all_texts: List[str] = []
    all_true: List[str] = []
    for cat in CATEGORY_ORDER:
        texts = categories_data.get(cat, [])
        all_texts.extend(texts)
        all_true.extend([cat] * len(texts))

    if not all_texts:
        print("ERROR: No data loaded for any category.")
        sys.exit(1)

    print(f"\nRunning predictions on {len(all_texts)} samples (batch_size={batch_size})...")
    t0 = time.perf_counter()
    all_preds: List[str] = []
    for i in range(0, len(all_texts), batch_size):
        batch = all_texts[i : i + batch_size]
        preds = model.predict(batch)
        all_preds.extend(str(p) for p in preds)
        done = min(i + batch_size, len(all_texts))
        print(f"  {done}/{len(all_texts)}", end="\r")
    elapsed = time.perf_counter() - t0
    print(f"  {len(all_texts)}/{len(all_texts)} — done in {elapsed:.1f}s ({elapsed/len(all_texts)*1000:.1f}ms/sample)")

    return {
        "true_labels": all_true,
        "pred_labels": all_preds,
        "elapsed_s": elapsed,
        "n_samples": len(all_texts),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(true_labels: List[str], pred_labels: List[str]) -> Dict:
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    labels = [c for c in CATEGORY_ORDER if c in set(true_labels)]
    report = classification_report(
        true_labels, pred_labels,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(true_labels, pred_labels, labels=labels).tolist()
    return {
        "labels": labels,
        "report": report,
        "confusion_matrix": cm,
        "accuracy": accuracy_score(true_labels, pred_labels),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
def _f1_color(f: float) -> str:
    if f >= 0.80:
        return "#16a34a"
    if f >= 0.60:
        return "#d97706"
    return "#dc2626"


def generate_html(metrics: Dict, categories_data: Dict, run_meta: Dict) -> str:
    labels   = metrics["labels"]
    report   = metrics["report"]
    cm       = metrics["confusion_matrix"]
    macro_f1 = metrics["macro_f1"]
    wt_f1    = metrics["weighted_f1"]
    accuracy = metrics["accuracy"]
    n_samples   = run_meta["n_samples"]
    elapsed_s   = run_meta["elapsed_s"]
    model_path  = run_meta["model_path"]
    timestamp   = run_meta["timestamp"]

    verdict_pass  = macro_f1 >= PASS_THRESHOLD
    verdict_color = "#16a34a" if verdict_pass else "#dc2626"
    verdict_icon  = "✅" if verdict_pass else "⚠️"
    verdict_op    = "≥" if verdict_pass else "<"
    verdict_msg   = (
        f"{verdict_icon} {'PASS' if verdict_pass else 'RETRAIN NEEDED'} — "
        f"Macro F1 {macro_f1:.3f} {verdict_op} {PASS_THRESHOLD}"
    )

    cat_rows = ""
    for label in labels:
        r   = report.get(label, {})
        f1  = r.get("f1-score", 0.0)
        p   = r.get("precision", 0.0)
        rec = r.get("recall", 0.0)
        sup = int(r.get("support", 0))
        fetched = len(categories_data.get(label, []))
        color = _f1_color(f1)
        src = DATA_SOURCES.get(label, "—")
        cat_rows += (
            f"<tr>"
            f"<td><b>{label}</b></td>"
            f"<td style='color:{color};font-weight:700'>{f1:.3f}</td>"
            f"<td>{p:.3f}</td><td>{rec:.3f}</td>"
            f"<td>{sup}</td><td style='color:#6b7280'>{fetched}</td>"
            f"<td style='font-size:12px;color:#6b7280'>{src}</td>"
            f"</tr>"
        )

    max_val = max((max(row) for row in cm), default=1) or 1
    cm_header = "<tr><th style='background:#f3f4f6'></th>" + "".join(
        f"<th style='writing-mode:vertical-lr;transform:rotate(180deg);padding:4px 6px;"
        f"font-size:11px;background:#f3f4f6'>{l}</th>"
        for l in labels
    ) + "</tr>"
    cm_rows = ""
    for i, row in enumerate(cm):
        cm_rows += f"<tr><td style='font-weight:600;background:#f3f4f6;padding:4px 8px;font-size:12px'>{labels[i]}</td>"
        for val in row:
            op = val / max_val
            bg = f"rgba(59,130,246,{op:.2f})" if val > 0 else "#fafafa"
            fg = "white" if op > 0.55 else "#111827"
            cm_rows += f"<td style='background:{bg};color:{fg};text-align:center;padding:4px 6px;font-size:12px'>{val}</td>"
        cm_rows += "</tr>"

    skipped = [c for c in CATEGORY_ORDER if not categories_data.get(c)]
    skipped_note = (
        f"<p style='color:#d97706;margin-top:12px'>⚠️ Skipped (no data fetched): {', '.join(skipped)}</p>"
        if skipped else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SetFit Benchmark — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  .verdict{{padding:14px 20px;border-radius:8px;background:{verdict_color}12;border:2px solid {verdict_color};font-size:19px;font-weight:700;color:{verdict_color};margin-bottom:24px}}
  .cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:28px}}
  .card{{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px;min-width:130px}}
  .cl{{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em}}
  .cv{{font-size:26px;font-weight:700;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:9px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
  .cm-wrap{{overflow-x:auto}}
  .cm-wrap table{{width:auto}}
</style>
</head>
<body>
<h1>SetFit Document Classifier Benchmark</h1>
<div class="meta">
  Model: <code>{model_path}</code> &nbsp;|&nbsp;
  {timestamp} &nbsp;|&nbsp;
  {n_samples} samples across {len(labels)} categories &nbsp;|&nbsp;
  {elapsed_s:.1f}s total &nbsp;|&nbsp;
  {elapsed_s / n_samples * 1000:.1f}ms/sample
</div>

<div class="verdict">{verdict_msg}</div>

<div class="cards">
  <div class="card"><div class="cl">Macro F1</div><div class="cv" style="color:{_f1_color(macro_f1)}">{macro_f1:.3f}</div></div>
  <div class="card"><div class="cl">Weighted F1</div><div class="cv" style="color:{_f1_color(wt_f1)}">{wt_f1:.3f}</div></div>
  <div class="card"><div class="cl">Accuracy</div><div class="cv" style="color:{_f1_color(accuracy)}">{accuracy:.3f}</div></div>
  <div class="card"><div class="cl">Samples</div><div class="cv">{n_samples}</div></div>
  <div class="card"><div class="cl">Categories</div><div class="cv">{len(labels)}</div></div>
  <div class="card"><div class="cl">ms/sample</div><div class="cv">{elapsed_s / n_samples * 1000:.0f}</div></div>
</div>

<h2>Per-Category Results</h2>
<p style="font-size:12px;color:#6b7280;margin-bottom:10px">
  Color: <span style="color:#16a34a;font-weight:600">green ≥ 0.80</span> &nbsp;
  <span style="color:#d97706;font-weight:600">amber ≥ 0.60</span> &nbsp;
  <span style="color:#dc2626;font-weight:600">red &lt; 0.60</span>
</p>
<table>
<thead><tr>
  <th>Category</th><th>F1</th><th>Precision</th><th>Recall</th>
  <th>Support</th><th>Fetched</th><th>Data Source</th>
</tr></thead>
<tbody>{cat_rows}</tbody>
</table>
{skipped_note}

<h2>Confusion Matrix (rows = true label, cols = predicted)</h2>
<div class="cm-wrap">
<table>{cm_header}{cm_rows}</table>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    _fix_torch_shm_perms()

    parser = argparse.ArgumentParser(description="Benchmark SetFit document classifier on public datasets")
    parser.add_argument("--model", default="models/doc_classifier",
                        help="Path to SetFit model (default: models/doc_classifier)")
    parser.add_argument("--min-samples", type=int, default=50,
                        help="Minimum samples per category to fetch (default: 50)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Prediction batch size (default: 32)")
    parser.add_argument("--no-open", action="store_true",
                        help="Do not open HTML report in browser")
    args = parser.parse_args()

    model_path = str(ROOT / args.model) if not os.path.isabs(args.model) else args.model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("SetFit Document Classifier Benchmark")
    print("=" * 60)
    print(f"Model:       {model_path}")
    print(f"Min samples: {args.min_samples} per category")
    print(f"Categories:  {len(CATEGORY_ORDER)}")

    # 1. Load data
    categories_data = load_all_data(args.min_samples)

    # 2. Load model
    model = load_model(model_path)

    # 3. Predict
    run_result = run_predictions(model, categories_data, batch_size=args.batch_size)

    # 4. Metrics
    metrics = compute_metrics(run_result["true_labels"], run_result["pred_labels"])

    # 5. Console summary
    macro_f1 = metrics["macro_f1"]
    verdict = "✅ PASS" if macro_f1 >= PASS_THRESHOLD else "⚠️  RETRAIN NEEDED"
    print(f"\n{'='*60}")
    print(f"Macro F1:    {macro_f1:.4f}   ({verdict})")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Samples:     {run_result['n_samples']}")
    print(f"{'='*60}")
    print("\nPer-category F1:")
    for label in metrics["labels"]:
        f1  = metrics["report"][label]["f1-score"]
        sup = int(metrics["report"][label]["support"])
        bar = "█" * int(f1 * 20)
        print(f"  {label:<14} {f1:.3f}  {bar:<20}  (n={sup})")

    print(f"\nVerdict: Macro F1 {macro_f1:.3f} — {verdict}")

    # 6. Save JSON
    json_path = str(ROOT / f"setfit_benchmark_{timestamp}.json")
    payload = {
        "timestamp": timestamp,
        "model_path": model_path,
        "min_samples": args.min_samples,
        "n_samples": run_result["n_samples"],
        "elapsed_s": run_result["elapsed_s"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "accuracy": metrics["accuracy"],
        "pass": macro_f1 >= PASS_THRESHOLD,
        "pass_threshold": PASS_THRESHOLD,
        "per_category": {
            label: {
                "f1": metrics["report"][label]["f1-score"],
                "precision": metrics["report"][label]["precision"],
                "recall": metrics["report"][label]["recall"],
                "support": int(metrics["report"][label]["support"]),
                "fetched": len(categories_data.get(label, [])),
                "source": DATA_SOURCES.get(label, ""),
            }
            for label in metrics["labels"]
        },
        "confusion_matrix": {
            "labels": metrics["labels"],
            "matrix": metrics["confusion_matrix"],
        },
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nJSON: {json_path}")

    # 7. Save HTML
    html_path = str(ROOT / f"setfit_benchmark_{timestamp}.html")
    run_meta = {
        "model_path": model_path,
        "timestamp": timestamp,
        "n_samples": run_result["n_samples"],
        "elapsed_s": run_result["elapsed_s"],
    }
    html = generate_html(metrics, categories_data, run_meta)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


if __name__ == "__main__":
    main()
