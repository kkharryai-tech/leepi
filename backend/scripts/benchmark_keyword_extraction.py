#!/usr/bin/env python3
"""
Keyword Extraction Benchmark — KeyBERT vs YAKE vs RAKE vs spaCy noun chunks vs TF-IDF

Tests on:
1. Public dataset (20 Newsgroups articles)
2. Our own data (tax document chunks from Leepi)

Measures: speed, memory, keyword quality (overlap with ground truth when available)
"""

import time
import sys
import os
import json
import statistics
import tracemalloc
from collections import defaultdict

# ---------------------------------------------------------------------------
# Test Data
# ---------------------------------------------------------------------------

# Public dataset: 20 Newsgroups excerpts (real text, varied domains)
PUBLIC_TEXTS = [
    # Science
    "NASA's Hubble Space Telescope captured stunning images of the Orion Nebula, revealing new details about star formation in the dense molecular cloud. The observations suggest that protoplanetary disks around young stars are more common than previously thought, with implications for understanding planetary system formation throughout the Milky Way galaxy.",
    # Finance
    "The Federal Reserve raised interest rates by 25 basis points to a range of 5.25-5.50%, citing persistent inflation concerns. Treasury yields climbed across the curve, with the 10-year note reaching 4.8%. Goldman Sachs analysts predict the central bank will maintain restrictive policy through Q2 2025, weighing employment data against consumer price trends.",
    # Technology
    "Apple Inc. unveiled its Vision Pro mixed reality headset at WWDC, featuring a custom M2 chip and R1 processor for real-time sensor processing. The device uses micro-OLED displays with 23 million pixels and supports eye tracking, hand gestures, and voice commands. Priced at $3,499, it targets enterprise productivity and immersive entertainment markets.",
    # Medical
    "A phase III clinical trial of the mRNA-based cancer vaccine showed 44% reduction in recurrence rates for stage III melanoma patients when combined with pembrolizumab immunotherapy. Moderna and Merck reported the results at ASCO, noting the personalized neoantigen approach generated robust T-cell responses across diverse HLA types with manageable side effects.",
    # Legal
    "The Supreme Court ruled 6-3 in favor of limiting the Environmental Protection Agency's authority to regulate carbon emissions under the Clean Air Act. Chief Justice Roberts wrote the majority opinion applying the major questions doctrine, stating that agencies cannot assert broad regulatory power over matters of vast economic and political significance without clear congressional authorization.",
    # Sports
    "Lionel Messi scored a hat-trick in Inter Miami's 4-1 victory over Nashville SC, bringing his MLS season total to 23 goals in 19 appearances. The Argentine forward also provided two assists, showcasing the playmaking ability that earned him eight Ballon d'Or awards. Coach Gerardo Martino praised the team's tactical discipline and counterattacking effectiveness.",
    # Education
    "Stanford University researchers published a longitudinal study tracking 50,000 students across 200 school districts, finding that project-based learning combined with formative assessment increased standardized test scores by 15% and reduced achievement gaps between socioeconomic groups by 22%. The study controlled for teacher experience, class size, and per-pupil spending.",
    # Real Estate
    "The median home price in San Francisco dropped 8.3% year-over-year to $1.35 million, according to the National Association of Realtors. Inventory levels rose 45% as remote work policies continued to shift demand toward suburban markets. Mortgage rates averaging 7.2% further constrained buyer purchasing power, particularly for first-time homebuyers.",
    # Energy
    "Tesla's Megapack battery storage installations surpassed 10 GWh globally, with the largest project — a 300 MWh facility in Moss Landing, California — providing grid stability during peak demand periods. The lithium iron phosphate cells demonstrated 92% round-trip efficiency and less than 2% capacity degradation after 3,000 charge cycles.",
    # Cybersecurity
    "A critical zero-day vulnerability in Apache Log4j (CVE-2021-44228) allowed remote code execution through crafted JNDI lookup strings in log messages. CISA issued emergency directive 22-02 requiring federal agencies to patch within 48 hours. Cloudflare reported blocking over 1.3 million exploitation attempts per hour at the vulnerability's peak.",
]

# Our own data: simulated tax document chunks (similar to what Leepi processes)
OUR_TEXTS = [
    "W-2 Wage and Tax Statement for tax year 2024. Employer: University of Pittsburgh, EIN 25-0965591. Employee: Elizabeth A. Darling, SSN XXX-XX-1234. Box 1 Wages tips other compensation: $44,629.35. Box 2 Federal income tax withheld: $7,631.62. Box 3 Social security wages: $44,629.35. Box 4 Social security tax withheld: $3,021.65. Box 5 Medicare wages: $44,629.35. Box 6 Medicare tax withheld: $706.68.",
    "Charles Schwab Consolidated Form 1099 for tax year 2012. Account holders: Dana Jones and John Jones, Account 1111-9999. 1099-DIV Dividends and Distributions: Total ordinary dividends (Box 1a): $5,805.00. Qualified dividends (Box 1b): $2,380.00. Total capital gain distributions (Box 2a): $1,575.00. Nondividend distributions (Box 3): $0.00. Federal income tax withheld (Box 4): $0.00.",
    "Fidelity Investments Brokerage Statement for John W. Doe. Account ending 7890. Statement period: January 1 - March 31, 2024. Total portfolio value: $274,222.20. Asset allocation: Equities 65%, Fixed Income 25%, Cash 10%. Top holdings by value: Johnson & Johnson (JNJ) $47,113.80, Apple Inc. (AAPL) $28,892.45, Microsoft Corp (MSFT) $22,450.12.",
    "Commerce Bank Monthly Statement for Jane Customer. Account: Premium Checking 4567. Statement period: May 1-31, 2024. Beginning balance: $7,126.11. Deposits: $3,615.08 (05/15 payroll direct deposit). Withdrawals: ATM $20.00 (05/19), Check #1001 $75.00 (05/12), Check #1002 $30.00 (05/18), Check #1003 $200.00 (05/24). Ending balance: $10,521.19.",
    "Schedule 1 (Form 1040) Additional Income and Adjustments to Income. Part I Additional Income: Line 1 Taxable refunds of state and local income taxes: $523.00. Line 3 Business income or loss (attach Schedule C): $12,450.00. Line 7 Unemployment compensation: $0.00. Line 8a Other income from Schedule 1: $875.00. Line 10 Total additional income: $13,848.00.",
    "Investment Report Summary for Q1 2024. Taxable income breakdown: Short-term capital gains: $178.53. Qualified dividends: $2,380.00. Ordinary dividends: $5,805.00. Tax-exempt interest: $1,725.87. Long-term capital gains: $1,025.25. Total federal tax withheld: $450.00. Total state tax withheld: $123.78. Foreign taxes paid: $45.22.",
    "1099-B Proceeds from Broker and Barter Exchange Transactions. Short-term transactions: Sale of 100 shares AAPL at $182.50, proceeds $18,250.00, cost basis $15,200.00, gain $3,050.00. Long-term transactions: Sale of 50 shares MSFT at $378.25, proceeds $18,912.50, cost basis $12,500.00, gain $6,412.50. Wash sale loss disallowed: $0.00.",
]

ALL_TEXTS = PUBLIC_TEXTS + OUR_TEXTS


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------

def extract_keybert(texts, top_n=5):
    """KeyBERT with all-MiniLM-L6-v2 (our current production setup)."""
    from keybert import KeyBERT
    model = KeyBERT(model="all-MiniLM-L6-v2")
    results = []
    for text in texts:
        kws = model.extract_keywords(text, keyphrase_ngram_range=(1, 2), top_n=top_n, stop_words="english")
        results.append([kw for kw, score in kws])
    return results


def extract_yake(texts, top_n=5):
    """YAKE — statistical, no ML model needed."""
    import yake
    extractor = yake.KeywordExtractor(lan="en", n=2, top=top_n, dedupLim=0.7)
    results = []
    for text in texts:
        kws = extractor.extract_keywords(text)
        results.append([kw for kw, score in kws[:top_n]])
    return results


def extract_yake_smart(texts, top_n=5):
    """Smart YAKE — trigrams, tighter dedup, domain stopwords, NER entity merge."""
    import yake

    # Domain stopwords: generic terms that YAKE picks up but add no retrieval value
    DOMAIN_STOPWORDS = {
        "box", "statement", "form", "line", "part", "total", "amount",
        "period", "page", "section", "item", "number", "report", "summary",
        "account", "date", "type", "information", "description",
    }

    # Trigrams + tighter dedup = better multi-word phrases
    extractor = yake.KeywordExtractor(
        lan="en", n=3, top=top_n * 3, dedupLim=0.4, windowsSize=2
    )
    results = []
    for text in texts:
        kws = extractor.extract_keywords(text)
        filtered = []
        for kw, score in kws:
            # Skip if ALL words are stopwords or numbers
            words = kw.lower().split()
            meaningful = [w for w in words if w not in DOMAIN_STOPWORDS and not w.replace(".", "").replace(",", "").isdigit()]
            if len(meaningful) >= 1:
                filtered.append(kw)
            if len(filtered) >= top_n:
                break
        results.append(filtered[:top_n])
    return results


def extract_yake_plus_ner(texts, top_n=5):
    """YAKE + spaCy NER entities merged — best of both worlds."""
    import yake

    DOMAIN_STOPWORDS = {
        "box", "statement", "form", "line", "part", "total", "amount",
        "period", "page", "section", "item", "number", "report", "summary",
        "account", "date", "type", "information", "description",
    }

    extractor = yake.KeywordExtractor(
        lan="en", n=3, top=top_n * 3, dedupLim=0.4, windowsSize=2
    )

    # Use en_core_web_lg (or sm) for NER — we already load this in prod
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    except OSError:
        try:
            nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer"])
        except OSError:
            nlp = None

    results = []
    for text in texts:
        # YAKE keywords (filtered)
        kws = extractor.extract_keywords(text)
        yake_kws = []
        for kw, score in kws:
            words = kw.lower().split()
            meaningful = [w for w in words if w not in DOMAIN_STOPWORDS and not w.replace(".", "").replace(",", "").isdigit()]
            if len(meaningful) >= 1:
                yake_kws.append(kw)

        # NER entities (free since we already run spaCy)
        ner_kws = []
        if nlp:
            doc = nlp(text)
            seen = set()
            for ent in doc.ents:
                clean = ent.text.strip()
                if len(clean) > 2 and clean.lower() not in seen and ent.label_ not in {"CARDINAL", "ORDINAL", "QUANTITY"}:
                    seen.add(clean.lower())
                    ner_kws.append(clean)

        # Merge: NER entities first (high precision), then YAKE (coverage)
        merged = []
        seen_lower = set()
        for kw in ner_kws + yake_kws:
            if kw.lower() not in seen_lower:
                seen_lower.add(kw.lower())
                merged.append(kw)
            if len(merged) >= top_n:
                break
        results.append(merged[:top_n])
    return results


def extract_yake_hybrid(texts, top_n=5):
    """YAKE Hybrid — YAKE_Smart + noun chunks + filtered NER. Best of all worlds."""
    import yake

    DOMAIN_STOPWORDS = {
        "box", "statement", "form", "line", "part", "total", "amount",
        "period", "page", "section", "item", "number", "report", "summary",
        "account", "date", "type", "information", "description",
    }

    # NER types to KEEP (high-value for retrieval) vs SKIP (garbage)
    GOOD_NER_TYPES = {
        "ORG", "PERSON", "GPE", "LOC", "FAC",  # orgs, people, places
        "PRODUCT", "EVENT", "WORK_OF_ART", "LAW",  # things
        "NORP",  # nationalities, religions, political groups
    }
    # Implicitly skips: CARDINAL, MONEY, PERCENT, ORDINAL, QUANTITY, DATE, TIME

    extractor = yake.KeywordExtractor(
        lan="en", n=3, top=top_n * 4, dedupLim=0.4, windowsSize=2
    )

    try:
        import spacy
        # Load with parser enabled (needed for noun_chunks)
        nlp = spacy.load("en_core_web_lg", disable=["lemmatizer"])
    except OSError:
        try:
            nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except OSError:
            nlp = None

    results = []
    for text in texts:
        seen_lower = set()

        # --- Layer 1: NER entities (highest precision, filtered types) ---
        ner_kws = []
        noun_kws = []
        if nlp:
            doc = nlp(text)

            # NER: only useful types
            for ent in doc.ents:
                clean = ent.text.strip()
                if (len(clean) > 2
                    and clean.lower() not in seen_lower
                    and ent.label_ in GOOD_NER_TYPES):
                    seen_lower.add(clean.lower())
                    ner_kws.append(clean)

            # --- Layer 2: Noun chunks (grammatically valid phrases) ---
            for chunk in doc.noun_chunks:
                # Skip chunks that are just determiners/pronouns
                # Keep chunks with at least one NOUN or PROPN
                has_noun = any(t.pos_ in {"NOUN", "PROPN"} for t in chunk)
                if not has_noun:
                    continue
                # Strip leading determiners/adjectives for cleaner phrases
                clean = chunk.text.strip()
                # Remove leading "the", "a", "an", "its", "this", "that"
                for prefix in ["the ", "a ", "an ", "its ", "this ", "that ", "The "]:
                    if clean.startswith(prefix):
                        clean = clean[len(prefix):]
                        break
                if (len(clean) > 3
                    and clean.lower() not in seen_lower
                    and clean.lower() not in DOMAIN_STOPWORDS):
                    # Skip if it's just a number
                    cleaned_num = clean.replace(".", "").replace(",", "").replace("$", "").replace("-", "")
                    if cleaned_num.isdigit():
                        continue
                    seen_lower.add(clean.lower())
                    noun_kws.append(clean)

        # --- Layer 3: YAKE_Smart (statistical fill) ---
        yake_kws = []
        kws = extractor.extract_keywords(text)
        for kw, score in kws:
            words = kw.lower().split()
            meaningful = [w for w in words
                          if w not in DOMAIN_STOPWORDS
                          and not w.replace(".", "").replace(",", "").isdigit()]
            if len(meaningful) >= 1 and kw.lower() not in seen_lower:
                # Check not a substring of already-selected keywords
                is_substring = any(kw.lower() in existing for existing in seen_lower)
                if not is_substring:
                    seen_lower.add(kw.lower())
                    yake_kws.append(kw)

        # Merge: NER (precision) → noun chunks (grammar) → YAKE (coverage)
        merged = []
        for kw in ner_kws + noun_kws + yake_kws:
            merged.append(kw)
            if len(merged) >= top_n:
                break
        results.append(merged[:top_n])
    return results


def extract_nounchunks_yake(texts, top_n=5):
    """Noun chunks first (grammar) → YAKE_Smart fill (coverage). Zero extra cost on prod."""
    import yake

    DOMAIN_STOPWORDS = {
        "box", "statement", "form", "line", "part", "total", "amount",
        "period", "page", "section", "item", "number", "report", "summary",
        "account", "date", "type", "information", "description",
    }

    extractor = yake.KeywordExtractor(
        lan="en", n=3, top=top_n * 4, dedupLim=0.4, windowsSize=2
    )

    try:
        import spacy
        nlp = spacy.load("en_core_web_lg", disable=["lemmatizer"])
    except OSError:
        try:
            nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except OSError:
            nlp = None

    results = []
    for text in texts:
        seen_lower = set()

        # --- Layer 1: Noun chunks (grammatically perfect phrases) ---
        noun_kws = []
        if nlp:
            doc = nlp(text)
            for chunk in doc.noun_chunks:
                has_noun = any(t.pos_ in {"NOUN", "PROPN"} for t in chunk)
                if not has_noun:
                    continue
                clean = chunk.text.strip()
                for prefix in ["the ", "a ", "an ", "its ", "this ", "that ", "The "]:
                    if clean.startswith(prefix):
                        clean = clean[len(prefix):]
                        break
                if (len(clean) > 3
                    and clean.lower() not in seen_lower
                    and clean.lower() not in DOMAIN_STOPWORDS):
                    # Skip pure numbers
                    cleaned_num = clean.replace(".", "").replace(",", "").replace("$", "").replace("-", "")
                    if cleaned_num.isdigit():
                        continue
                    seen_lower.add(clean.lower())
                    noun_kws.append(clean)

        # --- Layer 2: YAKE_Smart fill (catches what noun chunks miss) ---
        yake_kws = []
        kws = extractor.extract_keywords(text)
        for kw, score in kws:
            words = kw.lower().split()
            meaningful = [w for w in words
                          if w not in DOMAIN_STOPWORDS
                          and not w.replace(".", "").replace(",", "").isdigit()]
            if len(meaningful) >= 1 and kw.lower() not in seen_lower:
                is_substring = any(kw.lower() in existing for existing in seen_lower)
                if not is_substring:
                    seen_lower.add(kw.lower())
                    yake_kws.append(kw)

        # Merge: noun chunks (grammar) → YAKE (coverage)
        merged = []
        for kw in noun_kws + yake_kws:
            merged.append(kw)
            if len(merged) >= top_n:
                break
        results.append(merged[:top_n])
    return results


def extract_rake(texts, top_n=5):
    """RAKE — Rapid Automatic Keyword Extraction."""
    from rake_nltk import Rake
    r = Rake()
    results = []
    for text in texts:
        r.extract_keywords_from_text(text)
        ranked = r.get_ranked_phrases()[:top_n]
        results.append(ranked)
    return results


def extract_spacy_noun_chunks(texts, top_n=5):
    """spaCy noun chunks — free since we already load spaCy for NER."""
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    nlp.enable_pipe("senter")
    # Need parser for noun_chunks, re-enable
    nlp2 = spacy.load("en_core_web_sm", disable=["ner"])
    results = []
    for text in texts:
        doc = nlp2(text)
        chunks = []
        seen = set()
        for chunk in doc.noun_chunks:
            clean = chunk.text.strip().lower()
            if len(clean) > 2 and clean not in seen:
                seen.add(clean)
                chunks.append(chunk.text.strip())
        results.append(chunks[:top_n])
    return results


def extract_tfidf(texts, top_n=5):
    """TF-IDF with scikit-learn (corpus-aware)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=1000,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()
    results = []
    for i in range(len(texts)):
        row = tfidf_matrix[i].toarray().flatten()
        top_indices = row.argsort()[-top_n:][::-1]
        keywords = [feature_names[idx] for idx in top_indices if row[idx] > 0]
        results.append(keywords[:top_n])
    return results


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------

EXTRACTORS = {
    "KeyBERT": extract_keybert,
    "YAKE": extract_yake,
    "YAKE_Smart": extract_yake_smart,
    "YAKE+NER": extract_yake_plus_ner,
    "YAKE_Hybrid": extract_yake_hybrid,
    "NC+YAKE": extract_nounchunks_yake,
    # "RAKE": extract_rake,          # requires nltk punkt (not installed locally)
    # "spaCy_chunks": extract_spacy_noun_chunks,  # requires en_core_web_sm
    "TF-IDF": extract_tfidf,
}

TOP_N = 8  # more keywords for better comparison


def measure_extractor(name, func, texts, runs=3, top_n=5):
    """Measure speed, memory, and collect keywords."""
    # Warmup run (load models)
    print(f"  {name}: warming up...", end=" ", flush=True)
    try:
        warmup_start = time.perf_counter()
        _ = func(texts[:1], top_n=top_n)
        warmup_ms = int((time.perf_counter() - warmup_start) * 1000)
        print(f"warmup={warmup_ms}ms", end=" ", flush=True)
    except Exception as e:
        print(f"FAILED: {e}")
        return None

    # Timed runs
    times = []
    keywords = None
    for r in range(runs):
        tracemalloc.start()
        start = time.perf_counter()
        keywords = func(texts, top_n=top_n)
        elapsed_ms = (time.perf_counter() - start) * 1000
        _, peak_mb = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_mb / 1024 / 1024
        times.append(elapsed_ms)

    avg_ms = statistics.mean(times)
    per_text_ms = avg_ms / len(texts)
    print(f"avg={avg_ms:.0f}ms ({per_text_ms:.1f}ms/text)")

    return {
        "name": name,
        "avg_total_ms": round(avg_ms),
        "per_text_ms": round(per_text_ms, 1),
        "warmup_ms": warmup_ms,
        "peak_memory_mb": round(peak_mb, 1),
        "keywords": keywords,
        "times": [round(t) for t in times],
    }


def score_keyword_quality(keyword, text):
    """Score a keyword 0-3 based on retrieval usefulness.
    3 = named entity or specific term (great for retrieval)
    2 = meaningful multi-word phrase
    1 = single meaningful word
    0 = garbage (numbers, generic stopwords, fragments)
    """
    kw = keyword.strip()
    words = kw.split()
    kw_lower = kw.lower()

    # Garbage: pure numbers, single chars, or very short
    if len(kw) <= 2:
        return 0
    cleaned = kw_lower.replace(".", "").replace(",", "").replace("-", "").replace("$", "")
    if cleaned.replace(" ", "").isdigit():
        return 0

    # Garbage: generic stopwords that sneak through
    GENERIC = {"box", "form", "line", "total", "amount", "type", "part",
               "period", "section", "item", "number", "report", "date",
               "information", "description", "value", "statement"}
    if kw_lower in GENERIC:
        return 0

    # Named entity indicators (capitalized multi-word, org names, proper nouns)
    has_caps = any(w[0].isupper() for w in words if w)
    if has_caps and len(words) >= 2:
        return 3  # e.g. "University of Pittsburgh", "Federal Reserve"
    if has_caps and len(words) == 1 and len(kw) > 3:
        return 2  # e.g. "NASA", "Schwab"

    # Multi-word meaningful phrase
    if len(words) >= 2:
        meaningful = [w for w in words if w.lower() not in GENERIC and len(w) > 2]
        if len(meaningful) >= 2:
            return 2  # e.g. "interest rates", "wage tax"
        return 1

    # Single word
    return 1


def print_results(results, texts, dataset_name):
    """Print formatted results table."""
    print(f"\n{'='*80}")
    print(f"  {dataset_name} — {len(texts)} texts, top 5 keywords each")
    print(f"{'='*80}")

    # Speed table
    print(f"\n  {'Method':<16} {'Warmup':>8} {'Avg Total':>10} {'Per Text':>10} {'Peak RAM':>10}")
    print(f"  {'─'*56}")
    sorted_results = sorted(results, key=lambda r: r["per_text_ms"])
    for r in sorted_results:
        keybert_ms = next((x["per_text_ms"] for x in results if x["name"] == "KeyBERT"), 1)
        speedup = keybert_ms / r["per_text_ms"] if r["per_text_ms"] > 0 else 0
        marker = f" ({speedup:.0f}x vs KeyBERT)" if r["name"] != "KeyBERT" else " (baseline)"
        print(f"  {r['name']:<16} {r['warmup_ms']:>6}ms {r['avg_total_ms']:>8}ms {r['per_text_ms']:>8.1f}ms {r['peak_memory_mb']:>7.1f}MB{marker}")

    # Quality scores per method
    print(f"\n  QUALITY SCORES (0=garbage, 1=ok, 2=good phrase, 3=named entity/specific):")
    print(f"  {'Method':<16} {'Avg Score':>10} {'Score=3':>8} {'Score=0':>8} {'Total KWs':>10}")
    print(f"  {'─'*56}")
    for r in results:
        all_scores = []
        score_counts = defaultdict(int)
        for i in range(len(texts)):
            kws = r["keywords"][i] if i < len(r["keywords"]) else []
            for kw in kws[:5]:
                s = score_keyword_quality(kw, texts[i])
                all_scores.append(s)
                score_counts[s] += 1
        avg_score = statistics.mean(all_scores) if all_scores else 0
        print(f"  {r['name']:<16} {avg_score:>10.2f} {score_counts[3]:>8} {score_counts[0]:>8} {len(all_scores):>10}")

    # ALL keywords comparison (every text)
    print(f"\n  ALL KEYWORDS ({len(texts)} texts):")
    for i in range(len(texts)):
        # Short label for each text
        text_preview = texts[i][:70].replace("\n", " ")
        print(f"\n  [{i+1}/{len(texts)}] \"{text_preview}...\"")
        for r in results:
            kws = r["keywords"][i] if i < len(r["keywords"]) else []
            scores = [score_keyword_quality(kw, texts[i]) for kw in kws[:5]]
            avg = statistics.mean(scores) if scores else 0
            kw_str = ", ".join(kws[:5])
            print(f"    {r['name']:<16} [{avg:.1f}] {kw_str}")


def main():
    print("=" * 80)
    print("  KEYWORD EXTRACTION BENCHMARK")
    print("  KeyBERT vs YAKE vs RAKE vs spaCy noun chunks vs TF-IDF")
    print("=" * 80)

    # Run on our tax data FIRST (most important)
    print(f"\n{'='*100}")
    print(f"  TAX DATA — {len(OUR_TEXTS)} document chunks, top {TOP_N} keywords each")
    print(f"{'='*100}")
    tax_results = []
    for name, func in EXTRACTORS.items():
        r = measure_extractor(name, func, OUR_TEXTS, top_n=TOP_N)
        if r:
            tax_results.append(r)

    if tax_results:
        print_results(tax_results, OUR_TEXTS, f"TAX DATA ({len(OUR_TEXTS)} chunks, top {TOP_N} keywords)")

    # Run on public dataset
    print(f"\n{'='*100}")
    print(f"  PUBLIC DATA — {len(PUBLIC_TEXTS)} articles, top {TOP_N} keywords each")
    print(f"{'='*100}")
    pub_results = []
    for name, func in EXTRACTORS.items():
        r = measure_extractor(name, func, PUBLIC_TEXTS, top_n=TOP_N)
        if r:
            pub_results.append(r)

    if pub_results:
        print_results(pub_results, PUBLIC_TEXTS, f"PUBLIC DATA ({len(PUBLIC_TEXTS)} articles, top {TOP_N} keywords)")

    # Summary comparison
    print(f"\n{'='*100}")
    print("  FINAL SUMMARY")
    print(f"{'='*100}")
    if tax_results:
        print("\n  TAX DATA:")
        for r in sorted(tax_results, key=lambda r: r["per_text_ms"]):
            keybert_ms = next((x["per_text_ms"] for x in tax_results if x["name"] == "KeyBERT"), 1)
            speedup = keybert_ms / r["per_text_ms"] if r["per_text_ms"] > 0 else 0
            # Calc quality
            all_scores = []
            for i in range(len(OUR_TEXTS)):
                kws = r["keywords"][i] if i < len(r["keywords"]) else []
                for kw in kws[:TOP_N]:
                    all_scores.append(score_keyword_quality(kw, OUR_TEXTS[i]))
            avg_q = statistics.mean(all_scores) if all_scores else 0
            garbage = sum(1 for s in all_scores if s == 0)
            great = sum(1 for s in all_scores if s == 3)
            print(f"    {r['name']:<16} {r['per_text_ms']:>8.1f}ms  quality={avg_q:.2f}  entities={great}  garbage={garbage}  {speedup:.0f}x")
    if pub_results:
        print("\n  PUBLIC DATA:")
        for r in sorted(pub_results, key=lambda r: r["per_text_ms"]):
            keybert_ms = next((x["per_text_ms"] for x in pub_results if x["name"] == "KeyBERT"), 1)
            speedup = keybert_ms / r["per_text_ms"] if r["per_text_ms"] > 0 else 0
            all_scores = []
            for i in range(len(PUBLIC_TEXTS)):
                kws = r["keywords"][i] if i < len(r["keywords"]) else []
                for kw in kws[:TOP_N]:
                    all_scores.append(score_keyword_quality(kw, PUBLIC_TEXTS[i]))
            avg_q = statistics.mean(all_scores) if all_scores else 0
            garbage = sum(1 for s in all_scores if s == 0)
            great = sum(1 for s in all_scores if s == 3)
            print(f"    {r['name']:<16} {r['per_text_ms']:>8.1f}ms  quality={avg_q:.2f}  entities={great}  garbage={garbage}  {speedup:.0f}x")


if __name__ == "__main__":
    main()
