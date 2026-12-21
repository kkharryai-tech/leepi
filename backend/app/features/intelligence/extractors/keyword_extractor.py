"""
YAKE Hybrid keyword extraction for chunk enrichment.

Three-layer extraction: filtered NER entities → noun chunks → YAKE_Smart.
Replaces KeyBERT (33s/doc → ~5ms/doc). See KEYWORD_BENCHMARK.md.
"""

from typing import Any, Dict, List, Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)

# NER types to keep (high retrieval value). Skip: CARDINAL, MONEY, PERCENT, ORDINAL, QUANTITY, DATE, TIME
GOOD_NER_TYPES = {
    "organization", "person", "location", "product", "event",
    "work_of_art", "law", "nationality", "facility",
}

# Domain stopwords: generic terms that YAKE picks up but add no retrieval value
DOMAIN_STOPWORDS = {
    "box", "statement", "form", "line", "part", "total", "amount",
    "period", "page", "section", "item", "number", "report", "summary",
    "account", "date", "type", "information", "description",
}


class KeywordExtractor:
    """Extract keywords using YAKE Hybrid (NER + noun chunks + YAKE_Smart).

    On the Celery enrichment pipeline, NER entities and spaCy Doc are
    pre-computed by the NER step — passing them here costs zero extra time.
    """

    def __init__(self):
        self._extractor = None

    def _ensure_loaded(self):
        if self._extractor is not None:
            return
        try:
            import yake
            self._extractor = yake.KeywordExtractor(
                lan="en", n=3, top=40, dedupLim=0.4, windowsSize=2
            )
            logger.info("yake_keyword_extractor_loaded")
        except ImportError:
            logger.warning("yake_not_installed")
            self._extractor = None

    def extract(
        self,
        text: str,
        top_n: int = 5,
        ner_entities: Optional[Dict[str, List[str]]] = None,
        spacy_doc: Optional[Any] = None,
    ) -> List[str]:
        """Extract keywords using up to three layers.

        Args:
            text: Text to extract keywords from.
            top_n: Number of keywords to return.
            ner_entities: Pre-computed NER entities dict from SpacyNERAdapter.
            spacy_doc: Pre-computed spaCy Doc object (for noun chunks).
        """
        if not text or not text.strip():
            return []

        self._ensure_loaded()

        seen_lower: set = set()
        merged: List[str] = []

        # Layer 1: Filtered NER entities (highest precision)
        if ner_entities:
            for etype, values in ner_entities.items():
                if etype not in GOOD_NER_TYPES:
                    continue
                for val in values:
                    clean = val.strip()
                    if len(clean) > 2 and clean.lower() not in seen_lower:
                        seen_lower.add(clean.lower())
                        merged.append(clean)

        # Layer 2: Noun chunks (grammatically valid phrases)
        if spacy_doc is not None:
            try:
                for chunk in spacy_doc.noun_chunks:
                    has_noun = any(t.pos_ in {"NOUN", "PROPN"} for t in chunk)
                    if not has_noun:
                        continue
                    clean = chunk.text.strip()
                    for prefix in ("the ", "a ", "an ", "its ", "this ", "that ", "The "):
                        if clean.startswith(prefix):
                            clean = clean[len(prefix):]
                            break
                    if (len(clean) > 3
                            and clean.lower() not in seen_lower
                            and clean.lower() not in DOMAIN_STOPWORDS):
                        cleaned_num = clean.replace(".", "").replace(",", "").replace("$", "").replace("-", "")
                        if cleaned_num.isdigit():
                            continue
                        seen_lower.add(clean.lower())
                        merged.append(clean)
            except Exception:
                pass  # graceful if doc doesn't support noun_chunks

        # Layer 3: YAKE_Smart fill (statistical coverage)
        if self._extractor is not None:
            try:
                kws = self._extractor.extract_keywords(text)
                for kw, _score in kws:
                    words = kw.lower().split()
                    meaningful = [
                        w for w in words
                        if w not in DOMAIN_STOPWORDS
                        and not w.replace(".", "").replace(",", "").isdigit()
                    ]
                    if len(meaningful) >= 1 and kw.lower() not in seen_lower:
                        is_substring = any(kw.lower() in existing for existing in seen_lower)
                        if not is_substring:
                            seen_lower.add(kw.lower())
                            merged.append(kw)
                    if len(merged) >= top_n * 2:
                        break
            except Exception as e:
                logger.error(f"yake_extraction_failed error={e}")

        return merged[:top_n]

    def extract_batch(
        self,
        texts: List[str],
        top_n: int = 5,
        ner_entities_list: Optional[List[Dict[str, List[str]]]] = None,
        spacy_docs: Optional[List[Any]] = None,
    ) -> List[List[str]]:
        """Extract keywords from multiple texts.

        Args:
            texts: List of texts to extract keywords from.
            top_n: Number of keywords per text.
            ner_entities_list: Pre-computed NER entities per text.
            spacy_docs: Pre-computed spaCy Doc objects per text.
        """
        if not texts:
            return []

        results = []
        for i, text in enumerate(texts):
            ner_ents = ner_entities_list[i] if ner_entities_list and i < len(ner_entities_list) else None
            doc = spacy_docs[i] if spacy_docs and i < len(spacy_docs) else None
            results.append(self.extract(text, top_n=top_n, ner_entities=ner_ents, spacy_doc=doc))

        logger.info(
            "yake_batch_extraction_complete",
            text_count=len(texts),
            total_keywords=sum(len(r) for r in results),
        )
        return results
