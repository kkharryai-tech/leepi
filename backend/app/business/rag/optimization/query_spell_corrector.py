"""Query Spell Corrector for RAG pre-processing.

Uses pyspellchecker (Levenshtein distance with native transposition support)
to correct common typos in user queries before routing and retrieval.

Approach:
- Uses pyspellchecker's built-in 120K English word frequency dictionary
- For each query word not recognized, finds closest match via edit distance
- Configurable distance threshold (default: 2, handles transpositions natively)
- Domain terms are protected from correction

Pipeline position: Query → SpellCorrect (~10ms) → Rewrite → Route → ...
"""

import re
from typing import Dict, List, Optional, Set

from spellchecker import SpellChecker

from app.platform.logging import get_logger

logger = get_logger(__name__)


class QuerySpellCorrector:
    """Corrects common typos in user queries using pyspellchecker.

    Uses pyspellchecker's 120K English word frequency dictionary with
    Levenshtein distance (including transpositions) to identify and correct
    misspelled words. Domain terms can be added to prevent false corrections.

    Attributes:
        _spell: SpellChecker instance with configured edit distance.
        _domain_terms: Set of domain-specific terms to protect.
        _min_word_length: Minimum word length to attempt correction.
    """

    def __init__(
        self,
        domain_terms: Optional[Set[str]] = None,
        distance: int = 2,
        min_word_length: int = 3,
    ) -> None:
        """Initialize the spell corrector.

        Args:
            domain_terms: Extra domain-specific words to protect from correction.
            distance: Max Levenshtein edit distance for corrections (default: 2).
                1 = strict (fewer corrections), 2 = balanced, 3 = lenient.
            min_word_length: Minimum word length to attempt correction (default: 3).
        """
        self._spell = SpellChecker(distance=distance)
        self._domain_terms: Set[str] = set()
        self._min_word_length = min_word_length

        if domain_terms:
            self.add_domain_terms(domain_terms)

    def add_domain_terms(self, terms: Set[str]) -> None:
        """Add domain-specific terms that should never be corrected.

        Adds terms to both the domain set (for case-insensitive protection)
        and to pyspellchecker's word frequency dictionary so they're recognized
        as known words.

        Args:
            terms: Set of domain terms to protect.
        """
        self._domain_terms.update(terms)
        # Add lowercase forms to spellchecker's dictionary
        lower_terms = [t.lower() for t in terms]
        self._spell.word_frequency.load_words(lower_terms)

    def correct(self, query: str) -> str:
        """Correct typos in a query string.

        Args:
            query: User query (may contain typos).

        Returns:
            Corrected query string. Unchanged if no corrections needed.
        """
        if not query or not query.strip():
            return query

        result = self.correct_with_metadata(query)
        return result["corrected"]

    def correct_with_metadata(self, query: str) -> Dict:
        """Correct typos and return metadata about corrections made.

        Args:
            query: User query.

        Returns:
            Dict with keys: original, corrected, corrections (list of
            {original_word, corrected_word} dicts).
        """
        if not query or not query.strip():
            return {"original": query, "corrected": query, "corrections": []}

        words = query.split()
        corrected_words: List[str] = []
        corrections: List[Dict] = []

        for word in words:
            corrected = self._correct_word(word)
            corrected_words.append(corrected)
            if corrected != word:
                corrections.append({
                    "original_word": word,
                    "corrected_word": corrected,
                })

        corrected_query = " ".join(corrected_words)

        if corrections:
            logger.info(
                f"query_spell_corrected original={query!r} "
                f"corrected={corrected_query!r} "
                f"num_corrections={len(corrections)}"
            )

        return {
            "original": query,
            "corrected": corrected_query,
            "corrections": corrections,
        }

    def _correct_word(self, word: str) -> str:
        """Correct a single word.

        Strips punctuation for matching, preserves original case and
        punctuation in the output.

        Args:
            word: Single word (may include trailing punctuation).

        Returns:
            Corrected word, or original if no correction needed.
        """
        # Split trailing punctuation
        match = re.match(r"^(.*?)([?.!,;:'\"-]*)$", word)
        if not match:
            return word

        core = match.group(1)
        punctuation = match.group(2)

        # Skip short words, numbers, empty strings
        if len(core) < self._min_word_length:
            return word

        if core.isdigit():
            return word

        core_lower = core.lower()

        # Already a protected domain term (case-insensitive)
        if core_lower in {t.lower() for t in self._domain_terms}:
            return word

        # Check if word is known to pyspellchecker
        if core_lower in self._spell:
            return word

        # Find best correction via pyspellchecker
        corrected_core = self._spell.correction(core_lower)

        # No correction found (None = no match within edit distance)
        if corrected_core is None or corrected_core == core_lower:
            return word

        # Preserve original capitalization pattern
        if core[0].isupper() and len(core) > 1 and core[1:].islower():
            # Title case: "Thi" → "This"
            corrected_core = corrected_core.capitalize()
        elif core.isupper():
            # All caps: "THI" → "THIS"
            corrected_core = corrected_core.upper()
        # Otherwise lowercase (default from dictionary)

        return corrected_core + punctuation
