"""
Unified dataset loader combining SQuAD, MS MARCO, Natural Questions, and HotpotQA.
Downloads, caches, and prepares all datasets for RAGAS evaluation.
"""

from datasets import load_dataset
from typing import List, Dict, Any, Optional
import random
from enum import Enum
from app.platform.logging import get_logger

logger = get_logger(__name__)


class DatasetSource(str, Enum):
    """Available ground truth dataset sources."""
    SQUAD = "squad_v2"
    MS_MARCO = "ms_marco"
    NATURAL_QUESTIONS = "natural_questions"
    HOTPOT_QA = "hotpot_qa"
    ALL = "all"  # Combined


class UnifiedDatasetLoader:
    """
    Load and combine multiple benchmark datasets for comprehensive evaluation.

    Datasets included:
    - SQuAD v2: 100K+ Wikipedia Q&A (general knowledge)
    - MS MARCO: 1M+ Bing search queries (web search)
    - Natural Questions: 300K+ Google queries (real user questions)
    - HotpotQA: 113K+ multi-hop reasoning questions
    """

    def __init__(self):
        self.datasets = {}
        self._cache = {}

    def load_squad(self, split: str = "validation", limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Load SQuAD v2 dataset.

        Best for: General knowledge, Wikipedia-style questions
        """
        logger.info(f"Loading SQuAD v2 dataset (limit={limit})...")

        cache_key = f"squad_{split}_{limit}"
        if cache_key not in self.datasets:
            # Use HuggingFace split slicing to limit dataset size BEFORE downloading
            if limit:
                # Load enough samples to get diverse articles (validation[:2000] = 7 articles)
                fetch_size = max(limit * 10, 2000)
                self.datasets[cache_key] = load_dataset("rajpurkar/squad_v2", split=f"{split}[:{fetch_size}]")
            else:
                self.datasets[cache_key] = load_dataset("rajpurkar/squad_v2", split=split)

        dataset = self.datasets[cache_key]

        # Convert to RAGAS format
        qa_pairs = []
        for item in dataset:
            # Skip unanswerable questions
            if not item['answers']['text']:
                continue

            qa_pairs.append({
                "question": item['question'],
                "ground_truth": item['answers']['text'][0],
                "contexts": [item['context']],
                "source": "squad",
                "metadata": {
                    "title": item.get('title', 'Unknown'),
                    "answer_start": item['answers'].get('answer_start', [None])[0],
                },
            })

        logger.info(f"✅ Loaded {len(qa_pairs)} SQuAD samples")
        return qa_pairs

    def load_ms_marco(self, split: str = "train", limit: int = 1000) -> List[Dict[str, Any]]:
        """
        Load MS MARCO dataset.

        Best for: Web search queries, passage retrieval
        Note: Large dataset, using limit for performance
        """
        logger.info(f"Loading MS MARCO dataset (limit={limit})...")

        try:
            if "ms_marco" not in self.datasets:
                # Load MS MARCO v1.1 (easier to work with)
                self.datasets["ms_marco"] = load_dataset(
                    "ms_marco",
                    "v1.1",
                    split=f"{split}[:{limit}]"
                )

            dataset = self.datasets["ms_marco"]

            qa_pairs = []
            for item in dataset:
                # MS MARCO has passages and answers
                if item.get('answers') and item.get('passages'):
                    # Get relevant passages
                    relevant_passages = [
                        p for p in item['passages']['passage_text'][:3]  # Top 3
                        if p  # Filter empty
                    ]

                    if relevant_passages and item['answers']:
                        qa_pairs.append({
                            "question": item['query'],
                            "ground_truth": item['answers'][0] if isinstance(item['answers'], list) else item['answers'],
                            "contexts": relevant_passages,
                            "source": "ms_marco",
                            "metadata": {
                                "query_id": str(item.get('query_id', 'unknown')),
                            },
                        })

            logger.info(f"✅ Loaded {len(qa_pairs)} MS MARCO samples")
            return qa_pairs

        except Exception as e:
            logger.warning(f"Failed to load MS MARCO: {e}. Skipping.")
            return []

    def load_natural_questions(self, split: str = "validation", limit: int = 500) -> List[Dict[str, Any]]:
        """
        Load Natural Questions dataset.

        Best for: Real Google search queries, natural language questions
        """
        logger.info(f"Loading Natural Questions (limit={limit})...")

        try:
            if "nq" not in self.datasets:
                self.datasets["nq"] = load_dataset(
                    "natural_questions",
                    split=f"{split}[:{limit}]"
                )

            dataset = self.datasets["nq"]

            qa_pairs = []
            for item in dataset:
                # Extract short answer if available
                annotations = item.get('annotations', {})
                short_answers = annotations.get('short_answers', [])

                if short_answers and item.get('document', {}).get('tokens'):
                    # Get answer text from tokens
                    tokens = item['document']['tokens']
                    answer_start = short_answers[0]['start_token']
                    answer_end = short_answers[0]['end_token']
                    answer_text = ' '.join(tokens[answer_start:answer_end])

                    # Get context (paragraph around answer)
                    context_start = max(0, answer_start - 50)
                    context_end = min(len(tokens), answer_end + 50)
                    context = ' '.join(tokens[context_start:context_end])

                    qa_pairs.append({
                        "question": item['question']['text'],
                        "ground_truth": answer_text,
                        "contexts": [context],
                        "source": "natural_questions",
                        "metadata": {
                            "document_title": item['document'].get('title', 'Unknown'),
                        },
                    })

            logger.info(f"✅ Loaded {len(qa_pairs)} Natural Questions samples")
            return qa_pairs

        except Exception as e:
            logger.warning(f"Failed to load Natural Questions: {e}. Skipping.")
            return []

    def load_hotpot_qa(self, split: str = "validation", limit: int = 500) -> List[Dict[str, Any]]:
        """
        Load HotpotQA dataset.

        Best for: Multi-hop reasoning, complex questions
        """
        logger.info(f"Loading HotpotQA (limit={limit})...")

        try:
            if "hotpot" not in self.datasets:
                self.datasets["hotpot"] = load_dataset(
                    "hotpot_qa",
                    "fullwiki",
                    split=f"{split}[:{limit}]"
                )

            dataset = self.datasets["hotpot"]

            qa_pairs = []
            for item in dataset:
                # Get supporting facts as context
                contexts = []

                # Extract relevant paragraphs
                if 'context' in item:
                    for title, sentences in zip(
                        item['context']['title'],
                        item['context']['sentences']
                    ):
                        # Add full context from supporting documents
                        if sentences:
                            contexts.append(' '.join(sentences))

                if contexts:
                    qa_pairs.append({
                        "question": item['question'],
                        "ground_truth": item['answer'],
                        "contexts": contexts[:3],  # Top 3 contexts
                        "source": "hotpot_qa",
                        "metadata": {
                            "type": item.get('type', 'unknown'),  # bridge, comparison
                            "level": item.get('level', 'unknown'),  # easy, medium, hard
                        },
                    })

            logger.info(f"✅ Loaded {len(qa_pairs)} HotpotQA samples")
            return qa_pairs

        except Exception as e:
            logger.warning(f"Failed to load HotpotQA: {e}. Skipping.")
            return []

    def load_combined(
        self,
        sources: Optional[List[str]] = None,
        samples_per_source: int = 50,
        shuffle: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Load and combine multiple datasets.

        Args:
            sources: List of dataset sources to combine (default: squad only for safety)
            samples_per_source: Number of samples from each dataset
            shuffle: Whether to shuffle the combined dataset

        Returns:
            Combined list of Q&A pairs with ground truth
        """
        # Default to SQuAD only for initial run (fastest, most reliable)
        if sources is None:
            sources = ["squad_v2"]

        logger.info(f"Loading combined dataset from {len(sources)} sources...")

        all_pairs = []

        # Load from each source
        for source in sources:
            try:
                if source == "squad_v2":
                    # Load a wide slice and sample evenly across articles for diversity
                    pairs = self.load_squad(limit=samples_per_source)
                    # Group by article title, then take evenly from each
                    by_title = {}
                    for p in pairs:
                        t = p.get("metadata", {}).get("title", "Unknown")
                        by_title.setdefault(t, []).append(p)
                    # Round-robin sample across articles
                    sampled = []
                    per_article = max(1, samples_per_source // len(by_title)) if by_title else samples_per_source
                    for title, article_pairs in by_title.items():
                        sampled.extend(article_pairs[:per_article])
                    all_pairs.extend(sampled[:samples_per_source])

                elif source == "ms_marco":
                    pairs = self.load_ms_marco(limit=samples_per_source * 2)
                    if pairs:
                        all_pairs.extend(random.sample(pairs, min(samples_per_source, len(pairs))))

                elif source == "natural_questions":
                    pairs = self.load_natural_questions(limit=samples_per_source * 2)
                    if pairs:
                        all_pairs.extend(random.sample(pairs, min(samples_per_source, len(pairs))))

                elif source == "hotpot_qa":
                    pairs = self.load_hotpot_qa(limit=samples_per_source * 2)
                    if pairs:
                        all_pairs.extend(random.sample(pairs, min(samples_per_source, len(pairs))))

            except Exception as e:
                logger.error(f"Failed to load {source}: {e}")
                continue

        # NOTE: Disabled shuffling to maintain sample order for context matching
        # if shuffle:
        #     random.shuffle(all_pairs)

        logger.info(f"✅ Combined dataset ready: {len(all_pairs)} total samples")
        if all_pairs:
            source_counts = {}
            for p in all_pairs:
                src = p.get('source', 'unknown')
                source_counts[src] = source_counts.get(src, 0) + 1

            logger.info(f"   Breakdown by source:")
            for src, count in source_counts.items():
                logger.info(f"   - {src}: {count} samples")

        return all_pairs
