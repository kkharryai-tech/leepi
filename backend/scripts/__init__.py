"""
Data ingestion scripts for the RAG chatbot.

This package provides scripts to download and ingest data from various free sources:
- Project Gutenberg (classic literature)
- Wikipedia (general knowledge articles)
- arXiv (academic research papers)
- Technical documentation (GitHub repos, ReadTheDocs)
"""

from .base_ingester import BaseIngester

__all__ = ["BaseIngester"]
