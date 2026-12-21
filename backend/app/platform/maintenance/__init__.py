"""Nightly DB maintenance module for Leepi.ai.

Provides automated retention enforcement and soft-deleted document purging
via Celery Beat scheduled tasks. Designed for expansion to enrichment
pipeline and other background compute tasks.
"""
