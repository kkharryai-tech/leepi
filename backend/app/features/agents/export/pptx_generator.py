"""Backward-compatibility shim — PptxGenerator re-exported from platform.

The PPTX generator has been moved to ``app.platform.export.pptx_exporter``.
This module re-exports PptxExporter under the old name so existing imports
continue to work.
"""

from app.platform.export.pptx_exporter import PptxExporter as PptxGenerator

__all__ = ["PptxGenerator"]
