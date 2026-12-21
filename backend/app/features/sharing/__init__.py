"""
Sharing module for folder sharing functionality.

Provides:
- FolderShare model for tracking folder shares
- Sharing service for share management
- API endpoints for sharing operations
"""

from app.features.sharing.models import FolderShare, SharePermission

__all__ = ["FolderShare", "SharePermission"]
