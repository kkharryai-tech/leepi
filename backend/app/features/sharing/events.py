"""
Domain events for the sharing module.

Events emitted during folder sharing operations.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FolderShared:
    """Event emitted when a folder is shared with a user."""
    folder_id: str
    folder_name: str
    shared_with_user_id: str
    shared_with_email: str
    permission: str
    shared_by_user_id: str
    shared_by_email: str
    org_id: str


@dataclass
class FolderShareUpdated:
    """Event emitted when a folder share permission is updated."""
    folder_id: str
    folder_name: str
    user_id: str
    user_email: str
    old_permission: str
    new_permission: str
    updated_by_id: str
    updated_by_email: str
    org_id: str


@dataclass
class FolderShareRevoked:
    """Event emitted when a folder share is revoked."""
    folder_id: str
    folder_name: str
    revoked_user_id: str
    revoked_user_email: str
    revoked_by_id: str
    revoked_by_email: str
    org_id: str


@dataclass
class FolderCreated:
    """Event emitted when a folder is created."""
    folder_id: str
    name: str
    parent_id: Optional[str]
    owner_id: str
    owner_email: str
    org_id: str


@dataclass
class FolderMoved:
    """Event emitted when a folder is moved."""
    folder_id: str
    name: str
    old_parent_id: Optional[str]
    new_parent_id: Optional[str]
    user_id: str
    user_email: str
    org_id: str


@dataclass
class FolderDeleted:
    """Event emitted when a folder is deleted."""
    folder_id: str
    name: str
    user_id: str
    user_email: str
    org_id: str


@dataclass
class DocumentMoved:
    """Event emitted when a document is moved to a different folder."""
    document_id: str
    document_title: str
    old_folder_id: Optional[str]
    new_folder_id: str
    user_id: str
    user_email: str
    org_id: str
