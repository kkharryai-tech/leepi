"""
Pydantic schemas for the sharing module.

Request and response schemas for folder sharing operations.
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


class ShareFolderRequest(BaseModel):
    """Request to share a folder with a user."""
    user_id: str = Field(..., description="User ID to share with")
    permission: str = Field(
        "viewer",
        pattern="^(viewer|editor)$",
        description="Permission level: 'viewer' or 'editor'"
    )


class UpdateShareRequest(BaseModel):
    """Request to update a folder share permission."""
    permission: str = Field(
        ...,
        pattern="^(viewer|editor)$",
        description="New permission level: 'viewer' or 'editor'"
    )


class FolderShareResponse(BaseModel):
    """Response for a single folder share."""
    id: str
    folder_id: str
    folder_name: str
    shared_with_user_id: str
    shared_with_email: str
    shared_with_name: Optional[str] = None
    shared_by_user_id: Optional[str] = None
    shared_by_email: Optional[str] = None
    permission: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class SharedWithMeResponse(BaseModel):
    """Response for a folder shared with the current user."""
    id: str
    folder_id: str
    folder_name: str
    folder_description: Optional[str] = None
    folder_path: str
    owner_id: str
    owner_email: str
    owner_name: Optional[str] = None
    permission: str
    shared_at: datetime
    document_count: int

    class Config:
        from_attributes = True


class FolderSharesListResponse(BaseModel):
    """Response for listing all shares of a folder."""
    shares: List[FolderShareResponse]
    total: int


class ShareStatsResponse(BaseModel):
    """Response for share statistics."""
    total_shares: int
    viewer_count: int
    editor_count: int


# Folder hierarchy schemas (for folder management)

class FolderTreeNode(BaseModel):
    """A node in the folder tree."""
    id: str
    name: str
    description: Optional[str] = None
    color: Optional[str] = None
    icon: Optional[str] = None
    folder_type: str
    parent_id: Optional[str] = None
    path: str
    depth: int
    document_count: int
    children: List["FolderTreeNode"] = []
    is_shared: bool = False
    permission: Optional[str] = None  # For shared folders

    class Config:
        from_attributes = True


# Enable self-referencing for FolderTreeNode.children
FolderTreeNode.model_rebuild()


class CreateFolderRequest(BaseModel):
    """Request to create a new folder."""
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    color: Optional[str] = Field(None, pattern="^#[0-9A-Fa-f]{6}$")
    icon: Optional[str] = None
    parent_id: Optional[str] = None  # None for root folder


class UpdateFolderRequest(BaseModel):
    """Request to update a folder."""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    color: Optional[str] = Field(None, pattern="^#[0-9A-Fa-f]{6}$")
    icon: Optional[str] = None


class MoveFolderRequest(BaseModel):
    """Request to move a folder to a new parent."""
    new_parent_id: Optional[str] = None  # None moves to root


class MoveDocumentRequest(BaseModel):
    """Request to move a document to a folder."""
    folder_id: str = Field(..., description="Target folder ID")


class FolderBreadcrumb(BaseModel):
    """A breadcrumb item for folder navigation."""
    id: str
    name: str

    class Config:
        from_attributes = True


class FolderResponse(BaseModel):
    """Response for a single folder."""
    id: str
    name: str
    description: Optional[str] = None
    color: Optional[str] = None
    icon: Optional[str] = None
    folder_type: str
    parent_id: Optional[str] = None
    owner_id: Optional[str] = None
    path: str
    depth: int
    document_count: int
    is_default: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
