"""
Snapshot manager for handling snapshot creation and restoration.
"""

from typing import Optional, Dict, Any
from datetime import datetime

from app.features.timeline.models import DocumentSnapshot, DocumentVersion, SnapshotType
from app.features.timeline.repository import ISnapshotRepository, IVersionRepository


class SnapshotManager:
    """
    Manages snapshot operations including creation and restoration.
    """

    def __init__(
        self,
        snapshot_repo: ISnapshotRepository,
        version_repo: IVersionRepository,
    ):
        self.snapshot_repo = snapshot_repo
        self.version_repo = version_repo

    async def create_automatic_snapshot(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        reason: str = "automatic",
    ) -> Optional[DocumentSnapshot]:
        """
        Create an automatic snapshot (e.g., daily backup).

        Returns None if no current version exists.
        """
        current_version = await self.version_repo.get_current_version(
            document_id, org_id
        )
        if not current_version:
            return None

        # Generate automatic name
        timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M")
        name = f"Auto backup - {timestamp}"

        snapshot = DocumentSnapshot(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=current_version.id,
            name=name,
            description=f"Automatic snapshot: {reason}",
            snapshot_type=SnapshotType.AUTO,
            is_protected=False,
            metadata_json={"reason": reason},
        )

        return await self.snapshot_repo.create(snapshot)

    async def create_milestone_snapshot(
        self,
        document_id: str,
        org_id: str,
        user_id: str,
        name: str,
        description: Optional[str] = None,
    ) -> Optional[DocumentSnapshot]:
        """
        Create a milestone snapshot for significant document states.

        Milestone snapshots are automatically protected.
        """
        current_version = await self.version_repo.get_current_version(
            document_id, org_id
        )
        if not current_version:
            return None

        snapshot = DocumentSnapshot(
            org_id=org_id,
            created_by_id=user_id,
            document_id=document_id,
            version_id=current_version.id,
            name=name,
            description=description,
            snapshot_type=SnapshotType.MILESTONE,
            is_protected=True,  # Milestones are protected by default
            metadata_json={"milestone": True},
        )

        return await self.snapshot_repo.create(snapshot)

    async def get_snapshot_metadata(
        self,
        snapshot_id: str,
        org_id: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Get metadata about a snapshot including its version info.
        """
        snapshot = await self.snapshot_repo.get_by_id(snapshot_id, org_id)
        if not snapshot:
            return None

        version = None
        if snapshot.version_id:
            version = await self.version_repo.get_by_id(snapshot.version_id, org_id)

        return {
            "snapshot_id": snapshot.id,
            "name": snapshot.name,
            "description": snapshot.description,
            "type": snapshot.snapshot_type,
            "is_protected": snapshot.is_protected,
            "created_at": snapshot.created_at.isoformat() if snapshot.created_at else None,
            "version_number": version.version_number if version else None,
            "version_created_at": version.created_at.isoformat() if version else None,
        }
