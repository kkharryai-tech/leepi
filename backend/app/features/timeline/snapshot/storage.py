"""
Snapshot storage abstraction for storing snapshot content.
"""

import asyncio
from typing import Optional, Protocol
from abc import abstractmethod
import os
import json
from pathlib import Path


class ISnapshotStorage(Protocol):
    """Protocol for snapshot storage backends."""

    @abstractmethod
    async def store(self, snapshot_id: str, content: str, metadata: dict) -> str:
        """Store snapshot content and return storage path."""
        ...

    @abstractmethod
    async def retrieve(self, storage_path: str) -> Optional[str]:
        """Retrieve snapshot content by storage path."""
        ...

    @abstractmethod
    async def delete(self, storage_path: str) -> bool:
        """Delete snapshot content."""
        ...


class LocalSnapshotStorage:
    """
    Local filesystem storage for snapshots.

    Primarily for development and testing.
    """

    def __init__(self, base_path: str = "/tmp/leepi/snapshots"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    async def store(self, snapshot_id: str, content: str, metadata: dict) -> str:
        """Store snapshot content to local filesystem."""
        storage_path = self.base_path / f"{snapshot_id}.json"

        data = {
            "content": content,
            "metadata": metadata,
        }

        def _write() -> None:
            with open(storage_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        await asyncio.to_thread(_write)
        return str(storage_path)

    async def retrieve(self, storage_path: str) -> Optional[str]:
        """Retrieve snapshot content from local filesystem."""
        path = Path(storage_path)
        if not path.exists():
            return None

        def _read() -> Optional[str]:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("content")
            except (json.JSONDecodeError, IOError):
                return None

        return await asyncio.to_thread(_read)

    async def delete(self, storage_path: str) -> bool:
        """Delete snapshot content from local filesystem."""
        path = Path(storage_path)
        if not path.exists():
            return False

        def _remove() -> bool:
            try:
                os.remove(path)
                return True
            except OSError:
                return False

        return await asyncio.to_thread(_remove)


class S3SnapshotStorage:
    """
    AWS S3 storage for snapshots.

    For production use.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "snapshots/",
        region: str = "us-east-1",
    ):
        self.bucket = bucket
        self.prefix = prefix
        self.region = region
        # Note: In production, would initialize boto3 client here

    async def store(self, snapshot_id: str, content: str, metadata: dict) -> str:
        """Store snapshot content to S3."""
        key = f"{self.prefix}{snapshot_id}.json"

        # In production:
        # data = json.dumps({"content": content, "metadata": metadata})
        # self.s3_client.put_object(
        #     Bucket=self.bucket,
        #     Key=key,
        #     Body=data.encode("utf-8"),
        #     ContentType="application/json",
        # )

        return f"s3://{self.bucket}/{key}"

    async def retrieve(self, storage_path: str) -> Optional[str]:
        """Retrieve snapshot content from S3."""
        # In production:
        # Parse storage_path to get bucket and key
        # response = self.s3_client.get_object(Bucket=bucket, Key=key)
        # data = json.loads(response["Body"].read().decode("utf-8"))
        # return data.get("content")

        return None

    async def delete(self, storage_path: str) -> bool:
        """Delete snapshot content from S3."""
        # In production:
        # Parse storage_path to get bucket and key
        # self.s3_client.delete_object(Bucket=bucket, Key=key)
        # return True

        return False


class SnapshotStorage:
    """
    Factory for snapshot storage backends.
    """

    @staticmethod
    def create(
        storage_type: str = "local",
        **kwargs,
    ) -> ISnapshotStorage:
        """
        Create a snapshot storage backend.

        Args:
            storage_type: Type of storage ("local" or "s3")
            **kwargs: Storage-specific configuration

        Returns:
            Storage backend instance
        """
        if storage_type == "local":
            return LocalSnapshotStorage(
                base_path=kwargs.get("base_path", "/tmp/leepi/snapshots")
            )
        elif storage_type == "s3":
            return S3SnapshotStorage(
                bucket=kwargs.get("bucket", "leepi-snapshots"),
                prefix=kwargs.get("prefix", "snapshots/"),
                region=kwargs.get("region", "us-east-1"),
            )
        else:
            raise ValueError(f"Unknown storage type: {storage_type}")
