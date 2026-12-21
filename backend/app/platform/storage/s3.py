"""
S3 storage implementation for Cloudflare R2 and AWS S3.

Cloud storage backend using Amazon S3 or compatible services (R2, MinIO).
"""

import logging
from datetime import datetime
from io import BytesIO
from typing import BinaryIO, List, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.platform.storage.protocol import StorageFile
from app.platform.exceptions import ExternalServiceError
from app.platform.config import get_settings

logger = logging.getLogger(__name__)


class S3Storage:
    """
    S3-compatible storage implementation.
    
    Works with AWS S3, Cloudflare R2, MinIO, and other S3-compatible services.
    """

    def __init__(
        self,
        bucket: str = None,
        region: str = None,
        access_key: str = None,
        secret_key: str = None,
        endpoint_url: str = None,
    ):
        """
        Initialize S3 storage.

        Args:
            bucket: S3 bucket name (falls back to S3_BUCKET env var)
            region: AWS region (falls back to S3_REGION env var)
            access_key: AWS access key ID (falls back to S3_ACCESS_KEY env var)
            secret_key: AWS secret access key (falls back to S3_SECRET_KEY env var)
            endpoint_url: Custom endpoint URL for R2/MinIO (falls back to S3_ENDPOINT_URL env var)
        """
        settings = get_settings()
        
        self._bucket = bucket or settings.s3_bucket
        self._region = region or settings.s3_region
        self._access_key = access_key or settings.s3_access_key
        self._secret_key = secret_key or settings.s3_secret_key
        self._endpoint_url = endpoint_url or settings.s3_endpoint_url
        self._client = None

    def _get_client(self):
        """Lazy initialization of boto3 client."""
        if self._client is None:
            config = Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "adaptive"},
            )
            
            self._client = boto3.client(
                "s3",
                endpoint_url=self._endpoint_url,
                aws_access_key_id=self._access_key,
                aws_secret_access_key=self._secret_key,
                region_name=self._region,
                config=config,
            )
        return self._client

    def _check_configured(self) -> None:
        """Check if S3 is properly configured."""
        if not self._bucket:
            raise ExternalServiceError(
                "S3",
                "S3 bucket not configured. Set S3_BUCKET environment variable."
            )
        if not self._access_key or not self._secret_key:
            raise ExternalServiceError(
                "S3",
                "S3 credentials not configured. Set S3_ACCESS_KEY and S3_SECRET_KEY."
            )

    async def save(
        self,
        path: str,
        content: BinaryIO,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> StorageFile:
        """
        Save a file to S3.

        Args:
            path: Path/key for the file in S3
            content: File content as binary stream
            content_type: MIME type of the file
            metadata: Optional metadata dict

        Returns:
            StorageFile with file info
        """
        self._check_configured()
        client = self._get_client()
        
        extra_args = {}
        if content_type:
            extra_args["ContentType"] = content_type
        if metadata:
            extra_args["Metadata"] = {
                k: str(v).encode("ascii", "replace").decode("ascii")
                for k, v in metadata.items()
            }
        
        try:
            # Get content as bytes for size calculation
            content.seek(0)
            data = content.read()
            size = len(data)
            
            client.put_object(
                Bucket=self._bucket,
                Key=path,
                Body=data,
                **extra_args
            )
            
            logger.info(f"Uploaded file to S3: {path} ({size} bytes)")
            
            return StorageFile(
                path=path,
                size=size,
                content_type=content_type,
                created_at=datetime.utcnow(),
                metadata=metadata or {},
            )
        except ClientError as e:
            logger.error(f"S3 upload error for {path}: {e}")
            raise ExternalServiceError("S3", f"Failed to upload file: {e}")

    async def save_bytes(
        self,
        path: str,
        content: bytes,
        content_type: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> StorageFile:
        """Save bytes to S3."""
        return await self.save(
            path=path,
            content=BytesIO(content),
            content_type=content_type,
            metadata=metadata,
        )

    async def read(self, path: str) -> bytes:
        """
        Read a file from S3.

        Args:
            path: Path/key of the file in S3

        Returns:
            File contents as bytes
        """
        self._check_configured()
        client = self._get_client()
        
        try:
            response = client.get_object(Bucket=self._bucket, Key=path)
            return response["Body"].read()
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "")
            if error_code in ("NoSuchKey", "404"):
                raise ExternalServiceError("S3", f"File not found: {path}")
            logger.error(f"S3 read error for {path}: {e}")
            raise ExternalServiceError("S3", f"Failed to read file: {e}")

    async def read_stream(self, path: str) -> BinaryIO:
        """Read a file as a stream."""
        content = await self.read(path)
        return BytesIO(content)

    async def delete(self, path: str) -> bool:
        """
        Delete a file from S3.

        Args:
            path: Path/key of the file to delete

        Returns:
            True if deleted successfully
        """
        self._check_configured()
        client = self._get_client()
        
        try:
            client.delete_object(Bucket=self._bucket, Key=path)
            logger.info(f"Deleted file from S3: {path}")
            return True
        except ClientError as e:
            logger.error(f"S3 delete error for {path}: {e}")
            return False

    async def exists(self, path: str) -> bool:
        """Check if a file exists in S3."""
        self._check_configured()
        client = self._get_client()
        
        try:
            client.head_object(Bucket=self._bucket, Key=path)
            return True
        except ClientError:
            return False

    async def get_info(self, path: str) -> Optional[StorageFile]:
        """Get file metadata from S3."""
        self._check_configured()
        client = self._get_client()
        
        try:
            response = client.head_object(Bucket=self._bucket, Key=path)
            return StorageFile(
                path=path,
                size=response.get("ContentLength", 0),
                content_type=response.get("ContentType"),
                created_at=response.get("LastModified"),
                metadata=response.get("Metadata", {}),
            )
        except ClientError:
            return None

    async def list(
        self,
        prefix: str = "",
        max_results: int = 1000,
    ) -> List[StorageFile]:
        """
        List files in S3.

        Args:
            prefix: Filter files by prefix
            max_results: Maximum number of files to return

        Returns:
            List of StorageFile objects
        """
        self._check_configured()
        client = self._get_client()
        
        try:
            response = client.list_objects_v2(
                Bucket=self._bucket,
                Prefix=prefix,
                MaxKeys=max_results,
            )
            
            files = []
            for obj in response.get("Contents", []):
                files.append(StorageFile(
                    path=obj["Key"],
                    size=obj["Size"],
                    created_at=obj["LastModified"],
                ))
            return files
        except ClientError as e:
            logger.error(f"S3 list error: {e}")
            return []

    async def get_url(
        self,
        path: str,
        expires_in: int = 3600,
    ) -> str:
        """
        Get a presigned URL for accessing the file.

        Args:
            path: Path/key of the file
            expires_in: URL expiration time in seconds (default 1 hour)

        Returns:
            Presigned URL string
        """
        self._check_configured()
        client = self._get_client()
        
        try:
            url = client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self._bucket, "Key": path},
                ExpiresIn=expires_in,
            )
            return url
        except ClientError as e:
            logger.error(f"S3 presigned URL error for {path}: {e}")
            raise ExternalServiceError("S3", f"Failed to generate URL: {e}")

    async def get_upload_url(
        self,
        path: str,
        content_type: str = "application/octet-stream",
        expires_in: int = 3600,
    ) -> str:
        """
        Get a presigned URL for uploading a file.

        Args:
            path: Path/key for the uploaded file
            content_type: Expected content type
            expires_in: URL expiration time in seconds

        Returns:
            Presigned upload URL string
        """
        self._check_configured()
        client = self._get_client()
        
        try:
            url = client.generate_presigned_url(
                "put_object",
                Params={
                    "Bucket": self._bucket,
                    "Key": path,
                    "ContentType": content_type,
                },
                ExpiresIn=expires_in,
            )
            return url
        except ClientError as e:
            raise ExternalServiceError("S3", f"Failed to generate upload URL: {e}")

    async def copy(
        self,
        source_path: str,
        dest_path: str,
    ) -> StorageFile:
        """Copy a file within S3."""
        self._check_configured()
        client = self._get_client()
        
        try:
            client.copy_object(
                Bucket=self._bucket,
                CopySource={"Bucket": self._bucket, "Key": source_path},
                Key=dest_path,
            )
            return await self.get_info(dest_path)
        except ClientError as e:
            raise ExternalServiceError("S3", f"Failed to copy file: {e}")

    async def move(
        self,
        source_path: str,
        dest_path: str,
    ) -> StorageFile:
        """Move a file within S3."""
        result = await self.copy(source_path, dest_path)
        await self.delete(source_path)
        return result
