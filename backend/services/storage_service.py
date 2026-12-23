"""Supabase private Storage service with local fallback, validation, and safe transfers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import get_supabase_env
from utils.logger import get_storage_logger
from utils.storage_manager import LocalStorageManager

logger = get_storage_logger()

BUCKET_SETUP_INSTRUCTIONS = [
    "Open the existing Supabase project (ref: onjzamgxnlxmhbmtdibh) in the Supabase Dashboard.",
    "Navigate to Storage -> Buckets -> New bucket.",
    "Set the bucket name to 'smoke-datasets'.",
    "Keep 'Public bucket' UNCHECKED so the bucket remains PRIVATE.",
    "Add SUPABASE_URL and SUPABASE_SECRET_KEY to a local .env file (never commit .env).",
]


@dataclass
class StorageOperationResult:
    success: bool
    status: str
    message: str
    data: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SupabaseStorageService:
    """Manages private Supabase Storage operations while remaining safe offline."""

    def __init__(
        self,
        supabase_url: Optional[str] = None,
        secret_key: Optional[str] = None,
        bucket: Optional[str] = None,
        local_manager: Optional[LocalStorageManager] = None,
        client: Optional[Any] = None,
    ) -> None:
        env = get_supabase_env()
        self.supabase_url = (supabase_url if supabase_url is not None else env["url"]).strip()
        self._secret_key = (secret_key if secret_key is not None else env["secret_key"]).strip()
        self.bucket = (bucket if bucket is not None else env["bucket"]).strip() or "smoke-datasets"
        self.local_manager = local_manager or LocalStorageManager()
        self._client = client
        self._cached_bucket_result: Optional[StorageOperationResult] = None

    @property
    def is_configured(self) -> bool:
        return bool(self.supabase_url and self._secret_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.is_configured:
            raise RuntimeError("Supabase credentials are not configured.")
        from supabase import create_client  # noqa: WPS433

        self._client = create_client(self.supabase_url, self._secret_key)
        return self._client

    def validate_connection(self) -> StorageOperationResult:
        """Validate Supabase client connectivity without throwing on offline/missing creds."""
        if not self.is_configured:
            msg = "Supabase credentials missing; continuing with local SSD storage."
            logger.info(msg)
            return StorageOperationResult(success=False, status="NOT_CONFIGURED", message=msg)
        try:
            client = self._get_client()
            buckets = client.storage.list_buckets()
            logger.info("Supabase Storage connection validated (%d buckets visible).", len(buckets))
            return StorageOperationResult(
                success=True,
                status="CONNECTED",
                message="Connected to Supabase Storage.",
                data={"bucket_count": len(buckets)},
            )
        except Exception as exc:
            msg = f"Supabase connection unavailable; operating in local mode ({exc})."
            logger.warning(msg)
            return StorageOperationResult(success=False, status="UNAVAILABLE", message=msg)

    def verify_bucket(self) -> StorageOperationResult:
        """Verify that the configured private bucket exists and is not public."""
        if not self.is_configured:
            return StorageOperationResult(
                success=False,
                status="NOT_CONFIGURED",
                message="Supabase credentials missing; bucket verification skipped.",
                data={"bucket_exists": None, "bucket_private": None, "instructions": BUCKET_SETUP_INSTRUCTIONS},
            )
        try:
            client = self._get_client()
            buckets = client.storage.list_buckets()
            match = None
            for b in buckets:
                name = getattr(b, "name", None) or (b.get("name") if isinstance(b, dict) else None)
                if name == self.bucket:
                    match = b
                    break

            if match is None:
                logger.info("Optional Supabase bucket '%s' was not found; continuing locally.", self.bucket)
                res = StorageOperationResult(
                    success=False,
                    status="BUCKET_MISSING",
                    message=f"Private bucket '{self.bucket}' was not found. Create it privately in Supabase.",
                    data={"bucket_exists": False, "bucket_private": None, "instructions": BUCKET_SETUP_INSTRUCTIONS},
                )
                self._cached_bucket_result = res
                return res

            is_public = getattr(match, "public", None)
            if is_public is None and isinstance(match, dict):
                is_public = match.get("public")
            is_private = not bool(is_public) if is_public is not None else True

            if not is_private:
                logger.error("Bucket '%s' is public! Dataset bucket must remain private.", self.bucket)
                res = StorageOperationResult(
                    success=False,
                    status="BUCKET_NOT_PRIVATE",
                    message=f"Bucket '{self.bucket}' is configured as public; change it to PRIVATE.",
                    data={"bucket_exists": True, "bucket_private": False, "instructions": BUCKET_SETUP_INSTRUCTIONS},
                )
                self._cached_bucket_result = res
                return res

            logger.info("Verified private Supabase bucket '%s'.", self.bucket)
            res = StorageOperationResult(
                success=True,
                status="READY",
                message=f"Private Supabase bucket '{self.bucket}' verified.",
                data={"bucket_exists": True, "bucket_private": True, "instructions": None},
            )
            self._cached_bucket_result = res
            return res
        except Exception as exc:
            msg = f"Failed to verify bucket '{self.bucket}'; continuing locally ({exc})."
            logger.warning(msg)
            return StorageOperationResult(
                success=False,
                status="UNAVAILABLE",
                message=msg,
                data={"bucket_exists": None, "bucket_private": None, "instructions": BUCKET_SETUP_INSTRUCTIONS},
            )

    def list_files(self, prefix: str = "") -> StorageOperationResult:
        """List files inside the configured Supabase Storage bucket."""
        if not self.is_configured:
            return StorageOperationResult(
                success=False,
                status="NOT_CONFIGURED",
                message="Supabase credentials missing; cannot list remote files.",
                data=[],
            )
        try:
            client = self._get_client()
            items = client.storage.from_(self.bucket).list(path=prefix or "")
            names = [
                item.get("name") if isinstance(item, dict) else getattr(item, "name", str(item))
                for item in (items or [])
            ]
            logger.info("Listed %d items in bucket '%s' (prefix='%s').", len(names), self.bucket, prefix)
            return StorageOperationResult(
                success=True,
                status="OK",
                message=f"Listed {len(names)} items.",
                data=names,
            )
        except Exception as exc:
            msg = f"Failed to list files in '{self.bucket}': {exc}"
            logger.error(msg)
            return StorageOperationResult(success=False, status="ERROR", message=msg, data=[])

    def file_exists(self, remote_path: str) -> bool:
        """Check if a file already exists in the remote bucket to prevent duplicate uploads."""
        clean = remote_path.strip("/")
        parent = str(Path(clean).parent).replace("\\", "/")
        prefix = "" if parent == "." else parent
        target_name = Path(clean).name
        listed = self.list_files(prefix=prefix)
        if not listed.success or not listed.data:
            return False
        return target_name in listed.data

    def upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        overwrite: bool = False,
    ) -> StorageOperationResult:
        """Upload a local file to private Supabase Storage with local & duplicate checks."""
        if not self.is_configured:
            return StorageOperationResult(
                success=False,
                status="NOT_CONFIGURED",
                message="Supabase credentials missing; upload skipped.",
            )

        try:
            safe_local = self.local_manager.resolve_safe_path(local_path)
        except ValueError as exc:
            logger.error("Rejected unsafe upload path: %s", exc)
            return StorageOperationResult(success=False, status="INVALID_PATH", message=str(exc))

        if not safe_local.is_file() or safe_local.stat().st_size == 0:
            msg = f"Local file does not exist or is empty: {safe_local}"
            logger.warning(msg)
            return StorageOperationResult(success=False, status="LOCAL_FILE_MISSING", message=msg)

        clean_remote = remote_path.strip().lstrip("/")
        if not overwrite and self.file_exists(clean_remote):
            msg = f"Skipped upload: '{clean_remote}' already exists in bucket '{self.bucket}'."
            logger.info(msg)
            return StorageOperationResult(success=True, status="SKIPPED_DUPLICATE", message=msg)

        try:
            client = self._get_client()
            with safe_local.open("rb") as fh:
                response = client.storage.from_(self.bucket).upload(
                    file=fh,
                    path=clean_remote,
                    file_options={
                        "cache-control": "3600",
                        "upsert": "true" if overwrite else "false",
                    },
                )
            logger.info("Uploaded '%s' -> '%s/%s'.", safe_local.name, self.bucket, clean_remote)
            return StorageOperationResult(
                success=True,
                status="UPLOADED",
                message=f"Uploaded '{clean_remote}' to '{self.bucket}'.",
                data=response,
            )
        except Exception as exc:
            msg = f"Failed to upload '{safe_local.name}' to '{self.bucket}': {exc}"
            logger.error(msg)
            return StorageOperationResult(success=False, status="ERROR", message=msg)

    def download_file(
        self,
        remote_path: str,
        local_path: str | Path,
        overwrite: bool = False,
    ) -> StorageOperationResult:
        """Download a file from Supabase Storage after checking local existence first."""
        try:
            safe_local = self.local_manager.resolve_safe_path(local_path)
        except ValueError as exc:
            logger.error("Rejected unsafe download destination: %s", exc)
            return StorageOperationResult(success=False, status="INVALID_PATH", message=str(exc))

        if safe_local.is_file() and safe_local.stat().st_size > 0 and not overwrite:
            msg = f"Skipped download: local file already exists at {safe_local}."
            logger.info(msg)
            return StorageOperationResult(success=True, status="SKIPPED_LOCAL_EXISTS", message=msg)

        if not self.is_configured:
            return StorageOperationResult(
                success=False,
                status="NOT_CONFIGURED",
                message="Supabase credentials missing; download skipped.",
            )

        clean_remote = remote_path.strip().lstrip("/")
        try:
            client = self._get_client()
            payload: bytes = client.storage.from_(self.bucket).download(clean_remote)
            safe_local.parent.mkdir(parents=True, exist_ok=True)
            with safe_local.open("wb") as fh:
                fh.write(payload)
            logger.info("Downloaded '%s/%s' -> '%s'.", self.bucket, clean_remote, safe_local)
            return StorageOperationResult(
                success=True,
                status="DOWNLOADED",
                message=f"Downloaded '{clean_remote}' to '{safe_local}'.",
                data={"bytes": len(payload), "local_path": str(safe_local)},
            )
        except Exception as exc:
            msg = f"Failed to download '{clean_remote}' from '{self.bucket}': {exc}"
            logger.error(msg)
            return StorageOperationResult(success=False, status="ERROR", message=msg)

    def get_status_summary(self, check_remote: bool = False) -> Dict[str, Any]:
        """Return local SSD status and optional Supabase status without polling Supabase unless requested."""
        local_summary = self.local_manager.get_directory_summary()
        if not self.is_configured:
            return {
                "storage_status": "NOT_CONFIGURED",
                "provider": "local",
                "supabase_configured": False,
                "supabase_connected": False,
                "supabase_url": self.supabase_url or None,
                "bucket": self.bucket,
                "bucket_exists": None,
                "bucket_private": None,
                "message": "Cloud backup is not configured. Your AI system works normally using local storage.",
                "instructions": BUCKET_SETUP_INSTRUCTIONS,
                "local_storage": local_summary,
            }

        if check_remote:
            bucket_result = self.verify_bucket()
        elif self._cached_bucket_result is not None:
            bucket_result = self._cached_bucket_result
        else:
            return {
                "storage_status": "OPTIONAL",
                "provider": "local",
                "supabase_configured": True,
                "supabase_connected": False,
                "supabase_url": self.supabase_url,
                "bucket": self.bucket,
                "bucket_exists": None,
                "bucket_private": None,
                "message": "Cloud backup is optional. Local SSD storage is active; check cloud status on demand in Settings.",
                "instructions": BUCKET_SETUP_INSTRUCTIONS,
                "local_storage": local_summary,
            }

        bucket_data = bucket_result.data or {}
        return {
            "storage_status": bucket_result.status,
            "provider": "supabase+local" if bucket_result.success else "local",
            "supabase_configured": True,
            "supabase_connected": bucket_result.status in ("READY", "BUCKET_MISSING", "BUCKET_NOT_PRIVATE"),
            "supabase_url": self.supabase_url,
            "bucket": self.bucket,
            "bucket_exists": bucket_data.get("bucket_exists"),
            "bucket_private": bucket_data.get("bucket_private"),
            "message": bucket_result.message,
            "instructions": bucket_data.get("instructions"),
            "local_storage": local_summary,
        }
