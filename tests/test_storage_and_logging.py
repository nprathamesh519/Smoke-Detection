"""Tests for Supabase storage configuration, missing credentials, mocked cloud ops, and logging."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

from backend.services.storage_service import SupabaseStorageService
from utils.logger import get_logger, redact_secrets
from utils.storage_manager import LocalStorageManager


def test_missing_credentials_graceful_fallback(tmp_path: Path) -> None:
    mgr = LocalStorageManager(project_root=tmp_path)
    service = SupabaseStorageService(
        supabase_url="https://onjzamgxnlxmhbmtdibh.supabase.co",
        secret_key="",
        bucket="smoke-datasets",
        local_manager=mgr,
    )
    assert service.is_configured is False
    conn = service.validate_connection()
    assert conn.success is False
    assert conn.status == "NOT_CONFIGURED"

    summary = service.get_status_summary()
    assert summary["storage_status"] == "NOT_CONFIGURED"
    assert summary["provider"] == "local"


def test_mocked_private_bucket_verification_and_duplicate_guard(tmp_path: Path) -> None:
    mgr = LocalStorageManager(project_root=tmp_path)
    sample_zip = tmp_path / "SMOKE_unpaired_training.zip"
    sample_zip.write_bytes(b"mock-zip-bytes")

    mock_bucket = MagicMock()
    mock_bucket.name = "smoke-datasets"
    mock_bucket.public = False

    mock_bucket_api = MagicMock()
    mock_bucket_api.list.return_value = [{"name": "SMOKE_unpaired_training.zip"}]
    mock_bucket_api.upload.return_value = {"path": "raw/SMOKE_unpaired_training.zip"}
    mock_bucket_api.download.return_value = b"downloaded-bytes"

    mock_client = MagicMock()
    mock_client.storage.list_buckets.return_value = [mock_bucket]
    mock_client.storage.from_.return_value = mock_bucket_api

    service = SupabaseStorageService(
        supabase_url="https://onjzamgxnlxmhbmtdibh.supabase.co",
        secret_key="sb_secret_mock_value_only",
        bucket="smoke-datasets",
        local_manager=mgr,
        client=mock_client,
    )

    verified = service.verify_bucket()
    assert verified.success is True
    assert verified.status == "READY"
    assert verified.data["bucket_private"] is True

    # Duplicate upload should be skipped without calling upload()
    dup = service.upload_file(sample_zip, "raw/SMOKE_unpaired_training.zip", overwrite=False)
    assert dup.success is True
    assert dup.status == "SKIPPED_DUPLICATE"
    mock_bucket_api.upload.assert_not_called()

    # Non-duplicate upload succeeds
    mock_bucket_api.list.return_value = []
    up = service.upload_file(sample_zip, "raw/SMOKE_unpaired_training.zip", overwrite=False)
    assert up.success is True
    assert up.status == "UPLOADED"
    mock_bucket_api.upload.assert_called_once()

    # Download skips if local file already exists
    dl_skip = service.download_file("raw/SMOKE_unpaired_training.zip", sample_zip, overwrite=False)
    assert dl_skip.status == "SKIPPED_LOCAL_EXISTS"
    mock_bucket_api.download.assert_not_called()

    # Download writes when local file does not exist
    dest = tmp_path / "dataset" / "raw" / "downloaded.zip"
    dl_ok = service.download_file("raw/downloaded.zip", dest, overwrite=False)
    assert dl_ok.success is True
    assert dl_ok.status == "DOWNLOADED"
    assert dest.read_bytes() == b"downloaded-bytes"


def test_mocked_public_bucket_rejected(tmp_path: Path) -> None:
    mgr = LocalStorageManager(project_root=tmp_path)
    public_bucket = {"name": "smoke-datasets", "public": True}
    mock_client = MagicMock()
    mock_client.storage.list_buckets.return_value = [public_bucket]

    service = SupabaseStorageService(
        supabase_url="https://onjzamgxnlxmhbmtdibh.supabase.co",
        secret_key="sb_secret_mock_value_only",
        bucket="smoke-datasets",
        local_manager=mgr,
        client=mock_client,
    )
    res = service.verify_bucket()
    assert res.success is False
    assert res.status == "BUCKET_NOT_PRIVATE"


def test_logging_writes_file_and_redacts_secrets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "super_secret_key_12345")
    logger = get_logger("smoke.test.redact", log_file="test_redact.log", log_dir=tmp_path, level=logging.INFO)
    logger.info("Connecting with SUPABASE_SECRET_KEY=super_secret_key_12345 and sb_secret_abcDEF999")
    for handler in logger.handlers:
        handler.flush()

    log_content = (tmp_path / "test_redact.log").read_text(encoding="utf-8")
    assert "super_secret_key_12345" not in log_content
    assert "sb_secret_abcDEF999" not in log_content
    assert "[REDACTED]" in log_content
    assert redact_secrets("Bearer my_token_value") == "Bearer [REDACTED]"
