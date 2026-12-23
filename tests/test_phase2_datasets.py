"""Automated Phase 2 unit tests using isolated synthetic fixtures in tmp_path."""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from training.extract_datasets import extract_archive_streaming
from training.inspect_archives import (
    compute_sha256_streaming,
    inspect_single_archive,
    is_safe_zip_member,
)
from training.preprocess import letterbox_pil_rgb, preprocess_single_image, run_preprocessing
from training.validate_pairs import _inspect_image_one, validate_all_datasets


def _png_bytes(width: int, height: int, color=(120, 140, 160), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_zip_path_traversal_prevention(tmp_path: Path) -> None:
    assert is_safe_zip_member("train/hazy/0001.png") is True
    assert is_safe_zip_member("../evil.png") is False
    assert is_safe_zip_member("a/../../evil.png") is False
    assert is_safe_zip_member("/abs/path.png") is False
    assert is_safe_zip_member("C:\\abs\\path.png") is False

    bad_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")

    info = inspect_single_archive(bad_zip, verify_crc=True)
    assert info.unsafe_paths == ["../escape.txt"]

    with pytest.raises(ValueError):
        extract_archive_streaming(bad_zip, tmp_path / "out", min_free_gb=0.0)


def test_zip_inspection_checksum_and_safe_extraction(tmp_path: Path) -> None:
    src_zip = tmp_path / "sample_fo_haze.zip"
    img_bytes = _png_bytes(320, 180)
    with zipfile.ZipFile(src_zip, "w") as zf:
        zf.writestr("test/hazy/frame_1.png", img_bytes)
        zf.writestr("test/gt/frame_1.png", img_bytes)
        zf.writestr("manifest.csv", "source_filename,hazy,gt\nframe_1.png,test/hazy/frame_1.png,test/gt/frame_1.png\n")

    expected_sha = hashlib.sha256(src_zip.read_bytes()).hexdigest()
    assert compute_sha256_streaming(src_zip) == expected_sha

    inspected = inspect_single_archive(src_zip, verify_crc=True)
    assert inspected.integrity_status == "VALID"
    assert inspected.sha256 == expected_sha
    assert inspected.image_count == 2
    assert inspected.detected_dataset_type == "FO_HAZE_TEST"

    extract_dir = tmp_path / "extracted"
    res1 = extract_archive_streaming(src_zip, extract_dir, min_free_gb=0.0)
    assert res1["extracted_files"] == 3
    assert res1["count_verified"] is True

    # Resume check skips already extracted files
    res2 = extract_archive_streaming(src_zip, extract_dir, min_free_gb=0.0)
    assert res2["extracted_files"] == 0
    assert res2["skipped_existing"] == 3


def test_image_readability_rgb_and_letterbox_aspect_ratio(tmp_path: Path) -> None:
    # Corrupted image detection
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not-a-valid-image")
    ok, _, _, _, _, reason = _inspect_image_one(corrupt_path)
    assert ok is False
    assert reason.startswith("CORRUPT:")

    # Grayscale -> RGB conversion and 16:9 -> 256x256 letterbox preservation
    gray_path = tmp_path / "gray_720p.png"
    gray_path.write_bytes(_png_bytes(640, 360, color=128, mode="L"))
    out_path = tmp_path / "processed" / "gray_720p.png"

    success, meta = preprocess_single_image(gray_path, out_path, target_width=256, target_height=256)
    assert success is True
    assert meta["orig_w"] == 640 and meta["orig_h"] == 360
    assert meta["resized_w"] == 256 and meta["resized_h"] == 144
    assert meta["pad_left"] == 0 and meta["pad_top"] == 56

    with Image.open(out_path) as proc_img:
        assert proc_img.mode == "RGB"
        assert proc_img.size == (256, 256)


def test_pair_validation_duplicate_and_leakage_detection(tmp_path: Path) -> None:
    raw = tmp_path / "dataset" / "raw"
    reside = raw / "reside" / "ITS"
    paired = raw / "smoke" / "paired"
    test_dir = raw / "smoke" / "test"
    unpaired = raw / "smoke" / "unpaired"

    for p in [
        reside / "clear",
        reside / "hazy",
        reside / "trans",
        paired / "train" / "hazy",
        paired / "train" / "gt",
        paired / "val" / "hazy",
        paired / "val" / "gt",
        test_dir / "hazy",
        test_dir / "gt",
        unpaired / "clear",
        unpaired / "real_smoke",
    ]:
        p.mkdir(parents=True, exist_ok=True)

    # Synthetic RESIDE (2 clear IDs, 2 hazy variants each, plus trans excluded)
    for cid in ("1", "2"):
        (reside / "clear" / f"{cid}.png").write_bytes(_png_bytes(64, 48, (cid == "1" and (10, 20, 30) or (40, 50, 60))))
        (reside / "hazy" / f"{cid}_1_0.8.png").write_bytes(_png_bytes(64, 48, (int(cid) * 15, 25, 35)))
        (reside / "trans" / f"{cid}_1.png").write_bytes(_png_bytes(64, 48, 100, mode="L"))

    with (reside / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "clear_image_path", "hazy_image_paths", "trans_image_paths"])
        w.writerow(["1", "clear/1.png", "['hazy/1_1_0.8.png']", "['trans/1_1.png']"])
        w.writerow(["2", "clear/2.png", "['hazy/2_1_0.8.png']", "['trans/2_1.png']"])

    # Synthetic HCGAN (1 train, 1 val, distinct hashes)
    (paired / "train" / "hazy" / "0001.png").write_bytes(_png_bytes(64, 48, (1, 2, 3)))
    (paired / "train" / "gt" / "0001.png").write_bytes(_png_bytes(64, 48, (4, 5, 6)))
    (paired / "val" / "hazy" / "0002.png").write_bytes(_png_bytes(64, 48, (7, 8, 9)))
    (paired / "val" / "gt" / "0002.png").write_bytes(_png_bytes(64, 48, (10, 11, 12)))
    with (paired / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_index", "source_video", "split", "source_clear_filename", "hazy_sha256", "gt_sha256", "hazy", "gt"])
        w.writerow(["1", "v3", "train", "c1.png", "", "", "train/hazy/0001.png", "train/gt/0001.png"])
        w.writerow(["2", "v3", "val", "c2.png", "", "", "val/hazy/0002.png", "val/gt/0002.png"])

    # Synthetic Fo-Haze test (1 valid, 1 dimension mismatch)
    (test_dir / "hazy" / "t1.png").write_bytes(_png_bytes(64, 48, (20, 21, 22)))
    (test_dir / "gt" / "t1.png").write_bytes(_png_bytes(64, 48, (23, 24, 25)))
    (test_dir / "hazy" / "t2.png").write_bytes(_png_bytes(64, 48, (26, 27, 28)))
    (test_dir / "gt" / "t2.png").write_bytes(_png_bytes(32, 32, (29, 30, 31)))
    with (test_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_filename", "hazy", "hazy_sha256", "gt", "gt_sha256"])
        w.writerow(["t1.png", "hazy/t1.png", "", "gt/t1.png", ""])
        w.writerow(["t2.png", "hazy/t2.png", "", "gt/t2.png", ""])

    # Synthetic Unpaired SMOKE (including duplicate image bytes)
    dup_bytes = _png_bytes(64, 48, (99, 98, 97))
    (unpaired / "clear" / "u1.png").write_bytes(dup_bytes)
    (unpaired / "real_smoke" / "s1.png").write_bytes(dup_bytes)
    with (unpaired / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "domain", "source_filename", "sha256"])
        w.writerow(["clear/u1.png", "clear", "u1.png", ""])
        w.writerow(["real_smoke/s1.png", "real_smoke", "s1.png", ""])

    splits = validate_all_datasets(workspace_root=tmp_path)
    assert splits["reside_its"]["transmission_maps_excluded"] == 2
    assert splits["fo_haze_test"]["valid_pairs"] == 1
    assert splits["fo_haze_test"]["invalid_pairs"] == 1
    assert splits["smoke_unpaired"]["duplicate_images"] == 1
    assert splits["leakage_checks"]["supervised_leakage_detected"] is False
    assert (tmp_path / "dataset" / "metadata" / "paired_manifest.csv").is_file()
    assert (tmp_path / "dataset" / "metadata" / "unpaired_manifest.csv").is_file()

    prep_status = run_preprocessing(workspace_root=tmp_path, overwrite=True)
    assert prep_status["counts"]["paired_processed_ok"] == 5
    assert prep_status["counts"]["paired_skipped_invalid"] == 1
    assert prep_status["counts"]["unpaired_processed_ok"] == 2
