"""Unit tests for M2 dataset preparation pipeline (ml/prepare_dataset.py)."""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.prepare_dataset import (  # noqa: E402
    EXPECTED_CLASSES,
    compute_decoded_rgb_sha256,
    decode_image_to_rgb,
    prepare_dataset,
)

CSV_COLS = ["patient_id", "lesion_id", "img_id", "diagnostic", "biopsed"]


def _png_bytes(seed: int, size: tuple[int, int] = (48, 48), mode: str = "RGB", compress_level: int = 6) -> bytes:
    rng = np.random.default_rng(seed)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(10, 240, size=(size[1], size[0], channels), dtype=np.uint8)
    if mode == "RGBA":
        arr[:, :, 3] = 255
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def _write_synthetic_dataset(root: Path, rows: list[dict[str, str]], images: dict[str, bytes]) -> None:
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name, data in images.items():
        (img_dir / name).write_bytes(data)
    with (root / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)


def _make_balanced_synthetic_pool(root: Path) -> None:
    rows = []
    images = {}
    seed = 1
    for c_idx, cls in enumerate(EXPECTED_CLASSES):
        # 10 unique patients per class (60 patients total), reusing raw lesion_id across patients
        for p_idx in range(10):
            pid = f"PAT_{100 + c_idx * 20 + p_idx}"
            lid = str(50 + p_idx)  # intentionally collides across classes!
            iid = f"{pid}_{lid}_{seed}.png"
            mode = "RGBA" if p_idx % 2 == 0 else "RGB"
            images[iid] = _png_bytes(seed, mode=mode)
            rows.append(
                {
                    "patient_id": pid,
                    "lesion_id": lid,
                    "img_id": iid,
                    "diagnostic": cls,
                    "biopsed": "True" if c_idx < 3 else "False",
                }
            )
            seed += 1
    _write_synthetic_dataset(root, rows, images)


def test_reproducible_preparation_and_rgba_determinism(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    _make_balanced_synthetic_pool(ds_dir)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    s1 = prepare_dataset(ds_dir, out1, seed=42, exclusions={}, enforce_expected_exclusions=False)
    s2 = prepare_dataset(ds_dir, out2, seed=42, exclusions={}, enforce_expected_exclusions=False)

    assert s1["artifact_sha256"] == s2["artifact_sha256"]
    assert (out1 / "split_manifest.csv").read_bytes() == (out2 / "split_manifest.csv").read_bytes()
    assert (out1 / "patient_assignments.csv").read_bytes() == (out2 / "patient_assignments.csv").read_bytes()
    assert s1["leakage_checks"]["all_checks_passed"] is True
    assert s1["counts"]["retained_unique_composite_lesions"] == 60
    assert s1["counts"]["retained_color_modes"]["RGBA"] == 30

    # RGBA -> RGB determinism check
    rgba_bytes = _png_bytes(777, mode="RGBA")
    rgb_a, mode_a, w_a, h_a = decode_image_to_rgb(rgba_bytes)
    rgb_b, mode_b, w_b, h_b = decode_image_to_rgb(rgba_bytes)
    assert mode_a == mode_b == "RGBA"
    assert (w_a, h_a) == (w_b, h_b) == (48, 48)
    assert np.array_equal(rgb_a, rgb_b)
    assert compute_decoded_rgb_sha256(rgb_a) == compute_decoded_rgb_sha256(rgb_b)


def test_reencoded_pixel_duplicate_rejected_explicitly(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    b1 = _png_bytes(55, compress_level=0)
    b2 = _png_bytes(55, compress_level=9)
    assert b1 != b2  # different file SHA-256, identical decoded pixels
    rows = [
        {"patient_id": "PAT_1", "lesion_id": "10", "img_id": "PAT_1_10_1.png", "diagnostic": "BCC", "biopsed": "True"},
        {"patient_id": "PAT_2", "lesion_id": "20", "img_id": "PAT_2_20_2.png", "diagnostic": "SCC", "biopsed": "True"},
    ]
    _write_synthetic_dataset(ds_dir, rows, {"PAT_1_10_1.png": b1, "PAT_2_20_2.png": b2})

    with pytest.raises(ValueError, match="decoded-pixel RGB SHA-256 duplicate"):
        prepare_dataset(ds_dir, tmp_path / "out", exclusions={}, enforce_expected_exclusions=False)


def test_corrupt_image_and_invalid_label_fail_explicitly(tmp_path: Path) -> None:
    ds_bad_img = tmp_path / "ds_corrupt"
    _write_synthetic_dataset(
        ds_bad_img,
        [{"patient_id": "PAT_1", "lesion_id": "1", "img_id": "PAT_1_1_1.png", "diagnostic": "ACK", "biopsed": "False"}],
        {"PAT_1_1_1.png": b"\x89PNG\r\n\x1a\nCORRUPT"},
    )
    with pytest.raises(ValueError, match="Failed to decode image"):
        prepare_dataset(ds_bad_img, tmp_path / "out1", exclusions={}, enforce_expected_exclusions=False)

    ds_bad_lbl = tmp_path / "ds_label"
    _write_synthetic_dataset(
        ds_bad_lbl,
        [{"patient_id": "PAT_1", "lesion_id": "1", "img_id": "PAT_1_1_1.png", "diagnostic": "UNKNOWN", "biopsed": "False"}],
        {"PAT_1_1_1.png": _png_bytes(1)},
    )
    with pytest.raises(ValueError, match="Invalid diagnostic label"):
        prepare_dataset(ds_bad_lbl, tmp_path / "out2", exclusions={}, enforce_expected_exclusions=False)


def test_exclusions_removed_cleanly_and_composite_conflicts_rejected(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_excl"
    _make_balanced_synthetic_pool(ds_dir)
    with (ds_dir / "metadata.csv").open(encoding="utf-8") as fh:
        first_img = next(csv.DictReader(fh))["img_id"]
    exclusions = {first_img: {"status": "quarantined", "group_id": "TEST_Q", "reason": "test"}}
    summary = prepare_dataset(
        ds_dir,
        tmp_path / "out_excl",
        exclusions=exclusions,
        enforce_expected_exclusions=True,
    )
    assert summary["counts"]["quarantined_conflicting_files"] == 1
    assert summary["counts"]["retained_images"] == 59
    with (tmp_path / "out_excl" / "split_manifest.csv").open(encoding="utf-8") as fh:
        retained_names = {r["img_id"] for r in csv.DictReader(fh)}
    assert first_img not in retained_names

    # Conflicting labels on same composite (patient_id, lesion_id) must fail
    ds_conflict = tmp_path / "ds_conflict"
    _write_synthetic_dataset(
        ds_conflict,
        [
            {"patient_id": "PAT_1", "lesion_id": "99", "img_id": "a.png", "diagnostic": "BCC", "biopsed": "True"},
            {"patient_id": "PAT_1", "lesion_id": "99", "img_id": "b.png", "diagnostic": "SCC", "biopsed": "True"},
        ],
        {"a.png": _png_bytes(10), "b.png": _png_bytes(11)},
    )
    with pytest.raises(ValueError, match="Conflicting diagnostic labels"):
        prepare_dataset(ds_conflict, tmp_path / "out_conflict", exclusions={}, enforce_expected_exclusions=False)


def test_private_rules_fail_closed(tmp_path):
    import pytest
    from ml.prepare_dataset import build_default_exclusions

    path = tmp_path / "exclusion_manifest.json"
    with pytest.raises(FileNotFoundError):
        build_default_exclusions(path)
    path.write_bytes(b"not approved")
    with pytest.raises(ValueError, match="SHA-256"):
        build_default_exclusions(path)

    with pytest.raises(FileExistsError, match="preserve"):
        prepare_dataset(tmp_path, tmp_path)
    assert path.read_bytes() == b"not approved"
