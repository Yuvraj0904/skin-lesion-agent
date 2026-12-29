"""Synthetic unit tests for Milestone M1 offline dataset audit (ml/audit_dataset.py)."""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.audit_dataset import render_markdown_report, run_audit  # noqa: E402

HEADERS = [
    "patient_id",
    "lesion_id",
    "smoke",
    "drink",
    "background_father",
    "background_mother",
    "age",
    "pesticide",
    "gender",
    "skin_cancer_history",
    "cancer_history",
    "has_piped_water",
    "has_sewage_system",
    "fitspatrick",
    "region",
    "diameter_1",
    "diameter_2",
    "diagnostic",
    "itch",
    "grew",
    "hurt",
    "changed",
    "bleed",
    "elevation",
    "img_id",
    "biopsed",
]


def _make_png_bytes(seed: int, size: tuple[int, int] = (64, 64), mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(seed)
    channels = 4 if mode == "RGBA" else (1 if mode == "L" else 3)
    arr = rng.integers(30, 220, size=(size[1], size[0], channels), dtype=np.uint8)
    if channels == 1:
        arr = arr[:, :, 0]
    img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADERS)
        writer.writeheader()
        for r in rows:
            full = {h: "" for h in HEADERS}
            full.update(r)
            writer.writerow(full)


def _row(pid: str, lid: str, iid: str, diag: str, biopsed: str = "True", **extra: str) -> dict[str, str]:
    base = {
        "patient_id": pid,
        "lesion_id": lid,
        "img_id": iid,
        "diagnostic": diag,
        "biopsed": biopsed,
        "age": "50",
        "gender": "FEMALE",
        "fitspatrick": "3.0",
        "region": "FACE",
        "skin_cancer_history": "False",
    }
    base.update(extra)
    return base


def test_clean_match_inside_zip_and_markdown_render(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    zip_path = images_dir / "imgs_part_1.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("imgs_part_1/PAT_1_10_1.png", _make_png_bytes(1))
        zf.writestr("imgs_part_1/PAT_2_20_2.png", _make_png_bytes(2, size=(80, 60)))
        zf.writestr("imgs_part_1/PAT_3_30_3.png", _make_png_bytes(3, mode="RGBA"))

    _write_csv(
        tmp_path / "metadata.csv",
        [
            _row("PAT_1", "10", "PAT_1_10_1.png", "BCC", "True"),
            _row("PAT_2", "20", "PAT_2_20_2.png", "ACK", "False", fitspatrick="2.0"),
            _row("PAT_3", "30", "PAT_3_30_3.png", "MEL", "True", fitspatrick="6.0"),
        ],
    )

    audit = run_audit(tmp_path)
    assert audit["metadata_schema"]["row_count"] == 3
    assert audit["metadata_schema"]["column_count"] == 26
    assert audit["image_mapping"]["matched_count"] == 3
    assert audit["image_mapping"]["missing_file_count"] == 0
    assert audit["image_mapping"]["unindexed_file_count"] == 0
    assert audit["image_mapping"]["corrupt_image_count"] == 0
    assert audit["image_properties"]["unusual_mode_count"] == 1
    assert audit["provenance"]["archives"][0]["sha256"] is not None
    assert audit["class_distribution"]["MEL"]["unique_patient_count"] == 1
    assert audit["class_distribution"]["MEL"]["biopsed_true"] == 1
    assert audit["class_distribution"]["ACK"]["biopsed_false"] == 1
    assert audit["demographics"]["fitspatrick_unique_patients"]["6"] == 1

    md = render_markdown_report(audit)
    assert "# DermaGuard AI" in md
    assert "CC BY 4.0" in md
    assert "`MEL`" in md


def test_detects_missing_unindexed_and_corrupted_images(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "PAT_1_10_1.png").write_bytes(_make_png_bytes(11))
    (images_dir / "PAT_2_20_2.png").write_bytes(b"\x89PNG\r\n\x1a\nCORRUPT")
    (images_dir / "PAT_9_90_9.png").write_bytes(_make_png_bytes(99))

    _write_csv(
        tmp_path / "metadata.csv",
        [
            _row("PAT_1", "10", "PAT_1_10_1.png", "BCC"),
            _row("PAT_2", "20", "PAT_2_20_2.png", "SCC"),
            _row("PAT_3", "30", "PAT_3_30_3.png", "NEV", "False"),  # missing on disk
        ],
    )

    audit = run_audit(tmp_path)
    assert audit["image_mapping"]["missing_files"] == ["PAT_3_30_3.png"]
    assert audit["image_mapping"]["unindexed_files"] == ["PAT_9_90_9.png"]
    assert audit["image_mapping"]["corrupt_image_count"] == 1
    assert audit["image_mapping"]["corrupt_images"][0]["img_id"] == "PAT_2_20_2.png"


def test_detects_exact_and_near_duplicates_across_patients(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    dup_bytes = _make_png_bytes(42, size=(96, 96))
    # Create a near-duplicate by slightly tweaking brightness of one pixel band
    base_img = Image.open(io.BytesIO(dup_bytes)).convert("RGB")
    arr = np.asarray(base_img, dtype=np.int16)
    arr_near = np.clip(arr + 2, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr_near, mode="RGB").save(buf, format="PNG")
    near_bytes = buf.getvalue()

    (images_dir / "PAT_1_10_1.png").write_bytes(dup_bytes)
    (images_dir / "PAT_2_20_2.png").write_bytes(dup_bytes)   # exact dup, diff patient & label
    (images_dir / "PAT_3_30_3.png").write_bytes(near_bytes)  # near dup, diff patient

    _write_csv(
        tmp_path / "metadata.csv",
        [
            _row("PAT_1", "10", "PAT_1_10_1.png", "BCC"),
            _row("PAT_2", "20", "PAT_2_20_2.png", "MEL"),
            _row("PAT_3", "30", "PAT_3_30_3.png", "BCC"),
        ],
    )

    audit = run_audit(tmp_path)
    exact = audit["duplicates"]["exact_sha256"]
    assert exact["group_count"] == 1
    assert exact["cross_patient_group_count"] == 1
    assert exact["conflicting_label_group_count"] == 1

    phash_s = audit["duplicates"]["phash_strict"]
    assert phash_s["candidate_pair_count"] >= 1
    assert phash_s["cross_patient_pair_count"] >= 1


def test_detects_conflicting_lesion_labels_multiclass_patient_missing_and_invalid(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    for idx, name in enumerate(
        ["PAT_1_10_1.png", "PAT_1_10_2.png", "PAT_1_11_3.png", "PAT_2_10_4.png", "PAT_3_30_5.png", "PAT_4_40_6.png"]
    ):
        (images_dir / name).write_bytes(_make_png_bytes(100 + idx))

    _write_csv(
        tmp_path / "metadata.csv",
        [
            _row("PAT_1", "10", "PAT_1_10_1.png", "BCC"),
            _row("PAT_1", "10", "PAT_1_10_2.png", "SCC"),       # conflicting label on lesion 10
            _row("PAT_1", "11", "PAT_1_11_3.png", "ACK", "False"),  # multiclass patient PAT_1
            _row("PAT_2", "10", "PAT_2_10_4.png", "BCC"),       # lesion 10 mapped to >1 patient
            _row("PAT_3", "30", "PAT_3_30_5.png", "BOGUS"),     # invalid class label
            _row("PAT_4", "40", "PAT_4_40_6.png", "", ""),      # missing label & biopsed, blank age
        ],
    )
    # Remove age on last row via rewrite (preserve exact column count)
    csv_text = (tmp_path / "metadata.csv").read_text(encoding="utf-8")
    csv_text = csv_text.replace("PAT_4,40,,,,,50", "PAT_4,40,,,,,")
    (tmp_path / "metadata.csv").write_text(csv_text, encoding="utf-8")

    audit = run_audit(tmp_path)
    assert audit["identifiers"]["lesions_with_conflicting_labels_count"] == 1
    assert audit["identifiers"]["lesions_with_multiple_patients_count"] == 1
    assert audit["identifiers"]["patients_with_multiple_classes_count"] == 1
    assert audit["metadata_schema"]["invalid_label_count"] == 1
    assert audit["metadata_schema"]["missing_label_count"] == 1
    assert audit["metadata_schema"]["missing_by_column"]["diagnostic"]["missing_count"] == 1
    assert audit["metadata_schema"]["missing_by_column"]["biopsed"]["missing_count"] == 1
    assert audit["metadata_schema"]["missing_by_column"]["age"]["missing_count"] == 1
    assert audit["biopsy_distribution_overall"]["missing_or_invalid"] == 1
