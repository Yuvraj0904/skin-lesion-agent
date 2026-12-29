"""Reproducible, leakage-safe PAD-UFES-20 dataset preparation pipeline (Milestone M2).

Implements:
- Logical quarantine of the 12 conflicting exact SHA-256 duplicate groups (24 files)
  and one pixel-identical conflicting pair (2 files).
- Deterministic deduplication of three same-label pairs via private decisions.
- Cached read-only archive inspection (original dataset files are NEVER modified).
- Exact original-file SHA-256 AND deterministic decoded-pixel RGB SHA-256 hashing.
  Any unexpected duplicate decoded-pixel hash remaining after logical exclusions
  raises an explicit error rather than silently crossing splits.
- Strict composite lesion key ``(patient_id, lesion_id)`` (never raw ``lesion_id``).
- Deterministic patient-grouped multilabel-balanced two-level split:
  ``85% dev`` (with 5 patient-grouped CV folds ``0..4``; fold ``0`` mapped as
  default ``val`` and folds ``1..4`` as default ``train``) + ``15% test``
  (frozen holdout, untouched during model selection and tuning).
- Zero resizing and zero demographic/clinical metadata in model-facing outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image, ImageOps

PIPELINE_VERSION = "1.0.0"
DEFAULT_SEED = 42
EXPECTED_CLASSES: tuple[str, ...] = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
EXPECTED_CLASS_SET = frozenset(EXPECTED_CLASSES)
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
DEFAULT_DEV_FRACTION = 0.85
DEFAULT_TEST_FRACTION = 0.15
DEFAULT_NUM_DEV_FOLDS = 5
MAX_UNCOMPRESSED_IMAGE_BYTES = 80 * 1024 * 1024  # 80 MiB zip-bomb safety guard


PROVENANCE: dict[str, str] = {
    "dataset_name": "PAD-UFES-20",
    "version": "1",
    "doi": "10.17632/zr7vgbcyr2.1",
    "official_source": "https://data.mendeley.com/datasets/zr7vgbcyr2/1",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "citation": "Pacheco, A. G. C., et al. (2020). PAD-UFES-20. Data in Brief, 32, 106221.",
    "rgb_decode_procedure": (
        "PIL Image.open -> ImageOps.exif_transpose -> .convert('RGB') "
        "(all PAD-UFES-20 RGBA images verified 100% opaque in M1 forensic audit; no resizing)"
    ),
    "decoded_pixel_hash_procedure": (
        "SHA-256 over UTF-8 header 'RGB:<W>x<H>:uint8:' concatenated with C-contiguous uint8 RGB bytes"
    ),
}

DATASET_LIMITATIONS: list[str] = [
    "Only 36 independent MEL patients (52 images); held-out test metrics on MEL will have wide confidence intervals.",
    "Fitzpatrick phototypes V (8 patients, 10 images) and VI (1 patient, 1 image) are severely underrepresented; fairness on darker skin tones is unvalidated.",
    "Single-center Brazilian dermatological assistance clinic acquisition context (Espirito Santo).",
    "Biopsy status and demographic completeness align with disjoint patient-ID blocks (PAT_8..PAT_995 HAS_FITZ vs PAT_996..PAT_2162 NO_FITZ, 100% non-biopsied); metadata MUST NOT be fed to the image-only CNN.",
    "Not proof of generalization to arbitrary consumer home smartphone photographs or unseen skin conditions.",
    "The 13 conflicting-label duplicate pairs (26 quarantined files) have no recoverable clinical ground truth in the supplied files.",
    "Existing image_quality.py blur_poor_threshold=100.0 flags ~70% of real PAD-UFES-20 images (incl. 80.8% of MEL) and MUST NOT be used as an automatic exclusion or ML abstention rule.",
]

SPLIT_MANIFEST_COLUMNS: tuple[str, ...] = (
    "img_id",
    "source_location",
    "patient_id",
    "lesion_id",
    "composite_lesion_key",
    "diagnostic",
    "biopsed_audit_only",
    "patient_id_block",
    "original_file_sha256",
    "decoded_rgb_sha256",
    "original_mode",
    "width",
    "height",
    "outer_split",
    "dev_fold",
    "assigned_split",
    "status",
    "reason",
)

PATIENT_MANIFEST_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "patient_id_block",
    "image_count",
    "composite_lesion_count",
    "classes_present",
    "outer_split",
    "dev_fold",
    "assigned_split",
)


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------

def make_composite_lesion_key(patient_id: str, lesion_id: str) -> str:
    return f"{patient_id}::{lesion_id}"


def classify_patient_id_block(patient_id: str) -> str:
    """Classify patient_id into the two M1-verified numeric cohorts."""
    parts = patient_id.split("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        num = int(parts[1])
        return "HAS_FITZ_BLOCK_8_995" if num <= 995 else "NO_FITZ_BLOCK_996_2162"
    return "OTHER"


def decode_image_to_rgb(raw_bytes: bytes) -> tuple[np.ndarray, str, int, int]:
    """Deterministically decode raw image bytes into a C-contiguous uint8 RGB array.

    Raises ValueError on corrupted, truncated, or invalid images (never drops silently).
    """
    if not raw_bytes:
        raise ValueError("Empty image byte buffer.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            original_mode = str(img.mode)
            if original_mode not in {"RGB", "RGBA", "L", "LA", "P", "CMYK", "1"}:
                raise ValueError(f"Unsupported image color mode: {original_mode!r}")
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode == "RGBA":
                # Verify alpha explicitly before lossless drop? Note: M1 verified all 1,440
                # PAD-UFES-20 RGBA images are 100% opaque. Still convert deterministically.
                rgb_img = transposed.convert("RGB")
            else:
                rgb_img = transposed.convert("RGB")
            rgb_arr = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Failed to decode image bytes: {type(exc).__name__}: {exc}") from exc

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError(f"Decoded array is not 3-channel RGB (shape={rgb_arr.shape}).")
    height, width = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Decoded image has invalid dimensions ({width}x{height}).")
    return rgb_arr, original_mode, width, height


def compute_file_sha256(raw_bytes: bytes) -> str:
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_decoded_rgb_sha256(rgb_arr: np.ndarray) -> str:
    """Compute SHA-256 over canonical dimensions + dtype header + raw RGB bytes."""
    arr = np.ascontiguousarray(rgb_arr, dtype=np.uint8)
    height, width, channels = arr.shape
    if channels != 3:
        raise ValueError(f"Expected 3-channel RGB array, got shape {arr.shape}.")
    digest = hashlib.sha256()
    digest.update(f"RGB:{width}x{height}:uint8:".encode("utf-8"))
    digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


def build_default_exclusions(manifest: Path | None = None) -> dict[str, dict[str, str]]:
    """Read the approved private decisions, verifying the exact bytes before parsing."""
    if __package__:
        from .data_loading import EXPECTED_MANIFEST_SHA256
    else:
        from data_loading import EXPECTED_MANIFEST_SHA256

    name = "exclusion_manifest.json"
    path = manifest or Path(__file__).resolve().parent / "reports" / name
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != EXPECTED_MANIFEST_SHA256[name]:
        raise ValueError("Private exclusion manifest SHA-256 mismatch")
    rows = json.loads(payload)["records"]
    rules = {row["img_id"]: {key: row[key] for key in ("status", "group_id", "reason")}
             for row in rows}
    if len(rows) != 29 or len(rules) != len(rows):
        raise ValueError("Expected 29 distinct approved exclusions")
    return rules
    return exclusions


def _parse_bool_strict(raw: str, *, field_name: str, img_id: str) -> bool:
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError(f"Invalid boolean {field_name}={raw!r} for img_id={img_id!r}.")


def _deterministic_tie_hash(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def _greedy_multilabel_group_assign(
    patient_records: dict[str, dict[str, Any]],
    *,
    target_fractions: list[float],
    seed: int,
) -> list[str]:
    """Deterministically assign each patient_id into one of ``len(target_fractions)`` bins.

    Returns a list of bin indices aligned with ``sorted(patient_records.keys())``?
    Actually returns dict mapping patient_id -> bin index (as stringified helper outside).
    """
    n_bins = len(target_fractions)
    if n_bins < 2:
        raise ValueError("Need at least 2 bins for splitting.")
    total_frac = sum(target_fractions)
    if abs(total_frac - 1.0) > 1e-6:
        raise ValueError(f"target_fractions must sum to 1.0 (got {total_frac}).")

    # Global class & block totals across patients
    global_class_imgs: dict[str, int] = {c: 0 for c in EXPECTED_CLASSES}
    global_class_pats: dict[str, int] = {c: 0 for c in EXPECTED_CLASSES}
    global_block_pats: Counter[str] = Counter()
    global_total_imgs = 0
    global_total_pats = len(patient_records)

    for info in patient_records.values():
        global_total_imgs += info["image_count"]
        global_block_pats[info["patient_id_block"]] += 1
        for c, cnt in info["class_counts"].items():
            if cnt > 0:
                global_class_imgs[c] += cnt
                global_class_pats[c] += 1

    # Rank classes from rarest patient count to most common
    class_rank = {
        c: rank
        for rank, c in enumerate(
            sorted(EXPECTED_CLASSES, key=lambda cls: (global_class_pats[cls], global_class_imgs[cls], cls))
        )
    }

    # Sort patients: rarest class first, then largest image count, then deterministic seeded hash
    def _sort_key(pid: str) -> tuple[int, int, str]:
        info = patient_records[pid]
        present = [c for c, cnt in info["class_counts"].items() if cnt > 0]
        rarest = min(class_rank[c] for c in present)
        return (rarest, -info["image_count"], _deterministic_tie_hash(seed, pid))

    ordered_pids = sorted(patient_records.keys(), key=_sort_key)

    # Precompute target matrices
    target_class_pats = [
        {c: global_class_pats[c] * frac for c in EXPECTED_CLASSES} for frac in target_fractions
    ]
    target_class_imgs = [
        {c: global_class_imgs[c] * frac for c in EXPECTED_CLASSES} for frac in target_fractions
    ]
    target_total_pats = [global_total_pats * frac for frac in target_fractions]
    target_block_pats = [
        {b: global_block_pats[b] * frac for b in global_block_pats} for frac in target_fractions
    ]

    bin_class_pats = [{c: 0 for c in EXPECTED_CLASSES} for _ in range(n_bins)]
    bin_class_imgs = [{c: 0 for c in EXPECTED_CLASSES} for _ in range(n_bins)]
    bin_total_pats = [0 for _ in range(n_bins)]
    bin_block_pats = [Counter() for _ in range(n_bins)]

    assignments: dict[str, int] = {}

    for pid in ordered_pids:
        info = patient_records[pid]
        present_classes = [c for c, cnt in info["class_counts"].items() if cnt > 0]
        blk = info["patient_id_block"]

        best_bin = 0
        best_cost: tuple[float, float, float, int] | None = None

        for b_idx in range(n_bins):
            # Incremental normalized squared error on class patient counts (primary),
            # class image counts (secondary), and block/total patient balance (tertiary).
            pat_delta = 0.0
            img_delta = 0.0
            for c in present_classes:
                t_p = max(target_class_pats[b_idx][c], 1.0)
                cur_p = bin_class_pats[b_idx][c]
                pat_delta += (((cur_p + 1) - target_class_pats[b_idx][c]) ** 2 - (cur_p - target_class_pats[b_idx][c]) ** 2) / t_p

                cnt = info["class_counts"][c]
                t_i = max(target_class_imgs[b_idx][c], 1.0)
                cur_i = bin_class_imgs[b_idx][c]
                img_delta += (((cur_i + cnt) - target_class_imgs[b_idx][c]) ** 2 - (cur_i - target_class_imgs[b_idx][c]) ** 2) / t_i

            t_bp = max(target_block_pats[b_idx][blk], 1.0)
            cur_bp = bin_block_pats[b_idx][blk]
            blk_delta = (((cur_bp + 1) - target_block_pats[b_idx][blk]) ** 2 - (cur_bp - target_block_pats[b_idx][blk]) ** 2) / t_bp

            t_tot = max(target_total_pats[b_idx], 1.0)
            cur_tot = bin_total_pats[b_idx]
            tot_delta = (((cur_tot + 1) - target_total_pats[b_idx]) ** 2 - (cur_tot - target_total_pats[b_idx]) ** 2) / t_tot

            cost = (pat_delta + 0.35 * img_delta, blk_delta + tot_delta, bin_total_pats[b_idx] / t_tot, b_idx)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_bin = b_idx

        assignments[pid] = best_bin
        bin_total_pats[best_bin] += 1
        bin_block_pats[best_bin][blk] += 1
        for c in present_classes:
            bin_class_pats[best_bin][c] += 1
            bin_class_imgs[best_bin][c] += info["class_counts"][c]

    return assignments  # type: ignore[return-value]


def assign_patient_splits(
    retained_rows: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    dev_fraction: float = DEFAULT_DEV_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    num_dev_folds: int = DEFAULT_NUM_DEV_FOLDS,
) -> dict[str, dict[str, Any]]:
    """Assign each patient_id to outer_split ('dev'|'test') and dev_fold (0..K-1|None)."""
    patient_records: dict[str, dict[str, Any]] = {}
    for row in retained_rows:
        pid = row["patient_id"]
        if pid not in patient_records:
            patient_records[pid] = {
                "patient_id": pid,
                "patient_id_block": row["patient_id_block"],
                "image_count": 0,
                "composite_lesions": set(),
                "class_counts": {c: 0 for c in EXPECTED_CLASSES},
            }
        rec = patient_records[pid]
        rec["image_count"] += 1
        rec["composite_lesions"].add(row["composite_lesion_key"])
        rec["class_counts"][row["diagnostic"]] += 1

    # Level 1: Outer split (85% dev / 15% test)
    outer_bins: dict[str, int] = _greedy_multilabel_group_assign(  # type: ignore[assignment]
        patient_records,
        target_fractions=[dev_fraction, test_fraction],
        seed=seed,
    )
    dev_patients = {
        pid: info for pid, info in patient_records.items() if outer_bins[pid] == 0
    }

    # Level 2: 5 patient-grouped CV folds strictly inside dev pool
    fold_bins: dict[str, int] = _greedy_multilabel_group_assign(  # type: ignore[assignment]
        dev_patients,
        target_fractions=[1.0 / num_dev_folds] * num_dev_folds,
        seed=seed + 1000,
    )

    result: dict[str, dict[str, Any]] = {}
    for pid in sorted(patient_records.keys()):
        info = patient_records[pid]
        classes_present = sorted(c for c, cnt in info["class_counts"].items() if cnt > 0)
        if outer_bins[pid] == 1:
            outer_split = "test"
            dev_fold: int | None = None
            assigned_split = "test"
        else:
            outer_split = "dev"
            dev_fold = int(fold_bins[pid])
            # Default convenience single-split view: fold 0 = val, folds 1..4 = train.
            assigned_split = "val" if dev_fold == 0 else "train"

        result[pid] = {
            "patient_id": pid,
            "patient_id_block": info["patient_id_block"],
            "image_count": info["image_count"],
            "composite_lesion_count": len(info["composite_lesions"]),
            "classes_present": "|".join(classes_present),
            "outer_split": outer_split,
            "dev_fold": dev_fold,
            "assigned_split": assigned_split,
        }
    return result


# ---------------------------------------------------------------------------
# Read-only archive/directory image loader with cached ZipFile handles
# ---------------------------------------------------------------------------

def _index_image_sources(dataset_dir: Path, stack: ExitStack) -> dict[str, tuple[str, Any]]:
    """Index unique image filenames to (source_location, reader_callable)."""
    index: dict[str, tuple[str, Any]] = {}
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext == ".zip":
            zf = stack.enter_context(zipfile.ZipFile(path, "r"))
            rel_zip = str(path.relative_to(dataset_dir)).replace("\\", "/")
            for info in sorted(zf.infolist(), key=lambda z: z.filename):
                if info.is_dir():
                    continue
                if "__MACOSX/" in info.filename or Path(info.filename).name.startswith("._"):
                    continue
                if Path(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                fname = Path(info.filename).name
                if fname in index:
                    raise ValueError(
                        f"Duplicate image filename {fname!r} found across sources: "
                        f"{index[fname][0]} and {rel_zip}::{info.filename}"
                    )
                if info.file_size > MAX_UNCOMPRESSED_IMAGE_BYTES:
                    raise ValueError(
                        f"Image {fname!r} exceeds safety size limit ({info.file_size} bytes)."
                    )
                source_loc = f"{rel_zip}::{info.filename}"

                def _read_zip(z_handle: zipfile.ZipFile = zf, member_info: zipfile.ZipInfo = info) -> bytes:
                    return z_handle.read(member_info)

                index[fname] = (source_loc, _read_zip)
        elif ext in IMAGE_EXTENSIONS:
            fname = path.name
            rel_path = str(path.relative_to(dataset_dir)).replace("\\", "/")
            if fname in index:
                raise ValueError(
                    f"Duplicate image filename {fname!r} found across sources: "
                    f"{index[fname][0]} and {rel_path}"
                )
            index[fname] = (rel_path, path.read_bytes)
    return index


# ---------------------------------------------------------------------------
# Leakage verification helper (reusable by tests!)
# ---------------------------------------------------------------------------

def verify_no_leakage(
    retained_records: list[dict[str, Any]],
    *,
    excluded_filenames: set[str] | None = None,
) -> dict[str, Any]:
    """Assert zero leakage across outer splits AND across all 5 dev folds."""
    def _check_partitions(groups: dict[str, list[dict[str, Any]]], label: str) -> dict[str, int]:
        keys = sorted(groups.keys())
        overlaps = {
            "patient_id": 0,
            "composite_lesion_key": 0,
            "original_file_sha256": 0,
            "decoded_rgb_sha256": 0,
        }
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                g1, g2 = groups[keys[i]], groups[keys[j]]
                for field in overlaps:
                    s1 = {str(r[field]) for r in g1}
                    s2 = {str(r[field]) for r in g2}
                    shared = s1 & s2
                    if shared:
                        overlaps[field] += len(shared)
                        raise ValueError(
                            f"Leakage detected ({label}) between {keys[i]} and {keys[j]} "
                            f"on field {field!r}: {len(shared)} overlapping value(s)."
                        )
        return overlaps

    # 1. Check train / val / test
    by_assigned: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # 2. Check all 6 atomic partitions: dev_fold_0..4 and test
    by_atomic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    # 3. Check each patient has exactly one split assignment & no duplicate img_id
    pat_splits: dict[str, set[str]] = defaultdict(set)
    seen_imgs: set[str] = set()

    for r in retained_records:
        iid = r["img_id"]
        if iid in seen_imgs:
            raise ValueError(f"Duplicate retained img_id in split manifest: {iid}")
        seen_imgs.add(iid)
        if excluded_filenames and iid in excluded_filenames:
            raise ValueError(f"Excluded filename leaked into retained split manifest: {iid}")
        if r["diagnostic"] not in EXPECTED_CLASS_SET:
            raise ValueError(f"Invalid diagnostic label {r['diagnostic']!r} for {iid}")

        by_assigned[r["assigned_split"]].append(r)
        atomic_key = "test" if r["outer_split"] == "test" else f"dev_fold_{r['dev_fold']}"
        by_atomic[atomic_key].append(r)
        pat_splits[r["patient_id"]].add(atomic_key)

    multi_pat = {pid: sorted(s) for pid, s in pat_splits.items() if len(s) > 1}
    if multi_pat:
        raise ValueError(f"Patient(s) assigned to multiple splits: {list(multi_pat.items())[:5]}")

    assigned_overlaps = _check_partitions(by_assigned, "assigned_split(train/val/test)")
    atomic_overlaps = _check_partitions(by_atomic, "atomic(dev_fold_0..4/test)")

    return {
        "assigned_split_overlaps": assigned_overlaps,
        "atomic_fold_overlaps": atomic_overlaps,
        "duplicate_retained_img_count": 0,
        "excluded_in_retained_count": 0,
        "patients_with_multiple_assignments": 0,
        "all_checks_passed": True,
    }


def _summarize_partition(records: list[dict[str, Any]]) -> dict[str, Any]:
    patients = {r["patient_id"] for r in records}
    comp_lesions = {r["composite_lesion_key"] for r in records}
    by_class: dict[str, dict[str, Any]] = {}
    for c in EXPECTED_CLASSES:
        c_rows = [r for r in records if r["diagnostic"] == c]
        by_class[c] = {
            "images": len(c_rows),
            "composite_lesions": len({r["composite_lesion_key"] for r in c_rows}),
            "patients": len({r["patient_id"] for r in c_rows}),
            "biopsed_true": sum(1 for r in c_rows if r["biopsed_audit_only"] == "true"),
            "biopsed_false": sum(1 for r in c_rows if r["biopsed_audit_only"] == "false"),
        }
    biopsed_true = sum(1 for r in records if r["biopsed_audit_only"] == "true")
    blocks_imgs = dict(sorted(Counter(r["patient_id_block"] for r in records).items()))
    block_pats_map: dict[str, set[str]] = defaultdict(set)
    for r in records:
        block_pats_map[r["patient_id_block"]].add(r["patient_id"])
    blocks_pats = {k: len(v) for k, v in sorted(block_pats_map.items())}
    return {
        "images": len(records),
        "composite_lesions": len(comp_lesions),
        "patients": len(patients),
        "biopsed_true": biopsed_true,
        "biopsed_false": len(records) - biopsed_true,
        "biopsed_true_pct": round(100.0 * biopsed_true / len(records), 2) if records else 0.0,
        "patient_id_block_images": blocks_imgs,
        "patient_id_block_patients": blocks_pats,
        "by_class": by_class,
    }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _render_csv_text(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: "" if row.get(c) is None else row.get(c, "") for c in columns})
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main preparation pipeline
# ---------------------------------------------------------------------------

def prepare_dataset(
    dataset_dir: Path,
    output_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    dev_fraction: float = DEFAULT_DEV_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    num_dev_folds: int = DEFAULT_NUM_DEV_FOLDS,
    exclusions: dict[str, dict[str, str]] | None = None,
    enforce_expected_exclusions: bool = True,
) -> dict[str, Any]:
    """Execute deterministic, leakage-safe PAD-UFES-20 dataset preparation."""
    # The private input is also one of the historical outputs. Never replace
    # approved assignments when a caller reuses the original reports directory.
    for name in ("exclusion_manifest.json", "split_manifest.csv", "patient_assignments.csv"):
        if (output_dir / name).exists():
            raise FileExistsError("Choose a new output directory to preserve existing manifests")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    metadata_path = dataset_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found in: {dataset_dir}")

    exclusion_map = build_default_exclusions() if exclusions is None else dict(exclusions)

    # Read metadata strictly
    raw_csv_bytes = metadata_path.read_bytes()
    metadata_sha256 = compute_file_sha256(raw_csv_bytes)
    csv_text = raw_csv_bytes.decode("utf-8-sig", errors="strict")
    reader = csv.DictReader(io.StringIO(csv_text))
    required_cols = {"patient_id", "lesion_id", "img_id", "diagnostic", "biopsed"}
    missing_cols = required_cols - set(reader.fieldnames or [])
    if missing_cols:
        raise ValueError(f"metadata.csv missing required columns: {sorted(missing_cols)}")

    raw_rows = list(reader)
    if not raw_rows:
        raise ValueError("metadata.csv contains zero rows.")

    # Verify all configured exclusions exist if enforcing PAD-UFES-20 rules
    meta_img_ids = [r["img_id"].strip() for r in raw_rows]
    if len(meta_img_ids) != len(set(meta_img_ids)):
        raise ValueError("Duplicate img_id found in metadata.csv.")
    meta_img_set = set(meta_img_ids)
    if enforce_expected_exclusions:
        missing_excl = sorted(set(exclusion_map.keys()) - meta_img_set)
        if missing_excl:
            raise ValueError(f"Configured exclusion file(s) absent from metadata.csv: {missing_excl}")

    # Decode & hash EVERY image read-only with cached ZipFile handles
    excluded_records: list[dict[str, Any]] = []
    retained_raw: list[dict[str, Any]] = []
    comp_lesion_labels: dict[str, set[str]] = defaultdict(set)

    with ExitStack() as stack:
        image_index = _index_image_sources(dataset_dir, stack)
        missing_files = sorted(meta_img_set - set(image_index.keys()))
        if missing_files:
            raise FileNotFoundError(
                f"{len(missing_files)} image(s) listed in metadata.csv missing on disk/archives: "
                f"{missing_files[:10]}"
            )
        unindexed_files = sorted(set(image_index.keys()) - meta_img_set)
        if unindexed_files:
            raise ValueError(
                f"{len(unindexed_files)} unindexed image file(s) present: {unindexed_files[:10]}"
            )

        for row in sorted(raw_rows, key=lambda r: r["img_id"].strip()):
            img_id = row["img_id"].strip()
            pid = row["patient_id"].strip()
            lid = row["lesion_id"].strip()
            diag = row["diagnostic"].strip()
            if not pid or not lid or not img_id:
                raise ValueError(f"Missing identifier in row: {row}")
            if diag not in EXPECTED_CLASS_SET:
                raise ValueError(f"Invalid diagnostic label {diag!r} for img_id={img_id!r}.")
            biopsed = _parse_bool_strict(row["biopsed"], field_name="biopsed", img_id=img_id)

            source_loc, reader_fn = image_index[img_id]
            raw_bytes = reader_fn()
            file_sha = compute_file_sha256(raw_bytes)
            rgb_arr, original_mode, width, height = decode_image_to_rgb(raw_bytes)
            pixel_sha = compute_decoded_rgb_sha256(rgb_arr)

            comp_key = make_composite_lesion_key(pid, lid)
            pid_block = classify_patient_id_block(pid)

            base_rec: dict[str, Any] = {
                "img_id": img_id,
                "source_location": source_loc,
                "patient_id": pid,
                "lesion_id": lid,
                "composite_lesion_key": comp_key,
                "diagnostic": diag,
                "biopsed_audit_only": "true" if biopsed else "false",
                "patient_id_block": pid_block,
                "original_file_sha256": file_sha,
                "decoded_rgb_sha256": pixel_sha,
                "original_mode": original_mode,
                "width": width,
                "height": height,
            }

            if img_id in exclusion_map:
                ex = exclusion_map[img_id]
                excluded_records.append(
                    {
                        **base_rec,
                        "status": ex["status"],
                        "group_id": ex["group_id"],
                        "reason": ex["reason"],
                    }
                )
            else:
                comp_lesion_labels[comp_key].add(diag)
                retained_raw.append(
                    {
                        **base_rec,
                        "status": "retained",
                        "reason": "clean_pool",
                    }
                )

    # Guard: zero conflicting composite lesion keys in retained pool
    comp_conflicts = {k: sorted(v) for k, v in comp_lesion_labels.items() if len(v) > 1}
    if comp_conflicts:
        raise ValueError(
            f"Conflicting diagnostic labels on composite (patient_id, lesion_id) keys: {comp_conflicts}"
        )

    # Guard: zero unexpected exact file or decoded-pixel duplicates remaining in retained pool
    file_sha_seen: dict[str, str] = {}
    pixel_sha_seen: dict[str, str] = {}
    unexpected_file_dups: list[tuple[str, str]] = []
    unexpected_pixel_dups: list[tuple[str, str]] = []
    for rec in retained_raw:
        if rec["original_file_sha256"] in file_sha_seen:
            unexpected_file_dups.append((file_sha_seen[rec["original_file_sha256"]], rec["img_id"]))
        else:
            file_sha_seen[rec["original_file_sha256"]] = rec["img_id"]
        if rec["decoded_rgb_sha256"] in pixel_sha_seen:
            unexpected_pixel_dups.append((pixel_sha_seen[rec["decoded_rgb_sha256"]], rec["img_id"]))
        else:
            pixel_sha_seen[rec["decoded_rgb_sha256"]] = rec["img_id"]

    if unexpected_file_dups:
        raise ValueError(
            f"Unexpected exact file SHA-256 duplicate(s) remain in retained pool: {unexpected_file_dups}"
        )
    if unexpected_pixel_dups:
        raise ValueError(
            f"Unexpected decoded-pixel RGB SHA-256 duplicate(s) remain in retained pool: {unexpected_pixel_dups}"
        )

    # Deterministic patient-grouped two-level split
    patient_assignments = assign_patient_splits(
        retained_raw,
        seed=seed,
        dev_fraction=dev_fraction,
        test_fraction=test_fraction,
        num_dev_folds=num_dev_folds,
    )

    retained_records: list[dict[str, Any]] = []
    for rec in retained_raw:
        pa = patient_assignments[rec["patient_id"]]
        retained_records.append(
            {
                **rec,
                "outer_split": pa["outer_split"],
                "dev_fold": pa["dev_fold"],
                "assigned_split": pa["assigned_split"],
            }
        )

    # Verify all leakage constraints mathematically
    excluded_name_set = {r["img_id"] for r in excluded_records}
    leakage_audit = verify_no_leakage(retained_records, excluded_filenames=excluded_name_set)

    # Render deterministic CSV/JSON outputs (no volatile timestamps inside hashed manifests!)
    split_csv_text = _render_csv_text(retained_records, SPLIT_MANIFEST_COLUMNS)
    patient_rows = [patient_assignments[pid] for pid in sorted(patient_assignments.keys())]
    patient_csv_text = _render_csv_text(patient_rows, PATIENT_MANIFEST_COLUMNS)
    exclusion_payload = {
        "pipeline_version": PIPELINE_VERSION,
        "dataset_name": PROVENANCE["dataset_name"],
        "metadata_csv_sha256": metadata_sha256,
        "quarantined_count": sum(1 for r in excluded_records if r["status"] == "quarantined"),
        "deduplicated_dropped_count": sum(1 for r in excluded_records if r["status"] == "deduplicated_dropped"),
        "total_excluded_count": len(excluded_records),
        "records": sorted(excluded_records, key=lambda r: (r["group_id"], r["img_id"])),
    }
    exclusion_json_text = json.dumps(exclusion_payload, indent=2, sort_keys=True) + "\n"

    # Summarize partitions
    by_outer = {
        "dev": _summarize_partition([r for r in retained_records if r["outer_split"] == "dev"]),
        "test": _summarize_partition([r for r in retained_records if r["outer_split"] == "test"]),
    }
    by_assigned = {
        s: _summarize_partition([r for r in retained_records if r["assigned_split"] == s])
        for s in ("train", "val", "test")
    }
    by_dev_fold = {
        f"fold_{k}": _summarize_partition(
            [r for r in retained_records if r["outer_split"] == "dev" and r["dev_fold"] == k]
        )
        for k in range(num_dev_folds)
    }

    summary_payload: dict[str, Any] = {
        "pipeline_version": PIPELINE_VERSION,
        "provenance": PROVENANCE,
        "metadata_csv_sha256": metadata_sha256,
        "split_strategy": {
            "name": "two_level_patient_grouped_multilabel_greedy_balance",
            "group_key": "patient_id",
            "canonical_lesion_key": "(patient_id, lesion_id)",
            "seed": seed,
            "dev_fraction": dev_fraction,
            "test_fraction": test_fraction,
            "num_dev_folds": num_dev_folds,
            "default_val_fold": 0,
            "note": (
                "Held-out outer test split (15% of patients) is strictly frozen and untouched "
                "during model selection, hyperparameter tuning, early stopping, temperature "
                "scaling, and threshold selection. Inside dev (85%), 5 patient-grouped folds "
                "rotate as validation during CV; fold 0 is exposed as default 'val' and folds "
                "1..4 as default 'train' for single-run inspection."
            ),
        },
        "counts": {
            "raw_metadata_rows": len(raw_rows),
            "quarantined_conflicting_files": exclusion_payload["quarantined_count"],
            "deduplicated_redundant_files": exclusion_payload["deduplicated_dropped_count"],
            "retained_images": len(retained_records),
            "retained_unique_patients": len(patient_assignments),
            "retained_unique_composite_lesions": len({r["composite_lesion_key"] for r in retained_records}),
            "retained_color_modes": dict(sorted(Counter(r["original_mode"] for r in retained_records).items())),
            "unique_original_file_sha256": len(file_sha_seen),
            "unique_decoded_rgb_sha256": len(pixel_sha_seen),
        },
        "overall_retained": _summarize_partition(retained_records),
        "by_outer_split": by_outer,
        "by_assigned_split": by_assigned,
        "by_dev_fold": by_dev_fold,
        "leakage_checks": leakage_audit,
        "artifact_sha256": {
            "split_manifest.csv": _sha256_text(split_csv_text),
            "patient_assignments.csv": _sha256_text(patient_csv_text),
            "exclusion_manifest.json": _sha256_text(exclusion_json_text),
        },
        "limitations": DATASET_LIMITATIONS,
    }
    summary_json_text = json.dumps(summary_payload, indent=2, sort_keys=True) + "\n"

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_manifest.csv").write_text(split_csv_text, encoding="utf-8", newline="\n")
    (output_dir / "patient_assignments.csv").write_text(patient_csv_text, encoding="utf-8", newline="\n")
    (output_dir / "exclusion_manifest.json").write_text(exclusion_json_text, encoding="utf-8", newline="\n")
    (output_dir / "split_summary.json").write_text(summary_json_text, encoding="utf-8", newline="\n")

    return summary_payload


def render_split_report_md(summary: dict[str, Any], *, run_timestamp_utc: str | None = None) -> str:
    counts = summary["counts"]
    strat = summary["split_strategy"]
    prov = summary["provenance"]
    by_outer = summary["by_outer_split"]
    by_assigned = summary["by_assigned_split"]
    by_fold = summary["by_dev_fold"]
    leak = summary["leakage_checks"]
    art = summary["artifact_sha256"]

    lines: list[str] = [
        "# DermaGuard AI — Milestone M2: Leakage-Safe PAD-UFES-20 Split Report",
        "",
        f"- **Pipeline version:** `{summary['pipeline_version']}`",
        f"- **Generated (UTC):** `{run_timestamp_utc or datetime.now(timezone.utc).isoformat()}`",
        f"- **Dataset:** {prov['dataset_name']} v{prov['version']} — DOI `{prov['doi']}` ([{prov['license']}]({prov['license_url']}))",
        f"- **`metadata.csv` SHA-256:** `{summary['metadata_csv_sha256']}`",
        f"- **Fixed random seed:** `{strat['seed']}`",
        "",
        "## 1. Split Strategy Comparison & Selection Rationale",
        "",
        "| Strategy | Expected `MEL` Patients | Pros | Cons | Decision |",
        "|---|---|---|---|---|",
        "| Single `70/15/15` split | ~25 train / ~5–6 val / ~5–6 test | Simple 3-way split | Tiny ~5–6 pt val set makes early stopping & calibration noisy | Not selected |",
        "| **`85% Dev (5-fold CV)` / `15% Frozen Test`** | **~30–31 dev (~6/fold) / ~5–6 test** | **More `MEL` patients for training & OOF calibration; strictly frozen test set** | **Test `MEL` n≈5–6 still has wide CIs** | **SELECTED** |",
        "| `80% Dev (5-fold CV)` / `20% Test` | ~29 dev / ~7 test | Slightly larger test set | Fewer `MEL` patients for training | Not selected |",
        "| Pure `5-fold CV` (no holdout) | 36 OOF | Highest eval stability | No untouched held-out test set | Not selected |",
        "",
        f"- **Algorithm:** `{strat['name']}`",
        f"- **Group key:** `{strat['group_key']}` · **Canonical lesion key:** `{strat['canonical_lesion_key']}`",
        f"- **RGB conversion:** {prov['rgb_decode_procedure']}",
        f"- **Decoded pixel hash:** {prov['decoded_pixel_hash_procedure']}",
        "- **Image resizing:** **None** in M2 (original pixel dimensions preserved).",
        "- **Model input rule:** **Image pixels only** — no demographics, biopsy flags, or clinical metadata are included in model inputs.",
        "",
        "## 2. Exclusion & Deduplication Summary",
        "",
        f"- **Raw metadata rows:** `{counts['raw_metadata_rows']}`",
        f"- **Quarantined conflicting files:** `{counts['quarantined_conflicting_files']}`",
        f"- **Deduplicated redundant copies:** `{counts['deduplicated_redundant_files']}`",
        f"- **Retained clean images:** `{counts['retained_images']}` (`{counts['retained_unique_patients']}` unique patients, `{counts['retained_unique_composite_lesions']}` unique composite lesions)",
        f"- **Unique original file SHA-256:** `{counts['unique_original_file_sha256']}` · **Unique decoded RGB SHA-256:** `{counts['unique_decoded_rgb_sha256']}`",
        f"- **Retained color modes:** `{counts['retained_color_modes']}`",
        "",
        "## 3. Partition Totals (Images, Composite Lesions, Patients, Biopsy & ID Blocks)",
        "",
        "### Outer Split (`dev` vs frozen `test`)",
        "| Split | Images | Composite Lesions | Patients | Biopsed True | Biopsed False | % Biopsed | `HAS_FITZ` Pts | `NO_FITZ` Pts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("dev", "test"):
        s = by_outer[name]
        lines.append(
            f"| `{name}` | {s['images']} | {s['composite_lesions']} | {s['patients']} | "
            f"{s['biopsed_true']} | {s['biopsed_false']} | {s['biopsed_true_pct']}% | "
            f"{s['patient_id_block_patients'].get('HAS_FITZ_BLOCK_8_995', 0)} | "
            f"{s['patient_id_block_patients'].get('NO_FITZ_BLOCK_996_2162', 0)} |"
        )

    lines += [
        "",
        "### Default Single-Run View (`train` = folds 1–4, `val` = fold 0, `test` = frozen outer test)",
        "| Split | Images | Composite Lesions | Patients | Biopsed True | Biopsed False | % Biopsed | `HAS_FITZ` Pts | `NO_FITZ` Pts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "val", "test"):
        s = by_assigned[name]
        lines.append(
            f"| `{name}` | {s['images']} | {s['composite_lesions']} | {s['patients']} | "
            f"{s['biopsed_true']} | {s['biopsed_false']} | {s['biopsed_true_pct']}% | "
            f"{s['patient_id_block_patients'].get('HAS_FITZ_BLOCK_8_995', 0)} | "
            f"{s['patient_id_block_patients'].get('NO_FITZ_BLOCK_996_2162', 0)} |"
        )

    lines += [
        "",
        "## 4. Per-Class Distribution (`images / composite lesions / patients`)",
        "",
        "| Class | `dev` (85%) | `test` (15% frozen) | `train` (folds 1–4) | `val` (fold 0) |",
        "|---|---|---|---|---|",
    ]
    for c in EXPECTED_CLASSES:
        d = by_outer["dev"]["by_class"][c]
        t = by_outer["test"]["by_class"][c]
        tr = by_assigned["train"]["by_class"][c]
        va = by_assigned["val"]["by_class"][c]
        lines.append(
            f"| `{c}` | {d['images']} / {d['composite_lesions']} / {d['patients']} | "
            f"{t['images']} / {t['composite_lesions']} / {t['patients']} | "
            f"{tr['images']} / {tr['composite_lesions']} / {tr['patients']} | "
            f"{va['images']} / {va['composite_lesions']} / {va['patients']} |"
        )

    lines += [
        "",
        "### Per-Fold `dev` Breakdown (`MEL` Patients & Total Images)",
        "| Fold | Images | Patients | `ACK` pts | `BCC` pts | **`MEL` img / pts** | `NEV` pts | `SCC` pts | `SEK` pts |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for k in range(strat["num_dev_folds"]):
        fk = by_fold[f"fold_{k}"]
        mc = fk["by_class"]
        lines.append(
            f"| `fold_{k}` | {fk['images']} | {fk['patients']} | {mc['ACK']['patients']} | "
            f"{mc['BCC']['patients']} | {mc['MEL']['images']} / **{mc['MEL']['patients']}** | "
            f"{mc['NEV']['patients']} | {mc['SCC']['patients']} | {mc['SEK']['patients']} |"
        )

    lines += [
        "",
        "## 5. Leakage-Overlap Verification",
        "",
        f"- `patient_id` overlap (`train/val/test` & `dev_fold_0..4/test`): **`{leak['assigned_split_overlaps']['patient_id']}` / `{leak['atomic_fold_overlaps']['patient_id']}`**",
        f"- Composite `(patient_id, lesion_id)` overlap: **`{leak['assigned_split_overlaps']['composite_lesion_key']}` / `{leak['atomic_fold_overlaps']['composite_lesion_key']}`**",
        f"- Original file SHA-256 overlap: **`{leak['assigned_split_overlaps']['original_file_sha256']}` / `{leak['atomic_fold_overlaps']['original_file_sha256']}`**",
        f"- Decoded-pixel RGB SHA-256 overlap: **`{leak['assigned_split_overlaps']['decoded_rgb_sha256']}` / `{leak['atomic_fold_overlaps']['decoded_rgb_sha256']}`**",
        f"- Duplicate retained `img_id`s: **`{leak['duplicate_retained_img_count']}`** · Excluded files leaked into splits: **`{leak['excluded_in_retained_count']}`**",
        f"- Patients with >1 split assignment: **`{leak['patients_with_multiple_assignments']}`**",
        "",
        "## 6. Reproducible Manifest Checksums",
        "",
        "| Artifact | SHA-256 |",
        "|---|---|",
        f"| `split_manifest.csv` | `{art['split_manifest.csv']}` |",
        f"| `patient_assignments.csv` | `{art['patient_assignments.csv']}` |",
        f"| `exclusion_manifest.json` | `{art['exclusion_manifest.json']}` |",
        "",
        "## 7. Dataset & Statistical Limitations",
        "",
    ]
    for lim in summary["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare leakage-safe PAD-UFES-20 splits (M2).")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\DermaGuard-data\PAD-UFES-20"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "reports",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    summary = prepare_dataset(args.dataset_dir, args.output_dir, seed=args.seed)
    md_path = args.output_dir / "m2_split_report.md"
    md_path.write_text(render_split_report_md(summary), encoding="utf-8", newline="\n")

    print(f"Prepared {summary['counts']['retained_images']} retained images "
          f"({summary['counts']['retained_unique_patients']} patients, "
          f"{summary['counts']['retained_unique_composite_lesions']} composite lesions)")
    print(f"split_manifest.csv sha256={summary['artifact_sha256']['split_manifest.csv']}")
    print(f"patient_assignments.csv sha256={summary['artifact_sha256']['patient_assignments.csv']}")
    print(f"exclusion_manifest.json sha256={summary['artifact_sha256']['exclusion_manifest.json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
