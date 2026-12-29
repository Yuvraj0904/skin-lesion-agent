"""Reproducible, offline dataset audit for PAD-UFES-20 (Milestone M1).

Reads metadata.csv and image files either from extracted directories or directly
from the original ZIP archives (without modifying, extracting, or deleting any
original dataset files). Reuses ``agent-service/app/tools/image_quality.py``
for blur, brightness, and illumination heuristics.

Produces:
- ``ml/reports/dataset_audit.json``
- ``ml/reports/dataset_audit.md``
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageOps

SCRIPT_VERSION = "1.0.0"

EXPECTED_CLASSES: tuple[str, ...] = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
EXPECTED_CLASS_SET = frozenset(EXPECTED_CLASSES)
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
FILENAME_ID_PATTERN = re.compile(r"^(PAT_[A-Za-z0-9]+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)\.[A-Za-z0-9]+$")

DATASET_PROVENANCE: dict[str, str] = {
    "dataset_name": "PAD-UFES-20",
    "version": "1",
    "doi": "10.17632/zr7vgbcyr2.1",
    "official_source": "https://data.mendeley.com/datasets/zr7vgbcyr2/1",
    "paper_citation": (
        "Pacheco, A. G. C., Lima, G. R., Salomao, A. S., Krohling, B., Biral, I. P., "
        "de Angelo, G. G., Alves Jr, F. C. R., Esgario, J. G. M., Simora, A. C., "
        "Castro, P. B. C., Rodrigues, F. B., Frasson, P. H. L., Krohling, R. A., "
        "Knidel, H., Santos, M. C. S., do Espirito Santo, R. B., Macedo, T. L. S. G., "
        "Canuto, T. R. P., & de Barros, L. F. S. (2020). PAD-UFES-20: A skin lesion "
        "dataset composed of patient data and clinical images collected from smartphones. "
        "Data in Brief, 32, 106221."
    ),
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "attribution_note": (
        "Dataset used solely for non-diagnostic educational research. "
        "Modifications during audit: none (read-only inspection). "
        "Does not imply endorsement by UFES or dataset authors."
    ),
}

# Reuse existing agent-service image quality heuristics without duplicating code.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_AGENT_SERVICE_DIR = _REPO_ROOT / "agent-service"
if str(_AGENT_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_SERVICE_DIR))

from app.tools.image_quality import assess_image_quality  # noqa: E402


# ---------------------------------------------------------------------------
# Hashing & numeric helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_missing(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _is_missing(value: str) -> bool:
    return value == "" or value.upper() in {"NA", "N/A", "NULL", "NONE", "NAN", "UNK", "UNKNOWN"}


def _parse_bool(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    return None


def _numeric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.median(arr)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _count_distribution(counts: list[int]) -> dict[str, Any]:
    if not counts:
        return {"summary": _numeric_summary([]), "histogram": {}}
    hist = Counter(counts)
    return {
        "summary": _numeric_summary([float(c) for c in counts]),
        "histogram": {str(k): int(hist[k]) for k in sorted(hist)},
    }


# ---------------------------------------------------------------------------
# Perceptual hashing (pure NumPy + OpenCV; no extra packages required)
# ---------------------------------------------------------------------------

def _bits_to_uint64(bits: np.ndarray) -> int:
    flat = bits.astype(np.uint8).ravel()
    result = 0
    for b in flat:
        result = (result << 1) | int(b)
    return result


def _uint64_to_hex(val: int) -> str:
    return f"{val:016x}"


def compute_phash_64(rgb: np.ndarray) -> int:
    """Compute a 64-bit DCT perceptual hash (32x32 grayscale -> 8x8 low-freq DCT)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    block = dct[:8, :8]
    # Exclude DC term [0, 0] from median threshold for brightness invariance.
    ac_terms = np.concatenate([block[0, 1:], block[1:, :].ravel()])
    median = float(np.median(ac_terms))
    return _bits_to_uint64(block > median)


def compute_dhash_64(rgb: np.ndarray) -> int:
    """Compute a 64-bit horizontal gradient difference hash (9x8 grayscale)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return _bits_to_uint64(diff)


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _find_hash_pairs(
    items: list[tuple[str, int]],
    max_distance: int,
) -> list[dict[str, Any]]:
    """Find all pairs with Hamming distance <= max_distance using vectorized XOR popcount."""
    n = len(items)
    if n < 2:
        return []
    names = [name for name, _ in items]
    hashes = np.array([h for _, h in items], dtype=np.uint64)
    pairs: list[dict[str, Any]] = []
    for i in range(n - 1):
        xor = np.bitwise_xor(hashes[i], hashes[i + 1:])
        raw_bytes = xor.view(np.uint8).reshape(-1, 8)
        dists = _POPCOUNT_LUT[raw_bytes].sum(axis=1)
        hits = np.nonzero(dists <= max_distance)[0]
        for offset in hits:
            j = i + 1 + int(offset)
            pairs.append(
                {
                    "img_a": names[i],
                    "img_b": names[j],
                    "hamming_distance": int(dists[offset]),
                }
            )
    pairs.sort(key=lambda p: (p["hamming_distance"], p["img_a"], p["img_b"]))
    return pairs


# ---------------------------------------------------------------------------
# Image source discovery (loose files + ZIP archives, strictly read-only)
# ---------------------------------------------------------------------------

class ImageEntry:
    __slots__ = ("filename", "source", "internal_path", "reader")

    def __init__(
        self,
        filename: str,
        source: str,
        internal_path: str,
        reader: Callable[[], bytes],
    ) -> None:
        self.filename = filename
        self.source = source
        self.internal_path = internal_path
        self.reader = reader


def discover_image_entries(
    dataset_dir: Path,
) -> tuple[list[ImageEntry], list[Path], list[dict[str, str]]]:
    """Discover image entries from extracted files and/or ZIP archives without extracting."""
    entries: list[ImageEntry] = []
    archives: list[Path] = []
    collisions: list[dict[str, str]] = []
    seen_filenames: dict[str, str] = {}

    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext == ".zip":
            archives.append(path)
            with zipfile.ZipFile(path, "r") as zf:
                member_names = sorted(zf.namelist())
            for member in member_names:
                if member.endswith("/"):
                    continue
                if "__MACOSX/" in member or Path(member).name.startswith("._"):
                    continue
                m_ext = Path(member).suffix.lower()
                if m_ext not in IMAGE_EXTENSIONS:
                    continue
                fname = Path(member).name
                source_label = f"{path.relative_to(dataset_dir)}::{member}"
                if fname in seen_filenames:
                    collisions.append(
                        {
                            "filename": fname,
                            "first_source": seen_filenames[fname],
                            "duplicate_source": source_label,
                        }
                    )
                    continue
                seen_filenames[fname] = source_label

                def _make_zip_reader(zp: Path = path, mem: str = member) -> bytes:
                    with zipfile.ZipFile(zp, "r") as z_handle:
                        return z_handle.read(mem)

                entries.append(ImageEntry(fname, str(path.relative_to(dataset_dir)), member, _make_zip_reader))
        elif ext in IMAGE_EXTENSIONS:
            fname = path.name
            rel = str(path.relative_to(dataset_dir))
            if fname in seen_filenames:
                collisions.append(
                    {
                        "filename": fname,
                        "first_source": seen_filenames[fname],
                        "duplicate_source": rel,
                    }
                )
                continue
            seen_filenames[fname] = rel
            entries.append(ImageEntry(fname, rel, rel, path.read_bytes))

    return entries, archives, collisions


# ---------------------------------------------------------------------------
# Main audit engine
# ---------------------------------------------------------------------------

def run_audit(
    dataset_dir: Path,
    *,
    phash_max_dist: int = 6,
    phash_broad_dist: int = 10,
    dhash_max_dist: int = 4,
    skip_archive_hash: bool = False,
    max_pair_examples: int = 200,
) -> dict[str, Any]:
    """Execute the full offline PAD-UFES-20 audit and return structured JSON dict."""
    started = time.perf_counter()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    metadata_path = dataset_dir / "metadata.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found in: {dataset_dir}")

    # 1. Discover image entries and archives (read-only)
    image_entries, archives, filename_collisions = discover_image_entries(dataset_dir)
    entry_by_name: dict[str, ImageEntry] = {e.filename: e for e in image_entries}

    # 2. Provenance & archive SHA-256
    archive_records: list[dict[str, Any]] = []
    for arch in archives:
        rec: dict[str, Any] = {
            "filename": str(arch.relative_to(dataset_dir)),
            "size_bytes": arch.stat().st_size,
            "sha256": None if skip_archive_hash else sha256_file(arch),
        }
        archive_records.append(rec)

    metadata_sha256 = sha256_file(metadata_path)
    metadata_size_bytes = metadata_path.stat().st_size

    # 3. Parse metadata.csv with encoding detection & error tracking
    encoding_used = "utf-8-sig"
    raw_text: str
    decode_errors = 0
    try:
        raw_text = metadata_path.read_text(encoding="utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        encoding_used = "latin-1"
        raw_text = metadata_path.read_text(encoding="latin-1", errors="replace")
        decode_errors += 1

    reader = csv.DictReader(io.StringIO(raw_text))
    headers = list(reader.fieldnames or [])
    rows: list[dict[str, str]] = []
    malformed_rows: list[dict[str, Any]] = []
    duplicate_row_indices: list[int] = []
    seen_row_tuples: dict[tuple[str, ...], int] = {}

    for row_idx, raw_row in enumerate(reader, start=2):  # 1-indexed incl header
        if None in raw_row or any(v is None for v in raw_row.values()):
            malformed_rows.append(
                {
                    "csv_line": row_idx,
                    "extra_values": raw_row.get(None),
                    "missing_keys": [k for k, v in raw_row.items() if k is not None and v is None],
                }
            )
        cleaned = {h: _normalize_missing(raw_row.get(h, "")) for h in headers}
        row_tuple = tuple(cleaned[h] for h in headers)
        if row_tuple in seen_row_tuples:
            duplicate_row_indices.append(row_idx)
        else:
            seen_row_tuples[row_tuple] = row_idx
        rows.append(cleaned)

    # 4. Missingness by column
    missing_by_column: dict[str, dict[str, Any]] = {}
    for h in headers:
        miss = sum(1 for r in rows if _is_missing(r.get(h, "")))
        missing_by_column[h] = {
            "missing_count": miss,
            "missing_pct": round(100.0 * miss / len(rows), 2) if rows else 0.0,
            "non_missing_count": len(rows) - miss,
        }

    # 5. Identifiers, consistency, class & biopsy stats
    diag_counter: Counter[str] = Counter()
    invalid_labels: list[dict[str, Any]] = []
    missing_label_rows: list[str] = []

    patients: set[str] = set()
    lesions: set[str] = set()
    img_ids_list: list[str] = []
    dup_img_ids: dict[str, int] = {}

    patient_to_imgs: dict[str, list[str]] = defaultdict(list)
    lesion_to_imgs: dict[str, list[str]] = defaultdict(list)
    lesion_to_patients: dict[str, set[str]] = defaultdict(set)
    lesion_to_diags: dict[str, set[str]] = defaultdict(set)
    patient_to_diags: dict[str, set[str]] = defaultdict(set)
    img_to_meta: dict[str, dict[str, str]] = {}

    class_images: dict[str, int] = {c: 0 for c in EXPECTED_CLASSES}
    class_lesions: dict[str, set[str]] = {c: set() for c in EXPECTED_CLASSES}
    class_patients: dict[str, set[str]] = {c: set() for c in EXPECTED_CLASSES}
    class_biopsed: dict[str, dict[str, int]] = {
        c: {"true": 0, "false": 0, "missing_or_invalid": 0} for c in EXPECTED_CLASSES
    }
    overall_biopsed = {"true": 0, "false": 0, "missing_or_invalid": 0}

    for r in rows:
        pid = r.get("patient_id", "")
        lid = r.get("lesion_id", "")
        iid = r.get("img_id", "")
        diag = r.get("diagnostic", "")
        biop_raw = r.get("biopsed", "")
        biop = _parse_bool(biop_raw)

        if biop is True:
            overall_biopsed["true"] += 1
        elif biop is False:
            overall_biopsed["false"] += 1
        else:
            overall_biopsed["missing_or_invalid"] += 1

        if iid:
            img_ids_list.append(iid)
            if iid in img_to_meta:
                dup_img_ids[iid] = dup_img_ids.get(iid, 1) + 1
            else:
                img_to_meta[iid] = r

        if pid:
            patients.add(pid)
            patient_to_imgs[pid].append(iid)
        if lid:
            lesions.add(lid)
            lesion_to_imgs[lid].append(iid)
            if pid:
                lesion_to_patients[lid].add(pid)

        if _is_missing(diag):
            missing_label_rows.append(iid or "<missing_img_id>")
            diag_counter["<MISSING>"] += 1
        else:
            diag_counter[diag] += 1
            if diag not in EXPECTED_CLASS_SET:
                invalid_labels.append({"img_id": iid, "patient_id": pid, "lesion_id": lid, "diagnostic": diag})
            else:
                class_images[diag] += 1
                if lid:
                    class_lesions[diag].add(lid)
                if pid:
                    class_patients[diag].add(pid)
                if biop is True:
                    class_biopsed[diag]["true"] += 1
                elif biop is False:
                    class_biopsed[diag]["false"] += 1
                else:
                    class_biopsed[diag]["missing_or_invalid"] += 1

            if lid:
                lesion_to_diags[lid].add(diag)
            if pid:
                patient_to_diags[pid].add(diag)

    lesions_multiple_patients = [
        {"lesion_id": lid, "patients": sorted(pids)}
        for lid, pids in sorted(lesion_to_patients.items())
        if len(pids) > 1
    ]
    lesions_conflicting_labels = [
        {"lesion_id": lid, "diagnostics": sorted(diags), "img_ids": sorted(lesion_to_imgs[lid])}
        for lid, diags in sorted(lesion_to_diags.items())
        if len(diags) > 1
    ]
    patients_multiple_classes = [
        {"patient_id": pid, "diagnostics": sorted(diags), "image_count": len(patient_to_imgs[pid])}
        for pid, diags in sorted(patient_to_diags.items())
        if len(diags) > 1
    ]

    total_rows = len(rows)
    total_patients = len(patients)
    class_stats: dict[str, Any] = {}
    for c in EXPECTED_CLASSES:
        n_img = class_images[c]
        n_les = len(class_lesions[c])
        n_pat = len(class_patients[c])
        biop_c = class_biopsed[c]
        class_stats[c] = {
            "image_count": n_img,
            "image_pct": round(100.0 * n_img / total_rows, 2) if total_rows else 0.0,
            "unique_lesion_count": n_les,
            "unique_patient_count": n_pat,
            "patient_share_pct": round(100.0 * n_pat / total_patients, 2) if total_patients else 0.0,
            "biopsed_true": biop_c["true"],
            "biopsed_false": biop_c["false"],
            "biopsed_missing_or_invalid": biop_c["missing_or_invalid"],
            "biopsed_true_pct": round(100.0 * biop_c["true"] / n_img, 2) if n_img else 0.0,
        }

    # 6. Image-to-metadata mapping & filename consistency
    meta_img_set = set(img_ids_list)
    disk_img_set = set(entry_by_name.keys())
    missing_files = sorted(meta_img_set - disk_img_set)
    unindexed_files = sorted(disk_img_set - meta_img_set)

    filename_id_mismatches: list[dict[str, str]] = []
    filename_unparseable: list[str] = []
    for iid in sorted(meta_img_set):
        m = FILENAME_ID_PATTERN.match(iid)
        if not m:
            filename_unparseable.append(iid)
            continue
        f_pid, f_lid = m.group(1), m.group(2)
        meta_row = img_to_meta[iid]
        m_pid = meta_row.get("patient_id", "")
        m_lid = meta_row.get("lesion_id", "")
        if f_pid != m_pid or f_lid != m_lid:
            filename_id_mismatches.append(
                {
                    "img_id": iid,
                    "filename_patient_id": f_pid,
                    "meta_patient_id": m_pid,
                    "filename_lesion_id": f_lid,
                    "meta_lesion_id": m_lid,
                }
            )

    # 7. Inspect every discovered image (integrity, format, dimensions, quality, hashes)
    format_counter: Counter[str] = Counter()
    mode_counter: Counter[str] = Counter()
    widths: list[float] = []
    heights: list[float] = []
    aspect_ratios: list[float] = []
    file_sizes: list[float] = []
    corrupt_images: list[dict[str, str]] = []
    unusual_mode_images: list[dict[str, str]] = []
    exif_orientation_count = 0

    quality_status_counter: Counter[str] = Counter()
    blur_values: list[float] = []
    brightness_values: list[float] = []
    illumination_std_values: list[float] = []
    quality_errors: list[dict[str, str]] = []

    sha_to_imgs: dict[str, list[str]] = defaultdict(list)
    phash_items: list[tuple[str, int]] = []
    dhash_items: list[tuple[str, int]] = []

    for entry in image_entries:
        try:
            raw_bytes = entry.reader()
        except Exception as exc:
            corrupt_images.append({"img_id": entry.filename, "source": entry.source, "error": f"read_error: {type(exc).__name__}"})
            continue

        file_sizes.append(float(len(raw_bytes)))
        digest = sha256_bytes(raw_bytes)
        sha_to_imgs[digest].append(entry.filename)

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img_check:
                img_fmt = str(img_check.format or "UNKNOWN").upper()
                img_check.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                exif = img.getexif()
                if exif and exif.get(274, 1) not in (1, None):
                    exif_orientation_count += 1
                img_mode = str(img.mode)
                w, h = img.size
                format_counter[img_fmt] += 1
                mode_counter[img_mode] += 1
                widths.append(float(w))
                heights.append(float(h))
                if h > 0:
                    aspect_ratios.append(w / float(h))
                if img_mode != "RGB":
                    unusual_mode_images.append({"img_id": entry.filename, "mode": img_mode, "format": img_fmt})
                rgb_img = ImageOps.exif_transpose(img).convert("RGB")
                rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
        except Exception as exc:
            corrupt_images.append({"img_id": entry.filename, "source": entry.source, "error": f"decode_error: {type(exc).__name__}: {exc}"})
            continue

        # Reuse agent-service computational quality heuristics (BGR input)
        try:
            bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
            q_res = assess_image_quality(bgr_arr)
            quality_status_counter[q_res.overall_status] += 1
            blur_values.append(float(q_res.blur.laplacian_variance))
            brightness_values.append(float(q_res.brightness.mean))
            illumination_std_values.append(float(q_res.illumination.regional_mean_std))
        except Exception as exc:
            quality_errors.append({"img_id": entry.filename, "error": f"{type(exc).__name__}: {exc}"})

        # Compute perceptual hashes for near-duplicate screening
        try:
            phash_items.append((entry.filename, compute_phash_64(rgb_arr)))
            dhash_items.append((entry.filename, compute_dhash_64(rgb_arr)))
        except Exception as exc:
            quality_errors.append({"img_id": entry.filename, "error": f"hash_error: {type(exc).__name__}"})

    # 8. Exact & perceptual duplicate analysis
    def _annotate_pair(img_a: str, img_b: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        ma = img_to_meta.get(img_a, {})
        mb = img_to_meta.get(img_b, {})
        pa, pb = ma.get("patient_id", ""), mb.get("patient_id", "")
        la, lb = ma.get("lesion_id", ""), mb.get("lesion_id", "")
        da, db = ma.get("diagnostic", ""), mb.get("diagnostic", "")
        info: dict[str, Any] = {
            "img_a": img_a,
            "img_b": img_b,
            "patient_a": pa,
            "patient_b": pb,
            "lesion_a": la,
            "lesion_b": lb,
            "diagnostic_a": da,
            "diagnostic_b": db,
            "cross_patient": bool(pa and pb and pa != pb),
            "cross_lesion": bool(la and lb and la != lb),
            "conflicting_label": bool(da and db and da != db),
        }
        if extra:
            info.update(extra)
        return info

    exact_dup_groups: list[dict[str, Any]] = []
    exact_dup_cross_patient = 0
    exact_dup_conflicting = 0
    for digest, names in sorted(sha_to_imgs.items()):
        if len(names) > 1:
            sorted_names = sorted(names)
            pats = {img_to_meta.get(n, {}).get("patient_id", "") for n in sorted_names if img_to_meta.get(n, {}).get("patient_id", "")}
            diags = {img_to_meta.get(n, {}).get("diagnostic", "") for n in sorted_names if img_to_meta.get(n, {}).get("diagnostic", "")}
            is_cross_pat = len(pats) > 1
            is_conflict = len(diags) > 1
            if is_cross_pat:
                exact_dup_cross_patient += 1
            if is_conflict:
                exact_dup_conflicting += 1
            exact_dup_groups.append(
                {
                    "sha256": digest,
                    "images": sorted_names,
                    "patients": sorted(pats),
                    "diagnostics": sorted(diags),
                    "cross_patient": is_cross_pat,
                    "conflicting_label": is_conflict,
                }
            )

    raw_phash_strict = _find_hash_pairs(phash_items, phash_max_dist)
    raw_phash_broad = _find_hash_pairs(phash_items, phash_broad_dist)
    raw_dhash_strict = _find_hash_pairs(dhash_items, dhash_max_dist)

    # Exclude exact SHA-256 duplicate pairs from "near-duplicate" counts for clarity.
    exact_pair_set: set[tuple[str, str]] = set()
    for g in exact_dup_groups:
        imgs = g["images"]
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                exact_pair_set.add((imgs[i], imgs[j]))

    def _filter_and_annotate(raw_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in raw_pairs:
            a, b = (p["img_a"], p["img_b"]) if p["img_a"] < p["img_b"] else (p["img_b"], p["img_a"])
            if (a, b) in exact_pair_set:
                continue
            out.append(_annotate_pair(a, b, {"hamming_distance": p["hamming_distance"]}))
        return out

    phash_strict_pairs = _filter_and_annotate(raw_phash_strict)
    phash_broad_pairs = _filter_and_annotate(raw_phash_broad)
    dhash_strict_pairs = _filter_and_annotate(raw_dhash_strict)

    # 9. Demographic & subgroup audit
    age_values: list[float] = []
    age_invalid: list[str] = []
    gender_counter: Counter[str] = Counter()
    fitz_counter: Counter[str] = Counter()
    region_counter: Counter[str] = Counter()
    skin_cancer_hist_counter: Counter[str] = Counter()

    # Track unique patient-level Fitzpatrick distribution too
    patient_fitz: dict[str, set[str]] = defaultdict(set)

    for r in rows:
        pid = r.get("patient_id", "")
        age_raw = r.get("age", "")
        if not _is_missing(age_raw):
            try:
                age_values.append(float(age_raw))
            except ValueError:
                age_invalid.append(age_raw)
        g = r.get("gender", "")
        gender_counter["<MISSING>" if _is_missing(g) else g.upper()] += 1

        fz = r.get("fitspatrick", "")
        if _is_missing(fz):
            fz_key = "<MISSING>"
        else:
            try:
                fz_key = str(int(float(fz)))
            except ValueError:
                fz_key = fz
        fitz_counter[fz_key] += 1
        if pid and fz_key != "<MISSING>":
            patient_fitz[pid].add(fz_key)

        reg = r.get("region", "")
        region_counter["<MISSING>" if _is_missing(reg) else reg.upper()] += 1

        sch = r.get("skin_cancer_history", "")
        sch_bool = _parse_bool(sch)
        if _is_missing(sch):
            skin_cancer_hist_counter["<MISSING>"] += 1
        elif sch_bool is True:
            skin_cancer_hist_counter["TRUE"] += 1
        elif sch_bool is False:
            skin_cancer_hist_counter["FALSE"] += 1
        else:
            skin_cancer_hist_counter[sch.upper()] += 1

    patient_fitz_counts: Counter[str] = Counter()
    multi_fitz_patients: list[dict[str, Any]] = []
    for pid, vals in patient_fitz.items():
        if len(vals) > 1:
            multi_fitz_patients.append({"patient_id": pid, "values": sorted(vals)})
        for v in vals:
            patient_fitz_counts[v] += 1

    # 10. Warnings & unresolved anomalies
    warnings: list[str] = []
    if missing_files:
        warnings.append(f"{len(missing_files)} image(s) listed in metadata.csv were not found on disk/archives.")
    if unindexed_files:
        warnings.append(f"{len(unindexed_files)} image file(s) exist on disk/archives with no metadata.csv row.")
    if corrupt_images:
        warnings.append(f"{len(corrupt_images)} image file(s) failed to read or decode cleanly.")
    if filename_collisions:
        warnings.append(f"{len(filename_collisions)} duplicate filename collision(s) encountered across sources.")
    if filename_id_mismatches:
        warnings.append(f"{len(filename_id_mismatches)} filename-vs-metadata patient/lesion ID mismatch(es).")
    if lesions_multiple_patients:
        warnings.append(f"{len(lesions_multiple_patients)} lesion_id(s) map to multiple patient_id values.")
    if lesions_conflicting_labels:
        warnings.append(f"{len(lesions_conflicting_labels)} lesion_id(s) have conflicting diagnostic labels.")
    if invalid_labels:
        warnings.append(f"{len(invalid_labels)} row(s) contain unexpected diagnostic labels.")
    if exact_dup_groups:
        warnings.append(
            f"{len(exact_dup_groups)} exact SHA-256 duplicate group(s) "
            f"({exact_dup_cross_patient} cross-patient, {exact_dup_conflicting} conflicting-label)."
        )
    phash_strict_cross = sum(1 for p in phash_strict_pairs if p["cross_patient"])
    phash_strict_conflict = sum(1 for p in phash_strict_pairs if p["conflicting_label"])
    if phash_strict_pairs:
        warnings.append(
            f"{len(phash_strict_pairs)} non-identical pHash (dist <= {phash_max_dist}) near-duplicate candidate pair(s) "
            f"({phash_strict_cross} cross-patient, {phash_strict_conflict} conflicting-label) require manual review."
        )
    mel_pats = class_stats["MEL"]["unique_patient_count"]
    if mel_pats < 15:
        warnings.append(
            f"MEL has only {mel_pats} unique patients ({class_stats['MEL']['image_count']} images); "
            "a 15% held-out test split will have severe statistical uncertainty for MEL."
        )
    elif mel_pats < 60:
        warnings.append(
            f"MEL has {mel_pats} unique patients ({class_stats['MEL']['image_count']} images); "
            "confidence intervals on MEL metrics will be wide."
        )
    if unusual_mode_images:
        warnings.append(
            f"{len(unusual_mode_images)} image(s) use non-RGB color modes (e.g. RGBA/grayscale/palette)."
        )
    if fitz_counter.get("6", 0) + fitz_counter.get("5", 0) < 50:
        warnings.append(
            f"Fitzpatrick phototypes V and VI are severely underrepresented "
            f"(V={fitz_counter.get('5', 0)}, VI={fitz_counter.get('6', 0)} image rows)."
        )
    if multi_fitz_patients:
        warnings.append(f"{len(multi_fitz_patients)} patient(s) have multiple distinct fitspatrick values in metadata.")

    elapsed_sec = round(time.perf_counter() - started, 2)

    return {
        "audit_metadata": {
            "script_version": SCRIPT_VERSION,
            "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_dir": str(dataset_dir),
            "duration_seconds": elapsed_sec,
            "phash_strict_threshold": phash_max_dist,
            "phash_broad_threshold": phash_broad_dist,
            "dhash_strict_threshold": dhash_max_dist,
            "quality_heuristics_source": "agent-service/app/tools/image_quality.py",
        },
        "provenance": {
            **DATASET_PROVENANCE,
            "metadata_csv": {
                "filename": "metadata.csv",
                "size_bytes": metadata_size_bytes,
                "sha256": metadata_sha256,
            },
            "archives": archive_records,
        },
        "metadata_schema": {
            "encoding_used": encoding_used,
            "decode_errors": decode_errors,
            "column_count": len(headers),
            "columns": headers,
            "row_count": total_rows,
            "malformed_row_count": len(malformed_rows),
            "malformed_rows": malformed_rows[:50],
            "duplicate_row_count": len(duplicate_row_indices),
            "duplicate_row_csv_lines": duplicate_row_indices[:50],
            "missing_by_column": missing_by_column,
            "diagnostic_values_found": dict(sorted(diag_counter.items())),
            "invalid_label_count": len(invalid_labels),
            "invalid_labels": invalid_labels[:50],
            "missing_label_count": len(missing_label_rows),
        },
        "identifiers": {
            "unique_patient_count": total_patients,
            "unique_lesion_count": len(lesions),
            "unique_img_id_count": len(meta_img_set),
            "duplicate_img_id_count": len(dup_img_ids),
            "duplicate_img_ids": dup_img_ids,
            "images_per_patient": _count_distribution([len(v) for v in patient_to_imgs.values()]),
            "images_per_lesion": _count_distribution([len(v) for v in lesion_to_imgs.values()]),
            "lesions_with_multiple_patients_count": len(lesions_multiple_patients),
            "lesions_with_multiple_patients": lesions_multiple_patients[:50],
            "lesions_with_conflicting_labels_count": len(lesions_conflicting_labels),
            "lesions_with_conflicting_labels": lesions_conflicting_labels[:50],
            "patients_with_multiple_classes_count": len(patients_multiple_classes),
            "patients_with_multiple_classes": patients_multiple_classes[:50],
        },
        "class_distribution": class_stats,
        "biopsy_distribution_overall": {
            **overall_biopsed,
            "biopsed_true_pct": round(100.0 * overall_biopsed["true"] / total_rows, 2) if total_rows else 0.0,
        },
        "image_mapping": {
            "metadata_img_count": len(meta_img_set),
            "discovered_file_count": len(image_entries),
            "matched_count": len(meta_img_set & disk_img_set),
            "missing_file_count": len(missing_files),
            "missing_files": missing_files[:100],
            "unindexed_file_count": len(unindexed_files),
            "unindexed_files": unindexed_files[:100],
            "filename_collision_count": len(filename_collisions),
            "filename_collisions": filename_collisions[:50],
            "filename_id_mismatch_count": len(filename_id_mismatches),
            "filename_id_mismatches": filename_id_mismatches[:50],
            "filename_unparseable_count": len(filename_unparseable),
            "filename_unparseable": filename_unparseable[:50],
            "corrupt_image_count": len(corrupt_images),
            "corrupt_images": corrupt_images[:50],
        },
        "image_properties": {
            "formats": dict(sorted(format_counter.items())),
            "color_modes": dict(sorted(mode_counter.items())),
            "unusual_mode_count": len(unusual_mode_images),
            "unusual_mode_sample": unusual_mode_images[:25],
            "exif_non_default_orientation_count": exif_orientation_count,
            "width_px": _numeric_summary(widths),
            "height_px": _numeric_summary(heights),
            "aspect_ratio_w_over_h": _numeric_summary(aspect_ratios),
            "file_size_bytes": _numeric_summary(file_sizes),
            "quality_heuristics": {
                "overall_status_counts": dict(sorted(quality_status_counter.items())),
                "blur_laplacian_variance": _numeric_summary(blur_values),
                "brightness_mean": _numeric_summary(brightness_values),
                "illumination_regional_std": _numeric_summary(illumination_std_values),
                "quality_error_count": len(quality_errors),
                "quality_errors": quality_errors[:25],
            },
        },
        "duplicates": {
            "exact_sha256": {
                "group_count": len(exact_dup_groups),
                "cross_patient_group_count": exact_dup_cross_patient,
                "conflicting_label_group_count": exact_dup_conflicting,
                "groups": exact_dup_groups[:max_pair_examples],
            },
            "phash_strict": {
                "max_hamming_distance": phash_max_dist,
                "candidate_pair_count": len(phash_strict_pairs),
                "cross_patient_pair_count": phash_strict_cross,
                "conflicting_label_pair_count": phash_strict_conflict,
                "pairs": phash_strict_pairs[:max_pair_examples],
            },
            "phash_broad": {
                "max_hamming_distance": phash_broad_dist,
                "candidate_pair_count": len(phash_broad_pairs),
                "cross_patient_pair_count": sum(1 for p in phash_broad_pairs if p["cross_patient"]),
                "conflicting_label_pair_count": sum(1 for p in phash_broad_pairs if p["conflicting_label"]),
            },
            "dhash_strict": {
                "max_hamming_distance": dhash_max_dist,
                "candidate_pair_count": len(dhash_strict_pairs),
                "cross_patient_pair_count": sum(1 for p in dhash_strict_pairs if p["cross_patient"]),
                "conflicting_label_pair_count": sum(1 for p in dhash_strict_pairs if p["conflicting_label"]),
                "pairs": dhash_strict_pairs[:max_pair_examples],
            },
        },
        "demographics": {
            "age": {
                "summary": _numeric_summary(age_values),
                "invalid_count": len(age_invalid),
                "invalid_values": age_invalid[:20],
            },
            "gender_image_rows": dict(sorted(gender_counter.items())),
            "fitspatrick_image_rows": dict(sorted(fitz_counter.items())),
            "fitspatrick_unique_patients": dict(sorted(patient_fitz_counts.items())),
            "fitspatrick_conflicting_patient_count": len(multi_fitz_patients),
            "region_image_rows": dict(sorted(region_counter.items())),
            "skin_cancer_history_image_rows": dict(sorted(skin_cancer_hist_counter.items())),
        },
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Markdown report renderer
# ---------------------------------------------------------------------------

def render_markdown_report(audit: dict[str, Any]) -> str:
    meta = audit["audit_metadata"]
    prov = audit["provenance"]
    schema = audit["metadata_schema"]
    ids = audit["identifiers"]
    cls = audit["class_distribution"]
    biop = audit["biopsy_distribution_overall"]
    mapping = audit["image_mapping"]
    props = audit["image_properties"]
    q = props["quality_heuristics"]
    dups = audit["duplicates"]
    demo = audit["demographics"]

    lines: list[str] = [
        "# DermaGuard AI — PAD-UFES-20 Local Dataset Audit Report (M1)",
        "",
        f"- **Audit script version:** `{meta['script_version']}`",
        f"- **Timestamp (UTC):** `{meta['audit_timestamp_utc']}`",
        f"- **Dataset path:** `{meta['dataset_dir']}`",
        f"- **Duration:** `{meta['duration_seconds']} s`",
        "",
        "## 1. Provenance & License",
        "",
        f"- **Dataset:** {prov['dataset_name']} (v{prov['version']})",
        f"- **DOI:** `{prov['doi']}`",
        f"- **Official source:** {prov['official_source']}",
        f"- **License:** [{prov['license']}]({prov['license_url']})",
        f"- **Citation:** {prov['paper_citation']}",
        f"- **Metadata CSV:** `{prov['metadata_csv']['filename']}` ({prov['metadata_csv']['size_bytes']:,} bytes) — SHA-256: `{prov['metadata_csv']['sha256']}`",
        "",
        "| Archive | Size (bytes) | SHA-256 |",
        "|---|---:|---|",
    ]
    for a in prov["archives"]:
        lines.append(f"| `{a['filename']}` | {a['size_bytes']:,} | `{a['sha256']}` |")
    if not prov["archives"]:
        lines.append("| *(no ZIP archives present — audited extracted directory)* | — | — |")

    lines += [
        "",
        "## 2. Metadata Schema & Integrity",
        "",
        f"- **Encoding:** `{schema['encoding_used']}` (decode errors: `{schema['decode_errors']}`)",
        f"- **Rows:** `{schema['row_count']}` · **Columns:** `{schema['column_count']}`",
        f"- **Malformed rows:** `{schema['malformed_row_count']}` · **Exact duplicate CSV rows:** `{schema['duplicate_row_count']}`",
        f"- **Invalid labels:** `{schema['invalid_label_count']}` · **Missing labels:** `{schema['missing_label_count']}`",
        f"- **Columns ({schema['column_count']}):** " + ", ".join(f"`{c}`" for c in schema["columns"]),
        "",
        "| Column | Non-Missing | Missing | Missing % |",
        "|---|---:|---:|---:|",
    ]
    for col in schema["columns"]:
        m = schema["missing_by_column"][col]
        lines.append(f"| `{col}` | {m['non_missing_count']} | {m['missing_count']} | {m['missing_pct']}% |")

    lines += [
        "",
        "## 3. Identifier & Consistency Audit",
        "",
        f"- **Unique `patient_id`:** `{ids['unique_patient_count']}`",
        f"- **Unique `lesion_id`:** `{ids['unique_lesion_count']}`",
        f"- **Unique `img_id`:** `{ids['unique_img_id_count']}` (duplicate `img_id`s: `{ids['duplicate_img_id_count']}`)",
        f"- **Images per patient:** min `{ids['images_per_patient']['summary']['min']}`, median `{ids['images_per_patient']['summary']['median']}`, max `{ids['images_per_patient']['summary']['max']}`",
        f"- **Images per lesion:** min `{ids['images_per_lesion']['summary']['min']}`, median `{ids['images_per_lesion']['summary']['median']}`, max `{ids['images_per_lesion']['summary']['max']}`",
        f"- **Lesions belonging to >1 patient:** `{ids['lesions_with_multiple_patients_count']}`",
        f"- **Lesions with conflicting diagnostic labels:** `{ids['lesions_with_conflicting_labels_count']}`",
        f"- **Patients with >1 diagnostic class:** `{ids['patients_with_multiple_classes_count']}`",
        "",
        "## 4. Class Distribution & Independent Patient Support",
        "",
        "| Class | Images | % Images | Unique Lesions | Unique Patients | % Patients | Biopsed True | Biopsed False | Biopsed Missing | % Biopsed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in EXPECTED_CLASSES:
        s = cls[c]
        lines.append(
            f"| `{c}` | {s['image_count']} | {s['image_pct']}% | {s['unique_lesion_count']} | "
            f"{s['unique_patient_count']} | {s['patient_share_pct']}% | {s['biopsed_true']} | "
            f"{s['biopsed_false']} | {s['biopsed_missing_or_invalid']} | {s['biopsed_true_pct']}% |"
        )
    lines += [
        "",
        f"- **Overall biopsy distribution:** true `{biop['true']}` ({biop['biopsed_true_pct']}%), false `{biop['false']}`, missing/invalid `{biop['missing_or_invalid']}`.",
        "",
        "## 5. Image-to-Metadata Mapping & Integrity",
        "",
        f"- **Discovered image files:** `{mapping['discovered_file_count']}` · **Matched to metadata:** `{mapping['matched_count']}`",
        f"- **Missing files (in CSV only):** `{mapping['missing_file_count']}` · **Unindexed files (on disk/archive only):** `{mapping['unindexed_file_count']}`",
        f"- **Filename collisions:** `{mapping['filename_collision_count']}` · **Unparseable filenames:** `{mapping['filename_unparseable_count']}`",
        f"- **Filename vs metadata ID mismatches:** `{mapping['filename_id_mismatch_count']}`",
        f"- **Corrupt / unreadable images:** `{mapping['corrupt_image_count']}`",
        "",
        "## 6. Image Properties & Quality Heuristics",
        "",
        f"- **Formats:** `{props['formats']}`",
        f"- **Color modes:** `{props['color_modes']}` (non-RGB: `{props['unusual_mode_count']}`)",
        f"- **EXIF non-default orientation:** `{props['exif_non_default_orientation_count']}`",
        f"- **Width (px):** min `{props['width_px']['min']}`, p25 `{props['width_px']['p25']}`, median `{props['width_px']['median']}`, p75 `{props['width_px']['p75']}`, max `{props['width_px']['max']}`",
        f"- **Height (px):** min `{props['height_px']['min']}`, p25 `{props['height_px']['p25']}`, median `{props['height_px']['median']}`, p75 `{props['height_px']['p75']}`, max `{props['height_px']['max']}`",
        f"- **Aspect ratio (W/H):** min `{props['aspect_ratio_w_over_h']['min']}`, median `{props['aspect_ratio_w_over_h']['median']}`, max `{props['aspect_ratio_w_over_h']['max']}`",
        f"- **Quality heuristic status (`image_quality.py`):** `{q['overall_status_counts']}`",
        f"- **Blur (Laplacian var):** min `{q['blur_laplacian_variance']['min']}`, p25 `{q['blur_laplacian_variance']['p25']}`, median `{q['blur_laplacian_variance']['median']}`, p75 `{q['blur_laplacian_variance']['p75']}`, max `{q['blur_laplacian_variance']['max']}`",
        f"- **Brightness mean:** min `{q['brightness_mean']['min']}`, p25 `{q['brightness_mean']['p25']}`, median `{q['brightness_mean']['median']}`, p75 `{q['brightness_mean']['p75']}`, max `{q['brightness_mean']['max']}`",
        f"- **Illumination regional std:** min `{q['illumination_regional_std']['min']}`, median `{q['illumination_regional_std']['median']}`, max `{q['illumination_regional_std']['max']}`",
        "",
        "## 7. Exact & Near-Duplicate Analysis",
        "",
        "> No images were modified or deleted. Candidates are flagged for manual review before splitting.",
        "",
        "| Method | Groups / Pairs | Cross-Patient | Conflicting Label |",
        "|---|---:|---:|---:|",
        f"| Exact SHA-256 duplicate groups | {dups['exact_sha256']['group_count']} | {dups['exact_sha256']['cross_patient_group_count']} | {dups['exact_sha256']['conflicting_label_group_count']} |",
        f"| pHash (Hamming ≤ {dups['phash_strict']['max_hamming_distance']}, excl. exact) | {dups['phash_strict']['candidate_pair_count']} | {dups['phash_strict']['cross_patient_pair_count']} | {dups['phash_strict']['conflicting_label_pair_count']} |",
        f"| pHash (Hamming ≤ {dups['phash_broad']['max_hamming_distance']}, excl. exact) | {dups['phash_broad']['candidate_pair_count']} | {dups['phash_broad']['cross_patient_pair_count']} | {dups['phash_broad']['conflicting_label_pair_count']} |",
        f"| dHash (Hamming ≤ {dups['dhash_strict']['max_hamming_distance']}, excl. exact) | {dups['dhash_strict']['candidate_pair_count']} | {dups['dhash_strict']['cross_patient_pair_count']} | {dups['dhash_strict']['conflicting_label_pair_count']} |",
        "",
        "## 8. Demographic & Subgroup Limitations",
        "",
        f"- **Age:** min `{demo['age']['summary']['min']}`, median `{demo['age']['summary']['median']}`, max `{demo['age']['summary']['max']}`, mean `{demo['age']['summary']['mean']}` (invalid: `{demo['age']['invalid_count']}`)",
        f"- **Gender (image rows):** `{demo['gender_image_rows']}`",
        f"- **Fitzpatrick (image rows):** `{demo['fitspatrick_image_rows']}`",
        f"- **Fitzpatrick (unique patients):** `{demo['fitspatrick_unique_patients']}` (conflicting patients: `{demo['fitspatrick_conflicting_patient_count']}`)",
        f"- **Body region (image rows):** `{demo['region_image_rows']}`",
        f"- **Skin cancer history (image rows):** `{demo['skin_cancer_history_image_rows']}`",
        "",
        "## 9. Data-Quality Warnings & Unresolved Anomalies",
        "",
    ]
    if audit["warnings"]:
        for w in audit["warnings"]:
            lines.append(f"- {w}")
    else:
        lines.append("- None detected.")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline PAD-UFES-20 dataset audit (M1).")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(r"D:\DermaGuard-data\PAD-UFES-20"),
        help="Path to local PAD-UFES-20 directory containing metadata.csv and images/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "ml" / "reports",
        help="Directory where dataset_audit.json and dataset_audit.md will be written.",
    )
    parser.add_argument("--skip-archive-hash", action="store_true", help="Skip SHA-256 of large ZIP archives.")
    args = parser.parse_args(argv)

    audit = run_audit(args.dataset_dir, skip_archive_hash=args.skip_archive_hash)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "dataset_audit.json"
    md_path = args.output_dir / "dataset_audit.md"
    json_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(audit), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(
        f"Rows={audit['metadata_schema']['row_count']} "
        f"Matched={audit['image_mapping']['matched_count']} "
        f"Patients={audit['identifiers']['unique_patient_count']} "
        f"Lesions={audit['identifiers']['unique_lesion_count']} "
        f"Corrupt={audit['image_mapping']['corrupt_image_count']} "
        f"Duration={audit['audit_metadata']['duration_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
