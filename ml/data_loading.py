"""Reusable, PyTorch-free M3 data loading, archive verification, preprocessing, and metrics.

Reads the frozen M2 manifests strictly read-only, validates dataset archives
and metadata SHA-256 checksums, reads images directly from the original ZIP
archives via M2's ``source_location`` format (``images/imgs_part_X.zip::member``),
and STRUCTURALLY EXCLUDES the frozen outer ``test`` split so test images and
labels are never loaded during M3 training, validation, or CV.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import re
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image, ImageOps

EXPECTED_CLASSES: tuple[str, ...] = ("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(EXPECTED_CLASSES)}
INDEX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(EXPECTED_CLASSES)}
NUM_CLASSES = len(EXPECTED_CLASSES)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
# Integer RGB equivalent of ImageNet mean used for aspect-preserving letterbox padding
LETTERBOX_FILL_RGB: tuple[int, int, int] = (124, 116, 104)
DEFAULT_INPUT_SIZE = 224
MAX_UNCOMPRESSED_IMAGE_BYTES = 80 * 1024 * 1024

# Verified M1 / M2 SHA-256 fingerprints (read-only guardrails).
EXPECTED_DATASET_SHA256: dict[str, str] = {
    "metadata.csv": "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527",
    "images/imgs_part_1.zip": "0ab44f60938bf57445e12f518a8878954cc734e6b0aec6d01194e2d26b4b2dca",
    "images/imgs_part_2.zip": "e2d9a3cbd58e823f5ae33163c48643e7d1b54ae3f9e145f01f8e9f16a363a60b",
    "images/imgs_part_3.zip": "ecc4ef10143a43e1d01cb736773148607a78b530417eb76f2c38ad24bf5d0d2c",
}

EXPECTED_MANIFEST_SHA256: dict[str, str] = {
    "split_manifest.csv": "3bb8adf9a72fd860937ac7731808ea5efff166e8a2b731169b7c53b0f98877b1",
    "patient_assignments.csv": "9f235397dd211ed4935639d157d11a6c32c473301dde10bd07afb970ff854d77",
    "exclusion_manifest.json": "a6d95141a57a46129235079537ad52ef942001c0750d79c73ba070fbe35369d2",
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset_files(
    dataset_dir: Path,
    *,
    expected_sha256: dict[str, str] | None = None,
    check_hashes: bool = True,
) -> dict[str, Any]:
    """Verify metadata.csv and all three PAD-UFES-20 ZIP archives exist and match SHA-256."""
    expected = EXPECTED_DATASET_SHA256 if expected_sha256 is None else expected_sha256
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    results: dict[str, Any] = {}
    for rel_path, exp_hash in sorted(expected.items()):
        full_path = dataset_dir / rel_path
        if not full_path.is_file():
            raise FileNotFoundError(f"Required dataset file missing: {full_path}")
        size_bytes = full_path.stat().st_size
        actual_hash = sha256_file(full_path) if check_hashes else None
        if check_hashes and actual_hash != exp_hash:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: expected {exp_hash}, got {actual_hash}"
            )
        results[rel_path] = {
            "exists": True,
            "size_bytes": size_bytes,
            "sha256": actual_hash,
            "verified": check_hashes,
        }
    return results


def verify_m2_manifests(
    manifest_dir: Path,
    *,
    expected_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify frozen M2 manifests exist and are unmodified (read-only check)."""
    expected = EXPECTED_MANIFEST_SHA256 if expected_sha256 is None else expected_sha256
    if not manifest_dir.is_dir():
        raise FileNotFoundError(f"Manifest directory not found: {manifest_dir}")

    results: dict[str, Any] = {}
    for filename, exp_hash in sorted(expected.items()):
        full_path = manifest_dir / filename
        if not full_path.is_file():
            raise FileNotFoundError(f"Required M2 manifest missing: {full_path}")
        actual = sha256_file(full_path)
        if actual != exp_hash:
            raise ValueError(
                f"M2 manifest SHA-256 mismatch for {filename}: expected {exp_hash}, got {actual}. "
                "Do not modify or regenerate M2 manifests."
            )
        results[filename] = {"sha256": actual, "verified": True}
    return results


def load_dev_fold_records(
    manifest_path: Path,
    *,
    val_fold: int,
    num_folds: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load pixel-only ``(train_records, val_records)`` strictly from ``outer_split == 'dev'``.

    Frozen outer ``test`` rows are dropped immediately on read and are NEVER
    returned to callers, preventing accidental test leakage during M3.
    """
    if not (0 <= val_fold < num_folds):
        raise ValueError(f"val_fold must be in [0, {num_folds - 1}], got {val_fold}.")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"split_manifest.csv not found: {manifest_path}")

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    seen_img_ids: set[str] = set()
    test_rows_skipped = 0

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"img_id", "source_location", "patient_id", "diagnostic", "outer_split", "dev_fold"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"split_manifest.csv missing required columns: {sorted(missing)}")

        for row in reader:
            outer_split = row["outer_split"].strip()
            if outer_split == "test":
                # Explicitly discard frozen test row without storing label, path, or metadata.
                test_rows_skipped += 1
                continue
            if outer_split != "dev":
                raise ValueError(f"Unexpected outer_split value: {outer_split!r}")

            img_id = row["img_id"].strip()
            if img_id in seen_img_ids:
                raise ValueError(f"Duplicate img_id in dev manifest: {img_id}")
            seen_img_ids.add(img_id)

            diag = row["diagnostic"].strip()
            if diag not in CLASS_TO_INDEX:
                raise ValueError(f"Unexpected diagnostic label {diag!r} for {img_id}")

            fold_raw = row["dev_fold"].strip()
            if not fold_raw.isdigit():
                raise ValueError(f"Invalid dev_fold {fold_raw!r} for dev record {img_id}")
            fold_idx = int(fold_raw)
            if not (0 <= fold_idx < num_folds):
                raise ValueError(f"dev_fold {fold_idx} out of range [0, {num_folds - 1}] for {img_id}")

            # Allowlist ONLY image-location, label, and grouping IDs (ZERO demographics/biopsed!).
            record: dict[str, Any] = {
                "img_id": img_id,
                "source_location": row["source_location"].strip(),
                "patient_id": row["patient_id"].strip(),
                "diagnostic": diag,
                "label": CLASS_TO_INDEX[diag],
                "dev_fold": fold_idx,
            }
            if fold_idx == val_fold:
                val_records.append(record)
            else:
                train_records.append(record)

    if not train_records or not val_records:
        raise ValueError(f"Empty train ({len(train_records)}) or val ({len(val_records)}) split for fold {val_fold}.")

    # Hard patient-disjointness assertion
    train_pats = {r["patient_id"] for r in train_records}
    val_pats = {r["patient_id"] for r in val_records}
    overlap = train_pats & val_pats
    if overlap:
        raise ValueError(f"Patient leakage between train and val on fold {val_fold}: {sorted(overlap)[:5]}")

    # Stable ordering
    train_records.sort(key=lambda r: r["img_id"])
    val_records.sort(key=lambda r: r["img_id"])
    return train_records, val_records


class ZipImageReader:
    """Thread-safe-per-worker cached read-only reader for M2 ``source_location`` entries.

    Supports both ``relative/archive.zip::internal/path.png`` and plain relative file paths.
    """

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._stack = ExitStack()
        self._zip_handles: dict[Path, zipfile.ZipFile] = {}

    def _get_zip(self, zip_path: Path) -> zipfile.ZipFile:
        resolved = zip_path.resolve()
        if resolved not in self._zip_handles:
            if not resolved.is_file():
                raise FileNotFoundError(f"Image archive not found: {resolved}")
            self._zip_handles[resolved] = self._stack.enter_context(zipfile.ZipFile(resolved, "r"))
        return self._zip_handles[resolved]

    def read_rgb_pil(self, source_location: str) -> Image.Image:
        """Read an image from archive or disk and convert deterministically to RGB PIL."""
        if "::" in source_location:
            rel_zip, member = source_location.split("::", 1)
            zf = self._get_zip(self.dataset_dir / rel_zip)
            info = zf.getinfo(member)
            if info.file_size > MAX_UNCOMPRESSED_IMAGE_BYTES:
                raise ValueError(f"Archive member exceeds size cap: {source_location} ({info.file_size} bytes)")
            raw = zf.read(info)
        else:
            file_path = self.dataset_dir / source_location
            if not file_path.is_file():
                raise FileNotFoundError(f"Image file not found: {file_path}")
            raw = file_path.read_bytes()

        with Image.open(io.BytesIO(raw)) as img:
            # Matches M2 canonical decode verbatim (lossless for opaque PAD-UFES-20 RGBA).
            return ImageOps.exif_transpose(img).convert("RGB").copy()

    def close(self) -> None:
        self._stack.close()
        self._zip_handles.clear()

    def __enter__(self) -> ZipImageReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def letterbox_resize_pil(
    image: Image.Image,
    *,
    target_size: int = DEFAULT_INPUT_SIZE,
    fill_rgb: tuple[int, int, int] = LETTERBOX_FILL_RGB,
) -> Image.Image:
    """Aspect-ratio-preserving resize with deterministic centered padding (no cropping)."""
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")

    scale = target_size / float(max(w, h))
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))
    resample = Image.Resampling.BICUBIC if scale > 1.0 else Image.Resampling.LANCZOS
    resized = rgb.resize((new_w, new_h), resample=resample)
    canvas = Image.new("RGB", (target_size, target_size), fill_rgb)
    paste_x = (target_size - new_w) // 2
    paste_y = (target_size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def normalize_rgb_to_chw_float32(
    image: Image.Image,
    *,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert an RGB PIL image into normalized CHW float32 array matching ImageNet stats."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normed = (arr - mean_arr) / std_arr
    return np.ascontiguousarray(normed.transpose(2, 0, 1), dtype=np.float32)


def compute_class_weights(
    train_records: list[dict[str, Any]],
    *,
    num_classes: int = NUM_CLASSES,
    min_weight: float = 0.25,
    max_weight: float = 10.0,
) -> list[float]:
    """Compute clipped, mean-1.0 inverse-frequency class weights from training fold ONLY."""
    counts = Counter(int(r["label"]) for r in train_records)
    total = len(train_records)
    raw = []
    for idx in range(num_classes):
        cnt = counts.get(idx, 0)
        if cnt <= 0:
            raise ValueError(f"Training fold is missing class index {idx} ({INDEX_TO_CLASS.get(idx)}).")
        w = total / float(num_classes * cnt)
        raw.append(float(np.clip(w, min_weight, max_weight)))
    mean_w = sum(raw) / float(len(raw))
    return [round(w / mean_w, 6) for w in raw]


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    class_names: tuple[str, ...] = EXPECTED_CLASSES,
) -> dict[str, Any]:
    """Pure-NumPy deterministic multi-class classification metrics (no sklearn required)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError(f"Invalid y_true/y_pred shapes: {yt.shape}, {yp.shape}")

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(yt.tolist(), yp.tolist()):
        if not (0 <= t < num_classes and 0 <= p < num_classes):
            raise ValueError(f"Label out of bounds: true={t}, pred={p}")
        cm[t, p] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_vals: list[float] = []
    recall_vals: list[float] = []

    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1_vals.append(f1)
            recall_vals.append(rec)
        per_class[class_names[c]] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        }

    accuracy = float(np.trace(cm)) / float(yt.size)
    macro_f1 = float(np.mean(f1_vals)) if f1_vals else 0.0
    balanced_acc = float(np.mean(recall_vals)) if recall_vals else 0.0

    return {
        "sample_count": int(yt.size),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_majority_baseline(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Model 0: deterministic majority-class baseline evaluated on a dev validation fold."""
    counts = Counter(int(r["label"]) for r in train_records)
    majority_idx = sorted(counts.keys(), key=lambda k: (-counts[k], k))[0]
    y_true = [int(r["label"]) for r in val_records]
    y_pred = [majority_idx] * len(val_records)
    metrics = compute_classification_metrics(y_true, y_pred)
    return {
        "model_name": "majority_baseline",
        "majority_class": INDEX_TO_CLASS[majority_idx],
        "majority_class_index": majority_idx,
        "train_count": len(train_records),
        "val_metrics": metrics,
    }


def run_majority_baseline_cv(manifest_path: Path, output_dir: Path, *, num_folds: int = 5) -> dict[str, Any]:
    """Run Model 0 across all 5 dev folds and persist JSON summary (never touches test)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_results: list[dict[str, Any]] = []
    for fold in range(num_folds):
        tr, va = load_dev_fold_records(manifest_path, val_fold=fold, num_folds=num_folds)
        res = evaluate_majority_baseline(tr, va)
        res["fold"] = fold
        fold_results.append(res)

    summary = {
        "model_name": "majority_baseline",
        "num_folds": num_folds,
        "mean_macro_f1": round(float(np.mean([f["val_metrics"]["macro_f1"] for f in fold_results])), 6),
        "mean_balanced_accuracy": round(float(np.mean([f["val_metrics"]["balanced_accuracy"] for f in fold_results])), 6),
        "mean_accuracy": round(float(np.mean([f["val_metrics"]["accuracy"] for f in fold_results])), 6),
        "folds": fold_results,
    }
    (output_dir / "majority_baseline_cv.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# M3 hardening helpers: Colab dependency checks, local ZIP staging, summaries
# ---------------------------------------------------------------------------

REQUIRED_TRAINING_PACKAGES: tuple[dict[str, Any], ...] = (
    {"package": "torch", "module": "torch", "min": (2, 1, 0), "max_exclusive": (3, 0, 0), "protected": True},
    {"package": "torchvision", "module": "torchvision", "min": (0, 16, 0), "max_exclusive": (1, 0, 0), "protected": True},
    {"package": "numpy", "module": "numpy", "min": (1, 26, 0), "max_exclusive": None, "protected": True},
    {"package": "pillow", "module": "PIL", "min": (10, 0, 0), "max_exclusive": None, "protected": False},
    {"package": "tqdm", "module": "tqdm", "min": (4, 66, 0), "max_exclusive": None, "protected": False},
)


def _parse_version_tuple(version_str: str) -> tuple[int, int, int] | None:
    """Parse major.minor.patch from PEP 440 strings (ignoring +cu121/+cpu/pre-release suffixes)."""
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", version_str)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2) or 0), int(match.group(3) or 0))


def _format_version_tuple(ver: tuple[int, int, int]) -> str:
    return ".".join(str(x) for x in ver)


def check_training_dependencies(
    *,
    specs: tuple[dict[str, Any], ...] = REQUIRED_TRAINING_PACKAGES,
    version_getter: Any | None = None,
    module_exists: Any | None = None,
) -> dict[str, Any]:
    """Validate installed M3 package presence and version bounds without modifying packages.

    Protected CUDA-sensitive packages (``torch``, ``torchvision``, ``numpy``) are
    flagged rather than silently reinstalled or upgraded.
    """
    get_ver = importlib.metadata.version if version_getter is None else version_getter
    has_mod = (lambda name: importlib.util.find_spec(name) is not None) if module_exists is None else module_exists

    versions: dict[str, str | None] = {}
    missing: list[dict[str, Any]] = []
    incompatible: list[dict[str, Any]] = []

    for spec in specs:
        pkg = str(spec["package"])
        mod = str(spec["module"])
        min_ver = spec["min"]
        max_excl = spec["max_exclusive"]
        protected = bool(spec.get("protected", False))
        constraint = f">={_format_version_tuple(min_ver)}" + (
            f",<{_format_version_tuple(max_excl)}" if max_excl is not None else ""
        )

        raw_ver: str | None = None
        try:
            raw_ver = str(get_ver(pkg))
        except importlib.metadata.PackageNotFoundError:
            raw_ver = None

        if raw_ver is None:
            if not has_mod(mod):
                versions[pkg] = None
                missing.append({"package": pkg, "module": mod, "constraint": constraint, "protected": protected})
                continue
            versions[pkg] = "unknown"
            incompatible.append(
                {
                    "package": pkg,
                    "installed": "unknown",
                    "constraint": constraint,
                    "protected": protected,
                    "reason": "module importable but package metadata version unavailable",
                }
            )
            continue

        versions[pkg] = raw_ver
        parsed = _parse_version_tuple(raw_ver)
        if parsed is None:
            incompatible.append(
                {
                    "package": pkg,
                    "installed": raw_ver,
                    "constraint": constraint,
                    "protected": protected,
                    "reason": f"unparseable version string {raw_ver!r}",
                }
            )
            continue

        if parsed < min_ver or (max_excl is not None and parsed >= max_excl):
            incompatible.append(
                {
                    "package": pkg,
                    "installed": raw_ver,
                    "constraint": constraint,
                    "protected": protected,
                    "reason": f"installed {raw_ver} does not satisfy {constraint}",
                }
            )

    return {
        "ok": not missing and not incompatible,
        "versions": versions,
        "missing": missing,
        "incompatible": incompatible,
        "safe_to_install": [m["package"] for m in missing if not m["protected"]],
    }


def assert_training_dependencies(
    *,
    specs: tuple[dict[str, Any], ...] = REQUIRED_TRAINING_PACKAGES,
    version_getter: Any | None = None,
    module_exists: Any | None = None,
) -> dict[str, Any]:
    """Raise an actionable RuntimeError if any required M3 dependency is missing or incompatible."""
    report = check_training_dependencies(
        specs=specs,
        version_getter=version_getter,
        module_exists=module_exists,
    )
    if report["ok"]:
        return report

    lines = ["M3 dependency validation failed (refusing to silently replace CUDA-compatible packages):"]
    for item in report["missing"]:
        action = (
            "Select a standard Colab GPU runtime with preinstalled CUDA-matched wheels."
            if item["protected"]
            else f"Install missing pure-Python dependency: pip install '{item['package']}{item['constraint']}'"
        )
        lines.append(f"  - MISSING {item['package']} ({item['constraint']}): {action}")
    for item in report["incompatible"]:
        action = (
            "Do NOT blindly run 'pip install -U' on Colab's torch/torchvision/numpy. "
            "Use a compatible runtime or install matching CUDA wheels explicitly."
            if item["protected"]
            else f"Update {item['package']} to satisfy {item['constraint']}."
        )
        lines.append(f"  - INCOMPATIBLE {item['package']}=={item['installed']} ({item['constraint']}): {action}")
    raise RuntimeError("\n".join(lines))


def stage_verified_archives_locally(
    source_dataset_dir: Path,
    local_dataset_dir: Path,
    *,
    expected_sha256: dict[str, str] | None = None,
    archive_rel_paths: tuple[str, ...] | None = None,
    verify_source_hashes: bool = True,
) -> dict[str, Any]:
    """Verify source ZIP archives read-only, copy atomically to local SSD, and verify copies.

    Original archives under ``source_dataset_dir`` are never modified. If a local
    destination archive already exists and matches its expected SHA-256, it is
    reused without re-copying.
    """
    expected = EXPECTED_DATASET_SHA256 if expected_sha256 is None else expected_sha256
    targets = (
        tuple(sorted(p for p in expected if p.lower().endswith(".zip")))
        if archive_rel_paths is None
        else tuple(archive_rel_paths)
    )
    if not targets:
        raise ValueError("No ZIP archives selected for local staging.")

    src_root = Path(source_dataset_dir)
    dst_root = Path(local_dataset_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src_root}")
    dst_root.mkdir(parents=True, exist_ok=True)

    staged: dict[str, Any] = {}
    for rel_path in targets:
        if rel_path not in expected:
            raise ValueError(f"Missing expected SHA-256 checksum for archive: {rel_path}")
        exp_hash = expected[rel_path]
        src_file = src_root / rel_path
        dst_file = dst_root / rel_path
        if not src_file.is_file():
            raise FileNotFoundError(f"Source archive missing: {src_file}")

        if verify_source_hashes:
            src_hash = sha256_file(src_file)
            if src_hash != exp_hash:
                raise ValueError(
                    f"Source archive SHA-256 mismatch for {rel_path}: expected {exp_hash}, got {src_hash}"
                )
        else:
            src_hash = None

        dst_file.parent.mkdir(parents=True, exist_ok=True)
        copied = False
        if dst_file.is_file():
            existing_hash = sha256_file(dst_file)
            if existing_hash == exp_hash:
                staged[rel_path] = {
                    "source_path": str(src_file),
                    "local_path": str(dst_file),
                    "size_bytes": dst_file.stat().st_size,
                    "sha256": existing_hash,
                    "source_verified": verify_source_hashes,
                    "copied": False,
                    "reused_existing": True,
                }
                continue

        tmp_file = dst_file.with_suffix(dst_file.suffix + ".tmp")
        try:
            with src_file.open("rb") as f_in, tmp_file.open("wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=8 * 1024 * 1024)
                f_out.flush()
                os.fsync(f_out.fileno())
            copied_hash = sha256_file(tmp_file)
            if copied_hash != exp_hash:
                raise ValueError(
                    f"Copied archive SHA-256 mismatch for {rel_path}: expected {exp_hash}, got {copied_hash}"
                )
            os.replace(tmp_file, dst_file)
            copied = True
        finally:
            if tmp_file.exists():
                tmp_file.unlink()

        staged[rel_path] = {
            "source_path": str(src_file),
            "local_path": str(dst_file),
            "size_bytes": dst_file.stat().st_size,
            "sha256": copied_hash,
            "source_verified": verify_source_hashes,
            "copied": copied,
            "reused_existing": False,
        }

    return {
        "source_dataset_dir": str(src_root),
        "local_dataset_dir": str(dst_root),
        "archives": staged,
    }


def rebuild_cv_summary(
    output_dir: Path,
    model_variant: str,
    *,
    expected_num_folds: int = 5,
    write: bool = False,
) -> dict[str, Any]:
    """Reconstruct CV summary strictly from persisted complete fold artifacts.

    A fold is included ONLY when all three required completion artifacts exist:
    ``best_checkpoint.pt``, ``fold_metrics.json``, and ``val_oof_logits.npz``.
    Partial-fold runs therefore merge cleanly without erasing previously completed folds.
    """
    variant_dir = Path(output_dir) / model_variant
    fold_summaries: list[dict[str, Any]] = []
    incomplete_folds: list[dict[str, Any]] = []

    for fold in range(expected_num_folds):
        fold_dir = variant_dir / f"fold_{fold}"
        best_ckpt = fold_dir / "best_checkpoint.pt"
        metrics_file = fold_dir / "fold_metrics.json"
        oof_file = fold_dir / "val_oof_logits.npz"

        present = {
            "best_checkpoint.pt": best_ckpt.is_file(),
            "fold_metrics.json": metrics_file.is_file(),
            "val_oof_logits.npz": oof_file.is_file(),
        }
        if all(present.values()):
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            fold_summaries.append(data)
        elif any(present.values()) or (fold_dir / "last_checkpoint.pt").is_file():
            missing_names = [name for name, ok in present.items() if not ok]
            incomplete_folds.append({"fold": fold, "missing_artifacts": missing_names})

    folds_completed = [int(s["fold"]) for s in fold_summaries]
    missing_folds = [f for f in range(expected_num_folds) if f not in folds_completed]

    if fold_summaries:
        mean_f1: float | None = round(float(np.mean([s["best_val_metrics"]["macro_f1"] for s in fold_summaries])), 6)
        std_f1: float | None = round(float(np.std([s["best_val_metrics"]["macro_f1"] for s in fold_summaries])), 6)
        mean_bal_acc: float | None = round(
            float(np.mean([s["best_val_metrics"]["balanced_accuracy"] for s in fold_summaries])), 6
        )
        median_best_ep: float | None = float(np.median([s["best_epoch"] for s in fold_summaries]))
    else:
        mean_f1 = None
        std_f1 = None
        mean_bal_acc = None
        median_best_ep = None

    summary: dict[str, Any] = {
        "model_variant": model_variant,
        "expected_num_folds": expected_num_folds,
        "folds_completed": folds_completed,
        "folds_run": folds_completed,
        "missing_folds": missing_folds,
        "incomplete_folds": incomplete_folds,
        "complete": len(folds_completed) == expected_num_folds and not incomplete_folds,
        "mean_val_macro_f1": mean_f1,
        "std_val_macro_f1": std_f1,
        "mean_val_balanced_accuracy": mean_bal_acc,
        "median_best_epoch": median_best_ep,
        "frozen_test_touched": False,
        "folds": fold_summaries,
    }
    if write:
        summary_path = variant_dir / "cv_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = summary_path.with_suffix(summary_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, summary_path)
    return summary


def build_dev_cv_comparison(
    artifact_dir: Path,
    *,
    expected_num_folds: int = 5,
) -> dict[str, Any]:
    """Reconstruct Model 0/1/2 dev-only comparison from persisted Drive artifacts."""
    root = Path(artifact_dir)
    comparison: dict[str, Any] = {}

    baseline_path = root / "majority_baseline_cv.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        comparison["majority_baseline"] = {
            "complete": baseline.get("num_folds") == expected_num_folds,
            "mean_val_macro_f1": baseline.get("mean_macro_f1"),
            "mean_val_balanced_accuracy": baseline.get("mean_balanced_accuracy"),
        }
    else:
        comparison["majority_baseline"] = None

    for variant in ("efficientnet_b0_frozen", "efficientnet_b0_finetuned"):
        s = rebuild_cv_summary(root, variant, expected_num_folds=expected_num_folds, write=False)
        comparison[variant] = {
            "complete": s["complete"],
            "folds_completed": s["folds_completed"],
            "missing_folds": s["missing_folds"],
            "incomplete_folds": s["incomplete_folds"],
            "mean_val_macro_f1": s["mean_val_macro_f1"],
            "std_val_macro_f1": s["std_val_macro_f1"],
            "mean_val_balanced_accuracy": s["mean_val_balanced_accuracy"],
            "median_best_epoch": s["median_best_epoch"],
        }

    comparison["frozen_outer_test_evaluated"] = False
    return comparison
