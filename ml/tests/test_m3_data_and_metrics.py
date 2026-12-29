"""PyTorch-free unit tests for M3 data loading, test isolation, preprocessing, and metrics."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.data_loading import (  # noqa: E402
    EXPECTED_CLASSES,
    IMAGENET_MEAN,
    LETTERBOX_FILL_RGB,
    ZipImageReader,
    assert_training_dependencies,
    build_dev_cv_comparison,
    check_training_dependencies,
    compute_class_weights,
    compute_classification_metrics,
    evaluate_majority_baseline,
    letterbox_resize_pil,
    load_dev_fold_records,
    normalize_rgb_to_chw_float32,
    rebuild_cv_summary,
    run_majority_baseline_cv,
    stage_verified_archives_locally,
    verify_dataset_files,
    verify_m2_manifests,
)

_REPORTS_DIR = _REPO_ROOT / "ml" / "reports"


def _make_png(seed: int, size: tuple[int, int] = (80, 40), mode: str = "RGBA") -> bytes:
    rng = np.random.default_rng(seed)
    c = 4 if mode == "RGBA" else 3
    arr = rng.integers(20, 230, size=(size[1], size[0], c), dtype=np.uint8)
    if mode == "RGBA":
        arr[:, :, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_real_m2_manifests_verify_and_exclude_frozen_test() -> None:
    manifest_csv = _REPORTS_DIR / "split_manifest.csv"
    if not manifest_csv.is_file():
        pytest.skip("M2 manifests not present.")

    verified = verify_m2_manifests(_REPORTS_DIR)
    assert set(verified.keys()) == {"split_manifest.csv", "patient_assignments.csv", "exclusion_manifest.json"}

    with manifest_csv.open(encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    test_ids = {r["img_id"] for r in all_rows if r["outer_split"] == "test"}
    test_pats = {r["patient_id"] for r in all_rows if r["outer_split"] == "test"}
    assert len(test_ids) == 340

    oof_val_ids: set[str] = set()
    for fold in range(5):
        tr, va = load_dev_fold_records(manifest_csv, val_fold=fold, num_folds=5)
        tr_ids = {r["img_id"] for r in tr}
        va_ids = {r["img_id"] for r in va}
        tr_pats = {r["patient_id"] for r in tr}
        va_pats = {r["patient_id"] for r in va}

        # Zero frozen test leakage!
        assert tr_ids.isdisjoint(test_ids)
        assert va_ids.isdisjoint(test_ids)
        assert tr_pats.isdisjoint(test_pats)
        assert va_pats.isdisjoint(test_pats)
        # Zero train/val patient leakage!
        assert tr_pats.isdisjoint(va_pats)
        # Pixel-only allowlist — zero demographic or biopsy fields!
        for rec in tr[:2] + va[:2]:
            assert set(rec.keys()) == {"img_id", "source_location", "patient_id", "diagnostic", "label", "dev_fold"}
        oof_val_ids.update(va_ids)

    assert len(oof_val_ids) == 1929
    assert oof_val_ids.isdisjoint(test_ids)


def test_zip_reader_letterbox_normalize_and_hash_verification(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    zp = images_dir / "imgs_part_1.zip"
    png_data = _make_png(7, size=(120, 60), mode="RGBA")
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("imgs_part_1/PAT_1_1_1.png", png_data)
    meta = tmp_path / "metadata.csv"
    meta.write_text("patient_id,lesion_id,img_id,diagnostic,biopsed\n", encoding="utf-8")

    # Missing archive must fail explicitly
    with pytest.raises(FileNotFoundError):
        verify_dataset_files(tmp_path, check_hashes=False)

    # Wrong hash must fail explicitly
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_dataset_files(
            tmp_path,
            expected_sha256={"metadata.csv": "0" * 64},
            check_hashes=True,
        )

    with ZipImageReader(tmp_path) as reader:
        rgb = reader.read_rgb_pil("images/imgs_part_1.zip::imgs_part_1/PAT_1_1_1.png")
    assert rgb.mode == "RGB"
    assert rgb.size == (120, 60)

    lb = letterbox_resize_pil(rgb, target_size=224, fill_rgb=LETTERBOX_FILL_RGB)
    assert lb.size == (224, 224)
    # Top padding pixel equals LETTERBOX_FILL_RGB
    assert lb.getpixel((0, 0)) == LETTERBOX_FILL_RGB

    chw = normalize_rgb_to_chw_float32(lb)
    assert chw.shape == (3, 224, 224)
    assert chw.dtype == np.float32
    # Pad pixel after ImageNet normalization is close to 0.0
    assert abs(float(chw[0, 0, 0]) - ((LETTERBOX_FILL_RGB[0] / 255.0 - IMAGENET_MEAN[0]) / 0.229)) < 1e-5


def test_class_weights_metrics_and_majority_baseline(tmp_path: Path) -> None:
    train_recs = (
        [{"label": 0}] * 20
        + [{"label": 1}] * 10
        + [{"label": 2}] * 2
        + [{"label": 3}] * 5
        + [{"label": 4}] * 5
        + [{"label": 5}] * 5
    )
    weights = compute_class_weights(train_recs)
    assert len(weights) == 6
    assert abs(np.mean(weights) - 1.0) < 1e-4
    # MEL (idx 2, n=2) gets highest weight; ACK (idx 0, n=20) lowest
    assert weights[2] > weights[1] > weights[0]

    # Metrics sanity
    m = compute_classification_metrics([0, 0, 1, 2, 3, 4, 5], [0, 1, 1, 2, 3, 4, 5])
    assert abs(m["accuracy"] - 6 / 7) < 1e-5
    assert 0.0 < m["macro_f1"] < 1.0
    assert sum(sum(r) for r in m["confusion_matrix"]) == 7

    val_recs = [{"label": 0}, {"label": 0}, {"label": 2}]
    base = evaluate_majority_baseline(train_recs, val_recs)
    assert base["majority_class"] == "ACK"
    assert abs(base["val_metrics"]["accuracy"] - 2 / 3) < 1e-5

    # Run 5-fold majority baseline against real M2 manifest if present
    manifest_csv = _REPORTS_DIR / "split_manifest.csv"
    if manifest_csv.is_file():
        res = run_majority_baseline_cv(manifest_csv, tmp_path)
        assert res["num_folds"] == 5
        assert (tmp_path / "majority_baseline_cv.json").is_file()
        saved = json.loads((tmp_path / "majority_baseline_cv.json").read_text(encoding="utf-8"))
        assert all(f["majority_class"] == "BCC" for f in saved["folds"])
        assert saved["mean_balanced_accuracy"] == pytest.approx(1.0 / 6.0, abs=1e-4)


def test_stage_verified_archives_locally_verifies_and_reuses(tmp_path: Path) -> None:
    src_dir = tmp_path / "drive_src"
    local_dir = tmp_path / "local_ssd"
    (src_dir / "images").mkdir(parents=True)

    expected_hashes: dict[str, str] = {}
    for idx in (1, 2, 3):
        rel = f"images/imgs_part_{idx}.zip"
        zp = src_dir / rel
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr(f"imgs_part_{idx}/PAT_{idx}_1_1.png", _make_png(idx, size=(32, 32), mode="RGB"))
        expected_hashes[rel] = hashlib.sha256(zp.read_bytes()).hexdigest()

    # First run verifies source hashes, copies all 3 ZIPs, and verifies copies
    report1 = stage_verified_archives_locally(
        src_dir, local_dir, expected_sha256=expected_hashes, verify_source_hashes=True
    )
    assert len(report1["archives"]) == 3
    for rel, info in report1["archives"].items():
        assert info["copied"] is True
        assert info["reused_existing"] is False
        assert info["sha256"] == expected_hashes[rel]
        assert (local_dir / rel).is_file()

    # Second run reuses already-verified local copies without re-copying
    report2 = stage_verified_archives_locally(
        src_dir, local_dir, expected_sha256=expected_hashes, verify_source_hashes=True
    )
    assert all(info["copied"] is False and info["reused_existing"] is True for info in report2["archives"].values())

    # Corrupted source archive fails explicitly before overwriting valid local copy
    bad_hashes = dict(expected_hashes)
    bad_hashes["images/imgs_part_1.zip"] = "f" * 64
    with pytest.raises(ValueError, match="Source archive SHA-256 mismatch"):
        stage_verified_archives_locally(src_dir, local_dir, expected_sha256=bad_hashes, verify_source_hashes=True)


def test_dependency_validation_logic() -> None:
    good_versions = {
        "torch": "2.4.1+cu121",
        "torchvision": "0.19.1+cu121",
        "numpy": "1.26.4",
        "pillow": "10.4.0",
        "tqdm": "4.66.5",
    }
    ok_report = check_training_dependencies(
        version_getter=lambda p: good_versions[p],
        module_exists=lambda _m: True,
    )
    assert ok_report["ok"] is True
    assert ok_report["missing"] == []
    assert ok_report["incompatible"] == []
    assert ok_report["safe_to_install"] == []

    # Missing pure-Python tqdm is safe_to_install, while torch/numpy are protected
    def _missing_getter(pkg: str) -> str:
        if pkg in {"torch", "tqdm"}:
            raise importlib.metadata.PackageNotFoundError(pkg)
        return good_versions[pkg]

    miss_report = check_training_dependencies(
        version_getter=_missing_getter,
        module_exists=lambda m: m not in {"torch", "tqdm"},
    )
    assert miss_report["ok"] is False
    assert miss_report["safe_to_install"] == ["tqdm"]
    with pytest.raises(RuntimeError, match="refusing to silently replace CUDA-compatible packages"):
        assert_training_dependencies(
            version_getter=_missing_getter,
            module_exists=lambda m: m not in {"torch", "tqdm"},
        )

    # Incompatible torch / numpy versions are rejected with actionable message
    bad_versions = {
        "torch": "1.13.1+cu117",
        "torchvision": "0.14.1+cu117",
        "numpy": "1.25.0",
        "pillow": "10.4.0",
        "tqdm": "4.66.5",
    }
    with pytest.raises(RuntimeError, match="Do NOT blindly run 'pip install -U'"):
        assert_training_dependencies(
            version_getter=lambda p: bad_versions[p],
            module_exists=lambda _m: True,
        )


def test_rebuild_cv_summary_partial_merge_and_fresh_reconstruction(tmp_path: Path) -> None:
    variant = "efficientnet_b0_finetuned"
    for fold, f1, bal, best_ep in [(0, 0.50, 0.52, 4), (1, 0.60, 0.62, 6)]:
        fd = tmp_path / variant / f"fold_{fold}"
        fd.mkdir(parents=True)
        (fd / "best_checkpoint.pt").write_bytes(b"ckpt")
        (fd / "val_oof_logits.npz").write_bytes(b"npz")
        (fd / "fold_metrics.json").write_text(
            json.dumps(
                {
                    "fold": fold,
                    "best_epoch": best_ep,
                    "best_val_metrics": {"macro_f1": f1, "balanced_accuracy": bal},
                }
            ),
            encoding="utf-8",
        )

    # Partial run of folds [0, 1] writes summary containing [0, 1] and missing [2, 3, 4]
    s1 = rebuild_cv_summary(tmp_path, variant, expected_num_folds=5, write=True)
    assert s1["folds_completed"] == [0, 1]
    assert s1["missing_folds"] == [2, 3, 4]
    assert s1["complete"] is False
    assert s1["mean_val_macro_f1"] == pytest.approx(0.55)

    # Simulate later partial run adding folds [2, 3, 4] — folds [0, 1] must be preserved!
    for fold, f1, bal, best_ep in [(2, 0.55, 0.57, 5), (3, 0.65, 0.67, 7), (4, 0.70, 0.72, 8)]:
        fd = tmp_path / variant / f"fold_{fold}"
        fd.mkdir(parents=True)
        (fd / "best_checkpoint.pt").write_bytes(b"ckpt")
        (fd / "val_oof_logits.npz").write_bytes(b"npz")
        (fd / "fold_metrics.json").write_text(
            json.dumps(
                {
                    "fold": fold,
                    "best_epoch": best_ep,
                    "best_val_metrics": {"macro_f1": f1, "balanced_accuracy": bal},
                }
            ),
            encoding="utf-8",
        )

    # Fresh reconstruction ignores in-memory state and sees all 5 completed folds
    s2 = rebuild_cv_summary(tmp_path, variant, expected_num_folds=5, write=True)
    assert s2["folds_completed"] == [0, 1, 2, 3, 4]
    assert s2["missing_folds"] == []
    assert s2["complete"] is True
    assert s2["mean_val_macro_f1"] == pytest.approx(0.60)
    assert s2["median_best_epoch"] == 6.0

    # Incomplete fold (missing val_oof_logits.npz) is excluded and reported
    (tmp_path / variant / "fold_4" / "val_oof_logits.npz").unlink()
    s3 = rebuild_cv_summary(tmp_path, variant, expected_num_folds=5, write=False)
    assert s3["folds_completed"] == [0, 1, 2, 3]
    assert s3["complete"] is False
    assert s3["incomplete_folds"] == [{"fold": 4, "missing_artifacts": ["val_oof_logits.npz"]}]

    # Comparison helper works solely from persisted files after fresh restart
    (tmp_path / "majority_baseline_cv.json").write_text(
        json.dumps({"num_folds": 5, "mean_macro_f1": 0.1, "mean_balanced_accuracy": 0.1667}),
        encoding="utf-8",
    )
    comp = build_dev_cv_comparison(tmp_path, expected_num_folds=5)
    assert comp["majority_baseline"]["complete"] is True
    assert comp["efficientnet_b0_finetuned"]["folds_completed"] == [0, 1, 2, 3]
    assert comp["efficientnet_b0_frozen"]["folds_completed"] == []
    assert comp["frozen_outer_test_evaluated"] is False
