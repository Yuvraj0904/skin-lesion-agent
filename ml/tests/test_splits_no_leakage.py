"""Automated leakage & invariant verification against generated M2 manifests."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_REPORTS_DIR = _REPO_ROOT / "ml" / "reports"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.prepare_dataset import (  # noqa: E402
    build_default_exclusions,
    EXPECTED_CLASS_SET,
    verify_no_leakage,
)

SPLIT_MANIFEST = _REPORTS_DIR / "split_manifest.csv"
EXCLUSION_MANIFEST = _REPORTS_DIR / "exclusion_manifest.json"
PATIENT_MANIFEST = _REPORTS_DIR / "patient_assignments.csv"
SPLIT_SUMMARY = _REPORTS_DIR / "split_summary.json"

pytestmark = pytest.mark.skipif(
    not any(p.exists() for p in (SPLIT_MANIFEST, EXCLUSION_MANIFEST, PATIENT_MANIFEST)),
    reason="M2 manifests not yet generated under ml/reports/.",
)


def _load_retained() -> list[dict[str, str]]:
    with SPLIT_MANIFEST.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _load_exclusions() -> dict:
    return json.loads(EXCLUSION_MANIFEST.read_text(encoding="utf-8"))


def test_no_patient_lesion_or_hash_leakage_across_all_splits() -> None:
    retained = _load_retained()
    exclusions = _load_exclusions()
    excl_names = {r["img_id"] for r in exclusions["records"]}

    res = verify_no_leakage(retained, excluded_filenames=excl_names)
    assert res["all_checks_passed"] is True
    assert res["duplicate_retained_img_count"] == 0
    assert res["excluded_in_retained_count"] == 0
    assert res["patients_with_multiple_assignments"] == 0
    for field in ("patient_id", "composite_lesion_key", "original_file_sha256", "decoded_rgb_sha256"):
        assert res["assigned_split_overlaps"][field] == 0
        assert res["atomic_fold_overlaps"][field] == 0


def test_quarantined_and_deduplicated_files_enforced_exactly() -> None:
    retained = _load_retained()
    retained_names = {r["img_id"] for r in retained}

    import hashlib

    rules = build_default_exclusions()
    # Fingerprint of the original decision map, including retained-copy references.
    assert hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest() == (
        "b553091ed1b63d232e49a66c2679a056ae46b82fe9f6f2a576dc2ad4096178a4"
    )
    assert retained_names.isdisjoint(rules)
    dropped = [r for r in _load_exclusions()["records"] if r["status"] == "deduplicated_dropped"]
    assert len(dropped) == 3
    for row in dropped:
        matches = [r for r in retained if r["original_file_sha256"] == row["original_file_sha256"]]
        assert len(matches) == 1
        assert row["reason"].endswith("(kept " + matches[0]["img_id"] + ")")
    assert len(retained) == 2298 - 26 - 3 == 2269


def test_every_retained_row_and_patient_valid_and_unique() -> None:
    retained = _load_retained()
    with PATIENT_MANIFEST.open(encoding="utf-8") as fh:
        patients = list(csv.DictReader(fh))

    seen_imgs = set()
    pat_to_split: dict[str, set[str]] = defaultdict(set)
    for r in retained:
        assert r["img_id"] not in seen_imgs
        seen_imgs.add(r["img_id"])
        assert r["diagnostic"] in EXPECTED_CLASS_SET
        assert r["composite_lesion_key"] == f"{r['patient_id']}::{r['lesion_id']}"
        assert r["outer_split"] in {"dev", "test"}
        assert r["assigned_split"] in {"train", "val", "test"}
        pat_to_split[r["patient_id"]].add(r["assigned_split"])

    assert all(len(s) == 1 for s in pat_to_split.values())
    assert len(patients) == len(pat_to_split)


def test_all_six_classes_present_in_dev_and_test_and_mel_preserved() -> None:
    summary = json.loads(SPLIT_SUMMARY.read_text(encoding="utf-8"))
    for split_name in ("dev", "test"):
        by_cls = summary["by_outer_split"][split_name]["by_class"]
        for cls in EXPECTED_CLASS_SET:
            assert by_cls[cls]["patients"] >= 1, f"{cls} missing from {split_name}"
            assert by_cls[cls]["images"] >= 1, f"{cls} missing images from {split_name}"

    assert summary["overall_retained"]["by_class"]["MEL"]["images"] == 52
    assert summary["overall_retained"]["by_class"]["MEL"]["patients"] == 36
    # Verify no sensitive demographic columns leaked into split_manifest.csv
    with SPLIT_MANIFEST.open(encoding="utf-8") as fh:
        headers = set(csv.DictReader(fh).fieldnames or [])
    for forbidden in ("age", "gender", "fitspatrick", "smoke", "drink", "background_father", "background_mother"):
        assert forbidden not in headers
