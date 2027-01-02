"""Only synthetic data in these tests. The real frozen partition stays closed."""
import io
import json
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from ml import heldout, verified_bundle as bundle


def test_no_access_before_authorization(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Attempted access before authorization")
    monkeypatch.setattr(heldout, "stage", forbidden)
    monkeypatch.setattr(heldout, "locked_partition", forbidden)
    for invalid in ("", "dg-v1", None, heldout.AUTHORIZATION[:-1]):
        with pytest.raises(ValueError, match="authorization"):
            heldout.evaluate_locked(invalid, None, None, None, None)


def test_aggregate_only_and_missing_classes():
    data = heldout.aggregate([0,1,0,1],np.eye(6)[[0,1,1,0]],["a","a","b","b"],repeats=10)
    assert data["metrics"]["accuracy"] == .5
    assert data["patients"] == 2 and len(data["errors"]) == 2
    assert data["metrics"]["per_class"]["MEL"]["roc_auc"] is None
    assert data["metrics"]["per_class"]["MEL"]["pr_auc"] is None
    assert sum(b["count"] for b in data["metrics"]["reliability_bins"]) == 4
    assert data["metrics"]["patient_ci95"]["accuracy"]["valid"] == 10
    assert "patient_id" not in json.dumps(data)


def test_archive_rejects_extra_paths(tmp_path,monkeypatch):
    path = tmp_path/"bad.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("../bad",b"test")
    with pytest.raises(ValueError,match="digest"):
        bundle.stage(path,tmp_path/"stage")
    monkeypatch.setattr(bundle,"ARCHIVE",heldout.data.sha256_file(path))
    with pytest.raises(ValueError,match="entries"):
        bundle.stage(path,tmp_path/"stage")
    assert not (tmp_path/"bad").exists()


def test_synthetic_report_pipeline(tmp_path,monkeypatch):
    import hashlib
    from ml import data_loading as data
    fixture = io.BytesIO()
    Image.new("RGB",(64,48),"blue").save(fixture, format="PNG")
    raw = fixture.getvalue()
    name = "images/probe.zip"
    (tmp_path/"images").mkdir()
    with zipfile.ZipFile(tmp_path/name,"w") as z:
        z.writestr("probe.png",raw)
    rows = [dict(source_location=name+"::probe.png",diagnostic=label,patient_id=f"fixture-{i}",
                 original_file_sha256=hashlib.sha256(raw).hexdigest())
            for i,label in enumerate(data.EXPECTED_CLASSES)]
    monkeypatch.setattr(heldout,"locked_partition",lambda _:rows)
    monkeypatch.setattr(data,"EXPECTED_DATASET_SHA256",{name:data.sha256_file(tmp_path/name)})
    monkeypatch.setattr(heldout,"stage",lambda *args:SimpleNamespace(models=[object()]*5))
    monkeypatch.setattr(heldout.runtime,"predict_logits",lambda models,x:np.arange(6,dtype=float))
    monkeypatch.setitem(sys.modules,"resource",SimpleNamespace(
        RUSAGE_SELF=0,getrusage=lambda _:SimpleNamespace(ru_maxrss=1024)))
    # Sources and results must be in separate directories.
    results = tmp_path/"results"
    inputs = tmp_path/"input"
    inputs.mkdir()
    (tmp_path/"images").rename(inputs/"images")
    output = results/"aggregate.zip"
    args = (heldout.AUTHORIZATION,tmp_path/"archive",tmp_path/"reports",inputs,output)
    heldout.evaluate_locked(*args)
    with zipfile.ZipFile(output) as z:
        assert set(z.namelist())=={"heldout.json","confusion.svg","README.md"}
        report = z.read("heldout.json")
        assert b"fixture-" not in report and b"probe.png" not in report
        result = json.loads(report)
        assert result["images"]==6 and result["runtime"]["latency_ms"]["p95"]>0
    with pytest.raises(ValueError,match="existing report"):
        heldout.evaluate_locked(*args)
