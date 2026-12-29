import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from ml import workflow as w, evaluate
from ml.tests.test_m4 import synthetic_cv


def test_progress_and_fallback(tmp_path, capsys):
    variant = w.VARIANTS[0]
    folder = tmp_path / variant / "fold_0"
    folder.mkdir(parents=True)
    path = folder / "last_checkpoint.pt"
    torch.save(dict(fold=0, epoch=2, stage=1, model_state_dict={"x": torch.ones(1)}), path)
    before = path.read_bytes()
    assert not w.progress(tmp_path)
    output = capsys.readouterr().out
    assert "epoch 3/6" in output and "10 remaining" in output
    (folder / "history.json").write_text('{"fold":0,"epochs":[{"epoch":3}]}')
    assert "epoch 4/6" in w.fold_status(folder, variant, 0)[1]
    (folder / "fold_metrics.json").write_text("{")
    assert not w.fold_status(folder, variant, 0)[0]
    assert path.read_bytes() == before


def test_verified_workflow(tmp_path, monkeypatch):
    source, local = tmp_path / "Drive", tmp_path / "local"
    synthetic_cv(source, monkeypatch)
    (source / "majority_baseline_cv.json").write_text("{}")
    assert w.progress(source)
    original = w.inventory(source)
    assert "majority_baseline_cv.json" in original
    real = evaluate.evaluate
    monkeypatch.setattr(evaluate, "evaluate", lambda root: real(root, repeats=3))
    run = w.evaluate_snapshot(source, local)
    index = json.loads((local / "latest.json").read_text())
    assert index["files"] == original == w.inventory(run / "m3_full_cv")
    assert (run / "m4" / "README.md").is_file()
    assert w.evaluate_snapshot(source, local) == run
    assert w.inventory(source) == original
    (source / w.VARIANTS[1] / "fold_4" / "val_oof_logits.npz").unlink()
    assert not w.progress(source)


def test_bad_copy_never_publishes(tmp_path, monkeypatch):
    source = tmp_path / "remote"
    source.mkdir()
    (source / "example").write_bytes(b"partial")
    monkeypatch.setattr(w, "inventory", lambda root: {"example": "incorrect"})
    with pytest.raises(ValueError, match="Transfer mismatch"):
        w.evaluate_snapshot(source, tmp_path / "local")
    assert not (tmp_path / "local/latest.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell launcher")
def test_powershell_sync_and_status(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    root = tmp_path / "Google Drive" / "My Drive" / "DermaGuard"
    ml = root / "skin-lesion-agent/ml"
    ml.mkdir(parents=True)
    training = root / "training artifacts/m3_full_cv"
    training.mkdir(parents=True)
    protected = ["train_efficientnet.py", "data_loading.py", "requirements-colab.txt"]
    for filename in protected:
        (ml / filename).write_bytes(b"unchanged")
    cmd = [shutil.which("pwsh") or "powershell", "-NoProfile", "-File",
           str(repo / "scripts/run_ml_workflow.ps1"), "-DriveRoot", str(root)]

    def run(mode):
        result = subprocess.run([*cmd, mode], cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert "0/10" in run("-StatusOnly")
    assert not (ml / "evaluate.py").exists()
    assert "0/10" in run("-Once")
    synced = ["artifacts.py", "evaluate.py", "requirements-m4.txt", "notebooks/m4_development.ipynb"]
    assert {p.relative_to(ml).as_posix() for p in ml.rglob("*") if p.is_file()} == set(protected + synced)
    (ml / "evaluate.py").write_bytes(b"old M4")
    run("-SyncOnly")
    for name in synced:
        assert (ml / name).read_bytes() == (repo / "ml" / name).read_bytes()
    assert run("-SyncOnly").count("Unchanged") == 4
    env = dict(os.environ, DG_DRIVE_ROOT="", TEST_MOUNT=str(root.parent.parent), TEST_ENTRY=cmd[3])
    detected = subprocess.run([cmd[0], "-NoProfile", "-Command",
                               "New-PSDrive -Name Fixture -PSProvider FileSystem -Root $env:TEST_MOUNT | Out-Null; "
                               "& $env:TEST_ENTRY -StatusOnly"], env=env, capture_output=True, text=True)
    assert detected.returncode == 0 and str(root) in detected.stdout, detected.stderr
    assert all((ml / name).read_bytes() == b"unchanged" for name in protected)
    assert not list(training.iterdir())
