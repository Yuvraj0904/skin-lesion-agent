"""Synthetic evidence only. No production loss values or training data."""
import hashlib
import inspect
import json
import torch

import numpy as np
import pytest
from ml import artifacts as a, data_loading as d, evaluate as ev, evidence as e
from ml import train_efficientnet as trainer
from ml.tests.test_m4 import synthetic_cv


def pin(rows):
    raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    return e.Evidence(raw, hashlib.sha256(raw).hexdigest())


def fixture(root, monkeypatch):
    folds, *_ = synthetic_cv(root, monkeypatch)
    monkeypatch.setattr(e, "SIZES", (6,)*5)
    function = hashlib.sha256(inspect.getsource(trainer._evaluate_loader).encode()).hexdigest()
    sources = {name: "a"*64 for name in ("ml/train_efficientnet.py","ml/data_loading.py","ml/artifacts.py")}
    rows = [dict(event="runtime", gpu="Tesla T4", capability=[7,5], cudnn_deterministic=True,
                 cudnn_benchmark=False, autocast_dtype="torch.float16", torch="test", torchvision="test",
                 cuda_build="test", cudnn=1, numpy="test", sources=dict(sources,validation_function=function)),
            dict(event="environment_comparison", original_environment_verified=False),
            dict(event="verified_inputs", manifests=d.EXPECTED_MANIFEST_SHA256,
                 dataset=d.EXPECTED_DATASET_SHA256,dev_counts=[6]*5)]
    results = []
    for v,i in sorted(e.KEYS):
        folder = root/v/f"fold_{i}"
        cfg = json.loads((folder/"fold_config.json").read_text())
        metrics = json.loads((folder/"fold_metrics.json").read_text())
        checkpoint = folder/"best_checkpoint.pt"
        best = torch.load(checkpoint,weights_only=True)
        z = float(a.validation_loss(np.eye(6),list(range(6)),[1]*6,32))
        s = z+0.00008
        f = round(s,6)
        metrics["best_val_loss"] = f
        best["val_loss"] = s
        torch.save(best,checkpoint)
        (folder/"fold_metrics.json").write_text(json.dumps(metrics))
        (folder/"last_checkpoint.pt").write_bytes(b"synthetic identity")
        rows.append(dict(event="preflight",variant=v,fold=i,completed=True,
                         original_device=dict(gpu_name="Tesla T4",cuda_available=True),
                         fingerprint=cfg["config_fingerprint"],
                         hashes={f"{v}/fold_{i}/{name}":d.sha256_file(folder/name) for name in e.FILES}))
        losses = dict(selection=s,final_summary=f,saved_oof=z,cuda_replay=s,cpu32_saved=z,
                      cuda_amp_saved=s,replay_oof=z)
        strict = dict(saved_vs_selection=False,saved_vs_summary=False,cpu_vs_saved=True,
                      cuda_saved_vs_saved=False,cuda_saved_vs_selection=True,cuda_saved_vs_summary=True,
                      replay_vs_selection=True,replay_vs_summary=True,replay_vs_reconstructed=False)
        results.append(dict(event="fold",variant=v,fold=i,n=6,batches=1,last_batch=6,
                            exact_logits=True,metrics_match=True,summary_rounding_exact=True,
                            changed_top1=0,changes=[],different_values=0,rms=0,max_abs=0,
                            autocast=True,gradients=False,model_output="torch.float16",autocast_dtype="torch.float16",
                            loss_output="torch.float32",cuda_saved_loss_dtype="torch.float32",
                            cpu_loss_dtype="torch.float32",losses=losses,strict=strict,
                            delta_from_saved={k:x-z for k,x in losses.items()},status="unresolved"))
    rows.append(dict(event="identity",prior_hashes_matched=0,all_independently_pinned=False))
    rows.extend(results)
    rows.append(dict(event="summary",folds=10,images=60,changed_top1=0,failed=[],
                     hashes_unchanged=True,unresolved=sorted(e.KEYS)))
    return rows,folds


def test_pinned_cross_precision(tmp_path, monkeypatch):
    rows,folds = fixture(tmp_path,monkeypatch)
    evidence = pin(rows)
    with pytest.raises(ValueError,match="loss mismatch"):
        a.load_fold(tmp_path,a.VARIANTS[0],0,folds[0])
    report = ev.evaluate(tmp_path,repeats=2,evidence=evidence)
    assert report["candidate"] == a.VARIANTS[0]
    assert all(row["cross_precision"] for records in report["integrity"]["folds"].values() for row in records)
    assert report["integrity"]["transcript_sha256"] == evidence.approved_sha256
    with pytest.raises(ValueError,match="pin"):
        e.Evidence(evidence.raw+b" ",evidence.approved_sha256).validate()
    for key in ("exact_logits","metrics_match","summary_rounding_exact","autocast"):
        changed = json.loads(evidence.raw.splitlines()[14])
        changed[key] = False
        with pytest.raises(ValueError):
            pin(rows[:14]+[changed]+rows[15:]).validate()
    with pytest.raises(ValueError):
        pin(rows[:-1]).validate()
    with pytest.raises(ValueError):
        pin(rows[:15]+[rows[14]]+rows[16:]).validate()
    with pytest.raises(ValueError):
        pin(rows[:-1]+[dict(rows[-1], hashes_unchanged=False)]).validate()
    for key in ("cuda_amp_saved","cpu32_saved","cuda_replay"):
        changed = json.loads(evidence.raw.splitlines()[14])
        changed["losses"][key] += .01
        with pytest.raises(ValueError):
            pin(rows[:14]+[changed]+rows[15:]).validate()
    folder = tmp_path/a.VARIANTS[0]/"fold_0"
    for name in ("best_checkpoint.pt","last_checkpoint.pt","val_oof_logits.npz"):
        path = folder/name
        original = path.read_bytes()
        if name.endswith(".npz"):
            with np.load(path,allow_pickle=True) as file:
                arrays = dict(file)
            arrays["logits"][0,1] = .125
            np.savez_compressed(path,**arrays)
        else:
            path.write_bytes(original+b"changed")
        with pytest.raises(ValueError,match="hash"):
            a.load_fold(tmp_path,a.VARIANTS[0],0,folds[0],evidence=evidence)
        path.write_bytes(original)
    cfg = folder/"fold_config.json"
    data = json.loads(cfg.read_text())
    data["class_weights"][0] += 1
    cfg.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="hash"):
        a.load_fold(tmp_path,a.VARIANTS[0],0,folds[0],evidence=evidence)
    with pytest.raises(ValueError,match="Class"):
        a.load_fold(tmp_path,a.VARIANTS[0],0,folds[0])


def test_precision_ranking_disagreement():
    from ml.release_checks import review_candidate
    frozen,tuned = a.VARIANTS
    base = dict(macro_f1=.5,balanced_accuracy=.5,nll=1.0000003)
    report = dict(candidate=tuned,models={frozen:base,tuned:dict(base,nll=1.0000001),
                                           "majority":dict(macro_f1=.1)})
    with pytest.raises(ValueError,match="selection"):
        review_candidate(report)


def test_completion_and_verified_export(tmp_path, monkeypatch):
    from PIL import Image
    from ml import completion, release_checks, export

    root, dataset, output = [tmp_path / name for name in ("folds","images","output")]
    dataset.mkdir()
    rows, folds = fixture(root,monkeypatch)
    evidence = pin(rows)
    transcript = tmp_path/"t4.jsonl"
    transcript.write_bytes(evidence.raw)
    for _, val in folds:
        for r in val:
            r["source_location"] = "probe.png"
    Image.new("RGB",(97,63),(100,160,70)).save(dataset/"probe.png")
    for module in (a, release_checks, export):
        monkeypatch.setattr(module,"development",lambda: folds)
    monkeypatch.setattr(d,"verify_dataset_files",lambda path: None)
    # Keep the full export, inference and gradient path, using a small synthetic probe set.
    original = release_checks.verify_attribution
    monkeypatch.setattr(release_checks,"verify_attribution",lambda models,predictor,raw:
                        original(models,predictor,raw[:1]))
    args = (root,dataset,transcript,evidence.approved_sha256,output,"fixture-v1")
    evaluation = completion.run(*args)
    assert not (output/"fixture-v1-verified").exists()
    with pytest.raises(ValueError,match="approval"):
        completion.run(*args, approval="0"*64)
    release = completion.run(*args,approval=d.sha256_file(evaluation/"evaluation.json"))
    result = json.loads((release/"verification.json").read_text())
    assert result["parity"]["attribution"]["visible"] == 1
    assert result["calibration"] == "raw only"
    assert len(list((release/"bundle").glob("*.onnx"))) == 5
    assert result["metadata_sha256"] == d.sha256_file(release/"bundle/metadata.json")
    assert result["deployment"] == "inactive"
