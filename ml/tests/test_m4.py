import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from scipy.special import log_softmax

from ml import artifacts as a, data_loading as data, evaluate as ev
from ml.train_efficientnet import TrainingConfig


def test_population_and_integrity(tmp_path):
    if not any((a.REPORTS / name).exists() for name in data.EXPECTED_MANIFEST_SHA256):
        pytest.skip("Private M2 manifests absent")
    folds = a.development()
    assert [len(v) for _, v in folds] == [387, 386, 384, 388, 384]
    for filename in data.EXPECTED_MANIFEST_SHA256:
        (tmp_path / filename).write_bytes((a.REPORTS / filename).read_bytes())
    with (tmp_path / "patient_assignments.csv").open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        a.development(tmp_path)


def test_synthetic_patient_leakage(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_text("img_id,source_location,patient_id,diagnostic,outer_split,dev_fold\n"
                    "a,x,p,MEL,dev,0\nb,y,p,ACK,dev,1\n")
    with pytest.raises(ValueError, match="leakage"):
        data.load_dev_fold_records(path, val_fold=0)


def records(fold):
    return [dict(img_id=f"i{fold}-{i}", patient_id=f"p{fold}-{i//2}", label=i)
            for i in range(6)]


def arrays(val):
    return dict(img_ids=np.array([r["img_id"] for r in val], object),
                patient_ids=np.array([r["patient_id"] for r in val], object),
                y_true=np.arange(6, dtype=np.int64), logits=np.eye(6, dtype=np.float32))


@pytest.mark.parametrize("key", ["img_ids", "patient_ids", "y_true", "missing", "logits", "corrupt"])
def test_invalid_oof(tmp_path, key):
    val = records(0)
    content = arrays(val)
    path = tmp_path / "oof.npz"
    if key == "missing":
        content["img_ids"] = content["img_ids"][:-1]
    elif key == "logits":
        content[key][0, 1] = np.inf
    elif key != "corrupt":
        content[key][0] = content[key][-1]
    np.savez_compressed(path, **content)
    if key == "corrupt":
        path.write_bytes(b"broken")
    with pytest.raises((ValueError, a.zipfile.BadZipFile)):
        a.read_oof(path, val)


def test_metrics_and_calibration():
    y = np.arange(6)
    uniform = np.full((6, 6), -np.log(6))
    s = ev.scores(y, uniform, True)
    for k in ("accuracy", "balanced_accuracy"):
        assert s[k] == pytest.approx(1/6, abs=1e-6)
    assert s["weighted_f1"] == pytest.approx(2/42)
    assert s["nll"] == pytest.approx(np.log(6))
    assert s["brier"] == pytest.approx(5/6)
    assert s["ece"] == pytest.approx(0)
    assert s["per_class"]["MEL"]["roc_auc"] == .5
    assert ev.scores(y[:1], uniform[:1], True)["per_class"]["MEL"]["pr_auc"] is None
    z = np.eye(6) * 9
    z[0] = z[1]
    t = ev.temperature(z, y)
    assert t > 1
    assert ev.scores(y, log_softmax(z/t, axis=1))["nll"] < ev.scores(y, log_softmax(z, axis=1))["nll"]
    ci = ev.bootstrap(y, uniform, np.zeros(6), 10)
    assert ci["accuracy"]["bounds"] == [s["accuracy"]] * 2


def test_m3_loss_with_partial_batch():
    z = np.random.default_rng(17).normal(size=(37, 6)).astype(np.float32)
    labels = np.arange(37) % 6
    weights = [1., 2., 3., 4., 5., 6.]
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights))
    expected = sum(len(batch) * criterion(torch.from_numpy(z[batch]), torch.from_numpy(labels[batch]).long()).item()
                   for batch in (np.arange(32), np.arange(32, 37))) / 37
    assert a.validation_loss(z, labels, weights, 32) == pytest.approx(expected)


def synthetic_cv(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    folds = [([r for j in range(5) if j != i for r in records(j)], records(i)) for i in range(5)]
    monkeypatch.setattr(ev, "development", lambda: folds)
    state = a.build_efficientnet_b0(pretrained=False).state_dict()
    manifest = data.EXPECTED_MANIFEST_SHA256["split_manifest.csv"]
    for variant in a.VARIANTS:
        cfg = TrainingConfig(model_variant=variant, stage2_epochs=0 if variant == a.VARIANTS[0] else 24)
        for i, (train, val) in enumerate(folds):
            folder = tmp_path / variant / f"fold_{i}"
            folder.mkdir(parents=True)
            weights = data.compute_class_weights(train)
            common = dict(fold=i, manifest_sha256=manifest, augmentation_version=a.AUGMENTATION_VERSION,
                          config_fingerprint=cfg.fingerprint(fold=i, manifest_sha256=manifest, class_weights=weights))
            names = list(data.EXPECTED_CLASSES)
            metrics = data.compute_classification_metrics(list(range(6)), list(range(6)))
            config = dict(**common, config=asdict(cfg), class_names=names, class_weights=weights)
            loss = float(np.log(1 + 5 / np.e))
            summary = dict(**common, best_epoch=0, best_val_loss=round(loss, 6), best_val_metrics=metrics,
                           class_weights=weights, epochs_completed=cfg.total_epochs(), model_variant=variant,
                           stopped_early=False)
            checkpoint = dict(**common, epoch=0, stage=1, model_state_dict=state, val_loss=loss,
                              val_metrics=metrics, class_names=names)
            (folder / "fold_config.json").write_text(json.dumps(config))
            (folder / "fold_metrics.json").write_text(json.dumps(summary))
            torch.save(checkpoint, folder / "best_checkpoint.pt")
            np.savez_compressed(folder / "val_oof_logits.npz", **arrays(val))
    return folds, variant, i, folder, val, checkpoint, names


def test_full_synthetic_evaluation(tmp_path, monkeypatch):
    folds, variant, i, folder, val, checkpoint, names = synthetic_cv(tmp_path, monkeypatch)
    report = ev.evaluate(tmp_path, repeats=4)
    assert report["candidate"] == a.VARIANTS[0]
    assert report["models"][a.VARIANTS[1]]["per_class"]["MEL"]["pr_auc"] == 1
    ev.write_report(report, tmp_path / "out")
    assert len(list((tmp_path / "out").glob("*.svg"))) == 5
    assert json.loads((tmp_path / "out/evaluation.json").read_text())["images"] == 30
    changed = arrays(val)
    changed["logits"] *= 2
    np.savez_compressed(folder / "val_oof_logits.npz", **changed)
    with pytest.raises(ValueError, match="loss mismatch"):
        a.load_fold(tmp_path, variant, i, folds[i])
    from ml import release_checks
    assert release_checks.review_candidate(report) == a.VARIANTS[0]
    with pytest.raises(ValueError, match="selection"):
        release_checks.review_candidate(dict(report, candidate=a.VARIANTS[1]))
    monkeypatch.setattr(release_checks, "development", lambda: folds)
    with pytest.raises(ValueError, match="Failed folds"):
        release_checks.audit(tmp_path)
    np.savez_compressed(folder / "val_oof_logits.npz", **arrays(val))
    release_checks.audit(tmp_path)
    for key, bad in [("class_names", names[::-1]), ("fold", 1), ("manifest_sha256", ""),
                     ("config_fingerprint", "other"), ("epoch", 1)]:
        torch.save({**checkpoint, key: bad}, folder / "best_checkpoint.pt")
        with pytest.raises(ValueError):
            a.load_fold(tmp_path, variant, i, folds[i])
    (folder / "fold_metrics.json").unlink()
    with pytest.raises(FileNotFoundError):
        a.load_fold(tmp_path, variant, i, folds[i])
