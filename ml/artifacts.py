"""Read completed M3 folds without loading optimizer/RNG pickles or image files."""
import io
import json
import math
import pickle
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ml import data_loading as data
from ml.evidence import Evidence, VARIANTS, close
from ml.train_efficientnet import AUGMENTATION_VERSION, TrainingConfig, build_efficientnet_b0

REPORTS = Path(__file__).parent / "reports"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def development(reports=REPORTS):
    data.verify_m2_manifests(reports)
    folds = [data.load_dev_fold_records(reports / "split_manifest.csv", val_fold=i)
             for i in range(5)]
    dev = [r for _, val in folds for r in val]
    require(len(dev) == len({r["img_id"] for r in dev}) == 1929 and
            len({r["patient_id"] for r in dev}) == 1165, "Unexpected dev population")
    return folds


class _Identifiers(pickle.Unpickler):
    """M3 stores object arrays. Limit deserialization to NumPy's ndarray protocol."""
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            return super().find_class(module, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise ValueError("Unexpected global in ID array")


def read_ids(raw, count):
    stream = io.BytesIO(raw)
    require(np.lib.format.read_magic(stream) == (1, 0), "Invalid ID format")
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    require(shape == (count,) and dtype == object, "Invalid ID header")
    ids = _Identifiers(stream).load()
    require(type(ids) is np.ndarray and ids.dtype == object and ids.shape == shape
            and all(type(i) is str for i in ids) and not stream.read(), "Invalid IDs")
    return ids.tolist()


def read_oof(path, val):
    n = len(val)
    with zipfile.ZipFile(path) as archive:
        require(sorted(archive.namelist()) == ["img_ids.npy", "logits.npy", "patient_ids.npy", "y_true.npy"]
                and all(i.file_size < 2**20 for i in archive.infolist()), "Invalid OOF archive")
        for key in ("img_id", "patient_id"):
            ids = read_ids(archive.read(key + "s.npy"), n)
            require(ids == [r[key] for r in val], f"OOF {key} mismatch")
        logits, labels = [np.load(io.BytesIO(archive.read(k + ".npy")), allow_pickle=False)
                          for k in ("logits", "y_true")]
    require(labels.dtype == np.int64 and np.array_equal(labels, [r["label"] for r in val]),
            "OOF label mismatch")
    require(logits.dtype == np.float32 and logits.shape == (n, 6) and np.isfinite(logits).all(),
            "Invalid OOF logits")
    return logits


def load_model(checkpoint, dropout):
    model = build_efficientnet_b0(pretrained=False, dropout=dropout)
    state = checkpoint["model_state_dict"]
    expected = model.state_dict()
    require(state.keys() == expected.keys(), "Wrong architecture")
    for key, ref in expected.items():
        t = state[key]
        require(type(t) is torch.Tensor and t.shape == ref.shape and t.dtype == ref.dtype
                and torch.isfinite(t).all() and (not key.endswith("running_var") or (t >= 0).all()),
                f"Invalid tensor {key}")
    model.load_state_dict(state, strict=True)
    return model.eval()


def validation_loss(logits, labels, weights, batch_size):
    """Match M3's sample-count average of batch-wise weighted CE means."""
    z = logits.astype(float)
    z -= z.max(axis=1, keepdims=True)
    nll = np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(labels)), labels]
    w = np.asarray(weights)[labels]
    total = 0.0
    for offset in range(0, len(labels), batch_size):
        batch = slice(offset, offset + batch_size)
        total += len(w[batch]) * np.average(nll[batch], weights=w[batch])
    return total / len(labels)


def load_fold(root, variant, index, split, *, loss_observer=None, evidence: Evidence | None = None, audit=None):
    train, val = split
    folder = Path(root) / variant / f"fold_{index}"
    if evidence is not None:
        require(type(evidence) is Evidence, "Expected pinned T4 evidence")
        pinned = evidence.verify_files(folder, variant, index)
    config, metrics = [json.loads((folder / f"fold_{k}.json").read_text(encoding="utf8"))
                       for k in ("config", "metrics")]
    cfg = TrainingConfig(model_variant=variant, stage2_epochs=0 if variant == VARIANTS[0] else 24)
    require(variant in VARIANTS and config["config"] == asdict(cfg), "Unexpected full CV config")
    weights = data.compute_class_weights(train)
    manifest = data.EXPECTED_MANIFEST_SHA256["split_manifest.csv"]
    fingerprint = cfg.fingerprint(fold=index, manifest_sha256=manifest, class_weights=weights)
    path = folder / "best_checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    for item in (config, metrics, checkpoint):
        require(item["fold"] == index and item["config_fingerprint"] == fingerprint and
                item["manifest_sha256"] == manifest and item["augmentation_version"] == AUGMENTATION_VERSION,
                f"Provenance mismatch in {folder}")
    require(config["class_names"] == checkpoint["class_names"] == list(data.EXPECTED_CLASSES)
            and config["class_weights"] == metrics["class_weights"] == weights
            and metrics["model_variant"] == variant, "Class or variant mismatch")
    epoch, count = metrics["best_epoch"], metrics["epochs_completed"]
    require(type(epoch) is int and type(count) is int and 0 <= epoch < count <= cfg.total_epochs()
            and checkpoint["epoch"] == epoch and checkpoint["stage"] == 1 + (epoch >= cfg.stage1_epochs)
            and (count == cfg.total_epochs() and metrics["stopped_early"] is False or
                 metrics["stopped_early"] is True and variant == VARIANTS[1]
                 and count == max(cfg.stage1_epochs, epoch + 1) + cfg.early_stopping_patience)
            and all(math.isfinite(x) and x >= 0 for x in (metrics["best_val_loss"], checkpoint["val_loss"])),
            "Invalid completion or best epoch")
    oof = folder / "val_oof_logits.npz"
    logits = read_oof(oof, val)
    labels = [r["label"] for r in val]
    loss = validation_loss(logits, labels, weights, cfg.batch_size)
    if loss_observer is not None:
        loss_observer(loss, metrics["best_val_loss"], checkpoint["val_loss"])
    historical = (checkpoint["val_loss"], metrics["best_val_loss"])
    if evidence is None:
        require(all(close(loss, value) for value in historical), "OOF loss mismatch")
    else:
        require(np.array_equal(logits, logits.astype(np.float16)), "Logits precision mismatch")
        x, y = torch.from_numpy(logits), torch.tensor(labels, dtype=torch.long)
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        cpu = sum(criterion(b, t).item() * len(t)
                  for b, t in zip(x.split(cfg.batch_size), y.split(cfg.batch_size))) / len(y)
        record = evidence.bind(pinned, variant, index, fingerprint, *historical, loss, cpu)
    actual = data.compute_classification_metrics(labels, logits.argmax(1))
    require(actual == metrics["best_val_metrics"] == checkpoint["val_metrics"], "OOF metrics mismatch")
    hashes = {p.name: data.sha256_file(p) for p in (path, oof, folder / "fold_metrics.json",
                                                    folder / "fold_config.json")}
    if evidence is not None:
        require(all(record["hashes"][k] == v for k,v in hashes.items()), "Artifact changed during load")
        if audit is not None:
            audit.append(record)
    return load_model(checkpoint, cfg.dropout), logits, hashes
