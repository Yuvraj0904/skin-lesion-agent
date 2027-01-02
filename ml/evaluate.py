"""Development-only M4 evaluation. No dataset argument or image access."""
import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from ml import data_loading as data
from ml.artifacts import VARIANTS, development, load_fold, require

NAMES = data.EXPECTED_CLASSES
FIELDS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "nll", "brier", "ece")
WARNING = ("Development only. Few independent MEL patients limit precision. Epoch and model selection "
           "reuse validation data. Temperature fitting and assessment reuse OOF predictions and can "
           "look optimistic. These are single held-out fold predictions, not ensemble estimates.")


def temperature(z, y):
    rows = np.arange(len(y))

    def loss(t):
        return -log_softmax(z.astype(float) / t, axis=1)[rows, y].mean()

    fit = minimize_scalar(loss, bounds=(0.05, 20), method="bounded")
    require(fit.success and np.isfinite(fit.fun), "Temperature fitting failed")
    return float(fit.x) if fit.fun < loss(1) else 1.0


def scores(y, logp, detailed=False):
    p = np.exp(logp)
    pred = p.argmax(1)
    result = data.compute_classification_metrics(y, pred)
    cm = np.array(result["confusion_matrix"])
    support = cm.sum(1)
    f1 = 2 * cm.diagonal() / np.maximum(1, support + cm.sum(0))
    confidence = p.max(1)
    bins = np.minimum(14, (confidence * 15).astype(int))
    gaps = np.bincount(bins, confidence - (pred == y))
    result.update(weighted_f1=float(f1 @ support / len(y)),
                  nll=float(-logp[np.arange(len(y)), y].mean()),
                  brier=float(np.square(p - np.eye(6)[y]).sum(1).mean()),
                  ece=float(np.abs(gaps).sum() / len(y)))
    if detailed:
        for i, name in enumerate(NAMES):
            row = result["per_class"][name]
            row.update(roc_auc=None, pr_auc=None)
            if 0 < support[i] < len(y):
                precision, recall, _ = precision_recall_curve(y == i, p[:, i])
                row.update(roc_auc=float(roc_auc_score(y == i, p[:, i])),
                           pr_auc=float(auc(recall, precision)))
    return result


def bootstrap(y, logp, patients, repeats, seed=42):
    """Sample whole patients with replacement, retaining every image and multiplicity."""
    rng = np.random.default_rng(seed)
    _, groups = np.unique(patients, return_inverse=True)
    clusters = [np.flatnonzero(groups == i) for i in range(groups.max() + 1)]
    values = {k: [] for k in (*FIELDS, "MEL_recall")}
    for _ in range(repeats):
        idx = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        s = scores(y[idx], logp[idx])
        for key in FIELDS:
            values[key].append(s[key])
        mel = s["per_class"]["MEL"]
        if mel["support"]:
            values["MEL_recall"].append(mel["recall"])
    return {k: {"valid": len(v), "bounds": np.percentile(v, [2.5, 97.5]).tolist() if v else None}
            for k, v in values.items()}


def evaluate(root, repeats=2000, *, evidence=None):
    require(repeats > 0, "Positive bootstrap count required")
    if evidence is not None:
        evidence.validate()
    folds = development()
    records = [r for _, val in folds for r in val]
    y = np.array([r["label"] for r in records])
    patients = np.array([r["patient_id"] for r in records])
    models = {}
    report = dict(models=models, patients=len(set(patients)), images=len(y), classes=NAMES,
                  versions={k: version(k) for k in ("torch", "torchvision", "numpy", "scipy", "scikit-learn")},
                  fold_sizes=[len(val) for _, val in folds],
                  bootstrap_repeats=repeats, seed=42, limitations=WARNING,
                  manifests=data.EXPECTED_MANIFEST_SHA256, artifacts={})

    if evidence is not None:
        from ml.evidence import SCHEMA
        report["integrity"] = dict(schema=SCHEMA, transcript_sha256=evidence.approved_sha256,
                                   folds={}, historical_runtime_verified=False,
                                   comparison_loss="unweighted pooled OOF NLL")

    def assess(name, logp):
        result = scores(y, logp, detailed=True)
        for i, label in enumerate(NAMES):
            result["per_class"][label]["patients"] = len(set(patients[y == i]))
        result["patient_ci95"] = bootstrap(y, logp, patients, repeats)
        models[name] = result

    baseline = []
    for train, val in folds:
        majority = data.evaluate_majority_baseline(train, val)["majority_class_index"]
        p = np.full((len(val), 6), 1e-15)
        p[:, majority] = 1 - 5e-15
        baseline.append(np.log(p))
    assess("majority", np.concatenate(baseline))
    for variant in VARIANTS:
        blocks, hashes, audit = [], [], []
        for i, split in enumerate(folds):
            _, logits, digest = load_fold(root, variant, i, split, evidence=evidence, audit=audit)
            blocks.append(logits)
            hashes.append(digest)
        report["artifacts"][variant] = hashes
        if evidence is not None:
            report["integrity"]["folds"][variant] = audit
        z = np.concatenate(blocks).astype(float)
        assess(variant, log_softmax(z, axis=1))
        t = temperature(z, y)
        assess(variant + "_scaled", log_softmax(z / t, axis=1))
        models[variant + "_scaled"]["temperature"] = t
    report["candidate"] = max(VARIANTS, key=lambda v: (models[v]["macro_f1"],
                              models[v]["balanced_accuracy"], -models[v]["nll"]))
    if evidence is not None:
        from ml.release_checks import review_candidate
        review_candidate(report)
    return report


def matrix_svg(name, cm):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="480" height="345" '
             'font-family="sans-serif" text-anchor="middle">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="240" y="24">{name} · rows true / columns predicted</text>']
    for i, label in enumerate(NAMES):
        parts.append(f'<text x="{105+66*i}" y="56">{label}</text>')
        parts.append(f'<text x="36" y="{93+44*i}">{label}</text>')
        for j, count in enumerate(cm[i]):
            x, y = 73+66*j, 66+44*i
            frac = count / max(1, sum(cm[i]))
            parts.append(f'<rect x="{x}" y="{y}" width="64" height="42" fill="#007d84" '
                         f'fill-opacity="{0.05 + 0.95*frac}"/>')
            color = "white" if frac > .65 else "#142337"
            parts.append(f'<text x="{x+32}" y="{y+27}" fill="{color}">{count}</text>')
    return "".join(parts) + "</svg>"


def write_report(report, out):
    payload = json.dumps(report, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / "evaluation.json").write_text(payload, encoding="utf8")
    lines = ["# Development OOF comparison", "", WARNING, "",
             f"Candidate for review · {report['candidate']}", "",
             "| Model | " + " | ".join(FIELDS) + " |", "|---|" + "---:|" * len(FIELDS)]
    with (out / "classes.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "class", "precision", "recall", "f1", "support", "roc_auc", "pr_auc", "patients"])
        for name, s in report["models"].items():
            lines.append(f"| {name} | " + " | ".join(f"{s[k]:.4f}" for k in FIELDS) + " |")
            for label, row in s["per_class"].items():
                writer.writerow([name, label, *row.values()])
            (out / f"{name}.svg").write_text(matrix_svg(name, s["confusion_matrix"]), encoding="utf8")
    if "integrity" in report:
        lines.extend(["", "## Loss provenance", "",
                      "Historical CUDA losses and reconstructed weighted OOF losses are separate.",
                      "Ranking uses unweighted pooled OOF NLL. See evaluation.json for all fold evidence.",
                      "The T4 replay reproduced the saved outputs. Historical runtime identity is unknown.",
                      "Class imbalance, limited phototype coverage and single-region recruitment constrain inference.",
                      "No clinical interpretation or calibration transfer is established.", ""])
    lines.extend(["", "Majority uses a hard vote with a 1e-15 probability floor. "
                  "See evaluation.json for patient bootstrap intervals and classes.csv for class support.", ""])
    for name in report["models"]:
        lines.append(f"![{name}]({name}.svg)")
    (out / "README.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_report(evaluate(args.root), args.out)
