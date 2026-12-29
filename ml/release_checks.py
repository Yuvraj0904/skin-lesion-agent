"""Read-only release checks on trusted local snapshots. No training or export."""
import argparse
import json
from pathlib import Path

import torch

from ml import data_loading as data, runtime
from ml.artifacts import VARIANTS, development, load_fold, require
from ml.export import verify_member


def review_candidate(report):
    models = report["models"]
    expected = max(VARIANTS, key=lambda v: (models[v]["macro_f1"],
                                            models[v]["balanced_accuracy"],
                                            -round(models[v]["nll"], 6)))
    require(report["candidate"] == expected, "Six-decimal selection differs from evaluator")
    require(models[expected]["macro_f1"] > models["majority"]["macro_f1"],
            "Candidate did not beat majority")
    return expected


def audit(root):
    failures = []
    folds = development()
    for variant in VARIANTS:
        for index, split in enumerate(folds):
            name = f"{variant}/fold_{index}"

            def observe(loss, summary, checkpoint):
                print(f"{name} OOF={loss:.10g} summary={summary:.10g} checkpoint={checkpoint:.10g} "
                      f"deltas={loss-summary:+.8g},{loss-checkpoint:+.8g}")

            try:
                load_fold(root, variant, index, split, loss_observer=observe)
            except Exception as exc:
                failures.append(name)
                print(f"{name} FAILED {type(exc).__name__}: {exc}")
    require(not failures, f"Failed folds: {', '.join(failures)}")
    print("Ten fold checks passed")


def parity(root, report, bundle, digest, dataset):
    predictor = runtime.Predictor(bundle, digest)
    metadata = json.loads((bundle / "metadata.json").read_bytes())
    review = json.loads(report.read_bytes())
    variant = review_candidate(review)
    require(variant in VARIANTS and metadata["variant"] == variant
            and metadata["report_sha256"] == data.sha256_file(report)
            and predictor.temperature is None, "Wrong evaluation or calibration policy")
    folds = development()
    data.verify_dataset_files(dataset)
    probes = []
    with data.ZipImageReader(dataset) as reader:
        for _, val in folds:
            for label in range(6):
                row = next(r for r in val if r["label"] == label)
                image = reader.read_rgb_pil(row["source_location"])
                array = data.normalize_rgb_to_chw_float32(data.letterbox_resize_pil(image))
                probes.append(torch.from_numpy(array[None]))
    for i, split in enumerate(folds):
        model, _, hashes = load_fold(root, variant, i, split)
        require(hashes == review["artifacts"][variant][i] == metadata["members"][i]["source"],
                "Source changed")
        error = verify_member(model, predictor.models[i], probes)
        print(f"fold {i} probes={len(probes)} maximum absolute logit error={error:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit").add_argument("root", type=Path)
    commands.add_parser("review").add_argument("report", type=Path)
    check = commands.add_parser("parity")
    for arg in ("root", "report", "bundle"):
        check.add_argument(arg, type=Path)
    check.add_argument("digest")
    check.add_argument("dataset", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "review":
        print(review_candidate(json.loads(args["report"].read_bytes())))
    elif command == "audit":
        audit(**args)
    else:
        parity(**args)
