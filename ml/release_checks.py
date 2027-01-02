"""Read-only release checks on trusted local snapshots. No training or export."""
import argparse
import base64
import io

import numpy as np
from PIL import Image, ImageOps
import json
from pathlib import Path

import torch

from ml import data_loading as data, runtime
from ml.artifacts import VARIANTS, development, load_fold, require
from ml.export import verify_member


def review_candidate(report):
    models = report["models"]
    full = max(VARIANTS, key=lambda v: (models[v]["macro_f1"], models[v]["balanced_accuracy"],
                                        -models[v]["nll"]))
    expected = max(VARIANTS, key=lambda v: (round(models[v]["macro_f1"], 6),
                                            round(models[v]["balanced_accuracy"], 6),
                                            -round(models[v]["nll"], 6)))
    require(report["candidate"] == full == expected, "Six-decimal selection differs from evaluator")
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


def verify_attribution(models, predictor, images):
    """Compare signed class maps to gradients and verify the runtime overlay geometry."""
    require(len(models) == len(predictor.models) == 5, "Expected five members")
    visible = 0
    for raw in images:
        x = runtime.preprocess(raw)
        target = int(runtime.predict_logits(predictor.models, x).argmax())
        maps, logits = [], []
        for model, session in zip(models, predictor.models):
            with torch.enable_grad():
                features = model.features(torch.from_numpy(x).requires_grad_())
                scores = model.classifier(model.avgpool(features).flatten(1))
                gradient, = torch.autograd.grad(scores[0, target], features)
                signed = (features * gradient.mean((2, 3), keepdim=True)).sum(1)[0].detach().numpy()
            actual = session.run(["cam"], {"image": x})[0][0,target]
            np.testing.assert_allclose(actual, signed, rtol=1e-4, atol=1e-6, equal_nan=False)
            maps.append(actual)
            logits.append(scores.detach().numpy()[0])
        mean = np.mean(logits, axis=0, dtype=float)
        require(int(mean.argmax()) == target, "Attribution class differs from PyTorch")
        result = predictor.predict(raw)
        np.testing.assert_allclose(list(result["raw"].values()), list(runtime.probabilities(mean).values()),
                                   rtol=1e-4, atol=1e-5, equal_nan=False)
        require(result["calibrated"] is None, "Unexpected calibration")
        signed = np.mean(maps, axis=0, dtype=float)
        with Image.open(io.BytesIO(raw)) as im:
            width, height = ImageOps.exif_transpose(im).size
        scale = 224 / max(width, height)
        w, h = max(1, round(width*scale)), max(1, round(height*scale))
        left, top = (224-w)//2, (224-h)//2
        cropped = Image.fromarray(np.maximum(signed,0).astype("float32")).resize(
            (224,224), Image.Resampling.BILINEAR).crop((left,top,left+w,top+h))
        expected = np.asarray(cropped)
        if expected.max() <= 0:
            require(result["heatmap"] is None, "Unexpected empty attribution")
            continue
        with Image.open(io.BytesIO(base64.b64decode(result["heatmap"], validate=True))) as layer:
            require(layer.mode=="RGBA" and layer.size==(w,h), "Misaligned attribution")
            np.testing.assert_array_equal(np.asarray(layer.getchannel("A")),
                                          np.rint(255*expected/expected.max()).astype("uint8"))
        visible += 1
    require(visible > 0, "No positive attribution on development probes")
    return dict(visible=visible, omitted=len(images)-visible, signed_gradient_checks=5*len(images))


def parity(root, report, bundle, digest, dataset, *, evidence=None, dataset_verified=False):
    predictor = runtime.Predictor(bundle, digest)
    metadata = json.loads((bundle / "metadata.json").read_bytes())
    review = json.loads(report.read_bytes())
    variant = review_candidate(review)
    if evidence is not None or "integrity" in review:
        require(evidence is not None and metadata["evidence_sha256"] == evidence.approved_sha256
                == review["integrity"]["transcript_sha256"], "Evidence binding mismatch")
    require(variant in VARIANTS and metadata["variant"] == variant
            and metadata["report_sha256"] == data.sha256_file(report)
            and predictor.temperature is None, "Wrong evaluation or calibration policy")
    folds = development()
    if not dataset_verified:
        data.verify_dataset_files(dataset)
    probes, images = [], []
    with data.ZipImageReader(dataset) as reader:
        for _, val in folds:
            for label in range(6):
                row = next(r for r in val if r["label"] == label)
                image = reader.read_rgb_pil(row["source_location"])
                stream = io.BytesIO()
                image.save(stream, format="PNG")
                images.append(stream.getvalue())
                array = data.normalize_rgb_to_chw_float32(data.letterbox_resize_pil(image))
                probes.append(torch.from_numpy(array[None]))
    models, errors = [], []
    for i, split in enumerate(folds):
        model, _, hashes = load_fold(root, variant, i, split, evidence=evidence)
        models.append(model)
        require(hashes == review["artifacts"][variant][i] == metadata["members"][i]["source"],
                "Source changed")
        error = verify_member(model, predictor.models[i], probes)
        errors.append(error)
        print(f"fold {i} probes={len(probes)} maximum absolute logit error={error:.9g}")
    return dict(probes=len(probes), max_logit_errors=errors,
                attribution=verify_attribution(models, predictor, images))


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
