"""Export reviewed M4 candidates only. Each ONNX graph returns one fold's logits."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from ml import runtime
from ml.artifacts import VARIANTS, development, load_fold, require
from ml.data_loading import sha256_file


def grad_cam(model, x, target):
    """Model attribution on the letterboxed input, without clinical localization validity."""
    require(x.shape == (1, 3, 224, 224) and 0 <= target < 6, "Invalid Grad-CAM input")
    model.eval()
    with torch.enable_grad():
        features = model.features(x.detach().requires_grad_())
        logits = model.classifier(model.avgpool(features).flatten(1))
        gradient, = torch.autograd.grad(logits[0, target], features)
        cam = (features * gradient.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        cam = torch.nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)
        require(torch.isfinite(cam).all(), "Non-finite attribution")
        return (cam / cam.max().clamp_min(1e-30))[0, 0].detach().cpu().numpy()


class AttributionGraph(torch.nn.Module):
    """For GAP + linear heads the spatial gradient is W / (H*W)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        x = self.model.features(image)
        logits = self.model.classifier(self.model.avgpool(x).flatten(1))
        weights = self.model.classifier[1].weight[:, :, None, None]
        maps = torch.nn.functional.conv2d(x, weights) / (x.shape[2] * x.shape[3])
        return logits, maps


def export_member(model, path, probes):
    model.cpu().eval()
    graph = AttributionGraph(model).eval()
    torch.onnx.export(graph, (probes[0],), str(path), input_names=["image"], output_names=["logits", "cam"],
                      opset_version=18, dynamo=True, external_data=False)
    ort = runtime.session(path.read_bytes())
    return verify_member(model, ort, probes)


def verify_member(model, ort, probes):
    """Apply identical export checks to an existing session and additional inputs."""
    graph = AttributionGraph(model.cpu().eval()).eval()
    errors = []
    with torch.inference_mode():
        for x in probes:
            expected = model(x).numpy()[0]
            actual = runtime.predict_logits([ort], x.numpy())
            maps = ort.run(["cam"], {"image": x.numpy()})[0]
            np.testing.assert_allclose(maps, graph(x)[1].numpy(), rtol=1e-4, atol=1e-6, equal_nan=False)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=False)
            errors.append(float(np.abs(actual - expected).max()))
    return max(errors)


def export(root, report, out, version, *, evidence=None, approved_report_sha256=None):
    require(re.fullmatch(r"[A-Za-z0-9._-]{1,64}", version), "Invalid version")
    review = json.loads(report.read_text(encoding="utf8"))
    from ml.release_checks import review_candidate
    variant = review_candidate(review)
    if "integrity" in review or evidence is not None:
        require(evidence is not None and review["integrity"]["transcript_sha256"] == evidence.approved_sha256,
                "Original evidence required")
        require(approved_report_sha256 == sha256_file(report), "Explicit evaluation approval required")
        evidence.validate()
    require(variant in VARIANTS, "Invalid candidate")
    require(review["models"][variant]["macro_f1"] > review["models"]["majority"]["macro_f1"],
            "Candidate did not outperform majority on macro-F1")
    folds = development()
    probes = [torch.zeros(1, 3, 224, 224),
              torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(42))]
    out.mkdir(parents=True, exist_ok=False)
    members = []
    for i, split in enumerate(folds):
        model, _, source = load_fold(root, variant, i, split, evidence=evidence)
        require(source == review["artifacts"][variant][i], "Artifacts changed since evaluation")
        path = out / f"fold_{i}.onnx"
        error = export_member(model, path, probes)
        members.append(dict(fold=i, source=source, sha256=sha256_file(path), max_abs_error=error))
    meta = dict(**runtime.CONTRACT, members=members, version=version, variant=variant,
                report_sha256=sha256_file(report), temperature=None, torch_version=str(torch.__version__))
    if evidence is not None:
        meta["evidence_sha256"] = evidence.approved_sha256
    path = out / "metadata.json"
    path.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")
    return sha256_file(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "report", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("version")
    print(export(**vars(parser.parse_args())))
