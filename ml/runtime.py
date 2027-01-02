"""CPU-only runtime contract shared by the exporter and optional FastAPI adapter."""
import base64
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ml import data_loading as data

CONTRACT = dict(schema=1, architecture="efficientnet_b0", aggregation="mean_logits",
                classes=list(data.EXPECTED_CLASSES), preprocessing="m3-exif-rgb-letterbox-imagenet-v1",
                size=data.DEFAULT_INPUT_SIZE, fill=list(data.LETTERBOX_FILL_RGB),
                mean=list(data.IMAGENET_MEAN), std=list(data.IMAGENET_STD),
                manifests=data.EXPECTED_MANIFEST_SHA256)


def preprocess(raw):
    with Image.open(io.BytesIO(raw)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return data.normalize_rgb_to_chw_float32(data.letterbox_resize_pil(rgb))[None]


def session(blob):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])


def predict_logits(models, x):
    results = [model.run(["logits"], {"image": x})[0] for model in models]
    if any(z.dtype != np.float32 or z.shape != (1, 6) or not np.isfinite(z).all() for z in results):
        raise ValueError("Invalid output")
    return np.mean(results, axis=0, dtype=float)[0]


def overlay(raw, signed):
    """ReLU after averaging signed fold contributions, then undo M3 padding."""
    with Image.open(io.BytesIO(raw)) as image:
        width, height = ImageOps.exif_transpose(image).size
    scale = 224 / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (224 - w) // 2, (224 - h) // 2
    heat = Image.fromarray(np.maximum(signed, 0).astype("float32")).resize(
        (224, 224), Image.Resampling.BILINEAR).crop((x, y, x+w, y+h))
    values = np.asarray(heat)
    if values.max() <= 0:
        return None
    mask = Image.fromarray(np.rint(255 * values / values.max()).astype("uint8"))
    layer = Image.new("RGBA", mask.size, (255, 74, 10))
    layer.putalpha(mask)
    out = io.BytesIO()
    layer.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")


def probabilities(z):
    p = np.exp(z - z.max())
    return dict(zip(data.EXPECTED_CLASSES, (p / p.sum()).tolist()))


class Predictor:
    def __init__(self, directory, approved_sha256):
        directory = Path(directory)
        raw = (directory / "metadata.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != approved_sha256:
            raise ValueError("Unapproved metadata")
        meta = json.loads(raw)
        if any(meta[k] != v for k, v in CONTRACT.items()) or len(meta["members"]) != 5:
            raise ValueError("Wrong inference contract")
        self.version = meta["version"]
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", self.version):
            raise ValueError("Invalid version")
        self.temperature = meta["temperature"]
        if self.temperature is not None and (type(self.temperature) not in (float, int)
                                             or not 0.05 <= self.temperature <= 20):
            raise ValueError("Invalid temperature")
        self.digest = approved_sha256
        self.models = []
        for i, member in enumerate(meta["members"]):
            blob = (directory / f"fold_{i}.onnx").read_bytes()
            if member["fold"] != i or hashlib.sha256(blob).hexdigest() != member["sha256"]:
                raise ValueError("Wrong model checksum")
            model = session(blob)
            if ([(v.name, v.shape, v.type) for v in model.get_inputs()] !=
                    [("image", [1, 3, 224, 224], "tensor(float)")] or
                    [(v.name, v.shape, v.type) for v in model.get_outputs()] not in (
                        [("logits", [1, 6], "tensor(float)")],
                        [("logits", [1, 6], "tensor(float)"), ("cam", [1, 6, 7, 7], "tensor(float)")])):
                raise ValueError("Wrong model signature")
            self.models.append(model)

    def predict(self, raw):
        x = preprocess(raw)
        maps = []
        logits = []
        for model in self.models:
            result = model.run(None, {"image": x})
            if not all(np.isfinite(t).all() for t in result):
                raise ValueError("Non-finite model output")
            logits.append(result[0][0])
            if len(result) == 2:
                maps.append(result[1][0])
        z = np.mean(logits, axis=0, dtype=float)
        # A tied maximum has no unique target for a class-specific explanation.
        target = int(z.argmax())
        layer = None
        if len(maps) == 5 and np.count_nonzero(z == z[target]) == 1:
            layer = overlay(raw, np.mean(maps, axis=0, dtype=float)[target])
        return dict(version=self.version, raw=probabilities(z), heatmap=layer,
                    calibrated=probabilities(z / self.temperature) if self.temperature else None)
