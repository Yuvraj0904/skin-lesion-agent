import io
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from ml import data_loading as data, runtime
from ml.artifacts import load_model
from ml.export import export_member, grad_cam, AttributionGraph
from ml.train_efficientnet import build_efficientnet_b0, PadUfesDevDataset


def test_preprocessing(tmp_path):
    im = Image.new("RGB", (101, 55), "red")
    im.putpixel((20, 40), (128, 34, 56))
    exif = im.getexif()
    exif[274] = 6
    path = tmp_path / "exif.jpg"
    im.save(path, exif=exif)
    with data.ZipImageReader(tmp_path) as reader:
        dataset = PadUfesDevDataset([dict(source_location=path.name, img_id="i", patient_id="p", label=1)],
                                    reader, input_size=224, is_train=False, augment_transform=None)
        expected = dataset[0][0].numpy()
    np.testing.assert_array_equal(runtime.preprocess(path.read_bytes())[0], expected)
    assert expected[0, 112, 0] < 0.1 < expected[0, 112, 112]


def test_checkpoint_cam_onnx_runtime(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(5)
    net = build_efficientnet_b0(pretrained=False)
    state = net.state_dict()
    checkpoint = dict(model_state_dict=state)
    model = load_model(checkpoint, .3)
    assert not model.training
    state["classifier.1.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        load_model(checkpoint, .3)
    state["classifier.1.weight"] = torch.zeros(5, 1280)
    with pytest.raises(ValueError):
        load_model(checkpoint, .3)
    x = torch.randn(1, 3, 224, 224)
    cam = grad_cam(model, x, 2)
    assert cam.shape == (224, 224) and np.isfinite(cam).all() and 0 <= cam.min() <= cam.max() <= 1
    with torch.no_grad():
        _, signed = AttributionGraph(model)(x)
        analytic = torch.nn.functional.interpolate(signed[:, 2:3].relu(), (224, 224),
                                                    mode="bilinear", align_corners=False)
        analytic = analytic / analytic.max().clamp_min(1e-30)
        np.testing.assert_allclose(cam, analytic[0, 0].numpy(), atol=2e-5)
    path = tmp_path / "fold_0.onnx"
    assert export_member(model, path, [x, x * 0]) < 1e-4
    digest = data.sha256_file(path)
    for i in range(1, 5):
        shutil.copyfile(path, tmp_path / f"fold_{i}.onnx")
    meta = dict(**runtime.CONTRACT, version="fixture", temperature=2,
                members=[dict(fold=i, sha256=digest) for i in range(5)])
    file = tmp_path / "metadata.json"
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        runtime.Predictor(tmp_path, "wrong")
    predictor = runtime.Predictor(tmp_path, data.sha256_file(file))
    buf = io.BytesIO()
    Image.new("RGB", (40, 50)).save(buf, format="PNG")
    result = predictor.predict(buf.getvalue())
    for key in ("raw", "calibrated"):
        assert tuple(result[key]) == data.EXPECTED_CLASSES
        assert sum(result[key].values()) == pytest.approx(1)
    import base64
    layer = runtime.overlay(buf.getvalue(), np.ones((7, 7)))
    with Image.open(io.BytesIO(base64.b64decode(layer))) as overlay:
        assert overlay.size == (179, 224) and overlay.mode == "RGBA"
    assert runtime.overlay(buf.getvalue(), np.zeros((7, 7))) is None
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        runtime.Predictor(tmp_path, data.sha256_file(file))


def test_tied_attribution_is_withheld():
    class Member:
        def run(self, outputs, feeds):
            return [np.zeros((1,6), np.float32), np.ones((1,6,7,7), np.float32)]

    predictor = runtime.Predictor.__new__(runtime.Predictor)
    predictor.models = [Member() for _ in range(5)]
    predictor.version = "fixture"
    predictor.temperature = None
    buf = io.BytesIO()
    Image.new("RGB", (40,50)).save(buf,format="PNG")
    assert predictor.predict(buf.getvalue())["heatmap"] is None
