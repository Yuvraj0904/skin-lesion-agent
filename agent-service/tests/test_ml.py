from fastapi.testclient import TestClient

from app.factory import create_app
from tests.image_fixtures import encode_bgr, make_sharp_textured_image
from tests.test_agent_orchestration import TEST_SERVICE_TOKEN, _make_settings

BASE = "/api/v1/ml"
HEADERS = {"x-internal-service-token": TEST_SERVICE_TOKEN}


def upload(client, raw):
    return client.post(BASE + "/predict", headers=HEADERS, files={"file": ("image.png", raw, "image/png")})


def test_unavailable_and_invalid_upload(tmp_path):
    app = create_app(_make_settings(ML_ARTIFACT_DIR=str(tmp_path), ML_METADATA_SHA256="0"*64))
    with TestClient(app) as client:
        assert client.get(BASE + "/status").status_code == 401
        assert client.get(BASE + "/status", headers=HEADERS).json()["data"] == dict(
            available=False, version=None, artifact_sha256=None)
        assert upload(client, b"broken").status_code in (400, 415)
        response = upload(client, encode_bgr(make_sharp_textured_image(), ".png"))
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"
        assert "data" not in response.json()


def test_schema_and_failure():
    class Fixture:
        version = "test"
        digest = "a" * 64
        values = dict.fromkeys(["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"], 1/6)

        def predict(self, raw):
            return dict(version=self.version, raw=self.values, calibrated=None)

    app = create_app(_make_settings())
    app.state.predictor = Fixture()
    raw = encode_bgr(make_sharp_textured_image(), ".png")
    with TestClient(app) as client:
        assert client.get(BASE + "/status", headers=HEADERS).json()["data"]["version"] == "test"
        from hashlib import sha256
        assert upload(client, raw).json()["data"] == dict(**Fixture().predict(raw),
            artifact_sha256=Fixture.digest, image_sha256=sha256(raw).hexdigest(), explanation=None, heatmap=None)
        app.state.predictor.values["MEL"] = float("nan")
        assert upload(client, raw).json()["error"]["code"] == "INFERENCE_FAILED"
