import base64
import io
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.runners.base_runner import MockStudioEngine
from backend.server import create_app


@pytest.fixture
def client():
    return TestClient(create_app(MockStudioEngine()))


def _generate(client, **overrides):
    return client.post("/api/generate", json={"prompt": "a red apple", "seed": 7, **overrides})


def test_health_reports_mock_mode_and_no_fake_gpus(client):
    data = client.get("/api/health").json()
    assert data["status"] == "ready"
    assert data["mock_mode"] is True
    assert data["gpus"] == []


def test_generate_returns_two_decodable_images(client):
    r = _generate(client)
    assert r.status_code == 200
    for branch in ("base", "fastervar"):
        prefix, payload = r.json()[branch]["image_b64"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert Image.open(io.BytesIO(base64.b64decode(payload))).size == (1024, 1024)


def test_speedup_is_base_latency_over_fastervar_latency(client):
    d = _generate(client).json()
    for kind in ("ar", "e2e"):
        expected = d["base"][f"{kind}_latency_ms"] / d["fastervar"][f"{kind}_latency_ms"]
        assert d["metrics"][f"{kind}_speedup"] == pytest.approx(expected, abs=0.01)


def test_same_seed_is_reproducible_and_other_seed_differs(client):
    first = _generate(client).json()["base"]["image_b64"]
    assert _generate(client).json()["base"]["image_b64"] == first
    assert _generate(client, seed=8).json()["base"]["image_b64"] != first


@pytest.mark.parametrize(
    "bad",
    [
        {"prompt": "   "},
        {"seed": -1},
        {"cfg_scale": 0.5},
        {"method": "depthvar"},
        {"fastervar_params": {"skip_start_scale": 10}},
    ],
)
def test_invalid_or_removed_fields_are_rejected(client, bad):
    assert _generate(client, **bad).status_code == 422


def test_cross_origin_frontend_is_allowed(client):
    r = client.options(
        "/api/generate",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "*"


def test_engine_failure_returns_readable_error():
    class Broken(MockStudioEngine):
        def generate(self, prompt, seed, cfg_scale):
            raise RuntimeError("CUDA out of memory")

    r = _generate(TestClient(create_app(Broken())))
    assert r.status_code == 500
    assert "CUDA out of memory" in r.json()["detail"]


def test_generations_never_overlap():
    active, peak = 0, 0

    class Slow(MockStudioEngine):
        def generate(self, prompt, seed, cfg_scale):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            time.sleep(0.1)
            active -= 1
            return super().generate(prompt, seed, cfg_scale)

    with TestClient(create_app(Slow())) as c:
        threads = [threading.Thread(target=_generate, args=(c,)) for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert peak == 1
