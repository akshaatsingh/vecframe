import json
import struct

from fastapi.testclient import TestClient

from server.app import app


def test_studio_api_and_websocket_stream():
    client = TestClient(app)

    status = client.get("/api/status")
    assert status.status_code == 200
    payload = status.json()
    assert payload["active_backend"] in {"cpu_naive", "cpu_simd", "gpu_cuda", "gpu_vulkan"}
    assert len(payload["capabilities"]) >= 4

    index = client.get("/")
    assert index.status_code == 200
    assert "deskcam-accel" in index.text

    cfg = client.post(
        "/api/config",
        json={
            "backend": "cpu_simd",
            "resolution": "720p",
            "paused": False,
            "stages": payload["stages"],
        },
    )
    assert cfg.status_code == 200
    assert cfg.json()["ok"] is True

    with client.websocket_connect("/ws/stream") as ws:
        pkt = ws.receive_bytes()
        header_len, before_len = struct.unpack("<II", pkt[:8])
        header = json.loads(pkt[8 : 8 + header_len].decode("utf-8"))
        assert header["width"] == 1280
        assert header["height"] == 720
        assert header["fps"] > 0.0
        assert before_len > 0
        assert len(pkt) > 8 + header_len + before_len
