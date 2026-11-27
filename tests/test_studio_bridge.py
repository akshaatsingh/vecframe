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
    assert "vecframe Studio" in index.text or "deskcam-accel" in index.text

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
        assert "histogram" in header
        assert len(header["histogram"]["r"]) == 64
        assert before_len > 0
        assert len(pkt) > 8 + header_len + before_len

    cube = (
        'TITLE "WarmTest"\nLUT_3D_SIZE 2\n'
        "0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n"
    ).encode("utf-8")
    lut_res = client.post("/api/lut/upload", files={"file": ("warm.cube", cube, "text/plain")})
    assert lut_res.status_code == 200
    assert lut_res.json()["ok"] is True
    assert lut_res.json()["title"] == "WarmTest"

    # Verify demo scene switching & /ws/webcam binary ingest
    for sc in ("loft", "calibration", "portrait"):
        sc_res = client.post(f"/api/reset-pattern?scene={sc}")
        assert sc_res.status_code == 200
        assert sc_res.json()["demo_scene"] == sc

    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 180, 220)).save(buf, format="JPEG")
    with client.websocket_connect("/ws/webcam") as wws:
        wws.send_bytes(buf.getvalue())
    # Reset back to synthetic portrait scene cleanly
    assert client.post("/api/reset-pattern?scene=portrait").status_code == 200
