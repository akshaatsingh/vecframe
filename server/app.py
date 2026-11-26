"""FastAPI + WebSocket real-time bridge for deskcam-accel Control & Profiler Studio."""
from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
for cand in [ROOT / "build", ROOT]:
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import deskcam_accel as da  # noqa: E402

try:
    import cv2  # type: ignore

    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

RESOLUTIONS: dict[str, tuple[int, int]] = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "4K": (3840, 2160),
}


class FilterStagePayload(BaseModel):
    id: str
    type: str  # "gaussian" | "bilateral" | "color_grade"
    enabled: bool = True
    params: dict[str, Any] = {}


class PipelineConfigPayload(BaseModel):
    backend: str = "auto"  # "cpu_naive" | "opencv" | "cpu_simd" | "gpu_cuda" | "gpu_vulkan" | "auto"
    resolution: str = "1080p"
    paused: bool = False
    stages: list[FilterStagePayload] = []


class StudioEngineState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.caps = da.probe_backends()
        self.best_backend = da.select_best_backend()
        self.active_backend_key = da.backend_to_string(self.best_backend)
        self.resolution_key = "1080p"
        self.paused = False
        self.custom_image_rgba: np.ndarray | None = None
        self.lut_cache: dict[str, da.Lut3D] = {
            name: da.Lut3D.preset(name) for name in da.Lut3D.available_presets()
        }
        self.stages_cfg: list[FilterStagePayload] = [
            FilterStagePayload(
                id="stage-gaussian",
                type="gaussian",
                enabled=True,
                params={"radius": 8, "sigma": 4.0},
            ),
            FilterStagePayload(
                id="stage-bilateral",
                type="bilateral",
                enabled=True,
                params={"radius": 3, "sigma_space": 3.5, "sigma_color": 24.0},
            ),
            FilterStagePayload(
                id="stage-color",
                type="color_grade",
                enabled=True,
                params={
                    "preset": "cinematic_teal_orange",
                    "intensity": 0.85,
                    "exposure": 0.08,
                    "contrast": 1.06,
                    "aces_tonemap": True,
                },
            ),
        ]

        self.pipeline = da.Pipeline(self.best_backend)
        self._apply_stages()

        # Pre-allocated frame buffers (zero per-frame heap allocation)
        self._buffers_res: tuple[int, int] = (0, 0)
        self._base_frame: np.ndarray | None = None
        self._src_frame: np.ndarray | None = None
        self._dst_frame: np.ndarray | None = None
        self._mask_frame: np.ndarray | None = None
        self._ensure_resolution("1080p")

    def _ensure_resolution(self, res_key: str) -> None:
        if res_key not in RESOLUTIONS:
            res_key = "1080p"
        self.resolution_key = res_key
        w, h = RESOLUTIONS[res_key]
        if self._buffers_res == (w, h) and self._src_frame is not None:
            return

        self._buffers_res = (w, h)
        self._base_frame = self._build_studio_test_pattern(w, h)
        self._src_frame = np.empty((h, w, 4), dtype=np.uint8)
        self._dst_frame = np.empty((h, w, 4), dtype=np.uint8)

        # Smooth foreground segmentation matte (elliptical portrait silhouette)
        y_idx, x_idx = np.mgrid[0:h, 0:w].astype(np.float32)
        dx = (x_idx - w * 0.5) / (w * 0.20)
        dy = (y_idx - h * 0.54) / (h * 0.36)
        head_dx = (x_idx - w * 0.5) / (w * 0.10)
        head_dy = (y_idx - h * 0.28) / (h * 0.16)
        torso_d = np.sqrt(dx * dx + dy * dy)
        head_d = np.sqrt(head_dx * head_dx + head_dy * head_dy)
        dist = np.minimum(torso_d, head_d)
        alpha = np.clip((1.08 - dist) / 0.14, 0.0, 1.0)
        self._mask_frame = np.ascontiguousarray((alpha * 255.0).astype(np.uint8))

        if self.active_backend_key != "opencv":
            self.pipeline.warmup(w, h)

    def _build_studio_test_pattern(self, w: int, h: int) -> np.ndarray:
        if self.custom_image_rgba is not None:
            img = Image.fromarray(self.custom_image_rgba, mode="RGBA").resize(
                (w, h), Image.Resampling.BILINEAR
            )
            return np.ascontiguousarray(np.array(img, dtype=np.uint8))

        # Studio scene: rich dark-room bokeh background + crisp geometric subject + color chart
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

        # Background warm/cool studio gradient + high-frequency grid lines (to make blur super visible)
        r = 24.0 + 75.0 * np.exp(-((x - 0.18) ** 2 + (y - 0.25) ** 2) * 18.0) + 180.0 * np.exp(-((x - 0.85) ** 2 + (y - 0.22) ** 2) * 24.0)
        g = 30.0 + 135.0 * np.exp(-((x - 0.18) ** 2 + (y - 0.25) ** 2) * 18.0) + 85.0 * np.exp(-((x - 0.85) ** 2 + (y - 0.22) ** 2) * 24.0)
        b = 48.0 + 165.0 * np.exp(-((x - 0.18) ** 2 + (y - 0.25) ** 2) * 18.0) + 55.0 * (1.0 - y)

        # Crisp studio backdrop grid & resolution bars
        grid = (((np.floor(x * 48) % 2) == 0) ^ ((np.floor(y * 27) % 2) == 0)).astype(np.float32)
        r += grid * 18.0
        g += grid * 22.0
        b += grid * 28.0

        # Foreground studio subject card with skin-tone gradient + sharp edge rings + ColorChecker
        dx = (x - 0.5) / 0.20
        dy = (y - 0.54) / 0.36
        head_dx = (x - 0.5) / 0.10
        head_dy = (y - 0.28) / 0.16
        fg = np.minimum(np.sqrt(dx * dx + dy * dy), np.sqrt(head_dx * head_dx + head_dy * head_dy)) < 1.0

        fg_r = 212.0 - 48.0 * np.abs(x - 0.5) * 3.0 + 18.0 * np.sin(x * 90.0) * np.sin(y * 90.0)
        fg_g = 158.0 - 38.0 * np.abs(y - 0.35) * 2.0 + 14.0 * np.sin(x * 90.0) * np.sin(y * 90.0)
        fg_b = 132.0 + 25.0 * (1.0 - y) + 12.0 * np.sin(x * 90.0) * np.sin(y * 90.0)

        r = np.where(fg, fg_r, r)
        g = np.where(fg, fg_g, g)
        b = np.where(fg, fg_b, b)

        # Embedded 6-patch studio color checker strip at bottom-left foreground edge
        patches = [
            (220, 68, 62),
            (235, 168, 52),
            (62, 185, 128),
            (46, 165, 218),
            (156, 98, 224),
            (240, 242, 246),
        ]
        y0, y1 = int(h * 0.72), int(h * 0.80)
        for idx, (pr, pg, pb) in enumerate(patches):
            x0 = int(w * (0.37 + idx * 0.043))
            x1 = int(w * (0.41 + idx * 0.043))
            r[y0:y1, x0:x1] = pr
            g[y0:y1, x0:x1] = pg
            b[y0:y1, x0:x1] = pb

        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
        out[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
        out[:, :, 3] = 255
        return np.ascontiguousarray(out)

    def _apply_stages(self) -> None:
        stages: list[da.FilterStage] = []
        for s in self.stages_cfg:
            if s.type == "gaussian":
                stages.append(
                    da.FilterStage.gaussian(
                        da.GaussianBlurParams(
                            radius=int(s.params.get("radius", 7)),
                            sigma=float(s.params.get("sigma", 4.0)),
                            enabled=bool(s.enabled),
                        )
                    )
                )
            elif s.type == "bilateral":
                stages.append(
                    da.FilterStage.bilateral(
                        da.BilateralParams(
                            radius=int(s.params.get("radius", 4)),
                            sigma_space=float(s.params.get("sigma_space", 4.0)),
                            sigma_color=float(s.params.get("sigma_color", 28.0)),
                            enabled=bool(s.enabled),
                        )
                    )
                )
            elif s.type == "color_grade":
                preset = str(s.params.get("preset", "cinematic_teal_orange"))
                lut = self.lut_cache.get(preset) or self.lut_cache["identity"]
                stages.append(
                    da.FilterStage.color_grade(
                        da.ColorGradeParams(
                            intensity=float(s.params.get("intensity", 1.0)),
                            exposure=float(s.params.get("exposure", 0.0)),
                            contrast=float(s.params.get("contrast", 1.0)),
                            aces_tonemap=bool(s.params.get("aces_tonemap", False)),
                            lut=lut,
                            enabled=bool(s.enabled),
                        )
                    )
                )
        self.pipeline.set_stages(stages)

    def set_config(self, cfg: PipelineConfigPayload) -> None:
        with self._lock:
            if cfg.stages:
                self.stages_cfg = cfg.stages
            self.paused = cfg.paused

            target_backend = cfg.backend.lower()
            if target_backend != self.active_backend_key:
                if target_backend == "opencv":
                    if not HAS_OPENCV:
                        raise ValueError("OpenCV (cv2) is not installed in this environment")
                    self.active_backend_key = "opencv"
                else:
                    bmap = {
                        "auto": da.BackendType.AUTO,
                        "cpu_naive": da.BackendType.CPU_NAIVE,
                        "cpu_simd": da.BackendType.CPU_SIMD,
                        "gpu_cuda": da.BackendType.GPU_CUDA,
                        "gpu_vulkan": da.BackendType.GPU_VULKAN,
                    }
                    btype = bmap.get(target_backend, da.BackendType.AUTO)
                    self.pipeline.set_backend(btype)
                    self.active_backend_key = da.backend_to_string(self.pipeline.active_backend)
            self._apply_stages()
            self._ensure_resolution(cfg.resolution)

    def render_next_frame_packet(self, phase_t: float) -> bytes:
        with self._lock:
            src, dst, tel = self.render_next_frame(phase_t)
            before_jpg = encode_preview_jpeg(src)
            after_jpg = encode_preview_jpeg(dst)
        header = json.dumps(tel).encode("utf-8")
        return (
            struct.pack("<II", len(header), len(before_jpg))
            + header
            + before_jpg
            + after_jpg
        )

    def render_next_frame(self, phase_t: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        assert self._base_frame is not None and self._src_frame is not None and self._dst_frame is not None
        h, w, _ = self._base_frame.shape
        # Subtle real-time motion: horizontal scan highlight bar so playback & FPS feel alive
        np.copyto(self._src_frame, self._base_frame)
        if not self.paused:
            bar_x = int(((math.sin(phase_t * 1.4) * 0.5 + 0.5) * 0.85 + 0.075) * w)
            x0 = max(0, bar_x - 3)
            x1 = min(w, bar_x + 3)
            self._src_frame[:, x0:x1, :3] = np.minimum(
                255, self._src_frame[:, x0:x1, :3].astype(np.uint16) + 55
            ).astype(np.uint8)

        if self.active_backend_key == "opencv" and HAS_OPENCV:
            t0 = time.perf_counter()
            rgb = self._src_frame[:, :, :3].copy()
            for s in self.stages_cfg:
                if not s.enabled:
                    continue
                if s.type == "gaussian":
                    r = max(0, int(s.params.get("radius", 7)))
                    if r > 0:
                        k = 2 * r + 1
                        blurred = cv2.GaussianBlur(rgb, (k, k), float(s.params.get("sigma", 4.0)))
                        m = (self._mask_frame.astype(np.float32) / 255.0)[:, :, None]
                        rgb = (rgb * m + blurred * (1.0 - m)).astype(np.uint8)
                elif s.type == "bilateral":
                    r = max(1, int(s.params.get("radius", 3)))
                    rgb = cv2.bilateralFilter(
                        rgb, 2 * r + 1, float(s.params.get("sigma_color", 24.0)), float(s.params.get("sigma_space", 3.5))
                    )
                elif s.type == "color_grade":
                    exp_mul = 2.0 ** float(s.params.get("exposure", 0.0))
                    con = float(s.params.get("contrast", 1.0))
                    rgb = np.clip((rgb.astype(np.float32) * exp_mul - 127.5) * con + 127.5, 0, 255).astype(np.uint8)
            self._dst_frame[:, :, :3] = rgb
            self._dst_frame[:, :, 3] = 255
            total_ms = (time.perf_counter() - t0) * 1000.0
            bytes_proc = w * h * 4 * 2
            bw = bytes_proc / ((total_ms * 1e-3) * 1e9) if total_ms > 0 else 0.0
            telemetry = {
                "backend": "opencv",
                "backend_name": f"OpenCV {cv2.__version__}",
                "device_name": "CPU (OpenCV Baseline)",
                "width": w,
                "height": h,
                "h2d_ms": 0.0,
                "kernel_ms": round(total_ms, 3),
                "d2h_ms": 0.0,
                "total_ms": round(total_ms, 3),
                "fps": round(1000.0 / total_ms, 2) if total_ms > 0 else 0.0,
                "bandwidth_gbps": round(bw, 2),
            }
        else:
            tel = self.pipeline.process(self._src_frame, self._dst_frame, self._mask_frame)
            telemetry = {
                "backend": da.backend_to_string(tel.backend),
                "backend_name": tel.backend_name,
                "device_name": tel.device_name,
                "width": tel.width,
                "height": tel.height,
                "h2d_ms": round(tel.h2d_ms, 3),
                "kernel_ms": round(tel.kernel_ms, 3),
                "d2h_ms": round(tel.d2h_ms, 3),
                "total_ms": round(tel.total_ms, 3),
                "fps": round(tel.fps, 2),
                "bandwidth_gbps": round(tel.bandwidth_gbps, 2),
            }

        return self._src_frame, self._dst_frame, telemetry


def encode_preview_jpeg(rgba: np.ndarray, max_width: int = 1280) -> bytes:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3]
    if w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(h * scale))
        if HAS_OPENCV:
            rgb = cv2.resize(rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)
        else:
            rgb = np.array(Image.fromarray(rgb).resize((max_width, new_h), Image.Resampling.BILINEAR))
    if HAS_OPENCV:
        ok, enc = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            return enc.tobytes()
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


app = FastAPI(title="deskcam-accel Studio Bridge")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = StudioEngineState()


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    caps = [
        {
            "type": da.backend_to_string(c.type),
            "name": c.name,
            "device_name": c.device_name,
            "available": c.available,
            "vram_bytes": c.vram_bytes,
            "compute_units": c.compute_units,
        }
        for c in engine.caps
    ]
    if HAS_OPENCV:
        caps.append(
            {
                "type": "opencv",
                "name": f"OpenCV {cv2.__version__}",
                "device_name": "CPU (OpenCV Baseline)",
                "available": True,
                "vram_bytes": 0,
                "compute_units": 0,
            }
        )
    return {
        "active_backend": engine.active_backend_key,
        "resolution": engine.resolution_key,
        "paused": engine.paused,
        "presets": da.Lut3D.available_presets(),
        "capabilities": caps,
        "stages": [
            s.model_dump() if hasattr(s, "model_dump") else s.dict()
            for s in engine.stages_cfg
        ],
    }


@app.post("/api/config")
def update_config(cfg: PipelineConfigPayload) -> dict[str, Any]:
    try:
        engine.set_config(cfg)
        return {"ok": True, "active_backend": engine.active_backend_key, "resolution": engine.resolution_key}
    except Exception as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})  # type: ignore


@app.post("/api/upload")
async def upload_frame(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    engine.custom_image_rgba = np.ascontiguousarray(np.array(img, dtype=np.uint8))
    engine._buffers_res = (0, 0)
    engine._ensure_resolution(engine.resolution_key)
    return {"ok": True, "width": img.width, "height": img.height}


@app.post("/api/reset-pattern")
def reset_pattern() -> dict[str, Any]:
    engine.custom_image_rgba = None
    engine._buffers_res = (0, 0)
    engine._ensure_resolution(engine.resolution_key)
    return {"ok": True}


@app.post("/api/benchmark/run")
def run_benchmark_endpoint(res: str = "1080p") -> dict[str, Any]:
    from benchmarks.run_benchmarks import run_suite

    if res == "all":
        targets = [("1080p", 1920, 1080), ("4K", 3840, 2160)]
    else:
        w, h = RESOLUTIONS.get(res, (1920, 1080))
        targets = [(res, w, h)]
    return run_suite(targets, warmup=2, iters=5)


@app.websocket("/ws/stream")
async def stream_frames(ws: WebSocket) -> None:
    await ws.accept()
    t0 = time.perf_counter()
    disconnected = asyncio.Event()

    async def recv_control() -> None:
        try:
            while not disconnected.is_set():
                msg = await ws.receive_text()
                data = json.loads(msg)
                if data.get("type") == "config":
                    engine.set_config(PipelineConfigPayload(**data["payload"]))
        except Exception:
            disconnected.set()

    ctrl_task = asyncio.create_task(recv_control())
    try:
        while not disconnected.is_set():
            phase = time.perf_counter() - t0
            packet = await asyncio.to_thread(engine.render_next_frame_packet, phase)
            if disconnected.is_set():
                break
            await ws.send_bytes(packet)
            await asyncio.sleep(0.01 if not engine.paused else 0.05)
    except (WebSocketDisconnect, RuntimeError):
        disconnected.set()
    finally:
        disconnected.set()
        ctrl_task.cancel()
        try:
            await ctrl_task
        except asyncio.CancelledError:
            pass


UI_DIST = ROOT / "ui" / "dist"
if UI_DIST.exists():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = UI_DIST / full_path
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(UI_DIST / "index.html")
