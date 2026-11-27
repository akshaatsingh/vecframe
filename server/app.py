"""FastAPI + WebSocket real-time bridge for deskcam-accel Control & Profiler Studio."""
from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import sys
import tempfile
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
    type: str  # "gaussian" | "bilateral" | "color_grade" | "enhance"
    enabled: bool = True
    params: dict[str, Any] = {}


class PipelineConfigPayload(BaseModel):
    backend: str = "auto"
    resolution: str = "1080p"
    paused: bool = False
    mask_mode: str = "portrait"  # "portrait" | "spotlight" | "full_frame" | "none"
    mask_scale: float = 1.0
    show_mask_overlay: bool = False
    include_histogram: bool = True
    stages: list[FilterStagePayload] = []


class StudioEngineState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.caps = da.probe_backends()
        self.best_backend = da.select_best_backend()
        self.active_backend_key = da.backend_to_string(self.best_backend)
        self.resolution_key = "1080p"
        self.paused = False
        self.mask_mode = "portrait"
        self.mask_scale = 1.0
        self.show_mask_overlay = False
        self.include_histogram = True
        self.source_mode = "synthetic"  # "synthetic" | "image" | "video"
        self.source_label = "Studio Test Scene"

        self.custom_image_rgba: np.ndarray | None = None
        self._video_cap: Any = None
        self._video_path: Path | None = None

        self.lut_cache: dict[str, da.Lut3D] = {
            name: da.Lut3D.preset(name) for name in da.Lut3D.available_presets()
        }
        self.custom_luts: list[dict[str, Any]] = []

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
                    "saturation": 1.05,
                    "temperature": 0.0,
                    "aces_tonemap": True,
                },
            ),
            FilterStagePayload(
                id="stage-enhance",
                type="enhance",
                enabled=True,
                params={"sharpen": 0.25, "vignette": 0.15},
            ),
        ]

        self.pipeline = da.Pipeline(self.best_backend)
        self._apply_stages()

        self._buffers_res: tuple[int, int] = (0, 0)
        self._base_frame: np.ndarray | None = None
        self._src_frame: np.ndarray | None = None
        self._dst_frame: np.ndarray | None = None
        self._mask_frame: np.ndarray | None = None
        self._ensure_resolution("1080p")

    def _rebuild_mask(self, w: int, h: int) -> None:
        if self.mask_mode == "full_frame":
            self._mask_frame = np.zeros((h, w), dtype=np.uint8)
            return
        if self.mask_mode == "none":
            self._mask_frame = np.full((h, w), 255, dtype=np.uint8)
            return

        y_idx, x_idx = np.mgrid[0:h, 0:w].astype(np.float32)
        scale = max(0.4, min(2.0, float(self.mask_scale)))
        if self.mask_mode == "spotlight":
            dx = (x_idx - w * 0.5) / (w * 0.24 * scale)
            dy = (y_idx - h * 0.5) / (h * 0.34 * scale)
            dist = np.sqrt(dx * dx + dy * dy)
            alpha = np.clip((1.10 - dist) / 0.20, 0.0, 1.0)
            self._mask_frame = np.ascontiguousarray((alpha * 255.0).astype(np.uint8))
            return

        # Default "portrait" silhouette
        dx = (x_idx - w * 0.5) / (w * 0.20 * scale)
        dy = (y_idx - h * 0.54) / (h * 0.36 * scale)
        head_dx = (x_idx - w * 0.5) / (w * 0.10 * scale)
        head_dy = (y_idx - h * 0.28) / (h * 0.16 * scale)
        dist = np.minimum(np.sqrt(dx * dx + dy * dy), np.sqrt(head_dx * head_dx + head_dy * head_dy))
        alpha = np.clip((1.08 - dist) / 0.14, 0.0, 1.0)
        self._mask_frame = np.ascontiguousarray((alpha * 255.0).astype(np.uint8))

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
        self._rebuild_mask(w, h)

        if self.active_backend_key != "opencv":
            self.pipeline.warmup(w, h)

    def _build_studio_test_pattern(self, w: int, h: int) -> np.ndarray:
        if self.custom_image_rgba is not None:
            img = Image.fromarray(self.custom_image_rgba, mode="RGBA").resize(
                (w, h), Image.Resampling.BILINEAR
            )
            return np.ascontiguousarray(np.array(img, dtype=np.uint8))

        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

        r = (
            24.0
            + 75.0 * np.exp(-((x - 0.18) ** 2 + (y - 0.25) ** 2) * 18.0)
            + 180.0 * np.exp(-((x - 0.85) ** 2 + (y - 0.22) ** 2) * 24.0)
        )
        g = (
            30.0
            + 135.0 * np.exp(-((x - 0.18) ** 2 + (y - 0.25) ** 2) * 18.0)
            + 85.0 * np.exp(-((x - 0.85) ** 2 + (y - 0.22) ** 2) * 24.0)
        )
        b = (
            48.0
            + 165.0 * np.exp(-((x - 0.18) ** 2 + (y - 0.25) ** 2) * 18.0)
            + 55.0 * (1.0 - y)
        )

        grid = (((np.floor(x * 48) % 2) == 0) ^ ((np.floor(y * 27) % 2) == 0)).astype(np.float32)
        r += grid * 18.0
        g += grid * 22.0
        b += grid * 28.0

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
                            saturation=float(s.params.get("saturation", 1.0)),
                            temperature=float(s.params.get("temperature", 0.0)),
                            aces_tonemap=bool(s.params.get("aces_tonemap", False)),
                            lut=lut,
                            enabled=bool(s.enabled),
                        )
                    )
                )
            elif s.type == "enhance":
                stages.append(
                    da.FilterStage.enhance(
                        da.EnhanceParams(
                            sharpen=float(s.params.get("sharpen", 0.25)),
                            vignette=float(s.params.get("vignette", 0.15)),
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
            self.show_mask_overlay = cfg.show_mask_overlay
            self.include_histogram = cfg.include_histogram

            mask_changed = (cfg.mask_mode != self.mask_mode) or (
                abs(cfg.mask_scale - self.mask_scale) > 1e-4
            )
            self.mask_mode = cfg.mask_mode
            self.mask_scale = cfg.mask_scale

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
            if mask_changed:
                w, h = RESOLUTIONS[self.resolution_key]
                self._rebuild_mask(w, h)

    def _close_video(self) -> None:
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        if self._video_path is not None:
            self._video_path.unlink(missing_ok=True)
            self._video_path = None

    def _compute_histogram(self, rgba: np.ndarray) -> dict[str, list[int]]:
        # Fast 64-bin RGB + Luma histogram on strided sample (<= 30K pixels, <0.2ms)
        sample = rgba[::8, ::8, :3]
        bins = 64
        r_hist = np.bincount((sample[:, :, 0] >> 2).ravel(), minlength=bins)[:bins]
        g_hist = np.bincount((sample[:, :, 1] >> 2).ravel(), minlength=bins)[:bins]
        b_hist = np.bincount((sample[:, :, 2] >> 2).ravel(), minlength=bins)[:bins]
        peak = max(1, int(max(r_hist.max(), g_hist.max(), b_hist.max())))
        return {
            "r": [int(v * 100 // peak) for v in r_hist],
            "g": [int(v * 100 // peak) for v in g_hist],
            "b": [int(v * 100 // peak) for v in b_hist],
        }

    def render_next_frame(self, phase_t: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        assert (
            self._base_frame is not None
            and self._src_frame is not None
            and self._dst_frame is not None
            and self._mask_frame is not None
        )
        h, w, _ = self._base_frame.shape

        if self.source_mode == "video" and self._video_cap is not None and not self.paused and HAS_OPENCV:
            ok, bgr = self._video_cap.read()
            if not ok:
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self._video_cap.read()
            if ok and bgr is not None:
                if bgr.shape[1] != w or bgr.shape[0] != h:
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                self._src_frame[:, :, :3] = bgr[:, :, ::-1]
                self._src_frame[:, :, 3] = 255
        else:
            np.copyto(self._src_frame, self._base_frame)
            if self.source_mode == "synthetic" and not self.paused:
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
                        rgb,
                        2 * r + 1,
                        float(s.params.get("sigma_color", 24.0)),
                        float(s.params.get("sigma_space", 3.5)),
                    )
                elif s.type == "color_grade":
                    exp_mul = 2.0 ** float(s.params.get("exposure", 0.0))
                    con = float(s.params.get("contrast", 1.0))
                    rgb = np.clip((rgb.astype(np.float32) * exp_mul - 127.5) * con + 127.5, 0, 255).astype(
                        np.uint8
                    )
                elif s.type == "enhance":
                    sh = float(s.params.get("sharpen", 0.0))
                    if sh > 0:
                        blur = cv2.GaussianBlur(rgb, (3, 3), 0.8)
                        rgb = np.clip(rgb.astype(np.float32) + sh * (rgb.astype(np.float32) - blur), 0, 255).astype(
                            np.uint8
                        )
            self._dst_frame[:, :, :3] = rgb
            self._dst_frame[:, :, 3] = 255
            total_ms = (time.perf_counter() - t0) * 1000.0
            bytes_proc = w * h * 4 * 2
            bw = bytes_proc / ((total_ms * 1e-3) * 1e9) if total_ms > 0 else 0.0
            telemetry: dict[str, Any] = {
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

        if self.show_mask_overlay:
            # Tint background mask region gently cyan-red on a copy for visual mask inspection
            bg = (1.0 - self._mask_frame.astype(np.float32) / 255.0)[:, :, None] * 0.42
            overlay = self._dst_frame[:, :, :3].astype(np.float32)
            overlay[:, :, 0] = overlay[:, :, 0] * (1.0 - bg[:, :, 0]) + 240.0 * bg[:, :, 0]
            overlay[:, :, 1] = overlay[:, :, 1] * (1.0 - bg[:, :, 0]) + 56.0 * bg[:, :, 0]
            overlay[:, :, 2] = overlay[:, :, 2] * (1.0 - bg[:, :, 0]) + 96.0 * bg[:, :, 0]
            self._dst_frame[:, :, :3] = np.clip(overlay, 0, 255).astype(np.uint8)

        if self.include_histogram:
            telemetry["histogram"] = self._compute_histogram(self._dst_frame)

        return self._src_frame, self._dst_frame, telemetry

    def render_next_frame_packet(self, phase_t: float) -> bytes:
        with self._lock:
            src, dst, tel = self.render_next_frame(phase_t)
            before_jpg = encode_preview_jpeg(src)
            after_jpg = encode_preview_jpeg(dst)
        header = json.dumps(tel).encode("utf-8")
        return struct.pack("<II", len(header), len(before_jpg)) + header + before_jpg + after_jpg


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
        ok, enc = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok:
            return enc.tobytes()
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=86)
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
        "mask_mode": engine.mask_mode,
        "mask_scale": engine.mask_scale,
        "show_mask_overlay": engine.show_mask_overlay,
        "source_mode": engine.source_mode,
        "source_label": engine.source_label,
        "presets": list(engine.lut_cache.keys()),
        "custom_luts": engine.custom_luts,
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
        return {
            "ok": True,
            "active_backend": engine.active_backend_key,
            "resolution": engine.resolution_key,
        }
    except Exception as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})  # type: ignore


@app.post("/api/lut/upload")
async def upload_cube_lut(file: UploadFile = File(...)) -> dict[str, Any]:
    try:
        raw = (await file.read()).decode("utf-8", errors="replace")
        lut = da.Lut3D.from_cube_string(raw)
        key = f"custom_{Path(file.filename or 'custom').stem}"
        with engine._lock:
            engine.lut_cache[key] = lut
            if not any(item["id"] == key for item in engine.custom_luts):
                engine.custom_luts.append({"id": key, "title": lut.title, "size": lut.size})
            for st in engine.stages_cfg:
                if st.type == "color_grade":
                    st.params["preset"] = key
            engine._apply_stages()
        return {"ok": True, "preset": key, "title": lut.title, "size": lut.size}
    except Exception as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})  # type: ignore


@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    fname = (file.filename or "upload.png").lower()
    is_video = any(fname.endswith(ext) for ext in (".mp4", ".webm", ".mov", ".avi", ".mkv"))

    with engine._lock:
        if is_video and HAS_OPENCV:
            engine._close_video()
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(fname).suffix)
            tmp.write(raw)
            tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            if not cap.isOpened():
                Path(tmp.name).unlink(missing_ok=True)
                return JSONResponse(status_code=400, content={"ok": False, "error": "Unable to decode video"})  # type: ignore
            engine._video_path = Path(tmp.name)
            engine._video_cap = cap
            engine.custom_image_rgba = None
            engine.source_mode = "video"
            engine.source_label = file.filename or "Uploaded Video"
            return {"ok": True, "mode": "video", "label": engine.source_label}

        engine._close_video()
        img = Image.open(io.BytesIO(raw)).convert("RGBA")
        engine.custom_image_rgba = np.ascontiguousarray(np.array(img, dtype=np.uint8))
        engine.source_mode = "image"
        engine.source_label = file.filename or "Uploaded Image"
        engine._buffers_res = (0, 0)
        engine._ensure_resolution(engine.resolution_key)
        return {"ok": True, "mode": "image", "width": img.width, "height": img.height}


@app.post("/api/reset-pattern")
def reset_pattern() -> dict[str, Any]:
    with engine._lock:
        engine._close_video()
        engine.custom_image_rgba = None
        engine.source_mode = "synthetic"
        engine.source_label = "Studio Test Scene"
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
