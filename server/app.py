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
        self.source_mode = "synthetic"  # "synthetic" | "image" | "video" | "webcam"
        self.source_label = "Studio Portrait Scene"

        self.custom_image_rgba: np.ndarray | None = None
        self._video_cap: Any = None
        self._video_path: Path | None = None
        self._webcam_bgr: np.ndarray | None = None
        self._webcam_seq: int = 0
        self._last_sent_webcam_seq: int = -1
        self._source_version: int = 0
        self._last_before_version: int = -1
        self._prev_bar_slice: tuple[int, int] | None = None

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

        # Portrait bust silhouette matching the Demo Studio Portrait
        nx = (x_idx / w - 0.5) / scale
        ny = (y_idx / h)
        # Head ellipse
        head_d = np.sqrt((nx / 0.095) ** 2 + ((ny - 0.34) / 0.175) ** 2)
        # Neck + shoulders
        neck_d = np.sqrt((nx / 0.048) ** 2 + ((ny - 0.50) / 0.12) ** 2)
        sh_d = np.sqrt((nx / 0.215) ** 2 + ((ny - 0.88) / 0.34) ** 2)
        dist = np.minimum(head_d, np.minimum(neck_d, sh_d))
        alpha = np.clip((1.05 - dist) / 0.10, 0.0, 1.0)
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
        # Allocate CUDA-pinned NumPy arrays for zero-memcpy DMA on GPU!
        self._src_frame = da.alloc_pinned(h, w)
        self._dst_frame = da.alloc_pinned(h, w)
        np.copyto(self._src_frame, self._base_frame)
        self._prev_bar_slice = None
        self._source_version += 1
        self._rebuild_mask(w, h)

        if self.active_backend_key != "opencv":
            self.pipeline.warmup(w, h)

    def _build_studio_test_pattern(self, w: int, h: int) -> np.ndarray:
        if self.custom_image_rgba is not None:
            img = Image.fromarray(self.custom_image_rgba, mode="RGBA").resize(
                (w, h), Image.Resampling.BILINEAR
            )
            return np.ascontiguousarray(np.array(img, dtype=np.uint8))

        # High-detail architectural creator studio scene + 3D-lit portrait + bokeh lights
        # Computed cleanly via float32 vectorized math (cached once per resolution)
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

        # 1. Studio room backdrop: dark architectural charcoal with warm desk lamp & cool window rim
        bg_r = np.full((h, w), 18.0, dtype=np.float32) + 20.0 * (1.0 - y)
        bg_g = np.full((h, w), 21.0, dtype=np.float32) + 22.0 * (1.0 - y)
        bg_b = np.full((h, w), 30.0, dtype=np.float32) + 32.0 * (1.0 - y)

        # Acoustic vertical wood/slate slats on right wall & subtle shelf horizon
        slat_band = (x > 0.58) & (y < 0.78)
        slat_wave = 0.5 + 0.5 * np.sin(x * 240.0)
        bg_r = np.where(slat_band, bg_r + slat_wave * 18.0 + 12.0, bg_r)
        bg_g = np.where(slat_band, bg_g + slat_wave * 14.0 + 8.0, bg_g)
        bg_b = np.where(slat_band, bg_b + slat_wave * 10.0 + 6.0, bg_b)

        # Left window venetian blinds soft light streaks
        blind_band = (x < 0.36) & (y < 0.72)
        blind_glow = np.clip(np.sin(y * 55.0) * 0.5 + 0.5, 0.0, 1.0) * np.exp(-((x - 0.14) ** 2) * 14.0)
        bg_r += np.where(blind_band, blind_glow * 46.0, 0.0)
        bg_g += np.where(blind_band, blind_glow * 68.0, 0.0)
        bg_b += np.where(blind_band, blind_glow * 104.0, 0.0)

        # Desk surface plane at bottom 22%
        desk = y > 0.78
        desk_grad = np.clip((y - 0.78) / 0.22, 0.0, 1.0)
        bg_r = np.where(desk, 28.0 + 18.0 * (1.0 - desk_grad), bg_r)
        bg_g = np.where(desk, 26.0 + 14.0 * (1.0 - desk_grad), bg_g)
        bg_b = np.where(desk, 30.0 + 16.0 * (1.0 - desk_grad), bg_b)

        # Practical studio LED & Edison bokeh orbs in background (gives creamy bokeh when blurred!)
        orbs = [
            (0.16, 0.24, 0.040, (255, 168, 76), 1.0),
            (0.24, 0.38, 0.022, (255, 200, 120), 0.75),
            (0.11, 0.52, 0.026, (72, 180, 255), 0.85),
            (0.80, 0.26, 0.048, (255, 145, 65), 0.95),
            (0.88, 0.42, 0.028, (90, 210, 240), 0.85),
            (0.73, 0.56, 0.020, (255, 185, 105), 0.7),
            (0.84, 0.66, 0.032, (255, 120, 90), 0.65),
        ]
        for ox, oy, rad, (cr, cg, cb), strength in orbs:
            d2 = ((x - ox) * (16.0 / 9.0)) ** 2 + (y - oy) ** 2
            core = np.clip(1.0 - d2 / (rad * rad), 0.0, 1.0) ** 0.7
            halo = np.exp(-d2 / (rad * rad * 6.5)) * 0.42
            w_orb = (core + halo) * strength
            bg_r = np.clip(bg_r + w_orb * cr, 0, 255)
            bg_g = np.clip(bg_g + w_orb * cg, 0, 255)
            bg_b = np.clip(bg_b + w_orb * cb, 0, 255)

        # Subtle background shelf & framed monitor edge for crisp blur contrast
        shelf_edge = (np.abs(y - 0.62) < 0.005) & (x > 0.62) & (x < 0.94)
        bg_r = np.where(shelf_edge, 110.0, bg_r)
        bg_g = np.where(shelf_edge, 118.0, bg_g)
        bg_b = np.where(shelf_edge, 132.0, bg_b)

        # 2. Foreground 3D-lit Studio Subject (Head + Hair + Glasses + Neck + Jacket)
        nx = x - 0.5
        head_r = np.sqrt((nx / 0.090) ** 2 + ((y - 0.345) / 0.165) ** 2)
        hair_r = np.sqrt((nx / 0.098) ** 2 + ((y - 0.295) / 0.145) ** 2)
        neck_r = np.sqrt((nx / 0.044) ** 2 + ((y - 0.51) / 0.11) ** 2)
        sh_r = np.sqrt((nx / 0.21) ** 2 + ((y - 0.87) / 0.33) ** 2)

        # Directional 3D lighting on face (warm key light from top-left, cool rim on right)
        face_nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, head_r * head_r)))
        key_dot = np.clip(-0.55 * (nx / 0.09) - 0.45 * ((y - 0.345) / 0.165) + 0.72 * face_nz, 0.18, 1.0)
        rim = np.clip(1.0 - face_nz, 0.0, 1.0) ** 2.2 * np.clip(nx / 0.05 + 0.3, 0.0, 1.0)

        # Subtle skin micro-texture (so Bilateral Filter clearly smooths skin while keeping glasses/collar sharp!)
        rng = np.random.default_rng(42)
        micro_grain = rng.normal(0.0, 5.5, size=(h, w)).astype(np.float32)

        skin_r = 228.0 * key_dot + 32.0 * rim + micro_grain
        skin_g = 172.0 * key_dot + 48.0 * rim + micro_grain * 0.8
        skin_b = 144.0 * key_dot + 72.0 * rim + micro_grain * 0.7

        # Hair cap with crisp strand highlight
        is_hair = (hair_r < 1.0) & ((y < 0.29) | (head_r > 0.92))
        hair_spec = np.exp(-((nx + 0.03) ** 2 / 0.0018 + (y - 0.21) ** 2 / 0.0025)) * 52.0
        hair_r_col = 34.0 + hair_spec + 20.0 * rim
        hair_g_col = 30.0 + hair_spec * 0.85 + 24.0 * rim
        hair_b_col = 36.0 + hair_spec * 0.75 + 34.0 * rim

        # Crisp studio glasses frames + subtle eyes/brows for sharp-edge bilateral & sharpen verification
        lens_l = ((nx + 0.034) / 0.025) ** 2 + ((y - 0.325) / 0.028) ** 2
        lens_r = ((nx - 0.034) / 0.025) ** 2 + ((y - 0.325) / 0.028) ** 2
        frame_l = (lens_l >= 0.76) & (lens_l <= 1.08)
        frame_r = (lens_r >= 0.76) & (lens_r <= 1.08)
        bridge = (np.abs(nx) < 0.012) & (np.abs(y - 0.320) < 0.004)
        frames = frame_l | frame_r | bridge

        # Jacket / Crewneck shoulders with crisp collar & fabric weave
        sh_nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, sh_r * sh_r)))
        sh_shade = 0.35 + 0.65 * sh_nz
        weave = 3.5 * np.sin(x * 320.0) * np.sin(y * 320.0)
        jack_r = 38.0 * sh_shade + weave + 24.0 * rim
        jack_g = 44.0 * sh_shade + weave + 34.0 * rim
        jack_b = 58.0 * sh_shade + weave + 48.0 * rim

        # Crisp inner shirt collar V
        collar_v = (np.abs(nx) < (0.048 + (y - 0.56) * 0.18)) & (y >= 0.56) & (y < 0.68)
        jack_r = np.where(collar_v, 212.0 * sh_shade, jack_r)
        jack_g = np.where(collar_v, 216.0 * sh_shade, jack_g)
        jack_b = np.where(collar_v, 224.0 * sh_shade, jack_b)

        # Compose foreground layers cleanly over background
        r_out, g_out, b_out = bg_r, bg_g, bg_b

        # Shoulders
        fg_sh = sh_r < 1.0
        r_out = np.where(fg_sh, jack_r, r_out)
        g_out = np.where(fg_sh, jack_g, g_out)
        b_out = np.where(fg_sh, jack_b, b_out)

        # Neck
        fg_neck = (neck_r < 1.0) & (y < 0.61)
        r_out = np.where(fg_neck, skin_r * 0.86, r_out)
        g_out = np.where(fg_neck, skin_g * 0.84, g_out)
        b_out = np.where(fg_neck, skin_b * 0.84, b_out)

        # Face
        fg_face = head_r < 1.0
        r_out = np.where(fg_face, skin_r, r_out)
        g_out = np.where(fg_face, skin_g, g_out)
        b_out = np.where(fg_face, skin_b, b_out)

        # Glasses reflection & frames
        glass_glint = ((lens_l < 0.76) | (lens_r < 0.76)) & (np.abs((nx * 1.4) + (y - 0.32)) < 0.015)
        r_out = np.where(glass_glint, np.minimum(255.0, r_out + 28.0), r_out)
        g_out = np.where(glass_glint, np.minimum(255.0, g_out + 34.0), g_out)
        b_out = np.where(glass_glint, np.minimum(255.0, b_out + 42.0), b_out)

        r_out = np.where(frames, 22.0, r_out)
        g_out = np.where(frames, 24.0, g_out)
        b_out = np.where(frames, 28.0, b_out)

        # Hair
        r_out = np.where(is_hair, hair_r_col, r_out)
        g_out = np.where(is_hair, hair_g_col, g_out)
        b_out = np.where(is_hair, hair_b_col, b_out)

        # Studio boom mic in lower-left foreground (great sharpness target!)
        mic_body = (np.abs(x - 0.34) < 0.016) & (y > 0.64) & (y < 0.76)
        mic_arm = (np.abs((y - 0.76) - (0.34 - x) * 1.4) < 0.008) & (x > 0.16) & (x <= 0.34)
        r_out = np.where(mic_body | mic_arm, 32.0, r_out)
        g_out = np.where(mic_body | mic_arm, 35.0, g_out)
        b_out = np.where(mic_body | mic_arm, 40.0, b_out)

        # Compact Studio Color Calibration Swatches tucked neatly on lower-right desk
        swatches = [
            (214, 66, 62),
            (236, 158, 56),
            (72, 188, 126),
            (54, 162, 220),
            (158, 102, 218),
            (236, 238, 242),
        ]
        sy0, sy1 = int(h * 0.87), int(h * 0.925)
        for idx, (sr, sg, sb) in enumerate(swatches):
            sx0 = int(w * (0.76 + idx * 0.032))
            sx1 = int(w * (0.788 + idx * 0.032))
            r_out[sy0:sy1, sx0:sx1] = sr
            g_out[sy0:sy1, sx0:sx1] = sg
            b_out[sy0:sy1, sx0:sx1] = sb

        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, 0] = np.clip(r_out, 0, 255).astype(np.uint8)
        out[:, :, 1] = np.clip(g_out, 0, 255).astype(np.uint8)
        out[:, :, 2] = np.clip(b_out, 0, 255).astype(np.uint8)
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

    def update_webcam_jpeg(self, raw_jpeg: bytes) -> None:
        if not raw_jpeg:
            return
        if HAS_OPENCV:
            arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return
        else:
            img = Image.open(io.BytesIO(raw_jpeg)).convert("RGB")
            bgr = np.array(img, dtype=np.uint8)[:, :, ::-1]

        with self._lock:
            self._webcam_bgr = bgr
            self._webcam_seq += 1
            self.source_mode = "webcam"
            self.source_label = "Live Webcam"

    def _close_video(self) -> None:
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        if self._video_path is not None:
            self._video_path.unlink(missing_ok=True)
            self._video_path = None

    def _compute_histogram(self, rgba: np.ndarray) -> dict[str, list[int]]:
        sample = rgba[::12, ::12, :3]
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

    def render_next_frame(self, phase_t: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any], bool]:
        assert (
            self._base_frame is not None
            and self._src_frame is not None
            and self._dst_frame is not None
            and self._mask_frame is not None
        )
        h, w, _ = self._base_frame.shape
        before_dirty = False

        if self.source_mode == "webcam" and self._webcam_bgr is not None:
            if self._webcam_seq != self._last_sent_webcam_seq:
                bgr = self._webcam_bgr
                if bgr.shape[1] != w or bgr.shape[0] != h:
                    if HAS_OPENCV:
                        # Fast bilinear resize into staging RGB
                        resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                    else:
                        resized = np.array(
                            Image.fromarray(bgr[:, :, ::-1]).resize((w, h), Image.Resampling.BILINEAR)
                        )[:, :, ::-1]
                else:
                    resized = bgr
                if HAS_OPENCV:
                    cv2.cvtColor(resized, cv2.COLOR_BGR2RGBA, dst=self._src_frame)
                else:
                    self._src_frame[:, :, :3] = resized[:, :, ::-1]
                    self._src_frame[:, :, 3] = 255
                self._last_sent_webcam_seq = self._webcam_seq
                before_dirty = True
        elif self.source_mode == "video" and self._video_cap is not None and not self.paused and HAS_OPENCV:
            ok, bgr = self._video_cap.read()
            if not ok:
                self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self._video_cap.read()
            if ok and bgr is not None:
                if bgr.shape[1] != w or bgr.shape[0] != h:
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA, dst=self._src_frame)
                before_dirty = True
        else:
            if self._last_before_version != self._source_version:
                np.copyto(self._src_frame, self._base_frame)
                self._last_before_version = self._source_version
                before_dirty = True
            # Tiny 4px subtle animated studio key-sweep without copying the full 33MB 4K buffer!
            if self.source_mode == "synthetic" and not self.paused:
                if self._prev_bar_slice is not None:
                    px0, px1 = self._prev_bar_slice
                    self._src_frame[:, px0:px1, :3] = self._base_frame[:, px0:px1, :3]
                bar_x = int(((math.sin(phase_t * 1.1) * 0.5 + 0.5) * 0.88 + 0.06) * w)
                x0 = max(0, bar_x - 2)
                x1 = min(w, bar_x + 2)
                self._src_frame[:, x0:x1, :3] = np.minimum(
                    255, self._base_frame[:, x0:x1, :3].astype(np.uint16) + 28
                ).astype(np.uint8)
                self._prev_bar_slice = (x0, x1)
                before_dirty = True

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
                        rgb = np.clip(
                            rgb.astype(np.float32) + sh * (rgb.astype(np.float32) - blur), 0, 255
                        ).astype(np.uint8)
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
            bg = (1.0 - self._mask_frame.astype(np.float32) / 255.0)[:, :, None] * 0.42
            overlay = self._dst_frame[:, :, :3].astype(np.float32)
            overlay[:, :, 0] = overlay[:, :, 0] * (1.0 - bg[:, :, 0]) + 240.0 * bg[:, :, 0]
            overlay[:, :, 1] = overlay[:, :, 1] * (1.0 - bg[:, :, 0]) + 56.0 * bg[:, :, 0]
            overlay[:, :, 2] = overlay[:, :, 2] * (1.0 - bg[:, :, 0]) + 96.0 * bg[:, :, 0]
            self._dst_frame[:, :, :3] = np.clip(overlay, 0, 255).astype(np.uint8)

        if self.include_histogram:
            telemetry["histogram"] = self._compute_histogram(self._dst_frame)

        return self._src_frame, self._dst_frame, telemetry, before_dirty

    def render_next_frame_packet(self, phase_t: float, force_before: bool = False) -> bytes:
        with self._lock:
            src, dst, tel, before_dirty = self.render_next_frame(phase_t)
            before_jpg = encode_preview_jpeg(src) if (before_dirty or force_before) else b""
            after_jpg = encode_preview_jpeg(dst)
        header = json.dumps(tel).encode("utf-8")
        return struct.pack("<II", len(header), len(before_jpg)) + header + before_jpg + after_jpg


def encode_preview_jpeg(rgba: np.ndarray, max_width: int = 1280) -> bytes:
    h, w, _ = rgba.shape
    # Fast strided subsampling (0.05ms vs full 4K cv2.resize!)
    stride = max(1, (w + max_width - 1) // max_width)
    rgb = rgba[::stride, ::stride, :3]
    if HAS_OPENCV:
        ok, enc = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            return enc.tobytes()
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=82)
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
        engine._webcam_bgr = None
        engine.custom_image_rgba = None
        engine.source_mode = "synthetic"
        engine.source_label = "Studio Portrait Scene"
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


@app.websocket("/ws/webcam")
async def webcam_ingest(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            raw = await ws.receive_bytes()
            await asyncio.to_thread(engine.update_webcam_jpeg, raw)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.websocket("/ws/stream")
async def stream_frames(ws: WebSocket) -> None:
    await ws.accept()
    t0 = time.perf_counter()
    disconnected = asyncio.Event()
    first_frame = True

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
            packet = await asyncio.to_thread(engine.render_next_frame_packet, phase, first_frame)
            first_frame = False
            if disconnected.is_set():
                break
            await ws.send_bytes(packet)
            # Zero-throttle yield when active; slow poll only when paused
            await asyncio.sleep(0.05 if engine.paused else 0.001)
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
