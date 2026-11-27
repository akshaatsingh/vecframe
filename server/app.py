"""FastAPI + WebSocket real-time bridge for deskcam-accel / vecframe Studio."""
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
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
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


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blend_layer(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    lr: np.ndarray | float,
    lg: np.ndarray | float,
    lb: np.ndarray | float,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inv = 1.0 - alpha
    return r * inv + lr * alpha, g * inv + lg * alpha, b * inv + lb * alpha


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
    demo_scene: str = "portrait"  # "portrait" | "loft" | "calibration"
    stages: list[FilterStagePayload] = []


class StudioEngineState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake_event = threading.Event()
        self.caps = da.probe_backends()
        self.best_backend = da.select_best_backend()
        self.active_backend_key = da.backend_to_string(self.best_backend)
        self.resolution_key = "1080p"
        self.paused = False
        self.mask_mode = "portrait"
        self.mask_scale = 1.0
        self.show_mask_overlay = False
        self.include_histogram = True
        self.demo_scene = "portrait"
        self.source_mode = "synthetic"  # "synthetic" | "image" | "video" | "webcam"
        self.source_label = "Studio Lens"

        self.custom_image_rgba: np.ndarray | None = None
        self._video_cap: Any = None
        self._video_path: Path | None = None
        self._webcam_bgr: np.ndarray | None = None
        self._webcam_seq: int = 0
        self._last_sent_webcam_seq: int = -1
        self._webcam_last_ts: float = 0.0
        self._webcam_fps: float = 0.0

        self._source_version: int = 0
        self._last_before_version: int = -1
        self._config_version: int = 0
        self._last_rendered_config: int = -1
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

        y_idx = np.linspace(0.0, float(h - 1), h, dtype=np.float32)[:, None]
        x_idx = np.linspace(0.0, float(w - 1), w, dtype=np.float32)[None, :]
        scale = max(0.4, min(2.0, float(self.mask_scale)))
        if self.mask_mode == "spotlight":
            dx = (x_idx - w * 0.5) / (w * 0.24 * scale)
            dy = (y_idx - h * 0.5) / (h * 0.34 * scale)
            dist = np.sqrt(dx * dx + dy * dy)
            alpha = np.clip((1.10 - dist) / 0.20, 0.0, 1.0)
            self._mask_frame = np.ascontiguousarray((alpha * 255.0).astype(np.uint8))
            return

        nx = (x_idx / w - 0.5) / scale
        ny = y_idx / h
        if self.demo_scene == "loft":
            # Desk camera / foreground monitor & lamp mask
            d_mon = np.maximum(np.abs(nx) / 0.22, np.abs(ny - 0.56) / 0.24)
            alpha = np.clip((1.04 - d_mon) / 0.08, 0.0, 1.0)
        else:
            # Foreground cinema camera body + lens + desk slate silhouette mask
            cam_body = np.maximum(np.abs(nx) / 0.19, np.abs(ny - 0.56) / 0.23)
            lens_barrel = np.sqrt((nx / 0.14) ** 2 + ((ny - 0.53) / 0.24) ** 2)
            dist = np.minimum(cam_body, lens_barrel)
            alpha = np.clip((1.06 - dist) / 0.08, 0.0, 1.0)
        self._mask_frame = np.ascontiguousarray((alpha * 255.0).astype(np.uint8))

    def _ensure_resolution(self, res_key: str) -> None:
        if res_key not in RESOLUTIONS:
            res_key = "1080p"
        self.resolution_key = res_key
        w, h = RESOLUTIONS[res_key]
        if self._buffers_res == (w, h) and self._src_frame is not None:
            return

        self._buffers_res = (w, h)
        self._base_frame = self._build_studio_scene(w, h)
        self._src_frame = da.alloc_pinned(h, w)
        self._dst_frame = da.alloc_pinned(h, w)
        np.copyto(self._src_frame, self._base_frame)
        self._prev_bar_slice = None
        self._source_version += 1
        self._rebuild_mask(w, h)

        if self.active_backend_key != "opencv":
            self.pipeline.warmup(w, h)

    def _build_studio_scene(self, w: int, h: int) -> np.ndarray:
        if self.custom_image_rgba is not None:
            img = Image.fromarray(self.custom_image_rgba, mode="RGBA").resize(
                (w, h), Image.Resampling.BILINEAR
            )
            return np.ascontiguousarray(np.array(img, dtype=np.uint8))

        # Render at up to 1080p for crisp AA math and upscale cleanly when 4K, OR compute directly
        # for razor-sharp edges at native resolution. All SDF shapes use smoothstep AA!
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        aspect = float(w) / float(h)
        rng = np.random.default_rng(7)

        if self.demo_scene == "calibration":
            # Pro Broadcast Color & Resolution Calibration Chart
            r = np.full((h, w), 22.0, dtype=np.float32) + 12.0 * (1.0 - y)
            g = np.full((h, w), 24.0, dtype=np.float32) + 14.0 * (1.0 - y)
            b = np.full((h, w), 29.0, dtype=np.float32) + 18.0 * (1.0 - y)

            # Fine concentric Siemens star & zone plate in background for sharpness/blur inspection
            dx = (x - 0.5) * aspect
            dy = y - 0.5
            rad = np.sqrt(dx * dx + dy * dy)
            ang = np.arctan2(dy, dx)
            rings = 0.5 + 0.5 * np.cos(rad * 150.0) * np.cos(ang * 24.0)
            in_plate = 1.0 - _smoothstep(0.38, 0.385, rad)
            r, g, b = _blend_layer(r, g, b, 34.0 + rings * 95.0, 38.0 + rings * 102.0, 46.0 + rings * 115.0, in_plate * 0.55)

            # Smooth skin-tone & chromatic gradient sphere in center
            sph_d = np.sqrt(((x - 0.5) * aspect / 0.34) ** 2 + ((y - 0.48) / 0.34) ** 2)
            sph_alpha = 1.0 - _smoothstep(0.985, 1.005, sph_d)
            nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, sph_d * sph_d)))
            key = np.clip(-0.5 * (x - 0.5) * aspect / 0.34 - 0.45 * (y - 0.48) / 0.34 + 0.75 * nz, 0.14, 1.0)
            spec = np.exp(-((x - 0.44) ** 2 * aspect * aspect + (y - 0.37) ** 2) / 0.003) * 85.0
            sr = 224.0 * key + spec + rng.normal(0.0, 4.5, (h, w)).astype(np.float32)
            sg = 168.0 * key + spec * 0.95 + rng.normal(0.0, 3.8, (h, w)).astype(np.float32)
            sb = 142.0 * key + spec * 0.90 + rng.normal(0.0, 3.5, (h, w)).astype(np.float32)
            r, g, b = _blend_layer(r, g, b, sr, sg, sb, sph_alpha)

            # 24-patch ColorChecker style matrix across bottom
            palette = [
                (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
                (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
                (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
                (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 53),
            ]
            for idx, (pr, pg, pb) in enumerate(palette):
                row_i, col_i = divmod(idx, 12)
                px0, px1 = 0.14 + col_i * 0.061, 0.194 + col_i * 0.061
                py0, py1 = 0.78 + row_i * 0.085, 0.850 + row_i * 0.085
                box_a = (_smoothstep(px0, px0 + 0.002, x) * (1.0 - _smoothstep(px1 - 0.002, px1, x))) * (
                    _smoothstep(py0, py0 + 0.003, y) * (1.0 - _smoothstep(py1 - 0.003, py1, y))
                )
                r, g, b = _blend_layer(r, g, b, float(pr), float(pg), float(pb), box_a)

            out = np.empty((h, w, 4), dtype=np.uint8)
            out[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
            out[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
            out[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
            out[:, :, 3] = 255
            return np.ascontiguousarray(out)

        if self.demo_scene == "loft":
            # Architectural Studio Loft & Brushed-Metal Cinema Monitor Scene
            r = 16.0 + 26.0 * (1.0 - y) + 22.0 * np.exp(-((x - 0.22) ** 2 + (y - 0.28) ** 2) * 5.0)
            g = 20.0 + 28.0 * (1.0 - y) + 26.0 * np.exp(-((x - 0.22) ** 2 + (y - 0.28) ** 2) * 5.0)
            b = 28.0 + 38.0 * (1.0 - y) + 40.0 * np.exp(-((x - 0.22) ** 2 + (y - 0.28) ** 2) * 5.0)

            # Warm pendant lights & city bokeh
            for ox, oy, rad, col in [
                (0.18, 0.22, 0.036, (255, 175, 90)),
                (0.32, 0.16, 0.024, (110, 200, 255)),
                (0.78, 0.24, 0.045, (255, 140, 75)),
                (0.86, 0.40, 0.028, (90, 220, 240)),
                (0.68, 0.34, 0.022, (255, 205, 130)),
            ]:
                d2 = ((x - ox) * aspect) ** 2 + (y - oy) ** 2
                w_orb = np.clip(1.0 - d2 / (rad * rad), 0.0, 1.0) ** 0.75 + np.exp(-d2 / (rad * rad * 7.0)) * 0.45
                r = np.clip(r + w_orb * col[0], 0, 255)
                g = np.clip(g + w_orb * col[1], 0, 255)
                b = np.clip(b + w_orb * col[2], 0, 255)

            # Foreground brushed walnut desk
            desk_a = _smoothstep(0.755, 0.765, y)
            grain = np.sin(y * 190.0 + np.sin(x * 16.0) * 1.5) * 4.5
            r, g, b = _blend_layer(r, g, b, 48.0 + grain, 34.0 + grain * 0.7, 26.0 + grain * 0.5, desk_a)

            # Studio Reference Display in center foreground
            mon_outer = (
                _smoothstep(0.28, 0.284, x) * (1.0 - _smoothstep(0.716, 0.72, x))
                * _smoothstep(0.30, 0.305, y) * (1.0 - _smoothstep(0.785, 0.79, y))
            )
            mon_inner = (
                _smoothstep(0.295, 0.298, x) * (1.0 - _smoothstep(0.702, 0.705, x))
                * _smoothstep(0.32, 0.325, y) * (1.0 - _smoothstep(0.76, 0.765, y))
            )
            r, g, b = _blend_layer(r, g, b, 28.0, 30.0, 36.0, mon_outer)
            scr_u = np.clip((x - 0.295) / 0.41, 0.0, 1.0)
            scr_v = np.clip((y - 0.32) / 0.44, 0.0, 1.0)
            scr_r = 35.0 + 185.0 * np.exp(-((scr_u - 0.32) ** 2 + (scr_v - 0.45) ** 2) * 8.0) + 45.0 * scr_u
            scr_g = 48.0 + 115.0 * np.exp(-((scr_u - 0.65) ** 2 + (scr_v - 0.38) ** 2) * 6.0) + 30.0 * (1.0 - scr_v)
            scr_b = 72.0 + 145.0 * np.exp(-((scr_u - 0.68) ** 2 + (scr_v - 0.52) ** 2) * 5.0)
            r, g, b = _blend_layer(r, g, b, scr_r, scr_g, scr_b, mon_inner)

            out = np.empty((h, w, 4), dtype=np.uint8)
            out[:, :, 0] = np.clip(r, 0, 255).astype(np.uint8)
            out[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)
            out[:, :, 2] = np.clip(b, 0, 255).astype(np.uint8)
            out[:, :, 3] = 255
            return np.ascontiguousarray(out)

        # Default "portrait" -> Cinema Prime Lens & Studio Desk Still-Life (photoreal-inspired AA)
        # Warm tungsten & cool slate studio room with architectural slats, window blinds, & bokeh
        r = np.broadcast_to(14.0 + 16.0 * (1.0 - y), (h, w)).copy()
        g = np.broadcast_to(17.0 + 19.0 * (1.0 - y), (h, w)).copy()
        b = np.broadcast_to(24.0 + 28.0 * (1.0 - y), (h, w)).copy()

        # Left cool studio window blinds & atmospheric volumetric beam
        win_mask = (1.0 - _smoothstep(0.34, 0.42, x)) * (1.0 - _smoothstep(0.68, 0.74, y))
        slats = np.clip(0.5 + 0.5 * np.sin(y * 52.0), 0.0, 1.0) ** 1.35
        win_falloff = np.exp(-((x - 0.15) ** 2) * 14.0)
        r += win_mask * slats * win_falloff * 44.0
        g += win_mask * slats * win_falloff * 74.0
        b += win_mask * slats * win_falloff * 118.0

        # Right acoustic wood slats
        slat_mask = _smoothstep(0.58, 0.62, x) * (1.0 - _smoothstep(0.72, 0.76, y))
        slat_rib = 0.5 + 0.5 * np.sin(x * 210.0)
        r = r + slat_mask * (12.0 + slat_rib * 24.0)
        g = g + slat_mask * (8.0 + slat_rib * 16.0)
        b = b + slat_mask * (5.0 + slat_rib * 10.0)

        # Background practical studio bokeh orbs (creamy optical bokeh under Gaussian blur!)
        for ox, oy, rad, col, strength in [
            (0.15, 0.24, 0.044, (255, 165, 72), 0.95),
            (0.24, 0.40, 0.025, (255, 205, 130), 0.72),
            (0.10, 0.54, 0.028, (72, 185, 255), 0.82),
            (0.82, 0.25, 0.052, (255, 140, 65), 0.95),
            (0.89, 0.43, 0.030, (86, 212, 240), 0.80),
            (0.74, 0.56, 0.022, (255, 185, 105), 0.68),
            (0.85, 0.65, 0.034, (255, 115, 85), 0.62),
        ]:
            d2 = ((x - ox) * aspect) ** 2 + (y - oy) ** 2
            core = np.clip(1.0 - d2 / (rad * rad), 0.0, 1.0) ** 0.78
            halo = np.exp(-d2 / (rad * rad * 6.5)) * 0.42
            w_orb = (core + halo) * strength
            r = np.clip(r + w_orb * col[0], 0, 255)
            g = np.clip(g + w_orb * col[1], 0, 255)
            b = np.clip(b + w_orb * col[2], 0, 255)

        # Brushed dark walnut studio desk plane with soft contact shadow
        desk_a = _smoothstep(0.735, 0.745, y)
        desk_grad = np.clip((y - 0.74) / 0.26, 0.0, 1.0)
        wood = np.sin(y * 165.0 + np.sin(x * 14.0) * 1.6) * 3.8 + rng.normal(0.0, 1.8, (h, w)).astype(np.float32)
        dr = 38.0 + 18.0 * (1.0 - desk_grad) + wood
        dg = 30.0 + 13.0 * (1.0 - desk_grad) + wood * 0.75
        db = 28.0 + 12.0 * (1.0 - desk_grad) + wood * 0.6
        # Soft contact shadow under cinema camera
        cam_shadow = np.exp(-(((x - 0.5) / 0.18) ** 2 + ((y - 0.785) / 0.035) ** 2)) * 0.65
        dr *= 1.0 - cam_shadow
        dg *= 1.0 - cam_shadow
        db *= 1.0 - cam_shadow
        r, g, b = _blend_layer(r, g, b, dr, dg, db, desk_a)

        # Foreground Anamorphic Cinema Camera Body (chamfered anodized aluminum)
        nx = x - 0.5
        ny = y - 0.53
        body_d = np.maximum(np.abs(nx) / 0.165, np.abs(ny - 0.02) / 0.195)
        body_a = 1.0 - _smoothstep(0.98, 1.01, body_d)
        body_bevel = np.clip(1.0 - np.maximum(0.0, body_d - 0.88) / 0.12, 0.35, 1.0)
        metal_grain = rng.normal(0.0, 3.2, (h, w)).astype(np.float32)
        key_grad = np.clip(0.72 - 0.85 * nx - 0.65 * ny, 0.25, 1.2)
        br = 34.0 * key_grad * body_bevel + metal_grain
        bg_c = 37.0 * key_grad * body_bevel + metal_grain
        bb = 44.0 * key_grad * body_bevel + metal_grain
        # Top handle & red cinema tally light
        tally_d = np.sqrt(((nx - 0.115) * aspect / 0.015) ** 2 + ((ny + 0.13) / 0.015) ** 2)
        tally_a = 1.0 - _smoothstep(0.8, 1.1, tally_d)
        br, bg_c, bb = _blend_layer(br, bg_c, bb, 240.0, 52.0, 58.0, tally_a)
        r, g, b = _blend_layer(r, g, b, br, bg_c, bb, body_a)

        # Precision Multi-Ring Cinema Prime Lens (center focal subject!)
        lr = np.sqrt((nx * aspect) ** 2 + ny ** 2)
        ang = np.arctan2(ny, nx * aspect)
        # Outer knurled focus barrel
        barrel_a = 1.0 - _smoothstep(0.228, 0.233, lr)
        knurl = np.sin(ang * 90.0) * 8.0 * _smoothstep(0.185, 0.192, lr) * (1.0 - _smoothstep(0.222, 0.228, lr))
        ring_spec = (0.55 + 0.45 * np.cos(ang + 0.8)) * 28.0
        bar_r = 26.0 + ring_spec + knurl + metal_grain * 0.7
        bar_g = 28.0 + ring_spec + knurl + metal_grain * 0.7
        bar_b = 34.0 + ring_spec * 1.15 + knurl + metal_grain * 0.7
        # Subtle cyan/emerald cinema lens markings ring
        accent_ring = _smoothstep(0.172, 0.175, lr) * (1.0 - _smoothstep(0.178, 0.181, lr))
        bar_r, bar_g, bar_b = _blend_layer(bar_r, bar_g, bar_b, 48.0, 196.0, 142.0, accent_ring * 0.85)
        r, g, b = _blend_layer(r, g, b, bar_r, bar_g, bar_b, barrel_a)

        # Inner stepped aperture bezel + multi-coated optical glass element
        glass_r = lr / 0.148
        glass_a = 1.0 - _smoothstep(0.985, 1.01, glass_r)
        # Multi-coating iridescent reflection (teal/magenta/amber optical flares)
        coat_1 = np.exp(-((nx * aspect + 0.045) ** 2 + (ny + 0.045) ** 2) / 0.0045)
        coat_2 = np.exp(-((nx * aspect - 0.052) ** 2 + (ny - 0.042) ** 2) / 0.0065)
        coat_3 = np.exp(-((nx * aspect - 0.015) ** 2 + (ny + 0.068) ** 2) / 0.0020)
        iris_ring = _smoothstep(0.42, 0.45, glass_r) * (1.0 - _smoothstep(0.48, 0.51, glass_r))
        gr = 10.0 + coat_1 * 48.0 + coat_2 * 135.0 + coat_3 * 220.0 + iris_ring * 24.0
        gg = 14.0 + coat_1 * 175.0 + coat_2 * 64.0 + coat_3 * 210.0 + iris_ring * 28.0
        gb = 22.0 + coat_1 * 195.0 + coat_2 * 185.0 + coat_3 * 245.0 + iris_ring * 34.0
        r, g, b = _blend_layer(r, g, b, gr, gg, gb, glass_a)

        # Compact studio color calibration card on lower-right walnut desk
        swatches = [(214, 66, 62), (236, 158, 56), (72, 188, 126), (54, 162, 220), (158, 102, 218), (236, 238, 242)]
        for idx, (sr_c, sg_c, sb_c) in enumerate(swatches):
            sx0, sx1 = 0.76 + idx * 0.032, 0.788 + idx * 0.032
            sw_a = (_smoothstep(sx0, sx0 + 0.002, x) * (1.0 - _smoothstep(sx1 - 0.002, sx1, x))) * (
                _smoothstep(0.87, 0.874, y) * (1.0 - _smoothstep(0.922, 0.926, y))
            )
            r, g, b = _blend_layer(r, g, b, float(sr_c), float(sg_c), float(sb_c), sw_a)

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

            scene_changed = cfg.demo_scene != self.demo_scene
            if cfg.demo_scene in ("portrait", "loft", "calibration"):
                self.demo_scene = cfg.demo_scene

            mask_changed = (cfg.mask_mode != self.mask_mode) or (
                abs(cfg.mask_scale - self.mask_scale) > 1e-4
            ) or scene_changed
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
            if scene_changed and self.source_mode == "synthetic":
                self._buffers_res = (0, 0)
            self._ensure_resolution(cfg.resolution)
            if mask_changed:
                w, h = RESOLUTIONS[self.resolution_key]
                self._rebuild_mask(w, h)
            self._config_version += 1
        self._wake_event.set()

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

        now = time.perf_counter()
        with self._lock:
            self._webcam_bgr = bgr
            self._webcam_seq += 1
            if self._webcam_last_ts > 0.0:
                dt = now - self._webcam_last_ts
                if dt > 0.001:
                    inst_fps = 1.0 / dt
                    self._webcam_fps = (
                        inst_fps if self._webcam_fps <= 0 else (self._webcam_fps * 0.75 + inst_fps * 0.25)
                    )
            self._webcam_last_ts = now
            self.source_mode = "webcam"
            self.source_label = "Live Webcam"
        self._wake_event.set()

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

    def has_pending_work(self) -> bool:
        with self._lock:
            if self._config_version != self._last_rendered_config:
                return True
            if self.paused:
                return False
            if self.source_mode == "webcam":
                return self._webcam_seq != self._last_sent_webcam_seq
            if self.source_mode == "video":
                return True
            if self.source_mode == "synthetic":
                return True
            return self._last_before_version != self._source_version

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
            if self.source_mode == "synthetic" and not self.paused:
                if self._prev_bar_slice is not None:
                    px0, px1 = self._prev_bar_slice
                    self._src_frame[:, px0:px1, :3] = self._base_frame[:, px0:px1, :3]
                bar_x = int(((math.sin(phase_t * 1.1) * 0.5 + 0.5) * 0.88 + 0.06) * w)
                x0 = max(0, bar_x - 1)
                x1 = min(w, bar_x + 2)
                self._src_frame[:, x0:x1, :3] = np.minimum(
                    255, self._base_frame[:, x0:x1, :3].astype(np.uint16) + 24
                ).astype(np.uint8)
                self._prev_bar_slice = (x0, x1)
                before_dirty = True

        self._last_rendered_config = self._config_version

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
                "webcam_fps": round(self._webcam_fps, 1) if self.source_mode == "webcam" else 0.0,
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
                "webcam_fps": round(self._webcam_fps, 1) if self.source_mode == "webcam" else 0.0,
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
            # In webcam mode, cap preview JPEG width at 960px for ultra-low latency (<2ms encode)
            max_w = 960 if self.source_mode == "webcam" else 1280
            q = 76 if self.source_mode == "webcam" else 84
            before_jpg = encode_preview_jpeg(src, max_w, q) if (before_dirty or force_before) else b""
            after_jpg = encode_preview_jpeg(dst, max_w, q)
        header = json.dumps(tel).encode("utf-8")
        return struct.pack("<II", len(header), len(before_jpg)) + header + before_jpg + after_jpg


def encode_preview_jpeg(rgba: np.ndarray, max_width: int = 1280, quality: int = 84) -> bytes:
    h, w, _ = rgba.shape
    stride = max(1, (w + max_width - 1) // max_width)
    rgb = rgba[::stride, ::stride, :3]
    if HAS_OPENCV:
        ok, enc = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            return enc.tobytes()
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


app = FastAPI(title="vecframe // deskcam Studio")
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
        "demo_scene": engine.demo_scene,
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
            engine._config_version += 1
        engine._wake_event.set()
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
            engine._config_version += 1
            engine._wake_event.set()
            return {"ok": True, "mode": "video", "label": engine.source_label}

        engine._close_video()
        img = Image.open(io.BytesIO(raw)).convert("RGBA")
        engine.custom_image_rgba = np.ascontiguousarray(np.array(img, dtype=np.uint8))
        engine.source_mode = "image"
        engine.source_label = file.filename or "Uploaded Image"
        engine._buffers_res = (0, 0)
        engine._ensure_resolution(engine.resolution_key)
        engine._config_version += 1
    engine._wake_event.set()
    return {"ok": True, "mode": "image", "width": img.width, "height": img.height}


@app.post("/api/reset-pattern")
def reset_pattern(scene: str = "portrait") -> dict[str, Any]:
    with engine._lock:
        engine._close_video()
        engine._webcam_bgr = None
        engine.custom_image_rgba = None
        if scene in ("portrait", "loft", "calibration"):
            engine.demo_scene = scene
        engine.source_mode = "synthetic"
        engine.source_label = (
            "Studio Lens"
            if engine.demo_scene == "portrait"
            else ("Loft & Display" if engine.demo_scene == "loft" else "Calibration Chart")
        )
        engine._buffers_res = (0, 0)
        engine._ensure_resolution(engine.resolution_key)
        engine._config_version += 1
    engine._wake_event.set()
    return {"ok": True, "demo_scene": engine.demo_scene, "source_label": engine.source_label}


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
            # Wait cleanly until either a new webcam frame arrives, config changes, or 16ms ticks
            if not first_frame and not engine.has_pending_work():
                await asyncio.sleep(0.012)
                continue

            phase = time.perf_counter() - t0
            packet = await asyncio.to_thread(engine.render_next_frame_packet, phase, first_frame)
            first_frame = False
            if disconnected.is_set():
                break
            await ws.send_bytes(packet)

            # In synthetic/video mode, pace JPEG preview cleanly at ~60Hz so browser stays silky-smooth
            # without flooding TCP, while webcam mode wakes immediately on next camera frame!
            if engine.source_mode == "webcam":
                await asyncio.sleep(0.001)
            elif engine.paused:
                await asyncio.sleep(0.04)
            else:
                await asyncio.sleep(0.016)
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
else:

    @app.get("/", response_class=HTMLResponse)
    def serve_fallback_index() -> HTMLResponse:
        return HTMLResponse(
            "<!doctype html><html><head><title>vecframe Studio</title></head>"
            "<body style='background:#090A0D;color:#E5E7EB;font-family:system-ui;padding:2rem'>"
            "<h1>vecframe Studio API is running</h1>"
            "<p>Build the frontend bundle with <code>cd ui &amp;&amp; npm install &amp;&amp; npm run build</code>.</p>"
            "</body></html>"
        )
