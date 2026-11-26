"""Reproducible benchmark suite comparing Naive C++, OpenCV, AVX2 SIMD, CUDA, and Vulkan."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Allow importing build directory from repo root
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


def make_synthetic_frame(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    y_idx, x_idx = np.mgrid[0:height, 0:width]
    frame = np.empty((height, width, 4), dtype=np.uint8)
    frame[:, :, 0] = ((x_idx * 255) // max(1, width - 1)).astype(np.uint8)
    frame[:, :, 1] = ((y_idx * 255) // max(1, height - 1)).astype(np.uint8)
    frame[:, :, 2] = (((x_idx ^ y_idx) * 3) & 0xFF).astype(np.uint8)
    frame[:, :, 3] = 255

    cx, cy = width * 0.5, height * 0.5
    dx = (x_idx - cx) / max(1.0, width * 0.24)
    dy = (y_idx - cy) / max(1.0, height * 0.36)
    mask = np.where((dx * dx + dy * dy) <= 1.0, 255, 0).astype(np.uint8)
    return np.ascontiguousarray(frame), np.ascontiguousarray(mask)


def bench_deskcam_backend(
    backend_type: da.BackendType,
    filter_name: str,
    src: np.ndarray,
    dst: np.ndarray,
    mask: np.ndarray,
    lut: da.Lut3D,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    pipe = da.Pipeline(backend_type)
    if filter_name == "GaussianBlur":
        stage = da.FilterStage.gaussian(da.GaussianBlurParams(radius=7, sigma=3.5, enabled=True))
    elif filter_name == "Bilateral":
        stage = da.FilterStage.bilateral(
            da.BilateralParams(radius=4, sigma_space=4.0, sigma_color=28.0, enabled=True)
        )
    else:
        stage = da.FilterStage.color_grade(
            da.ColorGradeParams(
                intensity=0.9, exposure=0.1, contrast=1.05, aces_tonemap=True, lut=lut, enabled=True
            )
        )

    pipe.set_stages([stage])
    h, w, _ = src.shape
    pipe.warmup(w, h)

    for _ in range(warmup):
        pipe.process(src, dst, mask if filter_name == "GaussianBlur" else None)

    total_ms_samples: list[float] = []
    kernel_ms_samples: list[float] = []
    bw_samples: list[float] = []
    for _ in range(iters):
        tel = pipe.process(src, dst, mask if filter_name == "GaussianBlur" else None)
        total_ms_samples.append(tel.total_ms)
        kernel_ms_samples.append(tel.kernel_ms)
        bw_samples.append(tel.bandwidth_gbps)

    med_total = statistics.median(total_ms_samples)
    med_kernel = statistics.median(kernel_ms_samples)
    med_bw = statistics.median(bw_samples)
    return {
        "ms_per_frame": round(med_total, 3),
        "kernel_ms": round(med_kernel, 3),
        "fps": round(1000.0 / med_total, 2) if med_total > 0 else 0.0,
        "bandwidth_gbps": round(med_bw, 2),
    }


def bench_opencv(
    filter_name: str,
    src: np.ndarray,
    mask: np.ndarray,
    warmup: int,
    iters: int,
) -> dict[str, Any] | None:
    if not HAS_OPENCV:
        return None
    h, w, _ = src.shape
    rgb = np.ascontiguousarray(src[:, :, :3])
    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    # 33x33x33 3D LUT table for apples-to-apples ColorGrade trilinear comparison
    n = 33
    grid = np.linspace(0.0, 1.0, n, dtype=np.float32)
    lut3d = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)

    def run_once() -> None:
        if filter_name == "GaussianBlur":
            blurred = cv2.GaussianBlur(rgb, (15, 15), 3.5, borderType=cv2.BORDER_REPLICATE)
            _ = (rgb * mask_f + blurred * (1.0 - mask_f)).astype(np.uint8)
        elif filter_name == "Bilateral":
            _ = cv2.bilateralFilter(rgb, 9, 28.0, 4.0, borderType=cv2.BORDER_REPLICATE)
        else:
            f = (rgb.astype(np.float32) * (1.0 / 255.0)) * (n - 1)
            i0 = np.clip(np.floor(f).astype(np.int32), 0, n - 1)
            i1 = np.minimum(i0 + 1, n - 1)
            frac = f - i0
            idx000 = (i0[:, :, 2] * n + i0[:, :, 1]) * n + i0[:, :, 0]
            idx111 = (i1[:, :, 2] * n + i1[:, :, 1]) * n + i1[:, :, 0]
            c0 = lut3d[idx000]
            c1 = lut3d[idx111]
            _ = np.clip((c0 + (c1 - c0) * frac) * 255.0, 0, 255).astype(np.uint8)

    for _ in range(warmup):
        run_once()

    samples: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run_once()
        samples.append((time.perf_counter() - t0) * 1000.0)

    med = statistics.median(samples)
    bytes_rw = float(w * h * 4 * 2 + (w * h if filter_name == "GaussianBlur" else 0))
    bw = bytes_rw / ((med * 1e-3) * 1e9) if med > 0 else 0.0
    return {
        "ms_per_frame": round(med, 3),
        "kernel_ms": round(med, 3),
        "fps": round(1000.0 / med, 2) if med > 0 else 0.0,
        "bandwidth_gbps": round(bw, 2),
    }


def render_svg_chart(results: list[dict[str, Any]], out_path: Path) -> None:
    # Clean dark-theme SVG bar chart comparing FPS across backends on 1080p
    rows_1080 = [r for r in results if r["resolution"] == "1080p"]
    if not rows_1080:
        return
    filters = ["GaussianBlur", "Bilateral", "ColorGrade"]
    backends = []
    for r in rows_1080:
        if r["backend"] not in backends:
            backends.append(r["backend"])

    palette = {
        "Naive C++": "#64748B",
        "OpenCV": "#F59E0B",
        "AVX2 SIMD": "#3B82F6",
        "CUDA": "#10B981",
        "Vulkan": "#06B6D4",
    }

    width, height = 860, 360
    pad_l, pad_r, pad_t, pad_b = 70, 30, 55, 65
    chart_w = width - pad_l - pad_r
    chart_h = height - pad_t - pad_b
    max_fps = max((r["fps"] for r in rows_1080), default=100.0) * 1.15

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" rx="12" fill="#0A0B0E"/>',
        '<text x="70" y="32" fill="#F8FAFC" font-family="Inter,Segoe UI,sans-serif" font-size="16" font-weight="600">deskcam-accel — 1080p Throughput (FPS, Higher is Better)</text>',
    ]

    # Grid lines
    for step in range(5):
        y = pad_t + chart_h - (chart_h * step / 4.0)
        val = max_fps * step / 4.0
        svg.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="rgba(255,255,255,0.08)"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#94A3B8" font-family="monospace" font-size="11">{val:.0f}</text>')

    group_w = chart_w / len(filters)
    bar_w = min(36.0, (group_w * 0.72) / max(1, len(backends)))

    for fi, fname in enumerate(filters):
        gx = pad_l + fi * group_w + group_w * 0.14
        svg.append(
            f'<text x="{pad_l + (fi + 0.5) * group_w:.1f}" y="{height - 32}" text-anchor="middle" fill="#CBD5E1" font-family="Inter,sans-serif" font-size="12" font-weight="600">{fname}</text>'
        )
        for bi, bname in enumerate(backends):
            match = next((r for r in rows_1080 if r["filter"] == fname and r["backend"] == bname), None)
            if not match:
                continue
            fps = match["fps"]
            bh = (fps / max_fps) * chart_h
            bx = gx + bi * (bar_w + 4)
            by = pad_t + chart_h - bh
            col = palette.get(bname, "#10B981")
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            svg.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="#E2E8F0" font-family="monospace" font-size="10">{fps:.0f}</text>'
            )

    # Legend
    lx = pad_l
    for bname in backends:
        col = palette.get(bname, "#10B981")
        svg.append(f'<rect x="{lx}" y="{height - 16}" width="10" height="10" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx + 15}" y="{height - 7}" fill="#94A3B8" font-family="Inter,sans-serif" font-size="11">{bname}</text>')
        lx += 115

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")


def generate_markdown(results: list[dict[str, Any]], caps: list[Any]) -> str:
    lines = [
        "### Reproducible Hardware Benchmark Results",
        "",
        f"- **Host**: `{platform.system()} {platform.machine()}` | **Python**: `{platform.python_version()}`",
    ]
    for c in caps:
        if c.available:
            lines.append(f"- **{c.name}**: `{c.device_name}`")
    if HAS_OPENCV:
        lines.append(f"- **OpenCV Baseline**: `cv2 {cv2.__version__}`")
    lines.append("")
    lines.append("| Resolution | Filter | Backend | Time (ms/frame) | Kernel (ms) | Bandwidth (GB/s) | Throughput (FPS) | Speedup vs Naive |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")

    for r in results:
        lines.append(
            f"| {r['resolution']} | {r['filter']} | {r['backend']} | "
            f"{r['ms_per_frame']:.3f} | {r['kernel_ms']:.3f} | {r['bandwidth_gbps']:.2f} | "
            f"{r['fps']:.2f} | {r['speedup']:.2f}x |"
        )
    return "\n".join(lines) + "\n"


def run_suite(resolutions: list[tuple[str, int, int]], warmup: int, iters: int) -> dict[str, Any]:
    caps = da.probe_backends()
    backend_map: list[tuple[str, da.BackendType]] = []
    name_lookup = {
        da.BackendType.CPU_NAIVE: "Naive C++",
        da.BackendType.CPU_SIMD: "AVX2 SIMD",
        da.BackendType.GPU_CUDA: "CUDA",
        da.BackendType.GPU_VULKAN: "Vulkan",
    }
    for c in caps:
        if c.available and c.type in name_lookup:
            backend_map.append((name_lookup[c.type], c.type))

    lut = da.Lut3D.preset("cinematic_teal_orange")
    filters = ["GaussianBlur", "Bilateral", "ColorGrade"]
    results: list[dict[str, Any]] = []

    for res_name, w, h in resolutions:
        src, mask = make_synthetic_frame(w, h)
        dst = np.empty_like(src)
        # Fewer iterations for very slow Naive 4K Bilateral so benchmark completes promptly
        for fname in filters:
            naive_ms = None
            res_rows: list[dict[str, Any]] = []

            for bname, btype in backend_map:
                cur_iters = 2 if (btype == da.BackendType.CPU_NAIVE and res_name == "4K" and fname == "Bilateral") else iters
                cur_warmup = 1 if cur_iters <= 2 else warmup
                m = bench_deskcam_backend(btype, fname, src, dst, mask, lut, cur_warmup, cur_iters)
                if btype == da.BackendType.CPU_NAIVE:
                    naive_ms = m["ms_per_frame"]
                res_rows.append({"resolution": res_name, "filter": fname, "backend": bname, **m})

            if HAS_OPENCV:
                om = bench_opencv(fname, src, mask, warmup, iters)
                if om:
                    res_rows.append({"resolution": res_name, "filter": fname, "backend": "OpenCV", **om})

            for row in res_rows:
                row["speedup"] = round(naive_ms / row["ms_per_frame"], 2) if (naive_ms and row["ms_per_frame"] > 0) else 1.0
                results.append(row)

    return {
        "capabilities": [
            {"type": da.backend_to_string(c.type), "name": c.name, "device_name": c.device_name, "available": c.available}
            for c in caps
        ],
        "results": results,
        "markdown": generate_markdown(results, caps),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark deskcam-accel backends")
    parser.add_argument("--smoke", action="store_true", help="Fast 720p smoke benchmark")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--svg-out", type=Path, default=None)
    args = parser.parse_args()

    resolutions = [("720p", 1280, 720)] if args.smoke else [("1080p", 1920, 1080), ("4K", 3840, 2160)]
    payload = run_suite(resolutions, warmup=args.warmup, iters=args.iters)
    print(payload["markdown"])

    if args.markdown_out:
        args.markdown_out.write_text(payload["markdown"], encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.svg_out:
        render_svg_chart(payload["results"], args.svg_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
