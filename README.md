<div align="center">
  <img src="docs/images/logo.svg" width="64" height="64" alt="vecframe prism logo" />
  <h1>vecframe (<code>deskcam-accel</code>)</h1>
  <p><strong>Hand-Engineered C++20 · AVX2+FMA+OpenMP · NVIDIA CUDA · Vulkan Compute</strong><br/>Real-time video &amp; image filter acceleration engine with zero-copy <code>pybind11</code> NumPy bindings and an interactive Control &amp; Profiler Studio UI.</p>
  <p>
    <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-blue?style=flat-square" />
    <img alt="CUDA" src="https://img.shields.io/badge/CUDA-Shared%20Mem%20%2B%20Tex3D-76B900?style=flat-square" />
    <img alt="AVX2" src="https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA%20%2B%20OpenMP-0071C5?style=flat-square" />
    <img alt="Vulkan" src="https://img.shields.io/badge/Vulkan-Compute%20SPIR--V-AC162C?style=flat-square" />
    <img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-10B981?style=flat-square" />
  </p>
</div>

---

Every core filter kernel is written from scratch to demonstrate memory coalescing, 2D shared-memory apron/halo tiling, vector intrinsics, hardware 3D texture interpolation, and zero-copy host/device buffer passing across the C++/Python boundary (**no OpenCV wrappers inside any core backend**; `cv2` is used strictly as an external benchmark baseline and optional video decoder).

## Studio UI Showcase

| Control & Profiler Studio (CUDA @ 1080p · RAW / GRADED Split Curtain) |
|:---:|
| ![vecframe Studio Overview](docs/images/studio-overview.png) |

| 4K Pipeline Telemetry & Scopes (`Blur & Detail` + `Scopes & Timing`) | Live Multi-Backend Benchmark Runner (`1080p` / `4K` + Markdown Export) |
|:---:|:---:|
| ![vecframe 4K Scopes and Blur Inspector](docs/images/studio-scopes-4k.png) | ![vecframe Benchmark Table Drawer](docs/images/studio-benchmarks.png) |

---

## What It Does & How Each Component Works

### 1. Four-Stage Real-Time Filter Pipeline ([architecture deep dive](docs/ARCHITECTURE.md))

| Stage | Algorithm & Math | Naive C++ Reference | AVX2 + FMA + OpenMP | NVIDIA CUDA | Vulkan Compute |
|---|---|---|---|---|---|
| **Background Blur** | Mask-aware 2-pass separable Gaussian (up to `31×31`, `radius <= 15`) | Scalar horizontal + vertical clamp-to-edge convolution + alpha mask blend | 32B-aligned planar float buffers (`planar_r_/g_/b_`), `_mm256_fmadd_ps` 8-px accumulators + `pack_rgb_with_alpha` | `__constant__` weights, `gaussian_horiz_kernel` (`32×8` shared apron tile) & `gaussian_vert_mask_kernel` (`16×16` tile) | `gaussian_horiz.comp` & `gaussian_vert.comp` SPIR-V shaders + push constants |
| **Edge-Aware Bilateral** | Spatial Gaussian × RGB Euclidean range preservation | Nested spatial/range `std::exp` reference oracle | Degree-5 minimax polynomial **`avx2_exp_neg_ps`** w/ IEEE exponent shift | Templated **`bilateral_tiled_kernel<R>`** (`16×16` shared tile + halo + bank-conflict padding + `__ldg` + `__expf`) | `bilateral.comp` SPIR-V compute shader over SSBOs |
| **3D LUT Color & Tone** | `.cube` 3D LUT trilinear interpolation + EV, contrast, saturation, warmth, ACES curve | Scalar 8-corner lattice lookup + linear interpolation | Vectorized index arithmetic + **`_mm256_i32gather_ps`** across 8 pixels | Hardware **`cudaTextureObject_t`** (`tex3D<float4>`, linear hardware filtering) via **`color_grade_tex3d_kernel`** | `color_grade.comp` SPIR-V shader w/ trilinear LUT SSBO |
| **Detail & Optics Enhance** | 3×3 unsharp sharpening + smooth radial lens vignette | Scalar 4-neighbor sharpening kernel + radial falloff | SIMD 8-wide unsharp difference + vignette falloff | Coalesced kernel pass with fast reciprocal square falloff | `enhance.comp` SPIR-V compute pass |

### 2. Zero-Copy Memory & Multi-Backend Architecture

- **Unified `FrameView` / `MaskView` (`include/deskcam_accel/buffer.hpp`)**: Stride-aware descriptors for `RGBA8`/`BGRA8` frames across `HOST`, `PINNED`, and `DEVICE` memory spaces, supporting arbitrary row padding and odd resolutions.
- **Zero-Copy Python Buffer Protocol (`src/bindings/python_module.cpp`)**: Accepts `(H, W, 4)` `uint8` NumPy arrays via `py::buffer_info` without copying host buffers, allocates page-locked arrays via `da.alloc_pinned(h, w)` (`cudaHostAlloc`), auto-detects pinned memory on CUDA with `cudaPointerGetAttributes`, and releases the GIL (`py::gil_scoped_release`) during native execution.
- **Dual-Stream CUDA & Timestamp Profiling (`src/gpu_cuda/`, `src/gpu_vulkan/`, `include/deskcam_accel/profiler.hpp`)**: Overlaps transfers and compute via 2 non-blocking CUDA streams; measures exact `H2D`, `Kernel`, and `D2H` durations via `cudaEventElapsedTime`, Vulkan `vkCmdWriteTimestamp`, and `std::chrono::steady_clock`, reporting achieved bandwidth `(bytes_read + bytes_written) / (kernel_time_sec * 1e9)` in GB/s.

### 3. FastAPI Binary WebSocket Bridge & `vecframe` Studio (`server/`, `ui/`)

- **Low-Latency Binary Streaming (`/ws/stream` & `/ws/webcam`)**: Sends `[header_len][before_len][telemetry JSON + 64-bin RGB histogram][optional before JPEG][after JPEG]` binary frames directly from pinned output buffers, reusing previous `RAW` bitmaps when unmodified and capturing webcam frames via `requestVideoFrameCallback`.
- **Interactive Studio Features**: Instant backend switching (`1`-`5` hotkeys), `720p`/`1080p`/`4K` switching, draggable `Before/After` Split Curtain & `Compare` view, 3 synthetic test scenes (`Studio Lens`, `Loft`, `Calibration Chart`) + photo/video/custom `.cube` LUT uploads, drag-and-drop filter stage reordering, live `RGB Parade` / `Luma` waveform scopes, PNG snapshot & `.webm` clip recording, and an interactive multi-backend Benchmark Drawer with Markdown export.

---

## Easy Installation & Quickstart

### Option 1: One-Command Local Setup & Studio Launch (Ubuntu / Debian / WSL2 / macOS)

```bash
git clone https://github.com/akshaatsingh/vecframe.git
cd vecframe

# Install OS build tools, Vulkan drivers, glslangValidator, Node 20+, and Python deps:
chmod +x scripts/install_deps.sh scripts/run.sh
./scripts/install_deps.sh

# Compile shaders, build C++20/AVX2/CUDA/Vulkan engine + Studio UI, and launch http://localhost:8000:
./scripts/run.sh --rebuild-ui
```

> **Windows users**: Run inside **WSL2 (Ubuntu 24.04)** with GPU pass-through (`wsl --install`) or use **Docker (Option 3)** below. CUDA support is enabled automatically whenever `nvcc` is present on `PATH`.

### Option 2: Install Python Extension via `pip`

```bash
# Requires CMake >= 3.22, Ninja/Make, C++20 compiler, and glslangValidator
pip install -r requirements.txt
pip install -e .
```

Minimal zero-copy Python usage after building or installing:

```python
import numpy as np
import deskcam_accel as da

# Allocate page-locked (cudaHostAlloc) RGBA8 buffers for zero-staging CUDA transfers
src = da.alloc_pinned(1080, 1920)
dst = da.alloc_pinned(1080, 1920)
src[:] = 128

pipe = da.Pipeline(da.select_best_backend())  # Auto-picks CUDA -> Vulkan -> AVX2 -> Naive
pipe.set_stages([
    da.FilterStage.gaussian(da.GaussianBlurParams(radius=8, sigma=4.0)),
    da.FilterStage.bilateral(da.BilateralParams(radius=3, sigma_space=3.5, sigma_color=24.0)),
    da.FilterStage.color_grade(da.ColorGradeParams(lut=da.Lut3D.preset("cinematic_teal_orange"))),
])
pipe.warmup(1920, 1080)

# Zero host allocations, GIL released during native compute:
tel = pipe.process(src, dst)
print(f"{da.backend_to_string(tel.backend)}: {tel.fps:.1f} FPS ({tel.bandwidth_gbps:.1f} GB/s)")
```

### Option 3: Docker (Zero Local Build Dependencies)

```bash
# CPU profile (AVX2 + Vulkan Compute fallback)
docker compose --profile cpu up --build

# NVIDIA GPU profile (requires NVIDIA Container Toolkit)
docker compose --profile gpu up --build
```

Then open **`http://localhost:8000`**.

### Studio Keyboard Shortcuts

| Key | Action | Key | Action |
|---|---|---|---|
| `Space` | Play / Pause stream | `B` | Toggle Raw vs Graded Split Curtain |
| `1` – `5` | Switch backend (`Naive`, `OpenCV`, `AVX2`, `CUDA`, `Vulkan`) | `G` / `H` | Toggle Framing Grid / Telemetry HUD |
| `S` | Save PNG Snapshot | `?` | Open Keyboard Shortcuts & Guide |

---

## Reproducible Hardware Benchmark Results

Generated automatically by [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) (full output in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)):

- **Host**: `Linux x86_64` (WSL2) | **Python**: `3.12.3`
- **Naive C++20 / AVX2+FMA+OpenMP**: `AMD Ryzen 9 8940HX with Radeon Graphics`
- **NVIDIA CUDA**: `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Vulkan Compute**: `llvmpipe (LLVM 20.1.2, 256 bits)` (software Vulkan ICD in WSL2; hardware GPU auto-selected on native Linux/Windows ICD)
- **OpenCV Baseline**: `cv2 4.6.0`

![1080p Throughput Chart](benchmarks/benchmark_chart.svg)

| Resolution | Filter | Backend | Time (ms/frame) | Kernel (ms) | Bandwidth (GB/s) | Throughput (FPS) | Speedup vs Naive |
|---|---|---|---:|---:|---:|---:|---:|
| 1080p | GaussianBlur | Naive C++ | 99.383 | 99.381 | 0.19 | 10.06 | 1.00x |
| 1080p | GaussianBlur | AVX2 SIMD | 1.604 | 1.604 | 11.64 | 623.37 | 61.96x |
| 1080p | GaussianBlur | CUDA | 2.055 | 0.451 | 41.39 | 486.58 | 48.36x |
| 1080p | GaussianBlur | Vulkan | 49.765 | 34.930 | 0.53 | 20.09 | 2.00x |
| 1080p | GaussianBlur | OpenCV | 46.992 | 46.992 | 0.40 | 21.28 | 2.11x |
| 1080p | Bilateral | Naive C++ | 953.642 | 953.637 | 0.02 | 1.05 | 1.00x |
| 1080p | Bilateral | AVX2 SIMD | 7.931 | 7.928 | 2.09 | 126.08 | 120.24x |
| 1080p | Bilateral | CUDA | 1.980 | 0.765 | 21.69 | 505.06 | 481.64x |
| 1080p | Bilateral | Vulkan | 43.873 | 34.443 | 0.48 | 22.79 | 21.74x |
| 1080p | Bilateral | OpenCV | 4.692 | 4.692 | 3.54 | 213.12 | 203.25x |
| 1080p | ColorGrade | Naive C++ | 58.296 | 58.291 | 0.28 | 17.15 | 1.00x |
| 1080p | ColorGrade | AVX2 SIMD | 1.762 | 1.762 | 9.42 | 567.49 | 33.09x |
| 1080p | ColorGrade | CUDA | 1.445 | 0.214 | 77.52 | 692.26 | 40.34x |
| 1080p | ColorGrade | Vulkan | 12.086 | 3.908 | 4.24 | 82.74 | 4.82x |
| 1080p | ColorGrade | OpenCV | 136.214 | 136.214 | 0.12 | 7.34 | 0.43x |
| 4K | GaussianBlur | Naive C++ | 439.389 | 439.387 | 0.17 | 2.28 | 1.00x |
| 4K | GaussianBlur | AVX2 SIMD | 27.785 | 27.782 | 2.69 | 35.99 | 15.81x |
| 4K | GaussianBlur | CUDA | 7.100 | 1.333 | 56.01 | 140.84 | 61.89x |
| 4K | GaussianBlur | Vulkan | 105.564 | 85.401 | 0.87 | 9.47 | 4.16x |
| 4K | GaussianBlur | OpenCV | 147.041 | 147.041 | 0.51 | 6.80 | 2.99x |
| 4K | Bilateral | Naive C++ | 3435.854 | 3435.852 | 0.02 | 0.29 | 1.00x |
| 4K | Bilateral | AVX2 SIMD | 28.739 | 28.738 | 2.31 | 34.80 | 119.55x |
| 4K | Bilateral | CUDA | 9.716 | 3.347 | 19.82 | 102.93 | 353.63x |
| 4K | Bilateral | Vulkan | 150.323 | 120.633 | 0.55 | 6.65 | 22.86x |
| 4K | Bilateral | OpenCV | 20.349 | 20.349 | 3.26 | 49.14 | 168.85x |
| 4K | ColorGrade | Naive C++ | 222.226 | 222.222 | 0.30 | 4.50 | 1.00x |
| 4K | ColorGrade | AVX2 SIMD | 6.010 | 6.009 | 11.04 | 166.38 | 36.98x |
| 4K | ColorGrade | CUDA | 5.322 | 0.615 | 107.89 | 187.90 | 41.76x |
| 4K | ColorGrade | Vulkan | 28.844 | 10.799 | 6.14 | 34.67 | 7.70x |
| 4K | ColorGrade | OpenCV | 581.847 | 581.847 | 0.11 | 1.72 | 0.38x |

To regenerate benchmarks locally:

```bash
PYTHONPATH=build:. python3 benchmarks/run_benchmarks.py \
  --markdown-out benchmarks/RESULTS.md \
  --json-out benchmarks/results.json \
  --svg-out benchmarks/benchmark_chart.svg
```

---

## Testing & Verification

```bash
# C++ GoogleTest accuracy suite (PSNR > 50 dB / <= 1 LSB across odd res, 720p, 1080p, 4K)
ctest --test-dir build --output-on-failure

# Python zero-copy buffer protocol & FastAPI/WebSocket bridge suite
PYTHONPATH=build:. pytest -v
```

Licensed under the [MIT License](LICENSE).
