# vecframe (`deskcam-accel`) — Deep Architecture & Engineering Reference

This document details every layer of `vecframe`: from core zero-copy memory primitives and hand-written CPU/GPU kernels to the `pybind11` Buffer Protocol boundary, FastAPI binary WebSocket streamer, and React Control & Profiler Studio.

---

## 1. End-to-End Frame Lifecycle

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ Input Source (Live Webcam /ws/webcam | Photo/Video Upload | Synthetic Scene) │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ writes directly (in-place, no per-frame malloc)
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Pre-Allocated Host Pinned Buffer: da.alloc_pinned(H, W) -> np.ndarray(H,W,4) │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ py::buffer_info + py::gil_scoped_release
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ deskcam_accel::FrameView + MaskView  ->  deskcam_accel::Pipeline::process() │
│   Stage 1: Separable Gaussian Blur (mask-aware, radius 0..15 / up to 31x31)  │
│   Stage 2: Edge-Aware Bilateral Filter (spatial + range Gaussian weights)    │
│   Stage 3: 3D LUT Color Grading + ACES Filmic Tone Mapping                   │
│   Stage 4: Unsharp Sharpening + Radial Optical Vignette (Enhance)            │
└───────┬──────────────────────────┬───────────────────────┬───────────────────┘
        │                          │                       │
        ▼ (CUDA)                   ▼ (Vulkan)              ▼ (AVX2+FMA+OMP)
 2D Shared-Mem Tiling       5 SPIR-V Compute Shaders   32B Planar Transposition
 + __constant__ Weights     + Dynamic Loader + Queries + Minimax exp() + Gather
        │                          │                       │
        └──────────────────────────┴───────────────────────┘
                                   │
                                   ▼ writes directly into _dst_frame + FrameTelemetry
┌──────────────────────────────────────────────────────────────────────────────┐
│ FastAPI /ws/stream Binary Frame Packet                                       │
│   [u32 header_len][u32 before_len][JSON Telemetry + 64-bin RGB Hist]         │
│   [optional before_jpg (delta-encoded only on change)][after_jpg]            │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ ArrayBuffer -> createImageBitmap() (off-thread decode)
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Studio HTML5 Canvas (RAW / GRADED Split Curtain, Compare, Loupe, Recording)  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core C++20 Abstractions (`include/deskcam_accel/`)

### `FrameView` & `MaskView` (`buffer.hpp`)
- Non-owning, stride-aware descriptors (`data`, `width`, `height`, `stride`, `PixelFormat::RGBA8` / `BGRA8`, `MemorySpace::HOST | PINNED | DEVICE`, `device_id`).
- Supports odd resolutions (tested on `137x93` in GoogleTest) and arbitrary row padding (`stride >= width * 4`).
- `AlignedBuffer` (`64`-byte cacheline/AVX-aligned host memory via `std::aligned_alloc` / `_aligned_malloc`) eliminates per-frame allocations inside compute backends.
- `PinnedRingBuffer` provides multi-slot page-locked host memory backed by `cudaHostAlloc` when CUDA is enabled (falling back cleanly to `64`-byte aligned host memory otherwise).

### `Pipeline` & `IFilterBackend` (`pipeline.hpp`, `filters.hpp`)
- `IFilterBackend` exposes uniform virtual entry points (`warmup`, `gaussian_blur`, `bilateral_filter`, `color_grade`, `enhance`, and `run_pipeline`).
- `run_pipeline` executes ordered `FilterStage` sequences in a single backend residency pass—meaning on **CUDA** and **Vulkan**, intermediate frames stay exclusively in device memory (`VRAM`) across all active stages (`Blur -> Bilateral -> ColorGrade -> Enhance`), paying `H2D` once at entry and `D2H` once at exit.
- `Lut3D` parses standard Adobe `.cube` 3D LUT files (`LUT_3D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`, `TITLE`) and bundles 6 procedural studio LUTs (`identity`, `cinematic_teal_orange`, `kodak_2383`, `crisp_daylight`, `cyberpunk_neon`, `noir_contrast`).

### `FrameTelemetry` & `StageMetrics` (`profiler.hpp`)
- Records wall-clock/hardware timings (`h2d_ms`, `kernel_ms`, `d2h_ms`, `total_ms`, `fps`) and exact I/O byte counts per stage.
- Effective bandwidth is computed directly from memory traffic:
  $$\text{Bandwidth (GB/s)} = \frac{\text{bytes\_read} + \text{bytes\_written}}{(\text{kernel\_ms} \times 10^{-3}) \times 10^9}$$

---

## 3. Compute Backends in Detail

### 3.1 Naive C++20 Scalar Reference (`src/cpu_naive/`)
- Pure scalar triple-nested loops matching mathematical definitions of separable Gaussian convolution, Euclidean RGB bilateral filtering, trilinear 3D LUT interpolation, ACES filmic curve, and unsharp + radial vignette enhancement.
- Acts as the ground-truth numerical oracle for `CrossBackendAccuracyTest` (asserting `PSNR > 50 dB` and max channel delta `<= 1 LSB` across all backends).

### 3.2 AVX2 + FMA + OpenMP Backend (`src/cpu_simd/`)
- **Separable Gaussian Blur**:
  - Pass 1 converts AoS `RGBA8` horizontally with `_mm256_fmadd_ps` into 32-byte aligned **planar** float buffers (`planar_r_`, `planar_g_`, `planar_b_`, row stride padded to multiples of 8 floats).
  - Pass 2 executes purely aligned 8-wide `_mm256_load_ps` vertical accumulations + mask alpha blending (`acc * (1 - fg) + orig * fg`) and packs 8 RGBA8 pixels in one shot via `pack_rgb_with_alpha`.
- **Edge-Aware Bilateral Filter**:
  - Evaluates spatial weights outside the vector loop and vectorizes 8 horizontal center pixels concurrently over the inner neighborhood.
  - Uses a custom degree-5 minimax polynomial **`avx2_exp_neg_ps`** with range reduction (`log2e`, `ln2_hi/ln2_lo`) and IEEE-754 exponent bit shifting (`_mm256_slli_epi32`) to evaluate $\exp(-\|\Delta c\|^2 / 2\sigma_c^2)$ cleanly inside YMM registers without calling `libm` per pixel.
- **3D LUT Color Grading (`_mm256_i32gather_ps`)**:
  - Precomputes flattened RGBA/float LUT indices for 8 pixels simultaneously and fetches trilinear corner texels (`c000`–`c111`) using AVX2 hardware gather instructions.
- **Multi-threading**: Parallelized across scanline batches with `#pragma omp parallel for schedule(static)`.

### 3.3 NVIDIA CUDA Backend (`src/gpu_cuda/`)
- **Gaussian Blur (`gaussian_horiz_kernel` + `gaussian_vert_mask_kernel`)**:
  - `__constant__ float c_gauss_kernel[31]` caches 1D Gaussian weights in constant memory broadcast cache.
  - Horizontal pass (`32x8` blocks) loads `[8][32 + 2*radius]` apron tiles into `__shared__ float4 s_tile` with clamped border replication; vertical pass (`16x16` blocks) loads `[16 + 2*radius][16]` shared tiles and blends against the foreground `MaskView` before writing `uchar4` output.
- **Tiled Edge-Aware Bilateral (`bilateral_tiled_kernel<kStaticR>`)**:
  - `__constant__ float c_bilateral_spatial[625]` stores spatial weights.
  - Cooperatively loads `16x16` tiles plus `2*radius` halos (`+1` column padding on `s_patch` to avoid shared-memory bank conflicts) using read-only texture cache (`__ldg`).
  - Template-specialized for common radii (`R = 1..7`) so NVCC unrolls inner spatial/range loops completely into registers with `__expf` fast-math intrinsics and `fmaf`.
- **Hardware 3D Texture LUTs (`color_grade_tex3d_kernel`)**:
  - Uploads `.cube` 3D LUTs into a `cudaArray_t` backed `cudaTextureObject_t` (`cudaFilterModeLinear`, normalized coordinates), delegating trilinear interpolation to dedicated GPU texture units.
- **Zero-Copy Pinned Fast Path & Streams**:
  - Uses 2 non-blocking CUDA streams and `cudaPointerGetAttributes` to detect if NumPy buffers come from `cudaHostAlloc` (`da.alloc_pinned`). Pinned host buffers bypass internal staging `memcpy` completely for direct DMA transfers.
  - Measures exact `h2d_ms`, `kernel_ms`, and `d2h_ms` with `cudaEventElapsedTime`.

### 3.4 Vulkan Compute Fallback (`src/gpu_vulkan/`)
- Uses a tiny self-contained dynamic loader (`vulkan_mini.h` + `dlopen` / `LoadLibraryA`) so Vulkan Compute works without hard build-time SDK linkage (`glslangValidator` compiles the 5 `.comp` shaders in `src/gpu_vulkan/shaders/` into `shaders_spv.hpp` at configure/build time).
- Automatically probes available `VkPhysicalDevice` ICDs (discrete GPU -> integrated GPU -> CPU `llvmpipe` fallback) at runtime.
- Dispatches storage buffers through descriptor sets with push constants and records hardware GPU execution time via `vkCmdResetQueryPool` / `vkCmdWriteTimestamp` calibrated with `timestampPeriod`.

---

## 4. Python Zero-Copy Bridge & Studio UI (`src/bindings/`, `server/`, `ui/`)

- **Zero-Copy Buffer Protocol (`src/bindings/python_module.cpp`)**:
  - `frame_view_from_buffer` inspects `py::buffer_info` directly, validating shape `(H, W, 4)`, `uint8` (`"B"`), and contiguous channel strides (`strides[2] == 1`, `strides[1] == 4`) while supporting arbitrary row stride padding (`strides[0] >= W * 4`).
  - `Pipeline::process` releases the Python GIL (`py::gil_scoped_release`) across C++/CUDA/Vulkan execution, enabling FastAPI's asyncio event loop to serve WebSocket traffic without contention.
- **Binary WebSocket Framing (`server/app.py`)**:
  - `/ws/stream` pushes length-prefixed binary frames (`<II` + UTF-8 telemetry/histogram JSON + optional `before_jpg` + `after_jpg`). Static backgrounds reuse cached client bitmaps (`before_len == 0`) while dynamic scenes/webcams only refresh the input delta when `_source_version` or `_webcam_seq` advances.
  - `/ws/webcam` receives `Blob` JPEG frames captured off an active off-screen `<video>` via `requestVideoFrameCallback`, updating the pinned input frame lock-free without flooding frames when nothing has changed.
- **Control & Profiler Studio (`ui/src/App.tsx`)**:
  - Zero-backpressure `ArrayBuffer` queue: drops stale intermediate frames while `createImageBitmap()` is decoding so latency never builds up.
  - Interactive `Before / After` split curtain, 64-bin RGB Parade / Luma waveform scope, 1-click film looks, `.cube` file uploader, drag-and-drop pipeline node graph, PNG & WebM exporter, and one-click Markdown benchmark exporter.
