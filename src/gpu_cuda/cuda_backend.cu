#include "cuda_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace deskcam_accel {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

constexpr int kMaxGaussRadius = 15;
constexpr int kMaxGaussLen = 2 * kMaxGaussRadius + 1;
constexpr int kMaxBilateralRadius = 12;
constexpr int kMaxBilateralLen = 2 * kMaxBilateralRadius + 1;

__constant__ float c_gauss_kernel[kMaxGaussLen];
__constant__ float c_bilateral_spatial[kMaxBilateralLen * kMaxBilateralLen];

__device__ __forceinline__ uint8_t clamp_u8_dev(float v) {
  int iv = __float2int_rn(v);
  return static_cast<uint8_t>(min(255, max(0, iv)));
}

__device__ __forceinline__ float clamp01_dev(float v) {
  return fminf(1.0f, fmaxf(0.0f, v));
}

__device__ __forceinline__ float aces_filmic_dev(float x) {
  const float num = x * (2.51f * x + 0.03f);
  const float den = x * (2.43f * x + 0.59f) + 0.14f;
  return clamp01_dev(num / den);
}

// -----------------------------------------------------------------------------
// 1. Separable Gaussian Blur: Horizontal Pass with Shared-Memory Apron Tiling
// -----------------------------------------------------------------------------
constexpr int kGaussHTileW = 32;
constexpr int kGaussHTileH = 8;

__global__ void gaussian_horiz_kernel(const uchar4* __restrict__ src,
                                      float4* __restrict__ temp,
                                      int width, int height, int src_stride_px,
                                      int radius) {
  __shared__ float4 s_tile[kGaussHTileH][kGaussHTileW + 2 * kMaxGaussRadius];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int gx = blockIdx.x * kGaussHTileW + tx;
  const int gy = blockIdx.y * kGaussHTileH + ty;

  if (gy < height) {
    const int row_base = gy * src_stride_px;
    const int tile_start_x = blockIdx.x * kGaussHTileW - radius;
    const int total_w = kGaussHTileW + 2 * radius;
    for (int lx = tx; lx < total_w; lx += kGaussHTileW) {
      const int sx = min(width - 1, max(0, tile_start_x + lx));
      const uchar4 p = src[row_base + sx];
      s_tile[ty][lx] = make_float4(static_cast<float>(p.x), static_cast<float>(p.y),
                                   static_cast<float>(p.z), static_cast<float>(p.w));
    }
  }
  __syncthreads();

  if (gx < width && gy < height) {
    float acc_x = 0.0f;
    float acc_y = 0.0f;
    float acc_z = 0.0f;
    const int center = tx + radius;
#pragma unroll 8
    for (int k = -radius; k <= radius; ++k) {
      const float wt = c_gauss_kernel[k + radius];
      const float4 p = s_tile[ty][center + k];
      acc_x = fmaf(p.x, wt, acc_x);
      acc_y = fmaf(p.y, wt, acc_y);
      acc_z = fmaf(p.z, wt, acc_z);
    }
    const float4 c = s_tile[ty][center];
    temp[gy * width + gx] = make_float4(acc_x, acc_y, acc_z, c.w);
  }
}

// -----------------------------------------------------------------------------
// 1b. Separable Gaussian Blur: Vertical Pass + Mask Blend (Shared Memory Tile)
// -----------------------------------------------------------------------------
constexpr int kGaussVTileW = 16;
constexpr int kGaussVTileH = 16;

__global__ void gaussian_vert_mask_kernel(const float4* __restrict__ temp,
                                          const uchar4* __restrict__ orig_src,
                                          const uint8_t* __restrict__ mask,
                                          uchar4* __restrict__ dst,
                                          int width, int height,
                                          int src_stride_px, int dst_stride_px,
                                          int mask_stride, int radius, bool has_mask) {
  __shared__ float4 s_tile[kGaussVTileH + 2 * kMaxGaussRadius][kGaussVTileW];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int gx = blockIdx.x * kGaussVTileW + tx;
  const int gy = blockIdx.y * kGaussVTileH + ty;

  if (gx < width) {
    const int tile_start_y = blockIdx.y * kGaussVTileH - radius;
    const int total_h = kGaussVTileH + 2 * radius;
    for (int ly = ty; ly < total_h; ly += kGaussVTileH) {
      const int sy = min(height - 1, max(0, tile_start_y + ly));
      s_tile[ly][tx] = temp[sy * width + gx];
    }
  }
  __syncthreads();

  if (gx < width && gy < height) {
    float acc_x = 0.0f;
    float acc_y = 0.0f;
    float acc_z = 0.0f;
    const int center = ty + radius;
#pragma unroll 8
    for (int k = -radius; k <= radius; ++k) {
      const float wt = c_gauss_kernel[k + radius];
      const float4 p = s_tile[center + k][tx];
      acc_x = fmaf(p.x, wt, acc_x);
      acc_y = fmaf(p.y, wt, acc_y);
      acc_z = fmaf(p.z, wt, acc_z);
    }

    const uchar4 orig = orig_src[gy * src_stride_px + gx];
    if (has_mask) {
      const float fg = static_cast<float>(mask[gy * mask_stride + gx]) * (1.0f / 255.0f);
      const float bg = 1.0f - fg;
      acc_x = fmaf(acc_x, bg, static_cast<float>(orig.x) * fg);
      acc_y = fmaf(acc_y, bg, static_cast<float>(orig.y) * fg);
      acc_z = fmaf(acc_z, bg, static_cast<float>(orig.z) * fg);
    }

    dst[gy * dst_stride_px + gx] =
        make_uchar4(clamp_u8_dev(acc_x), clamp_u8_dev(acc_y), clamp_u8_dev(acc_z), orig.w);
  }
}

// -----------------------------------------------------------------------------
// 2. Edge-Aware Bilateral Filter with 2D Shared-Memory Halo Tiling
// -----------------------------------------------------------------------------
constexpr int kBilatTileW = 16;
constexpr int kBilatTileH = 16;

template <int kStaticR>
__global__ void bilateral_tiled_kernel(const uchar4* __restrict__ src,
                                       uchar4* __restrict__ dst,
                                       int width, int height,
                                       int src_stride_px, int dst_stride_px,
                                       int dyn_radius, float inv_2sc2) {
  __shared__ float4 s_patch[kBilatTileH + 2 * kMaxBilateralRadius]
                           [kBilatTileW + 2 * kMaxBilateralRadius + 1];

  const int radius = (kStaticR > 0) ? kStaticR : dyn_radius;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int gx = blockIdx.x * kBilatTileW + tx;
  const int gy = blockIdx.y * kBilatTileH + ty;

  const int tile_x0 = blockIdx.x * kBilatTileW - radius;
  const int tile_y0 = blockIdx.y * kBilatTileH - radius;
  const int patch_w = kBilatTileW + 2 * radius;
  const int patch_h = kBilatTileH + 2 * radius;

  for (int ly = ty; ly < patch_h; ly += kBilatTileH) {
    const int sy = min(height - 1, max(0, tile_y0 + ly));
    const int row_base = sy * src_stride_px;
    for (int lx = tx; lx < patch_w; lx += kBilatTileW) {
      const int sx = min(width - 1, max(0, tile_x0 + lx));
      const uchar4 p = __ldg(&src[row_base + sx]);
      s_patch[ly][lx] = make_float4(static_cast<float>(p.x), static_cast<float>(p.y),
                                    static_cast<float>(p.z), static_cast<float>(p.w));
    }
  }
  __syncthreads();

  if (gx < width && gy < height) {
    const int cx = tx + radius;
    const int cy = ty + radius;
    const float4 center = s_patch[cy][cx];
    const float c0 = center.x;
    const float c1 = center.y;
    const float c2 = center.z;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float w_sum = 0.0f;
    const int ksize = 2 * radius + 1;

    if constexpr (kStaticR > 0) {
#pragma unroll
      for (int dy = -kStaticR; dy <= kStaticR; ++dy) {
        const int sp_row = (dy + kStaticR) * ksize;
#pragma unroll
        for (int dx = -kStaticR; dx <= kStaticR; ++dx) {
          const float4 p = s_patch[cy + dy][cx + dx];
          const float d0 = p.x - c0;
          const float d1 = p.y - c1;
          const float d2 = p.z - c2;
          const float dist2 = fmaf(d0, d0, fmaf(d1, d1, d2 * d2));
          const float wt = c_bilateral_spatial[sp_row + (dx + kStaticR)] * __expf(-dist2 * inv_2sc2);
          sum0 = fmaf(p.x, wt, sum0);
          sum1 = fmaf(p.y, wt, sum1);
          sum2 = fmaf(p.z, wt, sum2);
          w_sum += wt;
        }
      }
    } else {
      for (int dy = -radius; dy <= radius; ++dy) {
        const int sp_row = (dy + radius) * ksize;
        for (int dx = -radius; dx <= radius; ++dx) {
          const float4 p = s_patch[cy + dy][cx + dx];
          const float d0 = p.x - c0;
          const float d1 = p.y - c1;
          const float d2 = p.z - c2;
          const float dist2 = fmaf(d0, d0, fmaf(d1, d1, d2 * d2));
          const float wt = c_bilateral_spatial[sp_row + (dx + radius)] * __expf(-dist2 * inv_2sc2);
          sum0 = fmaf(p.x, wt, sum0);
          sum1 = fmaf(p.y, wt, sum1);
          sum2 = fmaf(p.z, wt, sum2);
          w_sum += wt;
        }
      }
    }

    const float inv_w = w_sum > 1e-7f ? (1.0f / w_sum) : 1.0f;
    dst[gy * dst_stride_px + gx] =
        make_uchar4(clamp_u8_dev(sum0 * inv_w), clamp_u8_dev(sum1 * inv_w),
                    clamp_u8_dev(sum2 * inv_w), static_cast<uint8_t>(center.w));
  }
}

// -----------------------------------------------------------------------------
// 3. 3D LUT Color Grading & Tone Mapping using Hardware 3D Texture Trilinear
// -----------------------------------------------------------------------------
__global__ void color_grade_tex3d_kernel(const uchar4* __restrict__ src,
                                         uchar4* __restrict__ dst,
                                         int width, int height,
                                         int src_stride_px, int dst_stride_px,
                                         bool is_bgra, float exp_mul, float contrast,
                                         float saturation, float temp_r, float temp_b,
                                         float intensity, bool aces_tonemap,
                                         bool has_lut, cudaTextureObject_t lut_tex,
                                         int lut_size,
                                         float dom_min_r, float dom_min_g, float dom_min_b,
                                         float dom_inv_r, float dom_inv_g, float dom_inv_b) {
  const int gx = blockIdx.x * blockDim.x + threadIdx.x;
  const int gy = blockIdx.y * blockDim.y + threadIdx.y;
  if (gx >= width || gy >= height) {
    return;
  }

  const uchar4 px = src[gy * src_stride_px + gx];
  const float orig_r = static_cast<float>(is_bgra ? px.z : px.x) * (1.0f / 255.0f);
  const float orig_g = static_cast<float>(px.y) * (1.0f / 255.0f);
  const float orig_b = static_cast<float>(is_bgra ? px.x : px.z) * (1.0f / 255.0f);

  float r = clamp01_dev(((orig_r * exp_mul - 0.5f) * contrast + 0.5f) * temp_r);
  float g = clamp01_dev((orig_g * exp_mul - 0.5f) * contrast + 0.5f);
  float b = clamp01_dev(((orig_b * exp_mul - 0.5f) * contrast + 0.5f) * temp_b);

  if (fabsf(saturation - 1.0f) > 1e-5f) {
    const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    r = clamp01_dev(fmaf(r - luma, saturation, luma));
    g = clamp01_dev(fmaf(g - luma, saturation, luma));
    b = clamp01_dev(fmaf(b - luma, saturation, luma));
  }

  if (aces_tonemap) {
    r = aces_filmic_dev(r);
    g = aces_filmic_dev(g);
    b = aces_filmic_dev(b);
  }

  if (has_lut) {
    const float inv_N = 1.0f / static_cast<float>(lut_size);
    const float nr = clamp01_dev((r - dom_min_r) * dom_inv_r);
    const float ng = clamp01_dev((g - dom_min_g) * dom_inv_g);
    const float nb = clamp01_dev((b - dom_min_b) * dom_inv_b);
    const float scale = static_cast<float>(lut_size - 1);
    const float u = (nr * scale + 0.5f) * inv_N;
    const float v = (ng * scale + 0.5f) * inv_N;
    const float w = (nb * scale + 0.5f) * inv_N;
    const float4 sampled = tex3D<float4>(lut_tex, u, v, w);
    r = sampled.x;
    g = sampled.y;
    b = sampled.z;
  }

  const float out_r = fmaf(r - orig_r, intensity, orig_r) * 255.0f;
  const float out_g = fmaf(g - orig_g, intensity, orig_g) * 255.0f;
  const float out_b = fmaf(b - orig_b, intensity, orig_b) * 255.0f;

  if (is_bgra) {
    dst[gy * dst_stride_px + gx] =
        make_uchar4(clamp_u8_dev(out_b), clamp_u8_dev(out_g), clamp_u8_dev(out_r), px.w);
  } else {
    dst[gy * dst_stride_px + gx] =
        make_uchar4(clamp_u8_dev(out_r), clamp_u8_dev(out_g), clamp_u8_dev(out_b), px.w);
  }
}

// -----------------------------------------------------------------------------
// 4. Enhance: 3x3 Shared-Memory Tiled Unsharp Mask + Studio Vignette
// -----------------------------------------------------------------------------
constexpr int kEnhTileW = 16;
constexpr int kEnhTileH = 16;

__global__ void enhance_tiled_kernel(const uchar4* __restrict__ src,
                                     uchar4* __restrict__ dst,
                                     int width, int height,
                                     int src_stride_px, int dst_stride_px,
                                     float sharpen, float vignette) {
  __shared__ uchar4 s_tile[kEnhTileH + 2][kEnhTileW + 2];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int gx = blockIdx.x * kEnhTileW + tx;
  const int gy = blockIdx.y * kEnhTileH + ty;

  const int base_x = blockIdx.x * kEnhTileW - 1;
  const int base_y = blockIdx.y * kEnhTileH - 1;
  for (int ly = ty; ly < kEnhTileH + 2; ly += kEnhTileH) {
    const int sy = min(height - 1, max(0, base_y + ly));
    const int row_base = sy * src_stride_px;
    for (int lx = tx; lx < kEnhTileW + 2; lx += kEnhTileW) {
      const int sx = min(width - 1, max(0, base_x + lx));
      s_tile[ly][lx] = src[row_base + sx];
    }
  }
  __syncthreads();

  if (gx < width && gy < height) {
    const uchar4 c = s_tile[ty + 1][tx + 1];
    const uchar4 pl = s_tile[ty + 1][tx];
    const uchar4 pr = s_tile[ty + 1][tx + 2];
    const uchar4 pt = s_tile[ty][tx + 1];
    const uchar4 pb = s_tile[ty + 2][tx + 1];

    const float nx = (static_cast<float>(gx) + 0.5f) * (2.0f / static_cast<float>(width)) - 1.0f;
    const float ny = (static_cast<float>(gy) + 0.5f) * (2.0f / static_cast<float>(height)) - 1.0f;
    const float vig = fmaxf(0.0f, 1.0f - vignette * 0.45f * (nx * nx + ny * ny));

    auto proc = [&](uint8_t vc, uint8_t vl, uint8_t vr, uint8_t vt, uint8_t vb) {
      const float cf = static_cast<float>(vc);
      const float blur4 = 0.25f * (static_cast<float>(vl) + static_cast<float>(vr) +
                                   static_cast<float>(vt) + static_cast<float>(vb));
      const float sharp = fminf(255.0f, fmaxf(0.0f, fmaf(cf - blur4, sharpen, cf)));
      return clamp_u8_dev(sharp * vig);
    };

    dst[gy * dst_stride_px + gx] =
        make_uchar4(proc(c.x, pl.x, pr.x, pt.x, pb.x),
                    proc(c.y, pl.y, pr.y, pt.y, pb.y),
                    proc(c.z, pl.z, pr.z, pt.z, pb.z), c.w);
  }
}

class CudaBackend final : public IFilterBackend {
 public:
  CudaBackend() {
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) {
      throw std::runtime_error("No CUDA devices found");
    }
    cuda_check(cudaSetDevice(0), "cudaSetDevice");
    cuda_check(cudaStreamCreateWithFlags(&stream_a_, cudaStreamNonBlocking), "stream_a");
    cuda_check(cudaStreamCreateWithFlags(&stream_b_, cudaStreamNonBlocking), "stream_b");
    cuda_check(cudaEventCreate(&ev_h2d_start_), "ev_h2d_start");
    cuda_check(cudaEventCreate(&ev_h2d_end_), "ev_h2d_end");
    cuda_check(cudaEventCreate(&ev_kern_start_), "ev_kern_start");
    cuda_check(cudaEventCreate(&ev_kern_end_), "ev_kern_end");
    cuda_check(cudaEventCreate(&ev_d2h_start_), "ev_d2h_start");
    cuda_check(cudaEventCreate(&ev_d2h_end_), "ev_d2h_end");
  }

  ~CudaBackend() override {
    release_lut_texture();
    if (d_buf_a_) cudaFree(d_buf_a_);
    if (d_buf_b_) cudaFree(d_buf_b_);
    if (d_temp_) cudaFree(d_temp_);
    if (d_mask_) cudaFree(d_mask_);
    if (ev_h2d_start_) cudaEventDestroy(ev_h2d_start_);
    if (ev_h2d_end_) cudaEventDestroy(ev_h2d_end_);
    if (ev_kern_start_) cudaEventDestroy(ev_kern_start_);
    if (ev_kern_end_) cudaEventDestroy(ev_kern_end_);
    if (ev_d2h_start_) cudaEventDestroy(ev_d2h_start_);
    if (ev_d2h_end_) cudaEventDestroy(ev_d2h_end_);
    if (stream_a_) cudaStreamDestroy(stream_a_);
    if (stream_b_) cudaStreamDestroy(stream_b_);
  }

  [[nodiscard]] BackendType type() const noexcept override { return BackendType::GPU_CUDA; }

  [[nodiscard]] BackendCapabilities capabilities() const override {
    return probe_cuda_capabilities();
  }

  void gaussian_blur(const FrameView& src, FrameView& dst, const MaskView& mask,
                     const GaussianBlurParams& params, StageMetrics* metrics) override {
    run_single_stage(src, dst, mask, FilterStage::gaussian(params), metrics);
  }

  void bilateral_filter(const FrameView& src, FrameView& dst, const BilateralParams& params,
                        StageMetrics* metrics) override {
    run_single_stage(src, dst, MaskView{}, FilterStage::bilateral(params), metrics);
  }

  void color_grade(const FrameView& src, FrameView& dst, const ColorGradeParams& params,
                   StageMetrics* metrics) override {
    run_single_stage(src, dst, MaskView{}, FilterStage::color_grade(params), metrics);
  }

  void enhance(const FrameView& src, FrameView& dst, const EnhanceParams& params,
               StageMetrics* metrics) override {
    run_single_stage(src, dst, MaskView{}, FilterStage::enhance(params), metrics);
  }

  FrameTelemetry run_pipeline(const FrameView& src, FrameView& dst, const MaskView& mask,
                              const std::vector<FilterStage>& stages) override {
    if (!src.is_valid() || !dst.is_valid() || src.width != dst.width ||
        src.height != dst.height || src.format != dst.format) {
      throw std::invalid_argument("CudaBackend::run_pipeline: invalid FrameView");
    }

    std::vector<const FilterStage*> active;
    for (const auto& s : stages) {
      bool enabled = true;
      std::visit([&](const auto& p) { enabled = p.enabled; }, s.params);
      if (enabled) active.push_back(&s);
    }

    FrameTelemetry tel;
    const auto caps = capabilities();
    tel.backend = caps.type;
    tel.backend_name = caps.name;
    tel.device_name = caps.device_name;
    tel.width = src.width;
    tel.height = src.height;

    const int32_t w = src.width;
    const int32_t h = src.height;
    const size_t packed_bytes = static_cast<size_t>(w) * h * sizeof(uchar4);
    const size_t mask_bytes = (mask.is_valid() && mask.width == w && mask.height == h)
                                  ? static_cast<size_t>(w) * h
                                  : 0u;

    ensure_device_buffers(w, h);
    ring_.ensure_capacity(packed_bytes);

    cudaStream_t stream = (frame_counter_++ & 1u) ? stream_b_ : stream_a_;
    uint8_t* pinned_in = ring_.acquire_slot(frame_counter_);
    uint8_t* pinned_out = ring_.acquire_slot(frame_counter_ + 1);

    // Zero-memcpy fast path if caller's host buffer is already CUDA-pinned (e.g. alloc_pinned)
    auto is_cuda_pinned_ptr = [](const void* ptr) -> bool {
      cudaPointerAttributes attr{};
      if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess) {
        return attr.type == cudaMemoryTypeHost;
      }
      cudaGetLastError();  // Clear non-registered error state
      return false;
    };

    const bool src_is_pinned =
        (src.memory_space == MemorySpace::PINNED) ||
        (src.memory_space == MemorySpace::HOST && src.is_tightly_packed() &&
         is_cuda_pinned_ptr(src.data));
    const bool dst_is_pinned =
        (dst.memory_space == MemorySpace::PINNED) ||
        (dst.memory_space == MemorySpace::HOST && dst.is_tightly_packed() &&
         is_cuda_pinned_ptr(dst.data));

    if (src.memory_space == MemorySpace::HOST && !src_is_pinned) {
      if (src.is_tightly_packed()) {
        std::memcpy(pinned_in, src.data, packed_bytes);
      } else {
        for (int32_t y = 0; y < h; ++y) {
          std::memcpy(pinned_in + static_cast<size_t>(y) * w * 4, src.row_ptr(y),
                      static_cast<size_t>(w) * 4);
        }
      }
    }

    const void* h2d_src = (src_is_pinned && src.is_tightly_packed()) ? src.data : pinned_in;

    cuda_check(cudaEventRecord(ev_h2d_start_, stream), "ev_h2d_start");
    if (src.memory_space == MemorySpace::DEVICE && src.is_tightly_packed()) {
      cuda_check(cudaMemcpyAsync(d_buf_a_, src.data, packed_bytes, cudaMemcpyDeviceToDevice, stream),
                 "D2D src");
    } else {
      cuda_check(cudaMemcpyAsync(d_buf_a_, h2d_src, packed_bytes, cudaMemcpyHostToDevice, stream),
                 "H2D frame");
    }
    if (mask_bytes > 0) {
      if (mask.stride == w) {
        cuda_check(cudaMemcpyAsync(d_mask_, mask.data, mask_bytes, cudaMemcpyHostToDevice, stream),
                   "H2D mask");
      } else {
        cuda_check(cudaMemcpy2DAsync(d_mask_, w, mask.data, mask.stride, w, h,
                                     cudaMemcpyHostToDevice, stream),
                   "H2D mask 2D");
      }
    }
    cuda_check(cudaEventRecord(ev_h2d_end_, stream), "ev_h2d_end");

    cuda_check(cudaEventRecord(ev_kern_start_, stream), "ev_kern_start");
    uchar4* cur_in = d_buf_a_;
    uchar4* cur_out = d_buf_b_;

    if (active.empty()) {
      cur_out = cur_in;
    } else {
      for (size_t i = 0; i < active.size(); ++i) {
        dispatch_stage(*active[i], cur_in, cur_out, mask_bytes > 0 ? d_mask_ : nullptr, w, h,
                       src.format, stream);
        if (i + 1 < active.size()) {
          std::swap(cur_in, cur_out);
        }
      }
    }
    cuda_check(cudaEventRecord(ev_kern_end_, stream), "ev_kern_end");

    void* d2h_dst = (dst_is_pinned && dst.is_tightly_packed()) ? dst.data : pinned_out;
    cuda_check(cudaEventRecord(ev_d2h_start_, stream), "ev_d2h_start");
    if (dst.memory_space == MemorySpace::DEVICE && dst.is_tightly_packed()) {
      cuda_check(cudaMemcpyAsync(dst.data, cur_out, packed_bytes, cudaMemcpyDeviceToDevice, stream),
                 "D2D dst");
    } else {
      cuda_check(cudaMemcpyAsync(d2h_dst, cur_out, packed_bytes, cudaMemcpyDeviceToHost, stream),
                 "D2H frame");
    }
    cuda_check(cudaEventRecord(ev_d2h_end_, stream), "ev_d2h_end");
    cuda_check(cudaStreamSynchronize(stream), "stream sync");

    if (dst.memory_space == MemorySpace::HOST && !dst_is_pinned) {
      if (dst.is_tightly_packed()) {
        std::memcpy(dst.data, pinned_out, packed_bytes);
      } else {
        for (int32_t y = 0; y < h; ++y) {
          std::memcpy(dst.row_ptr(y), pinned_out + static_cast<size_t>(y) * w * 4,
                      static_cast<size_t>(w) * 4);
        }
      }
    }

    float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f;
    cuda_check(cudaEventElapsedTime(&h2d_ms, ev_h2d_start_, ev_h2d_end_), "elapsed h2d");
    cuda_check(cudaEventElapsedTime(&kern_ms, ev_kern_start_, ev_kern_end_), "elapsed kern");
    cuda_check(cudaEventElapsedTime(&d2h_ms, ev_d2h_start_, ev_d2h_end_), "elapsed d2h");

    tel.h2d_ms = h2d_ms;
    tel.kernel_ms = kern_ms;
    tel.d2h_ms = d2h_ms;
    tel.total_ms = tel.h2d_ms + tel.kernel_ms + tel.d2h_ms;
    tel.bytes_processed = packed_bytes * 2u + mask_bytes;
    tel.fps = tel.total_ms > 0.0 ? 1000.0 / tel.total_ms : 0.0;
    tel.bandwidth_gbps =
        tel.kernel_ms > 0.0
            ? static_cast<double>(tel.bytes_processed) / (tel.kernel_ms * 1e6)
            : 0.0;
    return tel;
  }

 private:
  void run_single_stage(const FrameView& src, FrameView& dst, const MaskView& mask,
                        const FilterStage& stage, StageMetrics* metrics) {
    auto tel = run_pipeline(src, dst, mask, {stage});
    if (metrics) {
      metrics->stage_name = "CUDA";
      metrics->h2d_ms = tel.h2d_ms;
      metrics->kernel_ms = tel.kernel_ms;
      metrics->d2h_ms = tel.d2h_ms;
      metrics->total_ms = tel.total_ms;
      metrics->bytes_read = src.active_byte_size();
      metrics->bytes_written = dst.active_byte_size();
    }
  }

  void ensure_device_buffers(int32_t w, int32_t h) {
    const size_t pixels = static_cast<size_t>(w) * h;
    if (pixels <= cap_pixels_) {
      return;
    }
    if (d_buf_a_) cudaFree(d_buf_a_);
    if (d_buf_b_) cudaFree(d_buf_b_);
    if (d_temp_) cudaFree(d_temp_);
    if (d_mask_) cudaFree(d_mask_);
    cuda_check(cudaMalloc(&d_buf_a_, pixels * sizeof(uchar4)), "cudaMalloc d_buf_a");
    cuda_check(cudaMalloc(&d_buf_b_, pixels * sizeof(uchar4)), "cudaMalloc d_buf_b");
    cuda_check(cudaMalloc(&d_temp_, pixels * sizeof(float4)), "cudaMalloc d_temp");
    cuda_check(cudaMalloc(&d_mask_, pixels * sizeof(uint8_t)), "cudaMalloc d_mask");
    cap_pixels_ = pixels;
  }

  void release_lut_texture() {
    if (lut_tex_) {
      cudaDestroyTextureObject(lut_tex_);
      lut_tex_ = 0;
    }
    if (lut_array_) {
      cudaFreeArray(lut_array_);
      lut_array_ = nullptr;
    }
    cached_lut_ptr_ = nullptr;
  }

  void ensure_lut_texture(const Lut3D* lut) {
    if (!lut || !lut->is_valid()) {
      return;
    }
    if (cached_lut_ptr_ == lut && cached_lut_size_ == lut->size && lut_tex_ != 0) {
      return;
    }
    release_lut_texture();

    const int N = lut->size;
    cudaChannelFormatDesc ch_desc = cudaCreateChannelDesc<float4>();
    cudaExtent ext = make_cudaExtent(N, N, N);
    cuda_check(cudaMalloc3DArray(&lut_array_, &ch_desc, ext), "cudaMalloc3DArray");

    cudaMemcpy3DParms copy_params{};
    copy_params.srcPtr =
        make_cudaPitchedPtr(const_cast<float*>(lut->table.data()), N * sizeof(float4), N, N);
    copy_params.dstArray = lut_array_;
    copy_params.extent = ext;
    copy_params.kind = cudaMemcpyHostToDevice;
    cuda_check(cudaMemcpy3D(&copy_params), "cudaMemcpy3D LUT");

    cudaResourceDesc res_desc{};
    res_desc.resType = cudaResourceTypeArray;
    res_desc.res.array.array = lut_array_;

    cudaTextureDesc tex_desc{};
    tex_desc.addressMode[0] = cudaAddressModeClamp;
    tex_desc.addressMode[1] = cudaAddressModeClamp;
    tex_desc.addressMode[2] = cudaAddressModeClamp;
    tex_desc.filterMode = cudaFilterModeLinear;
    tex_desc.readMode = cudaReadModeElementType;
    tex_desc.normalizedCoords = 1;

    cuda_check(cudaCreateTextureObject(&lut_tex_, &res_desc, &tex_desc, nullptr),
               "cudaCreateTextureObject LUT");
    cached_lut_ptr_ = lut;
    cached_lut_size_ = N;
  }

  void dispatch_stage(const FilterStage& stage, const uchar4* d_in, uchar4* d_out,
                      const uint8_t* d_mask, int32_t w, int32_t h, PixelFormat fmt,
                      cudaStream_t stream) {
    switch (stage.type) {
      case FilterType::GAUSSIAN_BLUR: {
        const auto& p = std::get<GaussianBlurParams>(stage.params);
        const int r = std::clamp(p.radius, 0, kMaxGaussRadius);
        if (r == 0) {
          cuda_check(cudaMemcpyAsync(d_out, d_in, static_cast<size_t>(w) * h * sizeof(uchar4),
                                     cudaMemcpyDeviceToDevice, stream),
                     "gauss r=0 copy");
          return;
        }
        auto kern = build_gaussian_kernel_1d(r, p.sigma);
        cuda_check(cudaMemcpyToSymbolAsync(c_gauss_kernel, kern.data(),
                                           kern.size() * sizeof(float), 0,
                                           cudaMemcpyHostToDevice, stream),
                   "copy gauss kernel");
        dim3 b1(kGaussHTileW, kGaussHTileH);
        dim3 g1((w + kGaussHTileW - 1) / kGaussHTileW, (h + kGaussHTileH - 1) / kGaussHTileH);
        gaussian_horiz_kernel<<<g1, b1, 0, stream>>>(d_in, d_temp_, w, h, w, r);

        dim3 b2(kGaussVTileW, kGaussVTileH);
        dim3 g2((w + kGaussVTileW - 1) / kGaussVTileW, (h + kGaussVTileH - 1) / kGaussVTileH);
        gaussian_vert_mask_kernel<<<g2, b2, 0, stream>>>(
            d_temp_, d_in, d_mask, d_out, w, h, w, w, w, r, d_mask != nullptr);
        break;
      }
      case FilterType::BILATERAL: {
        const auto& p = std::get<BilateralParams>(stage.params);
        const int r = std::clamp(p.radius, 0, kMaxBilateralRadius);
        if (r == 0) {
          cuda_check(cudaMemcpyAsync(d_out, d_in, static_cast<size_t>(w) * h * sizeof(uchar4),
                                     cudaMemcpyDeviceToDevice, stream),
                     "bilat r=0 copy");
          return;
        }
        const float sig_s = std::max(p.sigma_space, 0.1f);
        const float sig_c = std::max(p.sigma_color, 0.1f);
        const float inv_2ss2 = 1.0f / (2.0f * sig_s * sig_s);
        const float inv_2sc2 = 1.0f / (2.0f * sig_c * sig_c);
        const int ksize = 2 * r + 1;
        std::vector<float> spatial(static_cast<size_t>(ksize) * ksize);
        for (int dy = -r; dy <= r; ++dy) {
          for (int dx = -r; dx <= r; ++dx) {
            spatial[static_cast<size_t>((dy + r) * ksize + (dx + r))] =
                std::exp(-static_cast<float>(dx * dx + dy * dy) * inv_2ss2);
          }
        }
        cuda_check(cudaMemcpyToSymbolAsync(c_bilateral_spatial, spatial.data(),
                                           spatial.size() * sizeof(float), 0,
                                           cudaMemcpyHostToDevice, stream),
                   "copy spatial lut");
        dim3 b(kBilatTileW, kBilatTileH);
        dim3 g((w + kBilatTileW - 1) / kBilatTileW, (h + kBilatTileH - 1) / kBilatTileH);
        switch (r) {
          case 1:
            bilateral_tiled_kernel<1><<<g, b, 0, stream>>>(d_in, d_out, w, h, w, w, r, inv_2sc2);
            break;
          case 2:
            bilateral_tiled_kernel<2><<<g, b, 0, stream>>>(d_in, d_out, w, h, w, w, r, inv_2sc2);
            break;
          case 3:
            bilateral_tiled_kernel<3><<<g, b, 0, stream>>>(d_in, d_out, w, h, w, w, r, inv_2sc2);
            break;
          case 4:
            bilateral_tiled_kernel<4><<<g, b, 0, stream>>>(d_in, d_out, w, h, w, w, r, inv_2sc2);
            break;
          default:
            bilateral_tiled_kernel<0><<<g, b, 0, stream>>>(d_in, d_out, w, h, w, w, r, inv_2sc2);
            break;
        }
        break;
      }
      case FilterType::COLOR_GRADE: {
        const auto& p = std::get<ColorGradeParams>(stage.params);
        const Lut3D* lut = (p.lut && p.lut->is_valid()) ? p.lut.get() : nullptr;
        if (lut) {
          ensure_lut_texture(lut);
        }
        const float exp_mul = std::exp2(p.exposure);
        const float saturation = std::clamp(p.saturation, 0.0f, 2.0f);
        const float temperature = std::clamp(p.temperature, -1.0f, 1.0f);
        const float temp_r = 1.0f + 0.12f * temperature;
        const float temp_b = 1.0f - 0.12f * temperature;
        const float intensity = std::clamp(p.intensity, 0.0f, 1.0f);
        const int N = lut ? lut->size : 2;
        const float dom_min_r = lut ? lut->domain_min[0] : 0.0f;
        const float dom_min_g = lut ? lut->domain_min[1] : 0.0f;
        const float dom_min_b = lut ? lut->domain_min[2] : 0.0f;
        const float dom_inv_r =
            lut ? (1.0f / std::max(lut->domain_max[0] - lut->domain_min[0], 1e-6f)) : 1.0f;
        const float dom_inv_g =
            lut ? (1.0f / std::max(lut->domain_max[1] - lut->domain_min[1], 1e-6f)) : 1.0f;
        const float dom_inv_b =
            lut ? (1.0f / std::max(lut->domain_max[2] - lut->domain_min[2], 1e-6f)) : 1.0f;

        dim3 b(32, 8);
        dim3 g((w + 31) / 32, (h + 7) / 8);
        color_grade_tex3d_kernel<<<g, b, 0, stream>>>(
            d_in, d_out, w, h, w, w, fmt == PixelFormat::BGRA8, exp_mul, p.contrast,
            saturation, temp_r, temp_b, intensity,
            p.aces_tonemap, lut != nullptr, lut_tex_, N, dom_min_r, dom_min_g, dom_min_b,
            dom_inv_r, dom_inv_g, dom_inv_b);
        break;
      }
      case FilterType::ENHANCE: {
        const auto& p = std::get<EnhanceParams>(stage.params);
        const float sharpen = std::clamp(p.sharpen, 0.0f, 1.5f);
        const float vignette = std::clamp(p.vignette, 0.0f, 1.0f);
        if (sharpen <= 1e-5f && vignette <= 1e-5f) {
          cuda_check(cudaMemcpyAsync(d_out, d_in, static_cast<size_t>(w) * h * sizeof(uchar4),
                                     cudaMemcpyDeviceToDevice, stream),
                     "enhance bypass copy");
          return;
        }
        dim3 b(kEnhTileW, kEnhTileH);
        dim3 g((w + kEnhTileW - 1) / kEnhTileW, (h + kEnhTileH - 1) / kEnhTileH);
        enhance_tiled_kernel<<<g, b, 0, stream>>>(d_in, d_out, w, h, w, w, sharpen, vignette);
        break;
      }
    }
  }

  cudaStream_t stream_a_ = nullptr;
  cudaStream_t stream_b_ = nullptr;
  cudaEvent_t ev_h2d_start_ = nullptr;
  cudaEvent_t ev_h2d_end_ = nullptr;
  cudaEvent_t ev_kern_start_ = nullptr;
  cudaEvent_t ev_kern_end_ = nullptr;
  cudaEvent_t ev_d2h_start_ = nullptr;
  cudaEvent_t ev_d2h_end_ = nullptr;

  uchar4* d_buf_a_ = nullptr;
  uchar4* d_buf_b_ = nullptr;
  float4* d_temp_ = nullptr;
  uint8_t* d_mask_ = nullptr;
  size_t cap_pixels_ = 0;

  cudaArray_t lut_array_ = nullptr;
  cudaTextureObject_t lut_tex_ = 0;
  const Lut3D* cached_lut_ptr_ = nullptr;
  int cached_lut_size_ = 0;

  PinnedRingBuffer ring_{3};
  size_t frame_counter_ = 0;
};

}  // namespace

BackendCapabilities probe_cuda_capabilities() {
  BackendCapabilities caps;
  caps.type = BackendType::GPU_CUDA;
  caps.name = "NVIDIA CUDA";
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
      caps.available = true;
      caps.device_name = prop.name;
      caps.vram_bytes = prop.totalGlobalMem;
      caps.compute_units = prop.multiProcessorCount;
      caps.supports_fp16 = prop.major >= 6;
      return caps;
    }
  }
  caps.available = false;
  caps.device_name = "No CUDA GPU detected";
  return caps;
}

std::unique_ptr<IFilterBackend> create_cuda_backend() {
  return std::make_unique<CudaBackend>();
}

}  // namespace deskcam_accel
