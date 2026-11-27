#include "simd_backend.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace deskcam_accel {

namespace {

inline uint8_t clamp_u8_scalar(float v) noexcept {
  const int iv = static_cast<int>(std::lround(v));
  return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

inline float clamp01_scalar(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

inline float aces_scalar(float x) noexcept {
  const float num = x * (2.51f * x + 0.03f);
  const float den = x * (2.43f * x + 0.59f) + 0.14f;
  return clamp01_scalar(num / den);
}

// Fast accurate AVX2 exp(x) for x <= 0 (used for Gaussian / bilateral range weights).
inline __m256 avx2_exp_neg_ps(__m256 x) noexcept {
  const __m256 min_x = _mm256_set1_ps(-87.33654f);
  const __m256 max_x = _mm256_setzero_ps();
  x = _mm256_max_ps(min_x, _mm256_min_ps(max_x, x));

  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
  const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

  const __m256 fx =
      _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(fx, ln2_hi, x);
  x = _mm256_fnmadd_ps(fx, ln2_lo, x);

  // Degree-5 minimax polynomial for exp(x) on [-ln(2)/2, ln(2)/2]
  const __m256 c5 = _mm256_set1_ps(1.9875691500e-4f);
  const __m256 c4 = _mm256_set1_ps(1.3981999507e-3f);
  const __m256 c3 = _mm256_set1_ps(8.3334519073e-3f);
  const __m256 c2 = _mm256_set1_ps(4.1665795894e-2f);
  const __m256 c1 = _mm256_set1_ps(1.6666665459e-1f);
  const __m256 c0 = _mm256_set1_ps(5.0000001201e-1f);
  const __m256 one = _mm256_set1_ps(1.0f);

  __m256 y = _mm256_fmadd_ps(c5, x, c4);
  y = _mm256_fmadd_ps(y, x, c3);
  y = _mm256_fmadd_ps(y, x, c2);
  y = _mm256_fmadd_ps(y, x, c1);
  y = _mm256_fmadd_ps(y, x, c0);
  const __m256 x2 = _mm256_mul_ps(x, x);
  y = _mm256_fmadd_ps(y, x2, x);
  y = _mm256_add_ps(y, one);

  // Multiply by 2^fx via exponent bit manipulation
  const __m256i imm0 = _mm256_cvtps_epi32(fx);
  const __m256i pow2n = _mm256_slli_epi32(_mm256_add_epi32(imm0, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(pow2n));
}

// Packs 8 float values per channel (c0, c1, c2) + 8 uint32 alpha-masked pixels into 8 RGBA8 pixels.
inline __m256i pack_rgb_with_alpha(__m256 c0, __m256 c1, __m256 c2, __m256i src_px) noexcept {
  const __m256 zero = _mm256_setzero_ps();
  const __m256 maxv = _mm256_set1_ps(255.0f);

  c0 = _mm256_min_ps(maxv, _mm256_max_ps(zero, c0));
  c1 = _mm256_min_ps(maxv, _mm256_max_ps(zero, c1));
  c2 = _mm256_min_ps(maxv, _mm256_max_ps(zero, c2));

  const __m256i i0 = _mm256_cvtps_epi32(c0);
  const __m256i i1 = _mm256_slli_epi32(_mm256_cvtps_epi32(c1), 8);
  const __m256i i2 = _mm256_slli_epi32(_mm256_cvtps_epi32(c2), 16);
  const __m256i alpha = _mm256_and_si256(src_px, _mm256_set1_epi32(static_cast<int>(0xFF000000u)));

  return _mm256_or_si256(_mm256_or_si256(i0, i1), _mm256_or_si256(i2, alpha));
}

}  // namespace

BackendCapabilities SimdCpuBackend::capabilities() const {
  BackendCapabilities caps;
  caps.type = BackendType::CPU_SIMD;
  caps.name = "AVX2 + FMA + OpenMP";
  caps.device_name = detect_cpu_brand();
  caps.available = true;
  caps.supports_fp16 = false;
#ifdef _OPENMP
  caps.compute_units = omp_get_max_threads();
#else
  caps.compute_units = static_cast<int32_t>(std::thread::hardware_concurrency());
#endif
  return caps;
}

void SimdCpuBackend::gaussian_blur(const FrameView& src, FrameView& dst, const MaskView& mask,
                                   const GaussianBlurParams& params, StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height) {
    throw std::invalid_argument("SimdCpuBackend::gaussian_blur: invalid FrameView");
  }

  double elapsed_ms = 0.0;
  {
    ScopedCpuTimer timer(elapsed_ms);

    const int32_t w = src.width;
    const int32_t h = src.height;
    const int32_t r = std::clamp(params.radius, 0, 15);
    const bool has_mask = mask.is_valid() && mask.width == w && mask.height == h;

    if (!params.enabled || r == 0) {
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(dst.row_ptr(y), src.const_row_ptr(y), src.row_bytes());
      }
    } else {
      const auto kernel = build_gaussian_kernel_1d(r, params.sigma);
      // Pad row stride to multiple of 8 floats (32 bytes) for aligned AVX2 loads/stores in Pass 2
      const int32_t f_stride = (w + 7) & ~7;
      const size_t plane_bytes =
          static_cast<size_t>(f_stride) * static_cast<size_t>(h) * sizeof(float);
      planar_r_.resize(plane_bytes);
      planar_g_.resize(plane_bytes);
      planar_b_.resize(plane_bytes);

      float* pr = reinterpret_cast<float*>(planar_r_.data());
      float* pg = reinterpret_cast<float*>(planar_g_.data());
      float* pb = reinterpret_cast<float*>(planar_b_.data());

      const __m256i mask_ff = _mm256_set1_epi32(0xFF);

      // Pass 1: Horizontal convolution into 32-byte aligned planar float buffers
#pragma omp parallel for schedule(static)
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* row = src.const_row_ptr(y);
        float* out_r = pr + static_cast<size_t>(y) * f_stride;
        float* out_g = pg + static_cast<size_t>(y) * f_stride;
        float* out_b = pb + static_cast<size_t>(y) * f_stride;

        const int32_t x_vec_start = std::min(r, w);
        const int32_t x_vec_end = std::max(x_vec_start, w - r - 7);

        // Left border scalar
        for (int32_t x = 0; x < x_vec_start; ++x) {
          float ar = 0.0f, ag = 0.0f, ab = 0.0f;
          for (int32_t k = -r; k <= r; ++k) {
            const int32_t sx = std::clamp(x + k, 0, w - 1);
            const float wt = kernel[static_cast<size_t>(k + r)];
            const uint8_t* p = row + sx * 4;
            ar += static_cast<float>(p[0]) * wt;
            ag += static_cast<float>(p[1]) * wt;
            ab += static_cast<float>(p[2]) * wt;
          }
          out_r[x] = ar;
          out_g[x] = ag;
          out_b[x] = ab;
        }

        // Interior AVX2 + FMA (8 pixels per iteration)
        int32_t x = x_vec_start;
        for (; x < x_vec_end; x += 8) {
          __m256 ar = _mm256_setzero_ps();
          __m256 ag = _mm256_setzero_ps();
          __m256 ab = _mm256_setzero_ps();
          for (int32_t k = -r; k <= r; ++k) {
            const __m256 wt = _mm256_set1_ps(kernel[static_cast<size_t>(k + r)]);
            const __m256i px =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + (x + k) * 4));
            const __m256 c0 = _mm256_cvtepi32_ps(_mm256_and_si256(px, mask_ff));
            const __m256 c1 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 8), mask_ff));
            const __m256 c2 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 16), mask_ff));
            ar = _mm256_fmadd_ps(c0, wt, ar);
            ag = _mm256_fmadd_ps(c1, wt, ag);
            ab = _mm256_fmadd_ps(c2, wt, ab);
          }
          _mm256_storeu_ps(out_r + x, ar);
          _mm256_storeu_ps(out_g + x, ag);
          _mm256_storeu_ps(out_b + x, ab);
        }

        // Right border scalar
        for (; x < w; ++x) {
          float ar = 0.0f, ag = 0.0f, ab = 0.0f;
          for (int32_t k = -r; k <= r; ++k) {
            const int32_t sx = std::clamp(x + k, 0, w - 1);
            const float wt = kernel[static_cast<size_t>(k + r)];
            const uint8_t* p = row + sx * 4;
            ar += static_cast<float>(p[0]) * wt;
            ag += static_cast<float>(p[1]) * wt;
            ab += static_cast<float>(p[2]) * wt;
          }
          out_r[x] = ar;
          out_g[x] = ag;
          out_b[x] = ab;
        }
      }

      // Pass 2: Vertical convolution + optional mask blend -> dst
      const __m256 inv_255 = _mm256_set1_ps(1.0f / 255.0f);
      const __m256 one = _mm256_set1_ps(1.0f);

#pragma omp parallel for schedule(static)
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = src.const_row_ptr(y);
        uint8_t* dst_row = dst.row_ptr(y);
        const uint8_t* mask_row = has_mask ? mask.row_ptr(y) : nullptr;

        int32_t x = 0;
        for (; x + 8 <= w; x += 8) {
          __m256 ar = _mm256_setzero_ps();
          __m256 ag = _mm256_setzero_ps();
          __m256 ab = _mm256_setzero_ps();
          for (int32_t k = -r; k <= r; ++k) {
            const int32_t sy = std::clamp(y + k, 0, h - 1);
            const size_t offset = static_cast<size_t>(sy) * f_stride + x;
            const __m256 wt = _mm256_set1_ps(kernel[static_cast<size_t>(k + r)]);
            ar = _mm256_fmadd_ps(_mm256_load_ps(pr + offset), wt, ar);
            ag = _mm256_fmadd_ps(_mm256_load_ps(pg + offset), wt, ag);
            ab = _mm256_fmadd_ps(_mm256_load_ps(pb + offset), wt, ab);
          }

          const __m256i src_px =
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_row + x * 4));

          if (mask_row) {
            const __m128i m8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(mask_row + x));
            const __m256 fg = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m8)), inv_255);
            const __m256 bg = _mm256_sub_ps(one, fg);
            const __m256 s0 = _mm256_cvtepi32_ps(_mm256_and_si256(src_px, mask_ff));
            const __m256 s1 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(src_px, 8), mask_ff));
            const __m256 s2 =
                _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(src_px, 16), mask_ff));
            ar = _mm256_fmadd_ps(ar, bg, _mm256_mul_ps(s0, fg));
            ag = _mm256_fmadd_ps(ag, bg, _mm256_mul_ps(s1, fg));
            ab = _mm256_fmadd_ps(ab, bg, _mm256_mul_ps(s2, fg));
          }

          const __m256i packed = pack_rgb_with_alpha(ar, ag, ab, src_px);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + x * 4), packed);
        }

        // Scalar tail
        for (; x < w; ++x) {
          float ar = 0.0f, ag = 0.0f, ab = 0.0f;
          for (int32_t k = -r; k <= r; ++k) {
            const int32_t sy = std::clamp(y + k, 0, h - 1);
            const size_t offset = static_cast<size_t>(sy) * f_stride + x;
            const float wt = kernel[static_cast<size_t>(k + r)];
            ar += pr[offset] * wt;
            ag += pg[offset] * wt;
            ab += pb[offset] * wt;
          }
          if (mask_row) {
            const float fg = static_cast<float>(mask_row[x]) * (1.0f / 255.0f);
            const float bg = 1.0f - fg;
            ar = ar * bg + static_cast<float>(src_row[x * 4 + 0]) * fg;
            ag = ag * bg + static_cast<float>(src_row[x * 4 + 1]) * fg;
            ab = ab * bg + static_cast<float>(src_row[x * 4 + 2]) * fg;
          }
          dst_row[x * 4 + 0] = clamp_u8_scalar(ar);
          dst_row[x * 4 + 1] = clamp_u8_scalar(ag);
          dst_row[x * 4 + 2] = clamp_u8_scalar(ab);
          dst_row[x * 4 + 3] = src_row[x * 4 + 3];
        }
      }
    }
  }

  if (metrics) {
    metrics->stage_name = "GaussianBlur";
    metrics->kernel_ms = elapsed_ms;
    metrics->total_ms = elapsed_ms;
    const uint64_t frame_bytes = src.active_byte_size();
    const uint64_t mask_bytes =
        mask.is_valid() ? static_cast<uint64_t>(src.width) * src.height : 0u;
    metrics->bytes_read = frame_bytes + mask_bytes;
    metrics->bytes_written = frame_bytes;
  }
}

void SimdCpuBackend::bilateral_filter(const FrameView& src, FrameView& dst,
                                      const BilateralParams& params, StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height) {
    throw std::invalid_argument("SimdCpuBackend::bilateral_filter: invalid FrameView");
  }

  double elapsed_ms = 0.0;
  {
    ScopedCpuTimer timer(elapsed_ms);

    const int32_t w = src.width;
    const int32_t h = src.height;
    const int32_t r = std::clamp(params.radius, 0, 12);

    if (!params.enabled || r == 0) {
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(dst.row_ptr(y), src.const_row_ptr(y), src.row_bytes());
      }
    } else {
      const float sig_s = std::max(params.sigma_space, 0.1f);
      const float sig_c = std::max(params.sigma_color, 0.1f);
      const float inv_2ss2 = 1.0f / (2.0f * sig_s * sig_s);
      const float inv_2sc2 = 1.0f / (2.0f * sig_c * sig_c);
      const int32_t ksize = 2 * r + 1;

      std::vector<float> spatial_lut(static_cast<size_t>(ksize) * ksize);
      for (int32_t dy = -r; dy <= r; ++dy) {
        for (int32_t dx = -r; dx <= r; ++dx) {
          spatial_lut[static_cast<size_t>((dy + r) * ksize + (dx + r))] =
              std::exp(-static_cast<float>(dx * dx + dy * dy) * inv_2ss2);
        }
      }

      const __m256i mask_ff = _mm256_set1_epi32(0xFF);
      const __m256 neg_inv_2sc2 = _mm256_set1_ps(-inv_2sc2);
      const __m256 eps = _mm256_set1_ps(1e-7f);
      const __m256 one = _mm256_set1_ps(1.0f);

#pragma omp parallel for schedule(static)
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* center_row = src.const_row_ptr(y);
        uint8_t* dst_row = dst.row_ptr(y);

        const int32_t x_vec_start = std::min(r, w);
        const int32_t x_vec_end = std::max(x_vec_start, w - r - 7);

        auto scalar_pixel = [&](int32_t x) {
          const float c0 = static_cast<float>(center_row[x * 4 + 0]);
          const float c1 = static_cast<float>(center_row[x * 4 + 1]);
          const float c2 = static_cast<float>(center_row[x * 4 + 2]);
          float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, w_sum = 0.0f;
          for (int32_t dy = -r; dy <= r; ++dy) {
            const int32_t sy = std::clamp(y + dy, 0, h - 1);
            const uint8_t* srow = src.const_row_ptr(sy);
            const float* sp_row = spatial_lut.data() + static_cast<size_t>(dy + r) * ksize;
            for (int32_t dx = -r; dx <= r; ++dx) {
              const int32_t sx = std::clamp(x + dx, 0, w - 1);
              const uint8_t* p = srow + sx * 4;
              const float p0 = static_cast<float>(p[0]);
              const float p1 = static_cast<float>(p[1]);
              const float p2 = static_cast<float>(p[2]);
              const float d0 = p0 - c0;
              const float d1 = p1 - c1;
              const float d2 = p2 - c2;
              const float dist2 = d0 * d0 + d1 * d1 + d2 * d2;
              const float wt = sp_row[dx + r] * std::exp(-dist2 * inv_2sc2);
              sum0 += p0 * wt;
              sum1 += p1 * wt;
              sum2 += p2 * wt;
              w_sum += wt;
            }
          }
          const float inv_w = w_sum > 1e-7f ? (1.0f / w_sum) : 1.0f;
          dst_row[x * 4 + 0] = clamp_u8_scalar(sum0 * inv_w);
          dst_row[x * 4 + 1] = clamp_u8_scalar(sum1 * inv_w);
          dst_row[x * 4 + 2] = clamp_u8_scalar(sum2 * inv_w);
          dst_row[x * 4 + 3] = center_row[x * 4 + 3];
        };

        for (int32_t x = 0; x < x_vec_start; ++x) {
          scalar_pixel(x);
        }

        int32_t x = x_vec_start;
        for (; x < x_vec_end; x += 8) {
          const __m256i c_px =
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(center_row + x * 4));
          const __m256 c0 = _mm256_cvtepi32_ps(_mm256_and_si256(c_px, mask_ff));
          const __m256 c1 =
              _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(c_px, 8), mask_ff));
          const __m256 c2 =
              _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(c_px, 16), mask_ff));

          __m256 sum0 = _mm256_setzero_ps();
          __m256 sum1 = _mm256_setzero_ps();
          __m256 sum2 = _mm256_setzero_ps();
          __m256 w_sum = _mm256_setzero_ps();

          for (int32_t dy = -r; dy <= r; ++dy) {
            const int32_t sy = std::clamp(y + dy, 0, h - 1);
            const uint8_t* srow = src.const_row_ptr(sy);
            const float* sp_row = spatial_lut.data() + static_cast<size_t>(dy + r) * ksize;

            for (int32_t dx = -r; dx <= r; ++dx) {
              const __m256i n_px =
                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow + (x + dx) * 4));
              const __m256 p0 = _mm256_cvtepi32_ps(_mm256_and_si256(n_px, mask_ff));
              const __m256 p1 =
                  _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(n_px, 8), mask_ff));
              const __m256 p2 =
                  _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(n_px, 16), mask_ff));

              const __m256 d0 = _mm256_sub_ps(p0, c0);
              const __m256 d1 = _mm256_sub_ps(p1, c1);
              const __m256 d2 = _mm256_sub_ps(p2, c2);
              __m256 dist2 = _mm256_mul_ps(d0, d0);
              dist2 = _mm256_fmadd_ps(d1, d1, dist2);
              dist2 = _mm256_fmadd_ps(d2, d2, dist2);

              const __m256 w_sp = _mm256_set1_ps(sp_row[dx + r]);
              const __m256 w_rng = avx2_exp_neg_ps(_mm256_mul_ps(dist2, neg_inv_2sc2));
              const __m256 wt = _mm256_mul_ps(w_sp, w_rng);

              sum0 = _mm256_fmadd_ps(p0, wt, sum0);
              sum1 = _mm256_fmadd_ps(p1, wt, sum1);
              sum2 = _mm256_fmadd_ps(p2, wt, sum2);
              w_sum = _mm256_add_ps(w_sum, wt);
            }
          }

          const __m256 valid = _mm256_cmp_ps(w_sum, eps, _CMP_GT_OQ);
          const __m256 inv_w = _mm256_blendv_ps(one, _mm256_div_ps(one, w_sum), valid);
          const __m256i packed =
              pack_rgb_with_alpha(_mm256_mul_ps(sum0, inv_w), _mm256_mul_ps(sum1, inv_w),
                                  _mm256_mul_ps(sum2, inv_w), c_px);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + x * 4), packed);
        }

        for (; x < w; ++x) {
          scalar_pixel(x);
        }
      }
    }
  }

  if (metrics) {
    metrics->stage_name = "BilateralFilter";
    metrics->kernel_ms = elapsed_ms;
    metrics->total_ms = elapsed_ms;
    const uint64_t frame_bytes = src.active_byte_size();
    metrics->bytes_read = frame_bytes;
    metrics->bytes_written = frame_bytes;
  }
}

void SimdCpuBackend::color_grade(const FrameView& src, FrameView& dst,
                                 const ColorGradeParams& params, StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height ||
      src.format != dst.format) {
    throw std::invalid_argument("SimdCpuBackend::color_grade: invalid FrameView");
  }

  double elapsed_ms = 0.0;
  {
    ScopedCpuTimer timer(elapsed_ms);

    const int32_t w = src.width;
    const int32_t h = src.height;

    if (!params.enabled) {
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(dst.row_ptr(y), src.const_row_ptr(y), src.row_bytes());
      }
    } else {
      const float exp_mul = std::exp2(params.exposure);
      const float contrast = params.contrast;
      const float saturation = std::clamp(params.saturation, 0.0f, 2.0f);
      const float temperature = std::clamp(params.temperature, -1.0f, 1.0f);
      const float temp_r = 1.0f + 0.12f * temperature;
      const float temp_b = 1.0f - 0.12f * temperature;
      const bool has_sat = std::abs(saturation - 1.0f) > 1e-5f;
      const float intensity = clamp01_scalar(params.intensity);
      const bool has_lut = params.lut && params.lut->is_valid();
      const Lut3D* lut = has_lut ? params.lut.get() : nullptr;

      const bool is_bgra = (src.format == PixelFormat::BGRA8);
      const int idx_r = is_bgra ? 2 : 0;
      const int idx_g = 1;
      const int idx_b = is_bgra ? 0 : 2;

      const __m256i mask_ff = _mm256_set1_epi32(0xFF);
      const __m256 inv255 = _mm256_set1_ps(1.0f / 255.0f);
      const __m256 v255 = _mm256_set1_ps(255.0f);
      const __m256 zero = _mm256_setzero_ps();
      const __m256 one = _mm256_set1_ps(1.0f);
      const __m256 half = _mm256_set1_ps(0.5f);
      const __m256 v_exp = _mm256_set1_ps(exp_mul);
      const __m256 v_con = _mm256_set1_ps(contrast);
      const __m256 v_sat = _mm256_set1_ps(saturation);
      const __m256 v_tr = _mm256_set1_ps(temp_r);
      const __m256 v_tb = _mm256_set1_ps(temp_b);
      const __m256 v_lw_r = _mm256_set1_ps(0.2126f);
      const __m256 v_lw_g = _mm256_set1_ps(0.7152f);
      const __m256 v_lw_b = _mm256_set1_ps(0.0722f);
      const __m256 v_int = _mm256_set1_ps(intensity);

      const __m256 aces_a = _mm256_set1_ps(2.51f);
      const __m256 aces_b = _mm256_set1_ps(0.03f);
      const __m256 aces_c = _mm256_set1_ps(2.43f);
      const __m256 aces_d = _mm256_set1_ps(0.59f);
      const __m256 aces_e = _mm256_set1_ps(0.14f);

      const int32_t N = lut ? lut->size : 2;
      const int32_t N2 = N * N;
      const float* lut_ptr = lut ? lut->table.data() : nullptr;
      const __m256i v_N_minus_1 = _mm256_set1_epi32(N - 1);
      const __m256i v_one_i = _mm256_set1_epi32(1);
      const __m256i v_N_i = _mm256_set1_epi32(N);
      const __m256i v_N2_i = _mm256_set1_epi32(N2);

      const __m256 dom_min_r = _mm256_set1_ps(lut ? lut->domain_min[0] : 0.0f);
      const __m256 dom_min_g = _mm256_set1_ps(lut ? lut->domain_min[1] : 0.0f);
      const __m256 dom_min_b = _mm256_set1_ps(lut ? lut->domain_min[2] : 0.0f);
      const __m256 dom_inv_r =
          _mm256_set1_ps(lut ? (static_cast<float>(N - 1) /
                                std::max(lut->domain_max[0] - lut->domain_min[0], 1e-6f))
                             : 1.0f);
      const __m256 dom_inv_g =
          _mm256_set1_ps(lut ? (static_cast<float>(N - 1) /
                                std::max(lut->domain_max[1] - lut->domain_min[1], 1e-6f))
                             : 1.0f);
      const __m256 dom_inv_b =
          _mm256_set1_ps(lut ? (static_cast<float>(N - 1) /
                                std::max(lut->domain_max[2] - lut->domain_min[2], 1e-6f))
                             : 1.0f);
      const __m256 v_scale = _mm256_set1_ps(static_cast<float>(N - 1));

#pragma omp parallel for schedule(static)
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = src.const_row_ptr(y);
        uint8_t* dst_row = dst.row_ptr(y);

        int32_t x = 0;
        for (; x + 8 <= w; x += 8) {
          const __m256i px = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_row + x * 4));
          const __m256 ch0 =
              _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(px, mask_ff)), inv255);
          const __m256 ch1 = _mm256_mul_ps(
              _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 8), mask_ff)), inv255);
          const __m256 ch2 = _mm256_mul_ps(
              _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 16), mask_ff)), inv255);

          const __m256 orig_r = is_bgra ? ch2 : ch0;
          const __m256 orig_g = ch1;
          const __m256 orig_b = is_bgra ? ch0 : ch2;

          auto apply_grade = [&](__m256 v, __m256 t_mul) {
            v = _mm256_fmsub_ps(v, v_exp, half);
            v = _mm256_mul_ps(_mm256_fmadd_ps(v, v_con, half), t_mul);
            return _mm256_min_ps(one, _mm256_max_ps(zero, v));
          };

          __m256 r = apply_grade(orig_r, v_tr);
          __m256 g = apply_grade(orig_g, one);
          __m256 b = apply_grade(orig_b, v_tb);

          if (has_sat) {
            const __m256 luma =
                _mm256_fmadd_ps(r, v_lw_r, _mm256_fmadd_ps(g, v_lw_g, _mm256_mul_ps(b, v_lw_b)));
            r = _mm256_min_ps(
                one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(r, luma), v_sat, luma)));
            g = _mm256_min_ps(
                one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(g, luma), v_sat, luma)));
            b = _mm256_min_ps(
                one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(b, luma), v_sat, luma)));
          }

          if (params.aces_tonemap) {
            auto aces_v = [&](__m256 v) {
              const __m256 num = _mm256_mul_ps(v, _mm256_fmadd_ps(aces_a, v, aces_b));
              const __m256 den = _mm256_fmadd_ps(v, _mm256_fmadd_ps(aces_c, v, aces_d), aces_e);
              return _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_div_ps(num, den)));
            };
            r = aces_v(r);
            g = aces_v(g);
            b = aces_v(b);
          }

          if (lut_ptr) {
            const __m256 nr = _mm256_min_ps(
                v_scale,
                _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(r, dom_min_r), dom_inv_r)));
            const __m256 ng = _mm256_min_ps(
                v_scale,
                _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(g, dom_min_g), dom_inv_g)));
            const __m256 nb = _mm256_min_ps(
                v_scale,
                _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(b, dom_min_b), dom_inv_b)));

            const __m256 fl_r = _mm256_floor_ps(nr);
            const __m256 fl_g = _mm256_floor_ps(ng);
            const __m256 fl_b = _mm256_floor_ps(nb);

            const __m256i r0 = _mm256_min_epi32(_mm256_cvtps_epi32(fl_r), v_N_minus_1);
            const __m256i g0 = _mm256_min_epi32(_mm256_cvtps_epi32(fl_g), v_N_minus_1);
            const __m256i b0 = _mm256_min_epi32(_mm256_cvtps_epi32(fl_b), v_N_minus_1);

            const __m256i r1 = _mm256_min_epi32(_mm256_add_epi32(r0, v_one_i), v_N_minus_1);
            const __m256i g1 = _mm256_min_epi32(_mm256_add_epi32(g0, v_one_i), v_N_minus_1);
            const __m256i b1 = _mm256_min_epi32(_mm256_add_epi32(b0, v_one_i), v_N_minus_1);

            const __m256 fr = _mm256_sub_ps(nr, fl_r);
            const __m256 fg = _mm256_sub_ps(ng, fl_g);
            const __m256 fb = _mm256_sub_ps(nb, fl_b);

            const __m256i g0N = _mm256_mullo_epi32(g0, v_N_i);
            const __m256i g1N = _mm256_mullo_epi32(g1, v_N_i);
            const __m256i b0N2 = _mm256_mullo_epi32(b0, v_N2_i);
            const __m256i b1N2 = _mm256_mullo_epi32(b1, v_N2_i);

            const __m256i idx000 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b0N2, g0N), r0), 2);
            const __m256i idx100 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b0N2, g0N), r1), 2);
            const __m256i idx010 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b0N2, g1N), r0), 2);
            const __m256i idx110 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b0N2, g1N), r1), 2);
            const __m256i idx001 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b1N2, g0N), r0), 2);
            const __m256i idx101 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b1N2, g0N), r1), 2);
            const __m256i idx011 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b1N2, g1N), r0), 2);
            const __m256i idx111 =
                _mm256_slli_epi32(_mm256_add_epi32(_mm256_add_epi32(b1N2, g1N), r1), 2);

            auto trilerp_ch = [&](int c) {
              const float* base = lut_ptr + c;
              const __m256 v000 = _mm256_i32gather_ps(base, idx000, 4);
              const __m256 v100 = _mm256_i32gather_ps(base, idx100, 4);
              const __m256 v010 = _mm256_i32gather_ps(base, idx010, 4);
              const __m256 v110 = _mm256_i32gather_ps(base, idx110, 4);
              const __m256 v001 = _mm256_i32gather_ps(base, idx001, 4);
              const __m256 v101 = _mm256_i32gather_ps(base, idx101, 4);
              const __m256 v011 = _mm256_i32gather_ps(base, idx011, 4);
              const __m256 v111 = _mm256_i32gather_ps(base, idx111, 4);

              const __m256 v00 = _mm256_fmadd_ps(_mm256_sub_ps(v100, v000), fr, v000);
              const __m256 v10 = _mm256_fmadd_ps(_mm256_sub_ps(v110, v010), fr, v010);
              const __m256 v01 = _mm256_fmadd_ps(_mm256_sub_ps(v101, v001), fr, v001);
              const __m256 v11 = _mm256_fmadd_ps(_mm256_sub_ps(v111, v011), fr, v011);

              const __m256 v0 = _mm256_fmadd_ps(_mm256_sub_ps(v10, v00), fg, v00);
              const __m256 v1 = _mm256_fmadd_ps(_mm256_sub_ps(v11, v01), fg, v01);
              return _mm256_fmadd_ps(_mm256_sub_ps(v1, v0), fb, v0);
            };

            r = trilerp_ch(0);
            g = trilerp_ch(1);
            b = trilerp_ch(2);
          }

          const __m256 out_r =
              _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(r, orig_r), v_int, orig_r), v255);
          const __m256 out_g =
              _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(g, orig_g), v_int, orig_g), v255);
          const __m256 out_b =
              _mm256_mul_ps(_mm256_fmadd_ps(_mm256_sub_ps(b, orig_b), v_int, orig_b), v255);

          const __m256i packed = is_bgra ? pack_rgb_with_alpha(out_b, out_g, out_r, px)
                                         : pack_rgb_with_alpha(out_r, out_g, out_b, px);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + x * 4), packed);
        }

        for (; x < w; ++x) {
          const uint8_t* sp = src_row + x * 4;
          const float orig_r = static_cast<float>(sp[idx_r]) * (1.0f / 255.0f);
          const float orig_g = static_cast<float>(sp[idx_g]) * (1.0f / 255.0f);
          const float orig_b = static_cast<float>(sp[idx_b]) * (1.0f / 255.0f);

          float r = clamp01_scalar(((orig_r * exp_mul - 0.5f) * contrast + 0.5f) * temp_r);
          float g = clamp01_scalar((orig_g * exp_mul - 0.5f) * contrast + 0.5f);
          float b = clamp01_scalar(((orig_b * exp_mul - 0.5f) * contrast + 0.5f) * temp_b);
          if (has_sat) {
            const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            r = clamp01_scalar(luma + (r - luma) * saturation);
            g = clamp01_scalar(luma + (g - luma) * saturation);
            b = clamp01_scalar(luma + (b - luma) * saturation);
          }
          if (params.aces_tonemap) {
            r = aces_scalar(r);
            g = aces_scalar(g);
            b = aces_scalar(b);
          }
          if (lut_ptr) {
            const float scale = static_cast<float>(N - 1);
            const float nr =
                clamp01_scalar((r - lut->domain_min[0]) /
                               std::max(lut->domain_max[0] - lut->domain_min[0], 1e-6f)) *
                scale;
            const float ng =
                clamp01_scalar((g - lut->domain_min[1]) /
                               std::max(lut->domain_max[1] - lut->domain_min[1], 1e-6f)) *
                scale;
            const float nb =
                clamp01_scalar((b - lut->domain_min[2]) /
                               std::max(lut->domain_max[2] - lut->domain_min[2], 1e-6f)) *
                scale;
            const int32_t r0 = std::min(static_cast<int32_t>(nr), N - 1);
            const int32_t g0 = std::min(static_cast<int32_t>(ng), N - 1);
            const int32_t b0 = std::min(static_cast<int32_t>(nb), N - 1);
            const int32_t r1 = std::min(r0 + 1, N - 1);
            const int32_t g1 = std::min(g0 + 1, N - 1);
            const int32_t b1 = std::min(b0 + 1, N - 1);
            const float fr = nr - static_cast<float>(r0);
            const float fg = ng - static_cast<float>(g0);
            const float fb = nb - static_cast<float>(b0);

            auto sample = [&](int32_t rr, int32_t gg, int32_t bb, int c) -> float {
              return lut_ptr[(static_cast<size_t>(bb) * N2 + static_cast<size_t>(gg) * N + rr) *
                                 4u +
                             c];
            };
            auto trilerp = [&](int c) {
              const float c00 =
                  sample(r0, g0, b0, c) + (sample(r1, g0, b0, c) - sample(r0, g0, b0, c)) * fr;
              const float c10 =
                  sample(r0, g1, b0, c) + (sample(r1, g1, b0, c) - sample(r0, g1, b0, c)) * fr;
              const float c01 =
                  sample(r0, g0, b1, c) + (sample(r1, g0, b1, c) - sample(r0, g0, b1, c)) * fr;
              const float c11 =
                  sample(r0, g1, b1, c) + (sample(r1, g1, b1, c) - sample(r0, g1, b1, c)) * fr;
              const float c0 = c00 + (c10 - c00) * fg;
              const float c1 = c01 + (c11 - c01) * fg;
              return c0 + (c1 - c0) * fb;
            };
            r = trilerp(0);
            g = trilerp(1);
            b = trilerp(2);
          }

          uint8_t* dp = dst_row + x * 4;
          dp[idx_r] = clamp_u8_scalar((orig_r + (r - orig_r) * intensity) * 255.0f);
          dp[idx_g] = clamp_u8_scalar((orig_g + (g - orig_g) * intensity) * 255.0f);
          dp[idx_b] = clamp_u8_scalar((orig_b + (b - orig_b) * intensity) * 255.0f);
          dp[3] = sp[3];
        }
      }
    }
  }

  if (metrics) {
    metrics->stage_name = "ColorGrade3DLUT";
    metrics->kernel_ms = elapsed_ms;
    metrics->total_ms = elapsed_ms;
    const uint64_t frame_bytes = src.active_byte_size();
    metrics->bytes_read = frame_bytes;
    metrics->bytes_written = frame_bytes;
  }
}

void SimdCpuBackend::enhance(const FrameView& src, FrameView& dst, const EnhanceParams& params,
                             StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height ||
      src.format != dst.format) {
    throw std::invalid_argument("SimdCpuBackend::enhance: invalid FrameView");
  }

  double elapsed_ms = 0.0;
  {
    ScopedCpuTimer timer(elapsed_ms);

    const int32_t w = src.width;
    const int32_t h = src.height;
    const float sharpen = std::clamp(params.sharpen, 0.0f, 1.5f);
    const float vignette = std::clamp(params.vignette, 0.0f, 1.0f);

    if (!params.enabled || (sharpen <= 1e-5f && vignette <= 1e-5f)) {
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(dst.row_ptr(y), src.const_row_ptr(y), src.row_bytes());
      }
    } else {
      const float inv_w = 2.0f / static_cast<float>(w);
      const float inv_h = 2.0f / static_cast<float>(h);
      const __m256i mask_ff = _mm256_set1_epi32(0xFF);
      const __m256 zero = _mm256_setzero_ps();
      const __m256 v255 = _mm256_set1_ps(255.0f);
      const __m256 v_quarter = _mm256_set1_ps(0.25f);
      const __m256 v_sharp = _mm256_set1_ps(sharpen);
      const __m256 v_vig_coeff = _mm256_set1_ps(vignette * 0.45f);
      const __m256 one = _mm256_set1_ps(1.0f);
      const __m256 v_inv_w = _mm256_set1_ps(inv_w);
      const __m256 v_x_offsets = _mm256_setr_ps(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f);

#pragma omp parallel for schedule(static)
      for (int32_t y = 0; y < h; ++y) {
        const int32_t ym = std::max(0, y - 1);
        const int32_t yp = std::min(h - 1, y + 1);
        const uint8_t* row_t = src.const_row_ptr(ym);
        const uint8_t* row_c = src.const_row_ptr(y);
        const uint8_t* row_b = src.const_row_ptr(yp);
        uint8_t* dst_row = dst.row_ptr(y);

        const float ny = (static_cast<float>(y) + 0.5f) * inv_h - 1.0f;
        const __m256 v_ny2 = _mm256_set1_ps(ny * ny);

        auto scalar_px = [&](int32_t x) {
          const int32_t xm = std::max(0, x - 1);
          const int32_t xp = std::min(w - 1, x + 1);
          const float nx = (static_cast<float>(x) + 0.5f) * inv_w - 1.0f;
          const float vig = std::max(0.0f, 1.0f - vignette * 0.45f * (nx * nx + ny * ny));
          for (int c = 0; c < 3; ++c) {
            const float ctr = static_cast<float>(row_c[x * 4 + c]);
            const float blur4 =
                0.25f *
                (static_cast<float>(row_c[xm * 4 + c]) + static_cast<float>(row_c[xp * 4 + c]) +
                 static_cast<float>(row_t[x * 4 + c]) + static_cast<float>(row_b[x * 4 + c]));
            const float s = std::clamp(ctr + sharpen * (ctr - blur4), 0.0f, 255.0f);
            dst_row[x * 4 + c] = clamp_u8_scalar(s * vig);
          }
          dst_row[x * 4 + 3] = row_c[x * 4 + 3];
        };

        if (w > 0)
          scalar_px(0);
        int32_t x = 1;
        for (; x + 8 <= w - 1; x += 8) {
          const __m256i pc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_c + x * 4));
          const __m256i pl =
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_c + (x - 1) * 4));
          const __m256i pr =
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_c + (x + 1) * 4));
          const __m256i pt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_t + x * 4));
          const __m256i pb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_b + x * 4));

          const __m256 vx = _mm256_add_ps(_mm256_set1_ps(static_cast<float>(x)), v_x_offsets);
          const __m256 nx = _mm256_fmsub_ps(vx, v_inv_w, one);
          const __m256 dist2 = _mm256_fmadd_ps(nx, nx, v_ny2);
          const __m256 vig = _mm256_max_ps(zero, _mm256_fnmadd_ps(v_vig_coeff, dist2, one));

          auto proc_ch = [&](int shift) {
            auto extr = [&](__m256i v) {
              if (shift == 0)
                return _mm256_cvtepi32_ps(_mm256_and_si256(v, mask_ff));
              return _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(v, shift), mask_ff));
            };
            const __m256 c = extr(pc);
            const __m256 sum4 =
                _mm256_add_ps(_mm256_add_ps(extr(pl), extr(pr)), _mm256_add_ps(extr(pt), extr(pb)));
            const __m256 blur4 = _mm256_mul_ps(sum4, v_quarter);
            const __m256 sharp = _mm256_min_ps(
                v255, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(c, blur4), v_sharp, c)));
            return _mm256_mul_ps(sharp, vig);
          };

          const __m256 out0 = proc_ch(0);
          const __m256 out1 = proc_ch(8);
          const __m256 out2 = proc_ch(16);
          const __m256i packed = pack_rgb_with_alpha(out0, out1, out2, pc);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + x * 4), packed);
        }
        for (; x < w; ++x) {
          scalar_px(x);
        }
      }
    }
  }

  if (metrics) {
    metrics->stage_name = "Enhance";
    metrics->kernel_ms = elapsed_ms;
    metrics->total_ms = elapsed_ms;
    const uint64_t frame_bytes = src.active_byte_size();
    metrics->bytes_read = frame_bytes;
    metrics->bytes_written = frame_bytes;
  }
}

}  // namespace deskcam_accel
