#include "naive_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace deskcam_accel {

namespace {

inline uint8_t clamp_u8(float v) noexcept {
  const int iv = static_cast<int>(std::lround(v));
  return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

inline float clamp01(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

inline float aces_filmic(float x) noexcept {
  const float num = x * (2.51f * x + 0.03f);
  const float den = x * (2.43f * x + 0.59f) + 0.14f;
  return clamp01(num / den);
}

}  // namespace

BackendCapabilities NaiveCpuBackend::capabilities() const {
  BackendCapabilities caps;
  caps.type = BackendType::CPU_NAIVE;
  caps.name = "Naive C++20";
  caps.device_name = detect_cpu_brand();
  caps.available = true;
  caps.supports_fp16 = false;
  caps.compute_units = static_cast<int32_t>(std::thread::hardware_concurrency());
  return caps;
}

void NaiveCpuBackend::gaussian_blur(const FrameView& src, FrameView& dst, const MaskView& mask,
                                    const GaussianBlurParams& params, StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height) {
    throw std::invalid_argument("gaussian_blur: invalid FrameView dimensions");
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
      const size_t float_count = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
      if (temp_float_.size() < float_count) {
        temp_float_.resize(float_count);
      }

      // Pass 1: Horizontal separable convolution -> temp_float_
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* row = src.const_row_ptr(y);
        float* out_row = temp_float_.data() + static_cast<size_t>(y) * w * 4u;
        for (int32_t x = 0; x < w; ++x) {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          float acc2 = 0.0f;
          for (int32_t k = -r; k <= r; ++k) {
            const int32_t sx = std::clamp(x + k, 0, w - 1);
            const float wt = kernel[static_cast<size_t>(k + r)];
            const uint8_t* p = row + sx * 4;
            acc0 += static_cast<float>(p[0]) * wt;
            acc1 += static_cast<float>(p[1]) * wt;
            acc2 += static_cast<float>(p[2]) * wt;
          }
          out_row[x * 4 + 0] = acc0;
          out_row[x * 4 + 1] = acc1;
          out_row[x * 4 + 2] = acc2;
          out_row[x * 4 + 3] = static_cast<float>(row[x * 4 + 3]);
        }
      }

      // Pass 2: Vertical separable convolution + mask-aware blend -> dst
      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = src.const_row_ptr(y);
        uint8_t* dst_row = dst.row_ptr(y);
        const uint8_t* mask_row = has_mask ? mask.row_ptr(y) : nullptr;
        for (int32_t x = 0; x < w; ++x) {
          float acc0 = 0.0f;
          float acc1 = 0.0f;
          float acc2 = 0.0f;
          for (int32_t k = -r; k <= r; ++k) {
            const int32_t sy = std::clamp(y + k, 0, h - 1);
            const float wt = kernel[static_cast<size_t>(k + r)];
            const float* p = temp_float_.data() + (static_cast<size_t>(sy) * w + x) * 4u;
            acc0 += p[0] * wt;
            acc1 += p[1] * wt;
            acc2 += p[2] * wt;
          }

          if (mask_row) {
            // mask == 255 -> foreground sharp (src), mask == 0 -> blurred background
            const float fg_alpha = static_cast<float>(mask_row[x]) * (1.0f / 255.0f);
            const float bg_alpha = 1.0f - fg_alpha;
            acc0 = acc0 * bg_alpha + static_cast<float>(src_row[x * 4 + 0]) * fg_alpha;
            acc1 = acc1 * bg_alpha + static_cast<float>(src_row[x * 4 + 1]) * fg_alpha;
            acc2 = acc2 * bg_alpha + static_cast<float>(src_row[x * 4 + 2]) * fg_alpha;
          }

          dst_row[x * 4 + 0] = clamp_u8(acc0);
          dst_row[x * 4 + 1] = clamp_u8(acc1);
          dst_row[x * 4 + 2] = clamp_u8(acc2);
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

void NaiveCpuBackend::bilateral_filter(const FrameView& src, FrameView& dst,
                                       const BilateralParams& params, StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height) {
    throw std::invalid_argument("bilateral_filter: invalid FrameView dimensions");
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

      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* center_row = src.const_row_ptr(y);
        uint8_t* dst_row = dst.row_ptr(y);
        for (int32_t x = 0; x < w; ++x) {
          const float c0 = static_cast<float>(center_row[x * 4 + 0]);
          const float c1 = static_cast<float>(center_row[x * 4 + 1]);
          const float c2 = static_cast<float>(center_row[x * 4 + 2]);

          float sum0 = 0.0f;
          float sum1 = 0.0f;
          float sum2 = 0.0f;
          float w_sum = 0.0f;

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

              const float w_sp = sp_row[dx + r];
              const float w_rng = std::exp(-dist2 * inv_2sc2);
              const float wt = w_sp * w_rng;

              sum0 += p0 * wt;
              sum1 += p1 * wt;
              sum2 += p2 * wt;
              w_sum += wt;
            }
          }

          const float inv_w = w_sum > 1e-7f ? (1.0f / w_sum) : 1.0f;
          dst_row[x * 4 + 0] = clamp_u8(sum0 * inv_w);
          dst_row[x * 4 + 1] = clamp_u8(sum1 * inv_w);
          dst_row[x * 4 + 2] = clamp_u8(sum2 * inv_w);
          dst_row[x * 4 + 3] = center_row[x * 4 + 3];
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

void NaiveCpuBackend::color_grade(const FrameView& src, FrameView& dst,
                                  const ColorGradeParams& params, StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height ||
      src.format != dst.format) {
    throw std::invalid_argument("color_grade: invalid FrameView dimensions or format");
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
      const float intensity = clamp01(params.intensity);
      const bool has_lut = params.lut && params.lut->is_valid();
      const Lut3D* lut = has_lut ? params.lut.get() : nullptr;

      const bool is_bgra = (src.format == PixelFormat::BGRA8);
      const int idx_r = is_bgra ? 2 : 0;
      const int idx_g = 1;
      const int idx_b = is_bgra ? 0 : 2;

      for (int32_t y = 0; y < h; ++y) {
        const uint8_t* src_row = src.const_row_ptr(y);
        uint8_t* dst_row = dst.row_ptr(y);
        for (int32_t x = 0; x < w; ++x) {
          const uint8_t* sp = src_row + x * 4;
          const float orig_r = static_cast<float>(sp[idx_r]) * (1.0f / 255.0f);
          const float orig_g = static_cast<float>(sp[idx_g]) * (1.0f / 255.0f);
          const float orig_b = static_cast<float>(sp[idx_b]) * (1.0f / 255.0f);

          float r = clamp01(((orig_r * exp_mul - 0.5f) * contrast + 0.5f) * temp_r);
          float g = clamp01((orig_g * exp_mul - 0.5f) * contrast + 0.5f);
          float b = clamp01(((orig_b * exp_mul - 0.5f) * contrast + 0.5f) * temp_b);

          if (std::abs(saturation - 1.0f) > 1e-5f) {
            const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            r = clamp01(luma + (r - luma) * saturation);
            g = clamp01(luma + (g - luma) * saturation);
            b = clamp01(luma + (b - luma) * saturation);
          }

          if (params.aces_tonemap) {
            r = aces_filmic(r);
            g = aces_filmic(g);
            b = aces_filmic(b);
          }

          if (lut) {
            const int32_t N = lut->size;
            const float scale = static_cast<float>(N - 1);
            const float nr = clamp01((r - lut->domain_min[0]) /
                                     std::max(lut->domain_max[0] - lut->domain_min[0], 1e-6f)) *
                             scale;
            const float ng = clamp01((g - lut->domain_min[1]) /
                                     std::max(lut->domain_max[1] - lut->domain_min[1], 1e-6f)) *
                             scale;
            const float nb = clamp01((b - lut->domain_min[2]) /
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
              const size_t offset =
                  (static_cast<size_t>(bb) * N * N + static_cast<size_t>(gg) * N + rr) * 4u;
              return lut->table[offset + static_cast<size_t>(c)];
            };

            auto trilerp = [&](int c) -> float {
              const float c000 = sample(r0, g0, b0, c);
              const float c100 = sample(r1, g0, b0, c);
              const float c010 = sample(r0, g1, b0, c);
              const float c110 = sample(r1, g1, b0, c);
              const float c001 = sample(r0, g0, b1, c);
              const float c101 = sample(r1, g0, b1, c);
              const float c011 = sample(r0, g1, b1, c);
              const float c111 = sample(r1, g1, b1, c);

              const float c00 = c000 + (c100 - c000) * fr;
              const float c10 = c010 + (c110 - c010) * fr;
              const float c01 = c001 + (c101 - c001) * fr;
              const float c11 = c011 + (c111 - c011) * fr;

              const float c0 = c00 + (c10 - c00) * fg;
              const float c1 = c01 + (c11 - c01) * fg;
              return c0 + (c1 - c0) * fb;
            };

            r = trilerp(0);
            g = trilerp(1);
            b = trilerp(2);
          }

          const float out_r = orig_r + (r - orig_r) * intensity;
          const float out_g = orig_g + (g - orig_g) * intensity;
          const float out_b = orig_b + (b - orig_b) * intensity;

          uint8_t* dp = dst_row + x * 4;
          dp[idx_r] = clamp_u8(out_r * 255.0f);
          dp[idx_g] = clamp_u8(out_g * 255.0f);
          dp[idx_b] = clamp_u8(out_b * 255.0f);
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

void NaiveCpuBackend::enhance(const FrameView& src, FrameView& dst, const EnhanceParams& params,
                              StageMetrics* metrics) {
  if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height ||
      src.format != dst.format) {
    throw std::invalid_argument("enhance: invalid FrameView dimensions or format");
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

      for (int32_t y = 0; y < h; ++y) {
        const int32_t ym = std::max(0, y - 1);
        const int32_t yp = std::min(h - 1, y + 1);
        const uint8_t* row_t = src.const_row_ptr(ym);
        const uint8_t* row_c = src.const_row_ptr(y);
        const uint8_t* row_b = src.const_row_ptr(yp);
        uint8_t* dst_row = dst.row_ptr(y);

        const float ny = (static_cast<float>(y) + 0.5f) * inv_h - 1.0f;
        const float ny2 = ny * ny;

        for (int32_t x = 0; x < w; ++x) {
          const int32_t xm = std::max(0, x - 1);
          const int32_t xp = std::min(w - 1, x + 1);
          const uint8_t* pc = row_c + x * 4;
          const uint8_t* pl = row_c + xm * 4;
          const uint8_t* pr = row_c + xp * 4;
          const uint8_t* pt = row_t + x * 4;
          const uint8_t* pb = row_b + x * 4;

          const float nx = (static_cast<float>(x) + 0.5f) * inv_w - 1.0f;
          const float vig = std::max(0.0f, 1.0f - vignette * 0.45f * (nx * nx + ny2));

          for (int c = 0; c < 3; ++c) {
            const float center = static_cast<float>(pc[c]);
            const float blur4 = 0.25f * (static_cast<float>(pl[c]) + static_cast<float>(pr[c]) +
                                         static_cast<float>(pt[c]) + static_cast<float>(pb[c]));
            const float sharp = std::clamp(center + sharpen * (center - blur4), 0.0f, 255.0f);
            dst_row[x * 4 + c] = clamp_u8(sharp * vig);
          }
          dst_row[x * 4 + 3] = pc[3];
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
