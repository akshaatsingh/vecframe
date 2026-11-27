#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "deskcam_accel/backend.hpp"
#include "deskcam_accel/buffer.hpp"
#include "deskcam_accel/filters.hpp"
#include "deskcam_accel/pipeline.hpp"

namespace deskcam_accel {
namespace {

void fill_synthetic_frame(FrameView& view) {
  for (int32_t y = 0; y < view.height; ++y) {
    uint8_t* row = view.row_ptr(y);
    for (int32_t x = 0; x < view.width; ++x) {
      // Sharp step edge in the middle + smooth gradients + high-frequency detail
      const bool right_half = x >= view.width / 2;
      const uint8_t base_r = right_half ? 210 : 35;
      const uint8_t r = static_cast<uint8_t>((base_r + (x * 7 + y * 3) % 40) & 0xFF);
      const uint8_t g = static_cast<uint8_t>((x * 255 / std::max(1, view.width - 1)) & 0xFF);
      const uint8_t b = static_cast<uint8_t>((y * 255 / std::max(1, view.height - 1)) & 0xFF);
      row[x * 4 + 0] = r;
      row[x * 4 + 1] = g;
      row[x * 4 + 2] = b;
      row[x * 4 + 3] = 242;  // Non-255 alpha to ensure alpha preservation is verified
    }
  }
}

void fill_center_mask(std::vector<uint8_t>& mask, int32_t w, int32_t h) {
  mask.resize(static_cast<size_t>(w) * h);
  const float cx = static_cast<float>(w) * 0.5f;
  const float cy = static_cast<float>(h) * 0.5f;
  const float rx = std::max(1.0f, static_cast<float>(w) * 0.25f);
  const float ry = std::max(1.0f, static_cast<float>(h) * 0.35f);
  for (int32_t y = 0; y < h; ++y) {
    for (int32_t x = 0; x < w; ++x) {
      const float dx = (static_cast<float>(x) - cx) / rx;
      const float dy = (static_cast<float>(y) - cy) / ry;
      const float d = dx * dx + dy * dy;
      uint8_t val = 0;
      if (d <= 0.8f) {
        val = 255;
      } else if (d < 1.2f) {
        val = static_cast<uint8_t>(std::lround((1.2f - d) / 0.4f * 255.0f));
      }
      mask[static_cast<size_t>(y) * w + x] = val;
    }
  }
}

struct ImageErrorMetrics {
  double psnr_db = 0.0;
  int max_abs_err = 0;
  int alpha_max_err = 0;
};

ImageErrorMetrics compare_frames(const FrameView& ref, const FrameView& test) {
  EXPECT_EQ(ref.width, test.width);
  EXPECT_EQ(ref.height, test.height);
  double mse = 0.0;
  int max_err = 0;
  int alpha_err = 0;
  const size_t rgb_samples = static_cast<size_t>(ref.width) * ref.height * 3u;

  for (int32_t y = 0; y < ref.height; ++y) {
    const uint8_t* rrow = ref.row_ptr(y);
    const uint8_t* trow = test.row_ptr(y);
    for (int32_t x = 0; x < ref.width; ++x) {
      for (int c = 0; c < 3; ++c) {
        const int diff = std::abs(static_cast<int>(rrow[x * 4 + c]) -
                                  static_cast<int>(trow[x * 4 + c]));
        max_err = std::max(max_err, diff);
        mse += static_cast<double>(diff * diff);
      }
      const int adiff =
          std::abs(static_cast<int>(rrow[x * 4 + 3]) - static_cast<int>(trow[x * 4 + 3]));
      alpha_err = std::max(alpha_err, adiff);
    }
  }

  mse /= static_cast<double>(rgb_samples);
  const double psnr = mse <= 1e-12 ? 99.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
  return ImageErrorMetrics{psnr, max_err, alpha_err};
}

TEST(CoreBufferTest, AlignedBufferAndFrameView) {
  AlignedBuffer buf;
  buf.ensure_frame(137, 93);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % AlignedBuffer::kAlignment, 0u);
  FrameView view = buf.view(137, 93, PixelFormat::BGRA8);
  ASSERT_TRUE(view.is_valid());
  EXPECT_EQ(view.width, 137);
  EXPECT_EQ(view.height, 93);
  EXPECT_EQ(view.stride, 137 * 4);
  EXPECT_EQ(view.format, PixelFormat::BGRA8);
}

TEST(Lut3DTest, ParseCubeAndIdentity) {
  const std::string cube_text = R"(
# Simple 2x2x2 cube
TITLE "Test Cube"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
)";
  Lut3D parsed = Lut3D::from_cube_string(cube_text);
  ASSERT_TRUE(parsed.is_valid());
  EXPECT_EQ(parsed.size, 2);
  EXPECT_EQ(parsed.title, "Test Cube");

  Lut3D id = Lut3D::identity(17);
  ASSERT_TRUE(id.is_valid());
  EXPECT_EQ(id.size, 17);
}

TEST(NaiveReferenceTest, GaussianBlurMaskPreservesForeground) {
  constexpr int32_t w = 137;
  constexpr int32_t h = 93;
  AlignedBuffer src_buf;
  AlignedBuffer dst_buf;
  src_buf.ensure_frame(w, h);
  dst_buf.ensure_frame(w, h);
  FrameView src = src_buf.view(w, h);
  FrameView dst = dst_buf.view(w, h);
  fill_synthetic_frame(src);

  std::vector<uint8_t> mask_data;
  fill_center_mask(mask_data, w, h);
  MaskView mask{mask_data.data(), w, h, w, MemorySpace::HOST};

  auto backend = create_backend(BackendType::CPU_NAIVE);
  StageMetrics metrics;
  backend->gaussian_blur(src, dst, mask, GaussianBlurParams{9, 4.5f, true}, &metrics);

  EXPECT_GT(metrics.kernel_ms, 0.0);
  // Center pixel has mask == 255 -> exact match with source
  const int cx = w / 2;
  const int cy = h / 2;
  for (int c = 0; c < 4; ++c) {
    EXPECT_EQ(dst.row_ptr(cy)[cx * 4 + c], src.row_ptr(cy)[cx * 4 + c]);
  }
}

TEST(NaiveReferenceTest, BilateralPreservesSharpEdgeAndAlpha) {
  constexpr int32_t w = 97;
  constexpr int32_t h = 65;
  AlignedBuffer src_buf;
  AlignedBuffer dst_buf;
  src_buf.ensure_frame(w, h);
  dst_buf.ensure_frame(w, h);
  FrameView src = src_buf.view(w, h);
  FrameView dst = dst_buf.view(w, h);
  fill_synthetic_frame(src);

  auto backend = create_backend(BackendType::CPU_NAIVE);
  backend->bilateral_filter(src, dst, BilateralParams{3, 3.0f, 15.0f, true});

  for (int32_t y = 0; y < h; ++y) {
    for (int32_t x = 0; x < w; ++x) {
      EXPECT_EQ(dst.row_ptr(y)[x * 4 + 3], 242);
    }
  }
  // Sharp step at w/2 should stay strongly separated across the edge
  const int edge_left = dst.row_ptr(h / 2)[(w / 2 - 2) * 4 + 0];
  const int edge_right = dst.row_ptr(h / 2)[(w / 2 + 2) * 4 + 0];
  EXPECT_GT(edge_right - edge_left, 100);
}

TEST(NaiveReferenceTest, ColorGradeIdentityIsLossless) {
  constexpr int32_t w = 137;
  constexpr int32_t h = 93;
  AlignedBuffer src_buf;
  AlignedBuffer dst_buf;
  src_buf.ensure_frame(w, h);
  dst_buf.ensure_frame(w, h);
  FrameView src = src_buf.view(w, h, PixelFormat::BGRA8);
  FrameView dst = dst_buf.view(w, h, PixelFormat::BGRA8);
  fill_synthetic_frame(src);

  auto id_lut = std::make_shared<Lut3D>(Lut3D::identity(33));
  ColorGradeParams params;
  params.intensity = 1.0f;
  params.exposure = 0.0f;
  params.contrast = 1.0f;
  params.aces_tonemap = false;
  params.lut = id_lut;

  auto backend = create_backend(BackendType::CPU_NAIVE);
  backend->color_grade(src, dst, params);

  auto err = compare_frames(src, dst);
  EXPECT_LE(err.max_abs_err, 0);
  EXPECT_EQ(err.alpha_max_err, 0);
}

TEST(CrossBackendAccuracyTest, AllAvailableBackendsMatchReference) {
  const auto caps = probe_backends();
  auto naive = create_backend(BackendType::CPU_NAIVE);

  const std::vector<std::pair<int32_t, int32_t>> resolutions = {
      {137, 93},    // Odd edge resolution
      {1280, 720},  // 720p
      {1920, 1080}, // 1080p
      {3840, 2160}, // 4K (tested on Gaussian + ColorGrade; Bilateral tested on <=1080p for fast CI)
  };

  auto teal_lut = std::make_shared<Lut3D>(Lut3D::preset("cinematic_teal_orange"));

  for (const auto& cap : caps) {
    if (!cap.available || cap.type == BackendType::CPU_NAIVE) {
      continue;
    }
    auto backend = create_backend(cap.type);

    for (const auto& [w, h] : resolutions) {
      AlignedBuffer src_buf;
      AlignedBuffer ref_buf;
      AlignedBuffer dst_buf;
      src_buf.ensure_frame(w, h);
      ref_buf.ensure_frame(w, h);
      dst_buf.ensure_frame(w, h);

      FrameView src = src_buf.view(w, h, PixelFormat::RGBA8);
      FrameView ref = ref_buf.view(w, h, PixelFormat::RGBA8);
      FrameView dst = dst_buf.view(w, h, PixelFormat::RGBA8);
      fill_synthetic_frame(src);

      std::vector<uint8_t> mask_data;
      fill_center_mask(mask_data, w, h);
      MaskView mask{mask_data.data(), w, h, w, MemorySpace::HOST};

      // 1. Gaussian Blur (with mask)
      GaussianBlurParams gparams{7, 3.5f, true};
      naive->gaussian_blur(src, ref, mask, gparams);
      backend->gaussian_blur(src, dst, mask, gparams);
      auto g_err = compare_frames(ref, dst);
      EXPECT_GT(g_err.psnr_db, 50.0) << cap.name << " Gaussian " << w << "x" << h;
      EXPECT_LE(g_err.max_abs_err, 1) << cap.name << " Gaussian " << w << "x" << h;
      EXPECT_EQ(g_err.alpha_max_err, 0) << cap.name << " Gaussian alpha " << w << "x" << h;

      // 2. Color Grade (3D LUT + ACES + exposure + saturation + temperature)
      ColorGradeParams cparams{0.85f, 0.2f, 1.08f, 1.2f, 0.25f, true, teal_lut, true};
      naive->color_grade(src, ref, cparams);
      backend->color_grade(src, dst, cparams);
      auto c_err = compare_frames(ref, dst);
      EXPECT_GT(c_err.psnr_db, 50.0) << cap.name << " ColorGrade " << w << "x" << h;
      EXPECT_LE(c_err.max_abs_err, 1) << cap.name << " ColorGrade " << w << "x" << h;
      EXPECT_EQ(c_err.alpha_max_err, 0) << cap.name << " ColorGrade alpha " << w << "x" << h;

      // 3. Enhance (3x3 Unsharp Mask + Studio Vignette)
      EnhanceParams eparams{0.45f, 0.35f, true};
      naive->enhance(src, ref, eparams);
      backend->enhance(src, dst, eparams);
      auto e_err = compare_frames(ref, dst);
      EXPECT_GT(e_err.psnr_db, 50.0) << cap.name << " Enhance " << w << "x" << h;
      EXPECT_LE(e_err.max_abs_err, 1) << cap.name << " Enhance " << w << "x" << h;
      EXPECT_EQ(e_err.alpha_max_err, 0) << cap.name << " Enhance alpha " << w << "x" << h;

      // 4. Bilateral Filter (odd, 720p, 1080p; 4K covered in benchmarks)
      if (w <= 1920) {
        BilateralParams bparams{3, 3.0f, 25.0f, true};
        naive->bilateral_filter(src, ref, bparams);
        backend->bilateral_filter(src, dst, bparams);
        auto b_err = compare_frames(ref, dst);
        EXPECT_GT(b_err.psnr_db, 50.0) << cap.name << " Bilateral " << w << "x" << h;
        EXPECT_LE(b_err.max_abs_err, 1) << cap.name << " Bilateral " << w << "x" << h;
        EXPECT_EQ(b_err.alpha_max_err, 0) << cap.name << " Bilateral alpha " << w << "x" << h;
      }
    }
  }
}

}  // namespace
}  // namespace deskcam_accel
