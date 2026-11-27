#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace deskcam_accel {

struct GaussianBlurParams {
  int32_t radius = 7;  // Valid range: [0, 15] -> up to 31x31 separable kernel
  float sigma = 4.0f;  // <= 0 auto-computes from radius
  bool enabled = true;
};

struct BilateralParams {
  int32_t radius = 4;         // Valid range: [1, 12]
  float sigma_space = 4.0f;   // Spatial Gaussian sigma
  float sigma_color = 28.0f;  // Range sigma in [0..255] space
  bool enabled = true;
};

struct Lut3D {
  int32_t size = 0;  // e.g. 17, 33, 65
  std::string title = "Identity";
  std::array<float, 3> domain_min{0.0f, 0.0f, 0.0f};
  std::array<float, 3> domain_max{1.0f, 1.0f, 1.0f};
  // Tightly packed RGBA float4 per entry (size^3 * 4 floats) for SIMD/GPU texture alignment.
  // Indexed as ((b * size + g) * size + r) * 4 + c.
  std::vector<float> table;

  [[nodiscard]] bool is_valid() const noexcept {
    return size >= 2 && table.size() == static_cast<size_t>(size) * size * size * 4u;
  }

  static Lut3D identity(int32_t size = 33);
  static Lut3D from_cube_file(const std::string& path);
  static Lut3D from_cube_string(std::string_view content);
  static Lut3D preset(std::string_view preset_name);
  static std::vector<std::string> available_presets();
};

struct ColorGradeParams {
  float intensity = 1.0f;     // [0.0, 1.0]
  float exposure = 0.0f;      // [-2.0, 2.0] EV stops
  float contrast = 1.0f;      // [0.5, 1.5]
  float saturation = 1.0f;    // [0.0, 2.0]
  float temperature = 0.0f;   // [-1.0, 1.0] cool <-> warm
  bool aces_tonemap = false;  // Optional ACES filmic tone curve before LUT lookup
  std::shared_ptr<const Lut3D> lut;
  bool enabled = true;
};

struct EnhanceParams {
  float sharpen = 0.25f;   // [0.0, 1.5] unsharp mask strength
  float vignette = 0.15f;  // [0.0, 1.0] radial studio falloff
  bool enabled = true;
};

enum class FilterType : uint8_t {
  GAUSSIAN_BLUR = 0,
  BILATERAL = 1,
  COLOR_GRADE = 2,
  ENHANCE = 3,
};

struct FilterStage {
  FilterType type = FilterType::GAUSSIAN_BLUR;
  std::variant<GaussianBlurParams, BilateralParams, ColorGradeParams, EnhanceParams> params;

  static FilterStage gaussian(GaussianBlurParams p) {
    return FilterStage{FilterType::GAUSSIAN_BLUR, p};
  }
  static FilterStage bilateral(BilateralParams p) { return FilterStage{FilterType::BILATERAL, p}; }
  static FilterStage color_grade(ColorGradeParams p) {
    return FilterStage{FilterType::COLOR_GRADE, std::move(p)};
  }
  static FilterStage enhance(EnhanceParams p) { return FilterStage{FilterType::ENHANCE, p}; }
};

// Builds normalized 1D Gaussian weights of length (2 * radius + 1).
std::vector<float> build_gaussian_kernel_1d(int32_t radius, float sigma);

}  // namespace deskcam_accel
