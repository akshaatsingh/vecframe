#include "deskcam_accel/filters.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace deskcam_accel {

namespace {

inline float clamp01(float v) noexcept {
  return std::clamp(v, 0.0f, 1.0f);
}

inline float smoothstep(float edge0, float edge1, float x) noexcept {
  const float t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3.0f - 2.0f * t);
}

template <typename Fn>
Lut3D generate_procedural_lut(int32_t size, std::string title, Fn&& fn) {
  Lut3D lut;
  lut.size = size;
  lut.title = std::move(title);
  lut.table.resize(static_cast<size_t>(size) * size * size * 4u);

  const float inv = 1.0f / static_cast<float>(size - 1);
  for (int32_t b = 0; b < size; ++b) {
    const float fb = static_cast<float>(b) * inv;
    for (int32_t g = 0; g < size; ++g) {
      const float fg = static_cast<float>(g) * inv;
      for (int32_t r = 0; r < size; ++r) {
        const float fr = static_cast<float>(r) * inv;
        const size_t idx =
            (static_cast<size_t>(b) * size * size + static_cast<size_t>(g) * size + r) * 4u;
        auto out = fn(fr, fg, fb);
        lut.table[idx + 0] = clamp01(out[0]);
        lut.table[idx + 1] = clamp01(out[1]);
        lut.table[idx + 2] = clamp01(out[2]);
        lut.table[idx + 3] = 1.0f;
      }
    }
  }
  return lut;
}

}  // namespace

std::vector<float> build_gaussian_kernel_1d(int32_t radius, float sigma) {
  const int32_t r = std::clamp(radius, 0, 15);
  const int32_t len = 2 * r + 1;
  std::vector<float> kernel(static_cast<size_t>(len), 0.0f);
  if (r == 0) {
    kernel[0] = 1.0f;
    return kernel;
  }

  const float eff_sigma =
      sigma > 0.0f ? sigma : std::max(0.3f * static_cast<float>(r - 1) + 0.8f, 0.5f);
  const float inv_2sigma2 = 1.0f / (2.0f * eff_sigma * eff_sigma);

  double sum = 0.0;
  for (int32_t i = -r; i <= r; ++i) {
    const float w = std::exp(-static_cast<float>(i * i) * inv_2sigma2);
    kernel[static_cast<size_t>(i + r)] = w;
    sum += static_cast<double>(w);
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  for (float& w : kernel) {
    w *= inv_sum;
  }
  return kernel;
}

Lut3D Lut3D::identity(int32_t size) {
  const int32_t n = std::clamp(size, 2, 65);
  return generate_procedural_lut(
      n, "Identity", [](float r, float g, float b) { return std::array<float, 3>{r, g, b}; });
}

Lut3D Lut3D::from_cube_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open .cube LUT file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return from_cube_string(oss.str());
}

Lut3D Lut3D::from_cube_string(std::string_view content) {
  Lut3D lut;
  lut.title = "Custom .cube";
  std::vector<float> raw_rgb;

  std::istringstream iss{std::string(content)};
  std::string line;
  while (std::getline(iss, line)) {
    // Strip comments and trim whitespace.
    const size_t hash_pos = line.find('#');
    if (hash_pos != std::string::npos) {
      line.resize(hash_pos);
    }
    const size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      continue;
    }
    const size_t last = line.find_last_not_of(" \t\r\n");
    line = line.substr(first, last - first + 1);

    if (line.rfind("TITLE", 0) == 0) {
      const size_t q1 = line.find('"');
      const size_t q2 = line.rfind('"');
      if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1) {
        lut.title = line.substr(q1 + 1, q2 - q1 - 1);
      }
      continue;
    }
    if (line.rfind("LUT_3D_SIZE", 0) == 0) {
      std::istringstream ls(line.substr(11));
      ls >> lut.size;
      if (lut.size < 2 || lut.size > 129) {
        throw std::runtime_error("Invalid LUT_3D_SIZE in .cube file");
      }
      raw_rgb.reserve(static_cast<size_t>(lut.size) * lut.size * lut.size * 3u);
      continue;
    }
    if (line.rfind("DOMAIN_MIN", 0) == 0) {
      std::istringstream ls(line.substr(10));
      ls >> lut.domain_min[0] >> lut.domain_min[1] >> lut.domain_min[2];
      continue;
    }
    if (line.rfind("DOMAIN_MAX", 0) == 0) {
      std::istringstream ls(line.substr(10));
      ls >> lut.domain_max[0] >> lut.domain_max[1] >> lut.domain_max[2];
      continue;
    }
    if (line.rfind("LUT_1D_SIZE", 0) == 0) {
      throw std::runtime_error("1D .cube LUTs are not supported; expected LUT_3D_SIZE");
    }

    std::istringstream ls(line);
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    if (ls >> r >> g >> b) {
      raw_rgb.push_back(r);
      raw_rgb.push_back(g);
      raw_rgb.push_back(b);
    }
  }

  if (lut.size < 2) {
    throw std::runtime_error("Missing LUT_3D_SIZE in .cube file");
  }
  const size_t expected_entries = static_cast<size_t>(lut.size) * lut.size * lut.size;
  if (raw_rgb.size() != expected_entries * 3u) {
    throw std::runtime_error("Mismatched entry count in .cube file");
  }

  lut.table.resize(expected_entries * 4u);
  for (size_t i = 0; i < expected_entries; ++i) {
    lut.table[i * 4 + 0] = raw_rgb[i * 3 + 0];
    lut.table[i * 4 + 1] = raw_rgb[i * 3 + 1];
    lut.table[i * 4 + 2] = raw_rgb[i * 3 + 2];
    lut.table[i * 4 + 3] = 1.0f;
  }
  return lut;
}

Lut3D Lut3D::preset(std::string_view preset_name) {
  constexpr int32_t kSize = 33;
  if (preset_name == "cinematic_teal_orange") {
    return generate_procedural_lut(kSize, "Cinematic Teal & Orange", [](float r, float g, float b) {
      const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
      const float shadow_w = 1.0f - smoothstep(0.08f, 0.52f, luma);
      const float hi_w = smoothstep(0.42f, 0.90f, luma);
      // Push shadows toward cool teal, highlights toward warm amber, mild S-curve.
      float rr = r - 0.06f * shadow_w + 0.09f * hi_w;
      float gg = g + 0.02f * shadow_w + 0.03f * hi_w;
      float bb = b + 0.11f * shadow_w - 0.08f * hi_w;
      rr = smoothstep(-0.04f, 1.04f, rr);
      gg = smoothstep(-0.02f, 1.02f, gg);
      bb = smoothstep(-0.03f, 1.03f, bb);
      return std::array<float, 3>{rr, gg, bb};
    });
  }
  if (preset_name == "kodak_2383") {
    return generate_procedural_lut(kSize, "Kodak 2383 Print", [](float r, float g, float b) {
      // Classic print film curve: lifted blacks, rich mid-contrast, subtle warm highlights.
      auto curve = [](float x) {
        return 0.015f + 0.97f * (x * x * (3.0f - 2.0f * x) * 0.65f + x * 0.35f);
      };
      const float rr = curve(r) * 1.03f;
      const float gg = curve(g) * 1.00f;
      const float bb = curve(b) * 0.95f + 0.01f;
      return std::array<float, 3>{rr, gg, bb};
    });
  }
  if (preset_name == "crisp_daylight") {
    return generate_procedural_lut(kSize, "Crisp Daylight", [](float r, float g, float b) {
      const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
      const float sat = 1.14f;
      const float rr = luma + (r - luma) * sat + 0.01f;
      const float gg = luma + (g - luma) * sat + 0.01f;
      const float bb = luma + (b - luma) * sat + 0.02f;
      return std::array<float, 3>{rr, gg, bb};
    });
  }
  if (preset_name == "cyberpunk_neon") {
    return generate_procedural_lut(kSize, "Cyberpunk Neon", [](float r, float g, float b) {
      const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
      const float shadow_w = 1.0f - smoothstep(0.10f, 0.55f, luma);
      const float hi_w = smoothstep(0.45f, 0.95f, luma);
      const float rr = r * 1.06f + 0.14f * hi_w - 0.05f * shadow_w;
      const float gg = g * 0.92f + 0.08f * shadow_w;
      const float bb = b * 1.10f + 0.16f * shadow_w + 0.06f * hi_w;
      return std::array<float, 3>{rr, gg, bb};
    });
  }
  if (preset_name == "noir_contrast") {
    return generate_procedural_lut(kSize, "Noir High-Contrast", [](float r, float g, float b) {
      const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
      const float c = smoothstep(0.05f, 0.95f, luma);
      // Slight silver-halide cool tint
      return std::array<float, 3>{c * 0.98f, c * 0.99f, c * 1.02f};
    });
  }
  return identity(kSize);
}

std::vector<std::string> Lut3D::available_presets() {
  return {
      "identity",       "cinematic_teal_orange", "kodak_2383",
      "crisp_daylight", "cyberpunk_neon",        "noir_contrast",
  };
}

}  // namespace deskcam_accel
