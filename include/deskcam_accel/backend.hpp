#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace deskcam_accel {

enum class BackendType : uint8_t {
  AUTO = 0,
  CPU_NAIVE = 1,
  CPU_SIMD = 2,
  GPU_CUDA = 3,
  GPU_VULKAN = 4,
};

struct BackendCapabilities {
  BackendType type = BackendType::CPU_NAIVE;
  std::string name;
  std::string device_name;
  bool available = false;
  bool supports_fp16 = false;
  size_t vram_bytes = 0;
  int32_t compute_units = 0;
};

[[nodiscard]] std::vector<BackendCapabilities> probe_backends();
[[nodiscard]] BackendType select_best_backend();
[[nodiscard]] std::string backend_to_string(BackendType type);
[[nodiscard]] std::optional<BackendType> backend_from_string(std::string_view name);
[[nodiscard]] std::string detect_cpu_brand();

}  // namespace deskcam_accel
