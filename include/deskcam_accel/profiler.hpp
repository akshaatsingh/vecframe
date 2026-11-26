#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "deskcam_accel/backend.hpp"

namespace deskcam_accel {

struct StageMetrics {
  std::string stage_name;
  double h2d_ms = 0.0;
  double kernel_ms = 0.0;
  double d2h_ms = 0.0;
  double total_ms = 0.0;
  uint64_t bytes_read = 0;
  uint64_t bytes_written = 0;

  [[nodiscard]] double bandwidth_gbps() const noexcept {
    if (kernel_ms <= 0.0) {
      return 0.0;
    }
    const double sec = kernel_ms * 1e-3;
    return static_cast<double>(bytes_read + bytes_written) / (sec * 1e9);
  }
};

struct FrameTelemetry {
  BackendType backend = BackendType::CPU_NAIVE;
  std::string backend_name;
  std::string device_name;
  int32_t width = 0;
  int32_t height = 0;
  double h2d_ms = 0.0;
  double kernel_ms = 0.0;
  double d2h_ms = 0.0;
  double total_ms = 0.0;
  double fps = 0.0;
  double bandwidth_gbps = 0.0;
  uint64_t bytes_processed = 0;
  std::vector<StageMetrics> stages;
};

class ScopedCpuTimer {
 public:
  explicit ScopedCpuTimer(double& out_ms) noexcept
      : out_ms_(out_ms), start_(std::chrono::steady_clock::now()) {}

  ~ScopedCpuTimer() {
    const auto end = std::chrono::steady_clock::now();
    out_ms_ = std::chrono::duration<double, std::milli>(end - start_).count();
  }

  ScopedCpuTimer(const ScopedCpuTimer&) = delete;
  ScopedCpuTimer& operator=(const ScopedCpuTimer&) = delete;

 private:
  double& out_ms_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace deskcam_accel
