#include "deskcam_accel/pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "../cpu_naive/naive_backend.hpp"

#ifdef DESKCAM_HAS_SIMD
#include "../cpu_simd/simd_backend.hpp"
#endif

#ifdef DESKCAM_HAS_CUDA
#include "../gpu_cuda/cuda_backend.hpp"
#endif

#ifdef DESKCAM_HAS_VULKAN
#include "../gpu_vulkan/vulkan_backend.hpp"
#endif

#if defined(_WIN32)
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <string>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace deskcam_accel {

std::string detect_cpu_brand() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  int regs[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
  __cpuid(regs, 0x80000000);
#else
  __cpuid(0x80000000, regs[0], regs[1], regs[2], regs[3]);
#endif
  if (static_cast<unsigned int>(regs[0]) >= 0x80000004u) {
    char brand[49] = {};
    for (int i = 0; i < 3; ++i) {
#if defined(_MSC_VER)
      __cpuid(regs, 0x80000002 + i);
#else
      __cpuid(0x80000002 + i, regs[0], regs[1], regs[2], regs[3]);
#endif
      std::memcpy(brand + i * 16, regs, 16);
    }
    std::string result(brand);
    const size_t first = result.find_first_not_of(" \t");
    if (first != std::string::npos) {
      result = result.substr(first);
    }
    const size_t last = result.find_last_not_of(" \t");
    if (last != std::string::npos) {
      result.resize(last + 1);
    }
    if (!result.empty()) {
      return result;
    }
  }
#endif
  return "Generic x86_64 CPU";
}

std::string backend_to_string(BackendType type) {
  switch (type) {
    case BackendType::AUTO:
      return "auto";
    case BackendType::CPU_NAIVE:
      return "cpu_naive";
    case BackendType::CPU_SIMD:
      return "cpu_simd";
    case BackendType::GPU_CUDA:
      return "gpu_cuda";
    case BackendType::GPU_VULKAN:
      return "gpu_vulkan";
  }
  return "cpu_naive";
}

std::optional<BackendType> backend_from_string(std::string_view name) {
  std::string lower;
  lower.reserve(name.size());
  for (char c : name) {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (lower == "auto")
    return BackendType::AUTO;
  if (lower == "cpu_naive" || lower == "naive")
    return BackendType::CPU_NAIVE;
  if (lower == "cpu_simd" || lower == "simd" || lower == "avx2")
    return BackendType::CPU_SIMD;
  if (lower == "gpu_cuda" || lower == "cuda")
    return BackendType::GPU_CUDA;
  if (lower == "gpu_vulkan" || lower == "vulkan")
    return BackendType::GPU_VULKAN;
  return std::nullopt;
}

std::vector<BackendCapabilities> probe_backends() {
  std::vector<BackendCapabilities> list;

  // 1. Naive CPU (always available)
  {
    NaiveCpuBackend naive;
    list.push_back(naive.capabilities());
  }

  // 2. AVX2 SIMD + OpenMP
#ifdef DESKCAM_HAS_SIMD
  {
    SimdCpuBackend simd;
    list.push_back(simd.capabilities());
  }
#else
  list.push_back(BackendCapabilities{BackendType::CPU_SIMD, "AVX2 + FMA + OpenMP",
                                     detect_cpu_brand(), false, false, 0, 0});
#endif

  // 3. NVIDIA CUDA
#ifdef DESKCAM_HAS_CUDA
  list.push_back(probe_cuda_capabilities());
#else
  list.push_back(BackendCapabilities{BackendType::GPU_CUDA, "NVIDIA CUDA",
                                     "CUDA Toolkit not compiled", false, false, 0, 0});
#endif

  // 4. Vulkan Compute
#ifdef DESKCAM_HAS_VULKAN
  list.push_back(probe_vulkan_capabilities());
#else
  list.push_back(BackendCapabilities{BackendType::GPU_VULKAN, "Vulkan Compute",
                                     "Vulkan backend not compiled", false, false, 0, 0});
#endif

  return list;
}

BackendType select_best_backend() {
  const auto caps = probe_backends();
  auto is_avail = [&](BackendType t) {
    return std::any_of(caps.begin(), caps.end(),
                       [&](const auto& c) { return c.type == t && c.available; });
  };
  if (is_avail(BackendType::GPU_CUDA))
    return BackendType::GPU_CUDA;
  if (is_avail(BackendType::GPU_VULKAN))
    return BackendType::GPU_VULKAN;
  if (is_avail(BackendType::CPU_SIMD))
    return BackendType::CPU_SIMD;
  return BackendType::CPU_NAIVE;
}

std::unique_ptr<IFilterBackend> create_backend(BackendType type) {
  if (type == BackendType::AUTO) {
    type = select_best_backend();
  }
  switch (type) {
    case BackendType::CPU_NAIVE:
      return std::make_unique<NaiveCpuBackend>();
    case BackendType::CPU_SIMD:
#ifdef DESKCAM_HAS_SIMD
      return std::make_unique<SimdCpuBackend>();
#else
      throw std::runtime_error("CPU_SIMD backend is not enabled in this build");
#endif
    case BackendType::GPU_CUDA:
#ifdef DESKCAM_HAS_CUDA
      if (probe_cuda_capabilities().available) {
        return create_cuda_backend();
      }
      throw std::runtime_error("No CUDA-capable GPU detected at runtime");
#else
      throw std::runtime_error("GPU_CUDA backend is not enabled in this build");
#endif
    case BackendType::GPU_VULKAN:
#ifdef DESKCAM_HAS_VULKAN
      if (probe_vulkan_capabilities().available) {
        return create_vulkan_backend();
      }
      throw std::runtime_error("No Vulkan Compute device detected at runtime");
#else
      throw std::runtime_error("GPU_VULKAN backend is not enabled in this build");
#endif
    case BackendType::AUTO:
      break;
  }
  return std::make_unique<NaiveCpuBackend>();
}

FrameTelemetry IFilterBackend::run_pipeline(const FrameView& src, FrameView& dst,
                                            const MaskView& mask,
                                            const std::vector<FilterStage>& stages) {
  if (!src.is_valid() || !dst.is_valid()) {
    throw std::invalid_argument("Invalid src or dst FrameView");
  }
  if (src.width != dst.width || src.height != dst.height || src.format != dst.format) {
    throw std::invalid_argument("src and dst dimensions/formats must match");
  }

  std::vector<const FilterStage*> active;
  active.reserve(stages.size());
  for (const auto& s : stages) {
    bool enabled = true;
    std::visit([&](const auto& p) { enabled = p.enabled; }, s.params);
    if (enabled) {
      active.push_back(&s);
    }
  }

  FrameTelemetry telemetry;
  const auto caps = capabilities();
  telemetry.backend = caps.type;
  telemetry.backend_name = caps.name;
  telemetry.device_name = caps.device_name;
  telemetry.width = src.width;
  telemetry.height = src.height;

  const auto t_start = std::chrono::steady_clock::now();

  if (active.empty()) {
    for (int32_t y = 0; y < src.height; ++y) {
      std::memcpy(dst.row_ptr(y), src.const_row_ptr(y), src.row_bytes());
    }
    const auto t_end = std::chrono::steady_clock::now();
    telemetry.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    telemetry.kernel_ms = telemetry.total_ms;
    telemetry.bytes_processed = src.active_byte_size() * 2u;
    telemetry.fps = telemetry.total_ms > 0.0 ? 1000.0 / telemetry.total_ms : 0.0;
    telemetry.bandwidth_gbps =
        telemetry.kernel_ms > 0.0
            ? static_cast<double>(telemetry.bytes_processed) / (telemetry.kernel_ms * 1e6)
            : 0.0;
    return telemetry;
  }

  scratch_a_.ensure_frame(src.width, src.height, src.stride);
  scratch_b_.ensure_frame(src.width, src.height, src.stride);

  FrameView ping = scratch_a_.view(src.width, src.height, src.format, src.stride);
  FrameView pong = scratch_b_.view(src.width, src.height, src.format, src.stride);

  const FrameView* cur_src = &src;
  for (size_t i = 0; i < active.size(); ++i) {
    const bool is_last = (i + 1 == active.size());
    FrameView* cur_dst = is_last ? &dst : ((i % 2 == 0) ? &ping : &pong);

    StageMetrics sm;
    const auto& st = *active[i];
    switch (st.type) {
      case FilterType::GAUSSIAN_BLUR:
        gaussian_blur(*cur_src, *cur_dst, mask, std::get<GaussianBlurParams>(st.params), &sm);
        break;
      case FilterType::BILATERAL:
        bilateral_filter(*cur_src, *cur_dst, std::get<BilateralParams>(st.params), &sm);
        break;
      case FilterType::COLOR_GRADE:
        color_grade(*cur_src, *cur_dst, std::get<ColorGradeParams>(st.params), &sm);
        break;
      case FilterType::ENHANCE:
        enhance(*cur_src, *cur_dst, std::get<EnhanceParams>(st.params), &sm);
        break;
    }
    telemetry.h2d_ms += sm.h2d_ms;
    telemetry.kernel_ms += sm.kernel_ms;
    telemetry.d2h_ms += sm.d2h_ms;
    telemetry.bytes_processed += sm.bytes_read + sm.bytes_written;
    telemetry.stages.push_back(std::move(sm));
    cur_src = cur_dst;
  }

  const auto t_end = std::chrono::steady_clock::now();
  telemetry.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  telemetry.fps = telemetry.total_ms > 0.0 ? 1000.0 / telemetry.total_ms : 0.0;
  telemetry.bandwidth_gbps =
      telemetry.kernel_ms > 0.0
          ? static_cast<double>(telemetry.bytes_processed) / (telemetry.kernel_ms * 1e6)
          : 0.0;
  return telemetry;
}

Pipeline::Pipeline(BackendType backend_type) : backend_(create_backend(backend_type)) {}

Pipeline::~Pipeline() = default;
Pipeline::Pipeline(Pipeline&&) noexcept = default;
Pipeline& Pipeline::operator=(Pipeline&&) noexcept = default;

void Pipeline::set_backend(BackendType type) {
  backend_ = create_backend(type);
}

BackendType Pipeline::active_backend_type() const noexcept {
  return backend_ ? backend_->type() : BackendType::CPU_NAIVE;
}

BackendCapabilities Pipeline::capabilities() const {
  return backend_ ? backend_->capabilities() : BackendCapabilities{};
}

void Pipeline::set_stages(std::vector<FilterStage> stages) {
  stages_ = std::move(stages);
}

const std::vector<FilterStage>& Pipeline::stages() const noexcept {
  return stages_;
}

void Pipeline::warmup(int32_t width, int32_t height) {
  if (width <= 0 || height <= 0) {
    return;
  }
  AlignedBuffer tmp_src(static_cast<size_t>(width) * height * 4u);
  AlignedBuffer tmp_dst(static_cast<size_t>(width) * height * 4u);
  std::fill(tmp_src.data(), tmp_src.data() + tmp_src.size(), uint8_t{128});
  FrameView s = tmp_src.view(width, height);
  FrameView d = tmp_dst.view(width, height);
  (void)backend_->run_pipeline(s, d, MaskView{}, stages_);
}

FrameTelemetry Pipeline::process(const FrameView& src, FrameView& dst, const MaskView& mask) {
  return backend_->run_pipeline(src, dst, mask, stages_);
}

}  // namespace deskcam_accel
