#pragma once

#include <memory>
#include <vector>

#include "deskcam_accel/backend.hpp"
#include "deskcam_accel/buffer.hpp"
#include "deskcam_accel/filters.hpp"
#include "deskcam_accel/profiler.hpp"

namespace deskcam_accel {

class IFilterBackend {
 public:
  virtual ~IFilterBackend() = default;

  [[nodiscard]] virtual BackendType type() const noexcept = 0;
  [[nodiscard]] virtual BackendCapabilities capabilities() const = 0;

  virtual void gaussian_blur(const FrameView& src, FrameView& dst, const MaskView& mask,
                             const GaussianBlurParams& params, StageMetrics* metrics = nullptr) = 0;

  virtual void bilateral_filter(const FrameView& src, FrameView& dst, const BilateralParams& params,
                                StageMetrics* metrics = nullptr) = 0;

  virtual void color_grade(const FrameView& src, FrameView& dst, const ColorGradeParams& params,
                           StageMetrics* metrics = nullptr) = 0;

  virtual void enhance(const FrameView& src, FrameView& dst, const EnhanceParams& params,
                       StageMetrics* metrics = nullptr) = 0;

  // Runs a full sequence of stages. GPU backends override this to keep intermediate
  // results resident in device memory (zero intermediate H2D/D2H transfers).
  virtual FrameTelemetry run_pipeline(const FrameView& src, FrameView& dst, const MaskView& mask,
                                      const std::vector<FilterStage>& stages);

 protected:
  AlignedBuffer scratch_a_;
  AlignedBuffer scratch_b_;
};

[[nodiscard]] std::unique_ptr<IFilterBackend> create_backend(BackendType type);

class Pipeline {
 public:
  explicit Pipeline(BackendType backend_type = BackendType::AUTO);
  ~Pipeline();

  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;
  Pipeline(Pipeline&&) noexcept;
  Pipeline& operator=(Pipeline&&) noexcept;

  void set_backend(BackendType type);
  [[nodiscard]] BackendType active_backend_type() const noexcept;
  [[nodiscard]] BackendCapabilities capabilities() const;

  void set_stages(std::vector<FilterStage> stages);
  [[nodiscard]] const std::vector<FilterStage>& stages() const noexcept;

  // Pre-warms scratch buffers and GPU device allocations for (width, height) to avoid
  // any allocation jitter during streaming.
  void warmup(int32_t width, int32_t height);

  // Zero-copy execution: reads directly from `src.data` and writes directly into `dst.data`.
  FrameTelemetry process(const FrameView& src, FrameView& dst, const MaskView& mask = MaskView{});

 private:
  std::unique_ptr<IFilterBackend> backend_;
  std::vector<FilterStage> stages_;
};

}  // namespace deskcam_accel
