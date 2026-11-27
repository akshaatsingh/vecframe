#pragma once

#include <vector>

#include "deskcam_accel/pipeline.hpp"

namespace deskcam_accel {

class SimdCpuBackend final : public IFilterBackend {
 public:
  [[nodiscard]] BackendType type() const noexcept override { return BackendType::CPU_SIMD; }
  [[nodiscard]] BackendCapabilities capabilities() const override;

  void gaussian_blur(const FrameView& src, FrameView& dst, const MaskView& mask,
                     const GaussianBlurParams& params, StageMetrics* metrics) override;

  void bilateral_filter(const FrameView& src, FrameView& dst, const BilateralParams& params,
                        StageMetrics* metrics) override;

  void color_grade(const FrameView& src, FrameView& dst, const ColorGradeParams& params,
                   StageMetrics* metrics) override;

  void enhance(const FrameView& src, FrameView& dst, const EnhanceParams& params,
               StageMetrics* metrics) override;

 private:
  AlignedBuffer planar_r_;
  AlignedBuffer planar_g_;
  AlignedBuffer planar_b_;
};

}  // namespace deskcam_accel
