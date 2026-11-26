#pragma once

#include <memory>

#include "deskcam_accel/pipeline.hpp"

namespace deskcam_accel {

[[nodiscard]] BackendCapabilities probe_cuda_capabilities();
[[nodiscard]] std::unique_ptr<IFilterBackend> create_cuda_backend();

}  // namespace deskcam_accel
