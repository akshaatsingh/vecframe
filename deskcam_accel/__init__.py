"""Python package wrapper for the _deskcam_accel zero-copy C++20/CUDA/Vulkan module."""
from __future__ import annotations

try:
    from _deskcam_accel import (
        BackendCapabilities,
        BackendType,
        BilateralParams,
        ColorGradeParams,
        EnhanceParams,
        FilterStage,
        FilterType,
        FrameTelemetry,
        GaussianBlurParams,
        Lut3D,
        Pipeline,
        PixelFormat,
        StageMetrics,
        alloc_pinned,
        backend_to_string,
        probe_backends,
        select_best_backend,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "_deskcam_accel native extension is not built or not on PYTHONPATH. "
        "Build with CMake and add the build directory to PYTHONPATH."
    ) from exc

__all__ = [
    "BackendCapabilities",
    "BackendType",
    "BilateralParams",
    "ColorGradeParams",
    "EnhanceParams",
    "FilterStage",
    "FilterType",
    "FrameTelemetry",
    "GaussianBlurParams",
    "Lut3D",
    "Pipeline",
    "PixelFormat",
    "StageMetrics",
    "alloc_pinned",
    "backend_to_string",
    "probe_backends",
    "select_best_backend",
]
