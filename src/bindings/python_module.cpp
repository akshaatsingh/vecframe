#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "deskcam_accel/backend.hpp"
#include "deskcam_accel/buffer.hpp"
#include "deskcam_accel/filters.hpp"
#include "deskcam_accel/pipeline.hpp"
#include "deskcam_accel/profiler.hpp"

namespace py = pybind11;

namespace {

using namespace deskcam_accel;

FrameView frame_view_from_buffer(const py::buffer_info& info, PixelFormat fmt,
                                 bool require_writable) {
  if (require_writable && info.readonly) {
    throw std::invalid_argument("Destination NumPy array must be writable");
  }
  if (info.ndim != 3) {
    throw std::invalid_argument("Expected 3D array with shape (H, W, 4)");
  }
  if (info.shape[2] != 4) {
    throw std::invalid_argument("Expected 4 channels (RGBA8/BGRA8) in axis 2");
  }
  if (info.itemsize != 1 || info.format != "B") {
    throw std::invalid_argument("Expected uint8 dtype");
  }
  if (info.strides[2] != 1 || info.strides[1] != 4) {
    throw std::invalid_argument(
        "Pixel channels along axis 1 and 2 must be contiguous (stride[1]==4, stride[2]==1)");
  }
  const int32_t h = static_cast<int32_t>(info.shape[0]);
  const int32_t w = static_cast<int32_t>(info.shape[1]);
  const int32_t stride = static_cast<int32_t>(info.strides[0]);
  if (stride < w * 4) {
    throw std::invalid_argument("Invalid row stride");
  }
  return FrameView{
      static_cast<uint8_t*>(info.ptr), w, h, stride, fmt, MemorySpace::HOST, -1,
  };
}

MaskView mask_view_from_buffer(const py::buffer_info& info) {
  if (info.ndim != 2) {
    throw std::invalid_argument("Expected 2D mask array with shape (H, W)");
  }
  if (info.itemsize != 1 || info.format != "B") {
    throw std::invalid_argument("Expected uint8 dtype for mask");
  }
  if (info.strides[1] != 1) {
    throw std::invalid_argument("Mask rows must be contiguous (stride[1]==1)");
  }
  const int32_t h = static_cast<int32_t>(info.shape[0]);
  const int32_t w = static_cast<int32_t>(info.shape[1]);
  const int32_t stride = static_cast<int32_t>(info.strides[0]);
  return MaskView{
      static_cast<const uint8_t*>(info.ptr), w, h, stride, MemorySpace::HOST,
  };
}

}  // namespace

PYBIND11_MODULE(_deskcam_accel, m) {
  m.doc() = "Zero-copy C++20/AVX2/CUDA/Vulkan video filter acceleration engine for deskcam";

  py::enum_<BackendType>(m, "BackendType")
      .value("AUTO", BackendType::AUTO)
      .value("CPU_NAIVE", BackendType::CPU_NAIVE)
      .value("CPU_SIMD", BackendType::CPU_SIMD)
      .value("GPU_CUDA", BackendType::GPU_CUDA)
      .value("GPU_VULKAN", BackendType::GPU_VULKAN)
      .export_values();

  py::enum_<PixelFormat>(m, "PixelFormat")
      .value("RGBA8", PixelFormat::RGBA8)
      .value("BGRA8", PixelFormat::BGRA8)
      .export_values();

  py::enum_<FilterType>(m, "FilterType")
      .value("GAUSSIAN_BLUR", FilterType::GAUSSIAN_BLUR)
      .value("BILATERAL", FilterType::BILATERAL)
      .value("COLOR_GRADE", FilterType::COLOR_GRADE)
      .value("ENHANCE", FilterType::ENHANCE)
      .export_values();

  py::class_<BackendCapabilities>(m, "BackendCapabilities")
      .def_readonly("type", &BackendCapabilities::type)
      .def_readonly("name", &BackendCapabilities::name)
      .def_readonly("device_name", &BackendCapabilities::device_name)
      .def_readonly("available", &BackendCapabilities::available)
      .def_readonly("supports_fp16", &BackendCapabilities::supports_fp16)
      .def_readonly("vram_bytes", &BackendCapabilities::vram_bytes)
      .def_readonly("compute_units", &BackendCapabilities::compute_units);

  py::class_<GaussianBlurParams>(m, "GaussianBlurParams")
      .def(py::init<int32_t, float, bool>(), py::arg("radius") = 7, py::arg("sigma") = 4.0f,
           py::arg("enabled") = true)
      .def_readwrite("radius", &GaussianBlurParams::radius)
      .def_readwrite("sigma", &GaussianBlurParams::sigma)
      .def_readwrite("enabled", &GaussianBlurParams::enabled);

  py::class_<BilateralParams>(m, "BilateralParams")
      .def(py::init<int32_t, float, float, bool>(), py::arg("radius") = 4,
           py::arg("sigma_space") = 4.0f, py::arg("sigma_color") = 28.0f, py::arg("enabled") = true)
      .def_readwrite("radius", &BilateralParams::radius)
      .def_readwrite("sigma_space", &BilateralParams::sigma_space)
      .def_readwrite("sigma_color", &BilateralParams::sigma_color)
      .def_readwrite("enabled", &BilateralParams::enabled);

  py::class_<Lut3D, std::shared_ptr<Lut3D>>(m, "Lut3D")
      .def_readonly("size", &Lut3D::size)
      .def_readonly("title", &Lut3D::title)
      .def_static("identity", &Lut3D::identity, py::arg("size") = 33)
      .def_static("from_cube_file", &Lut3D::from_cube_file, py::arg("path"))
      .def_static("from_cube_string", &Lut3D::from_cube_string, py::arg("content"))
      .def_static("preset", &Lut3D::preset, py::arg("name"))
      .def_static("available_presets", &Lut3D::available_presets);

  py::class_<ColorGradeParams>(m, "ColorGradeParams")
      .def(py::init<float, float, float, float, float, bool, std::shared_ptr<const Lut3D>, bool>(),
           py::arg("intensity") = 1.0f, py::arg("exposure") = 0.0f, py::arg("contrast") = 1.0f,
           py::arg("saturation") = 1.0f, py::arg("temperature") = 0.0f,
           py::arg("aces_tonemap") = false, py::arg("lut") = nullptr, py::arg("enabled") = true)
      .def_readwrite("intensity", &ColorGradeParams::intensity)
      .def_readwrite("exposure", &ColorGradeParams::exposure)
      .def_readwrite("contrast", &ColorGradeParams::contrast)
      .def_readwrite("saturation", &ColorGradeParams::saturation)
      .def_readwrite("temperature", &ColorGradeParams::temperature)
      .def_readwrite("aces_tonemap", &ColorGradeParams::aces_tonemap)
      .def_readwrite("lut", &ColorGradeParams::lut)
      .def_readwrite("enabled", &ColorGradeParams::enabled);

  py::class_<EnhanceParams>(m, "EnhanceParams")
      .def(py::init<float, float, bool>(), py::arg("sharpen") = 0.25f, py::arg("vignette") = 0.15f,
           py::arg("enabled") = true)
      .def_readwrite("sharpen", &EnhanceParams::sharpen)
      .def_readwrite("vignette", &EnhanceParams::vignette)
      .def_readwrite("enabled", &EnhanceParams::enabled);

  py::class_<FilterStage>(m, "FilterStage")
      .def_static("gaussian", &FilterStage::gaussian, py::arg("params"))
      .def_static("bilateral", &FilterStage::bilateral, py::arg("params"))
      .def_static("color_grade", &FilterStage::color_grade, py::arg("params"))
      .def_static("enhance", &FilterStage::enhance, py::arg("params"));

  py::class_<StageMetrics>(m, "StageMetrics")
      .def_readonly("stage_name", &StageMetrics::stage_name)
      .def_readonly("h2d_ms", &StageMetrics::h2d_ms)
      .def_readonly("kernel_ms", &StageMetrics::kernel_ms)
      .def_readonly("d2h_ms", &StageMetrics::d2h_ms)
      .def_readonly("total_ms", &StageMetrics::total_ms)
      .def_readonly("bytes_read", &StageMetrics::bytes_read)
      .def_readonly("bytes_written", &StageMetrics::bytes_written)
      .def("bandwidth_gbps", &StageMetrics::bandwidth_gbps);

  py::class_<FrameTelemetry>(m, "FrameTelemetry")
      .def_readonly("backend", &FrameTelemetry::backend)
      .def_readonly("backend_name", &FrameTelemetry::backend_name)
      .def_readonly("device_name", &FrameTelemetry::device_name)
      .def_readonly("width", &FrameTelemetry::width)
      .def_readonly("height", &FrameTelemetry::height)
      .def_readonly("h2d_ms", &FrameTelemetry::h2d_ms)
      .def_readonly("kernel_ms", &FrameTelemetry::kernel_ms)
      .def_readonly("d2h_ms", &FrameTelemetry::d2h_ms)
      .def_readonly("total_ms", &FrameTelemetry::total_ms)
      .def_readonly("fps", &FrameTelemetry::fps)
      .def_readonly("bandwidth_gbps", &FrameTelemetry::bandwidth_gbps)
      .def_readonly("bytes_processed", &FrameTelemetry::bytes_processed)
      .def_readonly("stages", &FrameTelemetry::stages);

  py::class_<Pipeline>(m, "Pipeline")
      .def(py::init<BackendType>(), py::arg("backend") = BackendType::AUTO)
      .def("set_backend", &Pipeline::set_backend, py::arg("backend"))
      .def_property_readonly("active_backend", &Pipeline::active_backend_type)
      .def("capabilities", &Pipeline::capabilities)
      .def("set_stages", &Pipeline::set_stages, py::arg("stages"))
      .def("warmup", &Pipeline::warmup, py::arg("width"), py::arg("height"))
      .def(
          "process",
          [](Pipeline& self, py::buffer src_buf, py::buffer dst_buf, py::object mask_obj,
             PixelFormat fmt) {
            py::buffer_info src_info = src_buf.request(false);
            py::buffer_info dst_info = dst_buf.request(true);
            FrameView src_view = frame_view_from_buffer(src_info, fmt, false);
            FrameView dst_view = frame_view_from_buffer(dst_info, fmt, true);

            MaskView mask_view;
            py::buffer_info mask_info;
            if (!mask_obj.is_none()) {
              mask_info = mask_obj.cast<py::buffer>().request(false);
              mask_view = mask_view_from_buffer(mask_info);
            }

            py::gil_scoped_release release;
            return self.process(src_view, dst_view, mask_view);
          },
          py::arg("src"), py::arg("dst"), py::arg("mask") = py::none(),
          py::arg("pixel_format") = PixelFormat::RGBA8);

  m.def("probe_backends", &probe_backends);
  m.def("select_best_backend", &select_best_backend);
  m.def("backend_to_string", &backend_to_string, py::arg("backend"));
  m.def(
      "alloc_pinned",
      [](int32_t height, int32_t width) {
        if (height <= 0 || width <= 0) {
          throw std::invalid_argument("height and width must be positive");
        }
        const size_t bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 4u;
        bool is_cuda = false;
        void* ptr = alloc_pinned_host(bytes, is_cuda);
        struct PinnedOwner {
          void* ptr;
          bool is_cuda;
        };
        auto* owner = new PinnedOwner{ptr, is_cuda};
        py::capsule free_when_done(owner, [](void* p) {
          auto* o = static_cast<PinnedOwner*>(p);
          free_pinned_host(o->ptr, o->is_cuda);
          delete o;
        });
        return py::array_t<uint8_t>({height, width, 4},
                                    {static_cast<py::ssize_t>(width) * 4,
                                     static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(1)},
                                    static_cast<uint8_t*>(ptr), free_when_done);
      },
      py::arg("height"), py::arg("width"),
      "Allocate a (H, W, 4) uint8 NumPy array backed by CUDA pinned host memory when available.");
}
