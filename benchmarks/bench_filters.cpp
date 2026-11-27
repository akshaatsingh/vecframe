#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "deskcam_accel/backend.hpp"
#include "deskcam_accel/buffer.hpp"
#include "deskcam_accel/filters.hpp"
#include "deskcam_accel/pipeline.hpp"

namespace deskcam_accel {
namespace {

struct BenchBuffers {
  AlignedBuffer src_buf;
  AlignedBuffer dst_buf;
  std::vector<uint8_t> mask_buf;
  FrameView src;
  FrameView dst;
  MaskView mask;

  BenchBuffers(int32_t w, int32_t h) {
    src_buf.ensure_frame(w, h);
    dst_buf.ensure_frame(w, h);
    src = src_buf.view(w, h);
    dst = dst_buf.view(w, h);
    mask_buf.resize(static_cast<size_t>(w) * h);
    for (int32_t y = 0; y < h; ++y) {
      uint8_t* row = src.row_ptr(y);
      for (int32_t x = 0; x < w; ++x) {
        row[x * 4 + 0] = static_cast<uint8_t>((x * 13 + y * 5) & 0xFF);
        row[x * 4 + 1] = static_cast<uint8_t>((x * 7 + y * 11) & 0xFF);
        row[x * 4 + 2] = static_cast<uint8_t>((x * 3 + y * 17) & 0xFF);
        row[x * 4 + 3] = 255;
        mask_buf[static_cast<size_t>(y) * w + x] = (x > w / 3 && x < 2 * w / 3) ? 255 : 0;
      }
    }
    mask = MaskView{mask_buf.data(), w, h, w, MemorySpace::HOST};
  }
};

void BM_GaussianBlur(benchmark::State& state, BackendType btype, int32_t w, int32_t h) {
  auto backend = create_backend(btype);
  BenchBuffers bufs(w, h);
  GaussianBlurParams params{7, 3.5f, true};
  backend->gaussian_blur(bufs.src, bufs.dst, bufs.mask, params);  // warmup

  double total_kernel_ms = 0.0;
  uint64_t iters = 0;
  for (auto _ : state) {
    StageMetrics m;
    backend->gaussian_blur(bufs.src, bufs.dst, bufs.mask, params, &m);
    benchmark::DoNotOptimize(bufs.dst.data);
    total_kernel_ms += m.kernel_ms;
    ++iters;
  }
  const double bytes =
      static_cast<double>(bufs.src.active_byte_size()) * 2.0 + static_cast<double>(w) * h;
  const double avg_sec = (total_kernel_ms / std::max<uint64_t>(1, iters)) * 1e-3;
  state.counters["kernel_ms"] = total_kernel_ms / std::max<uint64_t>(1, iters);
  state.counters["bw_gbps"] = bytes / (avg_sec * 1e9);
  state.SetItemsProcessed(static_cast<int64_t>(iters) * w * h);
}

void BM_BilateralFilter(benchmark::State& state, BackendType btype, int32_t w, int32_t h) {
  auto backend = create_backend(btype);
  BenchBuffers bufs(w, h);
  BilateralParams params{4, 4.0f, 28.0f, true};
  backend->bilateral_filter(bufs.src, bufs.dst, params);  // warmup

  double total_kernel_ms = 0.0;
  uint64_t iters = 0;
  for (auto _ : state) {
    StageMetrics m;
    backend->bilateral_filter(bufs.src, bufs.dst, params, &m);
    benchmark::DoNotOptimize(bufs.dst.data);
    total_kernel_ms += m.kernel_ms;
    ++iters;
  }
  const double bytes = static_cast<double>(bufs.src.active_byte_size()) * 2.0;
  const double avg_sec = (total_kernel_ms / std::max<uint64_t>(1, iters)) * 1e-3;
  state.counters["kernel_ms"] = total_kernel_ms / std::max<uint64_t>(1, iters);
  state.counters["bw_gbps"] = bytes / (avg_sec * 1e9);
  state.SetItemsProcessed(static_cast<int64_t>(iters) * w * h);
}

void BM_ColorGrade(benchmark::State& state, BackendType btype, int32_t w, int32_t h) {
  auto backend = create_backend(btype);
  BenchBuffers bufs(w, h);
  auto lut = std::make_shared<Lut3D>(Lut3D::preset("cinematic_teal_orange"));
  ColorGradeParams params{0.9f, 0.1f, 1.05f, 1.0f, 0.0f, true, lut, true};
  backend->color_grade(bufs.src, bufs.dst, params);  // warmup

  double total_kernel_ms = 0.0;
  uint64_t iters = 0;
  for (auto _ : state) {
    StageMetrics m;
    backend->color_grade(bufs.src, bufs.dst, params, &m);
    benchmark::DoNotOptimize(bufs.dst.data);
    total_kernel_ms += m.kernel_ms;
    ++iters;
  }
  const double bytes = static_cast<double>(bufs.src.active_byte_size()) * 2.0;
  const double avg_sec = (total_kernel_ms / std::max<uint64_t>(1, iters)) * 1e-3;
  state.counters["kernel_ms"] = total_kernel_ms / std::max<uint64_t>(1, iters);
  state.counters["bw_gbps"] = bytes / (avg_sec * 1e9);
  state.SetItemsProcessed(static_cast<int64_t>(iters) * w * h);
}

void register_benchmarks() {
  const auto caps = probe_backends();
  const std::vector<std::pair<std::string, std::pair<int32_t, int32_t>>> resolutions = {
      {"1080p", {1920, 1080}},
      {"4K", {3840, 2160}},
  };

  for (const auto& cap : caps) {
    if (!cap.available)
      continue;
    const std::string bname = backend_to_string(cap.type);
    for (const auto& [rname, res] : resolutions) {
      benchmark::RegisterBenchmark(("GaussianBlur/" + bname + "/" + rname).c_str(),
                                   [t = cap.type, w = res.first, h = res.second](
                                       benchmark::State& st) { BM_GaussianBlur(st, t, w, h); })
          ->Unit(benchmark::kMillisecond);

      benchmark::RegisterBenchmark(("Bilateral/" + bname + "/" + rname).c_str(),
                                   [t = cap.type, w = res.first, h = res.second](
                                       benchmark::State& st) { BM_BilateralFilter(st, t, w, h); })
          ->Unit(benchmark::kMillisecond);

      benchmark::RegisterBenchmark(("ColorGrade/" + bname + "/" + rname).c_str(),
                                   [t = cap.type, w = res.first, h = res.second](
                                       benchmark::State& st) { BM_ColorGrade(st, t, w, h); })
          ->Unit(benchmark::kMillisecond);
    }
  }
}

}  // namespace
}  // namespace deskcam_accel

int main(int argc, char** argv) {
  deskcam_accel::register_benchmarks();
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
    return 1;
  }
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
