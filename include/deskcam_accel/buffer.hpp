#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace deskcam_accel {

enum class PixelFormat : uint8_t {
  RGBA8 = 0,
  BGRA8 = 1,
};

enum class MemorySpace : uint8_t {
  HOST = 0,
  PINNED = 1,
  DEVICE = 2,
};

struct FrameView {
  uint8_t* data = nullptr;
  int32_t width = 0;
  int32_t height = 0;
  int32_t stride = 0;  // Bytes per row; must be >= width * 4
  PixelFormat format = PixelFormat::RGBA8;
  MemorySpace memory_space = MemorySpace::HOST;
  int32_t device_id = -1;

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    return data != nullptr && width > 0 && height > 0 && stride >= width * 4;
  }

  [[nodiscard]] constexpr size_t row_bytes() const noexcept {
    return static_cast<size_t>(width) * 4u;
  }

  [[nodiscard]] constexpr size_t byte_size() const noexcept {
    return static_cast<size_t>(stride) * static_cast<size_t>(height);
  }

  [[nodiscard]] constexpr size_t active_byte_size() const noexcept {
    return static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
  }

  [[nodiscard]] constexpr bool is_tightly_packed() const noexcept { return stride == width * 4; }

  [[nodiscard]] inline uint8_t* row_ptr(int32_t y) const noexcept {
    return data + static_cast<size_t>(y) * static_cast<size_t>(stride);
  }

  [[nodiscard]] inline const uint8_t* const_row_ptr(int32_t y) const noexcept {
    return data + static_cast<size_t>(y) * static_cast<size_t>(stride);
  }
};

struct MaskView {
  const uint8_t* data = nullptr;
  int32_t width = 0;
  int32_t height = 0;
  int32_t stride = 0;  // Bytes per row; must be >= width
  MemorySpace memory_space = MemorySpace::HOST;

  [[nodiscard]] constexpr bool empty() const noexcept { return data == nullptr; }

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    return data != nullptr && width > 0 && height > 0 && stride >= width;
  }

  [[nodiscard]] inline const uint8_t* row_ptr(int32_t y) const noexcept {
    return data + static_cast<size_t>(y) * static_cast<size_t>(stride);
  }
};

// 64-byte aligned (cacheline + AVX2/AVX-512 friendly) host buffer with zero per-frame realloc.
class AlignedBuffer {
 public:
  static constexpr size_t kAlignment = 64;

  AlignedBuffer() = default;
  explicit AlignedBuffer(size_t bytes) { resize(bytes); }

  ~AlignedBuffer() { release(); }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : ptr_(other.ptr_), size_(other.size_), capacity_(other.capacity_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.capacity_ = 0;
  }

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = other.ptr_;
      size_ = other.size_;
      capacity_ = other.capacity_;
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.capacity_ = 0;
    }
    return *this;
  }

  void resize(size_t bytes) {
    if (bytes <= capacity_) {
      size_ = bytes;
      return;
    }
    release();
    if (bytes == 0) {
      return;
    }
    const size_t padded = ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
    void* mem = nullptr;
#if defined(_WIN32)
    mem = _aligned_malloc(padded, kAlignment);
#else
    if (posix_memalign(&mem, kAlignment, padded) != 0) {
      mem = nullptr;
    }
#endif
    if (!mem) {
      throw std::bad_alloc();
    }
    ptr_ = static_cast<uint8_t*>(mem);
    size_ = bytes;
    capacity_ = padded;
  }

  void ensure_frame(int32_t width, int32_t height, int32_t stride = 0) {
    const int32_t effective_stride =
        stride > 0 ? stride : ((width * 4 + 31) & ~31);  // 32-byte aligned rows for AVX2
    resize(static_cast<size_t>(effective_stride) * static_cast<size_t>(height));
  }

  [[nodiscard]] FrameView view(int32_t width, int32_t height,
                               PixelFormat format = PixelFormat::RGBA8,
                               int32_t stride = 0) noexcept {
    const int32_t effective_stride = stride > 0 ? stride : width * 4;
    if (static_cast<size_t>(effective_stride) * static_cast<size_t>(height) > capacity_) {
      return FrameView{};
    }
    return FrameView{ptr_, width, height, effective_stride, format, MemorySpace::HOST, -1};
  }

  [[nodiscard]] uint8_t* data() noexcept { return ptr_; }
  [[nodiscard]] const uint8_t* data() const noexcept { return ptr_; }
  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] size_t capacity() const noexcept { return capacity_; }

 private:
  void release() noexcept {
    if (ptr_) {
#if defined(_WIN32)
      _aligned_free(ptr_);
#else
      std::free(ptr_);
#endif
      ptr_ = nullptr;
    }
    size_ = 0;
    capacity_ = 0;
  }

  uint8_t* ptr_ = nullptr;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

// Allocates 64-byte aligned (or CUDA pinned when available) host memory.
void* alloc_pinned_host(size_t bytes, bool& out_cuda_pinned);
void free_pinned_host(void* ptr, bool cuda_pinned) noexcept;

// Ring buffer of pinned host slots (uses cudaHostAlloc when CUDA is enabled, else aligned host).
class PinnedRingBuffer {
 public:
  explicit PinnedRingBuffer(size_t slot_count = 3);
  ~PinnedRingBuffer();

  PinnedRingBuffer(const PinnedRingBuffer&) = delete;
  PinnedRingBuffer& operator=(const PinnedRingBuffer&) = delete;
  PinnedRingBuffer(PinnedRingBuffer&&) noexcept;
  PinnedRingBuffer& operator=(PinnedRingBuffer&&) noexcept;

  void ensure_capacity(size_t bytes_per_slot);
  uint8_t* acquire_slot(size_t index) noexcept;
  [[nodiscard]] size_t slot_count() const noexcept;
  [[nodiscard]] size_t slot_bytes() const noexcept;
  [[nodiscard]] bool is_cuda_pinned() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace deskcam_accel
