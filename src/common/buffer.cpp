#include "deskcam_accel/buffer.hpp"

#include <cstdlib>
#include <vector>

#ifdef DESKCAM_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace deskcam_accel {

struct PinnedRingBuffer::Impl {
  explicit Impl(size_t count) : slot_count(count > 0 ? count : 1) {
    slots.resize(slot_count, nullptr);
  }

  ~Impl() { release_all(); }

  void release_all() noexcept {
    for (void*& ptr : slots) {
      if (!ptr) {
        continue;
      }
#ifdef DESKCAM_HAS_CUDA
      if (cuda_pinned) {
        cudaFreeHost(ptr);
      } else
#endif
      {
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
      }
      ptr = nullptr;
    }
    slot_bytes = 0;
    cuda_pinned = false;
  }

  void ensure_capacity(size_t bytes_per_slot) {
    if (bytes_per_slot <= slot_bytes) {
      return;
    }
    release_all();
    if (bytes_per_slot == 0) {
      return;
    }

    const size_t padded =
        ((bytes_per_slot + AlignedBuffer::kAlignment - 1) / AlignedBuffer::kAlignment) *
        AlignedBuffer::kAlignment;

    bool use_cuda = false;
#ifdef DESKCAM_HAS_CUDA
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
      use_cuda = true;
    }
#endif

    for (size_t i = 0; i < slot_count; ++i) {
      void* mem = nullptr;
#ifdef DESKCAM_HAS_CUDA
      if (use_cuda) {
        if (cudaHostAlloc(&mem, padded, cudaHostAllocDefault) != cudaSuccess) {
          mem = nullptr;
          use_cuda = false;
        }
      }
#endif
      if (!mem) {
#if defined(_WIN32)
        mem = _aligned_malloc(padded, AlignedBuffer::kAlignment);
#else
        if (posix_memalign(&mem, AlignedBuffer::kAlignment, padded) != 0) {
          mem = nullptr;
        }
#endif
      }
      if (!mem) {
        release_all();
        throw std::bad_alloc();
      }
      slots[i] = mem;
    }
    slot_bytes = padded;
    cuda_pinned = use_cuda;
  }

  size_t slot_count = 3;
  size_t slot_bytes = 0;
  bool cuda_pinned = false;
  std::vector<void*> slots;
};

PinnedRingBuffer::PinnedRingBuffer(size_t slot_count) : impl_(std::make_unique<Impl>(slot_count)) {}

PinnedRingBuffer::~PinnedRingBuffer() = default;
PinnedRingBuffer::PinnedRingBuffer(PinnedRingBuffer&&) noexcept = default;
PinnedRingBuffer& PinnedRingBuffer::operator=(PinnedRingBuffer&&) noexcept = default;

void PinnedRingBuffer::ensure_capacity(size_t bytes_per_slot) {
  impl_->ensure_capacity(bytes_per_slot);
}

uint8_t* PinnedRingBuffer::acquire_slot(size_t index) noexcept {
  if (impl_->slots.empty()) {
    return nullptr;
  }
  return static_cast<uint8_t*>(impl_->slots[index % impl_->slot_count]);
}

size_t PinnedRingBuffer::slot_count() const noexcept {
  return impl_->slot_count;
}

size_t PinnedRingBuffer::slot_bytes() const noexcept {
  return impl_->slot_bytes;
}

bool PinnedRingBuffer::is_cuda_pinned() const noexcept {
  return impl_->cuda_pinned;
}

void* alloc_pinned_host(size_t bytes, bool& out_cuda_pinned) {
  out_cuda_pinned = false;
  if (bytes == 0)
    return nullptr;
  const size_t padded = ((bytes + AlignedBuffer::kAlignment - 1) / AlignedBuffer::kAlignment) *
                        AlignedBuffer::kAlignment;
#ifdef DESKCAM_HAS_CUDA
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
    void* mem = nullptr;
    if (cudaHostAlloc(&mem, padded, cudaHostAllocDefault) == cudaSuccess && mem) {
      out_cuda_pinned = true;
      return mem;
    }
  }
#endif
  void* mem = nullptr;
#if defined(_WIN32)
  mem = _aligned_malloc(padded, AlignedBuffer::kAlignment);
#else
  if (posix_memalign(&mem, AlignedBuffer::kAlignment, padded) != 0) {
    mem = nullptr;
  }
#endif
  if (!mem)
    throw std::bad_alloc();
  return mem;
}

void free_pinned_host(void* ptr, bool cuda_pinned) noexcept {
  if (!ptr)
    return;
#ifdef DESKCAM_HAS_CUDA
  if (cuda_pinned) {
    cudaFreeHost(ptr);
    return;
  }
#endif
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

}  // namespace deskcam_accel
