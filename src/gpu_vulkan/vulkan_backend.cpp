#include "vulkan_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "shaders_spv.hpp"
#include "vulkan_mini.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace deskcam_accel {

namespace {

struct VulkanLib {
#if defined(_WIN32)
  HMODULE handle = nullptr;
#else
  void* handle = nullptr;
#endif
  PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;

  bool load() {
    if (handle)
      return vkGetInstanceProcAddr != nullptr;
#if defined(_WIN32)
    handle = LoadLibraryA("vulkan-1.dll");
    if (handle) {
      vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          GetProcAddress(handle, "vkGetInstanceProcAddr"));
    }
#elif defined(__APPLE__)
    handle = dlopen("libvulkan.1.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!handle)
      handle = dlopen("libMoltenVK.dylib", RTLD_NOW | RTLD_LOCAL);
    if (handle) {
      vkGetInstanceProcAddr =
          reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(handle, "vkGetInstanceProcAddr"));
    }
#else
    handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!handle)
      handle = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (handle) {
      vkGetInstanceProcAddr =
          reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(handle, "vkGetInstanceProcAddr"));
    }
#endif
    return handle != nullptr && vkGetInstanceProcAddr != nullptr;
  }
};

VulkanLib& vk_lib() {
  static VulkanLib lib;
  return lib;
}

template <typename Fn>
Fn load_fn(VkInstance inst, const char* name) {
  return reinterpret_cast<Fn>(vk_lib().vkGetInstanceProcAddr(inst, name));
}

struct VkProcs {
  PFN_vkCreateInstance CreateInstance = nullptr;
  PFN_vkDestroyInstance DestroyInstance = nullptr;
  PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
  PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
  PFN_vkCreateDevice CreateDevice = nullptr;
  PFN_vkDestroyDevice DestroyDevice = nullptr;
  PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
  PFN_vkCreateBuffer CreateBuffer = nullptr;
  PFN_vkDestroyBuffer DestroyBuffer = nullptr;
  PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
  PFN_vkAllocateMemory AllocateMemory = nullptr;
  PFN_vkFreeMemory FreeMemory = nullptr;
  PFN_vkBindBufferMemory BindBufferMemory = nullptr;
  PFN_vkMapMemory MapMemory = nullptr;
  PFN_vkUnmapMemory UnmapMemory = nullptr;
  PFN_vkCreateShaderModule CreateShaderModule = nullptr;
  PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
  PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
  PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
  PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
  PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
  PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
  PFN_vkDestroyPipeline DestroyPipeline = nullptr;
  PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
  PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
  PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
  PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
  PFN_vkCreateCommandPool CreateCommandPool = nullptr;
  PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
  PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
  PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
  PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
  PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
  PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
  PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
  PFN_vkCmdPushConstants CmdPushConstants = nullptr;
  PFN_vkCmdDispatch CmdDispatch = nullptr;
  PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
  PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
  PFN_vkCreateQueryPool CreateQueryPool = nullptr;
  PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
  PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
  PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
  PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
  PFN_vkCreateFence CreateFence = nullptr;
  PFN_vkDestroyFence DestroyFence = nullptr;
  PFN_vkResetFences ResetFences = nullptr;
  PFN_vkWaitForFences WaitForFences = nullptr;
  PFN_vkQueueSubmit QueueSubmit = nullptr;

  bool load_global() {
    if (!vk_lib().load())
      return false;
    CreateInstance = load_fn<PFN_vkCreateInstance>(nullptr, "vkCreateInstance");
    return CreateInstance != nullptr;
  }

  bool load_instance(VkInstance inst) {
#define LOAD(x) x = load_fn<PFN_vk##x>(inst, "vk" #x)
    LOAD(DestroyInstance);
    LOAD(EnumeratePhysicalDevices);
    LOAD(GetPhysicalDeviceProperties);
    LOAD(GetPhysicalDeviceQueueFamilyProperties);
    LOAD(GetPhysicalDeviceMemoryProperties);
    LOAD(CreateDevice);
    LOAD(DestroyDevice);
    LOAD(GetDeviceQueue);
    LOAD(CreateBuffer);
    LOAD(DestroyBuffer);
    LOAD(GetBufferMemoryRequirements);
    LOAD(AllocateMemory);
    LOAD(FreeMemory);
    LOAD(BindBufferMemory);
    LOAD(MapMemory);
    LOAD(UnmapMemory);
    LOAD(CreateShaderModule);
    LOAD(DestroyShaderModule);
    LOAD(CreateDescriptorSetLayout);
    LOAD(DestroyDescriptorSetLayout);
    LOAD(CreatePipelineLayout);
    LOAD(DestroyPipelineLayout);
    LOAD(CreateComputePipelines);
    LOAD(DestroyPipeline);
    LOAD(CreateDescriptorPool);
    LOAD(DestroyDescriptorPool);
    LOAD(AllocateDescriptorSets);
    LOAD(UpdateDescriptorSets);
    LOAD(CreateCommandPool);
    LOAD(DestroyCommandPool);
    LOAD(AllocateCommandBuffers);
    LOAD(BeginCommandBuffer);
    LOAD(EndCommandBuffer);
    LOAD(ResetCommandBuffer);
    LOAD(CmdBindPipeline);
    LOAD(CmdBindDescriptorSets);
    LOAD(CmdPushConstants);
    LOAD(CmdDispatch);
    LOAD(CmdCopyBuffer);
    LOAD(CmdPipelineBarrier);
    LOAD(CreateQueryPool);
    LOAD(DestroyQueryPool);
    LOAD(CmdResetQueryPool);
    LOAD(CmdWriteTimestamp);
    LOAD(GetQueryPoolResults);
    LOAD(CreateFence);
    LOAD(DestroyFence);
    LOAD(ResetFences);
    LOAD(WaitForFences);
    LOAD(QueueSubmit);
#undef LOAD
    return CreateDevice && QueueSubmit && CreateComputePipelines;
  }
};

struct ChosenDevice {
  VkPhysicalDevice phys = nullptr;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties mem_props{};
  uint32_t queue_family = 0;
  uint32_t timestamp_bits = 0;
};

bool find_compute_device(const VkProcs& vk, VkInstance inst, ChosenDevice& out) {
  uint32_t count = 0;
  if (vk.EnumeratePhysicalDevices(inst, &count, nullptr) != VK_SUCCESS || count == 0) {
    return false;
  }
  std::vector<VkPhysicalDevice> devs(count);
  vk.EnumeratePhysicalDevices(inst, &count, devs.data());

  int best_score = -1;
  for (VkPhysicalDevice dev : devs) {
    VkPhysicalDeviceProperties props{};
    vk.GetPhysicalDeviceProperties(dev, &props);
    uint32_t qcount = 0;
    vk.GetPhysicalDeviceQueueFamilyProperties(dev, &qcount, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qcount);
    vk.GetPhysicalDeviceQueueFamilyProperties(dev, &qcount, qprops.data());

    for (uint32_t qi = 0; qi < qcount; ++qi) {
      if ((qprops[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0)
        continue;
      int score = 10;
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        score = 100;
      else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
        score = 50;
      else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)
        score = 30;
      if (score > best_score) {
        best_score = score;
        out.phys = dev;
        out.props = props;
        vk.GetPhysicalDeviceMemoryProperties(dev, &out.mem_props);
        out.queue_family = qi;
        out.timestamp_bits = qprops[qi].timestampValidBits;
      }
      break;
    }
  }
  return best_score >= 0;
}

struct VkBuf {
  VkBuffer buf = nullptr;
  VkDeviceMemory mem = nullptr;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
};

struct PushGaussH {
  int32_t width;
  int32_t height;
  int32_t radius;
};

struct PushGaussV {
  int32_t width;
  int32_t height;
  int32_t radius;
  int32_t has_mask;
};

struct PushBilateral {
  int32_t width;
  int32_t height;
  int32_t radius;
  float inv_2sc2;
};

struct PushColorGrade {
  int32_t width;
  int32_t height;
  int32_t is_bgra;
  int32_t aces;
  int32_t has_lut;
  int32_t lut_size;
  float exp_mul;
  float contrast;
  float saturation;
  float temp_r;
  float temp_b;
  float intensity;
  float dom_min_r;
  float dom_min_g;
  float dom_min_b;
  float dom_inv_r;
  float dom_inv_g;
  float dom_inv_b;
};

struct PushEnhance {
  int32_t width;
  int32_t height;
  float sharpen;
  float vignette;
};

class VulkanBackend final : public IFilterBackend {
 public:
  VulkanBackend() {
    if (!vulkan_spv::kHasValidSpv) {
      throw std::runtime_error("Vulkan SPIR-V shaders are not compiled in this build");
    }
    if (!vk_.load_global()) {
      throw std::runtime_error("Vulkan loader library not found");
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "deskcam_accel";
    app.apiVersion = (1u << 22) | (1u << 12);

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vk_.CreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateInstance failed");
    }
    if (!vk_.load_instance(instance_)) {
      throw std::runtime_error("Failed to load Vulkan instance procs");
    }

    if (!find_compute_device(vk_, instance_, dev_info_)) {
      throw std::runtime_error("No Vulkan compute physical device found");
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = dev_info_.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vk_.CreateDevice(dev_info_.phys, &dci, nullptr, &device_) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateDevice failed");
    }
    vk_.GetDeviceQueue(device_, dev_info_.queue_family, 0, &queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = dev_info_.queue_family;
    vk_.CreateCommandPool(device_, &cpci, nullptr, &cmd_pool_);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk_.AllocateCommandBuffers(device_, &cbai, &cmd_);

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vk_.CreateFence(device_, &fci, nullptr, &fence_);

    if (dev_info_.timestamp_bits > 0) {
      VkQueryPoolCreateInfo qpci{};
      qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = 4;
      vk_.CreateQueryPool(device_, &qpci, nullptr, &query_pool_);
    }

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 8;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    vk_.CreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_);

    create_pipelines();
    // Small parameter/LUT buffers
    alloc_buffer(param_buf_, 64 * 64 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    alloc_buffer(lut_buf_, 65u * 65u * 65u * 4u * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
  }

  ~VulkanBackend() override {
    if (!device_) {
      if (instance_)
        vk_.DestroyInstance(instance_, nullptr);
      return;
    }
    destroy_buf(staging_in_);
    destroy_buf(staging_out_);
    destroy_buf(staging_mask_);
    destroy_buf(dev_a_);
    destroy_buf(dev_b_);
    destroy_buf(dev_temp_);
    destroy_buf(dev_mask_);
    destroy_buf(param_buf_);
    destroy_buf(lut_buf_);

    auto destroy_pipe = [&](PipeBundle& p) {
      if (p.pipeline)
        vk_.DestroyPipeline(device_, p.pipeline, nullptr);
      if (p.layout)
        vk_.DestroyPipelineLayout(device_, p.layout, nullptr);
      if (p.set_layout)
        vk_.DestroyDescriptorSetLayout(device_, p.set_layout, nullptr);
    };
    destroy_pipe(pipe_gauss_h_);
    destroy_pipe(pipe_gauss_v_);
    destroy_pipe(pipe_bilat_);
    destroy_pipe(pipe_grade_);
    destroy_pipe(pipe_enhance_);

    if (desc_pool_)
      vk_.DestroyDescriptorPool(device_, desc_pool_, nullptr);
    if (query_pool_)
      vk_.DestroyQueryPool(device_, query_pool_, nullptr);
    if (fence_)
      vk_.DestroyFence(device_, fence_, nullptr);
    if (cmd_pool_)
      vk_.DestroyCommandPool(device_, cmd_pool_, nullptr);
    vk_.DestroyDevice(device_, nullptr);
    if (instance_)
      vk_.DestroyInstance(instance_, nullptr);
  }

  [[nodiscard]] BackendType type() const noexcept override { return BackendType::GPU_VULKAN; }

  [[nodiscard]] BackendCapabilities capabilities() const override {
    BackendCapabilities caps;
    caps.type = BackendType::GPU_VULKAN;
    caps.name = "Vulkan Compute";
    caps.device_name = dev_info_.props.deviceName;
    caps.available = true;
    caps.supports_fp16 = false;
    for (uint32_t i = 0; i < dev_info_.mem_props.memoryHeapCount; ++i) {
      if (dev_info_.mem_props.memoryHeaps[i].flags & 1u) {
        caps.vram_bytes += dev_info_.mem_props.memoryHeaps[i].size;
      }
    }
    return caps;
  }

  void gaussian_blur(const FrameView& src, FrameView& dst, const MaskView& mask,
                     const GaussianBlurParams& params, StageMetrics* metrics) override {
    auto tel = run_pipeline(src, dst, mask, {FilterStage::gaussian(params)});
    if (metrics) {
      metrics->stage_name = "GaussianBlur";
      metrics->h2d_ms = tel.h2d_ms;
      metrics->kernel_ms = tel.kernel_ms;
      metrics->d2h_ms = tel.d2h_ms;
      metrics->total_ms = tel.total_ms;
      metrics->bytes_read = src.active_byte_size();
      metrics->bytes_written = dst.active_byte_size();
    }
  }

  void bilateral_filter(const FrameView& src, FrameView& dst, const BilateralParams& params,
                        StageMetrics* metrics) override {
    auto tel = run_pipeline(src, dst, MaskView{}, {FilterStage::bilateral(params)});
    if (metrics) {
      metrics->stage_name = "BilateralFilter";
      metrics->h2d_ms = tel.h2d_ms;
      metrics->kernel_ms = tel.kernel_ms;
      metrics->d2h_ms = tel.d2h_ms;
      metrics->total_ms = tel.total_ms;
      metrics->bytes_read = src.active_byte_size();
      metrics->bytes_written = dst.active_byte_size();
    }
  }

  void color_grade(const FrameView& src, FrameView& dst, const ColorGradeParams& params,
                   StageMetrics* metrics) override {
    auto tel = run_pipeline(src, dst, MaskView{}, {FilterStage::color_grade(params)});
    if (metrics) {
      metrics->stage_name = "ColorGrade3DLUT";
      metrics->h2d_ms = tel.h2d_ms;
      metrics->kernel_ms = tel.kernel_ms;
      metrics->d2h_ms = tel.d2h_ms;
      metrics->total_ms = tel.total_ms;
      metrics->bytes_read = src.active_byte_size();
      metrics->bytes_written = dst.active_byte_size();
    }
  }

  void enhance(const FrameView& src, FrameView& dst, const EnhanceParams& params,
               StageMetrics* metrics) override {
    auto tel = run_pipeline(src, dst, MaskView{}, {FilterStage::enhance(params)});
    if (metrics) {
      metrics->stage_name = "Enhance";
      metrics->h2d_ms = tel.h2d_ms;
      metrics->kernel_ms = tel.kernel_ms;
      metrics->d2h_ms = tel.d2h_ms;
      metrics->total_ms = tel.total_ms;
      metrics->bytes_read = src.active_byte_size();
      metrics->bytes_written = dst.active_byte_size();
    }
  }

  FrameTelemetry run_pipeline(const FrameView& src, FrameView& dst, const MaskView& mask,
                              const std::vector<FilterStage>& stages) override {
    if (!src.is_valid() || !dst.is_valid() || src.width != dst.width || src.height != dst.height ||
        src.format != dst.format) {
      throw std::invalid_argument("VulkanBackend::run_pipeline: invalid FrameView");
    }

    std::vector<const FilterStage*> active;
    for (const auto& s : stages) {
      bool enabled = true;
      std::visit([&](const auto& p) { enabled = p.enabled; }, s.params);
      if (enabled)
        active.push_back(&s);
    }

    const int32_t w = src.width;
    const int32_t h = src.height;
    const size_t px_bytes = static_cast<size_t>(w) * h * 4u;
    const size_t mask_bytes =
        (mask.is_valid() && mask.width == w && mask.height == h) ? static_cast<size_t>(w) * h : 0u;
    ensure_frame_buffers(w, h);

    const auto t_h2d_0 = std::chrono::steady_clock::now();
    if (src.is_tightly_packed()) {
      std::memcpy(staging_in_.mapped, src.data, px_bytes);
    } else {
      auto* out_p = static_cast<uint8_t*>(staging_in_.mapped);
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(out_p + static_cast<size_t>(y) * w * 4, src.row_ptr(y),
                    static_cast<size_t>(w) * 4);
      }
    }
    if (mask_bytes > 0) {
      auto* m_p = static_cast<uint8_t*>(staging_mask_.mapped);
      if (mask.stride == w) {
        std::memcpy(m_p, mask.data, mask_bytes);
      } else {
        for (int32_t y = 0; y < h; ++y) {
          std::memcpy(m_p + static_cast<size_t>(y) * w, mask.row_ptr(y), static_cast<size_t>(w));
        }
      }
    }

    vk_.ResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_.BeginCommandBuffer(cmd_, &cbbi);

    if (query_pool_) {
      vk_.CmdResetQueryPool(cmd_, query_pool_, 0, 4);
      vk_.CmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
    }

    VkBufferCopy cpy_in{0, 0, px_bytes};
    vk_.CmdCopyBuffer(cmd_, staging_in_.buf, dev_a_.buf, 1, &cpy_in);
    if (mask_bytes > 0) {
      VkBufferCopy cpy_m{0, 0, (mask_bytes + 3) & ~size_t(3)};
      vk_.CmdCopyBuffer(cmd_, staging_mask_.buf, dev_mask_.buf, 1, &cpy_m);
    }
    insert_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    if (query_pool_) {
      vk_.CmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, 1);
    }

    VkBuf* cur_in = &dev_a_;
    VkBuf* cur_out = &dev_b_;
    if (active.empty()) {
      cur_out = cur_in;
    } else {
      for (size_t i = 0; i < active.size(); ++i) {
        record_stage(*active[i], cur_in->buf, cur_out->buf, w, h, src.format, mask_bytes > 0);
        if (i + 1 < active.size()) {
          insert_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
          std::swap(cur_in, cur_out);
        }
      }
    }

    if (query_pool_) {
      vk_.CmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, 2);
    }

    insert_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cpy_out{0, 0, px_bytes};
    vk_.CmdCopyBuffer(cmd_, cur_out->buf, staging_out_.buf, 1, &cpy_out);
    if (query_pool_) {
      vk_.CmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, query_pool_, 3);
    }
    vk_.EndCommandBuffer(cmd_);

    vk_.ResetFences(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    const auto t_sub_0 = std::chrono::steady_clock::now();
    vk_.QueueSubmit(queue_, 1, &si, fence_);
    vk_.WaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
    const auto t_sub_1 = std::chrono::steady_clock::now();

    if (dst.is_tightly_packed()) {
      std::memcpy(dst.data, staging_out_.mapped, px_bytes);
    } else {
      const auto* in_p = static_cast<const uint8_t*>(staging_out_.mapped);
      for (int32_t y = 0; y < h; ++y) {
        std::memcpy(dst.row_ptr(y), in_p + static_cast<size_t>(y) * w * 4,
                    static_cast<size_t>(w) * 4);
      }
    }
    const auto t_end = std::chrono::steady_clock::now();

    double h2d_ms = 0.0, kern_ms = 0.0, d2h_ms = 0.0;
    if (query_pool_) {
      uint64_t ts[4] = {};
      if (vk_.GetQueryPoolResults(device_, query_pool_, 0, 4, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
          VK_SUCCESS) {
        const double ns_per_tick = static_cast<double>(dev_info_.props.limits.timestampPeriod);
        h2d_ms = static_cast<double>(ts[1] - ts[0]) * ns_per_tick * 1e-6;
        kern_ms = static_cast<double>(ts[2] - ts[1]) * ns_per_tick * 1e-6;
        d2h_ms = static_cast<double>(ts[3] - ts[2]) * ns_per_tick * 1e-6;
      }
    }
    if (kern_ms <= 0.0) {
      kern_ms = std::chrono::duration<double, std::milli>(t_sub_1 - t_sub_0).count();
      h2d_ms = std::chrono::duration<double, std::milli>(t_sub_0 - t_h2d_0).count();
      d2h_ms = std::chrono::duration<double, std::milli>(t_end - t_sub_1).count();
    }

    FrameTelemetry tel;
    const auto caps = capabilities();
    tel.backend = caps.type;
    tel.backend_name = caps.name;
    tel.device_name = caps.device_name;
    tel.width = w;
    tel.height = h;
    tel.h2d_ms = h2d_ms;
    tel.kernel_ms = kern_ms;
    tel.d2h_ms = d2h_ms;
    tel.total_ms = std::chrono::duration<double, std::milli>(t_end - t_h2d_0).count();
    tel.bytes_processed = px_bytes * 2u + mask_bytes;
    tel.fps = tel.total_ms > 0.0 ? 1000.0 / tel.total_ms : 0.0;
    tel.bandwidth_gbps = tel.kernel_ms > 0.0
                             ? static_cast<double>(tel.bytes_processed) / (tel.kernel_ms * 1e6)
                             : 0.0;
    return tel;
  }

 private:
  struct PipeBundle {
    VkDescriptorSetLayout set_layout = nullptr;
    VkPipelineLayout layout = nullptr;
    VkPipeline pipeline = nullptr;
    VkDescriptorSet set = nullptr;
  };

  uint32_t find_mem_type(uint32_t type_bits, VkFlags req) {
    for (uint32_t i = 0; i < dev_info_.mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) &&
          (dev_info_.mem_props.memoryTypes[i].propertyFlags & req) == req) {
        return i;
      }
    }
    // Fallback without DEVICE_LOCAL if unified
    for (uint32_t i = 0; i < dev_info_.mem_props.memoryTypeCount; ++i) {
      if ((type_bits & (1u << i)) && (dev_info_.mem_props.memoryTypes[i].propertyFlags &
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        return i;
      }
    }
    throw std::runtime_error("No compatible Vulkan memory type found");
  }

  void alloc_buffer(VkBuf& out, VkDeviceSize size, VkFlags usage, VkFlags mem_flags, bool map) {
    destroy_buf(out);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = std::max<VkDeviceSize>(size, 64);
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk_.CreateBuffer(device_, &bci, nullptr, &out.buf) != VK_SUCCESS) {
      throw std::runtime_error("vkCreateBuffer failed");
    }
    VkMemoryRequirements req{};
    vk_.GetBufferMemoryRequirements(device_, out.buf, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = find_mem_type(req.memoryTypeBits, mem_flags);
    if (vk_.AllocateMemory(device_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
      throw std::runtime_error("vkAllocateMemory failed");
    }
    vk_.BindBufferMemory(device_, out.buf, out.mem, 0);
    out.size = size;
    if (map) {
      vk_.MapMemory(device_, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped);
    }
  }

  void destroy_buf(VkBuf& b) {
    if (b.mapped) {
      vk_.UnmapMemory(device_, b.mem);
      b.mapped = nullptr;
    }
    if (b.buf) {
      vk_.DestroyBuffer(device_, b.buf, nullptr);
      b.buf = nullptr;
    }
    if (b.mem) {
      vk_.FreeMemory(device_, b.mem, nullptr);
      b.mem = nullptr;
    }
    b.size = 0;
  }

  void ensure_frame_buffers(int32_t w, int32_t h) {
    const size_t px = static_cast<size_t>(w) * h;
    if (px <= cap_pixels_)
      return;
    const VkDeviceSize px_bytes = px * 4u;
    const VkDeviceSize temp_bytes = px * 16u;
    const VkDeviceSize mask_bytes = std::max<VkDeviceSize>((px + 3) & ~size_t(3), 64);

    alloc_buffer(staging_in_, px_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    alloc_buffer(staging_out_, px_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    alloc_buffer(staging_mask_, mask_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

    const VkFlags dev_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    alloc_buffer(dev_a_, px_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    alloc_buffer(dev_b_, px_bytes, dev_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    alloc_buffer(dev_temp_, temp_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    alloc_buffer(dev_mask_, mask_bytes,
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    cap_pixels_ = px;
  }

  void make_pipe(PipeBundle& p, const uint32_t* spv, size_t spv_words, uint32_t num_bindings,
                 uint32_t push_size) {
    std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
    for (uint32_t i = 0; i < num_bindings; ++i) {
      bindings[i] = VkDescriptorSetLayoutBinding{i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                 VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_bindings;
    dslci.pBindings = bindings.data();
    vk_.CreateDescriptorSetLayout(device_, &dslci, nullptr, &p.set_layout);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p.set_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    vk_.CreatePipelineLayout(device_, &plci, nullptr, &p.layout);

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_words * sizeof(uint32_t);
    smci.pCode = spv;
    VkShaderModule mod = nullptr;
    vk_.CreateShaderModule(device_, &smci, nullptr, &mod);

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = p.layout;
    vk_.CreateComputePipelines(device_, nullptr, 1, &cpci, nullptr, &p.pipeline);
    vk_.DestroyShaderModule(device_, mod, nullptr);

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.set_layout;
    vk_.AllocateDescriptorSets(device_, &dsai, &p.set);
  }

  void create_pipelines() {
    make_pipe(pipe_gauss_h_, vulkan_spv::kGaussHoriz.data(), vulkan_spv::kGaussHoriz.size(), 3,
              sizeof(PushGaussH));
    make_pipe(pipe_gauss_v_, vulkan_spv::kGaussVert.data(), vulkan_spv::kGaussVert.size(), 5,
              sizeof(PushGaussV));
    make_pipe(pipe_bilat_, vulkan_spv::kBilateral.data(), vulkan_spv::kBilateral.size(), 3,
              sizeof(PushBilateral));
    make_pipe(pipe_grade_, vulkan_spv::kColorGrade.data(), vulkan_spv::kColorGrade.size(), 3,
              sizeof(PushColorGrade));
    make_pipe(pipe_enhance_, vulkan_spv::kEnhance.data(), vulkan_spv::kEnhance.size(), 2,
              sizeof(PushEnhance));
  }

  void update_desc(VkDescriptorSet set, const std::vector<VkBuffer>& bufs) {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (uint32_t i = 0; i < bufs.size(); ++i) {
      infos[i] = VkDescriptorBufferInfo{bufs[i], 0, VK_WHOLE_SIZE};
      writes[i] = VkWriteDescriptorSet{
          VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set,       i,      0, 1,
          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &infos[i], nullptr};
    }
    vk_.UpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0,
                             nullptr);
  }

  void insert_barrier(VkFlags src_stage, VkFlags dst_stage, VkFlags src_acc, VkFlags dst_acc) {
    VkMemoryBarrier mb{};
    mb.sType = 46;  // VK_STRUCTURE_TYPE_MEMORY_BARRIER
    mb.srcAccessMask = src_acc;
    mb.dstAccessMask = dst_acc;
    vk_.CmdPipelineBarrier(cmd_, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  void record_stage(const FilterStage& stage, VkBuffer b_in, VkBuffer b_out, int32_t w, int32_t h,
                    PixelFormat fmt, bool has_mask) {
    switch (stage.type) {
      case FilterType::GAUSSIAN_BLUR: {
        const auto& p = std::get<GaussianBlurParams>(stage.params);
        const int32_t r = std::clamp(p.radius, 0, 15);
        if (r == 0) {
          VkBufferCopy cpy{0, 0, static_cast<VkDeviceSize>(w) * h * 4u};
          vk_.CmdCopyBuffer(cmd_, b_in, b_out, 1, &cpy);
          return;
        }
        auto kern = build_gaussian_kernel_1d(r, p.sigma);
        std::memcpy(param_buf_.mapped, kern.data(), kern.size() * sizeof(float));

        update_desc(pipe_gauss_h_.set, {b_in, dev_temp_.buf, param_buf_.buf});
        PushGaussH pch{w, h, r};
        vk_.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gauss_h_.pipeline);
        vk_.CmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gauss_h_.layout, 0, 1,
                                  &pipe_gauss_h_.set, 0, nullptr);
        vk_.CmdPushConstants(cmd_, pipe_gauss_h_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(pch), &pch);
        vk_.CmdDispatch(cmd_, (w + 31) / 32, (h + 7) / 8, 1);

        insert_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        update_desc(pipe_gauss_v_.set, {dev_temp_.buf, b_in, dev_mask_.buf, b_out, param_buf_.buf});
        PushGaussV pcv{w, h, r, has_mask ? 1 : 0};
        vk_.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gauss_v_.pipeline);
        vk_.CmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gauss_v_.layout, 0, 1,
                                  &pipe_gauss_v_.set, 0, nullptr);
        vk_.CmdPushConstants(cmd_, pipe_gauss_v_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(pcv), &pcv);
        vk_.CmdDispatch(cmd_, (w + 15) / 16, (h + 15) / 16, 1);
        break;
      }
      case FilterType::BILATERAL: {
        const auto& p = std::get<BilateralParams>(stage.params);
        const int32_t r = std::clamp(p.radius, 0, 12);
        if (r == 0) {
          VkBufferCopy cpy{0, 0, static_cast<VkDeviceSize>(w) * h * 4u};
          vk_.CmdCopyBuffer(cmd_, b_in, b_out, 1, &cpy);
          return;
        }
        const float sig_s = std::max(p.sigma_space, 0.1f);
        const float sig_c = std::max(p.sigma_color, 0.1f);
        const float inv_2ss2 = 1.0f / (2.0f * sig_s * sig_s);
        const float inv_2sc2 = 1.0f / (2.0f * sig_c * sig_c);
        const int32_t ksize = 2 * r + 1;
        auto* sp = static_cast<float*>(param_buf_.mapped);
        for (int32_t dy = -r; dy <= r; ++dy) {
          for (int32_t dx = -r; dx <= r; ++dx) {
            sp[(dy + r) * ksize + (dx + r)] =
                std::exp(-static_cast<float>(dx * dx + dy * dy) * inv_2ss2);
          }
        }
        update_desc(pipe_bilat_.set, {b_in, b_out, param_buf_.buf});
        PushBilateral pc{w, h, r, inv_2sc2};
        vk_.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bilat_.pipeline);
        vk_.CmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_bilat_.layout, 0, 1,
                                  &pipe_bilat_.set, 0, nullptr);
        vk_.CmdPushConstants(cmd_, pipe_bilat_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                             &pc);
        vk_.CmdDispatch(cmd_, (w + 15) / 16, (h + 15) / 16, 1);
        break;
      }
      case FilterType::COLOR_GRADE: {
        const auto& p = std::get<ColorGradeParams>(stage.params);
        const Lut3D* lut = (p.lut && p.lut->is_valid()) ? p.lut.get() : nullptr;
        if (lut && cached_lut_ != lut) {
          std::memcpy(lut_buf_.mapped, lut->table.data(), lut->table.size() * sizeof(float));
          cached_lut_ = lut;
        }
        update_desc(pipe_grade_.set, {b_in, b_out, lut_buf_.buf});
        PushColorGrade pc{};
        pc.width = w;
        pc.height = h;
        pc.is_bgra = (fmt == PixelFormat::BGRA8) ? 1 : 0;
        pc.aces = p.aces_tonemap ? 1 : 0;
        pc.has_lut = lut ? 1 : 0;
        pc.lut_size = lut ? lut->size : 2;
        const float temperature = std::clamp(p.temperature, -1.0f, 1.0f);
        pc.exp_mul = std::exp2(p.exposure);
        pc.contrast = p.contrast;
        pc.saturation = std::clamp(p.saturation, 0.0f, 2.0f);
        pc.temp_r = 1.0f + 0.12f * temperature;
        pc.temp_b = 1.0f - 0.12f * temperature;
        pc.intensity = std::clamp(p.intensity, 0.0f, 1.0f);
        pc.dom_min_r = lut ? lut->domain_min[0] : 0.0f;
        pc.dom_min_g = lut ? lut->domain_min[1] : 0.0f;
        pc.dom_min_b = lut ? lut->domain_min[2] : 0.0f;
        pc.dom_inv_r =
            lut ? (1.0f / std::max(lut->domain_max[0] - lut->domain_min[0], 1e-6f)) : 1.0f;
        pc.dom_inv_g =
            lut ? (1.0f / std::max(lut->domain_max[1] - lut->domain_min[1], 1e-6f)) : 1.0f;
        pc.dom_inv_b =
            lut ? (1.0f / std::max(lut->domain_max[2] - lut->domain_min[2], 1e-6f)) : 1.0f;

        vk_.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_grade_.pipeline);
        vk_.CmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_grade_.layout, 0, 1,
                                  &pipe_grade_.set, 0, nullptr);
        vk_.CmdPushConstants(cmd_, pipe_grade_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                             &pc);
        vk_.CmdDispatch(cmd_, (w + 15) / 16, (h + 15) / 16, 1);
        break;
      }
      case FilterType::ENHANCE: {
        const auto& p = std::get<EnhanceParams>(stage.params);
        const float sharpen = std::clamp(p.sharpen, 0.0f, 1.5f);
        const float vignette = std::clamp(p.vignette, 0.0f, 1.0f);
        if (sharpen <= 1e-5f && vignette <= 1e-5f) {
          VkBufferCopy cpy{0, 0, static_cast<VkDeviceSize>(w) * h * 4u};
          vk_.CmdCopyBuffer(cmd_, b_in, b_out, 1, &cpy);
          return;
        }
        update_desc(pipe_enhance_.set, {b_in, b_out});
        PushEnhance pc{w, h, sharpen, vignette};
        vk_.CmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_enhance_.pipeline);
        vk_.CmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_enhance_.layout, 0, 1,
                                  &pipe_enhance_.set, 0, nullptr);
        vk_.CmdPushConstants(cmd_, pipe_enhance_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                             &pc);
        vk_.CmdDispatch(cmd_, (w + 15) / 16, (h + 15) / 16, 1);
        break;
      }
    }
  }

  VkProcs vk_;
  VkInstance instance_ = nullptr;
  ChosenDevice dev_info_{};
  VkDevice device_ = nullptr;
  VkQueue queue_ = nullptr;
  VkCommandPool cmd_pool_ = nullptr;
  VkCommandBuffer cmd_ = nullptr;
  VkFence fence_ = nullptr;
  VkQueryPool query_pool_ = nullptr;
  VkDescriptorPool desc_pool_ = nullptr;

  PipeBundle pipe_gauss_h_;
  PipeBundle pipe_gauss_v_;
  PipeBundle pipe_bilat_;
  PipeBundle pipe_grade_;
  PipeBundle pipe_enhance_;

  VkBuf staging_in_;
  VkBuf staging_out_;
  VkBuf staging_mask_;
  VkBuf dev_a_;
  VkBuf dev_b_;
  VkBuf dev_temp_;
  VkBuf dev_mask_;
  VkBuf param_buf_;
  VkBuf lut_buf_;
  size_t cap_pixels_ = 0;
  const Lut3D* cached_lut_ = nullptr;
};

}  // namespace

BackendCapabilities probe_vulkan_capabilities() {
  BackendCapabilities caps;
  caps.type = BackendType::GPU_VULKAN;
  caps.name = "Vulkan Compute";

  if (!vulkan_spv::kHasValidSpv) {
    caps.available = false;
    caps.device_name = "SPIR-V shaders not compiled";
    return caps;
  }

  VkProcs vk;
  if (!vk.load_global()) {
    caps.available = false;
    caps.device_name = "Vulkan loader unavailable";
    return caps;
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "deskcam_accel_probe";
  app.apiVersion = (1u << 22) | (1u << 12);

  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst = nullptr;
  if (vk.CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS || !vk.load_instance(inst)) {
    caps.available = false;
    caps.device_name = "Vulkan instance creation failed";
    return caps;
  }

  ChosenDevice dev;
  if (find_compute_device(vk, inst, dev)) {
    caps.available = true;
    caps.device_name = dev.props.deviceName;
    for (uint32_t i = 0; i < dev.mem_props.memoryHeapCount; ++i) {
      if (dev.mem_props.memoryHeaps[i].flags & 1u) {
        caps.vram_bytes += dev.mem_props.memoryHeaps[i].size;
      }
    }
  } else {
    caps.available = false;
    caps.device_name = "No Vulkan compute device";
  }

  vk.DestroyInstance(inst, nullptr);
  return caps;
}

std::unique_ptr<IFilterBackend> create_vulkan_backend() {
  return std::make_unique<VulkanBackend>();
}

}  // namespace deskcam_accel
