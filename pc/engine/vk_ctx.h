#pragma once
#include "vk_mini.h"
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace nbvk {

enum class MemCategory {
    Weights,
    KvCache,
    Scratch,
    DFlash2,
    HostStaging,
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    MemCategory category = MemCategory::Scratch;
    bool device_local = true;
};

struct ComputePipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    uint32_t num_bindings = 0;
    uint32_t push_size = 0;
    std::string name;
};

struct ProfileEvent {
    std::string label;
    uint32_t query_idx = 0;
};

struct ProfileSummary {
    std::string label;
    double total_us = 0.0;
    uint32_t count = 0;
};

class VkContext {
public:
    VkContext() = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    bool init(bool enable_profiling = false, uint32_t device_index = 0);
    void shutdown();

    GpuBuffer create_buffer(VkDeviceSize size, VkFlags usage, VkFlags mem_props, MemCategory cat, const char* debug_name = nullptr);
    void destroy_buffer(GpuBuffer& buf);

    bool upload_buffer(const GpuBuffer& dst, VkDeviceSize dst_offset, const void* src, VkDeviceSize size);
    bool download_buffer(const GpuBuffer& src, VkDeviceSize src_offset, void* dst, VkDeviceSize size);
    void zero_buffer(const GpuBuffer& dst, VkDeviceSize offset, VkDeviceSize size);

    const ComputePipeline* get_or_create_pipeline(
        const std::string& shader_name,
        uint32_t num_storage_buffers,
        uint32_t push_constant_bytes,
        const std::vector<uint32_t>& spec_constants = {},
        uint32_t required_subgroup_size = 64);

    VkDescriptorSet alloc_descriptor_set(const ComputePipeline& pipe);
    void update_descriptor_set(VkDescriptorSet set, uint32_t binding, const GpuBuffer& buf, VkDeviceSize offset = 0, VkDeviceSize range = VK_WHOLE_SIZE);

    // Single-command-buffer recording helpers
    void begin_cmd();
    void cmd_bind_and_dispatch(
        const ComputePipeline& pipe,
        VkDescriptorSet set,
        const void* push_data,
        uint32_t push_size,
        uint32_t gx, uint32_t gy, uint32_t gz,
        const char* profile_label = nullptr);
    void cmd_barrier_compute();
    void cmd_barrier_transfer_to_compute();
    void cmd_barrier_compute_to_transfer();
    void cmd_copy_buffer(const GpuBuffer& src, VkDeviceSize src_off, const GpuBuffer& dst, VkDeviceSize dst_off, VkDeviceSize size);
    void cmd_fill_buffer(const GpuBuffer& dst, VkDeviceSize off, VkDeviceSize size, uint32_t data);
    bool submit_and_wait();

    // Profiling
    void set_profiling(bool en) { profiling_ = en; }
    bool profiling() const { return profiling_; }
    void reset_profile_totals();
    std::vector<ProfileSummary> profile_totals() const;

    // Device info & memory accounting
    const char* device_name() const { return props_.deviceName; }
    uint32_t subgroup_size() const { return subgroup_props_.subgroupSize; }
    uint32_t shared_mem_bytes() const { return props_.limits.maxComputeSharedMemorySize; }
    uint32_t compute_units() const;
    VkDeviceSize min_ssbo_align() const { return props_.limits.minStorageBufferOffsetAlignment; }
    VkDeviceSize max_ssbo_range() const { return props_.limits.maxStorageBufferRange; }
    double timestamp_period_ns() const { return props_.limits.timestampPeriod; }
    void query_vram_budget(uint64_t& total_bytes, uint64_t& used_bytes, uint64_t& budget_bytes) const;
    uint64_t tracked_bytes(MemCategory cat) const { return cat_bytes_[static_cast<int>(cat)]; }
    uint64_t total_tracked_device_bytes() const;

    // Built-in hardware roofline microbenchmark
    void run_hw_roofline_bench();

private:
    void* vk_lib_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPipelineCache pipe_cache_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    GpuBuffer staging_{};
    VkDeviceSize staging_cap_ = 0;

    VkPhysicalDeviceProperties props_{};
    VkPhysicalDeviceSubgroupProperties subgroup_props_{};
    VkPhysicalDeviceShaderCorePropertiesAMD amd_core_props_{};
    bool has_amd_core_props_ = false;
    bool has_mem_budget_ = false;
    bool has_subgroup_size_control_ = false;
    VkPhysicalDeviceMemoryProperties mem_props_{};

    std::unordered_map<std::string, ComputePipeline> pipelines_;

    bool profiling_ = false;
    static constexpr uint32_t kMaxQueries = 4096;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    uint32_t next_query_ = 0;
    std::vector<ProfileEvent> frame_events_;
    std::unordered_map<std::string, ProfileSummary> totals_;

    uint64_t cat_bytes_[5]{};

    uint32_t find_memory_type(uint32_t type_bits, VkFlags required, VkFlags preferred = 0) const;
    bool ensure_staging(VkDeviceSize needed);
    void collect_profile_queries();

    // Vulkan function pointers
    template <typename T>
    void load_inst_fn(T& fn, const char* name);
    template <typename T>
    void load_dev_fn(T& fn, const char* name);

public:
    PFN_vkVoidFunction (*vkGetInstanceProcAddr_)(VkInstance, const char*) = nullptr;
    PFN_vkVoidFunction (*vkGetDeviceProcAddr_)(VkDevice, const char*) = nullptr;

    VkResult (*vkCreateInstance_)(const VkInstanceCreateInfo*, const void*, VkInstance*) = nullptr;
    void (*vkDestroyInstance_)(VkInstance, const void*) = nullptr;
    VkResult (*vkEnumeratePhysicalDevices_)(VkInstance, uint32_t*, VkPhysicalDevice*) = nullptr;
    void (*vkGetPhysicalDeviceProperties_)(VkPhysicalDevice, VkPhysicalDeviceProperties*) = nullptr;
    void (*vkGetPhysicalDeviceProperties2_)(VkPhysicalDevice, VkPhysicalDeviceProperties2*) = nullptr;
    void (*vkGetPhysicalDeviceFeatures2_)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*) = nullptr;
    void (*vkGetPhysicalDeviceQueueFamilyProperties_)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*) = nullptr;
    void (*vkGetPhysicalDeviceMemoryProperties_)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*) = nullptr;
    void (*vkGetPhysicalDeviceMemoryProperties2_)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*) = nullptr;
    VkResult (*vkEnumerateDeviceExtensionProperties_)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*) = nullptr;
    VkResult (*vkCreateDevice_)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*) = nullptr;
    void (*vkDestroyDevice_)(VkDevice, const void*) = nullptr;
    void (*vkGetDeviceQueue_)(VkDevice, uint32_t, uint32_t, VkQueue*) = nullptr;

    VkResult (*vkCreateBuffer_)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*) = nullptr;
    void (*vkDestroyBuffer_)(VkDevice, VkBuffer, const void*) = nullptr;
    void (*vkGetBufferMemoryRequirements_)(VkDevice, VkBuffer, VkMemoryRequirements*) = nullptr;
    VkResult (*vkAllocateMemory_)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*) = nullptr;
    void (*vkFreeMemory_)(VkDevice, VkDeviceMemory, const void*) = nullptr;
    VkResult (*vkBindBufferMemory_)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) = nullptr;
    VkResult (*vkMapMemory_)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**) = nullptr;
    void (*vkUnmapMemory_)(VkDevice, VkDeviceMemory) = nullptr;

    VkResult (*vkCreateCommandPool_)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*) = nullptr;
    void (*vkDestroyCommandPool_)(VkDevice, VkCommandPool, const void*) = nullptr;
    VkResult (*vkAllocateCommandBuffers_)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) = nullptr;
    VkResult (*vkBeginCommandBuffer_)(VkCommandBuffer, const VkCommandBufferBeginInfo*) = nullptr;
    VkResult (*vkEndCommandBuffer_)(VkCommandBuffer) = nullptr;
    VkResult (*vkResetCommandBuffer_)(VkCommandBuffer, VkFlags) = nullptr;
    VkResult (*vkQueueSubmit_)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) = nullptr;
    VkResult (*vkCreateFence_)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*) = nullptr;
    void (*vkDestroyFence_)(VkDevice, VkFence, const void*) = nullptr;
    VkResult (*vkWaitForFences_)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) = nullptr;
    VkResult (*vkResetFences_)(VkDevice, uint32_t, const VkFence*) = nullptr;

    VkResult (*vkCreateShaderModule_)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*) = nullptr;
    void (*vkDestroyShaderModule_)(VkDevice, VkShaderModule, const void*) = nullptr;
    VkResult (*vkCreatePipelineCache_)(VkDevice, const VkPipelineCacheCreateInfo*, const void*, VkPipelineCache*) = nullptr;
    void (*vkDestroyPipelineCache_)(VkDevice, VkPipelineCache, const void*) = nullptr;
    VkResult (*vkCreateDescriptorSetLayout_)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*) = nullptr;
    void (*vkDestroyDescriptorSetLayout_)(VkDevice, VkDescriptorSetLayout, const void*) = nullptr;
    VkResult (*vkCreatePipelineLayout_)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*) = nullptr;
    void (*vkDestroyPipelineLayout_)(VkDevice, VkPipelineLayout, const void*) = nullptr;
    VkResult (*vkCreateComputePipelines_)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*) = nullptr;
    void (*vkDestroyPipeline_)(VkDevice, VkPipeline, const void*) = nullptr;
    VkResult (*vkCreateDescriptorPool_)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*) = nullptr;
    void (*vkDestroyDescriptorPool_)(VkDevice, VkDescriptorPool, const void*) = nullptr;
    VkResult (*vkAllocateDescriptorSets_)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*) = nullptr;
    void (*vkUpdateDescriptorSets_)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*) = nullptr;

    VkResult (*vkCreateQueryPool_)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*) = nullptr;
    void (*vkDestroyQueryPool_)(VkDevice, VkQueryPool, const void*) = nullptr;
    VkResult (*vkGetQueryPoolResults_)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags) = nullptr;

    void (*vkCmdBindPipeline_)(VkCommandBuffer, uint32_t, VkPipeline) = nullptr;
    void (*vkCmdBindDescriptorSets_)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*) = nullptr;
    void (*vkCmdPushConstants_)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*) = nullptr;
    void (*vkCmdDispatch_)(VkCommandBuffer, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*vkCmdPipelineBarrier_)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t, const void*) = nullptr;
    void (*vkCmdCopyBuffer_)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) = nullptr;
    void (*vkCmdFillBuffer_)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) = nullptr;
    void (*vkCmdResetQueryPool_)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) = nullptr;
    void (*vkCmdWriteTimestamp_)(VkCommandBuffer, VkFlags, VkQueryPool, uint32_t) = nullptr;
};

} // namespace nbvk
