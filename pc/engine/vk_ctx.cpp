#include "vk_ctx.h"
#include "shaders_embedded.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>

namespace nbvk {

#define CHECK_VK(x)                                                               \
    do {                                                                          \
        VkResult _r = (x);                                                        \
        if (_r != VK_SUCCESS) {                                                   \
            std::fprintf(stderr, "Vulkan error %d at %s:%d\n", (int)_r, __FILE__, __LINE__); \
            return false;                                                         \
        }                                                                         \
    } while (0)

template <typename T>
void VkContext::load_inst_fn(T& fn, const char* name) {
    fn = reinterpret_cast<T>(vkGetInstanceProcAddr_(instance_, name));
}

template <typename T>
void VkContext::load_dev_fn(T& fn, const char* name) {
    fn = reinterpret_cast<T>(vkGetDeviceProcAddr_(device_, name));
}

VkContext::~VkContext() {
    shutdown();
}

bool VkContext::init(bool enable_profiling, uint32_t device_index) {
    profiling_ = enable_profiling;

    vk_lib_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!vk_lib_) {
        vk_lib_ = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!vk_lib_) {
        std::fprintf(stderr, "Failed to load libvulkan.so.1: %s\n", dlerror());
        return false;
    }

    vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkVoidFunction (*)(VkInstance, const char*)>(
        dlsym(vk_lib_, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr_) {
        std::fprintf(stderr, "Missing vkGetInstanceProcAddr\n");
        return false;
    }

    vkCreateInstance_ = reinterpret_cast<decltype(vkCreateInstance_)>(
        vkGetInstanceProcAddr_(nullptr, "vkCreateInstance"));
    if (!vkCreateInstance_) {
        std::fprintf(stderr, "Missing vkCreateInstance\n");
        return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "nanbeige-vk";
    app.applicationVersion = 1;
    app.pEngineName = "nanbeige-vk";
    app.engineVersion = 1;
    app.apiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    CHECK_VK(vkCreateInstance_(&ici, nullptr, &instance_));

    load_inst_fn(vkDestroyInstance_, "vkDestroyInstance");
    load_inst_fn(vkEnumeratePhysicalDevices_, "vkEnumeratePhysicalDevices");
    load_inst_fn(vkGetPhysicalDeviceProperties_, "vkGetPhysicalDeviceProperties");
    load_inst_fn(vkGetPhysicalDeviceProperties2_, "vkGetPhysicalDeviceProperties2");
    load_inst_fn(vkGetPhysicalDeviceFeatures2_, "vkGetPhysicalDeviceFeatures2");
    load_inst_fn(vkGetPhysicalDeviceQueueFamilyProperties_, "vkGetPhysicalDeviceQueueFamilyProperties");
    load_inst_fn(vkGetPhysicalDeviceMemoryProperties_, "vkGetPhysicalDeviceMemoryProperties");
    load_inst_fn(vkGetPhysicalDeviceMemoryProperties2_, "vkGetPhysicalDeviceMemoryProperties2");
    load_inst_fn(vkEnumerateDeviceExtensionProperties_, "vkEnumerateDeviceExtensionProperties");
    load_inst_fn(vkCreateDevice_, "vkCreateDevice");
    load_inst_fn(vkGetDeviceProcAddr_, "vkGetDeviceProcAddr");

    uint32_t dev_count = 0;
    CHECK_VK(vkEnumeratePhysicalDevices_(instance_, &dev_count, nullptr));
    if (dev_count == 0) {
        std::fprintf(stderr, "No Vulkan physical devices found\n");
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    CHECK_VK(vkEnumeratePhysicalDevices_(instance_, &dev_count, devs.data()));

    // Prefer discrete GPU unless device_index is specified > 0
    uint32_t chosen = std::min(device_index, dev_count - 1);
    if (device_index == 0) {
        for (uint32_t i = 0; i < dev_count; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties_(devs[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                chosen = i;
                break;
            }
        }
    }
    phys_ = devs[chosen];

    // Check extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties_(phys_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    vkEnumerateDeviceExtensionProperties_(phys_, nullptr, &ext_count, exts.data());

    bool has_amd_shader_core = false;
    bool has_subgrp_ctrl = false;
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_EXT_memory_budget") == 0) has_mem_budget_ = true;
        if (std::strcmp(e.extensionName, "VK_AMD_shader_core_properties") == 0) has_amd_shader_core = true;
        if (std::strcmp(e.extensionName, "VK_EXT_subgroup_size_control") == 0) has_subgrp_ctrl = true;
    }

    // Properties2 chain
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    subgroup_props_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    props2.pNext = &subgroup_props_;
    if (has_amd_shader_core) {
        amd_core_props_.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD;
        subgroup_props_.pNext = &amd_core_props_;
        has_amd_core_props_ = true;
    }
    if (vkGetPhysicalDeviceProperties2_) {
        vkGetPhysicalDeviceProperties2_(phys_, &props2);
        props_ = props2.properties;
    } else {
        vkGetPhysicalDeviceProperties_(phys_, &props_);
    }

    vkGetPhysicalDeviceMemoryProperties_(phys_, &mem_props_);

    // Query features
    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat2.pNext = &v12;
    v12.pNext = &v13;
    if (vkGetPhysicalDeviceFeatures2_) {
        vkGetPhysicalDeviceFeatures2_(phys_, &feat2);
    }
    has_subgroup_size_control_ = (v13.subgroupSizeControl == VK_TRUE) || has_subgrp_ctrl;

    // Pick compute queue (prefer dedicated compute if available, or graphics+compute)
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &qf_count, qfs.data());
    queue_family_ = 0;
    bool found_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            queue_family_ = i;
            found_qf = true;
            break;
        }
    }
    if (!found_qf) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family_ = i;
                found_qf = true;
                break;
            }
        }
    }
    if (!found_qf) {
        std::fprintf(stderr, "No compute queue family found\n");
        return false;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci{};
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = queue_family_;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &q_prio;

    std::vector<const char*> dev_exts;
    if (has_mem_budget_) dev_exts.push_back("VK_EXT_memory_budget");

    // Enable only supported Vulkan 1.2 / 1.3 features needed
    VkPhysicalDeviceVulkan12Features en_v12{};
    en_v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en_v12.storageBuffer8BitAccess = v12.storageBuffer8BitAccess;
    en_v12.uniformAndStorageBuffer8BitAccess = v12.uniformAndStorageBuffer8BitAccess;
    en_v12.shaderInt8 = v12.shaderInt8;
    en_v12.shaderFloat16 = v12.shaderFloat16;
    en_v12.scalarBlockLayout = v12.scalarBlockLayout;

    VkPhysicalDeviceVulkan13Features en_v13{};
    en_v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en_v13.subgroupSizeControl = v13.subgroupSizeControl;
    en_v13.computeFullSubgroups = v13.computeFullSubgroups;
    en_v13.maintenance4 = v13.maintenance4;
    en_v12.pNext = &en_v13;

    VkPhysicalDeviceFeatures2 en_feat2{};
    en_feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_feat2.pNext = &en_v12;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &en_feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    CHECK_VK(vkCreateDevice_(phys_, &dci, nullptr, &device_));

    load_dev_fn(vkDestroyDevice_, "vkDestroyDevice");
    load_dev_fn(vkGetDeviceQueue_, "vkGetDeviceQueue");
    load_dev_fn(vkCreateBuffer_, "vkCreateBuffer");
    load_dev_fn(vkDestroyBuffer_, "vkDestroyBuffer");
    load_dev_fn(vkGetBufferMemoryRequirements_, "vkGetBufferMemoryRequirements");
    load_dev_fn(vkAllocateMemory_, "vkAllocateMemory");
    load_dev_fn(vkFreeMemory_, "vkFreeMemory");
    load_dev_fn(vkBindBufferMemory_, "vkBindBufferMemory");
    load_dev_fn(vkMapMemory_, "vkMapMemory");
    load_dev_fn(vkUnmapMemory_, "vkUnmapMemory");
    load_dev_fn(vkCreateCommandPool_, "vkCreateCommandPool");
    load_dev_fn(vkDestroyCommandPool_, "vkDestroyCommandPool");
    load_dev_fn(vkAllocateCommandBuffers_, "vkAllocateCommandBuffers");
    load_dev_fn(vkBeginCommandBuffer_, "vkBeginCommandBuffer");
    load_dev_fn(vkEndCommandBuffer_, "vkEndCommandBuffer");
    load_dev_fn(vkResetCommandBuffer_, "vkResetCommandBuffer");
    load_dev_fn(vkQueueSubmit_, "vkQueueSubmit");
    load_dev_fn(vkCreateFence_, "vkCreateFence");
    load_dev_fn(vkDestroyFence_, "vkDestroyFence");
    load_dev_fn(vkWaitForFences_, "vkWaitForFences");
    load_dev_fn(vkResetFences_, "vkResetFences");
    load_dev_fn(vkCreateShaderModule_, "vkCreateShaderModule");
    load_dev_fn(vkDestroyShaderModule_, "vkDestroyShaderModule");
    load_dev_fn(vkCreatePipelineCache_, "vkCreatePipelineCache");
    load_dev_fn(vkDestroyPipelineCache_, "vkDestroyPipelineCache");
    load_dev_fn(vkCreateDescriptorSetLayout_, "vkCreateDescriptorSetLayout");
    load_dev_fn(vkDestroyDescriptorSetLayout_, "vkDestroyDescriptorSetLayout");
    load_dev_fn(vkCreatePipelineLayout_, "vkCreatePipelineLayout");
    load_dev_fn(vkDestroyPipelineLayout_, "vkDestroyPipelineLayout");
    load_dev_fn(vkCreateComputePipelines_, "vkCreateComputePipelines");
    load_dev_fn(vkDestroyPipeline_, "vkDestroyPipeline");
    load_dev_fn(vkCreateDescriptorPool_, "vkCreateDescriptorPool");
    load_dev_fn(vkDestroyDescriptorPool_, "vkDestroyDescriptorPool");
    load_dev_fn(vkAllocateDescriptorSets_, "vkAllocateDescriptorSets");
    load_dev_fn(vkUpdateDescriptorSets_, "vkUpdateDescriptorSets");
    load_dev_fn(vkCreateQueryPool_, "vkCreateQueryPool");
    load_dev_fn(vkDestroyQueryPool_, "vkDestroyQueryPool");
    load_dev_fn(vkGetQueryPoolResults_, "vkGetQueryPoolResults");
    load_dev_fn(vkCmdBindPipeline_, "vkCmdBindPipeline");
    load_dev_fn(vkCmdBindDescriptorSets_, "vkCmdBindDescriptorSets");
    load_dev_fn(vkCmdPushConstants_, "vkCmdPushConstants");
    load_dev_fn(vkCmdDispatch_, "vkCmdDispatch");
    load_dev_fn(vkCmdPipelineBarrier_, "vkCmdPipelineBarrier");
    load_dev_fn(vkCmdCopyBuffer_, "vkCmdCopyBuffer");
    load_dev_fn(vkCmdFillBuffer_, "vkCmdFillBuffer");
    load_dev_fn(vkCmdResetQueryPool_, "vkCmdResetQueryPool");
    load_dev_fn(vkCmdWriteTimestamp_, "vkCmdWriteTimestamp");

    vkGetDeviceQueue_(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    CHECK_VK(vkCreateCommandPool_(device_, &cpci, nullptr, &cmd_pool_));

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    CHECK_VK(vkAllocateCommandBuffers_(device_, &cbai, &cmd_));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    CHECK_VK(vkCreateFence_(device_, &fci, nullptr, &fence_));

    VkPipelineCacheCreateInfo pcci{};
    pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    CHECK_VK(vkCreatePipelineCache_(device_, &pcci, nullptr, &pipe_cache_));

    VkDescriptorPoolSize pool_sizes[1] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32768}};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 4096;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = pool_sizes;
    CHECK_VK(vkCreateDescriptorPool_(device_, &dpci, nullptr, &desc_pool_));

    if (props_.limits.timestampComputeAndGraphics) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = kMaxQueries;
        vkCreateQueryPool_(device_, &qpci, nullptr, &query_pool_);
    }

    return true;
}

void VkContext::shutdown() {
    if (!device_) {
        if (instance_) {
            vkDestroyInstance_(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        if (vk_lib_) {
            dlclose(vk_lib_);
            vk_lib_ = nullptr;
        }
        return;
    }

    destroy_buffer(staging_);

    for (auto& kv : pipelines_) {
        if (kv.second.pipeline) vkDestroyPipeline_(device_, kv.second.pipeline, nullptr);
        if (kv.second.layout) vkDestroyPipelineLayout_(device_, kv.second.layout, nullptr);
        if (kv.second.set_layout) vkDestroyDescriptorSetLayout_(device_, kv.second.set_layout, nullptr);
    }
    pipelines_.clear();

    if (query_pool_) { vkDestroyQueryPool_(device_, query_pool_, nullptr); query_pool_ = VK_NULL_HANDLE; }
    if (desc_pool_) { vkDestroyDescriptorPool_(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
    if (pipe_cache_) { vkDestroyPipelineCache_(device_, pipe_cache_, nullptr); pipe_cache_ = VK_NULL_HANDLE; }
    if (fence_) { vkDestroyFence_(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
    if (cmd_pool_) { vkDestroyCommandPool_(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }

    vkDestroyDevice_(device_, nullptr);
    device_ = VK_NULL_HANDLE;

    if (instance_) {
        vkDestroyInstance_(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    if (vk_lib_) {
        dlclose(vk_lib_);
        vk_lib_ = nullptr;
    }
}

uint32_t VkContext::compute_units() const {
    if (has_amd_core_props_) {
        return amd_core_props_.shaderEngineCount *
               amd_core_props_.shaderArraysPerEngineCount *
               amd_core_props_.computeUnitsPerShaderArray;
    }
    return 0;
}

uint32_t VkContext::find_memory_type(uint32_t type_bits, VkFlags required, VkFlags preferred) const {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if (!(type_bits & (1u << i))) continue;
        VkFlags flags = mem_props_.memoryTypes[i].propertyFlags;
        if ((flags & required) == required) {
            if ((flags & preferred) == preferred) {
                return i;
            }
            if (fallback == UINT32_MAX) fallback = i;
        }
    }
    return fallback;
}

GpuBuffer VkContext::create_buffer(VkDeviceSize size, VkFlags usage, VkFlags mem_props, MemCategory cat, const char* debug_name) {
    GpuBuffer out{};
    out.size = size;
    out.category = cat;
    out.device_local = (mem_props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer_(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateBuffer failed (%s, size=%llu)\n",
                     debug_name ? debug_name : "", (unsigned long long)size);
        return {};
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements_(device_, out.buffer, &req);

    uint32_t mem_idx = find_memory_type(req.memoryTypeBits, mem_props);
    if (mem_idx == UINT32_MAX) {
        std::fprintf(stderr, "No matching memory type (%s, bits=0x%x, req=0x%x)\n",
                     debug_name ? debug_name : "", req.memoryTypeBits, mem_props);
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        return {};
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;

    if (vkAllocateMemory_(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        std::fprintf(stderr, "vkAllocateMemory failed (%s, size=%llu MiB)\n",
                     debug_name ? debug_name : "", (unsigned long long)(req.size >> 20));
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        return {};
    }

    if (vkBindBufferMemory_(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
        vkFreeMemory_(device_, out.memory, nullptr);
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        return {};
    }

    if (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (vkMapMemory_(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
            out.mapped = nullptr;
        }
    }

    if (out.device_local) {
        cat_bytes_[static_cast<int>(cat)] += req.size;
    }
    return out;
}

void VkContext::destroy_buffer(GpuBuffer& buf) {
    if (!device_ || !buf.buffer) return;
    if (buf.mapped) {
        vkUnmapMemory_(device_, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.device_local) {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements_(device_, buf.buffer, &req);
        auto& c = cat_bytes_[static_cast<int>(buf.category)];
        c = (c >= req.size) ? (c - req.size) : 0;
    }
    vkDestroyBuffer_(device_, buf.buffer, nullptr);
    vkFreeMemory_(device_, buf.memory, nullptr);
    buf.buffer = VK_NULL_HANDLE;
    buf.memory = VK_NULL_HANDLE;
    buf.size = 0;
}

bool VkContext::ensure_staging(VkDeviceSize needed) {
    if (staging_.buffer && staging_cap_ >= needed) return true;
    destroy_buffer(staging_);
    VkDeviceSize sz = std::max<VkDeviceSize>(needed, 64ull << 20);
    staging_ = create_buffer(
        sz,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        MemCategory::HostStaging,
        "staging");
    if (!staging_.buffer || !staging_.mapped) {
        staging_ = create_buffer(
            sz,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            MemCategory::HostStaging,
            "staging");
    }
    if (!staging_.buffer || !staging_.mapped) return false;
    staging_cap_ = sz;
    return true;
}

bool VkContext::upload_buffer(const GpuBuffer& dst, VkDeviceSize dst_offset, const void* src, VkDeviceSize size) {
    if (size == 0) return true;
    if (dst.mapped) {
        std::memcpy(static_cast<uint8_t*>(dst.mapped) + dst_offset, src, size);
        return true;
    }
    const VkDeviceSize chunk = 64ull << 20;
    if (!ensure_staging(std::min(size, chunk))) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src);
    VkDeviceSize off = 0;
    while (off < size) {
        VkDeviceSize n = std::min(size - off, staging_cap_);
        std::memcpy(staging_.mapped, p + off, n);
        begin_cmd();
        cmd_copy_buffer(staging_, 0, dst, dst_offset + off, n);
        if (!submit_and_wait()) return false;
        off += n;
    }
    return true;
}

bool VkContext::download_buffer(const GpuBuffer& src, VkDeviceSize src_offset, void* dst, VkDeviceSize size) {
    if (size == 0) return true;
    if (src.mapped) {
        std::memcpy(dst, static_cast<const uint8_t*>(src.mapped) + src_offset, size);
        return true;
    }
    const VkDeviceSize chunk = 64ull << 20;
    if (!ensure_staging(std::min(size, chunk))) return false;
    uint8_t* p = static_cast<uint8_t*>(dst);
    VkDeviceSize off = 0;
    while (off < size) {
        VkDeviceSize n = std::min(size - off, staging_cap_);
        begin_cmd();
        cmd_copy_buffer(src, src_offset + off, staging_, 0, n);
        if (!submit_and_wait()) return false;
        std::memcpy(p + off, staging_.mapped, n);
        off += n;
    }
    return true;
}

void VkContext::zero_buffer(const GpuBuffer& dst, VkDeviceSize offset, VkDeviceSize size) {
    begin_cmd();
    cmd_fill_buffer(dst, offset, size, 0);
    submit_and_wait();
}

const ComputePipeline* VkContext::get_or_create_pipeline(
    const std::string& shader_name,
    uint32_t num_storage_buffers,
    uint32_t push_constant_bytes,
    const std::vector<uint32_t>& spec_constants,
    uint32_t required_subgroup_size) {
    std::string key = shader_name + "#" + std::to_string(num_storage_buffers) + "#" + std::to_string(push_constant_bytes);
    for (uint32_t s : spec_constants) {
        key += "#" + std::to_string(s);
    }
    if (required_subgroup_size) {
        key += "@sg" + std::to_string(required_subgroup_size);
    }
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return &it->second;

    const shaders::ShaderBlob* blob = shaders::find_shader(shader_name);
    if (!blob) {
        std::fprintf(stderr, "Shader not found: %s\n", shader_name.c_str());
        return nullptr;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = blob->word_count * sizeof(uint32_t);
    smci.pCode = blob->words;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule_(device_, &smci, nullptr, &mod) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateShaderModule failed for %s\n", shader_name.c_str());
        return nullptr;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(num_storage_buffers);
    for (uint32_t i = 0; i < num_storage_buffers; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_storage_buffers;
    dslci.pBindings = bindings.data();
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout_(device_, &dslci, nullptr, &set_layout) != VK_SUCCESS) {
        vkDestroyShaderModule_(device_, mod, nullptr);
        return nullptr;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_bytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout;
    if (push_constant_bytes > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout_(device_, &plci, nullptr, &pipe_layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout_(device_, set_layout, nullptr);
        vkDestroyShaderModule_(device_, mod, nullptr);
        return nullptr;
    }

    std::vector<VkSpecializationMapEntry> spec_entries(spec_constants.size());
    for (uint32_t i = 0; i < spec_constants.size(); ++i) {
        spec_entries[i].constantID = i;
        spec_entries[i].offset = i * sizeof(uint32_t);
        spec_entries[i].size = sizeof(uint32_t);
    }
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = static_cast<uint32_t>(spec_entries.size());
    spec_info.pMapEntries = spec_entries.data();
    spec_info.dataSize = spec_constants.size() * sizeof(uint32_t);
    spec_info.pData = spec_constants.data();

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info{};
    sg_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sg_info.requiredSubgroupSize = required_subgroup_size;

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    if (!spec_constants.empty()) {
        cpci.stage.pSpecializationInfo = &spec_info;
    }
    if (has_subgroup_size_control_ && required_subgroup_size > 0) {
        cpci.stage.pNext = &sg_info;
        cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpci.layout = pipe_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult res = vkCreateComputePipelines_(device_, pipe_cache_, 1, &cpci, nullptr, &pipe);
    vkDestroyShaderModule_(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateComputePipelines failed for %s (%d)\n", shader_name.c_str(), (int)res);
        vkDestroyPipelineLayout_(device_, pipe_layout, nullptr);
        vkDestroyDescriptorSetLayout_(device_, set_layout, nullptr);
        return nullptr;
    }

    ComputePipeline cp{};
    cp.pipeline = pipe;
    cp.layout = pipe_layout;
    cp.set_layout = set_layout;
    cp.num_bindings = num_storage_buffers;
    cp.push_size = push_constant_bytes;
    cp.name = shader_name;

    auto [ins_it, _] = pipelines_.emplace(key, std::move(cp));
    return &ins_it->second;
}

VkDescriptorSet VkContext::alloc_descriptor_set(const ComputePipeline& pipe) {
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe.set_layout;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets_(device_, &dsai, &set) != VK_SUCCESS) {
        std::fprintf(stderr, "vkAllocateDescriptorSets failed\n");
        return VK_NULL_HANDLE;
    }
    return set;
}

void VkContext::update_descriptor_set(VkDescriptorSet set, uint32_t binding, const GpuBuffer& buf, VkDeviceSize offset, VkDeviceSize range) {
    VkDescriptorBufferInfo dbi{};
    dbi.buffer = buf.buffer;
    dbi.offset = offset;
    dbi.range = range;
    VkWriteDescriptorSet wds{};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = set;
    wds.dstBinding = binding;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wds.pBufferInfo = &dbi;
    vkUpdateDescriptorSets_(device_, 1, &wds, 0, nullptr);
}

void VkContext::begin_cmd() {
    vkResetCommandBuffer_(cmd_, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer_(cmd_, &cbbi);
    next_query_ = 0;
    frame_events_.clear();
    if (profiling_ && query_pool_) {
        vkCmdResetQueryPool_(cmd_, query_pool_, 0, kMaxQueries);
        vkCmdWriteTimestamp_(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, next_query_++);
    }
}

void VkContext::cmd_bind_and_dispatch(
    const ComputePipeline& pipe,
    VkDescriptorSet set,
    const void* push_data,
    uint32_t push_size,
    uint32_t gx, uint32_t gy, uint32_t gz,
    const char* profile_label) {
    vkCmdBindPipeline_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets_(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &set, 0, nullptr);
    if (push_data && push_size > 0) {
        vkCmdPushConstants_(cmd_, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    }
    vkCmdDispatch_(cmd_, gx, gy, gz);
    if (profiling_ && query_pool_ && next_query_ < kMaxQueries) {
        uint32_t q = next_query_++;
        vkCmdWriteTimestamp_(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, q);
        frame_events_.push_back({profile_label ? profile_label : pipe.name, q});
    }
}

void VkContext::cmd_barrier_compute() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkContext::cmd_barrier_transfer_to_compute() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkContext::cmd_barrier_compute_to_transfer() {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier_(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkContext::cmd_copy_buffer(const GpuBuffer& src, VkDeviceSize src_off, const GpuBuffer& dst, VkDeviceSize dst_off, VkDeviceSize size) {
    VkBufferCopy c{src_off, dst_off, size};
    vkCmdCopyBuffer_(cmd_, src.buffer, dst.buffer, 1, &c);
}

void VkContext::cmd_fill_buffer(const GpuBuffer& dst, VkDeviceSize off, VkDeviceSize size, uint32_t data) {
    vkCmdFillBuffer_(cmd_, dst.buffer, off, size, data);
}

bool VkContext::submit_and_wait() {
    CHECK_VK(vkEndCommandBuffer_(cmd_));
    vkResetFences_(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    CHECK_VK(vkQueueSubmit_(queue_, 1, &si, fence_));
    CHECK_VK(vkWaitForFences_(device_, 1, &fence_, VK_TRUE, UINT64_MAX));
    if (profiling_ && query_pool_ && next_query_ > 1) {
        collect_profile_queries();
    }
    return true;
}

void VkContext::collect_profile_queries() {
    std::vector<uint64_t> ts(next_query_);
    if (vkGetQueryPoolResults_(device_, query_pool_, 0, next_query_,
                               ts.size() * sizeof(uint64_t), ts.data(),
                               sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return;
    }
    const double ns_per_tick = props_.limits.timestampPeriod;
    for (const auto& ev : frame_events_) {
        if (ev.query_idx == 0) continue;
        uint64_t dt = ts[ev.query_idx] - ts[ev.query_idx - 1];
        double us = (static_cast<double>(dt) * ns_per_tick) * 1e-3;
        auto& s = totals_[ev.label];
        if (s.label.empty()) s.label = ev.label;
        s.total_us += us;
        s.count += 1;
    }
}

void VkContext::reset_profile_totals() {
    totals_.clear();
}

std::vector<ProfileSummary> VkContext::profile_totals() const {
    std::vector<ProfileSummary> out;
    out.reserve(totals_.size());
    for (const auto& kv : totals_) out.push_back(kv.second);
    std::sort(out.begin(), out.end(), [](const ProfileSummary& a, const ProfileSummary& b) {
        return a.total_us > b.total_us;
    });
    return out;
}

void VkContext::query_vram_budget(uint64_t& total_bytes, uint64_t& used_bytes, uint64_t& budget_bytes) const {
    total_bytes = 0;
    used_bytes = 0;
    budget_bytes = 0;
    for (uint32_t i = 0; i < mem_props_.memoryHeapCount; ++i) {
        if (mem_props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            total_bytes += mem_props_.memoryHeaps[i].size;
        }
    }
    if (has_mem_budget_ && vkGetPhysicalDeviceMemoryProperties2_) {
        VkPhysicalDeviceMemoryProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{};
        bud.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        mp2.pNext = &bud;
        vkGetPhysicalDeviceMemoryProperties2_(phys_, &mp2);
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
            if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                used_bytes += bud.heapUsage[i];
                budget_bytes += bud.heapBudget[i];
            }
        }
    }
}

uint64_t VkContext::total_tracked_device_bytes() const {
    return cat_bytes_[0] + cat_bytes_[1] + cat_bytes_[2] + cat_bytes_[3];
}

void VkContext::run_hw_roofline_bench() {
    std::printf("=== Polaris10 / Vulkan Hardware Roofline ===\n");
    std::printf("Device: %s | subgroup=%u | CUs=%u | sharedMem=%u B | maxSSBORange=%.2f GiB\n",
                device_name(), subgroup_size(), compute_units(), shared_mem_bytes(),
                max_ssbo_range() / (1024.0 * 1024.0 * 1024.0));

    // 1. STREAM Read Bandwidth Benchmark (512 MiB buffer, coalesced uvec4 loads)
    const VkDeviceSize bw_bytes = 512ull << 20;
    const uint32_t n_vec4 = static_cast<uint32_t>(bw_bytes / 16);
    GpuBuffer src = create_buffer(bw_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::Scratch, "bw_src");
    GpuBuffer dst = create_buffer(65536, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::Scratch, "bw_dst");
    zero_buffer(src, 0, bw_bytes);
    zero_buffer(dst, 0, 65536);

    const ComputePipeline* p_bw = get_or_create_pipeline("bench_bw", 2, 8);
    VkDescriptorSet ds_bw = alloc_descriptor_set(*p_bw);
    update_descriptor_set(ds_bw, 0, src);
    update_descriptor_set(ds_bw, 1, dst);

    const uint32_t wg_bw = 256;
    const uint32_t groups_bw = 4096; // each thread strides across 512 MiB
    struct { uint32_t n_vec4; uint32_t iters; } pc_bw{n_vec4, 1};

    // Warmup
    for (int i = 0; i < 3; ++i) {
        begin_cmd();
        cmd_bind_and_dispatch(*p_bw, ds_bw, &pc_bw, sizeof(pc_bw), groups_bw, 1, 1, "bw");
        submit_and_wait();
    }
    bool old_prof = profiling_;
    profiling_ = true;
    reset_profile_totals();
    const int bw_reps = 10;
    auto t0 = std::chrono::steady_clock::now();
    begin_cmd();
    for (int i = 0; i < bw_reps; ++i) {
        cmd_bind_and_dispatch(*p_bw, ds_bw, &pc_bw, sizeof(pc_bw), groups_bw, 1, 1, "bw_read_512m");
        cmd_barrier_compute();
    }
    submit_and_wait();
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto profs = profile_totals();
    double gpu_us = profs.empty() ? (wall_s * 1e6 / bw_reps) : (profs[0].total_us / profs[0].count);
    double gbps = (static_cast<double>(bw_bytes) / 1e9) / (gpu_us * 1e-6);
    std::printf("STREAM Read (512 MiB uvec4): %.2f us/pass -> %.2f GB/s (%.1f%% of 256 GB/s theoretical)\n",
                gpu_us, gbps, 100.0 * gbps / 256.0);

    destroy_buffer(src);
    destroy_buffer(dst);

    // 2. FP32 FMA Roofline Benchmark
    GpuBuffer fma_out = create_buffer(65536 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, MemCategory::Scratch, "fma_out");
    const ComputePipeline* p_fma = get_or_create_pipeline("bench_fma", 1, 8);
    VkDescriptorSet ds_fma = alloc_descriptor_set(*p_fma);
    update_descriptor_set(ds_fma, 0, fma_out);
    struct { uint32_t loops; uint32_t pad; } pc_fma{2048, 0};
    const uint32_t fma_groups = 1024;
    const uint32_t fma_wg = 256;
    // Per thread: 2048 loops * 64 FMAs (8 accumulators * 8) * 2 FLOPs = 262,144 FLOPs
    const double total_flops = static_cast<double>(fma_groups) * fma_wg * 2048.0 * 64.0 * 2.0;

    for (int i = 0; i < 3; ++i) {
        begin_cmd();
        cmd_bind_and_dispatch(*p_fma, ds_fma, &pc_fma, sizeof(pc_fma), fma_groups, 1, 1);
        submit_and_wait();
    }
    reset_profile_totals();
    begin_cmd();
    for (int i = 0; i < 5; ++i) {
        cmd_bind_and_dispatch(*p_fma, ds_fma, &pc_fma, sizeof(pc_fma), fma_groups, 1, 1, "fp32_fma");
        cmd_barrier_compute();
    }
    submit_and_wait();
    profs = profile_totals();
    double fma_us = profs[0].total_us / profs[0].count;
    double tflops = (total_flops / 1e12) / (fma_us * 1e-6);
    std::printf("FP32 Peak FMA: %.2f us/pass -> %.3f TFLOPS\n", fma_us, tflops);

    destroy_buffer(fma_out);
    profiling_ = old_prof;
}

} // namespace nbvk
