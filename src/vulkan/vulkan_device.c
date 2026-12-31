/**
 * @file vulkan_device.c
 * @brief Vulkan backend device management
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

VkInstance g_vk_instance = VK_NULL_HANDLE;
int g_vk_initialized = 0;
#ifdef SHADERC_AVAILABLE
shaderc_compiler_t g_shaderc_compiler = NULL;
#endif

ace_error_t vk_init(ace_backend_info_t* info) {
    (void)info;
    if (g_vk_initialized) return ACE_OK;

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "AgCompute",
        .applicationVersion = 1,
        .pEngineName = "ACE",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_2
    };
    VkInstanceCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info
    };

    if (vkCreateInstance(&create_info, NULL, &g_vk_instance) != VK_SUCCESS) {
        printf("[Vulkan] Failed to create instance\n");
        return ACE_ERROR_BACKEND;
    }

#ifdef SHADERC_AVAILABLE
    g_shaderc_compiler = shaderc_compiler_initialize();
    printf("[Vulkan] Backend initialized (with shaderc)\n");
#else
    printf("[Vulkan] Backend initialized\n");
#endif
    g_vk_initialized = 1;
    return ACE_OK;
}

void vk_shutdown(ace_backend_info_t* info) {
    (void)info;
#ifdef SHADERC_AVAILABLE
    if (g_shaderc_compiler) {
        shaderc_compiler_release(g_shaderc_compiler);
        g_shaderc_compiler = NULL;
    }
#endif
    /* 不显式调用 vkDestroyInstance：某些厂商驱动（如 NVIDIA 595.x）在进程内
     * 同时加载了 OpenCL/CUDA ICD 时，vkDestroyInstance 卸载其共享的
     * libnvidia-glcore 驱动库会在 dlclose 路径触发 SIGSEGV（经实测：纯 Vulkan
     * 进程不崩溃，仅当多个 ICD 共存时必现，调整卸载顺序亦无法规避）。
     * 这是驱动缺陷而非 agCompute 生命周期错误；VkInstance 及关联对象由进程
     * 退出时操作系统统一回收，对 ace_cleanup 的调用者完全透明，且无需按设备
     * 区分处理（符合"使用者不感知设备差异"的核心契约）。 */
    g_vk_instance = VK_NULL_HANDLE;
    g_vk_initialized = 0;
}

/* 枚举可用于通用计算的 Vulkan 物理设备（过滤非一致性的 D3D12 桥接 ICD）。
 *
 * Windows 上 Mesa Dozen 的「Microsoft Direct3D12 (...)」设备是 D3D12 到
 * Vulkan 的转换层，conformanceVersion=0，其计算管线创建会返回
 * VK_ERROR_OUT_OF_HOST_MEMORY；它不是可用的 Vulkan 计算后端。该平台差异
 * 由后端内化过滤，调用者看到的仍然是统一的设备列表，无需感知 ICD 实现。 */
static uint32_t vk_enumerate_usable_devices(VkPhysicalDevice* out, uint32_t cap) {
    uint32_t n = 0;
    if (!g_vk_instance || vkEnumeratePhysicalDevices(g_vk_instance, &n, NULL) != VK_SUCCESS || n == 0)
        return 0;
    VkPhysicalDevice* all = (VkPhysicalDevice*)malloc((size_t)n * sizeof(*all));
    if (!all) return 0;
    if (vkEnumeratePhysicalDevices(g_vk_instance, &n, all) != VK_SUCCESS) {
        free(all);
        return 0;
    }
    uint32_t kept = 0;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceDriverProperties dp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &dp
        };
        vkGetPhysicalDeviceProperties2(all[i], &p2);
        if (dp.driverID == VK_DRIVER_ID_MESA_DOZEN) continue;
        if (out && kept < cap) out[kept] = all[i];
        kept++;
    }
    free(all);
    return kept;
}

ace_error_t vk_device_count(int* count) {
    if (!g_vk_initialized) {
        *count = 0;
        return ACE_OK;
    }
    *count = (int)vk_enumerate_usable_devices(NULL, 0);
    return ACE_OK;
}

/* 查询物理设备是否声明某设备扩展（仅查支持性，无需在 VkDevice 上启用）。 */
static int vk_pd_has_extension(VkPhysicalDevice pd, const char* name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, NULL, &n, NULL) != VK_SUCCESS || n == 0)
        return 0;
    VkExtensionProperties* exts =
        (VkExtensionProperties*)malloc((size_t)n * sizeof(*exts));
    if (!exts) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, NULL, &n, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < n; i++) {
            if (strcmp(exts[i].extensionName, name) == 0) { found = 1; break; }
        }
    }
    free(exts);
    return found;
}

/* 探测物理计算单元数与每 CU 线程上限（OPT-A09 元数据部分）：
 * Vulkan 核心 API 不暴露 CU 数，过去的 limits 相除在多数 GPU 上恒为 1；
 * 这里优先使用厂商属性扩展读取真实值，无扩展时保持 0（未知，由调用方
 * 保守回退），不再把错误的 1 当作设备事实。 */
static void vk_probe_core_properties(VkPhysicalDevice pd, int subgroup_size,
                                     int* out_cu, int* out_threads_per_cu) {
    int cu = 0, tpc = 0;
#ifdef VK_AMD_shader_core_properties
    if (vk_pd_has_extension(pd, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderCorePropertiesAMD p = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &p
        };
        vkGetPhysicalDeviceProperties2(pd, &p2);
        long long c = (long long)p.shaderEngineCount *
                      (long long)p.shaderArraysPerEngineCount *
                      (long long)p.computeUnitsPerShaderArray;
        if (c > 0 && c < 100000) cu = (int)c;
        if (p.simdPerComputeUnit > 0 && p.wavefrontsPerSimd > 0 && p.wavefrontSize > 0) {
            long long t = (long long)p.simdPerComputeUnit *
                          (long long)p.wavefrontsPerSimd *
                          (long long)p.wavefrontSize;
            if (t > 0 && t < 100000) tpc = (int)t;
        }
    }
#endif
#ifdef VK_NV_shader_sm_builtins
    if (vk_pd_has_extension(pd, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) {
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV p = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &p
        };
        vkGetPhysicalDeviceProperties2(pd, &p2);
        if (p.shaderSMCount > 0 && p.shaderSMCount < 100000) cu = (int)p.shaderSMCount;
        if (p.shaderWarpsPerSM > 0) {
            int w = subgroup_size > 0 ? subgroup_size : 32;
            long long t = (long long)p.shaderWarpsPerSM * w;
            if (t > 0 && t < 100000) tpc = (int)t;
        }
    }
#endif
    (void)pd; (void)subgroup_size;
    *out_cu = cu;
    *out_threads_per_cu = tpc;
}

ace_error_t vk_device_get(int idx, void** dev) {
    if (!g_vk_initialized) return ACE_ERROR_DEVICE;

    uint32_t count = vk_enumerate_usable_devices(NULL, 0);
    if (idx < 0 || (uint32_t)idx >= count) return ACE_ERROR_DEVICE;

    VkPhysicalDevice* devices = (VkPhysicalDevice*)malloc(count * sizeof(VkPhysicalDevice));
    if (!devices) return ACE_ERROR_MEM;
    uint32_t got = vk_enumerate_usable_devices(devices, count);
    if ((uint32_t)idx >= got) {
        free(devices);
        return ACE_ERROR_DEVICE;
    }

    vk_device_internal_t* d = (vk_device_internal_t*)calloc(1, sizeof(*d));
    d->dev = (vk_device_t*)calloc(1, sizeof(vk_device_t));
    d->dev->physical_device = devices[idx];
    vkGetPhysicalDeviceProperties(d->dev->physical_device, &d->dev->props);
    vkGetPhysicalDeviceMemoryProperties(d->dev->physical_device, &d->dev->mem_props);
    {
        VkPhysicalDeviceSubgroupProperties sg_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sg_props
        };
        vkGetPhysicalDeviceProperties2(d->dev->physical_device, &props2);
        d->dev->subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 1;
    }
    vk_probe_core_properties(d->dev->physical_device, (int)d->dev->subgroup_size,
                             &d->dev->shader_core_count, &d->dev->max_threads_per_cu);

    /* 检测设备特性并初始化类型表 */
    vk_device_features_t features;
    vk_detect_device_features(d->dev->physical_device, &features);
    vk_dtype_table_init(&d->dtype_table, &features);

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d->dev->physical_device, &qcount, NULL);
    VkQueueFamilyProperties* qprops = (VkQueueFamilyProperties*)malloc(qcount * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(d->dev->physical_device, &qcount, qprops);
    for (uint32_t i = 0; i < qcount; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            d->dev->queue_family = i;
            break;
        }
    }
    free(qprops);

    /* ---- Runtime-extension feature/extension detection (shared with
     * vulkan_runtime_ext.c: enables bufferDeviceAddress, external memory fd,
     * timeline semaphores on the VkDevice created below) ---- */
    vk_ext_detect(d->dev);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &priority
    };

    /* Enable optional VkDevice extensions detected above (KHR suffix names
     * are core aliases in the 1.4 headers). */
    const char* ext_names[8];
    int ext_count = 0;
    if (d->dev->has_bda)            ext_names[ext_count++] = VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME;
    /* POSIX fd 外部句柄扩展为 Unix 专属；Windows 上启用会导致 vkCreateDevice 失败。
     * Windows 的跨进程句柄导出尚未实现，此时 has_external_memory 会在解析阶段降级为 0。 */
#ifndef _WIN32
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#endif

    /* Optional feature structs chained into VkDeviceCreateInfo. */
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES
    };
    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    };
    VkPhysicalDeviceTimelineSemaphoreFeatures tls_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES
    };
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
    };
    void* next = NULL;
    if (d->dev->api_version_12) {
        /* Request bufferDeviceAddress through the 1.2 chain (do not chain
         * bda_feat here: requesting the same feature twice is invalid). */
        feat12.bufferDeviceAddress = d->dev->has_bda ? VK_TRUE : VK_FALSE;
        next = &feat12;
    } else if (d->dev->has_bda) {
        bda_feat.bufferDeviceAddress = VK_TRUE;
        next = &bda_feat;
    }
    if (d->dev->has_timeline_semaphore) {
        tls_feat.timelineSemaphore = VK_TRUE;
        tls_feat.pNext = next;
        next = &tls_feat;
    }
    /* 启用 8/16 位存储与 shaderFloat16/shaderInt8：自定义内核用 int8_t/uint8_t
     * 参数表达 int8 KV/量化权重，用 float16_t 表达 FP16。先查询再只启用支持的特性。 */
    VkPhysicalDevice8BitStorageFeatures storage8_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES
    };
    VkPhysicalDevice16BitStorageFeatures storage16_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES
    };
    VkPhysicalDeviceShaderFloat16Int8Features float16_int8_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES
    };
    {
        VkPhysicalDeviceFeatures2 q2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
        };
        storage8_feat.pNext = &storage16_feat;
        storage16_feat.pNext = &float16_int8_feat;
        q2.pNext = &storage8_feat;
        vkGetPhysicalDeviceFeatures2(d->dev->physical_device, &q2);
    }
    if (storage8_feat.storageBuffer8BitAccess) {
        storage8_feat.pNext = next;
        next = &storage8_feat;
    }
    if (storage16_feat.storageBuffer16BitAccess) {
        storage16_feat.pNext = next;
        next = &storage16_feat;
    }
    if (float16_int8_feat.shaderFloat16 || float16_int8_feat.shaderInt8) {
        float16_int8_feat.pNext = next;
        next = &float16_int8_feat;
    }
    feat2.pNext = next;

    VkDeviceCreateInfo dev_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qinfo,
        .enabledExtensionCount = (uint32_t)ext_count,
        .ppEnabledExtensionNames = ext_names,
        .pNext = &feat2
    };

    VkResult create_res = vkCreateDevice(d->dev->physical_device, &dev_info, NULL, &d->dev->device);
    if (create_res != VK_SUCCESS) {
        printf("[Vulkan] vkCreateDevice failed: %d (dev=%s)\n",
               (int)create_res, d->dev->props.deviceName);
        free(d->dev);
        free(d);
        free(devices);
        return ACE_ERROR_DEVICE;
    }

    vkGetDeviceQueue(d->dev->device, d->dev->queue_family, 0, &d->dev->queue);

    /* Resolve optional runtime-extension function pointers now that the
     * VkDevice exists (downgrades has_bda / has_external_memory if the
     * loader does not provide them). */
    vk_ext_resolve_fns(d->dev);

    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    vkCreateCommandPool(d->dev->device, &pool_info, NULL, &d->dev->cmd_pool);

    /* Transient pool for stream command buffers (created eagerly so stream
     * create never fails on allocation). */
    VkCommandPoolCreateInfo stream_pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    vkCreateCommandPool(d->dev->device, &stream_pool_info, NULL, &d->dev->stream_pool);

    /* Timing query pool (one pair per dispatch slot; reset per submit). */
    VkQueryPoolCreateInfo qp_info = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2
    };
    vkCreateQueryPool(d->dev->device, &qp_info, NULL, &d->timing_pool);

    d->kernel_count = 0;
    d->cmd_buffer_index = 0;

    /* 预分配命令缓冲池 */
    VkCommandBufferAllocateInfo cmd_alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = d->dev->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = MAX_CMD_BUFFERS
    };
    vkAllocateCommandBuffers(d->dev->device, &cmd_alloc, d->cmd_buffers);

    /* 创建 fence 和 semaphore */
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT
    };
    VkSemaphoreCreateInfo sem_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
    };

    for (int i = 0; i < MAX_CMD_BUFFERS; i++) {
        vkCreateFence(d->dev->device, &fence_info, NULL, &d->fences[i]);
        vkCreateSemaphore(d->dev->device, &sem_info, NULL, &d->semaphores[i]);
    }

    printf("[Vulkan] Device: %s\n", d->dev->props.deviceName);
    free(devices);
    *dev = d;
    return ACE_OK;
}

void vk_device_release(void* dev) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (d) {
        /* Free command buffers */
        vkFreeCommandBuffers(d->dev->device, d->dev->cmd_pool, MAX_CMD_BUFFERS, d->cmd_buffers);

        /* Free fences and semaphores */
        for (int i = 0; i < MAX_CMD_BUFFERS; i++) {
            vkDestroyFence(d->dev->device, d->fences[i], NULL);
            vkDestroySemaphore(d->dev->device, d->semaphores[i], NULL);
        }

        /* Free cached kernels */
        for (int i = 0; i < d->kernel_count; i++) {
            vk_cached_kernel_t* k = &d->kernels[i];
            if (k->pipeline) vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
            if (k->layout) vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
            if (k->desc_layout) vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
            if (k->shader) vkDestroyShaderModule(d->dev->device, k->shader, NULL);
            if (k->desc_pool) vkDestroyDescriptorPool(d->dev->device, k->desc_pool, NULL);
            free(k->name);
            free(k->src);
        }
        if (d->timing_pool) vkDestroyQueryPool(d->dev->device, d->timing_pool, NULL);
        if (d->dev->stage_mem) {
            if (d->dev->stage_map) vkUnmapMemory(d->dev->device, d->dev->stage_mem);
            vkFreeMemory(d->dev->device, d->dev->stage_mem, NULL);
        }
        if (d->dev->stage_buf) vkDestroyBuffer(d->dev->device, d->dev->stage_buf, NULL);
        if (d->dev->mem_cmd_pool) vkDestroyCommandPool(d->dev->device, d->dev->mem_cmd_pool, NULL);
        if (d->dev->stream_pool) vkDestroyCommandPool(d->dev->device, d->dev->stream_pool, NULL);
        vkDestroyCommandPool(d->dev->device, d->dev->cmd_pool, NULL);
        vkDestroyDevice(d->dev->device, NULL);
        free(d->dev);
        free(d);
    }
}

/* VkPhysicalDeviceProperties.vendorID 是 PCI-SIG 厂商号；映射为与其他后端
 * 一致的可读厂商名。未收录的厂商回退为 "Vulkan"（后端标识，不谎报厂商）。 */
static const char* vk_vendor_name(uint32_t vendor_id) {
    switch (vendor_id) {
        case 0x10DE: return "NVIDIA";
        case 0x1002: return "AMD";
        case 0x8086: return "Intel";
        case 0x15AD: return "VMware";
        case 0x1AF4: return "Virtio";
        case 0x1AE3: return "Red Hat";
        case 0x106B: return "Apple";
        case 0x13B5: return "Arm";
        case 0x13CB: return "Qualcomm";
        case 0x1010: return "ImgTec";
        case 0x1AC1: return "Allwinnertech";
        case 0x1FE3: return "MooreThreads";
        default:     return "Vulkan";
    }
}

ace_error_t vk_device_props(void* dev, void* props) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    if (!d || !p) return ACE_ERROR_DEVICE;

    memset(p, 0, sizeof(*p));
    p->type = (ace_device_type_t)ACE_BACKEND_DEVICE_VULKAN;
    strncpy(p->name, d->dev->props.deviceName, sizeof(p->name) - 1);
    strncpy(p->vendor, vk_vendor_name(d->dev->props.vendorID), sizeof(p->vendor) - 1);
    /* Vulkan 无厂商架构名：CPU 类设备（llvmpipe 等软件光栅化）报 "cpu"；
     * GPU 类设备用驱动报告的 Vulkan 版本表达实现代次 */
    if (d->dev->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        strcpy(p->arch, "cpu");
    } else {
        snprintf(p->arch, sizeof(p->arch), "vulkan_%d_%d",
                 VK_VERSION_MAJOR(d->dev->props.apiVersion),
                 VK_VERSION_MINOR(d->dev->props.apiVersion));
    }
    p->total_memory = d->dev->mem_props.memoryHeaps[0].size;
    p->max_threads = d->dev->props.limits.maxComputeWorkGroupSize[0];
    /* 优先使用厂商属性扩展探测的真实 CU 数；无扩展时按 limits 保守估算
     * （多数驱动得到 1，仅作为下界而非硬件事实）。 */
    if (d->dev->shader_core_count > 0) {
        p->compute_units = d->dev->shader_core_count;
    } else {
        p->compute_units = (int)(d->dev->props.limits.maxComputeWorkGroupInvocations /
                                 d->dev->props.limits.maxComputeWorkGroupSize[0]);
        if (p->compute_units < 1) p->compute_units = 1;
    }
    p->max_shared_memory = (size_t)d->dev->props.limits.maxComputeSharedMemorySize;
    p->max_shared_memory_optin = p->max_shared_memory;
    p->max_shared_memory_per_cu = p->max_shared_memory;
    p->max_threads_per_cu = d->dev->max_threads_per_cu;
    p->warp_size = (size_t)(d->dev->subgroup_size ? d->dev->subgroup_size : 0);
    /* 能力位掩码（OPT-T04）：与 JIT 前奏注入的 ACE_DEVICE_CAPS 同源。
     * Vulkan 无 MMA/DP4A/XMX 类专用张量指令的中立等价物，
     * 当前仅原生 float16 存储/运算能力可报告 */
    p->capabilities = d->dtype_table.features.has_float16 ? ACE_DEVICE_CAP_NATIVE_F16 : 0;
    return ACE_OK;
}

#endif /* VULKAN_AVAILABLE */
