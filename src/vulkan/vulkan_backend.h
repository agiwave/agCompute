/**
 * @file vulkan_backend.h
 * @brief Vulkan backend internal header
 */
#ifndef VULKAN_BACKEND_H
#define VULKAN_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "vulkan_dtype_table.h"

#ifdef VULKAN_AVAILABLE

#include <vulkan/vulkan.h>

#ifdef SHADERC_AVAILABLE
#include <shaderc/shaderc.h>
#endif

/* ============================================================================
 * Internal structures
 * ============================================================================ */

typedef struct {
    VkPhysicalDevice physical_device;
    VkDevice device;
    VkQueue queue;
    VkCommandPool cmd_pool;
    uint32_t queue_family;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t subgroup_size;
    /* 计算核心属性（厂商属性扩展探测；0=未知，由通用 limits 保守回退）：
     *  - shader_core_count: 物理 CU/SM 数（AMD shader_core_properties /
     *    NVIDIA shader_sm_builtins）
     *  - max_threads_per_cu: 每 CU 可驻留线程上限（NVIDIA warps/SM × wave，
     *    AMD SIMD×wavefronts×wave） */
    int shader_core_count;
    int max_threads_per_cu;

    /* ---- Runtime extension (vulkan_runtime_ext.c) ---- */
    VkCommandPool stream_pool;            /* transient pool for streams */
    int api_version_12;                   /* physical device supports Vulkan 1.2+ */
    int has_bda;                          /* bufferDeviceAddress (device enabled) */
    int has_external_memory;              /* externalMemory (VK 1.1+) / fd export enabled */
    int has_timeline_semaphore;           /* timelineSemaphore feature available */
    /* waitSemaphores 支持提交等待边（VK 1.2 核心）。缺它时 stream_wait_event
     * 只能退化为宿主阻塞等待，会破坏「不阻塞宿主」的跨后端契约。 */
    int supports_submit_wait;             /* Vulkan 1.0 core: pWaitSemaphores */
    VkSemaphoreType timeline_type;        /* TIMELINE or BINARY depending on has_timeline_semaphore */

    PFN_vkGetBufferDeviceAddress pfn_bda;
    PFN_vkGetMemoryFdKHR pfn_mem_fd;      /* exported via VK_KHR_external_memory_fd */
    PFN_vkGetFenceFdKHR pfn_fence_fd;     /* exported via VK_KHR_external_fence_fd */
    PFN_vkGetSemaphoreFdKHR pfn_sem_fd;   /* exported via VK_KHR_external_semaphore_fd */

    /* Per-device reusable host staging buffer for device-local transfers
     * (guarded by stage_busy; falls back to one-shot allocation when busy). */
    VkBuffer stage_buf;
    VkDeviceMemory stage_mem;
    void* stage_map;
    size_t stage_cap;
    int stage_coherent;                   /* 1 = 暂存内存 HOST_COHERENT（无需 flush/invalidate） */
    volatile int stage_busy;
    /* Reusable one-shot command buffer for synchronous staging copies. */
    VkCommandPool mem_cmd_pool;
    VkCommandBuffer mem_cmd;
    volatile int cmd_busy;
} vk_device_t;

/* Unified device-buffer representation.
 *
 * Every ace buffer object (allocated via the plain mem path OR the managed
 * mem_ext path) is a vk_buffer_t. There is exactly ONE buffer type so the
 * core layer can hand the same pointer back to mem_free / native_ptr /
 * read_async without any type casting or sentinel probing.
 *
 * The `is_managed` flag lives INSIDE the struct (no out-of-bounds sentinel
 * read). `staging` is only used by managed allocations (an alias VkBuffer so
 * kernel descriptors can reference the managed VkDeviceMemory); it is
 * VK_NULL_HANDLE for plain buffers. */
typedef struct vk_buffer_s {
    VkBuffer buffer;          /* primary VkBuffer (storage/descriptor target) */
    VkDeviceMemory memory;    /* backing allocation */
    size_t size;
    void* mapped;             /* host-visible mapping (may be NULL) */
    vk_device_t* dev;
    VkBuffer staging;         /* managed-only alias buffer (VK_NULL_HANDLE otherwise) */
    int is_managed;           /* 1 when allocated via mem_ext alloc_managed */
    int host_visible;         /* 1 when memory type is host-visible (mapped/memcpy path) */
    int host_cached;          /* 1 when host-visible memory is CPU-cached (fast reads) */
} vk_buffer_t;

/* 每设备缓存的内核 */
typedef struct {
    int id;                /* 内核 ID (core_id * 16 + dtype) */
    char* name;
    char* src;
    VkShaderModule shader;
    VkPipeline pipeline;
    VkPipelineLayout layout;
    VkDescriptorSetLayout desc_layout;
    VkDescriptorPool desc_pool;
    VkDescriptorSet desc_set;
    int n_buffers;
    int n_scalars;
    uint32_t block[3];     /* 当前着色器编译时使用的工作组大小 */
    /* 描述符值缓存（OPT-O11）：仅当绑定的缓冲对象或偏移变化时调用
     * vkUpdateDescriptorSets，避免提交中的命令缓冲与描述符更新竞争。 */
    VkBuffer last_buffers[8];
    size_t last_offsets[8];  /* 每 buffer 的描述符字节偏移（视图参数用） */
    int desc_valid;
} vk_cached_kernel_t;

#define MAX_CACHED_KERNELS 64
#define MAX_CMD_BUFFERS 16

typedef struct {
    vk_device_t* dev;
    vk_cached_kernel_t kernels[MAX_CACHED_KERNELS];
    int kernel_count;
    VkCommandBuffer cmd_buffers[MAX_CMD_BUFFERS];
    int cmd_buffer_index;
    VkFence fences[MAX_CMD_BUFFERS];
    VkSemaphore semaphores[MAX_CMD_BUFFERS];
    vk_dtype_table_t dtype_table;  /* 设备级别的类型表 */

    /* ---- Runtime extension state ---- */
    VkQueryPool timing_pool;        /* timestamp queries (VK 1.2 core / VK_EXT) */
    VkPipelineCache pipeline_cache; /* precompiled SPIR-V cache for native path */
} vk_device_internal_t;

/* ============================================================================
 * Type utilities (vulkan_type_utils.c)
 * ============================================================================ */

/* 检测设备特性 */
void vk_detect_device_features(VkPhysicalDevice physical_device, vk_device_features_t* features);

/* 检测运行时扩展能力（buffer device address / external memory / timeline
 * semaphore / Vulkan 1.2）。必须在 vkCreateDevice 之前调用。 */
void vk_ext_detect(vk_device_t* dev);

/* 设备创建后解析扩展函数指针（loader 直接导出则用之，否则降级）。 */
void vk_ext_resolve_fns(vk_device_t* dev);

/* 设备级别的类型信息访问 */
static inline const char* vk_get_type_name(const vk_device_internal_t* dev, ace_dtype_t dtype) {
    return vk_dtype_info(&dev->dtype_table, dtype)->name;
}

/* block 为工作组大小，直接编译进 GLSL 的 local_size 限定符。
 * 不使用 specialization constants：部分驱动（RADV）无法可靠处理
 * LocalSizeId 的 specialization，且编译期固定与其他后端语义一致。 */
char* vk_translate_to_glsl(const vk_device_internal_t* dev, const char* name, const char* src,
                           ace_dtype_t dtype, ace_dtype_t dtype2, const uint32_t block[3],
                           int* n_buffers, int* n_scalars);

/* ============================================================================
 * Device management (vulkan_device.c)
 * ============================================================================ */

ace_error_t vk_init(ace_backend_info_t* info);
void vk_shutdown(ace_backend_info_t* info);
ace_error_t vk_device_count(int* count);
ace_error_t vk_device_get(int idx, void** dev);
void vk_device_release(void* dev);
ace_error_t vk_device_props(void* dev, void* props);

/* ============================================================================
 * Memory management (vulkan_memory.c)
 * ============================================================================ */

ace_error_t vk_mem_alloc(void* dev, size_t size, void** ptr);
void vk_mem_free(void* dev, void* ptr);
ace_error_t vk_mem_write(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t size);
ace_error_t vk_mem_read(void* dev, void* dst, const void* src,
                        size_t src_offset, size_t size);
ace_error_t vk_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size);
ace_error_t vk_mem_copy(void* dev, void* dst, const void* src,
                        size_t dst_offset, size_t src_offset, size_t size);
ace_error_t vk_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                           const void* src, size_t src_offset, size_t src_pitch,
                           size_t width, size_t height);
ace_error_t vk_finish(void* dev);

/* ============================================================================
 * Kernel management (vulkan_kernel.c)
 * ============================================================================ */

ace_error_t vk_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n);

/* 带字节偏移的内核执行（ace_backend_ops_t::kernel_launch_ex 实现）：
 * args[i]（sizes[i]==0）为 buffer 参数时，offs[i] 是数据区起始字节偏移，
 * descriptor 用 offset=offs[i] 引用底层 VkBuffer 的对应区间。 */
ace_error_t vk_kernel_launch_ex(void* dev, ace_kernel_def_t* kernel_def,
                                 ace_launch_config_t* cfg, void** args, size_t* sizes,
                                 int n, const size_t* offs);

/* ============================================================================
 * Global state
 * ============================================================================ */

extern VkInstance g_vk_instance;
extern int g_vk_initialized;
#ifdef SHADERC_AVAILABLE
extern shaderc_compiler_t g_shaderc_compiler;
#endif

/* ============================================================================
 * Runtime extensions (vulkan_runtime_ext.c)
 * ============================================================================ */

/* Registration entry called from ace_backend_init_extra() */
void vk_register_ext_ops(ace_backend_ops_t* ops);
/* Flush a stream's pending batched dispatches (OPT-O11). */
ace_error_t vk_stream_flush(void* stream);
/* Flush and wait for the stream's in-flight work (OPT-O11), used before
 * mutating shared descriptor sets or destroying cached pipelines. */
ace_error_t vk_stream_sync(void* stream);

/* Shared kernel-launch helpers (implemented in vulkan_kernel.c) used by
 * both the sync path and the async extension path.
 * stream: 异步流句柄（NULL 表示同步路径）；描述符需要更新时会先 flush 该流。 */
ace_error_t vk_prepare_kernel(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                              void** args, size_t* sizes, int n,
                              const uint32_t block[3],
                              const vk_cached_kernel_t** k_out,
                              uint8_t* push_data, size_t* push_size_out,
                              void* stream);
/* offs 为 per-buffer 字节偏移（长度 n，非 buffer 参数处为 0）；NULL 表示全 0。 */
ace_error_t vk_prepare_kernel_ex(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                                 void** args, size_t* sizes, int n,
                                 const uint32_t block[3],
                                 const vk_cached_kernel_t** k_out,
                                 uint8_t* push_data, size_t* push_size_out,
                                 void* stream, const size_t* offs);
/* Records bind + push constants + vkCmdDispatch. Caller owns begin/end. */
ace_error_t vk_record_dispatch(vk_device_internal_t* d, VkCommandBuffer cmd,
                               const vk_cached_kernel_t* k,
                               const size_t grid[3],
                               void** args, size_t* sizes, int n,
                               const uint8_t* push_data, size_t push_size);

/* ============================================================================
 * Internal utilities
 * ============================================================================ */

uint32_t vk_find_memory_type(vk_device_t* dev, uint32_t filter, VkMemoryPropertyFlags props);

/* 同步等待：短时间轮询 + 超时退回阻塞等待（见 vulkan_wait.c）。
 * 返回 1 表示 fence 已信号，0 表示等待失败。 */
int vk_wait_fence_fast(VkDevice device, VkFence fence);

#endif /* VULKAN_AVAILABLE */

#endif /* VULKAN_BACKEND_H */
