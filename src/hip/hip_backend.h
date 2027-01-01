/**
 * @file hip_backend.h
 * @brief HIP backend internal header
 */
#ifndef HIP_BACKEND_H
#define HIP_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "hip_dtype_table.h"

#ifdef HIP_AVAILABLE

#include <hip/hip_runtime.h>

/* ============================================================================
 * Internal structures
 * ============================================================================ */

#define KERNEL_CACHE_SIZE 256

typedef struct hip_kernel_s {
    int id;
    hipModule_t module;
    hipFunction_t func;
    char* name;
    size_t max_dyn_shared;       /* 已设置的最大动态共享内存属性 */
    int carveout;                /* 已设置的 shared carveout 百分比（0=未设置） */
    struct hip_kernel_s* next;
} hip_kernel_t;

typedef struct {
    hip_kernel_t* buckets[KERNEL_CACHE_SIZE];
} hip_kernel_cache_t;

typedef struct {
    int device_id;
    hipDeviceProp_t props;
    char name[256];
    char gcn_arch[256];
    size_t total_mem;
    int compute_units;
    int max_threads;
    hip_kernel_cache_t kernel_cache;
    hip_dtype_table_t dtype_table;
} hip_device_t;

typedef struct {
    void* ptr;
    size_t size;
    int owned;   /* 0 = wrapped external pointer, do not hipFree */
    int async_alloc; /* 1 = allocated via hipMallocAsync (free with hipFreeAsync) */
} hip_buffer_t;

/* ============================================================================
 * Type utilities (hip_type_utils.c)
 * ============================================================================ */

static inline const char* hip_get_type_name(const hip_device_t* dev, ace_dtype_t dtype) {
    return hip_dtype_info(&dev->dtype_table, dtype)->name;
}

char* hip_translate_code(const hip_device_t* dev, const char* name, const char* src, ace_dtype_t dtype,
                         ace_dtype_t dtype2, const ace_compile_config_t* config);

/* GCN/RDNA 架构名 -> 能力位掩码（OPT-T04，单一事实源；位定义见 ace.h）。
 * 保守可归入：仅 CDNA 矩阵系列（MI 系列）置 MMA_F16；全部 AMD GPU 具
 * 原生 FP16 算术。RDNA 的 WMMA/dp4a 覆盖不统一，暂不置位。 */
static inline uint64_t hip_arch_caps(const char* gcn_arch) {
    uint64_t caps = ACE_DEVICE_CAP_NATIVE_F16;
    if (!gcn_arch) return caps;
    if (strncmp(gcn_arch, "gfx", 3) != 0) return caps;
    const char* f = gcn_arch + 3;
    /* CDNA 矩阵系列：gfx908 / gfx90a / gfx93x / gfx94x / gfx95x */
    if (f[0] == '9' && f[1] == '0' && (f[2] == '8' || f[2] == 'a'))
        caps |= ACE_DEVICE_CAP_MMA_F16;
    else if (f[0] == '9' && f[1] >= '3' && f[1] <= '5')
        caps |= ACE_DEVICE_CAP_MMA_F16;
    return caps;
}

/* ============================================================================
 * Device management (hip_device.c)
 * ============================================================================ */

ace_error_t hip_init(ace_backend_info_t* info);
void hip_shutdown(ace_backend_info_t* info);
ace_error_t hip_device_count(int* count);
ace_error_t hip_device_get(int idx, void** dev);
void hip_device_release(void* dev);
ace_error_t hip_device_props(void* dev, void* props);
ace_error_t hip_device_memory_info(void* dev, size_t* free_bytes, size_t* total_bytes);

/* ============================================================================
 * Memory management (hip_memory.c)
 * ============================================================================ */

ace_error_t hip_mem_alloc(void* dev, size_t size, void** ptr);
void hip_mem_free(void* dev, void* ptr);
ace_error_t hip_mem_write(void* dev, void* dst, const void* src,
                          size_t dst_offset, size_t size);
ace_error_t hip_mem_read(void* dev, void* dst, const void* src,
                         size_t src_offset, size_t size);
ace_error_t hip_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size);
ace_error_t hip_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size);
ace_error_t hip_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                            const void* src, size_t src_offset, size_t src_pitch,
                            size_t width, size_t height);
ace_error_t hip_finish(void* dev);

/* ============================================================================
 * Kernel management (hip_kernel.c)
 * ============================================================================ */

ace_error_t hip_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n);
ace_error_t hip_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                    ace_launch_config_t* cfg, void** args,
                                    size_t* sizes, int n, void* stream);

/* ============================================================================
 * Runtime extensions (hip_runtime_ext.c)
 * ============================================================================ */

const ace_stream_ops_t* hip_get_stream_ops(void);
const ace_event_ops_t* hip_get_event_ops(void);
const ace_graph_ops_t* hip_get_graph_ops(void);
const ace_mem_ext_ops_t* hip_get_mem_ext_ops(void);
const ace_native_ops_t* hip_get_native_ops(void);
void hip_register_ext_ops(ace_backend_ops_t* ops);

#endif /* HIP_AVAILABLE */

#endif /* HIP_BACKEND_H */
