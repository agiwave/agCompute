/**
 * @file opencl_backend.h
 * @brief OpenCL backend internal header
 */
#ifndef OPENCL_BACKEND_H
#define OPENCL_BACKEND_H

#include "ace.h"
#include "../ace_backend_api.h"
#include "opencl_dtype_table.h"

#ifdef OPENCL_AVAILABLE

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 210
#endif
#include <CL/cl.h>
#include <CL/cl_ext.h>

#ifdef _WIN32
    #include <windows.h>
    typedef CRITICAL_SECTION ocl_mutex_t;
    #define OCL_MUTEX_INIT(m)    InitializeCriticalSection(&(m))
    #define OCL_MUTEX_LOCK(m)    EnterCriticalSection(&(m))
    #define OCL_MUTEX_UNLOCK(m)  LeaveCriticalSection(&(m))
    #define OCL_MUTEX_DESTROY(m) DeleteCriticalSection(&(m))
#else
    #include <pthread.h>
    typedef pthread_mutex_t ocl_mutex_t;
    #define OCL_MUTEX_INIT(m)    pthread_mutex_init(&(m), NULL)
    #define OCL_MUTEX_LOCK(m)    pthread_mutex_lock(&(m))
    #define OCL_MUTEX_UNLOCK(m)  pthread_mutex_unlock(&(m))
    #define OCL_MUTEX_DESTROY(m) pthread_mutex_destroy(&(m))
#endif

/* ============================================================================
 * Internal structures
 * ============================================================================ */

#define KERNEL_CACHE_SIZE 256
#define OCL_ARG_CACHE_MAX 32
#define OCL_ARG_VALUE_MAX 64

typedef struct ocl_kernel_s {
    int id;                /* 内核 ID */
    cl_kernel kernel;
    cl_program program;
    char* name;
    int arg_count;         /* 已设置参数个数（缓存有效范围） */
    size_t arg_sizes[OCL_ARG_CACHE_MAX];
    unsigned char arg_values[OCL_ARG_CACHE_MAX][OCL_ARG_VALUE_MAX];
    struct ocl_kernel_s* next;
} ocl_kernel_t;

typedef struct {
    ocl_kernel_t* buckets[KERNEL_CACHE_SIZE];
} ocl_kernel_cache_t;

typedef struct {
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    char name[256];
    char vendor[128];
    char arch[16];            /* 规范架构标识（sm_* / gfx* / "opencl" / "cpu"） */
    size_t total_mem;
    int compute_units;
    int max_threads;
    size_t max_shared_memory;
    size_t max_shared_memory_per_cu; /* 每 CU 共享内存（AMD 扩展可查询，否则同上） */
    int max_threads_per_cu;  /* 每 CU 可驻留线程上限；0=OpenCL 无此查询 */
    int compute_major;       /* 计算能力/架构主版本（NVIDIA 扩展可查询） */
    int compute_minor;
    int clock_rate_khz;      /* 计算单元最高时钟（kHz）；0=未知 */
    int subgroup_size;       /* 校准得到的子组宽度；无子组能力/自检失败时 1 */
    int subgroup_ok;         /* OPT-A09: 1=native subgroup 经自检可用（或显式强制） */
    ocl_mutex_t arg_mutex;   /* clSetKernelArg + 参数缓存保护（OpenCL 要求同一 kernel 串行设参） */
    ocl_kernel_cache_t kernel_cache;
    ocl_dtype_table_t dtype_table;  /* 设备级别的类型表 */
} ocl_device_t;

typedef struct {
    cl_mem mem;
    size_t size;
} ocl_buffer_t;

/* Managed-memory (SVM) wrapper: allocations created via the mem_ext
 * alloc_managed op are NOT cl_mem objects. ocl_mem_free detects them by the
 * is_svm sentinel before treating the object as an ocl_buffer_t. */
typedef struct ocl_svm_wrap_s {
    void* svm_ptr;      /* raw SVM pointer */
    size_t size;
    cl_context context; /* owning context (clSVMFree is context-scoped) */
    int is_svm;         /* == 1 sentinel */
} ocl_svm_wrap_t;

/* Global platform */
extern cl_platform_id g_opencl_platform;

/* ============================================================================
 * Type utilities (opencl_type_utils.c)
 * ============================================================================ */

/* 设备级别的类型信息访问 */
static inline const char* ocl_get_type_name(const ocl_device_t* dev, ace_dtype_t dtype) {
    return ocl_dtype_info(&dev->dtype_table, dtype)->name;
}

char* ocl_translate_code(const ocl_device_t* dev, const char* name, const char* src,
                         ace_dtype_t dtype, ace_dtype_t dtype2);

/* ============================================================================
 * Device management (opencl_device.c)
 * ============================================================================ */

ace_error_t ocl_init(ace_backend_info_t* info);
void ocl_shutdown(ace_backend_info_t* info);
ace_error_t ocl_device_count(int* count);
ace_error_t ocl_device_get(int idx, void** dev);
void ocl_device_release(void* dev);
ace_error_t ocl_device_props(void* dev, void* props);

/* 是否启用 native subgroup 内建（设备支持且 ACE_OCL_SUBGROUPS 显式开启）；
 * 与 k_wave_size() / ACE_DEVICE_WARP_SIZE 的取值保持一致。 */
int ocl_use_subgroups(const ocl_device_t* dev);
/* 有效 wave 宽度：fallback=1（无跨线程 shuffle），native=设备子组宽度 */
int ocl_effective_warp_size(const ocl_device_t* dev);

/* ============================================================================
 * Memory management (opencl_memory.c)
 * ============================================================================ */

ace_error_t ocl_mem_alloc(void* dev, size_t size, void** ptr);
void ocl_mem_free(void* dev, void* ptr);
ace_error_t ocl_mem_write(void* dev, void* dst, const void* src,
                          size_t dst_offset, size_t size);
ace_error_t ocl_mem_read(void* dev, void* dst, const void* src,
                         size_t src_offset, size_t size);
ace_error_t ocl_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size);
ace_error_t ocl_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size);
ace_error_t ocl_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                            const void* src, size_t src_offset, size_t src_pitch,
                            size_t width, size_t height);
ace_error_t ocl_finish(void* dev);

/* ============================================================================
 * Kernel management (opencl_kernel.c)
 * ============================================================================ */

ace_error_t ocl_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                               ace_launch_config_t* cfg, void** args, size_t* sizes, int n);

#endif /* OPENCL_AVAILABLE */

#endif /* OPENCL_BACKEND_H */
