/**
 * @file cpu_backend.c
 * @brief CPU 后端 - 静态内核直接执行
 *
 * CPU 后端不做动态编译。内核定义时通过 ACE_KERNEL 注册 CPU 静态函数，
 * 内核启动时按线程 ID 循环调用该函数。
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE  /* CPU_SET / sched_getaffinity（拓扑探测） */
#endif
#include "ace.h"
#include "../ace_backend_api.h"
#include "cpu_dispatch.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAX_INVOKE_ARGS_LOCAL 32

#ifdef _WIN32
    #include <windows.h>
#else
    #include <unistd.h>
    #include <time.h>
    #ifdef __linux__
        #include <sys/sysinfo.h>
        #include <sched.h>
    #endif
#endif

#ifdef ACE_CPU_USE_OPENMP
#include <omp.h>
#endif

/* ============================================================================
 * 内部结构
 * ============================================================================ */

typedef struct {
    ace_device_props_t props;
} cpu_device_t;

/* ============================================================================
 * 设备管理
 * ============================================================================ */

static size_t cpu_total_memory(void) {
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) return (size_t)ms.ullTotalPhys;
    return (size_t)1ULL << 30;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return (size_t)pages * (size_t)page_size;
    }
    return (size_t)1ULL << 30;
#endif
}

static int cpu_compute_units(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

/* 物理核心数（OPT-A09 拓扑探测的最小实现）：软件 SIMT 的块级屏障要求
 * team 内线程同时在场，超订阅的 SMT 兄弟线程会拉长屏障等待；CPU 设备
 * 报告的 compute_units 用于推导 team 与持久化 grid，应取物理核心而非
 * 逻辑处理器数。探测失败时回退到逻辑核数（保守不夸大）。 */
static int cpu_physical_cores(void) {
    int logical = cpu_compute_units();
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        unsigned long long keys[4096];
        int nkeys = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE && cpu < 4096; cpu++) {
            if (!CPU_ISSET(cpu, &set)) continue;
            char path[160];
            int pkg = 0, core = 0;
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
            FILE* f = fopen(path, "r");
            if (!f) { nkeys = 0; break; }
            if (fscanf(f, "%d", &pkg) != 1) pkg = 0;
            fclose(f);
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
            f = fopen(path, "r");
            if (!f) { nkeys = 0; break; }
            if (fscanf(f, "%d", &core) != 1) core = cpu;
            fclose(f);
            unsigned long long key = ((unsigned long long)(unsigned)pkg << 32) |
                                     (unsigned long long)(unsigned)core;
            int dup = 0;
            for (int i = 0; i < nkeys; i++) {
                if (keys[i] == key) { dup = 1; break; }
            }
            if (!dup && nkeys < 4096) keys[nkeys++] = key;
        }
        if (nkeys > 0) return nkeys;
    }
#endif
    return logical;
}

static void cpu_barrier_impl(void) {
#ifdef ACE_CPU_USE_OPENMP
    cpu_block_barrier_t* b = cpu_dispatch_barrier_ctx();
    if (b) {
        cpu_block_barrier_wait(b);
    } else if (omp_in_parallel()) {
        #pragma omp barrier
    }
#endif
}

static ace_error_t cpu_init(ace_backend_info_t* info) {
    (void)info;
    cpu_dispatch_register();
    ace_cpu_set_barrier(cpu_barrier_impl);
    printf("[CPU] Backend initialized (static kernel execution)\n");
    return ACE_OK;
}

static void cpu_shutdown(ace_backend_info_t* info) {
    (void)info;
    cpu_dispatch_unregister();
    ace_cpu_set_barrier(NULL);
}

static ace_error_t cpu_device_count(int* count) {
    if (!count) return ACE_ERROR_INVALID;
    *count = 1;
    return ACE_OK;
}

static ace_error_t cpu_device_get(int idx, void** dev) {
    if (!dev) return ACE_ERROR_INVALID;
    if (idx != 0) return ACE_ERROR_DEVICE;

    cpu_device_t* d = (cpu_device_t*)calloc(1, sizeof(*d));
    if (!d) return ACE_ERROR_MEM;

    strcpy(d->props.name, "CPU");
    strcpy(d->props.vendor, "Generic");
    strcpy(d->props.arch, "cpu");
    d->props.type = ACE_DEVICE_CPU;
    d->props.total_memory = cpu_total_memory();
    d->props.compute_units = cpu_physical_cores();
    d->props.max_threads = 256;
    d->props.max_shared_memory = 256u * 1024u;
    d->props.max_shared_memory_optin = d->props.max_shared_memory;
    d->props.max_shared_memory_per_cu = d->props.max_shared_memory;
    d->props.max_threads_per_cu = d->props.max_threads;
    d->props.warp_size = 1;
    d->props.integrated = 1;
    /* 能力位掩码（OPT-T04）：CPU 无 JIT 前奏，仅经 props 报告。
     * OPT-T09：ISA 探测统一经 ace_cpu_isa_caps() 单一事实源（含
     * ACE_FORCE_CPU_ISA 确定性覆盖），不再在此处独立探测。
     * AVX512-VNNI 提供 int8/bf16 点积加速路径 */
    if (ace_cpu_isa_caps() & ACE_CPU_ISA_VNNI)
        d->props.capabilities |= ACE_DEVICE_CAP_VNNI;

    *dev = d;
    return ACE_OK;
}

static void cpu_device_release(void* dev) {
    free(dev);
}

static ace_error_t cpu_device_props(void* dev, void* props) {
    if (!dev || !props) return ACE_ERROR_DEVICE;
    cpu_device_t* d = (cpu_device_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    *p = d->props;
    return ACE_OK;
}

static ace_error_t cpu_device_memory_info(void* dev, size_t* free_bytes, size_t* total_bytes) {
    (void)dev;
    size_t total = cpu_total_memory();
    size_t free_b = total;
#ifdef _WIN32
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) free_b = (size_t)ms.ullAvailPhys;
#elif defined(__linux__)
    struct sysinfo si;
    if (sysinfo(&si) == 0) free_b = (size_t)si.freeram * (size_t)si.mem_unit;
#endif
    if (free_bytes) *free_bytes = free_b;
    if (total_bytes) *total_bytes = total;
    return ACE_OK;
}

/* ============================================================================
 * 内存管理
 * ============================================================================ */

static ace_error_t cpu_mem_alloc(void* dev, size_t size, void** ptr) {
    (void)dev;
    if (!ptr) return ACE_ERROR_INVALID;
    *ptr = calloc(1, size ? size : 1);
    return *ptr ? ACE_OK : ACE_ERROR_MEM;
}

static void cpu_mem_free(void* dev, void* ptr) {
    (void)dev;
    free(ptr);
}

static ace_error_t cpu_mem_write(void* dev, void* dst, const void* src,
                                 size_t dst_offset, size_t size) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memcpy((unsigned char*)dst + dst_offset, src, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_read(void* dev, void* dst, const void* src,
                                size_t src_offset, size_t size) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memcpy(dst, (const unsigned char*)src + src_offset, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_copy(void* dev, void* dst, const void* src,
                                size_t dst_offset, size_t src_offset, size_t size) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memcpy((unsigned char*)dst + dst_offset, (const unsigned char*)src + src_offset, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    (void)dev;
    if (!dst) return ACE_ERROR_INVALID;
    memset((unsigned char*)dst + offset, value, size);
    return ACE_OK;
}

static ace_error_t cpu_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                                   const void* src, size_t src_offset, size_t src_pitch,
                                   size_t width, size_t height) {
    (void)dev;
    if (!dst || !src) return ACE_ERROR_INVALID;
    for (size_t r = 0; r < height; r++) {
        memcpy((unsigned char*)dst + dst_offset + r * dst_pitch,
               (const unsigned char*)src + src_offset + r * src_pitch, width);
    }
    return ACE_OK;
}

static ace_error_t cpu_finish(void* dev) {
    (void)dev;
    /* CPU 执行是同步的 */
    return ACE_OK;
}

/* ============================================================================
 * 内核执行
 * ============================================================================ */

static ace_error_t cpu_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                                      ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    if (!dev || !kernel_def || !cfg) return ACE_ERROR_INVALID;

    if (!kernel_def->cpu_launch) {
        fprintf(stderr, "[CPU] Kernel '%s' has no CPU entry (define it with C++ ACE_KERNEL)\n",
                kernel_def->name ? kernel_def->name : "(unknown)");
        return ACE_ERROR_LAUNCH;
    }

    /* 按内核 ID 缓存 BARRIER/ACE_SHARED 检测结果，避免每次启动做字符串扫描 */
    static unsigned char cached_block_flag[1024];
    int kid = kernel_def->id;
    int needs_block;
    if (kid > 0 && kid < 1024 && cached_block_flag[kid]) {
        needs_block = (cached_block_flag[kid] == 1) ? 1 : 0;
    } else {
        needs_block = (kernel_def->src &&
                       ((strstr(kernel_def->src, "BARRIER(") != NULL) ||
                        (strstr(kernel_def->src, "ACE_SHARED(") != NULL))) ? 1 : 0;
        if (kid > 0 && kid < 1024) {
            cached_block_flag[kid] = needs_block ? 1 : 2;
        }
    }
    cpu_dispatch_set_blocked(needs_block);
    ace_error_t err = kernel_def->cpu_launch((ace_dtype_t)kernel_def->dtype, cfg, args, sizes, n);
    cpu_dispatch_set_blocked(0);
    return err;
}

/* 带字节偏移的内核执行：CPU 后端的 args[i]（buffer 参数）是数据指针
 * （cpu_mem_alloc 直接 calloc 返回数据区），对 ptr 做字节算术即视图语义，
 * 无需像 GPU 后端那样走 descriptor offset。 */
static ace_error_t cpu_kernel_launch_ex(void* dev, ace_kernel_def_t* kernel_def,
                                         ace_launch_config_t* cfg, void** args, size_t* sizes,
                                         int n, const size_t* offs) {
    if (!dev || !kernel_def || !cfg || !offs) return ACE_ERROR_INVALID;
    /* 偏移非 0 的参数：把 args[i] 前移 offs[i]（仅 buffer 参数，标量忽略偏移） */
    void* off_args[MAX_INVOKE_ARGS_LOCAL];
    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0 && offs[i]) {
            off_args[i] = (void*)((char*)args[i] + offs[i]);
        } else {
            off_args[i] = args[i];
        }
    }
    return cpu_kernel_launch(dev, kernel_def, cfg, off_args, sizes, n);
}

/* ============================================================================
 * 流与扩展内存操作（CPU 后端同步执行，用不透明句柄表示流以满足通用流契约）
 * ============================================================================ */

static ace_error_t cpu_stream_create(void* dev, void** stream) {
    (void)dev;
    if (!stream) return ACE_ERROR_INVALID;
    *stream = (void*)(uintptr_t)1;
    return ACE_OK;
}

static void cpu_stream_destroy(void* stream) { (void)stream; }
static ace_error_t cpu_stream_sync(void* stream) { (void)stream; return ACE_OK; }
static ace_error_t cpu_stream_query(void* stream) { (void)stream; return ACE_OK; }
static ace_error_t cpu_stream_is_capturing(void* stream, int* capturing) {
    (void)stream;
    if (capturing) *capturing = 0;
    return ACE_OK;
}
static ace_error_t cpu_stream_wait_event(void* stream, void* event, unsigned int flags) {
    (void)stream; (void)event; (void)flags; return ACE_OK;
}
static ace_error_t cpu_stream_launch_host_func(void* stream, void (*fn)(void*), void* user_data) {
    (void)stream;
    if (fn) fn(user_data);
    return ACE_OK;
}
static ace_error_t cpu_stream_wait_value32(void* stream, const void* addr,
                                            uint32_t value, unsigned int flags) {
    (void)stream; (void)flags;
    if (!addr) return ACE_ERROR_INVALID;
    /* CPU 后端内核同步执行，addr 为主机可见地址；按原子语义等待目标值，
     * 与 CUDA cuStreamWaitValue32 的 GEQ 语义一致。 */
    const volatile uint32_t* p = (const volatile uint32_t*)addr;
    for (;;) {
#if defined(__GNUC__) || defined(__clang__)
        uint32_t cur = __atomic_load_n((const uint32_t*)p, __ATOMIC_ACQUIRE);
#else
        uint32_t cur = *p;
#endif
        if (cur >= value) return ACE_OK;
#ifdef _WIN32
        SwitchToThread();
#else
        usleep(1);
#endif
    }
}

static ace_error_t cpu_stream_create_with_priority(void* dev, int priority, void** stream) {
    (void)priority;
    return cpu_stream_create(dev, stream);
}

static const ace_stream_ops_t cpu_stream_ops = {
    .create = cpu_stream_create,
    .destroy = cpu_stream_destroy,
    .sync = cpu_stream_sync,
    .wait_event = cpu_stream_wait_event,
    .query = cpu_stream_query,
    .is_capturing = cpu_stream_is_capturing,
    .launch_host_func = cpu_stream_launch_host_func,
    .create_with_priority = cpu_stream_create_with_priority,
    .wait_value32 = cpu_stream_wait_value32,
};

/* ============================================================================
 * Event（CPU 同步执行模型：事件记录即完成）
 * ============================================================================ */

typedef struct {
    int recorded;
} cpu_event_t;

static ace_error_t cpu_event_create(void* dev, int flags, void** event) {
    (void)dev; (void)flags;
    if (!event) return ACE_ERROR_INVALID;
    cpu_event_t* e = (cpu_event_t*)calloc(1, sizeof(*e));
    if (!e) return ACE_ERROR_MEM;
    *event = e;
    return ACE_OK;
}

static void cpu_event_destroy(void* event) {
    free(event);
}

static ace_error_t cpu_event_record(void* stream, void* event) {
    (void)stream;
    if (!event) return ACE_ERROR_INVALID;
    cpu_event_t* e = (cpu_event_t*)event;
    e->recorded = 1;
    return ACE_OK;
}

static ace_error_t cpu_event_sync(void* event) {
    if (!event) return ACE_ERROR_INVALID;
    return ACE_OK; /* CPU 工作同步完成 */
}

static ace_error_t cpu_event_query(void* event) {
    if (!event) return ACE_ERROR_INVALID;
    cpu_event_t* e = (cpu_event_t*)event;
    return e->recorded ? ACE_OK : ACE_ERROR_NOT_READY;
}

static const ace_event_ops_t cpu_event_ops = {
    .create = cpu_event_create,
    .destroy = cpu_event_destroy,
    .record = cpu_event_record,
    .sync = cpu_event_sync,
    .query = cpu_event_query,
};

/* ============================================================================
 * Memory extension ops
 * ============================================================================ */

/* 异步入口无偏移参数：核心层对视图（offset!=0）统一返回 NOT_SUPPORTED，
 * 不会带偏移进入这里，恒以 0 偏移转发。 */
static ace_error_t cpu_mem_write_async(void* dev, void* dst, const void* src,
                                       size_t size, void* stream) {
    (void)stream;
    return cpu_mem_write(dev, dst, src, 0, size);
}
static ace_error_t cpu_mem_read_async(void* dev, void* dst, const void* src,
                                      size_t size, void* stream) {
    (void)stream;
    return cpu_mem_read(dev, dst, src, 0, size);
}
static ace_error_t cpu_mem_copy_async(void* dev, void* dst, const void* src,
                                      size_t dst_offset, size_t src_offset,
                                      size_t size, void* stream) {
    (void)stream;
    return cpu_mem_copy(dev, dst, src, dst_offset, src_offset, size);
}
static ace_error_t cpu_mem_alloc_async(void* dev, size_t size, void** ptr, void* stream) {
    (void)stream;
    return cpu_mem_alloc(dev, size, ptr);
}
static void cpu_mem_free_async(void* dev, void* ptr, void* stream) {
    (void)stream;
    cpu_mem_free(dev, ptr);
}
static ace_error_t cpu_mem_memset_async(void* dev, void* dst, size_t offset, int value,
                                        size_t size, void* stream) {
    (void)stream;
    return cpu_mem_memset(dev, dst, offset, value, size);
}
static ace_error_t cpu_mem_copy_2d_async(void* dev, void* dst, size_t dst_offset,
                                         size_t dst_pitch, const void* src, size_t src_offset,
                                         size_t src_pitch, size_t width, size_t height,
                                         void* stream) {
    (void)stream;
    return cpu_mem_copy_2d(dev, dst, dst_offset, dst_pitch, src, src_offset, src_pitch,
                           width, height);
}
static ace_error_t cpu_mem_copy_peer_async(void* dst_dev, void* dst, size_t dst_offset,
                                           void* src_dev, const void* src, size_t src_offset,
                                           size_t size, void* stream) {
    (void)dst_dev; (void)src_dev; (void)stream;
    if (!dst || !src) return ACE_ERROR_INVALID;
    memmove((unsigned char*)dst + dst_offset, (const unsigned char*)src + src_offset, size);
    return ACE_OK;
}
static ace_error_t cpu_host_alloc(void* dev, size_t size, unsigned int flags,
                                  void** host_ptr, void** dev_ptr) {
    (void)dev;
    if (!host_ptr) return ACE_ERROR_INVALID;
    *host_ptr = calloc(1, size ? size : 1);
    if (!*host_ptr) return ACE_ERROR_MEM;
    if (dev_ptr) *dev_ptr = (flags & ACE_HOST_ALLOC_MAPPED) ? *host_ptr : NULL;
    return ACE_OK;
}
static void cpu_host_free(void* dev, void* host_ptr) {
    (void)dev;
    free(host_ptr);
}
static ace_error_t cpu_host_register(void* dev, void* host_ptr, size_t size,
                                     unsigned int flags, void** dev_ptr) {
    (void)dev; (void)size;
    if (!host_ptr) return ACE_ERROR_INVALID;
    if (dev_ptr) *dev_ptr = (flags & ACE_HOST_ALLOC_MAPPED) ? host_ptr : NULL;
    return ACE_OK;
}
static ace_error_t cpu_host_unregister(void* dev, void* host_ptr) {
    (void)dev; (void)host_ptr;
    return ACE_OK;
}
static ace_error_t cpu_buffer_native_ptr(void* buf_ptr, void** native) {
    if (!native) return ACE_ERROR_INVALID;
    *native = buf_ptr;
    return ACE_OK;
}
static ace_error_t cpu_wrap_native(void* dev, void* native_ptr, size_t size, void** buf_out) {
    (void)dev; (void)size;
    if (!buf_out || !native_ptr) return ACE_ERROR_INVALID;
    *buf_out = native_ptr;
    return ACE_OK;
}

static const ace_mem_ext_ops_t cpu_mem_ext_ops = {
    .write_async = cpu_mem_write_async,
    .read_async = cpu_mem_read_async,
    .copy_async = cpu_mem_copy_async,
    .alloc_async = cpu_mem_alloc_async,
    .free_async = cpu_mem_free_async,
    .host_alloc = cpu_host_alloc,
    .host_free = cpu_host_free,
    .buffer_native_ptr = cpu_buffer_native_ptr,
    .wrap_native = cpu_wrap_native,
    .memset_async = cpu_mem_memset_async,
    .copy_2d_async = cpu_mem_copy_2d_async,
    .copy_peer_async = cpu_mem_copy_peer_async,
    .host_register = cpu_host_register,
    .host_unregister = cpu_host_unregister,
};

/* ============================================================================
 * 后端注册
 * ============================================================================ */

static ace_backend_ops_t cpu_ops = {
    .init = cpu_init,
    .shutdown = cpu_shutdown,
    .device_count = cpu_device_count,
    .device_get = cpu_device_get,
    .device_release = cpu_device_release,
    .device_props = cpu_device_props,
    .device_memory_info = cpu_device_memory_info,
    .mem_alloc = cpu_mem_alloc,
    .mem_free = cpu_mem_free,
    .mem_write = cpu_mem_write,
    .mem_read = cpu_mem_read,
    .mem_copy = cpu_mem_copy,
    .mem_memset = cpu_mem_memset,
    .mem_copy_2d = cpu_mem_copy_2d,
    .finish = cpu_finish,
    .kernel_launch = cpu_kernel_launch,
    .kernel_launch_ex = cpu_kernel_launch_ex,
    .streams = &cpu_stream_ops,
    .events = &cpu_event_ops,
    .mem_ext = &cpu_mem_ext_ops,
    .runtime_caps = ACE_RUNTIME_CAP_NATIVE_HANDLE |
                    ACE_RUNTIME_CAP_PINNED_HOST |
                    ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT,
};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CPU, "CPU", &cpu_ops)
