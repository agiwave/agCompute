/**
 * @file engine_internal.h
 * @brief AgCompute engine internal header
 */
#ifndef ENGINE_INTERNAL_H
#define ENGINE_INTERNAL_H

#include "ace.h"
#include "ace_runtime.h"
#include "ace_backend_api.h"

#ifdef _WIN32
    #include <windows.h>
    #define DYNLIB         HMODULE
    #define LOAD_LIB(n)    LoadLibraryA(n)
    #define GET_SYM(h, n)  ((void*)GetProcAddress(h, n))
    #define CLOSE_LIB(h)   FreeLibrary(h)
    /* Windows 互斥锁 */
    typedef CRITICAL_SECTION ace_mutex_t;
    #define ACE_MUTEX_INIT(m)    InitializeCriticalSection(&(m))
    #define ACE_MUTEX_LOCK(m)    EnterCriticalSection(&(m))
    #define ACE_MUTEX_UNLOCK(m)  LeaveCriticalSection(&(m))
    #define ACE_MUTEX_DESTROY(m) DeleteCriticalSection(&(m))
#else
    #include <dlfcn.h>
    #include <unistd.h>
    #include <pthread.h>
    #define DYNLIB         void*
    #define LOAD_LIB(n)    dlopen(n, RTLD_NOW)
    #define GET_SYM(h, n)  dlsym(h, n)
    #define CLOSE_LIB(h)   dlclose(h)
    /* POSIX 互斥锁 */
    typedef pthread_mutex_t ace_mutex_t;
    #define ACE_MUTEX_INIT(m)    pthread_mutex_init(&(m), NULL)
    #define ACE_MUTEX_LOCK(m)    pthread_mutex_lock(&(m))
    #define ACE_MUTEX_UNLOCK(m)  pthread_mutex_unlock(&(m))
    #define ACE_MUTEX_DESTROY(m) pthread_mutex_destroy(&(m))
#endif

/* ============================================================================
 * Internal structures
 * ============================================================================ */

typedef struct backend_entry_s backend_entry_t;

struct ace_device_ {
    backend_entry_t* backend;
    void* handle;
    unsigned long long instance_id; /* 进程内唯一设备实例号：防止设备释放后句柄
                                     * 地址被复用导致按指针缓存的守卫哈希串设备 */
    /* 静态硬件属性缓存（ace_device_props 每次重复调用后端十几次驱动属性查询，
     * 单次可达数百微秒；total_memory/max_threads 等均为不变量，动态可用显存走
     * ace_device_memory_info 不经过此处） */
    int props_cached;
    ace_device_props_t props_cache;
    /* OPT-A09 内部设备自校准状态：首次需要时执行一次有效并行度微探针，
     * 结果可跨进程持久化；状态经原子操作在多个宿主线程间协调。 */
    int calib_state;              /* 0=未尝试, 1=探测中, 2=已完成 */
    int calib_available;          /* 1 = 存在有效校准结果 */
    int calib_from_persisted;     /* 1 = 结果来自持久化缓存 */
    size_t calib_effective_threads;
    size_t calib_sustained_bw_mbps;
    size_t calib_preferred_block;
    int calib_preferred_vector_width;
};

struct ace_buffer_ {
    ace_device_t dev;
    void* ptr;
    size_t size;
    /* ace_buffer_offset 视图在底层 buffer 数据区内的起始字节偏移。普通 buffer 恒为 0。
     * kernel launch 时核心层把它作为 per-arg 偏移传给后端的 kernel_launch_ex
     * （Vulkan 等后端用 descriptor offset 实现；CPU 等数据指针后端用 ptr 算术）。 */
    size_t offset;
    int owned;   /* 1 = 由 ace_buffer_alloc 分配，free 时需调用后端 mem_free；
                    0 = 包装的外部原生指针（ace_buffer_wrap_native），只释放包装对象 */
    int pool_eligible; /* 1 = 常规 ace_buffer_alloc 分配的缓冲，free 时可入内部复用池（OPT-M09） */
};

struct backend_entry_s {
    ace_backend_info_t* info;
    ace_backend_ops_t ops;
    DYNLIB handle;
    int inited;
};

/* 核心层流包装（定义在此供核心内各模块共享，不进入公共头文件） */
struct ace_stream_ {
    ace_device_t dev;
    void* handle;   /* backend-native stream */
    int owned;      /* 0 = wrapped native stream, do not destroy */
};

/* Kernel template */
typedef struct {
    char* name;
    char* src;
    ace_cpu_launch_fn_t cpu_launch;
    ace_compile_config_t config;  /* JIT 编译配置（默认全 0） */
    int has_config;               /* 是否显式设置过配置 */
    int needs_block;              /* 块级屏障/共享内存需求缓存：-1=未探测，0/1=结果 */
    int tunable_mask;             /* 源码引用的编译期调优宏位掩码：-1=未探测 */
    int shared_block_cap;         /* ACE_SHARED 字面量元素数下界：-1=未探测，0=未知 */
    int grid_stride;              /* 源码引用 NBLOCKS/GRID_X（网格步进内核）：-1=未探测 */
    unsigned long long serial;    /* 注册序号（ace_cleanup 后重用槽位时不复用哈希缓存） */
} kernel_template_t;

/* 预编译内核模板（直通路径；src 为 NULL） */
typedef struct {
    char* name;
    void* module;        /* 后端原生模块句柄 */
    void* func;          /* 后端原生内核函数句柄 */
    ace_device_t dev;    /* 模块所属设备 */
} native_kernel_t;

#define MAX_NATIVE_KERNELS 256

extern native_kernel_t g_native_kernels[MAX_NATIVE_KERNELS];
extern int g_native_kernel_count;

#define MAX_TEMPLATES 4096
#define MAX_BACKENDS 16

/* Global engine state */
typedef struct {
    backend_entry_t list[MAX_BACKENDS];
    int count;
    int inited;
    int auto_init_attempted;
    ace_mutex_t mutex;
    int mutex_initialized;
} engine_state_t;

extern engine_state_t g_engine;

extern kernel_template_t g_templates[MAX_TEMPLATES];
extern int g_template_count;

/* 内核剖析上下文（默认关闭时仅一次回调指针判空） */
typedef struct {
    int active;
    double t0;
    const char* name;
    char name_buf[64];
    ace_device_t dev;
    ace_dtype_t dtype;
    size_t grid[3];
    size_t block[3];
    unsigned long long seq;
} ace_profile_ctx_t;

double ace_host_now_us(void);
void ace_profile_begin(ace_device_t dev, ace_kernel_t kernel, const char* name_override,
                       ace_dtype_t dtype, const ace_launch_config_t* cfg,
                       ace_stream_t stream, ace_profile_ctx_t* ctx);
void ace_profile_end(ace_profile_ctx_t* ctx, ace_error_t status);

/* 2D 区间边界校验（防溢出）：[offset, offset + (height-1)*pitch + width) 落在 size 内。
 * height/width 为 0 时只要求 offset 不越界。 */
static inline int ace_2d_bounds_ok(size_t buf_size, size_t offset, size_t pitch,
                                   size_t width, size_t height) {
    if (height == 0 || width == 0) return offset <= buf_size;
    if (pitch < width) return 0;
    if (offset > buf_size || width > buf_size - offset) return 0;
    if (height == 1) return 1;
    if (pitch > (SIZE_MAX - offset - width) / (height - 1)) return 0;
    return offset + (height - 1) * pitch + width <= buf_size;
}

/* ============================================================================
 * CPU ISA 运行时分派（OPT-T09，engine_cpu_isa.c）
 * ============================================================================ */

/* 按 ISA 能力选择的原语实现函数表；语义与可移植基线逐位一致，
 * 仅实现路径不同。ace_cpu_isa_fns() 首次调用时初始化，之后只读。 */
typedef struct {
    int (*dot4_i8)(int, int, int);
} ace_cpu_isa_fns_t;

const ace_cpu_isa_fns_t* ace_cpu_isa_fns(void);

/* ============================================================================
 * Backend loading (engine_backend.c)
 * ============================================================================ */

void engine_ensure_mutex(void);
void engine_lock(void);
void engine_unlock(void);

/* 经主机暂存拷贝任意区间（支持偏移；跨设备/无 P2P 时的通用回退）。
 * 定义在 engine_runtime.c，供 engine_memory.c 的跨设备 2D 拷贝复用。 */
ace_error_t ace_copy_range_staged(ace_buffer_t dst, size_t dst_offset,
                                  ace_buffer_t src, size_t src_offset,
                                  size_t size);
/* 主机暂存缓冲复用（线程局部，避免每次跨设备拷贝 malloc/free） */
unsigned char* ace_host_staging(size_t bytes);
void ace_host_staging_release(void);
void engine_load_backend(const char* path);
void engine_scan_dir(const char* dir);
void engine_auto_init(void);
backend_entry_t* engine_find_backend(ace_device_type_t type);

/* ============================================================================
 * Device management (engine_device.c)
 * ============================================================================ */

/* 内部设备画像（A09/O12）：把通用设备属性、架构分层、能力位与拓扑归一化
 * 为启动/编译策略可直接使用的量，仅存在于核心层，不进入公共 API 或内核源码。
 * 所有字段要么来自真实探测值，要么由通用属性推导；未知量保持 0 并由调用方
 * 保守处理，不臆造硬件事实。 */
typedef struct ace_device_profile_s {
    int valid;
    ace_device_props_t props;
    unsigned int arch_tier;      /* ace_arch_tier_for 结果（ACE_ARCH_TIER_*） */
    unsigned int capabilities;   /* ACE_DEVICE_CAP_* 位掩码 */
    size_t wave;                 /* 有效 wave/subgroup 宽度（1 = 无跨线程 shuffle） */
    int has_wave;                /* wave > 1 */
    size_t thread_limit;         /* 安全单块线程上限（max_threads 与 tpc 的较小正值） */
    size_t threads_per_cu;       /* 每 CU 可驻留线程；0 = 未知 */
    size_t resident_waves;       /* tpc / wave；未知为 0 */
    size_t shared_per_block;     /* 每工作组共享内存默认上限（字节） */
    size_t shared_per_cu;        /* 每 CU 共享内存总量（字节） */
    size_t shared_budget;        /* 按共享内存策略可用预算（字节） */
    int is_cpu;                  /* 1 = CPU 软件 SIMT 后端 */
} ace_device_profile_t;

/* 设备无关的默认 1D 启动几何策略（OPT-O02/B16）：
 * 由核心层依据通用设备元信息与内核的块级屏障需求自动推导 block，
 * 调用者与内核源码均不感知设备差异；显式 ace_launch_config_t 始终优先。 */
#ifdef __cplusplus
extern "C" {
#endif
ACE_API int ace_kernel_needs_block(ace_kernel_t kernel);
ACE_API ace_launch_config_t ace_device_auto_launch_1d(ace_device_t dev, ace_kernel_t kernel, size_t n);
ACE_API int ace_device_profile_get(ace_device_t dev, ace_device_profile_t* out);
#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Memory management (engine_memory.c)
 * ============================================================================ */

/* 内部缓冲复用池（OPT-M09）：按设备与尺寸缓存常规分配的原生缓冲，
 * 释放设备或引擎清理时统一归还后端，调用方无需感知。 */
void ace_buffer_pool_flush(ace_device_t dev);
void ace_buffer_pool_flush_all(void);

/* ============================================================================
 * Kernel management (engine_kernel.c)
 * ============================================================================ */

kernel_template_t* engine_get_template(ace_kernel_t kernel);

/* 解析自动几何（block[0]==0 哨兵）并可选执行 O12 调优；内部供 launch 与
 * ace_kernel_launch_pick 的受控实测共用，保证两条路径几何口径一致。 */
#ifdef __cplusplus
extern "C" {
#endif
ACE_API ace_error_t engine_kernel_resolve_config(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    const ace_launch_config_t* requested, void** args, const size_t* sizes, int nargs,
    int allow_autotune, ace_launch_config_t* out_cfg,
    const ace_compile_config_t** out_compile_cfg);
#ifdef __cplusplus
}
#endif

#endif /* ENGINE_INTERNAL_H */
