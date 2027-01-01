/**
 * @file ace_backend_api.h
 * @brief 后端插件API - 后端开发需要
 * 
 * 用户不需要包含此文件，只需包含 ace.h
 */
#ifndef ACE_BACKEND_API_H
#define ACE_BACKEND_API_H

#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include "ace.h"
#include "ace_runtime.h"
#include "ace_compile_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * OPT-C11: 跨进程持久化编译产物缓存（内部机制，非公共 API）
 *
 * 各后端用 (namespace, 内容哈希 key) 读写 JIT 产物（PTX / code object /
 * 程序二进制 / SPIR-V）。核心层负责目录解析、完整性校验与 LRU 淘汰；
 * 后端只用下面三个哈希更新 + get/put，调用方无感知、无调优开关。
 * ============================================================================ */
typedef struct {
    unsigned long long h1;
    unsigned long long h2;
} ace_cache_hash_t;

ACE_API void ace_cache_hash_init(ace_cache_hash_t* h);
ACE_API void ace_cache_hash_update(ace_cache_hash_t* h, const void* data, size_t len);
ACE_API void ace_cache_hash_update_str(ace_cache_hash_t* h, const char* s);
ACE_API void ace_cache_hash_update_u64(ace_cache_hash_t* h, unsigned long long v);
ACE_API void ace_cache_hash_bytes(const ace_cache_hash_t* h, unsigned char out[16]);
/* 返回 1 命中（*out_data 由 malloc 分配，调用方 free），0 未命中/禁用 */
ACE_API int ace_cache_get(const char* ns, const ace_cache_hash_t* key,
                          void** out_data, size_t* out_size);
/* 返回 1 写入成功，0 跳过/失败（不影响编译结果） */
ACE_API int ace_cache_put(const char* ns, const ace_cache_hash_t* key,
                          const void* data, size_t size);

/* ============================================================================
 * 内核源码函数切分（支持单份源码内多个函数：辅助函数 + 入口函数）
 *
 * ACE_KERNEL 的源码可以写成：
 *     float helper(float x) { ... }
 *     void my_kernel(int n, T* a) { ... }
 * 入口函数名必须等于内核名（或取最后一个函数）；其余函数在 GPU 上编译为
 * __device__ inline（CUDA/HIP）或 inline（OpenCL），在 CPU 上作为内核结构体
 * 的成员函数。这样复杂内核可以拆分可复用子程序，且一份源码五端一致。
 *
 * 源码/设备函数库还可以包含顶层类型声明（struct / union / enum 定义，如
 *     typedef struct { int n; float* p; } my_args_t;
 * ）：这类块被识别为“声明”（name 为空串），GPU 后端原样注入、不加函数
 * 限定符；CPU 侧在 ACE_DEVICE_LIB 的匿名命名空间中同样合法。内核因此可以
 * 按值接收结构体参数（宿主按 sizeof(struct) 传值，与原生内核 ABI 一致）。
 * ============================================================================ */
typedef struct {
    const char* start;   /* 函数定义起点（返回类型处） */
    const char* end;     /* 函数结尾 '}' 之后 */
    char name[64];       /* 函数名 */
} ace_src_func_t;

static inline int ace_split_functions(const char* src, ace_src_func_t* out, int max_funcs) {
    if (!src || !out || max_funcs <= 0) return 0;
    int count = 0;
    const char* seg_start = src;
    const char* p = src;
    while (*p && count < max_funcs) {
        if (*p == '{') {
            int depth = 0;
            const char* q = p;
            while (*q) {
                if (*q == '{') depth++;
                else if (*q == '}') { depth--; if (depth == 0) { q++; break; } }
                q++;
            }
            /* 在 seg_start..p 内定位函数名：'(' 前紧邻的标识符 */
            const char* rp = p;
            while (rp > seg_start && rp[-1] != ')') rp--;
            if (rp > seg_start) {
                int pdepth = 0;
                const char* lp = rp - 1;
                while (lp > seg_start) {
                    if (*lp == ')') pdepth++;
                    else if (*lp == '(') { pdepth--; if (pdepth == 0) break; }
                    lp--;
                }
                const char* ne = lp;
                while (ne > seg_start && (ne[-1] == ' ' || ne[-1] == '\t' || ne[-1] == '\n' || ne[-1] == '\r')) ne--;
                const char* ns = ne;
                while (ns > seg_start && (isalnum((unsigned char)ns[-1]) || ns[-1] == '_')) ns--;
                if (ns < ne) {
                    ace_src_func_t* f = &out[count++];
                    f->start = seg_start;
                    f->end = q;
                    size_t nlen = (size_t)(ne - ns);
                    if (nlen >= sizeof(f->name)) nlen = sizeof(f->name) - 1;
                    memcpy(f->name, ns, nlen);
                    f->name[nlen] = '\0';
                    seg_start = q;
                    p = q;
                    continue;
                }
            }
            /* 顶层类型声明（struct/union/enum 定义等）：整块（含结尾 ';'）原样保留，
             * name 为空串，代码生成阶段不加函数限定符。 */
            {
                /* 结构体定义后可能还有 typedef 名，一直消费到顶层 ';' */
                const char* de = q;
                const char* t = de;
                while (*t && *t != ';' && *t != '{' && *t != '}') t++;
                if (*t == ';') de = t + 1;
                ace_src_func_t* f = &out[count++];
                f->start = seg_start;
                f->end = de;
                f->name[0] = '\0';
                seg_start = de;
                p = de;
                continue;
            }
        }
        p++;
    }
    return count;
}

/* 找到入口函数（按名字匹配；找不到时取最后一个函数）。
 * 返回函数个数；entry 为入口索引（-1 表示未找到任何函数）。 */
static inline int ace_find_entry_func(const ace_src_func_t* funcs, int n, const char* kernel_name,
                                      int* entry) {
    int idx = -1;
    for (int i = 0; i < n; i++) {
        if (kernel_name && strcmp(funcs[i].name, kernel_name) == 0) { idx = i; break; }
    }
    if (idx < 0) {
        /* 取最后一个函数（跳过无名的类型声明块） */
        for (int i = n - 1; i >= 0; i--) {
            if (funcs[i].name[0]) { idx = i; break; }
        }
    }
    if (entry) *entry = idx;
    return n;
}

/* ============================================================================
 * 设备无关架构守卫（OPT-C04）：规范架构 -> 中立分层映射 + JIT 前奏生成
 *
 * ace_arch_tier_for 是框架内部的映射策略单一事实源：各 GPU 后端在 JIT 期
 * 以目标设备的规范架构标识（ace_device_props_t.arch）与计算能力调用它，
 * 得到 ace.h 中的 ACE_ARCH_TIER_* 分层，再通过 ace_arch_guards_prelude
 * 注入守卫宏。内核源码只见分层，不见厂商架构名——设备差异由框架吸收。
 *
 * 映射策略（保守可归入：宁可低判让内核走可移植路径，不可高判）：
 *   sm_<MM>       MM >= 90 -> ADVANCED（Hopper+ 张量核心世代）
 *                 MM >= 75 -> MODERN（Turing 及以后）
 *                 其余     -> BASE
 *   gfx<family>   CDNA 矩阵系列（gfx908/gfx90a/gfx93x/gfx94x/gfx95x）
 *                 与 RDNA4+（gfx12xx）-> ADVANCED；其余 GPU 架构 -> MODERN
 *   cpu           -> BASE
 *   其他 GPU 标识（opencl / vulkan_* 等无法探测架构的通用标识）-> MODERN
 *   无标识但有计算能力 -> 按 sm_ 规则处理；仍未知 -> UNKNOWN
 * ============================================================================ */
static inline int ace_arch_tier_for(const char* arch, int compute_major, int compute_minor) {
    (void)compute_minor;
    if (arch && arch[0] != '\0') {
        if (strncmp(arch, "sm_", 3) == 0) {
            int cc = 0;
            const char* p = arch + 3;
            while (*p >= '0' && *p <= '9') cc = cc * 10 + (*p++ - '0');
            if (cc <= 0) cc = compute_major > 0 ? compute_major * 10 + compute_minor : 0;
            if (cc >= 90) return ACE_ARCH_TIER_ADVANCED;
            if (cc >= 75) return ACE_ARCH_TIER_MODERN;
            if (cc > 0)  return ACE_ARCH_TIER_BASE;
            return ACE_ARCH_TIER_UNKNOWN;
        }
        if (strncmp(arch, "gfx", 3) == 0) {
            const char* f = arch + 3;
            /* CDNA 矩阵系列：gfx908 / gfx90a / gfx93x / gfx94x / gfx95x */
            if (f[0] == '9' && f[1] == '0' && (f[2] == '8' || f[2] == 'a'))
                return ACE_ARCH_TIER_ADVANCED;
            if (f[0] == '9' && f[1] >= '3' && f[1] <= '5')
                return ACE_ARCH_TIER_ADVANCED;
            /* RDNA4+：gfx12xx */
            if (f[0] == '1' && f[1] == '2')
                return ACE_ARCH_TIER_ADVANCED;
            return ACE_ARCH_TIER_MODERN;
        }
        if (strcmp(arch, "cpu") == 0) return ACE_ARCH_TIER_BASE;
        /* opencl / vulkan_* 等通用 GPU 标识：无法可靠探测架构，保守给 MODERN */
        return ACE_ARCH_TIER_MODERN;
    }
    if (compute_major > 0) {
        int cc = compute_major * 10 + compute_minor;
        if (cc >= 90) return ACE_ARCH_TIER_ADVANCED;
        if (cc >= 75) return ACE_ARCH_TIER_MODERN;
        return ACE_ARCH_TIER_BASE;
    }
    return ACE_ARCH_TIER_UNKNOWN;
}

/* 设备编译期参数：内核 JIT 编译时由后端按目标设备填充。
 * 所有字段均为通用设备属性（与 ace_device_props_t 同源），不出现厂商/后端名。 */
typedef struct {
    unsigned int arch_tier;             /* ACE_ARCH_TIER_* */
    unsigned int caps;                  /* ACE_DEVICE_CAP_* 位掩码 */
    unsigned int warp_size;             /* 有效 wave 宽度（0/1 = 无跨线程 shuffle） */
    unsigned int compute_units;         /* 计算单元数（未知时 0，由 prelude 钳到 1） */
    unsigned int max_threads;           /* 每工作组最大线程数 */
    unsigned int max_threads_per_cu;    /* 每 CU 可驻留线程上限；0=未知 */
    unsigned long long max_shared_memory;        /* 每工作组共享内存上限（字节） */
    unsigned long long max_shared_memory_per_cu; /* 每 CU 共享内存总量（字节） */
    unsigned long long max_shared_memory_optin;  /* 每工作组可扩展共享内存上限；0=同 max */
} ace_kernel_device_env_t;

static inline ace_kernel_device_env_t ace_kernel_device_env_default(void) {
    ace_kernel_device_env_t e;
    memset(&e, 0, sizeof(e));
    e.arch_tier = ACE_ARCH_TIER_BASE;
    e.caps = 0;
    e.warp_size = 1;
    e.compute_units = 1;
    e.max_threads = 256;
    e.max_threads_per_cu = 256;
    e.max_shared_memory = 262144;
    e.max_shared_memory_per_cu = 262144;
    e.max_shared_memory_optin = 262144;
    return e;
}

/* 生成完整的设备参数 + 守卫宏前奏（C/CUDA/HIP/OpenCL/GLSL 预处理公共子集：
 * 仅 #ifndef/#define，单行整型常量表达式，无续行、无 64 位字面量后缀）。
 *
 * 五端统一由本函数生成，取代过去「HIP/CUDA/OpenCL 用 -D、Vulkan 手拼」的
 * 两套路径，保证同名宏在所有后端逐位一致：
 *  - 资源上限：ACE_DEVICE_MAX_SHARED_MEMORY / _PER_CU / _OPTIN、
 *    ACE_DEVICE_MAX_THREADS / _PER_CU、ACE_DEVICE_COMPUTE_UNITS、
 *    ACE_DEVICE_WARP_SIZE、ACE_DEVICE_WAVES_PER_CU
 *  - 架构与能力守卫（OPT-C04/T04）：ACE_DEVICE_ARCH_TIER、ACE_ARCH_IS/
 *    AT_LEAST、ACE_WAVE_SIZE、ACE_DEVICE_CAPS、ACE_HAS_*
 *  - 可移植索引助手（OPT-M05）：k_swizzle_xor、k_lds_pad
 * 所有宏带 #ifndef 保护：编译命令行显式 -D 时优先。未知/0 值按保守默认钳制，
 * 不产生除零或零规模常量。 */
static inline void ace_device_prelude(const ace_kernel_device_env_t* env,
                                      char* buf, size_t cap) {
    unsigned long long max_shared = env->max_shared_memory ? env->max_shared_memory
                                                           : 262144ull;
    unsigned long long per_cu = env->max_shared_memory_per_cu ? env->max_shared_memory_per_cu
                                                               : max_shared;
    unsigned long long optin = env->max_shared_memory_optin
                                   ? (env->max_shared_memory_optin > max_shared
                                          ? env->max_shared_memory_optin : max_shared)
                                   : max_shared;
    unsigned int max_threads = env->max_threads ? env->max_threads : 256u;
    unsigned int warp = env->warp_size ? env->warp_size : 1u;
    unsigned int tpc = env->max_threads_per_cu ? env->max_threads_per_cu : max_threads;
    unsigned int cu = env->compute_units ? env->compute_units : 1u;
    unsigned int tier = env->arch_tier ? env->arch_tier : ACE_ARCH_TIER_BASE;

    snprintf(buf, cap,
        "/* ACE device environment (JIT-injected, device-independent; do not edit) */\n"
        "#ifndef ACE_ARCH_TIER_UNKNOWN\n"
        "#define ACE_ARCH_TIER_UNKNOWN 0\n"
        "#define ACE_ARCH_TIER_BASE 1\n"
        "#define ACE_ARCH_TIER_MODERN 2\n"
        "#define ACE_ARCH_TIER_ADVANCED 3\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_CAP_MMA_F16\n"
        "#define ACE_DEVICE_CAP_MMA_F16 1\n"
        "#define ACE_DEVICE_CAP_DP4A 2\n"
        "#define ACE_DEVICE_CAP_FP8 4\n"
        "#define ACE_DEVICE_CAP_XMX 8\n"
        "#define ACE_DEVICE_CAP_VNNI 16\n"
        "#define ACE_DEVICE_CAP_NATIVE_F16 32\n"
        "#define ACE_DEVICE_CAP_ALL 63\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_MAX_SHARED_MEMORY\n"
        "#define ACE_DEVICE_MAX_SHARED_MEMORY %llu\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU\n"
        "#define ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU %llu\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN\n"
        "#define ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN %llu\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_MAX_THREADS\n"
        "#define ACE_DEVICE_MAX_THREADS %u\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_MAX_THREADS_PER_CU\n"
        "#define ACE_DEVICE_MAX_THREADS_PER_CU %u\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_COMPUTE_UNITS\n"
        "#define ACE_DEVICE_COMPUTE_UNITS %u\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_WARP_SIZE\n"
        "#define ACE_DEVICE_WARP_SIZE %u\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_WAVES_PER_CU\n"
        "#define ACE_DEVICE_WAVES_PER_CU ((ACE_DEVICE_MAX_THREADS_PER_CU) / (ACE_DEVICE_WARP_SIZE) > 0 ? ((ACE_DEVICE_MAX_THREADS_PER_CU) / (ACE_DEVICE_WARP_SIZE)) : 1)\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_ARCH_TIER\n"
        "#define ACE_DEVICE_ARCH_TIER %u\n"
        "#endif\n"
        "#ifndef ACE_DEVICE_CAPS\n"
        "#define ACE_DEVICE_CAPS %u\n"
        "#endif\n"
        "#ifndef ACE_WAVE_SIZE\n"
        "#define ACE_WAVE_SIZE %u\n"
        "#endif\n"
        /* 编译期调优参数：内核用 ACE_TILE/ACE_UNROLL 表达与设备无关的分块/展开
         * 自由度，框架自动调优时以后端编译选项覆写为实测最优值；未调优时
         * 缺省 1 语义始终正确。 */
        "#ifndef ACE_TILE\n"
        "#define ACE_TILE 1\n"
        "#endif\n"
        "#ifndef ACE_UNROLL\n"
        "#define ACE_UNROLL 1\n"
        "#endif\n"
        /* 向量访存宽度（OPT-C12）：内核用 ACE_VEC_WIDTH / ACE_VEC_LOAD /
         * ACE_VEC_STORE 表达与设备无关的向量并行度；默认 1 始终为标量语义，
         * 框架按设备画像与实测门禁覆写为 2/4。 */
        "#ifndef ACE_VEC_WIDTH\n"
        "#define ACE_VEC_WIDTH 1\n"
        "#endif\n"
        "#ifndef ACE_DYN_SHARED_BYTES\n"
        "#define ACE_DYN_SHARED_BYTES 4096\n"
        "#endif\n"
        "#ifndef ACE_DYN_SHARED_ELEMS\n"
        "#define ACE_DYN_SHARED_ELEMS 1024\n"
        "#endif\n"
        "#ifndef ACE_ARCH_IS\n"
        "#define ACE_ARCH_IS(x) ((ACE_DEVICE_ARCH_TIER == (x)) ? 1 : 0)\n"
        "#endif\n"
        "#ifndef ACE_ARCH_AT_LEAST\n"
        "#define ACE_ARCH_AT_LEAST(x) ((ACE_DEVICE_ARCH_TIER >= (x)) ? 1 : 0)\n"
        "#endif\n"
        "#define ACE_HAS_MMA_F16    (((ACE_DEVICE_CAPS) & (ACE_DEVICE_CAP_MMA_F16)) != 0 ? 1 : 0)\n"
        "#define ACE_HAS_DP4A       (((ACE_DEVICE_CAPS) & (ACE_DEVICE_CAP_DP4A)) != 0 ? 1 : 0)\n"
        "#define ACE_HAS_FP8        (((ACE_DEVICE_CAPS) & (ACE_DEVICE_CAP_FP8)) != 0 ? 1 : 0)\n"
        "#define ACE_HAS_XMX        (((ACE_DEVICE_CAPS) & (ACE_DEVICE_CAP_XMX)) != 0 ? 1 : 0)\n"
        "#define ACE_HAS_VNNI       (((ACE_DEVICE_CAPS) & (ACE_DEVICE_CAP_VNNI)) != 0 ? 1 : 0)\n"
        "#define ACE_HAS_NATIVE_F16 (((ACE_DEVICE_CAPS) & (ACE_DEVICE_CAP_NATIVE_F16)) != 0 ? 1 : 0)\n"
        /* OPT-M05：共享内存 bank 冲突消解的可移植索引助手（纯整数运算，
         * 各后端语义一致，内核作者无需感知硬件 bank 宽度差异）：
         *   k_swizzle_xor(i, s)         索引 s 位 XOR 折叠，打散 bank 访问
         *   k_lds_pad(row, stride, pad) 带 padding 的行偏移（stride+pad）
         * 两者均为可逆/线性变换，配合内核自身映射保持数据可还原。 */
        "#ifndef k_swizzle_xor\n"
        "#define k_swizzle_xor(i, s) ((i) ^ ((i) >> (s)))\n"
        "#endif\n"
        "#ifndef k_lds_pad\n"
        "#define k_lds_pad(row, stride, pad) ((row) * ((stride) + (pad)))\n"
        "#endif\n",
        max_shared, per_cu, optin, max_threads, tpc, cu, warp, tier,
        env->caps, warp);
}

/* ============================================================================
 * 后端导出宏
 * ============================================================================ */

#ifdef _WIN32
    #ifdef ACE_BACKEND_EXPORTS
        #define ACE_BACKEND_API __declspec(dllexport)
    #else
        #define ACE_BACKEND_API __declspec(dllimport)
    #endif
#else
    #define ACE_BACKEND_API __attribute__((visibility("default")))
#endif

/* ============================================================================
 * 类型定义（后端内部使用）
 * ============================================================================ */

typedef int ace_error_t;

#define ACE_OK              0
#define ACE_ERROR          -1
#define ACE_ERROR_MEM      -2
#define ACE_ERROR_DEVICE   -3
#define ACE_ERROR_COMPILE  -4
#define ACE_ERROR_LAUNCH   -5
#define ACE_ERROR_IO       -6
#define ACE_ERROR_BACKEND  -7
#define ACE_ERROR_NOT_SUPPORTED -10
#define ACE_ERROR_NO_PEER  -11
#ifndef ACE_ERROR_NOT_READY
#define ACE_ERROR_NOT_READY -12
#endif

/* 设备类型 - 使用int以兼容枚举 */
typedef enum {
    ACE_BACKEND_DEVICE_CPU    = 0,
    ACE_BACKEND_DEVICE_CUDA   = 1,
    ACE_BACKEND_DEVICE_OPENCL = 2,
    ACE_BACKEND_DEVICE_VULKAN = 3,
    ACE_BACKEND_DEVICE_METAL  = 4,
    ACE_BACKEND_DEVICE_HIP    = 5,
} ace_backend_device_type_t;


/* 启动配置 - 前向声明（完整定义在 ace.h 中）*/
typedef struct ace_launch_config_ ace_launch_config_t;

/* CPU 区间执行回调（1D 非块级快速路径）：连续 count 个逻辑线程索引，
 * first 为起始线程的完整坐标；由 ACE_KERNEL 生成，循环内直接调用成员函数，
 * 避免逐元素间接调用与重复填充坐标结构。 */
typedef void (*ace_cpu_thread_range_fn_t)(void* kernel_ctx, void** args,
                                          const ace_cpu_thread_info_t* first, size_t count);

/* CPU 后端向核心注册的分发实现（由 CPU 后端提供循环/并行优化） */
typedef ace_error_t (*ace_cpu_dispatch_impl_t)(const ace_launch_config_t* cfg,
                                               void* kernel_ctx, void** args,
                                               ace_cpu_thread_fn_t thread_fn,
                                               ace_cpu_thread_range_fn_t range_fn);
ACE_API void ace_cpu_set_dispatch(ace_cpu_dispatch_impl_t fn);

typedef void (*ace_cpu_barrier_impl_t)(void);
ACE_API void ace_cpu_set_barrier(ace_cpu_barrier_impl_t fn);

/* ============================================================================
 * 后端信息结构
 * ============================================================================ */

typedef struct {
    ace_backend_device_type_t type;
    const char* name;
    void* user_data;
} ace_backend_info_t;

/* ============================================================================
 * 内核定义结构
 * ============================================================================ */

typedef struct {
    int id;              /* 内核 ID（唯一标识） */
    const char* name;    /* 内核名称 */
    const char* src;     /* 内核源代码 */
    int dtype;           /* 数据类型 */
    int dtype2;          /* 第二类型（ACE_KERNEL_MIXED 用；已解析，AUTO 时等于 dtype） */
    ace_cpu_launch_fn_t cpu_launch;  /* CPU 入口（无则为 NULL） */
    /* JIT 编译配置（NULL=默认）。后端编译选项与缓存键必须包含此配置。 */
    const void* config;  /* 实际类型 ace_compile_config_t*，避免头文件循环依赖 */
    size_t shared_mem;   /* 动态共享内存字节数（影响 ACE_SHARED_DYN 编译期定长与缓存键） */
} ace_kernel_def_t;

/* 内核缓存键计算：核心 id、dtype 与编译配置共同决定唯一编译产物。
 * 不同编译配置必须产生不同键，避免命中错误特化的缓存。
 * 返回值可直接用于后端缓存桶哈希（% CACHE_SIZE）与条目比较。 */
static inline int ace_kernel_cache_key(const ace_kernel_def_t* def) {
    unsigned key = (unsigned)def->id * 1000003u + (unsigned)def->dtype * 9176u +
                   (unsigned)def->dtype2 * 7919u +
                   (unsigned)ace_device_lib_version() * 6151u;
    if (def->config) {
        const ace_compile_config_t* c = (const ace_compile_config_t*)def->config;
        key ^= (unsigned)c->tile_size * 0x9e3779b1u;
        key ^= (unsigned)c->unroll * 0x85ebca6bu;
        key ^= (unsigned)c->fast_math * 0xc2b2ae35u;
        key ^= (unsigned)c->max_threads * 0x27d4eb2fu;
        key ^= (unsigned)c->max_regs * 0x165667b1u;
        key ^= (unsigned)c->opt_level * 0x9e3779b9u;
        key ^= (unsigned)c->min_blocks_per_cu * 0x85ebca77u;
        key ^= (unsigned)c->shared_carveout * 0xc2b2ae3du;
        key ^= (unsigned)c->vector_width * 0x27d4eb2du;
        key ^= c->flags;
    }
    key ^= (unsigned)def->shared_mem * 0x9e3779b1u;
    /* 保证正值（后端用 int 键，负 id 的 native kernel 不走 JIT 缓存） */
    return (int)(key & 0x7fffffffu);
}

static inline size_t ace_device_lib_size(const char* qualifier) {
    size_t used = 0;
    int nlibs = ace_device_lib_count();
    for (int li = 0; li < nlibs; li++) {
        const char* src = ace_device_lib_get(li);
        if (!src || !src[0]) continue;
        ace_src_func_t funcs[256];
        int nf = ace_split_functions(src, funcs, 256);
        for (int fi = 0; fi < nf; fi++) {
            const char* hs = funcs[fi].start;
            const char* he = funcs[fi].end;
            while (hs < he && (*hs == ' ' || *hs == '\t' || *hs == '\n' || *hs == '\r')) hs++;
            size_t qlen = (qualifier && funcs[fi].name[0]) ? strlen(qualifier) : 0;
            used += qlen + (size_t)(he - hs) + 1; /* 末尾换行 */
        }
    }
    return used + 1; /* 末尾 '\0' */
}

/* 把全局设备函数库的所有 helper 函数拼接到 buf（每个函数前加 qualifier，
 * 如 CUDA/HIP 的 "__device__ inline "、OpenCL 的 "inline "、Vulkan 的 ""）。
 * 供各 GPU 后端注入到生成代码，实现跨 ACE_KERNEL 的公共设备函数复用。
 * qualifier 为 NULL 时不加前缀；返回拼接字节数（不含 '\0'）。 */
static inline size_t ace_device_lib_emit(const char* qualifier, char* buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    buf[0] = '\0';
    size_t used = 0;
    int nlibs = ace_device_lib_count();
    for (int li = 0; li < nlibs; li++) {
        const char* src = ace_device_lib_get(li);
        if (!src || !src[0]) continue;
        /* 设备库函数与顶层类型声明总数随公共 helper 增长，不设 32 项硬上限 */
        ace_src_func_t funcs[256];
        int nf = ace_split_functions(src, funcs, 256);
        for (int fi = 0; fi < nf; fi++) {
            const char* hs = funcs[fi].start;
            const char* he = funcs[fi].end;
            while (hs < he && (*hs == ' ' || *hs == '\t' || *hs == '\n' || *hs == '\r')) hs++;
            size_t qlen = (qualifier && funcs[fi].name[0]) ? strlen(qualifier) : 0;
            size_t flen = (size_t)(he - hs);
            if (used + qlen + flen + 2 > cap) return used;
            if (qlen) { memcpy(buf + used, qualifier, qlen); used += qlen; }
            memcpy(buf + used, hs, flen); used += flen;
            buf[used++] = '\n';
            buf[used] = '\0';
        }
    }
    return used;
}

/* 解析第二类型：仅 ACE_DTYPE_FLOAT32..ACE_DTYPE_BOOL 为有效 dtype2，
 * ACE_DTYPE_AUTO（或未初始化/非法值）一律回退为主 dtype。 */
static inline ace_dtype_t ace_resolve_dtype2(ace_dtype_t dtype, const ace_launch_config_t* cfg) {
    if (cfg && cfg->dtype2 >= ACE_DTYPE_FLOAT32 && cfg->dtype2 <= ACE_DTYPE_BOOL)
        return cfg->dtype2;
    return dtype;
}

/* 生成 OpenCL 编译选项字符串（写入 buf，返回 buf）。
 * 仅反映 ace_compile_config_t 中跨后端通用的字段；后端特有选项自行追加。 */
static inline const char* ace_ocl_build_options(const ace_kernel_def_t* def,
                                                 char* buf, size_t cap) {
    buf[0] = '\0';
    size_t used = 0;
    if (def->config) {
        const ace_compile_config_t* c = (const ace_compile_config_t*)def->config;
        if (c->fast_math) {
            used += (size_t)snprintf(buf + used, cap - used, "-cl-fast-relaxed-math ");
        }
        /* unroll/tile 用宏定义注入（内核可用 #pragma unroll ACE_UNROLL 或直接
         * 引用 ACE_TILE）；不用厂商特定的 -cl-loop-unroll-hint（NVIDIA 平台不支持）。 */
        if (c->unroll > 0) {
            used += (size_t)snprintf(buf + used, cap - used, "-DACE_UNROLL=%d ", c->unroll);
        }
        if (c->tile_size > 0) {
            used += (size_t)snprintf(buf + used, cap - used, "-DACE_TILE=%d ", c->tile_size);
        }
        if (c->vector_width > 0) {
            used += (size_t)snprintf(buf + used, cap - used, "-DACE_VEC_WIDTH=%d ", c->vector_width);
        }
    }
    /* 动态共享内存定长独立于编译配置：即使内核未设置 config，也须把本次启动
     * 的字节数注入，否则 ACE_SHARED_DYN 回落到前导默认 4096B 导致越界。 */
    if (def->shared_mem > 0) {
        used += (size_t)snprintf(buf + used, cap - used,
                                 "-DACE_DYN_SHARED_BYTES=%zu ", def->shared_mem);
    }
    (void)used;
    return buf;
}

/* ============================================================================
 * 扩展操作表（ace_runtime.h API 使用；全部可选，NULL = NOT_SUPPORTED）
 * ============================================================================ */

typedef struct ace_stream_ops_s {
    /* stream 句柄即后端原生流（如 CUstream） */
    ace_error_t (*create)(void* dev, void** stream);
    void (*destroy)(void* stream);
    ace_error_t (*sync)(void* stream);
    /* 以下为可选扩展（NULL = NOT_SUPPORTED），仅追加于末尾保持 ABI 兼容：
     * wait_event: 在 stream 上异步等待 event 完成（不阻塞宿主，可在图捕获中使用）。
     * query: 非阻塞查询，完成返回 ACE_OK，未完成返回 ACE_ERROR_NOT_READY（不得打印错误日志）。
     * is_capturing: 查询流当前是否处于图捕获状态，*capturing 写入 0/1。
     * launch_host_func: 在流上此前工作完成后调用 fn(user_data)；捕获期间应作为图节点记录。 */
    ace_error_t (*wait_event)(void* stream, void* event, unsigned int flags);
    ace_error_t (*query)(void* stream);
    ace_error_t (*is_capturing)(void* stream, int* capturing);
    ace_error_t (*launch_host_func)(void* stream, void (*fn)(void*), void* user_data);
    /* create_with_priority: 创建带优先级的流（可选，NULL 时回退到 create） */
    ace_error_t (*create_with_priority)(void* dev, int priority, void** stream);
    /* wait_value32: 流序等待 *addr >= value（可选，NULL = NOT_SUPPORTED） */
    ace_error_t (*wait_value32)(void* stream, const void* addr, uint32_t value, unsigned int flags);
} ace_stream_ops_t;

typedef struct ace_event_ops_s {
    /* create flags 保留，当前未使用 */
    ace_error_t (*create)(void* dev, int flags, void** event);
    void (*destroy)(void* event);
    ace_error_t (*record)(void* stream, void* event);
    ace_error_t (*sync)(void* event);
    /* 可选扩展（NULL = NOT_SUPPORTED），追加于末尾 */
    ace_error_t (*query)(void* event);   /* ACE_OK / ACE_ERROR_NOT_READY */
} ace_event_ops_t;

typedef struct ace_graph_ops_s {
    ace_error_t (*begin_capture)(void* stream);
    ace_error_t (*end_capture)(void* stream, void** graph);
    ace_error_t (*cancel_capture)(void* stream);
    ace_error_t (*instantiate)(void* graph, void** exec);
    ace_error_t (*launch)(void* stream, void* exec);
    void (*exec_destroy)(void* exec);
    void (*graph_destroy)(void* graph);
    /* 预上传图到设备（可选，NULL = NOT_SUPPORTED） */
    ace_error_t (*upload)(void* stream, void* exec);
} ace_graph_ops_t;

typedef struct ace_mem_ext_ops_s {
    ace_error_t (*write_async)(void* dev, void* dst, const void* src,
                               size_t size, void* stream);
    ace_error_t (*read_async)(void* dev, void* dst, const void* src,
                              size_t size, void* stream);
    ace_error_t (*copy_async)(void* dev, void* dst, const void* src,
                              size_t dst_offset, size_t src_offset,
                              size_t size, void* stream);
    ace_error_t (*can_access_peer)(void* dev, void* peer, int* supported);
    ace_error_t (*enable_peer)(void* dev, void* peer);
    ace_error_t (*export_mem_handle)(void* dev, void* buf_ptr, void** handle);
    ace_error_t (*import_mem_handle)(void* dev, const void* handle,
                                     void** ptr, size_t* size);
    void (*release_mem_handle)(void* dev, void* handle);
    ace_error_t (*release_mapped_ptr)(void* dev, void* ptr);
    ace_error_t (*alloc_managed)(void* dev, size_t size, void** ptr);
    ace_error_t (*prefetch)(void* dev, void* buf_ptr, void* target);
    /* 原生句柄触达 */
    ace_error_t (*device_native_handle)(void* dev, void** native);
    ace_error_t (*buffer_native_ptr)(void* buf_ptr, void** native);
    /* 包装外部原生设备指针：buf_out 为后端 buffer 对象，owned=0 */
    ace_error_t (*wrap_native)(void* dev, void* native_ptr, size_t size, void** buf_out);
    /* 页锁定主机内存（flags 取 ACE_HOST_ALLOC_*）；不支持的后端保持 NULL */
    ace_error_t (*host_alloc)(void* dev, size_t size, unsigned int flags, void** host_ptr, void** dev_ptr);
    void (*host_free)(void* dev, void* host_ptr);
    /* 流序异步分配/释放（与 stream 上的工作有序，不阻塞宿主；stream 为后端原生流句柄）。
     * 不支持的后端保持 NULL */
    ace_error_t (*alloc_async)(void* dev, size_t size, void** ptr, void* stream);
    void (*free_async)(void* dev, void* ptr, void* stream);
    /* 追加扩展（NULL = 不支持）：
     * memset_async : 流上按字节填充多条缓冲区间（buf_ptr 为后端 buffer 对象）
     * copy_2d_async: 同设备 2D 拷贝（行跨度 pitch）
     * copy_peer_async: 跨设备 peer 拷贝（dst/src 各带设备句柄与 buffer 对象）
     * host_register / host_unregister: 注册/注销外部主机内存为设备可访问 */
    ace_error_t (*memset_async)(void* dev, void* buf_ptr, size_t offset, int value,
                                size_t size, void* stream);
    ace_error_t (*copy_2d_async)(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                                 const void* src, size_t src_offset, size_t src_pitch,
                                 size_t width, size_t height, void* stream);
    ace_error_t (*copy_peer_async)(void* dst_dev, void* dst, size_t dst_offset,
                                   void* src_dev, const void* src, size_t src_offset,
                                   size_t size, void* stream);
    ace_error_t (*host_register)(void* dev, void* host_ptr, size_t size, unsigned int flags,
                                 void** dev_ptr);
    ace_error_t (*host_unregister)(void* dev, void* host_ptr);
} ace_mem_ext_ops_t;

typedef struct ace_native_ops_s {
    /* 从内存镜像/文件加载预编译模块，module_out 为后端原生模块句柄 */
    ace_error_t (*module_load)(void* dev, const void* image, size_t image_size,
                               const char* fmt, void** module_out);
    ace_error_t (*module_load_file)(void* dev, const char* path, void** module_out);
    void (*module_destroy)(void* module);
    /* 按符号名取内核函数句柄 */
    ace_error_t (*get_kernel)(void* module, const char* name, void** func_out);
    /* 在流上启动（stream 可为 NULL = 默认流） */
    ace_error_t (*launch)(void* dev, void* func, ace_launch_config_t* cfg,
                          void** args, size_t* sizes, int n, void* stream);
} ace_native_ops_t;

/* ============================================================================
 * 后端操作函数表
 * ============================================================================ */

/* 后端实际消费的 ace_compile_config_t 字段位（内部调优搜索空间裁剪用）。
 * 后端在 ops 中如实上报；核心据此只生成会被编译进产物的候选，避免
 * 对后端忽略的字段做无效编译/测量。 */
#define ACE_COMPILE_KNOB_TILE        (1u << 0)
#define ACE_COMPILE_KNOB_UNROLL      (1u << 1)
#define ACE_COMPILE_KNOB_FAST_MATH   (1u << 2)
#define ACE_COMPILE_KNOB_MAX_THREADS (1u << 3)
#define ACE_COMPILE_KNOB_MAX_REGS    (1u << 4)
#define ACE_COMPILE_KNOB_OPT_LEVEL   (1u << 5)
#define ACE_COMPILE_KNOB_MIN_BLOCKS  (1u << 6)
#define ACE_COMPILE_KNOB_CARVEOUT    (1u << 7)
#define ACE_COMPILE_KNOB_VECTOR_WIDTH (1u << 8)

typedef struct {
    ace_error_t (*init)(ace_backend_info_t* info);
    void (*shutdown)(ace_backend_info_t* info);

    ace_error_t (*device_count)(int* count);
    ace_error_t (*device_get)(int idx, void** dev);
    void (*device_release)(void* dev);
    ace_error_t (*device_props)(void* dev, void* props);
    /* 设备可用/总内存查询（可选；NULL = NOT_SUPPORTED） */
    ace_error_t (*device_memory_info)(void* dev, size_t* free_bytes, size_t* total_bytes);

    ace_error_t (*mem_alloc)(void* dev, size_t size, void** ptr);
    void (*mem_free)(void* dev, void* ptr);
    /* 主机<->设备传输。dst_offset/src_offset 为 buffer 对象数据区内的起始字节
     * 偏移（ace_buffer_offset 视图传视图偏移，普通 buffer 恒 0）。后端必须在
     * 自己的地址空间内施加偏移（CPU/设备指针算术、Vulkan/OpenCL 拷贝区间偏移），
     * 禁止调用方对 ptr 做算术——GPU 后端的 ptr 是结构指针。 */
    ace_error_t (*mem_write)(void* dev, void* dst, const void* src,
                             size_t dst_offset, size_t size);
    ace_error_t (*mem_read)(void* dev, void* dst, const void* src,
                            size_t src_offset, size_t size);
    /* Same-device buffer-to-buffer copy (optional; NULL falls back to staging). */
    ace_error_t (*mem_copy)(void* dev, void* dst, const void* src,
                            size_t dst_offset, size_t src_offset, size_t size);
    /* 按字节填充缓冲区区间（可选；NULL = NOT_SUPPORTED） */
    ace_error_t (*mem_memset)(void* dev, void* dst, size_t offset, int value, size_t size);
    /* 同设备 2D 拷贝（可选；NULL 时核心层逐行回退到 mem_copy） */
    ace_error_t (*mem_copy_2d)(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                               const void* src, size_t src_offset, size_t src_pitch,
                               size_t width, size_t height);
    ace_error_t (*finish)(void* dev);  /* 同步等待 */

    /* 内核执行：后端负责编译和缓存 */
    ace_error_t (*kernel_launch)(void* dev, ace_kernel_def_t* kernel_def,
                                  ace_launch_config_t* cfg, void** args, size_t* sizes, int n);

    /* 带字节偏移的内核执行（可选）。args[i] 为 buffer 参数（sizes[i]==0）时，
     * offs[i] 是该 buffer 数据区内起始字节偏移：后端必须从 buffer 起始处（而非
     * 偏移处）取得底层对象，再把 descriptor/基址前移 offs[i]。用于 ace_buffer_offset
     * 创建的视图——视图保持 ptr 指向底层对象（跨后端通用），偏移经此参数独立传递，
     * 不再对 ptr 做算术（GPU 后端的 ptr 是结构指针，算术会破坏它）。
     * NULL 时核心层回退到 kernel_launch（视图语义退化为全量，不推荐）。 */
    ace_error_t (*kernel_launch_ex)(void* dev, ace_kernel_def_t* kernel_def,
                                     ace_launch_config_t* cfg, void** args, size_t* sizes,
                                     int n, const size_t* offs);

    /* 内核在指定流上异步执行（可选；NULL 时核心层回退到 kernel_launch + 同步） */
    ace_error_t (*kernel_launch_async)(void* dev, ace_kernel_def_t* kernel_def,
                                       ace_launch_config_t* cfg, void** args, size_t* sizes,
                                       int n, void* stream);

    /* ---- 扩展操作表（ace_runtime.h；均为可选） ---- */
    const ace_stream_ops_t* streams;
    const ace_event_ops_t* events;
    const ace_graph_ops_t* graphs;
    const ace_mem_ext_ops_t* mem_ext;
    const ace_native_ops_t* native;

    /* 后端标识（用于 ace_backend_native_info） */
    ace_device_type_t device_type;
    const char* backend_name;
    /* 不可模拟的原生互操作能力位（ACE_RUNTIME_CAP_*）：由后端按实际实现自报，
     * 不根据函数指针非空猜测（某些后端挂载 stub 但恒返回 NOT_SUPPORTED）。
     * 可移植能力由核心层自适应保证，不在此字段中体现。 */
    uint64_t runtime_caps;
    /* 实际消费的 ace_compile_config_t 字段（ACE_COMPILE_KNOB_*） */
    unsigned int compile_knobs;
} ace_backend_ops_t;

/* ============================================================================
 * 后端注册宏
 * ============================================================================ */

/* 后端必须导出的函数 */
typedef ace_backend_info_t* (*ace_get_backend_fn)(void);
typedef ace_backend_ops_t* (*ace_get_ops_fn)(void);

/* 后端定义宏 - 同时导出 info 和 ops */
#define ACE_DEFINE_BACKEND(type_, name_, ops_ptr_) \
    static ace_backend_info_t _g_backend_info; \
    static ace_backend_ops_t* _g_backend_ops_ptr = NULL; \
    static int _g_backend_inited = 0; \
    ACE_BACKEND_API ace_backend_info_t* ace_get_backend(void) { \
        if (!_g_backend_inited) { \
            _g_backend_info.type = type_; \
            _g_backend_info.name = name_; \
            _g_backend_info.user_data = NULL; \
            _g_backend_ops_ptr = ops_ptr_; \
            _g_backend_inited = 1; \
        } \
        return &_g_backend_info; \
    } \
    ACE_BACKEND_API ace_backend_ops_t* ace_get_backend_ops(void) { \
        return _g_backend_ops_ptr; \
    }

#ifdef __cplusplus
}
#endif

#endif /* ACE_BACKEND_API_H */
