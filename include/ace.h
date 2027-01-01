/**
 * @file ace.h
 * @brief AgCompute - 跨平台GPU计算框架
 * 
 * 简洁的API设计，类似SYCL风格
 * 
 * 示例：
 *   // 1. 定义内核
 *   ACE_KERNEL(vec_add,
 *       void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
 *           int i = GID;
 *           if (i < n) c[i] = a[i] + b[i];
 *       }
 *   );
 *   
 *   // 2. 获取设备
 *   ace_device_t dev;
 *   ace_device_get(ACE_DEVICE_CPU, 0, &dev);
 *   
 *   // 3. 分配内存
 *   ace_buffer_t a, b, c;
 *   ace_buffer_alloc(dev, N * sizeof(float), &a);
 *   ace_buffer_alloc(dev, N * sizeof(float), &b);
 *   ace_buffer_alloc(dev, N * sizeof(float), &c);
 *   
 *   // 4. 写入数据
 *   ace_buffer_write(a, h_a, N * sizeof(float));
 *   ace_buffer_write(b, h_b, N * sizeof(float));
 *   
 *   // 5. 执行内核（同步启动：返回时本次启动已完成）
 *   int n = N;
 *   void* args[] = {&n, a, b, c};
 *   size_t sizes[] = {sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER, ACE_ARG_BUFFER};
 *   ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32, N, args, sizes, 4);
 *   
 *   // 6. 读取结果（自动同步）
 *   ace_buffer_read(c, h_c, N * sizeof(float));
 *   
 *   // 7. 清理
 *   ace_buffer_free(a); ace_buffer_free(b); ace_buffer_free(c);
 *   ace_device_release(dev);
 */
#ifndef ACE_H
#define ACE_H

#ifdef __cplusplus
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

extern "C" {
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

/* ============================================================================
 * 版本信息
 * ============================================================================ */

#define ACE_VERSION_MAJOR 1
#define ACE_VERSION_MINOR 0
#define ACE_VERSION_PATCH 0
#define ACE_VERSION "1.0.0"

/* ============================================================================
 * 命名规范（所有对外输出符号统一遵守）
 * ============================================================================
 * 函数：ace_<模块>_<动作>[_<类型后缀>]，全小写下划线，模块前缀必填：
 *   ace_device_*   设备管理（count / get / props / release / sync）
 *   ace_buffer_*   缓冲区管理（alloc / free / write / read / copy / ...）
 *   ace_kernel_*   内核注册与执行（register / register_cpu / invoke / launch）
 *   ace_dtype_*    数据类型辅助（size / name）
 *   ace_quant_*    量化/打包布局辅助（layout_valid / block_count / byte_size）
 *   ace_launch_*   调度配置辅助（1d / 2d / 3d）
 *   ace_error_*    错误辅助（string）
 *   ace_stream_* / ace_event_* / ace_graph_* / ace_native_* / ace_backend_*
 *                  运行时能力（见 ace_runtime.h）
 *   ace_cpu_*      CPU 后端内部原语（由 ace_core 导出，供头文件薄转发；
 *                  含 dispatch / barrier / shared_* / block_* / atomic_* /
 *                  精度转换与点积等，用户不直接调用）
 * 主机侧 16 位浮点转换辅助：ace_float_to_float16 / ace_float16_to_float /
 *   ace_float_to_bfloat16 / ace_bfloat16_to_float（与 ace_float16_t /
 *   ace_bfloat16_t 类型名一致；内核内原语为 k_f16_to_f32 等 k_* 形式）
 * 内核类型占位符：ACE_T（单类型内核）/ ACE_T2（ACE_KERNEL_MIXED 的第二类型，
 *   由 ace_launch_config_t.dtype2 指定）；k_from_float2/k_to_float2 为 ACE_T2 的转换辅助。
 *   仅注入这两个命名，T / T2 不再作为占位符，内核可自由用作标识符。
 * 类型：ace_<名称>_t；回调类型：ace_<名称>_fn；不透明句柄：ace_<名称>_t
 * 宏/枚举常量：ACE_<模块>_<名称>，全大写下划线
 * 内核内可移植原语：k_*（见「内核原语」一节，五端统一）
 * ============================================================================ */

/* ============================================================================
 * 平台导出宏
 * ============================================================================ */

#ifdef _WIN32
    #ifdef ACE_CORE_EXPORTS
        #define ACE_API __declspec(dllexport)
    #else
        #define ACE_API __declspec(dllimport)
    #endif
#else
    #define ACE_API __attribute__((visibility("default")))
#endif

/* ============================================================================
 * 错误码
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
#define ACE_ERROR_NOT_FOUND -8
#define ACE_ERROR_INVALID   -9
#ifndef ACE_ERROR_NOT_SUPPORTED
#define ACE_ERROR_NOT_SUPPORTED -10  /* 后端未实现该能力（可选扩展 API 的统一回退信号） */
#endif
#ifndef ACE_ERROR_NO_PEER
#define ACE_ERROR_NO_PEER       -11  /* 设备间不支持 P2P 访问 */
#endif
#ifndef ACE_ERROR_NOT_READY
#define ACE_ERROR_NOT_READY -12  /* 流/事件查询时尚未完成（非错误） */
#endif

/* ============================================================================
 * 设备类型
 * ============================================================================ */

typedef enum {
    ACE_DEVICE_CPU    = 0,
    ACE_DEVICE_CUDA   = 1,
    ACE_DEVICE_OPENCL = 2,
    ACE_DEVICE_VULKAN = 3,
    ACE_DEVICE_METAL  = 4,  /* 保留值：尚无后端实现，设备数恒为 0 */
    ACE_DEVICE_HIP    = 5,
    ACE_DEVICE_ALL    = 6,  /* 遍历所有类型设备 */
    ACE_DEVICE_COUNT  = 7,  /* 枚举哨兵，不是有效设备类型 */
} ace_device_type_t;

/* ============================================================================
 * 数据类型
 * ============================================================================ */

typedef enum {
    ACE_DTYPE_FLOAT32 = 0,
    ACE_DTYPE_FLOAT64 = 1,
    ACE_DTYPE_INT32   = 2,
    ACE_DTYPE_INT64   = 3,
    /* AI 重要数据类型 */
    ACE_DTYPE_FLOAT16 = 4,  /* FP16 - 半精度浮点 */
    ACE_DTYPE_BFLOAT16 = 5, /* BF16 - Brain 浮点 */
    ACE_DTYPE_INT8    = 6,  /* INT8 - 8 位整数 */
    ACE_DTYPE_UINT8   = 7,  /* UINT8 - 8 位无符号整数 */
    ACE_DTYPE_INT16   = 8,  /* INT16 - 16 位整数 */
    ACE_DTYPE_BOOL    = 9,  /* BOOL - 布尔值 */
    ACE_DTYPE_AUTO    = -1, /* 仅用于 dtype2：第二类型跟随主 dtype */
} ace_dtype_t;

/* 数据类型大小辅助函数；非法或未知 dtype 返回 0（不猜测类型） */
static inline size_t ace_dtype_size(ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32:  return 4;
        case ACE_DTYPE_FLOAT64:  return 8;
        case ACE_DTYPE_INT32:    return 4;
        case ACE_DTYPE_INT64:    return 8;
        case ACE_DTYPE_FLOAT16:  return 2;
        case ACE_DTYPE_BFLOAT16: return 2;
        case ACE_DTYPE_INT8:     return 1;
        case ACE_DTYPE_UINT8:    return 1;
        case ACE_DTYPE_INT16:    return 2;
        case ACE_DTYPE_BOOL:     return 1;
        default:                 return 0;
    }
}

/* 获取数据类型名称；非法或未知 dtype 返回 "unknown" */
static inline const char* ace_dtype_name(ace_dtype_t dtype) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32:  return "float32";
        case ACE_DTYPE_FLOAT64:  return "float64";
        case ACE_DTYPE_INT32:    return "int32";
        case ACE_DTYPE_INT64:    return "int64";
        case ACE_DTYPE_FLOAT16:  return "float16";
        case ACE_DTYPE_BFLOAT16: return "bfloat16";
        case ACE_DTYPE_INT8:     return "int8";
        case ACE_DTYPE_UINT8:    return "uint8";
        case ACE_DTYPE_INT16:    return "int16";
        case ACE_DTYPE_BOOL:     return "bool";
        default:                 return "unknown";
    }
}

/* ============================================================================
 * 量化/打包数据布局（主机侧元数据）
 *
 * 量化格式是块布局（block layout），不是标量类型：它不参与 ACE_KERNEL 的
 * 标量模板 ACE_T 实例化。内核中仍用显式指针类型（unsigned char* / unsigned int*
 * 等）描述权重缓冲区，并由用户代码或 ACE_DEVICE_LIB 解码。本结构只描述
 * “逻辑元素 <-> 存储字节”的换算，格式与后端无关。
 * ============================================================================ */

typedef struct {
    uint32_t block_elems;  /* 每块逻辑元素数量，> 0 */
    uint32_t block_bytes;  /* 每块存储字节数（含缩放等元数据），> 0 */
    uint32_t pack_elems;   /* 每个最小打包单元包含的元素数量，> 0 */
    uint32_t pack_bytes;   /* 每个最小打包单元占用的字节数，> 0 */
} ace_quant_layout_t;

/* 布局是否有效：各字段非零，且块元素数能被打包元素数整除 */
static inline int ace_quant_layout_valid(const ace_quant_layout_t* layout) {
    if (!layout) return 0;
    if (layout->block_elems == 0 || layout->block_bytes == 0) return 0;
    if (layout->pack_elems == 0 || layout->pack_bytes == 0) return 0;
    if (layout->pack_elems > layout->block_elems) return 0;
    if (layout->block_elems % layout->pack_elems != 0) return 0;
    return 1;
}

/* 覆盖 n_elems 个逻辑元素所需的块数（向上取整；无效布局返回 0） */
static inline size_t ace_quant_block_count(const ace_quant_layout_t* layout, size_t n_elems) {
    if (!ace_quant_layout_valid(layout)) return 0;
    return (n_elems + (size_t)layout->block_elems - 1) / (size_t)layout->block_elems;
}

/* 覆盖 n_elems 个逻辑元素所需的存储字节数（向上取整到块；无效布局返回 0） */
static inline size_t ace_quant_byte_size(const ace_quant_layout_t* layout, size_t n_elems) {
    if (!ace_quant_layout_valid(layout)) return 0;
    return ace_quant_block_count(layout, n_elems) * (size_t)layout->block_bytes;
}

/* ============================================================================
 * AI 数据类型转换辅助函数
 * ============================================================================ */

/* FP16 (float16) 转换辅助函数（由 ace_core 导出实现，语义与五端设备侧原语
 * k_f16_to_f32 / k_f32_to_f16 保持一致：RNE 舍入、次正规数逐位正确、
 * NaN 规范化为 quiet NaN 0x7E00）。 */
typedef uint16_t ace_float16_t;

ACE_API ace_float16_t ace_float_to_float16(float f);
ACE_API float ace_float16_to_float(ace_float16_t h);

/* BF16 (bfloat16) 转换辅助函数（RNE 舍入，与设备侧 k_f32_to_bf16 一致） */
typedef uint16_t ace_bfloat16_t;

ACE_API ace_bfloat16_t ace_float_to_bfloat16(float f);
ACE_API float ace_bfloat16_to_float(ace_bfloat16_t h);

/* 内联位转换实现（C/C++ 通用）：导出 API 与 ace::fp16/bf16 运算符共用同一份
 * 算法，CPU 内核逐元素转换不再跨界调用导出函数。语义与设备侧原语逐位一致。 */
static inline float ace_detail_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t u;
    if (exp == 0u) {
        if (man == 0u) u = sign;
        else {
            float v = (float)man * 5.9604644775390625e-8f; /* 2^-24 */
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | (man ? 0x7FC00000u : 0x7F800000u) | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t ace_detail_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u)
        return (uint16_t)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));
    if (absu < 0x38800000u) {
        if (absu < 0x33000000u) return (uint16_t)sign;
        uint32_t e = absu >> 23;
        uint32_t mant = (absu & 0x7FFFFFu) | 0x800000u;
        uint32_t shift = 126u - e;
        uint32_t k = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t hval = 1u << (shift - 1u);
        if (rem > hval || (rem == hval && (k & 1u))) k++;
        return (uint16_t)(sign | k);
    }
    uint32_t exp = (absu >> 23) - 112u;
    uint32_t mant = absu & 0x7FFFFFu;
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) m++;
    if (m >= 1024u) { m = 0u; exp++; }
    if (exp >= 31u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | m);
}

static inline float ace_detail_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t ace_detail_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* 打包 int8 点积的所有格语义（C/C++ 通用，供 CPU 内核原语内联使用）。
 * 以 unsigned 中间量累加并末尾重解释为 int：与 GPU dp4a 的 32 位回绕一致，
 * 且与 engine_cpu_isa.c 的 dot4_i8_portable 逐位相同。CPU 内核逐元素调用
 * 不再跨越 ace_core DLL 边界；导出 API ace_cpu_dot4_i8 仍保留供 ISA 分派验证。 */
static inline int ace_detail_dot4_i8(int a, int b, int c) {
    unsigned int s = (unsigned int)c;
    s += (unsigned int)(int)(signed char)(a & 255) *
         (unsigned int)(int)(signed char)(b & 255);
    s += (unsigned int)(int)(signed char)((a >> 8) & 255) *
         (unsigned int)(int)(signed char)((b >> 8) & 255);
    s += (unsigned int)(int)(signed char)((a >> 16) & 255) *
         (unsigned int)(int)(signed char)((b >> 16) & 255);
    s += (unsigned int)(int)(signed char)((a >> 24) & 255) *
         (unsigned int)(int)(signed char)((b >> 24) & 255);
    return (int)s;
}

/* ============================================================================
 * 设备属性
 * ============================================================================ */

/* 设备能力位掩码（OPT-T04/G8）：跨后端统一的硬件能力词汇。
 * 宿主侧经 ace_device_props_t.capabilities 查询；内核侧由后端 JIT 注入
 * ACE_DEVICE_CAPS 与 ACE_HAS_* 便捷宏（见「设备无关架构守卫」一节），
 * 内核按能力位选路，不感知厂商指令名（WMMA/MFMA/XMX/...）。
 * 位定义一旦发布不得复用；新增能力位追加。未探测到的能力一律为 0
 * （保守可归入：宁可走可移植路径）。 */
#define ACE_DEVICE_CAP_MMA_F16   (1ull << 0)  /* 硬件 FP16 矩阵乘累加（Tensor Core / WMMA / MFMA 等） */
#define ACE_DEVICE_CAP_DP4A      (1ull << 1)  /* int8 四字节点积累加指令 */
#define ACE_DEVICE_CAP_FP8       (1ull << 2)  /* 硬件 FP8 矩阵乘累加 */
#define ACE_DEVICE_CAP_XMX       (1ull << 3)  /* Intel 矩阵扩展加速器 */
#define ACE_DEVICE_CAP_VNNI      (1ull << 4)  /* CPU VNNI（int8/bf16 点积，AVX512-VNNI 等） */
#define ACE_DEVICE_CAP_NATIVE_F16 (1ull << 5) /* 硬件原生 FP16 标量/向量算术（非仿真） */

/* 通用设备元信息（跨后端统一命名）。新增字段一律追加在末尾；
 * 数值字段未知时为 0，字符串未知时为空串。 */
typedef struct {
    ace_device_type_t type;
    char name[256];
    char vendor[128];
    size_t total_memory;
    size_t max_threads;              /* 每工作组最大线程数 */
    int compute_units;               /* 计算单元数（SM / CU / 等） */
    size_t max_shared_memory;        /* 每工作组默认共享内存上限（字节）；0=未知 */
    size_t warp_size;                /* 子组/wave 宽度；0=未知，1=无跨线程 shuffle */
    /* ---- 追加的通用设备元信息 ---- */
    char arch[64];                   /* 规范架构标识（如 "gfx906"/"sm_89"/"cpu"），不含厂商特性后缀 */
    int integrated;                  /* 1=与主机共享物理内存（核显/CPU），0=独立设备 */
    int compute_major;               /* 计算能力主版本；0=未定义 */
    int compute_minor;               /* 计算能力次版本；0=未定义 */
    size_t max_shared_memory_optin;  /* 每工作组可扩展（opt-in）共享内存上限；0=同 max_shared_memory */
    size_t max_shared_memory_per_cu; /* 每个计算单元共享内存总量；0=未知 */
    int max_threads_per_cu;          /* 每个计算单元可驻留线程上限；0=未知 */
    size_t l2_cache_size;            /* 末级缓存大小（字节）；0=未知 */
    size_t memory_bus_width;         /* 显存总线位宽（bit）；0=未知 */
    int clock_rate_khz;              /* 计算单元最高时钟（kHz）；0=未知 */
    int pci_domain;                  /* PCI 域号；0=未知 */
    int pci_bus;                     /* PCI 总线号；0=未知 */
    int pci_device;                  /* PCI 设备号；0=未知 */
    uint64_t capabilities;           /* 能力位掩码（ACE_DEVICE_CAP_*）；未探测=0 */
} ace_device_props_t;

/* CPU ISA 能力位（OPT-T09/G9）：框架内部对 CPU 指令集差异的统一词汇。
 * 调用者与内核作者不直接感知 CPU 指令集——框架据此在运行期选择原语实现
 * 并经分派表调用（实现见 engine_cpu_isa.c）；ace_device_props_t.capabilities
 * 中 CPU 设备只报告 ACE_DEVICE_CAP_VNNI 一个跨后端能力位，其余 ISA 细节
 * 不出现在任何调用者可见接口上。位定义一旦发布不得复用；新增位追加。
 * 环境变量 ACE_FORCE_CPU_ISA 可确定性降级（base/avx/avx2/avx512/vnni/all；
 * 只降级、不伪造），用于回归测试与故障定位。 */
#define ACE_CPU_ISA_SSE2    (1ull << 0)  /* x86-64 基线即含 SSE2 */
#define ACE_CPU_ISA_AVX     (1ull << 1)  /* AVX（OS 已使能 XMM/YMM 状态） */
#define ACE_CPU_ISA_AVX2    (1ull << 2)  /* AVX2 */
#define ACE_CPU_ISA_AVX512F (1ull << 3)  /* AVX-512F 基础集 */
#define ACE_CPU_ISA_VNNI    (1ull << 4)  /* AVX-512 VNNI（int8 点积累加） */
#define ACE_CPU_ISA_NEON    (1ull << 5)  /* ARM NEON（ARMv8 基线必含） */
#define ACE_CPU_ISA_FMA     (1ull << 6)  /* x86 FMA3（融合乘加，需要 AVX） */

/* ============================================================================
 * 不透明句柄
 * ============================================================================ */

typedef struct ace_device_* ace_device_t;
typedef struct ace_buffer_* ace_buffer_t;
typedef void* ace_kernel_t;

/* ============================================================================
 * 参数传递设计 - 使用 sizeof() 表示参数大小
 * ============================================================================ */

/* 参数大小规则（size_t，无负值）：
 * - 正数 (>0)：表示标量/结构体参数的字节数，如 sizeof(int)、sizeof(float) 等
 * - ACE_ARG_BUFFER (0)：表示缓冲区 (ace_buffer_t)
 */
#define ACE_ARG_BUFFER  0   /* 缓冲区 */

/* ============================================================================
 * 3D调度配置
 * ============================================================================ */

struct ace_launch_config_ {
    size_t grid[3];     /* 工作组数量 */
    size_t block[3];    /* 每个工作组的线程数 */
    size_t shared_mem;  /* 动态共享内存大小（高级功能，默认0） */
    ace_dtype_t dtype2; /* 第二类型（ACE_KERNEL_MIXED 用；ACE_DTYPE_AUTO 表示跟随 dtype） */
};

typedef struct ace_launch_config_ ace_launch_config_t;

/* 调度配置辅助函数 */
/* 1D 启动配置。block_threads == 0 表示“自动工作组大小”：此时 grid[0] 暂存
 * 元素总数 n，由内核启动层按设备属性（wave 宽度 / 单块与每 CU 线程上限 /
 * 内核是否块级）解析为具体 block/grid，调用方无需了解设备；显式
 * block_threads > 0 保持 ceil(n/block) 语义（ACE_1D_BLOCK 使用此路径）。 */
static inline ace_launch_config_t ace_launch_1d(size_t n, size_t block) {
    ace_launch_config_t cfg = { 
        .grid = { n, 1, 1 }, 
        .block = { block, 1, 1 },
        .shared_mem = 0,
        .dtype2 = ACE_DTYPE_AUTO
    };
    if (block > 0) {
        cfg.grid[0] = (n + block - 1) / block;
    }
    return cfg;
}

static inline ace_launch_config_t ace_launch_2d(size_t nx, size_t ny, size_t bx, size_t by) {
    ace_launch_config_t cfg = { 
        .grid = {(nx + bx - 1) / bx, (ny + by - 1) / by, 1},
        .block = {bx, by, 1},
        .shared_mem = 0,
        .dtype2 = ACE_DTYPE_AUTO
    };
    return cfg;
}

static inline ace_launch_config_t ace_launch_3d(size_t nx, size_t ny, size_t nz,
                                                  size_t bx, size_t by, size_t bz) {
    ace_launch_config_t cfg = { 
        .grid = {(nx + bx - 1) / bx, (ny + by - 1) / by, (nz + bz - 1) / bz},
        .block = {bx, by, bz},
        .shared_mem = 0,
        .dtype2 = ACE_DTYPE_AUTO
    };
    return cfg;
}

/* 简化启动配置：
 * - 推荐用 ACE_1D(n) / ACE_1D_BLOCK(n,b)：只表达问题规模（或显式 block），
 *   grid/block 由框架按设备与内核形态自动选择，调用方无需了解设备或区分后端。
 * - 需要显式 2D/3D grid+block 时再用 ace_launch_2d/ace_launch_3d（高级用法）。
 *   block[0]==0 为自动几何哨兵（框架内部据此自动选 block）。 */
/* 简化启动配置（推荐）：
 * - ACE_1D/ACE_2D/ACE_3D：只表达问题规模，框架按设备自动选择 block/grid（设备无关）。
 * - ACE_1D_BLOCK：显式 block（高级）。
 * - ace_launch_2d/ace_launch_3d：显式 grid+block（高级/特殊布局）。
 * 自动模式下框架会按设备与内核形态选择几何并可自动调优缓存。 */
static inline ace_launch_config_t ace_launch_auto_nd(size_t nx, size_t ny, size_t nz) {
    ace_launch_config_t cfg;
    cfg.grid[0] = nx ? nx : 1; cfg.grid[1] = ny ? ny : 1; cfg.grid[2] = nz ? nz : 1;
    cfg.block[0] = 0;
    cfg.block[1] = (ny > 1 || nz > 1) ? 0 : 1; /* 2D/3D auto sentinel */
    cfg.block[2] = (nz > 1) ? 0 : 1;
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    return cfg;
}
#define ACE_1D(n) ace_launch_1d((size_t)(n), 0)
#define ACE_1D_BLOCK(n, b) ace_launch_1d((size_t)(n), (size_t)(b))
#define ACE_2D(nx, ny) ace_launch_auto_nd((size_t)(nx), (size_t)(ny), 1)
#define ACE_3D(nx, ny, nz) ace_launch_auto_nd((size_t)(nx), (size_t)(ny), (size_t)(nz))

/* 设备能力编译宏规范：GPU 后端按设备实际值注入并参与 JIT 编译，
 * 内核可用 #if ACE_DEVICE_MAX_SHARED_MEMORY >= ... 选择 tile/缓冲形态。
 * CPU 后端为静态编译，这里给出其运行时实际共享内存池大小。
 * ACE_DEVICE_WARP_SIZE 表示内核可依赖的有效 wave 宽度（无跨线程 shuffle
 * 的后端/退化路径为 1），与 ace_device_props_t.warp_size 一致。 */
#ifndef ACE_DEVICE_MAX_SHARED_MEMORY
#define ACE_DEVICE_MAX_SHARED_MEMORY 262144
#endif
#ifndef ACE_DEVICE_MAX_THREADS
#define ACE_DEVICE_MAX_THREADS 256
#endif
/* 每计算单元可驻留线程上限（CUDA/HIP: maxThreadsPerMultiProcessor；
 * Vulkan: 由厂商属性扩展探测；OpenCL 未知时由后端按保守值注入）。
 * 内核可据此推导每个 CU 的常驻 wave 数，做持久化 grid / 寄存器预算。 */
#ifndef ACE_DEVICE_MAX_THREADS_PER_CU
#define ACE_DEVICE_MAX_THREADS_PER_CU ACE_DEVICE_MAX_THREADS
#endif
#ifndef ACE_DEVICE_COMPUTE_UNITS
#define ACE_DEVICE_COMPUTE_UNITS 1
#endif
#ifndef ACE_DEVICE_WARP_SIZE
#define ACE_DEVICE_WARP_SIZE 1
#endif
/* 每 CU 同时驻留的 wave/子组数（= MAX_THREADS_PER_CU / WARP_SIZE，至少 1）。
 * 单行三元式：GLSL 预处理与 C 预处理共同子集。 */
#ifndef ACE_DEVICE_WAVES_PER_CU
#define ACE_DEVICE_WAVES_PER_CU \
    ((ACE_DEVICE_MAX_THREADS_PER_CU) / (ACE_DEVICE_WARP_SIZE) > 0 \
        ? ((ACE_DEVICE_MAX_THREADS_PER_CU) / (ACE_DEVICE_WARP_SIZE)) : 1)
#endif

/* ---- 共享内存容量自适应策略（宿主与内核同源的单一公式） ----
 * 不同设备的每工作组共享内存上限不同，内核不应写死 ACE_SHARED 元素数。
 * ACE_SHARED_ELEMS(bytes_per_item, max_items) 是纯整型常量表达式，按当前
 * 设备能力派生 tile 元素数（恒 >= 1，不产生编译期超限失败）：
 *   raw    = (per_cu > max_shared) ? min(max_shared, per_cu / blocks_per_cu)
 *                                  : max_shared
 *   budget = raw > reserve ? raw - reserve : raw   // 为编译器/驱动保留开销
 *   tile   = min(budget / bytes_per_item, max_items) // max_items==0 表示不限
 * bytes_per_item 是该 tile 内所有 ACE_SHARED 数组的每元素总字节数；
 * max_items 是算法自身上界（如寄存器/循环变量约束），不是设备上限。
 * reserve 留出少量共享内存给静态数组对齐与后端隐式占用（如 NVIDIA OpenCL
 * 的 ptxas 会额外计 16 字节），避免静态 ACE_SHARED 贴顶导致编译失败。
 * 该公式同时用于 CPU/宿主与五端 JIT 前缀，与 ace_shared_plan_1d 恒等。
 * 可在编译时通过 -DACE_SHARED_POLICY_BLOCKS_PER_CU=1 调整目标驻留块数
 * （必须 >= 1；值越小单块可用共享越多、驻留块越少），
 * 或通过 -DACE_SHARED_POLICY_RESERVE=N 调整预留字节数。 */
#ifndef ACE_SHARED_POLICY_BLOCKS_PER_CU
#define ACE_SHARED_POLICY_BLOCKS_PER_CU 2
#endif
#ifndef ACE_SHARED_POLICY_RESERVE
#define ACE_SHARED_POLICY_RESERVE 256
#endif
#ifndef ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU
#define ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU ACE_DEVICE_MAX_SHARED_MEMORY
#endif
/* 每工作组可 opt-in 扩展的共享内存上限（>= MAX_SHARED_MEMORY；设备无扩展能力时相等）。 */
#ifndef ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN
#define ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN ACE_DEVICE_MAX_SHARED_MEMORY
#endif
#define ACE_SHARED_POLICY_BUDGET_RAW(max_shared, per_cu, bpcu) \
    (((per_cu) > (max_shared)) \
        ? (((max_shared) < ((per_cu) / (bpcu))) ? (max_shared) : ((per_cu) / (bpcu))) \
        : (max_shared))
#define ACE_SHARED_POLICY_BUDGET(max_shared, per_cu, bpcu) \
    ((ACE_SHARED_POLICY_BUDGET_RAW(max_shared, per_cu, bpcu) > (ACE_SHARED_POLICY_RESERVE)) \
        ? (ACE_SHARED_POLICY_BUDGET_RAW(max_shared, per_cu, bpcu) - (ACE_SHARED_POLICY_RESERVE)) \
        : (ACE_SHARED_POLICY_BUDGET_RAW(max_shared, per_cu, bpcu)))
#define ACE_SHARED_POLICY_ELEMS(budget, bytes_per_item, max_items) \
    (((max_items) > 0 && ((budget) / (bytes_per_item)) > (max_items)) \
        ? (max_items) \
        : ((((budget) / (bytes_per_item)) > 0) ? ((budget) / (bytes_per_item)) : 1))
#define ACE_SHARED_ELEMS(bytes_per_item, max_items) \
    ACE_SHARED_POLICY_ELEMS( \
        ACE_SHARED_POLICY_BUDGET(ACE_DEVICE_MAX_SHARED_MEMORY, \
                                 ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU, \
                                 ACE_SHARED_POLICY_BLOCKS_PER_CU), \
        (bytes_per_item), (max_items))

/* 宿主侧共享内存规划：tile_elems 与内核 ACE_SHARED_ELEMS(bytes_per_item,
 * max_items) 在当前设备上恒等；cfg 可直接传给 ace_kernel_launch/invoke。
 * 若 bytes_per_item 本身超过设备预算（单个元素都无法驻留）返回
 * ACE_ERROR_NOT_SUPPORTED 并打印诊断，区别于可自适应钳制的正常情形。 */
typedef struct {
    size_t tile_elems;      /* 与 ACE_SHARED_ELEMS 恒等的 tile 元素数 */
    size_t budget_bytes;    /* 当前设备按策略可用的每块共享字节数 */
    size_t block;           /* 建议工作组线程数 */
    size_t grid;            /* 建议网格（grid-stride 友好，>=1） */
    ace_launch_config_t cfg;/* 可直接用于启动的配置 */
} ace_shared_plan_t;

/* ============================================================================
 * 设备无关架构守卫（OPT-C04：JIT 期架构特化）
 * ============================================================================
 * 框架把目标设备的规范架构（props.arch / 计算能力）映射为统一的中立分层，
 * GPU 后端在 JIT 翻译内核源码时注入 ACE_DEVICE_ARCH_TIER 及下列守卫宏：
 *     ACE_ARCH_IS(x)        —— 目标设备分层恰为 x
 *     ACE_ARCH_AT_LEAST(x)  —— 目标设备分层不低于 x
 *     ACE_WAVE_SIZE         —— 设备 wave/子组宽度（同 ACE_DEVICE_WARP_SIZE）
 * 内核源码只允许按分层选路，不得出现厂商架构名（__CUDA_ARCH__、gfxXXX 等），
 * 同一份源码在五个后端获得正确特化；新增设备只需更新框架内部映射表
 * （ace_backend_api.h 的 ace_arch_tier_for），内核零改动。
 * CPU 后端为静态编译：默认 BASE 分层、wave=1（与 ace::cpu::k_wave_size() 一致）。 */
#define ACE_ARCH_TIER_UNKNOWN  0  /* 未能识别（不特化，走可移植路径） */
#define ACE_ARCH_TIER_BASE     1  /* 基线算力：无专用矩阵硬件（CPU / 老代 GPU） */
#define ACE_ARCH_TIER_MODERN   2  /* 现代 GPU：硬件 FP16 / 宽子组等主流能力 */
#define ACE_ARCH_TIER_ADVANCED 3  /* 先进 GPU：张量核心 / 矩阵加速指令 */

#ifndef ACE_DEVICE_ARCH_TIER
#define ACE_DEVICE_ARCH_TIER ACE_ARCH_TIER_BASE
#endif
/* 三元式而非裸比较：GLSL 中比较结果是 bool，不能隐式赋给 int */
#ifndef ACE_ARCH_IS
#define ACE_ARCH_IS(x) ((ACE_DEVICE_ARCH_TIER == (x)) ? 1 : 0)
#endif
#ifndef ACE_ARCH_AT_LEAST
#define ACE_ARCH_AT_LEAST(x) ((ACE_DEVICE_ARCH_TIER >= (x)) ? 1 : 0)
#endif
#ifndef ACE_WAVE_SIZE
#define ACE_WAVE_SIZE ACE_DEVICE_WARP_SIZE
#endif

/* 编译期调优参数（内核作者可用的设备无关自由度）：
 * 内核中用 ACE_TILE / ACE_UNROLL 作为编译期整数常量（例如分块行数、循环展开
 * 因子）；未启用/未调优时缺省为 1，语义始终正确。GPU 后端由框架按设备画像
 * 与形状自动搜索并覆写为实测最优值（逐位一致且 ≥3% 增益才采纳），CPU 后端
 * 静态编译固定为 1；显式 ace_compile_config_t 始终优先。 */
#ifndef ACE_TILE
#define ACE_TILE 1
#endif
#ifndef ACE_UNROLL
#define ACE_UNROLL 1
#endif
/* 设备无关的向量访存宽度（OPT-C12）：内核用 ACE_VEC_WIDTH 与
 * ACE_VEC_LOAD/ACE_VEC_STORE 表达向量并行自由度；默认 1（纯标量语义，
 * 恒正确），GPU 后端由框架按设备画像与逐位一致门禁自动搜索 1/2/4，
 * CPU 后端静态编译恒为 1（由编译器自动向量化）。 */
#ifndef ACE_VEC_WIDTH
#define ACE_VEC_WIDTH 1
#endif
#ifndef ACE_DYN_SHARED_BYTES
#define ACE_DYN_SHARED_BYTES 4096
#endif
#ifndef ACE_DYN_SHARED_ELEMS
#define ACE_DYN_SHARED_ELEMS 1024
#endif

/* 设备无关的向量访存宏（p 为 float* / const float* FP32 缓冲，base 为起始
 * 元素索引，n 为元素总数，vals 为宏声明的 float[ACE_VEC_WIDTH] 局部数组）：
 *   ACE_VEC_LOAD(p, base, n, vals)   加载 base..base+W-1（越界分量填 0）
 *   ACE_VEC_STORE(p, base, n, vals)  写回 base..base+W-1（越界分量不写）
 * 五端标量语义完全一致；GPU 后端在对齐且完全在界内时走原生 64/128-bit
 * 向量访存，CPU 端由编译器自动向量化。内核作者无需感知设备向量宽度。 */
#define ACE_VEC_LOAD(p, base, n, vals) \
    float vals[ACE_VEC_WIDTH]; \
    do { int _acevb = (int)(base); int _acevn = (int)(n); \
         for (int _acevl = 0; _acevl < ACE_VEC_WIDTH; ++_acevl) \
             vals[_acevl] = (_acevb + _acevl < _acevn) ? (float)((p)[_acevb + _acevl]) : 0.0f; \
    } while (0)
#define ACE_VEC_STORE(p, base, n, vals) \
    do { int _acevb = (int)(base); int _acevn = (int)(n); \
         for (int _acevl = 0; _acevl < ACE_VEC_WIDTH; ++_acevl) \
             if (_acevb + _acevl < _acevn) (p)[_acevb + _acevl] = (float)(vals[_acevl]); \
    } while (0)

/* 能力位掩码默认值（OPT-T04）：CPU 静态路径编译期未知任何硬件矩阵/点积
 * 能力，全部为 0（内核走可移植路径）；GPU 后端 JIT 时注入实际值。
 * ACE_HAS_* 与 ace_backend_api.h 前奏中的定义保持一致。 */
#ifndef ACE_DEVICE_CAPS
#define ACE_DEVICE_CAPS 0u
#endif
/* 全部已定义能力位的合集（6 位全 1）：内核内做位段探测时用。
 * 注意 GLSL 预处理受限（无续行、表达式受限），须为单行简单常量；
 * 新增能力位时同步更新 src/ace_backend_api.h 前奏中的同值定义 */
#ifndef ACE_DEVICE_CAP_ALL
#define ACE_DEVICE_CAP_ALL 63u
#endif
#ifndef ACE_HAS_MMA_F16
#define ACE_HAS_MMA_F16    0
#endif
#ifndef ACE_HAS_DP4A
#define ACE_HAS_DP4A       0
#endif
#ifndef ACE_HAS_FP8
#define ACE_HAS_FP8        0
#endif
#ifndef ACE_HAS_XMX
#define ACE_HAS_XMX        0
#endif
#ifndef ACE_HAS_VNNI
#define ACE_HAS_VNNI       0
#endif
#ifndef ACE_HAS_NATIVE_F16
#define ACE_HAS_NATIVE_F16 0
#endif

/* ============================================================================
 * 可移植循环展开注解
 * ============================================================================
 * ACE_LOOP_UNROLL / ACE_LOOP_UNROLL_N(n) 放在 for/while 语句之前，提示后端
 * 展开紧随其后的循环；只影响优化，不改变语义，也不改变程序可观察结果。
 * 写法：
 *     ACE_LOOP_UNROLL
 *     for (int k = 0; k < 8; ++k) { ... }
 *     ACE_LOOP_UNROLL_N(4)
 *     for (int k = 0; k < 8; ++k) { ... }
 * 各后端：CPU（Clang/GCC pragma）、HIP/CUDA（unroll pragma）、OpenCL（Clang
 * 编译器展开，其余编译器忽略）、Vulkan（GLSL 无对应指令，翻译时删除，
 * 交由着色器编译器自动优化）。n 须为编译期非负整数常量；1 表示不展开。
 */
#ifndef ACE_LOOP_UNROLL
#if defined(__clang__) || defined(__CUDACC__)
#define _ACE_LOOP_PRAGMA_IMPL(x) _Pragma(#x)
#define ACE_LOOP_UNROLL _ACE_LOOP_PRAGMA_IMPL(unroll)
#define ACE_LOOP_UNROLL_N(n) _ACE_LOOP_PRAGMA_IMPL(unroll n)
#elif defined(_MSC_VER)
#define ACE_LOOP_UNROLL
#define ACE_LOOP_UNROLL_N(n)
#elif defined(__GNUC__) && (__GNUC__ >= 8)
#define _ACE_LOOP_PRAGMA_IMPL(x) _Pragma(#x)
/* GCC 的 loop pragma 必须带次数；完整展开提示退化为 16 次上限 */
#define ACE_LOOP_UNROLL _ACE_LOOP_PRAGMA_IMPL(GCC unroll 16)
#define ACE_LOOP_UNROLL_N(n) _ACE_LOOP_PRAGMA_IMPL(GCC unroll n)
#else
#define ACE_LOOP_UNROLL
#define ACE_LOOP_UNROLL_N(n)
#endif
#endif

/* ============================================================================
 * 内核定义宏
 * ============================================================================ */

#ifdef __cplusplus

} /* 暂时结束顶部 extern "C"，使 CPU 原语命名空间具备 C++ 链接 */

/* CPU 设备库全局原语环境：ACE_DEVICE_LIB 展开的 helper 不在内核类作用域内，
 * 通过 namespace ace::cpu 提供与内核类成员一致的 k_* 原语、原子操作、warp 与线程索引。
 * GPU 侧这些原语由各后端翻译前缀全局注入，语义保持一致。
 * 注意（OPT-B17）：CPU 侧 ace::cpu::GID/LID/BID 等线程坐标镜像只在逐元素线程入口
 * （阻塞内核/工作组路径）逐元素同步；1D 区间快速路径为了自动向量化不再逐元素写
 * thread_local。设备库 helper 需要坐标时应通过参数显式传入（跨后端可移植写法）。 */
extern "C" {
ACE_API void ace_cpu_barrier(void);
ACE_API void ace_cpu_shared_begin(void* base, size_t capacity);
ACE_API void* ace_cpu_shared_alloc(size_t bytes);
ACE_API void ace_cpu_shared_reset_overflow(void);
ACE_API int ace_cpu_shared_overflow(void);
typedef void (*ace_cpu_combine_fn)(void* dst, const void* src);
ACE_API void ace_cpu_block_reduce(const void* val, void* work, int lid, int bsize,
                                  size_t elem_size, ace_cpu_combine_fn combine);
ACE_API void ace_cpu_block_scan(const void* val, void* work, int lid, int bsize,
                                size_t elem_size, ace_cpu_combine_fn combine);
ACE_API int ace_cpu_dot4_i8(int a, int b, int c);
ACE_API void ace_cpu_threadfence(void);
ACE_API unsigned long long ace_cpu_clock_ns(void);
ACE_API void ace_cpu_mma_f16_16x32x16(float* d, const unsigned int* a, int lda,
                                      const unsigned int* b, int ldb);
ACE_API int ace_cpu_atomic_add_i32(int* p, int v);
ACE_API long long ace_cpu_atomic_add_i64(long long* p, long long v);
ACE_API float ace_cpu_atomic_add_f32(float* p, float v);
ACE_API double ace_cpu_atomic_add_f64(double* p, double v);
ACE_API int ace_cpu_atomic_max_i32(int* p, int v);
ACE_API int ace_cpu_atomic_min_i32(int* p, int v);
ACE_API int ace_cpu_atomic_cas_i32(int* p, int expected, int val);
ACE_API int ace_cpu_atomic_xchg_i32(int* p, int v);
ACE_API int ace_cpu_atomic_inc_i32(int* p);
ACE_API int ace_cpu_atomic_dec_i32(int* p);
ACE_API int ace_cpu_atomic_or_i32(int* p, int v);
ACE_API int ace_cpu_atomic_and_i32(int* p, int v);
ACE_API int ace_cpu_atomic_xor_i32(int* p, int v);
/* CPU ISA 运行期能力探测（OPT-T09/G9）：框架内部消费（分派表/能力上报），
 * 调用者无需感知 CPU 指令集差异。ACE_FORCE_CPU_ISA 可确定性降级。 */
ACE_API uint64_t ace_cpu_isa_caps(void);

/* 融合乘加：支持 FMA3 的 x86 走硬件指令，其余平台或 ACE_FORCE_CPU_ISA 降级到软件回退。
 * 两者均为 IEEE-754 单次舍入，有限/次正规/Inf 输入逐位一致；硬件能力只查询一次
 * 并缓存在本 TU 静态变量中，不增加内核循环里的跨 DLL 调用。
 * 软件回退用 double 中间量而非 std::fma：float×float 的乘积在 double 中精确（24+24 ≤ 53 位），
 * 加 c 后一次舍入回 float 即得单次舍入结果。实测 MinGW/UCRT 的 libm fmaf 与硬件 FMA
 * 有约 23% 的位差异（并非正确舍入），直接依赖 std::fma 会破坏 ISA 分级间逐位一致契约。 */
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("fma")))
inline float ace_detail_fma_hw(float x, float y, float z) { return std::fma(x, y, z); }
#endif
inline float ace_detail_fma(float a, float b, float c) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    /* 平凡零初始化的静态缓存：避免 magic static 引入 libc++ 线程守卫依赖；
     * 多线程同时写入的值恒相同，故 benign race 无害。 */
    static int hw_ok = -1;
    int use_hw = __atomic_load_n(&hw_ok, __ATOMIC_RELAXED);
    if (use_hw < 0) {
        use_hw = (ace_cpu_isa_caps() & ACE_CPU_ISA_FMA) != 0;
        __atomic_store_n(&hw_ok, use_hw, __ATOMIC_RELAXED);
    }
    if (use_hw) return ace_detail_fma_hw(a, b, c);
#endif
    return (float)((double)a * (double)b + (double)c);
}
}
/* OPT-B17：CPU 内核 ISA 多版本编译开关。GCC 与 Clang 的 x86-64 上为每个
 * ACE_KERNEL 额外生成一份 AVX2+FMA 特化版本，运行期按 ace_cpu_isa_caps() 选择；
 * 其它编译器/架构只生成基线版本（语义一致，仅少了 ISA 特化指令）。 */
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#define ACE_CPU_HAVE_AVX2_TIER 1
#define ACE_CPU_AVX2_TIER_GCC 1
#elif defined(__clang__) && defined(__x86_64__)
#define ACE_CPU_HAVE_AVX2_TIER 1
#define ACE_CPU_AVX2_TIER_CLANG 1
#endif

namespace ace { namespace cpu {
inline thread_local int GID = 0, GID_X = 0, GID_Y = 0, GID_Z = 0;
inline thread_local int LID = 0, LID_X = 0, LID_Y = 0, LID_Z = 0;
inline thread_local int BID = 0, BID_X = 0, BID_Y = 0, BID_Z = 0;
inline thread_local int BSIZE = 1, BSIZE_X = 1, BSIZE_Y = 1, BSIZE_Z = 1;
inline thread_local int NBLOCKS = 1, GRID_X = 1, GRID_Y = 1, GRID_Z = 1;
/* 运行期选择是否走 AVX2+FMA 特化内核版本（OPT-B17）。ACE_FORCE_CPU_ISA=base/avx
 * 等降级覆盖会使其返回 false，供 A/B 位等价门禁使用。 */
inline bool use_avx2_tier() {
#if defined(ACE_CPU_HAVE_AVX2_TIER)
    static int ok = -1;
    int v = __atomic_load_n(&ok, __ATOMIC_RELAXED);
    if (v < 0) {
        v = ((ace_cpu_isa_caps() & (ACE_CPU_ISA_AVX2 | ACE_CPU_ISA_FMA)) ==
             (ACE_CPU_ISA_AVX2 | ACE_CPU_ISA_FMA)) ? 1 : 0;
        __atomic_store_n(&ok, v, __ATOMIC_RELAXED);
    }
    return v != 0;
#else
    return false;
#endif
}
inline void BARRIER() { ace_cpu_barrier(); }
template<typename A, typename B> inline auto kadd(A a, B b) -> decltype(a + b) { return a + b; }
template<typename A, typename B> inline auto ksub(A a, B b) -> decltype(a - b) { return a - b; }
template<typename A, typename B> inline auto kmul(A a, B b) -> decltype(a * b) { return a * b; }
template<typename A, typename B> inline auto kdiv(A a, B b) -> decltype(a / b) { return a / b; }
template<typename A, typename B> inline bool klt(A a, B b) { return a < b; }
template<typename A, typename B> inline bool kle(A a, B b) { return a <= b; }
template<typename A, typename B> inline bool kgt(A a, B b) { return a > b; }
template<typename A, typename B> inline bool kge(A a, B b) { return a >= b; }
template<typename A, typename B> inline bool keq(A a, B b) { return a == b; }
template<typename A, typename B> inline bool kne(A a, B b) { return a != b; }
inline float kexp(float x) { return std::exp(x); }
inline float ksqrt(float x) { return std::sqrt(x); }
inline float krsqrt(float x) { return 1.0f / std::sqrt(x); }
inline float ktanh(float x) { return std::tanh(x); }
inline float klog(float x) { return std::log(x); }
inline float kpow(float x, float y) { return std::pow(x, y); }
inline float kabs(float x) { return std::fabs(x); }
inline float kmax(float a, float b) { return a > b ? a : b; }
inline float kmin(float a, float b) { return a < b ? a : b; }
inline int atomic_add(int* p, int v) { return ace_cpu_atomic_add_i32(p, v); }
inline long long atomic_add(long long* p, long long v) { return ace_cpu_atomic_add_i64(p, v); }
inline float atomic_add(float* p, float v) { return ace_cpu_atomic_add_f32(p, v); }
inline double atomic_add(double* p, double v) { return ace_cpu_atomic_add_f64(p, v); }
inline int atomic_max(int* p, int v) { return ace_cpu_atomic_max_i32(p, v); }
inline int atomic_min(int* p, int v) { return ace_cpu_atomic_min_i32(p, v); }
inline int atomic_cas(int* p, int expected, int val) { return ace_cpu_atomic_cas_i32(p, expected, val); }
inline int atomic_xchg(int* p, int v) { return ace_cpu_atomic_xchg_i32(p, v); }
inline int atomic_inc(int* p) { return ace_cpu_atomic_inc_i32(p); }
inline int atomic_dec(int* p) { return ace_cpu_atomic_dec_i32(p); }
inline int atomic_or(int* p, int v) { return ace_cpu_atomic_or_i32(p, v); }
inline unsigned int atomic_or(unsigned int* p, unsigned int v) { return (unsigned int)ace_cpu_atomic_or_i32((int*)p, (int)v); }
inline int atomic_and(int* p, int v) { return ace_cpu_atomic_and_i32(p, v); }
inline unsigned int atomic_and(unsigned int* p, unsigned int v) { return (unsigned int)ace_cpu_atomic_and_i32((int*)p, (int)v); }
inline int atomic_xor(int* p, int v) { return ace_cpu_atomic_xor_i32(p, v); }
inline unsigned int atomic_xor(unsigned int* p, unsigned int v) { return (unsigned int)ace_cpu_atomic_xor_i32((int*)p, (int)v); }
inline int k_wave_size() { return 1; }
inline int k_lane_id() { return 0; }
inline int k_wave_active_mask() { return 1; }
template<typename X> inline X k_shuffle(X v, int) { return v; }
template<typename X> inline X k_shuffle_up(X v, int) { return v; }
template<typename X> inline X k_shuffle_down(X v, int) { return v; }
template<typename X> inline X k_shuffle_xor(X v, int) { return v; }
template<typename X> inline X k_shuffle_w(X v, int, int) { return v; }
template<typename X> inline X k_shuffle_up_w(X v, int, int) { return v; }
template<typename X> inline X k_shuffle_down_w(X v, int, int) { return v; }
template<typename X> inline X k_shuffle_xor_w(X v, int, int) { return v; }
template<typename X> inline X k_subgroup_reduce_sum(X v, int) { return v; }
template<typename X> inline X k_subgroup_reduce_max(X v, int) { return v; }
template<typename X> inline X k_subgroup_reduce_min(X v, int) { return v; }
inline unsigned int k_ballot(bool pred) { return pred ? 1u : 0u; }
template<typename X> inline X k_vsum4(X* p, int i) {
    int b = i * 4; return p[b] + p[b + 1] + p[b + 2] + p[b + 3]; }
template<typename X> inline X k_vdot4(X* p, int i, X a, X b, X c, X d) {
    int o = i * 4; return p[o] * a + p[o + 1] * b + p[o + 2] * c + p[o + 3] * d; }
template<typename X> inline void k_vfill4(X* p, int i, X v) {
    int o = i * 4; p[o] = v; p[o + 1] = v; p[o + 2] = v; p[o + 3] = v; }
template<typename X> inline void k_vload4f(const X* p, int i, float& a, float& b, float& c, float& d) {
    const float* q = (const float*)p + i * 4; a = q[0]; b = q[1]; c = q[2]; d = q[3]; }
template<typename X> inline void k_vstore4f(X* p, int i, float a, float b, float c, float d) {
    float* q = (float*)p + i * 4; q[0] = a; q[1] = b; q[2] = c; q[3] = d; }
template<typename X> inline void k_vload4u(const X* p, int i, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) {
    const unsigned int* q = (const unsigned int*)p + i * 4; a = q[0]; b = q[1]; c = q[2]; d = q[3]; }
template<typename X> inline void k_vstore4u(X* p, int i, unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    unsigned int* q = (unsigned int*)p + i * 4; q[0] = a; q[1] = b; q[2] = c; q[3] = d; }
template<typename X> inline void k_vload4f_a(const X* p, int i, float& a, float& b, float& c, float& d) {
    k_vload4f(p, i, a, b, c, d); }
template<typename X> inline void k_vstore4f_a(X* p, int i, float a, float b, float c, float d) {
    k_vstore4f(p, i, a, b, c, d); }
template<typename X> inline void k_vload4u_a(const X* p, int i, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) {
    k_vload4u(p, i, a, b, c, d); }
template<typename X> inline void k_vstore4u_a(X* p, int i, unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    k_vstore4u(p, i, a, b, c, d); }
inline int k_vdot4_i8(unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
                      unsigned int b0, unsigned int b1, unsigned int b2, unsigned int b3) {
    return ace_detail_dot4_i8((int)a0, (int)b0,
           ace_detail_dot4_i8((int)a1, (int)b1,
           ace_detail_dot4_i8((int)a2, (int)b2, ace_detail_dot4_i8((int)a3, (int)b3, 0)))); }
inline void k_f16x2_to_f32(unsigned int h2, float& a, float& b) {
    a = ace_detail_f16_to_f32((unsigned short)(h2 & 0xFFFFu));
    b = ace_detail_f16_to_f32((unsigned short)((h2 >> 16) & 0xFFFFu)); }
inline float k_f16x2_dot(unsigned int h2a, unsigned int h2b, float c) {
    float a0, a1, b0, b1;
    k_f16x2_to_f32(h2a, a0, a1);
    k_f16x2_to_f32(h2b, b0, b1);
    return c + a0 * b0 + a1 * b1; }
inline void k_mma_f16_16x32x16(float* d, const unsigned int* a, int lda,
                               const unsigned int* b, int ldb) {
    ace_cpu_mma_f16_16x32x16(d, a, lda, b, ldb); }
inline void k_bf16x2_to_f32(unsigned int h2, float& a, float& b) {
    a = ace_detail_bf16_to_f32((unsigned short)(h2 & 0xFFFFu));
    b = ace_detail_bf16_to_f32((unsigned short)((h2 >> 16) & 0xFFFFu)); }
inline int k_dot4_i8(int a, int b, int c) { return ace_detail_dot4_i8(a, b, c); }
inline float k_f16_to_f32(unsigned short h) { return ace_detail_f16_to_f32(h); }
inline unsigned short k_f32_to_f16(float f) { return ace_detail_f32_to_f16(f); }
inline float k_bf16_to_f32(unsigned short h) { return ace_detail_bf16_to_f32(h); }
inline unsigned short k_f32_to_bf16(float f) { return ace_detail_f32_to_bf16(f); }
/* FP32 <-> u32 纯位重解释：保留 NaN payload / sNaN / ±0 / 次正规数，不做任何规范化。
 * 刻意以 C++20 std::bit_cast 内联实现而非走 engine_primitives.c + ACE_API：
 * 一是 std::bit_cast 无运行时开销、不引入 ace_core 链接依赖；
 * 二是下沉到 C 源文件 engine_primitives.c 后无法直接使用 std::bit_cast，
 *   而 union 类型双关在 C++ 中属于未定义行为。 */
static_assert(sizeof(float) == sizeof(unsigned int), "k_f32_to_u32_bits requires 32-bit float/uint");
inline unsigned int k_f32_to_u32_bits(float f) { return std::bit_cast<unsigned int>(f); }
inline float k_u32_to_f32_bits(unsigned int u) { return std::bit_cast<float>(u); }
inline float k_fma(float a, float b, float c) { return ace_detail_fma(a, b, c); }
template<typename X> inline X k_ldg(const X* p, int i) { return p[i]; }
/* OPT-M04/M05 CPU 静态路径：与 GPU JIT 前奏同名原语语义一致。
 * CPU 无缓存策略加载提示与预取指令，按文档退化为普通访问 / no-op；
 * swizzle/padding 助手为纯索引算术，与设备侧定义逐位一致。 */
template<typename X> inline X k_nt_load(const X* p, int i) { return p[i]; }
inline void k_prefetch(const void* p) { (void)p; }
inline int k_swizzle_xor(int i, int s) {
    return (int)((unsigned)i ^ ((unsigned)i >> s)); }
inline int k_lds_pad(int row, int stride, int pad) { return row * (stride + pad); }
template<typename X> inline X k_warp_reduce_sum(X v) { return v; }
template<typename X> inline X k_warp_reduce_max(X v) { return v; }
template<typename X> inline X k_warp_reduce_min(X v) { return v; }
inline void k_syncwarp() {}
inline void k_threadfence() { ace_cpu_threadfence(); }
inline void k_threadfence_system() { ace_cpu_threadfence(); }
inline unsigned long long k_clock_ns() { return ace_cpu_clock_ns(); }
template<typename X> inline void k_reduce_sum(X v, X* work) {
    ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X),
        [](void* a, const void* b) { *(X*)a = *(X*)a + *(const X*)b; }); }
template<typename X> inline void k_reduce_max(X v, X* work) {
    ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X),
        [](void* a, const void* b) { if (*(X*)a < *(const X*)b) *(X*)a = *(const X*)b; }); }
template<typename X> inline void k_reduce_min(X v, X* work) {
    ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X),
        [](void* a, const void* b) { if (*(const X*)b < *(const X*)a) *(X*)a = *(const X*)b; }); }
template<typename X> inline void k_prefix_scan(X v, X* work) {
    ace_cpu_block_scan((const void*)&v, (void*)work, LID, BSIZE, sizeof(X),
        [](void* a, const void* b) { *(X*)a = *(X*)a + *(const X*)b; }); }
} }

extern "C" {

/* CPU 内核类模板内的内核符号定义。
 * OPT-B17：线程坐标（GID/LID/BID/BSIZE/NBLOCKS/GRID_*）是**实例成员**而非
 * thread_local 静态成员：区间执行体在栈上构造本线程私有的内核对象，内核体
 * 内联后坐标读可被优化为寄存器/归纳变量，逐元素状态写回从热循环消失，
 * 从而允许编译器自动向量化（基线 SSE2 与 AVX2+FMA 特化版本均生效）。
 * FMA_EXPR 为 k_fma 的实现表达式：基线版本走运行期 FMA3 分派（ace_detail_fma），
 * AVX2+FMA 特化版本直接由编译器生成硬件 FMA 指令。 */
#define _ACE_CPU_KERNEL_MEMBERS_IMPL(FMA_EXPR) \
    int GID = 0, GID_X = 0, GID_Y = 0, GID_Z = 0; \
    int LID = 0, LID_X = 0, LID_Y = 0, LID_Z = 0; \
    int BID = 0, BID_X = 0, BID_Y = 0, BID_Z = 0; \
    int BSIZE = 1, BSIZE_X = 1, BSIZE_Y = 1, BSIZE_Z = 1; \
    int NBLOCKS = 1, GRID_X = 1, GRID_Y = 1, GRID_Z = 1; \
    void BARRIER() { ace_cpu_barrier(); } \
    ACE_T K_ZERO = ACE_T(0), K_ONE = ACE_T(1), K_NEG_ONE = ACE_T(-1); \
    template<typename A, typename B> \
    static auto kadd(A a, B b) -> decltype(a + b) { return a + b; } \
    template<typename A, typename B> \
    static auto ksub(A a, B b) -> decltype(a - b) { return a - b; } \
    template<typename A, typename B> \
    static auto kmul(A a, B b) -> decltype(a * b) { return a * b; } \
    template<typename A, typename B> \
    static auto kdiv(A a, B b) -> decltype(a / b) { return a / b; } \
    template<typename A, typename B> \
    static bool klt(A a, B b) { return a < b; } \
    template<typename A, typename B> \
    static bool kle(A a, B b) { return a <= b; } \
    template<typename A, typename B> \
    static bool kgt(A a, B b) { return a > b; } \
    template<typename A, typename B> \
    static bool kge(A a, B b) { return a >= b; } \
    template<typename A, typename B> \
    static bool keq(A a, B b) { return a == b; } \
    template<typename A, typename B> \
    static bool kne(A a, B b) { return a != b; } \
    template<typename X> static double exp(X x) { return std::exp((double)x); } \
    template<typename X> static double sqrt(X x) { return std::sqrt((double)x); } \
    template<typename X> static double fabs(X x) { return std::fabs((double)x); } \
    template<typename X> static double sin(X x) { return std::sin((double)x); } \
    template<typename X> static double cos(X x) { return std::cos((double)x); } \
    template<typename X> static double tanh(X x) { return std::tanh((double)x); } \
    template<typename X> static double log(X x) { return std::log((double)x); } \
    template<typename X, typename Y> static double pow(X x, Y y) { return std::pow((double)x, (double)y); } \
    template<typename X> static float k_to_float(X x) { return (float)x; } \
    template<typename X> static ACE_T k_from_float(X x) { return ACE_T((float)x); } \
    /* ACE_T2 为双类型内核的第二类型别名（单类型内核恒等于 ACE_T）；转换辅助供混合精度内核使用 */ \
    template<typename X> static float k_to_float2(X x) { return (float)x; } \
    template<typename X> static ACE_T2 k_from_float2(X x) { return ACE_T2((float)x); } \
    static float kexp(float x) { return std::exp(x); } \
    static float ksqrt(float x) { return std::sqrt(x); } \
    static float krsqrt(float x) { return 1.0f / std::sqrt(x); } \
    static float ktanh(float x) { return std::tanh(x); } \
    static float klog(float x) { return std::log(x); } \
    static float kpow(float x, float y) { return std::pow(x, y); } \
    static float kabs(float x) { return std::fabs(x); } \
    static float kmax(float a, float b) { return a > b ? a : b; } \
    static float kmin(float a, float b) { return a < b ? a : b; } \
    /* ---- 原子操作（CPU 真并发语义：由 ace_core 内置实现，头文件仅薄转发） ---- */ \
    static int atomic_add(int* p, int v) { return ace_cpu_atomic_add_i32(p, v); } \
    static long long atomic_add(long long* p, long long v) { return ace_cpu_atomic_add_i64(p, v); } \
    static float atomic_add(float* p, float v) { return ace_cpu_atomic_add_f32(p, v); } \
    static double atomic_add(double* p, double v) { return ace_cpu_atomic_add_f64(p, v); } \
    static int atomic_max(int* p, int v) { return ace_cpu_atomic_max_i32(p, v); } \
    static int atomic_min(int* p, int v) { return ace_cpu_atomic_min_i32(p, v); } \
    static int atomic_cas(int* p, int expected, int val) { return ace_cpu_atomic_cas_i32(p, expected, val); } \
    static int atomic_xchg(int* p, int v) { return ace_cpu_atomic_xchg_i32(p, v); } \
    static int atomic_inc(int* p) { return ace_cpu_atomic_inc_i32(p); } \
    static int atomic_dec(int* p) { return ace_cpu_atomic_dec_i32(p); } \
    static int atomic_or(int* p, int v) { return ace_cpu_atomic_or_i32(p, v); } \
    static unsigned int atomic_or(unsigned int* p, unsigned int v) { return (unsigned int)ace_cpu_atomic_or_i32((int*)p, (int)v); } \
    static int atomic_and(int* p, int v) { return ace_cpu_atomic_and_i32(p, v); } \
    static unsigned int atomic_and(unsigned int* p, unsigned int v) { return (unsigned int)ace_cpu_atomic_and_i32((int*)p, (int)v); } \
    static int atomic_xor(int* p, int v) { return ace_cpu_atomic_xor_i32(p, v); } \
    static unsigned int atomic_xor(unsigned int* p, unsigned int v) { return (unsigned int)ace_cpu_atomic_xor_i32((int*)p, (int)v); } \
    /* ---- warp/subgroup 原语（CPU 语义：单线程模拟，shuffle 返回自身，ballot 仅本 lane 位） ---- */ \
    static int k_wave_size() { return 1; } \
    static int k_lane_id() { return 0; } \
    static int k_wave_active_mask() { return 1; } \
    template<typename X> static X k_shuffle(X v, int lane) { (void)lane; return v; } \
    template<typename X> static X k_shuffle_up(X v, int delta) { (void)delta; return v; } \
    template<typename X> static X k_shuffle_down(X v, int delta) { (void)delta; return v; } \
    template<typename X> static X k_shuffle_xor(X v, int mask) { (void)mask; return v; } \
    /* 固定宽度 subgroup 原语：CPU 参考语义为单 lane（width=1），shuffle 恒等 */ \
    template<typename X> static X k_shuffle_w(X v, int lane, int width) { (void)lane; (void)width; return v; } \
    template<typename X> static X k_shuffle_up_w(X v, int delta, int width) { (void)delta; (void)width; return v; } \
    template<typename X> static X k_shuffle_down_w(X v, int delta, int width) { (void)delta; (void)width; return v; } \
    template<typename X> static X k_shuffle_xor_w(X v, int mask, int width) { (void)mask; (void)width; return v; } \
    template<typename X> static X k_subgroup_reduce_sum(X v, int width) { (void)width; return v; } \
    template<typename X> static X k_subgroup_reduce_max(X v, int width) { (void)width; return v; } \
    template<typename X> static X k_subgroup_reduce_min(X v, int width) { (void)width; return v; } \
    static unsigned int k_ballot(bool pred) { return pred ? 1u : 0u; } \
    /* ---- 向量访存辅助（CPU 参考语义：连续 4 分量块访问） ---- */ \
    template<typename X> static X k_vsum4(X* p, int i) { \
        int b = i * 4; return p[b] + p[b+1] + p[b+2] + p[b+3]; } \
    template<typename X> static X k_vdot4(X* p, int i, X a, X b, X c, X d) { \
        int o = i * 4; return p[o]*a + p[o+1]*b + p[o+2]*c + p[o+3]*d; } \
    template<typename X> static void k_vfill4(X* p, int i, X v) { \
        int o = i * 4; p[o] = v; p[o+1] = v; p[o+2] = v; p[o+3] = v; } \
    /* ---- 128-bit 向量访存与打包运算（五端统一调用形式；CPU 参考语义） ---- */ \
    template<typename X> static void k_vload4f(const X* p, int i, float& a, float& b, float& c, float& d) { \
        const float* q = (const float*)(p) + i * 4; a = q[0]; b = q[1]; c = q[2]; d = q[3]; } \
    template<typename X> static void k_vstore4f(X* p, int i, float a, float b, float c, float d) { \
        float* q = (float*)(p) + i * 4; q[0] = a; q[1] = b; q[2] = c; q[3] = d; } \
    template<typename X> static void k_vload4u(const X* p, int i, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) { \
        const unsigned int* q = (const unsigned int*)(p) + i * 4; a = q[0]; b = q[1]; c = q[2]; d = q[3]; } \
    template<typename X> static void k_vstore4u(X* p, int i, unsigned int a, unsigned int b, unsigned int c, unsigned int d) { \
        unsigned int* q = (unsigned int*)(p) + i * 4; q[0] = a; q[1] = b; q[2] = c; q[3] = d; } \
    /* 调用方保证 16 字节对齐的向量访存（GPU 端直接 128-bit 访存，无对齐分支） */ \
    template<typename X> static void k_vload4f_a(const X* p, int i, float& a, float& b, float& c, float& d) { \
        k_vload4f(p, i, a, b, c, d); } \
    template<typename X> static void k_vstore4f_a(X* p, int i, float a, float b, float c, float d) { \
        k_vstore4f(p, i, a, b, c, d); } \
    template<typename X> static void k_vload4u_a(const X* p, int i, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) { \
        k_vload4u(p, i, a, b, c, d); } \
    template<typename X> static void k_vstore4u_a(X* p, int i, unsigned int a, unsigned int b, unsigned int c, unsigned int d) { \
        k_vstore4u(p, i, a, b, c, d); } \
    static int k_vdot4_i8(unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3, \
                          unsigned int b0, unsigned int b1, unsigned int b2, unsigned int b3) { \
        return ace_detail_dot4_i8((int)a0, (int)b0, \
               ace_detail_dot4_i8((int)a1, (int)b1, \
               ace_detail_dot4_i8((int)a2, (int)b2, ace_detail_dot4_i8((int)a3, (int)b3, 0)))); } \
    static void k_f16x2_to_f32(unsigned int h2, float& a, float& b) { \
        a = ace_detail_f16_to_f32((unsigned short)(h2 & 0xFFFFu)); \
        b = ace_detail_f16_to_f32((unsigned short)((h2 >> 16) & 0xFFFFu)); } \
    static float k_f16x2_dot(unsigned int h2a, unsigned int h2b, float c) { \
        float a0, a1, b0, b1; \
        k_f16x2_to_f32(h2a, a0, a1); \
        k_f16x2_to_f32(h2b, b0, b1); \
        return c + a0 * b0 + a1 * b1; } \
    static void k_mma_f16_16x32x16(float* d, const unsigned int* a, int lda, \
                                   const unsigned int* b, int ldb) { \
        ace_cpu_mma_f16_16x32x16(d, a, lda, b, ldb); } \
    static void k_bf16x2_to_f32(unsigned int h2, float& a, float& b) { \
        a = ace_detail_bf16_to_f32((unsigned short)(h2 & 0xFFFFu)); \
        b = ace_detail_bf16_to_f32((unsigned short)((h2 >> 16) & 0xFFFFu)); } \
    /* ---- int8x4 点积累加 / 混合精度转换（均为头文件内联，无跨 DLL 调用） ---- \
     * 与 GPU 后端 JIT 注入的同名原语语义一致；16 位以 unsigned short 位模式存取。 */ \
    static int k_dot4_i8(int a, int b, int c) { return ace_detail_dot4_i8(a, b, c); } \
    static float k_f16_to_f32(unsigned short h) { return ace_detail_f16_to_f32(h); } \
    static unsigned short k_f32_to_f16(float f) { return ace_detail_f32_to_f16(f); } \
    static float k_bf16_to_f32(unsigned short h) { return ace_detail_bf16_to_f32(h); } \
    static unsigned short k_f32_to_bf16(float f) { return ace_detail_f32_to_bf16(f); } \
    /* FP32 <-> u32 位重解释：薄转发至头文件内联实现（避免重复实现与 ace_core 链接依赖） */ \
    static unsigned int k_f32_to_u32_bits(float f) { return ace::cpu::k_f32_to_u32_bits(f); } \
    static float k_u32_to_f32_bits(unsigned int u) { return ace::cpu::k_u32_to_f32_bits(u); } \
    /* ---- 融合乘加 / 只读缓存加载 / warp 级归约 / warp 同步 ---- */ \
    static float k_fma(float a, float b, float c) { return FMA_EXPR; } \
    template<typename X> static X k_ldg(const X* p, int i) { return p[i]; } \
    /* ---- OPT-M04/M05：非临时加载/预取（CPU 无对应指令，文档化退化）
     * 与 bank 冲突消解索引助手（纯算术，与 GPU JIT 前奏逐位一致） ---- \
     * 注意 k_swizzle_xor/k_lds_pad 为宏（GPU 前奏注入）；CPU 静态路径以
     * 同语义 static 成员提供，内核源码无需 #ifdef 分支。 */ \
    template<typename X> static X k_nt_load(const X* p, int i) { return p[i]; } \
    static void k_prefetch(const void* p) { (void)p; } \
    static int k_swizzle_xor(int i, int s) { \
        return (int)((unsigned)i ^ ((unsigned)i >> s)); } \
    static int k_lds_pad(int row, int stride, int pad) { return row * (stride + pad); } \
    template<typename X> static X k_warp_reduce_sum(X v) { return v; } \
    template<typename X> static X k_warp_reduce_max(X v) { return v; } \
    template<typename X> static X k_warp_reduce_min(X v) { return v; } \
    static void k_syncwarp() {} \
    static void k_threadfence() { ace_cpu_threadfence(); } \
    static void k_threadfence_system() { ace_cpu_threadfence(); } \
    static unsigned long long k_clock_ns() { return ace_cpu_clock_ns(); } \
    /* ---- 块级语义化归约/扫描（五端统一；由 ace_core 内置实现，头文件仅薄转发） ---- \
     * 使用端只需 ACE_SHARED(ACE_T, work, N) 声明工作区（N >= BSIZE）后调用本函数； \
     * 结果写入 work[0]（归约）或 work[LID]（扫描），对所有线程可见。 \
     * 元素运算通过 combine 回调复用 X 自带运算符，后端只负责屏障与归约/扫描骨架， \
     * 与 GPU 后端 JIT 注入前缀对称，使用端不接触 shuffle/barrier 机制。 */ \
    template<typename X> void k_reduce_sum(X v, X* work) { \
        ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { *(X*)a = *(X*)a + *(const X*)b; }); \
    } \
    template<typename X> void k_reduce_max(X v, X* work) { \
        ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { if (*(X*)a < *(const X*)b) *(X*)a = *(const X*)b; }); \
    } \
    template<typename X> void k_reduce_min(X v, X* work) { \
        ace_cpu_block_reduce((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { if (*(const X*)b < *(X*)a) *(X*)a = *(const X*)b; }); \
    } \
    template<typename X> void k_prefix_scan(X v, X* work) { \
        ace_cpu_block_scan((const void*)&v, (void*)work, LID, BSIZE, sizeof(X), \
            [](void* a, const void* b) { *(X*)a = *(X*)a + *(const X*)b; }); \
    } \
    /* ---- OPT-M08：可移植异步全局->共享内存拷贝（CPU 等价同步路径） ---- \
     * CPU 无独立异步拷贝引擎，按工作组线程分摊逐元素复制，并在 WAIT 处 \
     * 执行块级屏障，与 CUDA cp.async / OpenCL async_work_group_copy 语义一致。 */ \
    template<typename D, typename S> void k_async_copy(D* dst, int dst_off, \
                                                       const S* src, int src_off, int count) { \
        for (int _ace_i = LID; _ace_i < count; _ace_i += BSIZE) \
            dst[dst_off + _ace_i] = (D)src[src_off + _ace_i]; \
    } \
    static void k_async_copy_commit() {} \
    static void k_async_copy_wait() { ace_cpu_barrier(); }

/* 基线版本：k_fma 走运行期 FMA3 分派（无 FMA 硬件时退化为 double 中间量单次舍入）。 */
#define _ACE_CPU_KERNEL_MEMBERS _ACE_CPU_KERNEL_MEMBERS_IMPL(ace_detail_fma(a, b, c))
/* AVX2+FMA 特化版本：编译目标含 fma，std::fma 直接生成 vfmadd 指令。 */
#define _ACE_CPU_KERNEL_MEMBERS_AVX2 _ACE_CPU_KERNEL_MEMBERS_IMPL(std::fma(a, b, c))

#define ACE_SHARED(type, name, count) \
    type* name = static_cast<type*>(ace_cpu_shared_alloc(sizeof(type) * (size_t)(count)))
#define ACE_SHARED_DYN(type, name, count) ACE_SHARED(type, name, count)

/* OPT-M08：可移植异步全局->共享内存拷贝原语组（五端统一，设备差异内化）。
 *
 * 用法（同一份内核源码，不含任何设备/厂商判断或指针算术）：
 *     ACE_ASYNC_COPY_BEGIN();
 *     ACE_ASYNC_COPY(smem, 0, in, tile_base, count);
 *     ACE_ASYNC_COPY_COMMIT();
 *     ... 与拷贝重叠的独立计算 ...
 *     ACE_ASYNC_COPY_WAIT();
 *
 * 语义：整个工作组协同把 src[src_off .. src_off+count) 拷贝到
 * dst[dst_off .. dst_off+count)；dst/src 为数组/缓冲基址，offset 以元素计。
 * 多次 COPY 在 COMMIT 归入同一拷贝组，WAIT 等待该组完成并保证结果对
 * 整个工作组可见（隐含块级屏障）。
 *
 * 内部映射（文档化等价退化，语义五端一致）：
 *   - CUDA sm_80+：cp.async.cg/ca.shared.global + commit_group/wait_group 0
 *   - CUDA sm_50~75 / HIP：按 LID/BSIZE 分摊的标量拷贝 + __syncthreads()
 *   - OpenCL：async_work_group_copy + wait_group_events
 *   - CPU / Vulkan：按 LID/BSIZE 分摊的标量拷贝 + 块级屏障
 *     （CPU 与 GLSL 均无对应异步拷贝引擎/指令） */
#define ACE_ASYNC_COPY_BEGIN()   do { } while (0)
#define ACE_ASYNC_COPY(dst, dst_off, src, src_off, count) \
    k_async_copy((dst), (dst_off), (src), (src_off), (count))
#define ACE_ASYNC_COPY_COMMIT()  k_async_copy_commit()
#define ACE_ASYNC_COPY_WAIT()    k_async_copy_wait()

/* 辅助：按第二类型 dtype2 分派到 _ace_cpu_dispatch<SUF>_##name<ACE_T, ACE_T2>。
 * 仅 ACE_KERNEL_MIXED 展开，避免所有内核都实例化 (dtype, dtype2) 组合。 */
#define _ACE_CPU_DISPATCH_T2(TMAIN, name, SUF, dtype2) \
    switch (dtype2) { \
        case ACE_DTYPE_FLOAT32:  return _ace_cpu_dispatch##SUF##_##name<TMAIN, float>(cfg, args); \
        case ACE_DTYPE_FLOAT64:  return _ace_cpu_dispatch##SUF##_##name<TMAIN, double>(cfg, args); \
        case ACE_DTYPE_INT32:    return _ace_cpu_dispatch##SUF##_##name<TMAIN, int32_t>(cfg, args); \
        case ACE_DTYPE_INT64:    return _ace_cpu_dispatch##SUF##_##name<TMAIN, int64_t>(cfg, args); \
        case ACE_DTYPE_FLOAT16:  return _ace_cpu_dispatch##SUF##_##name<TMAIN, ace::fp16>(cfg, args); \
        case ACE_DTYPE_BFLOAT16: return _ace_cpu_dispatch##SUF##_##name<TMAIN, ace::bf16>(cfg, args); \
        case ACE_DTYPE_INT8:     return _ace_cpu_dispatch##SUF##_##name<TMAIN, int8_t>(cfg, args); \
        case ACE_DTYPE_UINT8:    return _ace_cpu_dispatch##SUF##_##name<TMAIN, uint8_t>(cfg, args); \
        case ACE_DTYPE_INT16:    return _ace_cpu_dispatch##SUF##_##name<TMAIN, int16_t>(cfg, args); \
        case ACE_DTYPE_BOOL:     return _ace_cpu_dispatch##SUF##_##name<TMAIN, uint8_t>(cfg, args); \
        default:                 return ACE_ERROR_INVALID; \
    }

/* 双类型内核按主 dtype 分派（SUF 为空=基线版本，_avx2=AVX2+FMA 特化版本） */
#define _ACE_CPU_MIXED_DTYPE_SWITCH(name, SUF) \
    switch (dtype) { \
        case ACE_DTYPE_FLOAT32:  _ACE_CPU_DISPATCH_T2(float,    name, SUF, dtype2) \
        case ACE_DTYPE_FLOAT64:  _ACE_CPU_DISPATCH_T2(double,   name, SUF, dtype2) \
        case ACE_DTYPE_INT32:    _ACE_CPU_DISPATCH_T2(int32_t,  name, SUF, dtype2) \
        case ACE_DTYPE_INT64:    _ACE_CPU_DISPATCH_T2(int64_t,  name, SUF, dtype2) \
        case ACE_DTYPE_FLOAT16:  _ACE_CPU_DISPATCH_T2(ace::fp16, name, SUF, dtype2) \
        case ACE_DTYPE_BFLOAT16: _ACE_CPU_DISPATCH_T2(ace::bf16, name, SUF, dtype2) \
        case ACE_DTYPE_INT8:     _ACE_CPU_DISPATCH_T2(int8_t,   name, SUF, dtype2) \
        case ACE_DTYPE_UINT8:    _ACE_CPU_DISPATCH_T2(uint8_t,  name, SUF, dtype2) \
        case ACE_DTYPE_INT16:    _ACE_CPU_DISPATCH_T2(int16_t,  name, SUF, dtype2) \
        case ACE_DTYPE_BOOL:     _ACE_CPU_DISPATCH_T2(uint8_t,  name, SUF, dtype2) \
        default: return ACE_ERROR_INVALID; \
    }

/* 辅助：线程入口与区间入口执行体（KT 为内核结构体模板名，如 _AceKernel_foo /
 * _AceKernel_avx2_foo；模板实参由入口宏传入：单类型 ACE_T 或双类型 ACE_T, ACE_T2）。
 *
 * OPT-B17：内核对象在本线程栈上构造，线程坐标是对象成员而非 thread_local 全局状态；
 * 内核体编译期内联后坐标读可被优化为常量/归纳变量/寄存器，循环可自动向量化。
 * 兼容：ace::cpu::* 线程坐标镜像在逐元素线程入口同步（阻塞内核与设备库 helper 兼容）；
 * 1D 区间快速路径不逐元素写 thread_local（那会阻塞向量化），设备库 helper 需要
 * 坐标时应通过参数显式传入（跨后端可移植写法）。 */
#define _ACE_CPU_THREAD_BODY(KT, name, ...) \
    (void)ctx; \
    KT<__VA_ARGS__> _ace_obj; \
    ace::cpu::GID = info->gid; ace::cpu::GID_X = info->gid_x; ace::cpu::GID_Y = info->gid_y; ace::cpu::GID_Z = info->gid_z; \
    ace::cpu::LID = info->lid; ace::cpu::LID_X = info->lid_x; ace::cpu::LID_Y = info->lid_y; ace::cpu::LID_Z = info->lid_z; \
    ace::cpu::BID = info->bid; ace::cpu::BID_X = info->bid_x; ace::cpu::BID_Y = info->bid_y; ace::cpu::BID_Z = info->bid_z; \
    ace::cpu::BSIZE = info->bsize; ace::cpu::BSIZE_X = info->bsize_x; ace::cpu::BSIZE_Y = info->bsize_y; ace::cpu::BSIZE_Z = info->bsize_z; \
    ace::cpu::NBLOCKS = info->nblocks; ace::cpu::GRID_X = info->grid_x; ace::cpu::GRID_Y = info->grid_y; ace::cpu::GRID_Z = info->grid_z; \
    _ace_obj.GID = info->gid; _ace_obj.GID_X = info->gid_x; _ace_obj.GID_Y = info->gid_y; _ace_obj.GID_Z = info->gid_z; \
    _ace_obj.LID = info->lid; _ace_obj.LID_X = info->lid_x; _ace_obj.LID_Y = info->lid_y; _ace_obj.LID_Z = info->lid_z; \
    _ace_obj.BID = info->bid; _ace_obj.BID_X = info->bid_x; _ace_obj.BID_Y = info->bid_y; _ace_obj.BID_Z = info->bid_z; \
    _ace_obj.BSIZE = info->bsize; _ace_obj.BSIZE_X = info->bsize_x; _ace_obj.BSIZE_Y = info->bsize_y; _ace_obj.BSIZE_Z = info->bsize_z; \
    _ace_obj.NBLOCKS = info->nblocks; _ace_obj.GRID_X = info->grid_x; _ace_obj.GRID_Y = info->grid_y; _ace_obj.GRID_Z = info->grid_z; \
    ace_cpu_shared_begin(info->shared_mem, info->shared_mem_size); \
    ace::cpu_call_member(&_ace_obj, &KT<__VA_ARGS__>::name, args);

/* 区间执行体（1D 非块级快速路径）：常量坐标只写一次，循环内只更新内核对象的
 * 6 个变化坐标（GID/GID_X/LID/LID_X/BID/BID_X），不触碰 thread_local 全局状态，
 * 成员函数编译期内联后由编译器化简为归纳变量并自动向量化。 */
#define _ACE_CPU_RANGE_BODY(KT, name, ...) \
    (void)ctx; \
    KT<__VA_ARGS__> _ace_obj; \
    _ace_obj.GID_Y = first->gid_y; _ace_obj.GID_Z = first->gid_z; \
    _ace_obj.LID_Y = first->lid_y; _ace_obj.LID_Z = first->lid_z; \
    _ace_obj.BID_Y = first->bid_y; _ace_obj.BID_Z = first->bid_z; \
    _ace_obj.BSIZE = first->bsize; _ace_obj.BSIZE_X = first->bsize_x; \
    _ace_obj.BSIZE_Y = first->bsize_y; _ace_obj.BSIZE_Z = first->bsize_z; \
    _ace_obj.NBLOCKS = first->nblocks; \
    _ace_obj.GRID_X = first->grid_x; _ace_obj.GRID_Y = first->grid_y; _ace_obj.GRID_Z = first->grid_z; \
    int _ace_gid = first->gid, _ace_lid = first->lid, _ace_bid = first->bid; \
    const int _ace_bx = first->bsize_x; \
    ace_cpu_shared_begin(first->shared_mem, first->shared_mem_size); \
    auto _ace_loaded = ace::cpu_load_member_args(&KT<__VA_ARGS__>::name, args); \
    for (size_t _ace_i = 0; _ace_i < count; _ace_i++) { \
        _ace_obj.GID = _ace_gid; _ace_obj.GID_X = _ace_gid; \
        _ace_obj.LID = _ace_lid; _ace_obj.LID_X = _ace_lid; \
        _ace_obj.BID = _ace_bid; _ace_obj.BID_X = _ace_bid; \
        ace::cpu_call_member_loaded(&_ace_obj, &KT<__VA_ARGS__>::name, _ace_loaded); \
        _ace_gid++; \
        if (++_ace_lid == _ace_bx) { _ace_lid = 0; _ace_bid++; } \
    }

/* 类型占位符：ACE_T（单类型内核）/ ACE_T2（双类型内核第二类型）。
 * 仅此两个命名由框架注入，T / T2 不再保留为占位符，内核可自由用作标识符。 */

/* 单 ISA 版本的 CPU 单类型内核实现：ISASUF 为空（基线）或 _avx2（AVX2+FMA 特化）。
 * 两版共享同一份用户内核源码，仅编译目标与 k_fma 实现不同；运行期按
 * ace_cpu_isa_caps() 选择（ace::cpu::use_avx2_tier()），结果逐位一致。 */
#define _ACE_CPU_KERNEL_DEF_ONE(name, code, ISASUF, MEMBERS, ATTR) \
    template <typename ACE_T> \
    struct _AceKernel##ISASUF##_##name { \
        using ACE_T2 = ACE_T; \
        MEMBERS \
        ATTR code \
    }; \
    template <typename ACE_T> \
    ATTR static void _ace_cpu_thread##ISASUF##_##name(void* ctx, void** args, const ace_cpu_thread_info_t* info) { \
        _ACE_CPU_THREAD_BODY(_AceKernel##ISASUF##_##name, name, ACE_T) \
    } \
    template <typename ACE_T> \
    ATTR static void _ace_cpu_range##ISASUF##_##name(void* ctx, void** args, const ace_cpu_thread_info_t* first, size_t count) { \
        _ACE_CPU_RANGE_BODY(_AceKernel##ISASUF##_##name, name, ACE_T) \
    } \
    template <typename ACE_T> \
    ATTR static ace_error_t _ace_cpu_dispatch##ISASUF##_##name(const ace_launch_config_t* cfg, void** args) { \
        _AceKernel##ISASUF##_##name<ACE_T> obj; \
        return ace_cpu_dispatch_range(cfg, &obj, args, \
            &_ace_cpu_thread##ISASUF##_##name<ACE_T>, \
            &_ace_cpu_range##ISASUF##_##name<ACE_T>); \
    }

/* 单类型内核按 dtype 分派（SUF 为空=基线版本，_avx2=AVX2+FMA 特化版本） */
#define _ACE_CPU_DTYPE_SWITCH(name, SUF) \
    switch (dtype) { \
        case ACE_DTYPE_FLOAT32:  return _ace_cpu_dispatch##SUF##_##name<float>(cfg, args); \
        case ACE_DTYPE_FLOAT64:  return _ace_cpu_dispatch##SUF##_##name<double>(cfg, args); \
        case ACE_DTYPE_INT32:    return _ace_cpu_dispatch##SUF##_##name<int32_t>(cfg, args); \
        case ACE_DTYPE_INT64:    return _ace_cpu_dispatch##SUF##_##name<int64_t>(cfg, args); \
        case ACE_DTYPE_FLOAT16:  return _ace_cpu_dispatch##SUF##_##name<ace::fp16>(cfg, args); \
        case ACE_DTYPE_BFLOAT16: return _ace_cpu_dispatch##SUF##_##name<ace::bf16>(cfg, args); \
        case ACE_DTYPE_INT8:     return _ace_cpu_dispatch##SUF##_##name<int8_t>(cfg, args); \
        case ACE_DTYPE_UINT8:    return _ace_cpu_dispatch##SUF##_##name<uint8_t>(cfg, args); \
        case ACE_DTYPE_INT16:    return _ace_cpu_dispatch##SUF##_##name<int16_t>(cfg, args); \
        case ACE_DTYPE_BOOL:     return _ace_cpu_dispatch##SUF##_##name<uint8_t>(cfg, args); \
        default:                 return ACE_ERROR_INVALID; \
    }

/* CPU 侧单类型内核实现：基线版本恒生成；平台支持时追加 AVX2+FMA 特化版本。 */
#if defined(ACE_CPU_HAVE_AVX2_TIER)
/* AVX2+FMA 特化通过函数属性（而非行导向 pragma）实现：
 * GCC/Clang 的 deferred/attribute pragma 是行导向的，在宏展开中会吞掉
 * 同一逻辑行后续的声明/函数定义（宏展开没有换行 token），导致 ACE_KERNEL
 * 生成的工厂函数丢失。函数属性精确附着在每个生成函数上，无此问题。
 * GCC 额外通过 optimize("fp-contract=off") 保证 a*b+c 在基线与 AVX2 两个
 * 版本中生成相同的乘加序列、结果逐位一致（需要硬件单次舍入 FMA 时用户
 * 显式使用 k_fma，其在特化版本中仍生成 vfmadd）。 */
#if defined(ACE_CPU_AVX2_TIER_GCC)
#define _ACE_CPU_AVX2_ATTR \
    __attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#elif defined(ACE_CPU_AVX2_TIER_CLANG)
#define _ACE_CPU_AVX2_ATTR \
    __attribute__((target("avx2,fma")))
#else
#define _ACE_CPU_AVX2_ATTR
#endif
#define _ACE_CPU_AVX2_PUSH_OPTIONS
#define _ACE_CPU_AVX2_POP_OPTIONS
#define _ACE_CPU_KERNEL_DEF(name, code) \
    _ACE_CPU_KERNEL_DEF_ONE(name, code, , _ACE_CPU_KERNEL_MEMBERS, ) \
    _ACE_CPU_KERNEL_DEF_ONE(name, code, _avx2, _ACE_CPU_KERNEL_MEMBERS_AVX2, _ACE_CPU_AVX2_ATTR) \
    static ace_error_t _ace_cpu_launch_##name(ace_dtype_t dtype, const ace_launch_config_t* cfg, \
                                              void** args, size_t* sizes, int nargs) { \
        (void)sizes; \
        (void)nargs; \
        if (ace::cpu::use_avx2_tier()) { _ACE_CPU_DTYPE_SWITCH(name, _avx2) } \
        _ACE_CPU_DTYPE_SWITCH(name, ) \
    } \
    static inline ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register_cpu(#name, _ace_src_##name, _ace_cpu_launch_##name); \
        return k_##name; \
    }
#else
#define _ACE_CPU_AVX2_ATTR
#define _ACE_CPU_AVX2_PUSH_OPTIONS
#define _ACE_CPU_AVX2_POP_OPTIONS
#define _ACE_CPU_KERNEL_DEF(name, code) \
    _ACE_CPU_KERNEL_DEF_ONE(name, code, , _ACE_CPU_KERNEL_MEMBERS, ) \
    static ace_error_t _ace_cpu_launch_##name(ace_dtype_t dtype, const ace_launch_config_t* cfg, \
                                              void** args, size_t* sizes, int nargs) { \
        (void)sizes; \
        (void)nargs; \
        _ACE_CPU_DTYPE_SWITCH(name, ) \
    } \
    static inline ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register_cpu(#name, _ace_src_##name, _ace_cpu_launch_##name); \
        return k_##name; \
    }
#endif

/* CPU 侧双类型内核实现：单 ISA 版本生成辅助（ISASUF 为空或 _avx2） */
#define _ACE_CPU_KERNEL_MIXED_ONE(name, code, ISASUF, MEMBERS, ATTR) \
    template <typename ACE_T, typename ACE_T2> \
    struct _AceKernel##ISASUF##_##name { \
        MEMBERS \
        ATTR code \
    }; \
    template <typename ACE_T, typename ACE_T2> \
    ATTR static void _ace_cpu_thread##ISASUF##_##name(void* ctx, void** args, const ace_cpu_thread_info_t* info) { \
        _ACE_CPU_THREAD_BODY(_AceKernel##ISASUF##_##name, name, ACE_T, ACE_T2) \
    } \
    template <typename ACE_T, typename ACE_T2> \
    ATTR static void _ace_cpu_range##ISASUF##_##name(void* ctx, void** args, const ace_cpu_thread_info_t* first, size_t count) { \
        _ACE_CPU_RANGE_BODY(_AceKernel##ISASUF##_##name, name, ACE_T, ACE_T2) \
    } \
    template <typename ACE_T, typename ACE_T2> \
    ATTR static ace_error_t _ace_cpu_dispatch##ISASUF##_##name(const ace_launch_config_t* cfg, void** args) { \
        _AceKernel##ISASUF##_##name<ACE_T, ACE_T2> obj; \
        return ace_cpu_dispatch_range(cfg, &obj, args, \
            &_ace_cpu_thread##ISASUF##_##name<ACE_T, ACE_T2>, \
            &_ace_cpu_range##ISASUF##_##name<ACE_T, ACE_T2>); \
    }

#if defined(ACE_CPU_HAVE_AVX2_TIER)
#define _ACE_CPU_KERNEL_MIXED_DEF(name, code) \
    _ACE_CPU_KERNEL_MIXED_ONE(name, code, , _ACE_CPU_KERNEL_MEMBERS, ) \
    _ACE_CPU_KERNEL_MIXED_ONE(name, code, _avx2, _ACE_CPU_KERNEL_MEMBERS_AVX2, _ACE_CPU_AVX2_ATTR) \
    static ace_error_t _ace_cpu_launch_##name(ace_dtype_t dtype, const ace_launch_config_t* cfg, \
                                              void** args, size_t* sizes, int nargs) { \
        (void)sizes; \
        (void)nargs; \
        ace_dtype_t dtype2 = (cfg && cfg->dtype2 >= ACE_DTYPE_FLOAT32 && cfg->dtype2 <= ACE_DTYPE_BOOL) \
                             ? cfg->dtype2 : dtype; \
        if (ace::cpu::use_avx2_tier()) { _ACE_CPU_MIXED_DTYPE_SWITCH(name, _avx2) } \
        _ACE_CPU_MIXED_DTYPE_SWITCH(name, ) \
    } \
    static inline ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register_cpu(#name, _ace_src_##name, _ace_cpu_launch_##name); \
        return k_##name; \
    }
#else
#define _ACE_CPU_KERNEL_MIXED_DEF(name, code) \
    _ACE_CPU_KERNEL_MIXED_ONE(name, code, , _ACE_CPU_KERNEL_MEMBERS, ) \
    static ace_error_t _ace_cpu_launch_##name(ace_dtype_t dtype, const ace_launch_config_t* cfg, \
                                              void** args, size_t* sizes, int nargs) { \
        (void)sizes; \
        (void)nargs; \
        ace_dtype_t dtype2 = (cfg && cfg->dtype2 >= ACE_DTYPE_FLOAT32 && cfg->dtype2 <= ACE_DTYPE_BOOL) \
                             ? cfg->dtype2 : dtype; \
        _ACE_CPU_MIXED_DTYPE_SWITCH(name, ) \
    } \
    static inline ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register_cpu(#name, _ace_src_##name, _ace_cpu_launch_##name); \
        return k_##name; \
    }
#endif

/* ACE_KERNEL: 单类型内核。源码内用 ACE_T 表示由 dtype 指定的元素类型。 */
#define ACE_KERNEL(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    _ACE_CPU_KERNEL_DEF(name, code)

/* 双类型内核：源码内可用 ACE_T（主 dtype）与 ACE_T2（cfg->dtype2 指定）两种模板类型，
 * 以及 k_to_float/k_from_float（ACE_T）与 k_to_float2/k_from_float2（ACE_T2）转换辅助。
 * 仅本宏实例化 (dtype, dtype2) 组合，普通 ACE_KERNEL 不受影响。
 * 第二类型在 GPU 侧通过 #define ACE_T2 <type2> 注入，五端语义一致。 */
#define ACE_KERNEL_MIXED(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    _ACE_CPU_KERNEL_MIXED_DEF(name, code)

#else

#define ACE_KERNEL(name, code) \
    static ace_kernel_t k_##name = NULL; \
    static const char* _ace_src_##name = #code; \
    static ace_kernel_t _ace_get_##name(void) { \
        if (!k_##name) k_##name = ace_kernel_register(#name, _ace_src_##name); \
        return k_##name; \
    }

/* C 侧无模板，双类型内核的源码字符串注册与 ACE_KERNEL 等价 */
#define ACE_KERNEL_MIXED(name, code) ACE_KERNEL(name, code)

#endif

/* ============================================================================
 * 全局设备函数库：跨 ACE_KERNEL 共享设备侧 helper 函数
 *
 * ACE_DEVICE_LIB(name, code) 注册一段纯 C 风格设备函数（不带 static/inline/
 * __device__ 限定符、dtype 无关、函数名程序内唯一），供所有后续 ACE_KERNEL 调用：
 *  - GPU 后端：翻译任意内核时把这些 helper 注入生成代码（CUDA/HIP 为
 *    __device__ inline，OpenCL 为 inline，Vulkan 为普通函数）；
 *  - CPU 后端：宏在编译期以 static inline 展开为全局函数，内核成员函数直接调用。
 * 这样复杂内核的公共子程序只需定义一次，一份源码五端一致。
 * ============================================================================ */
#ifdef __cplusplus
    /* CPU 侧：匿名命名空间给 helper 内部链接，内核成员函数可直接无名调用；
     * GPU 侧：忽略此定义，用注册的字符串由后端注入生成代码。
     * C++ 动态初始化保证 main() 前完成注册。 */
    #define ACE_DEVICE_LIB(name, code) \
        [[maybe_unused]] static const int _ace_devlib_init_##name = \
            (ace_device_lib_register(#code), 0); \
        namespace { using namespace ace::cpu; code }
#elif defined(__GNUC__) || defined(__clang__)
    /* C 侧无 CPU 模板内核，仅注册源码字符串供 GPU 后端注入；
     * 用 constructor 属性在 main() 前完成注册。 */
    #define ACE_DEVICE_LIB(name, code) \
        __attribute__((constructor)) static void _ace_devlib_init_##name(void) { \
            ace_device_lib_register(#code); \
        }
#else
    /* MSVC C：需显式调用 ace_device_lib_register */
    #define ACE_DEVICE_LIB(name, code)
#endif

/* ============================================================================
 * 简化宏 - 推荐使用
 * ============================================================================ */

/* 错误检查宏 - 用于返回 ace_error_t 的函数 */
#define ACE_CHECK(call) do { \
    ace_error_t _err = (call); \
    if (_err != ACE_OK) { \
        fprintf(stderr, "ACE error at %s:%d: %s\n", __FILE__, __LINE__, ace_error_string(_err)); \
        return _err; \
    } \
} while(0)

/* 错误检查宏 - 用于 void 函数 */
#define ACE_CHECK_VOID(call) do { \
    ace_error_t _err = (call); \
    if (_err != ACE_OK) { \
        fprintf(stderr, "ACE error at %s:%d: %s\n", __FILE__, __LINE__, ace_error_string(_err)); \
        return; \
    } \
} while(0)

/* ============================================================================
 * 核心 API
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 设备管理
 * ---------------------------------------------------------------------------- */

/* 获取指定类型的设备数量（type=ACE_DEVICE_ALL 表示所有类型） */
ACE_API ace_error_t ace_device_count(ace_device_type_t type, int* count);

/* 获取设备 */
ACE_API ace_error_t ace_device_get(ace_device_type_t type, int idx, ace_device_t* dev);

/* 释放设备 */
ACE_API void ace_device_release(ace_device_t dev);

/* 获取设备属性 */
ACE_API ace_error_t ace_device_props(ace_device_t dev, ace_device_props_t* props);

/* 查询设备可用/总内存（字节）；free_bytes/total_bytes 可为 NULL。
 * 后端不支持时返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_device_memory_info(ace_device_t dev, size_t* free_bytes,
                                           size_t* total_bytes);

/* 持久化 grid / grid-stride 内核的建议工作组数（OPT-O03）。
 *
 * 框架按设备元信息（compute_units 与每 CU 可驻留线程数）推导「全部计算
 * 资源同时驻留一批工作组」所需的 grid 大小，调用者无需感知 SM/CU/核心
 * 数量等设备差异：内核写成 grid-stride 循环后，用本函数给出的 grid 启动
 * 即获得接近满载且不会超订的持久化并行度。
 *
 *   block_threads  每工作组的线程数（需与启动配置一致）；0 视为 256
 *
 * 返回值：建议的 grid[0]（>=1）。设备信息缺失时退回保守值 1。
 * 注意这是「驻留工作组数」而非「覆盖 n 个元素所需块数」；后者仍用
 * ace_launch_1d(n, block) 的向上取整语义。 */
ACE_API size_t ace_device_suggest_grid(ace_device_t dev, size_t block_threads);

/* 共享内存自适应规划：用与内核 ACE_SHARED_ELEMS 相同的预算公式计算 tile，
 * 并按设备启动几何策略填充 cfg（grid=ceil(n/block)，兼容 grid-stride 循环）。
 * 参数与 ACE_SHARED_ELEMS 一致：bytes_per_item 为每 tile 元素的总共享字节，
 * max_items 为算法上界（0=不限）；kernel 可为 NULL（按默认 256 线程块）。 */
ACE_API ace_error_t ace_shared_plan_1d(ace_device_t dev, ace_kernel_t kernel,
                                       size_t n, size_t bytes_per_item,
                                       size_t max_items, ace_shared_plan_t* plan);

/* ----------------------------------------------------------------------------
 * 内存管理（框架自动池化）
 * ---------------------------------------------------------------------------- */

/* 分配设备内存 */
ACE_API ace_error_t ace_buffer_alloc(ace_device_t dev, size_t size, ace_buffer_t* buf);

/* 释放设备内存 */
ACE_API void ace_buffer_free(ace_buffer_t buf);

/* 创建 buf 数据区 [byte_offset, byte_offset+size) 的视图（不复制、不拥有内存）。
 * 越界返回 ACE_ERROR_INVALID。视图与底层 buffer 共享设备与内存，行为等同一个
 * 独立 buffer（调用方无需区分设备）：
 *  - 内核参数：同步 ace_kernel_launch/invoke 自动施加偏移（后端经 descriptor
 *    偏移或自身地址空间处理，五端一致）；
 *  - 同步内存操作：ace_buffer_read/write/copy/memset/copy_2d 及其异步区间
 *    变体（copy_async/memset_async/copy_2d_async）均按视图数据区寻址；
 *  - 不支持：ace_buffer_write_async/read_async 与异步/原生内核启动传视图
 *    （无偏移通道）返回 ACE_ERROR_NOT_SUPPORTED，绝不静默按底层起始处执行。
 * ace_buffer_free(视图) 只释放视图包装对象，不影响底层缓冲。
 * 典型用途：按行分块（chunk）调用内核，无需修改内核签名。 */
ACE_API ace_error_t ace_buffer_offset(ace_buffer_t buf, size_t byte_offset, size_t size,
                                      ace_buffer_t* out);

/* 写入数据到设备（异步） */
ACE_API ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size);

/* 从设备读取数据（自动同步） */
ACE_API ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size);

/* 复制缓冲区内容；同一设备优先使用后端拷贝，跨设备自动经主机暂存 */
ACE_API ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);

/* 将缓冲区 [offset, offset+size) 区间按字节填充为 value 的低 8 位 */
ACE_API ace_error_t ace_buffer_memset(ace_buffer_t buf, size_t offset, int value, size_t size);

/* 2D 设备内拷贝：dst/src 为缓冲区内起始偏移与行跨度（pitch，字节），
 * 拷贝 width 字节 x height 行；pitch < width 或越界返回 ACE_ERROR_INVALID。 */
ACE_API ace_error_t ace_buffer_copy_2d(ace_buffer_t dst, size_t dst_offset, size_t dst_pitch,
                                       ace_buffer_t src, size_t src_offset, size_t src_pitch,
                                       size_t width, size_t height);

/* ----------------------------------------------------------------------------
 * 内核管理
 * ---------------------------------------------------------------------------- */

/* CPU 内核启动入口（由 ACE_KERNEL 宏自动生成） */
typedef ace_error_t (*ace_cpu_launch_fn_t)(ace_dtype_t dtype, const ace_launch_config_t* cfg,
                                           void** args, size_t* sizes, int nargs);

/* CPU 单线程执行上下文（坐标信息由 CPU 后端填充） */
typedef struct {
    int gid, gid_x, gid_y, gid_z;
    int lid, lid_x, lid_y, lid_z;
    int bid, bid_x, bid_y, bid_z;
    int bsize, nblocks;
    int bsize_x, bsize_y, bsize_z;
    int grid_x, grid_y, grid_z;
    void* shared_mem;
    size_t shared_mem_size;
} ace_cpu_thread_info_t;

/* CPU 单线程执行回调，由 ACE_KERNEL 宏生成；调度与优化由 CPU 后端实现 */
typedef void (*ace_cpu_thread_fn_t)(void* kernel_ctx, void** args,
                                    const ace_cpu_thread_info_t* info);

/* CPU 连续区间执行回调（1D 非块级快速路径，由 ACE_KERNEL 宏生成） */
typedef void (*ace_cpu_thread_range_fn_t)(void* kernel_ctx, void** args,
                                          const ace_cpu_thread_info_t* first, size_t count);

/* 内核分发入口（内部使用；真正实现在 CPU 后端） */
ACE_API ace_error_t ace_cpu_dispatch(const ace_launch_config_t* cfg, void* kernel_ctx,
                                     void** args, ace_cpu_thread_fn_t thread_fn);
ACE_API ace_error_t ace_cpu_dispatch_range(const ace_launch_config_t* cfg, void* kernel_ctx,
                                           void** args, ace_cpu_thread_fn_t thread_fn,
                                           ace_cpu_thread_range_fn_t range_fn);

/* CPU 块内屏障（由 CPU 后端的块级调度实现；用户代码通过 BARRIER() 调用） */
ACE_API void ace_cpu_barrier(void);

/* CPU 块内共享内存分配器（由 ace_core 内置实现，每线程独立状态；
 * ACE_SHARED 宏通过 ace_cpu_shared_alloc 分配，屏障后由后端重置偏移）。 */
ACE_API void ace_cpu_shared_begin(void* base, size_t capacity);
ACE_API void* ace_cpu_shared_alloc(size_t bytes);
ACE_API void ace_cpu_shared_reset_overflow(void);
ACE_API int ace_cpu_shared_overflow(void);

/* CPU 块级集合原语（由 ace_core 内置实现，头文件仅薄转发；
 * 与 GPU 后端 JIT 注入的 k_reduce_xxx / k_prefix_scan 语义一致，五端统一。
 * combine 为元素二元运算回调，复用 X 自带运算符，避免fp16/bf16仿真语义双份真源）。 */
typedef void (*ace_cpu_combine_fn)(void* dst, const void* src);
ACE_API void ace_cpu_block_reduce(const void* val, void* work, int lid, int bsize,
                                  size_t elem_size, ace_cpu_combine_fn combine);
ACE_API void ace_cpu_block_scan(const void* val, void* work, int lid, int bsize,
                                size_t elem_size, ace_cpu_combine_fn combine);

/* 全局设备函数库注册与查询（ACE_DEVICE_LIB 宏内部使用；后端注入公共 helper） */
ACE_API void ace_device_lib_register(const char* src);
ACE_API int ace_device_lib_count(void);
ACE_API const char* ace_device_lib_get(int idx);
ACE_API int ace_device_lib_version(void);

/* 注册内核 */
ACE_API ace_kernel_t ace_kernel_register(const char* name, const char* src);

/* 注册内核（源码 + CPU 静态入口） */
ACE_API ace_kernel_t ace_kernel_register_cpu(const char* name, const char* src,
                                             ace_cpu_launch_fn_t cpu_launch);

/* 简化的内核调用 - 1D 调度，同步启动（返回时本次启动已完成）。
 * sizes 为每参数字节数数组：>0 为标量/结构体参数的字节数，ACE_ARG_BUFFER(0)
 * 表示缓冲区参数（args[i] 为 ace_buffer_t）。 */
ACE_API ace_error_t ace_kernel_invoke(ace_device_t dev, ace_kernel_t kernel,
                                       ace_dtype_t dtype, size_t n,
                                       void** args, const size_t* sizes, int nargs);

/* 高级内核调用 - 支持自定义3D调度；参数模型同 ace_kernel_invoke */
ACE_API ace_error_t ace_kernel_launch(ace_device_t dev, ace_kernel_t kernel,
                                       ace_dtype_t dtype, ace_launch_config_t* config,
                                       void** args, const size_t* sizes, int nargs);

/* 等价候选（语义相同、参数签名相同）。调用方只声明候选，无需区分设备或手工调参。 */
typedef struct {
    ace_kernel_t kernel;
    ace_dtype_t  dtype;
    ace_launch_config_t config; /* block[0]==0 时自动几何（推荐） */
} ace_kernel_candidate_t;

/* 从多个等价候选中自动选择并启动：首次对新(设备/候选集/参数形状)在私有缓冲上
 * 做受控实测，要求逐位一致后选最快者并缓存；后续命中缓存直接启动。
 * 候选必须对同一组 args/sizes 语义等价。num_candidates<=1 时等价于直接启动首个。 */
ACE_API ace_error_t ace_kernel_launch_pick(ace_device_t dev,
                                           const ace_kernel_candidate_t* candidates,
                                           int num_candidates,
                                           void** args, const size_t* sizes, int nargs);

/* ----------------------------------------------------------------------------
 * CPU 复杂原语（由 ace_core 后端内置实现，头文件仅薄转发）
 * 与 GPU 后端 JIT 注入的同名 k_* 原语语义一致，保证一份源码五端统一。
 * 16 位浮点转换 / FMA 已改为头文件内联（ace_detail_* / std::fma），不再导出。
 * ---------------------------------------------------------------------------- */
ACE_API int ace_cpu_dot4_i8(int a, int b, int c);
ACE_API void ace_cpu_threadfence(void);
ACE_API unsigned long long ace_cpu_clock_ns(void);
ACE_API void ace_cpu_mma_f16_16x32x16(float* d, const unsigned int* a, int lda,
                                      const unsigned int* b, int ldb);

/* CPU 原子原语（由 ace_core 内置实现，头文件仅薄转发；CPU 后端 OpenMP 并行路径下真并发安全）。
 * 命名带位宽后缀以避免 C 链接重载；与 GPU 后端 JIT 注入的 atomic_* 语义一致。 */
ACE_API int ace_cpu_atomic_add_i32(int* p, int v);
ACE_API long long ace_cpu_atomic_add_i64(long long* p, long long v);
ACE_API float ace_cpu_atomic_add_f32(float* p, float v);
ACE_API double ace_cpu_atomic_add_f64(double* p, double v);
ACE_API int ace_cpu_atomic_max_i32(int* p, int v);
ACE_API int ace_cpu_atomic_min_i32(int* p, int v);
ACE_API int ace_cpu_atomic_cas_i32(int* p, int expected, int val);
ACE_API int ace_cpu_atomic_xchg_i32(int* p, int v);
ACE_API int ace_cpu_atomic_inc_i32(int* p);
ACE_API int ace_cpu_atomic_dec_i32(int* p);
ACE_API int ace_cpu_atomic_or_i32(int* p, int v);
ACE_API int ace_cpu_atomic_and_i32(int* p, int v);
ACE_API int ace_cpu_atomic_xor_i32(int* p, int v);

/* CPU ISA 运行期能力探测（OPT-T09/G9）：框架内部消费（分派表/能力上报），
 * 调用者无需感知 CPU 指令集差异。首次调用时探测一次并缓存；
 * ACE_FORCE_CPU_ISA 可确定性降级（只降级、不伪造）。 */
ACE_API uint64_t ace_cpu_isa_caps(void);

/* ----------------------------------------------------------------------------
 * 同步（可选，buffer_read会自动同步）
 * ---------------------------------------------------------------------------- */

/* 等待设备上所有操作完成 */
ACE_API ace_error_t ace_device_sync(ace_device_t dev);

/* ----------------------------------------------------------------------------
 * 资源清理
 * ---------------------------------------------------------------------------- */

/* 释放所有内核模板和引擎资源（程序退出前调用） */
ACE_API void ace_cleanup(void);

/* ============================================================================
 * 辅助函数
 * ============================================================================ */

/* 获取错误描述 */
static inline const char* ace_error_string(ace_error_t err) {
    switch (err) {
        case ACE_OK:              return "OK";
        case ACE_ERROR:           return "General error";
        case ACE_ERROR_MEM:       return "Memory error";
        case ACE_ERROR_DEVICE:    return "Device error";
        case ACE_ERROR_COMPILE:   return "Compile error";
        case ACE_ERROR_LAUNCH:    return "Launch error";
        case ACE_ERROR_IO:        return "I/O error";
        case ACE_ERROR_BACKEND:   return "Backend error";
        case ACE_ERROR_NOT_FOUND: return "Not found";
        case ACE_ERROR_INVALID:   return "Invalid argument";
        case ACE_ERROR_NOT_SUPPORTED: return "Not supported";
        case ACE_ERROR_NO_PEER:   return "Peer access not supported";
        case ACE_ERROR_NOT_READY: return "Not ready";
        default:                  return "Unknown error";
    }
}

#ifdef __cplusplus
} /* end extern "C" */
#endif

#ifdef __cplusplus
    #include <cassert>

namespace ace {

struct fp16 {
    uint16_t bits;
    fp16() : bits(0) {}
    fp16(float f) : bits(ace_detail_f32_to_f16(f)) {}
    explicit operator float() const { return ace_detail_f16_to_f32(bits); }
    explicit operator double() const { return (double)ace_detail_f16_to_f32(bits); }
    fp16 operator+(fp16 o) const { return fp16(ace_detail_f16_to_f32(bits) + ace_detail_f16_to_f32(o.bits)); }
    fp16 operator-(fp16 o) const { return fp16(ace_detail_f16_to_f32(bits) - ace_detail_f16_to_f32(o.bits)); }
    fp16 operator*(fp16 o) const { return fp16(ace_detail_f16_to_f32(bits) * ace_detail_f16_to_f32(o.bits)); }
    fp16 operator/(fp16 o) const { return fp16(ace_detail_f16_to_f32(bits) / ace_detail_f16_to_f32(o.bits)); }
    fp16 operator-() const { return fp16(-ace_detail_f16_to_f32(bits)); }
    bool operator<(fp16 o) const { return ace_detail_f16_to_f32(bits) < ace_detail_f16_to_f32(o.bits); }
    bool operator<=(fp16 o) const { return ace_detail_f16_to_f32(bits) <= ace_detail_f16_to_f32(o.bits); }
    bool operator>(fp16 o) const { return ace_detail_f16_to_f32(bits) > ace_detail_f16_to_f32(o.bits); }
    bool operator>=(fp16 o) const { return ace_detail_f16_to_f32(bits) >= ace_detail_f16_to_f32(o.bits); }
    bool operator==(fp16 o) const { return bits == o.bits; }
    bool operator!=(fp16 o) const { return bits != o.bits; }
};

struct bf16 {
    uint16_t bits;
    bf16() : bits(0) {}
    bf16(float f) : bits(ace_detail_f32_to_bf16(f)) {}
    explicit operator float() const { return ace_detail_bf16_to_f32(bits); }
    explicit operator double() const { return (double)ace_detail_bf16_to_f32(bits); }
    bf16 operator+(bf16 o) const { return bf16(ace_detail_bf16_to_f32(bits) + ace_detail_bf16_to_f32(o.bits)); }
    bf16 operator-(bf16 o) const { return bf16(ace_detail_bf16_to_f32(bits) - ace_detail_bf16_to_f32(o.bits)); }
    bf16 operator*(bf16 o) const { return bf16(ace_detail_bf16_to_f32(bits) * ace_detail_bf16_to_f32(o.bits)); }
    bf16 operator/(bf16 o) const { return bf16(ace_detail_bf16_to_f32(bits) / ace_detail_bf16_to_f32(o.bits)); }
    bf16 operator-() const { return bf16(-ace_detail_bf16_to_f32(bits)); }
    bool operator<(bf16 o) const { return ace_detail_bf16_to_f32(bits) < ace_detail_bf16_to_f32(o.bits); }
    bool operator<=(bf16 o) const { return ace_detail_bf16_to_f32(bits) <= ace_detail_bf16_to_f32(o.bits); }
    bool operator>(bf16 o) const { return ace_detail_bf16_to_f32(bits) > ace_detail_bf16_to_f32(o.bits); }
    bool operator>=(bf16 o) const { return ace_detail_bf16_to_f32(bits) >= ace_detail_bf16_to_f32(o.bits); }
    bool operator==(bf16 o) const { return bits == o.bits; }
    bool operator!=(bf16 o) const { return bits != o.bits; }
};

static_assert(sizeof(fp16) == 2, "fp16 must be 2 bytes");
static_assert(sizeof(bf16) == 2, "bf16 must be 2 bytes");

template <typename P>
struct cpu_arg_getter {
    static P get(void* raw) {
        using U = typename std::remove_cv<typename std::remove_reference<P>::type>::type;
        if constexpr (std::is_pointer<U>::value) {
            return reinterpret_cast<P>(raw);
        } else {
            return *reinterpret_cast<U*>(raw);
        }
    }
};

template <typename C, typename R, typename... Args, size_t... Is>
inline void cpu_call_member(C* obj, R (C::*fn)(Args...), void** args, std::index_sequence<Is...>) {
    (obj->*fn)(cpu_arg_getter<Args>::get(args[Is])...);
}

template <typename C, typename R, typename... Args>
inline void cpu_call_member(C* obj, R (C::*fn)(Args...), void** args) {
    cpu_call_member(obj, fn, args, std::index_sequence_for<Args...>{});
}

/* 参数预加载：区间执行时在循环外把各参数值读入局部 tuple，循环内直接以
 * 值/引用调用成员函数，避免编译器因输出指针可能别名 args 数组而逐元素
 * 重新解引用参数（也便于循环向量化）。引用形参保持引用语义。 */
template <typename P>
using cpu_arg_storage_t = std::conditional_t<std::is_reference<P>::value, P, std::decay_t<P>>;

template <typename C, typename R, typename... Args, size_t... Is>
inline auto cpu_load_member_args_impl(R (C::*)(Args...), void** args, std::index_sequence<Is...>) {
    return std::tuple<cpu_arg_storage_t<Args>...>(cpu_arg_getter<Args>::get(args[Is])...);
}

template <typename C, typename R, typename... Args>
inline auto cpu_load_member_args(R (C::*fn)(Args...), void** args) {
    return cpu_load_member_args_impl(fn, args, std::index_sequence_for<Args...>{});
}

template <typename C, typename R, typename... Args, size_t... Is>
inline void cpu_call_member_loaded_impl(C* obj, R (C::*fn)(Args...),
                                        const std::tuple<cpu_arg_storage_t<Args>...>& t,
                                        std::index_sequence<Is...>) {
    (obj->*fn)(std::get<Is>(t)...);
}

template <typename C, typename R, typename... Args>
inline void cpu_call_member_loaded(C* obj, R (C::*fn)(Args...),
                                   const std::tuple<cpu_arg_storage_t<Args>...>& t) {
    cpu_call_member_loaded_impl(obj, fn, t, std::index_sequence_for<Args...>{});
}

namespace detail {

/* C++ 类型安全参数收集器（ACE_INVOKE 内部实现，用户不直接调用） */
struct Invoker {
    static const int MAX_INVOKE_ARGS = 32;
    enum EInvokeArgType {
        EBuffer,
        EDataPointer,
        EData
    };
    int nArgs;
    size_t pArgSizes[MAX_INVOKE_ARGS];
    EInvokeArgType pArgType[MAX_INVOKE_ARGS];
    union {
        void* ptr;
        uint8_t data[8];
    } pArgs[MAX_INVOKE_ARGS];

    template<typename T, typename... Args>
    Invoker(const T& first, const Args&... rest) : Invoker(rest...) {
        assert(nArgs < MAX_INVOKE_ARGS);
        assert(!(std::is_pointer_v<T>));
        if (sizeof(T) <= 8) {
            pArgType[nArgs] = EData;
            *(T*)pArgs[nArgs].data = first;
        } else {
            pArgType[nArgs] = EDataPointer;
            pArgs[nArgs].ptr = (void*)&first;
        }
        pArgSizes[nArgs++] = sizeof(T);
    }

    template<typename... Args>
    Invoker(ace_buffer_t first, const Args&... rest) : Invoker(rest...) {
        assert(nArgs < MAX_INVOKE_ARGS);
        pArgSizes[nArgs] = 0;
        pArgType[nArgs] = EBuffer;
        pArgs[nArgs++].ptr = first;
    }

    Invoker() : nArgs(0) {}

    ace_error_t invoke(ace_device_t device, ace_kernel_t kernel, ace_dtype_t dtype, size_t n) {
        /* 递归构造会逆序收集参数，这里恢复为调用时的顺序 */
        for (int i = 0; i < nArgs / 2; i++) {
            int j = nArgs - 1 - i;
            size_t ts = pArgSizes[i]; pArgSizes[i] = pArgSizes[j]; pArgSizes[j] = ts;
            EInvokeArgType tt = pArgType[i]; pArgType[i] = pArgType[j]; pArgType[j] = tt;
            auto tmp = pArgs[i]; pArgs[i] = pArgs[j]; pArgs[j] = tmp;
        }
        void* _args[MAX_INVOKE_ARGS];
        for (int i = 0; i < nArgs; i++) {
            switch(pArgType[i]) {
                case EBuffer:
                    _args[i] = pArgs[i].ptr;
                    break;
                case EData:
                    _args[i] = (void*)pArgs[i].data;
                    break;
                case EDataPointer:
                    _args[i] = pArgs[i].ptr;
                    break;
                default:
                    assert(false && "Invalid argument type");
                    _args[i] = nullptr;
                    break;
            }
        }
        return ace_kernel_invoke(device, kernel, dtype, n, _args, pArgSizes, nArgs);
    }
};

} /* namespace detail */

} /* namespace ace */

    /* ACE_INVOKE: C++ 类型安全宏 */
    #define ACE_INVOKE(dev, kernel_name, dtype, n, ...) \
        ace::detail::Invoker(__VA_ARGS__).invoke(dev, _ace_get_##kernel_name(), dtype, n)

#else
    /* ============================================================================
     * C 语言版本的 ACE_INVOKE - 使用复合字面量简化实现
     * 支持最多 16 个参数，支持 buffer 和标量
     * ============================================================================ */

    /* 参数计数（支持 1-16 个参数） */
    #define _ACE_NARGS(...) _ACE_NARGS_(__VA_ARGS__,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)
    #define _ACE_NARGS_(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,N,...) N

    /* 参数类型识别：buffer 传指针，标量传地址 */
    #define _ACE_AP(a) _Generic((a), struct ace_buffer_*: (void*)(a), default: (void*)&(a))
    #define _ACE_AS(a) _Generic((a), struct ace_buffer_*: 0, default: sizeof(a))

    /* 参数指针展开（A 系列） */
    #define _ACE_A1(a1) _ACE_AP(a1)
    #define _ACE_A2(a1,a2) _ACE_A1(a1),_ACE_AP(a2)
    #define _ACE_A3(a1,a2,a3) _ACE_A2(a1,a2),_ACE_AP(a3)
    #define _ACE_A4(a1,a2,a3,a4) _ACE_A3(a1,a2,a3),_ACE_AP(a4)
    #define _ACE_A5(a1,a2,a3,a4,a5) _ACE_A4(a1,a2,a3,a4),_ACE_AP(a5)
    #define _ACE_A6(a1,a2,a3,a4,a5,a6) _ACE_A5(a1,a2,a3,a4,a5),_ACE_AP(a6)
    #define _ACE_A7(a1,a2,a3,a4,a5,a6,a7) _ACE_A6(a1,a2,a3,a4,a5,a6),_ACE_AP(a7)
    #define _ACE_A8(a1,a2,a3,a4,a5,a6,a7,a8) _ACE_A7(a1,a2,a3,a4,a5,a6,a7),_ACE_AP(a8)
    #define _ACE_A9(a1,a2,a3,a4,a5,a6,a7,a8,a9) _ACE_A8(a1,a2,a3,a4,a5,a6,a7,a8),_ACE_AP(a9)
    #define _ACE_A10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10) _ACE_A9(a1,a2,a3,a4,a5,a6,a7,a8,a9),_ACE_AP(a10)
    #define _ACE_A11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11) _ACE_A10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10),_ACE_AP(a11)
    #define _ACE_A12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12) _ACE_A11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11),_ACE_AP(a12)
    #define _ACE_A13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13) _ACE_A12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12),_ACE_AP(a13)
    #define _ACE_A14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14) _ACE_A13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13),_ACE_AP(a14)
    #define _ACE_A15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) _ACE_A14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14),_ACE_AP(a15)
    #define _ACE_A16(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16) _ACE_A15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15),_ACE_AP(a16)

    /* 参数大小展开（Z 系列） */
    #define _ACE_Z1(a1) _ACE_AS(a1)
    #define _ACE_Z2(a1,a2) _ACE_Z1(a1),_ACE_AS(a2)
    #define _ACE_Z3(a1,a2,a3) _ACE_Z2(a1,a2),_ACE_AS(a3)
    #define _ACE_Z4(a1,a2,a3,a4) _ACE_Z3(a1,a2,a3),_ACE_AS(a4)
    #define _ACE_Z5(a1,a2,a3,a4,a5) _ACE_Z4(a1,a2,a3,a4),_ACE_AS(a5)
    #define _ACE_Z6(a1,a2,a3,a4,a5,a6) _ACE_Z5(a1,a2,a3,a4,a5),_ACE_AS(a6)
    #define _ACE_Z7(a1,a2,a3,a4,a5,a6,a7) _ACE_Z6(a1,a2,a3,a4,a5,a6),_ACE_AS(a7)
    #define _ACE_Z8(a1,a2,a3,a4,a5,a6,a7,a8) _ACE_Z7(a1,a2,a3,a4,a5,a6,a7),_ACE_AS(a8)
    #define _ACE_Z9(a1,a2,a3,a4,a5,a6,a7,a8,a9) _ACE_Z8(a1,a2,a3,a4,a5,a6,a7,a8),_ACE_AS(a9)
    #define _ACE_Z10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10) _ACE_Z9(a1,a2,a3,a4,a5,a6,a7,a8,a9),_ACE_AS(a10)
    #define _ACE_Z11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11) _ACE_Z10(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10),_ACE_AS(a11)
    #define _ACE_Z12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12) _ACE_Z11(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11),_ACE_AS(a12)
    #define _ACE_Z13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13) _ACE_Z12(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12),_ACE_AS(a13)
    #define _ACE_Z14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14) _ACE_Z13(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13),_ACE_AS(a14)
    #define _ACE_Z15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15) _ACE_Z14(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14),_ACE_AS(a15)
    #define _ACE_Z16(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16) _ACE_Z15(a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15),_ACE_AS(a16)

    /* 选择器：根据参数数量选择对应的展开宏 */
    #define _ACE_SEL(_16,_15,_14,_13,_12,_11,_10,_9,_8,_7,_6,_5,_4,_3,_2,_1,NAME,...) NAME
    #define _ACE_ARGS(...) _ACE_SEL(__VA_ARGS__,_ACE_A16,_ACE_A15,_ACE_A14,_ACE_A13,_ACE_A12,_ACE_A11,_ACE_A10,_ACE_A9,_ACE_A8,_ACE_A7,_ACE_A6,_ACE_A5,_ACE_A4,_ACE_A3,_ACE_A2,_ACE_A1)(__VA_ARGS__)
    #define _ACE_SIZES(...) _ACE_SEL(__VA_ARGS__,_ACE_Z16,_ACE_Z15,_ACE_Z14,_ACE_Z13,_ACE_Z12,_ACE_Z11,_ACE_Z10,_ACE_Z9,_ACE_Z8,_ACE_Z7,_ACE_Z6,_ACE_Z5,_ACE_Z4,_ACE_Z3,_ACE_Z2,_ACE_Z1)(__VA_ARGS__)

    /* ACE_INVOKE: 使用复合字面量，简洁高效
     * 注意：标量参数必须是左值（变量），不能是字面量或表达式
     */
    #define ACE_INVOKE(dev, kernel_name, dtype, n, ...) \
        ace_kernel_invoke(dev, _ace_get_##kernel_name(), dtype, n, \
            (void*[]){ _ACE_ARGS(__VA_ARGS__) }, \
            (size_t[]){ _ACE_SIZES(__VA_ARGS__) }, \
            _ACE_NARGS(__VA_ARGS__))
#endif

#endif /* ACE_H */
