/**
 * @file test_portability.c
 * @brief 跨后端可移植性测试：warp/subgroup 原语与原子操作
 *
 * 验证同一份 ACE_KERNEL 源码在所有后端（CPU/CUDA/HIP/OpenCL/Vulkan）上
 * 都能编译并产出一致结果。覆盖：
 *  - warp 原语：k_wave_size / k_shuffle / k_shuffle_down / k_ballot
 *  - 原子操作：atomic_add（int 元素，小网格 + 大网格并行路径）
 *  - 语义化归约：k_reduce_sum / k_reduce_max / k_reduce_min（块级，五端一致）
 *  - 语义化前缀扫描：k_prefix_scan（inclusive scan，块级，五端一致，任意 block size）
 *  - 固定宽度 subgroup 原语：k_subgroup_reduce_sum/max/min 与 k_shuffle_down_w
 *    （在 wave64 上显式 32-lane 子组语义；wave<32 后端按单 lane 恒等退化）
 *  - 内存写可见性屏障：k_threadfence / k_threadfence_system（五端可编译并执行）
 *  - 设备提供的 lane 编号与单调时钟：k_lane_id / k_clock_ns
 *  - 16x32x16 packed FP16 矩阵 tile：k_mma_f16_16x32x16（按设备报告的实际 lane 校验片段）
 *  - FP32 <-> u32 位模式往返：k_f32_to_u32_bits / k_u32_to_f32_bits（逐位一致，含 NaN payload）
 *  - FP32 -> FP16 转换：k_f32_to_f16 与主机 ace_float_to_float16 逐位一致（RNE / 次正规 / 下溢）
 *
 * 大网格原子用例（n=100000）超过 CPU 后端 OpenMP 并行阈值，用于捕获
 * “非原子读改写”导致的丢失更新；所有后端都必须在并行规模下给出正确累加和。
 *
 * 语义约定：
 *  - 无 subgroup 能力的后端（如 CPU、无 cl_khr_subgroups 的 OpenCL、
 *    软件 Vulkan）退化为单 lane 语义：k_wave_size()==1，shuffle 恒等。
 *    测试按 "wave_size>=1 且 shuffle 结果落在合法集合" 校验，不假设固定 lane 数。
 *  - 原子加按各元素独立累加，校验最终求和正确。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "../src/ace_compile_config.h"
#include "ace_test.h"

/* ============================================================================
 * Kernels —— 使用小写 k_* 原语名（五端统一）
 * ============================================================================ */

/* wave_size 探针：把每个 work-item 看到的 wave 大小写入输出 */
ACE_KERNEL(port_wave_size,
    void port_wave_size(int n, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = (ACE_T)k_wave_size();
    }
)

/* 内存写可见性屏障探针：验证五端都能编译并执行 k_threadfence /
 * k_threadfence_system，且屏障前后写入均正确落盘。 */
ACE_KERNEL(port_threadfence,
    void port_threadfence(int n, ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) {
            out[i] = in[i] + (ACE_T)1;
            k_threadfence();
            k_threadfence_system();
            out[n + i] = in[i] * (ACE_T)2;
        }
    }
)

/* shuffle 恒等性探针：k_shuffle(v, LID) 在任意 lane 布局下，
 * 用自身 lane 号取自身值应恒等。wave_size=1 时也成立。 */
ACE_KERNEL(port_shuffle_self,
    void port_shuffle_self(int n, ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) {
            ACE_T v = in[i];
            /* 常量 lane 0：GLSL subgroupBroadcast 要求编译期常量 index；
             * 各后端在 lane0 广播/退化语义下结果均为输入集合中的值。 */
            out[i] = k_shuffle(v, 0);
        }
    }
)

/* shuffle_down 归约探针：每个元素加上相邻 lane 的值（若存在）。
 * 仅校验结果 >= 自身且为有限值，避免依赖具体 lane 布局。 */
ACE_KERNEL(port_shuffle_down,
    void port_shuffle_down(int n, ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) {
            ACE_T v = in[i];
            ACE_T nv = k_shuffle_down(v, 1);
            out[i] = v + nv;
        }
    }
)

/* ballot 探针：把所有 lane 的谓词结果按位打包，写入输出。
 * 校验低位数目与活跃 lane 一致（至少自身位为 1）。 */
ACE_KERNEL(port_ballot,
    void port_ballot(int n, ACE_T* out) {
        int i = GID;
        if (i < n) {
            /* 用 int 承接 ballot 掩码（GLSL 无 unsigned 关键字，
             * CPU/CUDA/HIP/OpenCL 的 int 与 k_ballot 返回类型兼容）。 */
            int m = (int)k_ballot(LID_X < 8);
            out[i] = (ACE_T)(m & 0x1);
        }
    }
)

/* 向量访存探针：k_vsum4 归约连续 4 分量块。
 * 每个输出元素 = 输入中该组 4 个连续分量之和。 */
ACE_KERNEL(port_vsum4,
    void port_vsum4(int n, ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_vsum4(in, i);
    }
)

/* 向量存储探针：k_vfill4 把每组 4 个连续分量填为组号。 */
ACE_KERNEL(port_vfill4,
    void port_vfill4(int n, ACE_T* out) {
        int i = GID;
        if (i < n) k_vfill4(out, i, (ACE_T)i);
    }
)

/* 循环展开注解探针：ACE_LOOP_UNROLL / ACE_LOOP_UNROLL_N(n) 仅作优化提示，
 * 语义上必须与普通循环完全一致。 */
ACE_KERNEL(port_loop_unroll,
    void port_loop_unroll(int n, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float s = 0.0f;
            ACE_LOOP_UNROLL
            for (int k = 0; k < 8; ++k) s += (float)(k + 1);
            ACE_LOOP_UNROLL_N(4)
            for (int k = 0; k < 8; ++k) s += (float)(k * i);
            out[i] = (ACE_T)s;
        }
    }
)

/* 原子加探针：对单个累加器做 n 次原子加，每次加 1。
 * 使用 int 元素保证所有后端原生支持（绕开浮点原子能力差异）。
 * 注意：ACE_T 为内核 dtype（float），原子加用 int* 需类型一致——
 * 这里改用一个 int 累加器参数，dtype 声明为 INT32。 */
ACE_KERNEL(port_atomic_add,
    void port_atomic_add(int n, int* acc) {
        int i = GID;
        if (i < n) atomic_add(acc, 1);
    }
)

/* 语义化归约探针：每个 block 用共享工作区对 64 个元素做 sum/max/min 归约，
 * 结果写入 work[0]，由 tid 0 记录到 out[BID]。
 * 使用端不接触 shuffle/barrier，仅 ACE_SHARED + k_reduce_* 一行调用。 */
ACE_KERNEL(port_reduce,
    void port_reduce(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 64);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_sum(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)
ACE_KERNEL(port_reduce_max,
    void port_reduce_max(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 64);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_max(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)
ACE_KERNEL(port_reduce_min,
    void port_reduce_min(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 64);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_min(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)

/* 非 2 的幂 block size 归约：block=100，验证树形归约不漏元素。
 * 工作区按 100 声明；归约算法对任意 block 大小正确。 */
ACE_KERNEL(port_reduce_odd,
    void port_reduce_odd(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 100);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_sum(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)

/* 语义化前缀扫描探针：每个 block 对一段元素做 inclusive scan，
 * 结果写入 out[BID*BSIZE + LID]。使用端不接触 barrier，仅 ACE_SHARED + k_prefix_scan。 */
ACE_KERNEL(port_scan,
    void port_scan(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 64);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_prefix_scan(v, work);
        out[BID * BSIZE + LID] = work[LID];
    }
)
/* 非 2 的幂 block size 前缀扫描：block=100，验证扫描算法对任意 block 大小正确。 */
ACE_KERNEL(port_scan_odd,
    void port_scan_odd(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 100);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_prefix_scan(v, work);
        out[BID * BSIZE + LID] = work[LID];
    }
)

/* 大 block 归约/扫描（block=256，多 warp）：验证 shuffle 快速路径的跨 warp 汇总正确 */
ACE_KERNEL(port_reduce_big,
    void port_reduce_big(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 256);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_reduce_sum(v, work);
        if (LID == 0) out[BID] = work[0];
    }
)
ACE_KERNEL(port_scan_big,
    void port_scan_big(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 256);
        int i = GID;
        ACE_T v = (i < n) ? in[i] : K_ZERO;
        k_prefix_scan(v, work);
        out[BID * BSIZE + LID] = work[LID];
    }
)

/* 固定宽度 subgroup 归约探针：有效宽度 w = min(32, k_wave_size())，
 * 内核把 w 写回 out_wave，使宿主按该内核实际看到的 subgroup 宽度校验。
 * 这样既不依赖「另一个内核探测的 wave 宽度」，也能在 wave64 上验证 32-lane 子组，
 * 并在窄 lane / 无 subgroup 后端按 w 自动退化。 */
ACE_KERNEL(port_subgroup_reduce,
    void port_subgroup_reduce(int n, ACE_T* in, ACE_T* out_sum, ACE_T* out_max, ACE_T* out_min, ACE_T* out_wave) {
        int i = GID;
        int w = k_wave_size() >= 32 ? 32 : k_wave_size();
        if (i < n) {
            ACE_T v = in[i];
            out_sum[i] = k_subgroup_reduce_sum(v, w);
            out_max[i] = k_subgroup_reduce_max(v, w);
            out_min[i] = k_subgroup_reduce_min(v, w);
            out_wave[i] = (ACE_T)w;
        }
    }
)

/* 固定宽度 subgroup 下移探针：out[i] = k_shuffle_down_w(in[i], 1, w)，
 * w = min(32, k_wave_size())；子组末尾 lane 越界应返回自身，其余取 in[i+1]。 */
ACE_KERNEL(port_subgroup_shuffle_down,
    void port_subgroup_shuffle_down(int n, ACE_T* in, ACE_T* out, ACE_T* out_wave) {
        int i = GID;
        int w = k_wave_size() >= 32 ? 32 : k_wave_size();
        if (i < n) {
            out[i] = k_shuffle_down_w(in[i], 1, w);
            out_wave[i] = (ACE_T)w;
        }
    }
)

/* int8x4 点积累加探针：out[i] = k_dot4_i8(a[i], b[i], c)。
 * a/b 各打包 4 个有符号 8 位整数（低字节在前），c 为初始累加值。 */
ACE_KERNEL(port_dot4_i8,
    void port_dot4_i8(int n, int* a, int* b, int c, int* out) {
        int i = GID;
        if (i < n) out[i] = k_dot4_i8(a[i], b[i], c);
    }
)

/* ---- 大容量共享内存探针（生产资源场景） ----
 * 生产内核（如 ags_linear_quant 的激活缓存）需要 8192*4B = 32KB 的 LDS。
 * 本探针组盯住大 LDS 的跨后端一致性：同一份源码在设备报告的
 * max_shared_memory 范围内，所有后端（CPU/HIP/CUDA/Vulkan 含 llvmpipe）
 * 都必须给出正确结果；设备差异由 agCompute 内部消化，调用方无需区分
 * 设备。超过设备上限的尺寸跳过（探针不假设统一 LDS 上限，也不要求
 * 超限行为）。
 * 每个 workgroup 处理一行：全组协同把 K=count 个元素装入共享内存，
 * BARRIER 后各线程按步长从共享内存读回写出（数据往返，不做算术，
 * 因而对 fp16/bf16 实例化同样成立）；宿主逐元素校验（值随位置变化，
 * 可捕捉装载/读回索引错位与竞争）。 */
#define DEF_SHARED_ROW_K(name, count) \
ACE_KERNEL(name, \
    void name(int K, const ACE_T* in, ACE_T* out) { \
        ACE_SHARED(ACE_T, cache, (count)); \
        int row = BID; \
        for (int i = LID; i < K && i < (count); i += BSIZE) cache[i] = in[row * K + i]; \
        BARRIER(); \
        for (int i = LID; i < K && i < (count); i += BSIZE) out[row * (count) + i] = cache[i]; \
    } \
)

DEF_SHARED_ROW_K(port_shared_8k, 2048)    /* 8KB */
DEF_SHARED_ROW_K(port_shared_16k, 4096)   /* 16KB */
DEF_SHARED_ROW_K(port_shared_32k, 8192)   /* 32KB：与生产 ags_linear_quant 相同 */
DEF_SHARED_ROW_K(port_shared_64k, 16384)  /* 64KB */

/* 自适应共享内存探针（P1/P2）：内核不写死元素数，按当前设备预算由
 * ACE_SHARED_ELEMS(bytes_per_item, max_items) 派生 tile 大小；宿主侧用
 * ace_shared_plan_1d 以同一公式派生 tile_elems 与启动几何，内核把实际
 * tile 写回 meta[0]，宿主据此校验「宿主规划 == 内核编译结果」恒等。
 * bytes_per_item 固定为 4B（float），使宿主与内核对预算的解读不随 dtype
 * 仿真类型大小漂移。 */
#define DEF_SHARED_ADAPTIVE(name, max_items) \
ACE_KERNEL(name, \
    void name(const float* in, float* out, int* meta) { \
        ACE_SHARED(float, cache, ACE_SHARED_ELEMS(4, max_items)); \
        int tile = ACE_SHARED_ELEMS(4, max_items); \
        int row = BID; \
        for (int i = LID; i < tile; i += BSIZE) cache[i] = in[row * tile + i]; \
        BARRIER(); \
        for (int i = LID; i < tile; i += BSIZE) out[row * tile + i] = cache[i] + 1.0f; \
        if (row == 0 && LID == 0) meta[0] = tile; \
    } \
)

DEF_SHARED_ADAPTIVE(port_shared_adaptive, 0)
DEF_SHARED_ADAPTIVE(port_shared_adaptive_cap, 128)

/* 视图（ace_buffer_offset）探针：out[i] = in[i]*2，in 为某 buffer 的视图。
 * 校验内核只访问视图数据区（偏移由后端施加，五端一致）。 */
ACE_KERNEL(port_view_scale,
    void port_view_scale(int n, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] * (ACE_T)2.0f;
    }
)

/* FP16 -> FP32 位模式转换探针：输入为 16 位 half 位模式，输出 float。
 * 用于校验五端一致的 NaN quiet 位、载荷保留与次正规数语义。 */
ACE_KERNEL(port_f16_to_f32,
    void port_f16_to_f32(int n, int* in, float* out) {
        int i = GID;
        if (i < n) out[i] = k_f16_to_f32((unsigned short)in[i]);
    }
)

/* FP32 -> FP16 位模式转换探针：输入为 FP32 位模式，输出 k_f32_to_f16 的
 * 16 位半精度位模式；用于校验五端 RNE 舍入、次正规数、下溢与 Inf/NaN 语义一致。 */
ACE_KERNEL(port_f32_to_f16,
    void port_f32_to_f16(int n, unsigned int* in, unsigned int* out) {
        int i = GID;
        if (i < n) out[i] = (unsigned int)k_f32_to_f16(k_u32_to_f32_bits(in[i]));
    }
)

/* FP32 <-> u32 位模式往返探针：输入为 32 位位模式，设备侧先还原为 float
 * 再取回位模式；用于校验五端纯位重解释逐位一致（含 NaN payload / sNaN /
 * ±0 / 次正规数），不做 NaN 规范化。输入用 unsigned int 传递以避免浮点
 * 加载路径本身改变位模式。 */
ACE_KERNEL(port_f32_u32_bits,
    void port_f32_u32_bits(int n, unsigned int* in, float* out_f, unsigned int* out_u) {
        int i = GID;
        if (i < n) {
            float f = k_u32_to_f32_bits(in[i]);
            out_f[i] = f;
            out_u[i] = k_f32_to_u32_bits(f);
        }
    }
)

/* 设备提供的 lane 编号探针：校验 k_lane_id() 在所有后端均可编译执行，
 * 且落在 [0,32)；无子组能力的后端（wave_size==1）应恒为 0。 */
ACE_KERNEL(port_lane_id,
    void port_lane_id(int n, int* out_lane, float* out_wave) {
        int i = GID;
        if (i < n) {
            out_lane[i] = k_lane_id();
            out_wave[i] = (float)k_wave_size();
        }
    }
)

/* 设备侧单调时钟探针：k_clock_ns() 在 CPU/CUDA/HIP 返回 ns 计数，
 * OpenCL/Vulkan 无可靠设备时钟时按约定降级返回 0；这里只校验五端可编译执行
 * 且返回值非负（取低 24 位以适配 float 输出精度）。 */
ACE_KERNEL(port_clock_ns,
    void port_clock_ns(int n, float* out) {
        int i = GID;
        if (i < n) out[i] = (float)(k_clock_ns() & 0xFFFFFFu);
    }
)

/* 16x32x16 packed FP16 MMA tile 探针：lane 由设备侧 k_lane_id() 提供，
 * 调用形式五端统一（不传递 lane 参数）。每个 work-item 把自身 lane 号和
 * 16 个 FP32 累加器写出，宿主按实际 lane 计算期望片段进行比对。 */
ACE_KERNEL(port_mma_f16,
    void port_mma_f16(int n, unsigned int* A, unsigned int* B, float* out, int* out_lane) {
        int i = GID;
        if (i < n) {
            int lane = k_lane_id();
            float d[16];
            for (int q = 0; q < 16; ++q) d[q] = 0.0f;
            k_mma_f16_16x32x16(d, A, 8, B, 8);
            out_lane[i] = lane;
            for (int q = 0; q < 16; ++q) out[i * 16 + q] = d[q];
        }
    }
)

/* ============================================================================
 * 测试辅助
 * ============================================================================ */

static int run_wave_size(ace_device_t dev) {
    const int n = 16;
    float out[16];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bo};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_wave_size(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] >= 1.0f,
                           "wave_size[%d]=%g (expected >=1)", i, out[i]);
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_shuffle_self(ace_device_t dev) {
    const int n = 16;
    float in[16], out[16];
    for (int i = 0; i < n; i++) {
        in[i] = (float)(i + 1) * 0.5f;
        out[i] = -1.0f;
    }

    ace_buffer_t bi = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bi) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bi, in, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bi, bo};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_shuffle_self(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    /* 结果应落在输入集合 [0.5, 8.0] 内（lane0 广播或单 lane 退化均满足） */
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] >= 0.5f - 1e-4f && out[i] <= 8.0f + 1e-4f,
                           "shuffle[%d]=%g out of input range", i, out[i]);
    }
    ace_buffer_free(bi);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_shuffle_down(ace_device_t dev) {
    const int n = 16;
    float in[16], out[16];
    for (int i = 0; i < n; i++) {
        in[i] = 1.0f;
        out[i] = -1.0f;
    }

    ace_buffer_t bi = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bi) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bi, in, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bi, bo};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_shuffle_down(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    /* 每个值至少为自身 1.0；有相邻 lane 时为 2.0 */
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] >= 1.0f && out[i] <= 2.0f,
                           "shuffle_down[%d]=%g out of [1,2]", i, out[i]);
    }
    ace_buffer_free(bi);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_ballot(ace_device_t dev) {
    const int n = 16;
    float out[16];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bo};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_ballot(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    /* 结果应为 0 或 1（可计算即可，不假设 lane 布局） */
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(out[i] == 0.0f || out[i] == 1.0f,
                           "ballot[%d]=%g not binary", i, out[i]);
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_atomic_add_n(ace_device_t dev, int n) {
    int acc = 0;
    int out = -1;

    /* 累加器用 int dtype 分配。ACE_KERNEL 的 ACE_T 为 int，atomic_add(int*) 原生可用。 */
    ace_buffer_t bacc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bacc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bacc, &acc, sizeof(int)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bacc};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_atomic_add(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bacc, &out, sizeof(int)) == ACE_OK);

    ACE_TEST_CHECK_MSG(out == n, "atomic_add result=%d expected=%d", out, n);
    ace_buffer_free(bacc);
    return ACE_TEST_PASS;
}

/* 小网格：验证基本原子语义（CPU 走串行路径） */
static int run_atomic_add(ace_device_t dev) {
    return run_atomic_add_n(dev, 64);
}

/* 大网格：超过 CPU 后端 OpenMP 并行阈值（4096），验证并行路径下原子操作的
 * 线程安全。若 CPU 原子退化为非原子的读改写，此用例会因丢失更新而失败。 */
static int run_atomic_add_parallel(ace_device_t dev) {
    return run_atomic_add_n(dev, 100000);
}

/* 语义化归约一致性：n=256，分 4 个 block（每 block 64 线程）。
 * 输入 in[i] = i+1，每 block 的 sum/max/min 期望值可解析计算。 */
static int run_reduce(ace_device_t dev, ace_kernel_t kernel, int op) {
    const int n = 256, block = 64, nblocks = n / block;
    float in[256], out[8] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, kernel, ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    for (int b = 0; b < nblocks; b++) {
        float expect;
        if (op == 0) { /* sum: 等差级数 */
            int lo = b * block + 1, hi = lo + block - 1;
            expect = (float)((lo + hi) * block / 2);
        } else if (op == 1) { /* max */
            expect = (float)((b + 1) * block);
        } else { /* min */
            expect = (float)(b * block + 1);
        }
        ACE_TEST_CHECK_MSG(fabsf(out[b] - expect) <= 1e-3f,
                           "reduce[%d] op=%d got=%g expected=%g", b, op, out[b], expect);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int test_reduce_sum(ace_device_t dev, void* ud) { (void)ud; return run_reduce(dev, _ace_get_port_reduce(), 0); }
static int test_reduce_max(ace_device_t dev, void* ud) { (void)ud; return run_reduce(dev, _ace_get_port_reduce_max(), 1); }
static int test_reduce_min(ace_device_t dev, void* ud) { (void)ud; return run_reduce(dev, _ace_get_port_reduce_min(), 2); }

/* 非 2 幂 block=100 单块归约：in[i]=i+1，期望 sum(1..100)=5050 */
static int test_reduce_odd(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 100;
    float in[100], out = 0.f;
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);
    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 100);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_reduce_odd(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, &out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK_MSG(fabsf(out - 5050.f) <= 1e-2f,
                       "reduce_odd got=%g expected=5050", out);
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* 前缀扫描：n=256，block=64，4 个 block。每个 block 对 in[b*64..b*64+63] 做
 * inclusive scan，结果写入 out[b*64 + lid]。验证 out 等于该区间的前缀和。 */
static int run_scan(ace_device_t dev, ace_kernel_t kernel, int block) {
    const int n = 256, nblocks = n / block;
    float in[256], out[256] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, kernel, ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    /* 逐 block 验证 inclusive scan：out[b*block + j] == sum(in[b*block..b*block+j]) */
    for (int b = 0; b < nblocks; b++) {
        float acc = 0.f;
        for (int j = 0; j < block; j++) {
            acc += in[b * block + j];
            float got = out[b * block + j];
            ACE_TEST_CHECK_MSG(fabsf(got - acc) <= 1e-2f,
                               "scan[%d][%d] got=%g expected=%g", b, j, got, acc);
        }
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int test_scan(ace_device_t dev, void* ud) { (void)ud; return run_scan(dev, _ace_get_port_scan(), 64); }

/* 非 2 幂 block=100 单块前缀扫描：in[i]=i+1，期望 out[j]=sum(1..j+1) */
static int test_scan_odd(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 100;
    float in[100], out[100] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);
    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 100);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_scan_odd(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);
    float acc = 0.f;
    for (int j = 0; j < n; j++) {
        acc += in[j];
        ACE_TEST_CHECK_MSG(fabsf(out[j] - acc) <= 1e-2f,
                           "scan_odd[%d] got=%g expected=%g", j, out[j], acc);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int run_vsum4(ace_device_t dev) {
    const int ngroups = 8, n = ngroups * 4;
    float in[32], out[32], expected[32];
    for (int g = 0; g < ngroups; g++) {
        float sum = 0.0f;
        for (int j = 0; j < 4; j++) {
            in[g*4+j] = (float)(g + j + 1);
            sum += in[g*4+j];
        }
        expected[g] = sum;
        out[g] = -1.0f;
    }

    ace_buffer_t bi = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bi) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bi, in, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = ngroups;
    void* args[] = {&arg_n, bi, bo};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_vsum4(), ACE_DTYPE_FLOAT32,
                                     (size_t)ngroups, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int g = 0; g < ngroups; g++) {
        ACE_TEST_NEAR(out[g], expected[g], 1e-4);
    }
    ace_buffer_free(bi);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_vfill4(ace_device_t dev) {
    const int ngroups = 8, n = ngroups * 4;
    float out[32];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = ngroups;
    void* args[] = {&arg_n, bo};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_vfill4(), ACE_DTYPE_FLOAT32,
                                     (size_t)ngroups, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int g = 0; g < ngroups; g++) {
        for (int j = 0; j < 4; j++) {
            ACE_TEST_NEAR(out[g*4+j], (float)g, 1e-4);
        }
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

/* 循环展开注解：结果必须与普通循环一致，且两个注解均可跨后端编译。 */
static int run_loop_unroll(ace_device_t dev) {
    const int n = 16;
    float out[16];
    for (int i = 0; i < n; i++) out[i] = -1.0f;

    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bo};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_loop_unroll(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(float)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        float expected = 36.0f + 28.0f * (float)i;
        ACE_TEST_NEAR(out[i], expected, 1e-3);
    }
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

/* 大 block（256）归约：验证 shuffle 快速路径跨 warp 汇总正确。 */
static int test_reduce_big(ace_device_t dev, void* ud) {
    (void)ud;
    const int block = 256, nblocks = 2, n = block * nblocks;
    float in[512], out[8] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)(i + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_reduce_big(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    for (int b = 0; b < nblocks; b++) {
        int lo = b * block + 1, hi = lo + block - 1;
        float expect = (float)((lo + hi) * block / 2);
        ACE_TEST_CHECK_MSG(fabsf(out[b] - expect) <= 1e-2f,
                           "reduce_big[%d] got=%g expected=%g", b, out[b], expect);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* 大 block（256）前缀扫描：逐 block 校验 inclusive scan 结果 */
static int test_scan_big(ace_device_t dev, void* ud) {
    (void)ud;
    const int block = 256, nblocks = 2, n = block * nblocks;
    float in[512], out[512] = {0};
    for (int i = 0; i < n; i++) in[i] = (float)((i % 7) + 1);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, (size_t)block);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_scan_big(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, sizeof(out)) == ACE_OK);

    for (int b = 0; b < nblocks; b++) {
        float acc = 0.f;
        for (int j = 0; j < block; j++) {
            acc += in[b * block + j];
            float got = out[b * block + j];
            ACE_TEST_CHECK_MSG(fabsf(got - acc) <= 1e-2f,
                               "scan_big[%d][%d] got=%g expected=%g", b, j, got, acc);
        }
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* 打包 4 个有符号 8 位整数（低字节在前） */
static int pack4_i8(int b0, int b1, int b2, int b3) {
    unsigned u = (unsigned)(b0 & 255)
               | ((unsigned)(b1 & 255) << 8)
               | ((unsigned)(b2 & 255) << 16)
               | ((unsigned)(b3 & 255) << 24);
    return (int)u;
}

static int dot4_ref(int a, int b, int c) {
    int s = c;
    for (int k = 0; k < 4; k++) {
        int x = (a >> (8 * k)) & 255; if (x >= 128) x -= 256;
        int y = (b >> (8 * k)) & 255; if (y >= 128) y -= 256;
        s += x * y;
    }
    return s;
}

/* int8x4 点积累加：验证 k_dot4_i8 在五端语义一致（含负字节与累加初值） */
static int test_dot4_i8(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 6;
    int a[6] = {
        pack4_i8(1, -2, 3, -4),
        pack4_i8(-128, 127, 0, -1),
        pack4_i8(10, 20, 30, 40),
        pack4_i8(-1, -1, -1, -1),
        pack4_i8(127, 127, 127, 127),
        pack4_i8(-128, -128, -128, -128),
    };
    int b[6] = {
        pack4_i8(5, 6, -7, 8),
        pack4_i8(-128, 127, 1, -1),
        pack4_i8(-3, 4, -5, 6),
        pack4_i8(1, 2, 3, 4),
        pack4_i8(127, 127, 127, 127),
        pack4_i8(-128, -128, -128, -128),
    };
    const int c = 7;
    int out[6] = {0};

    ace_buffer_t ba = NULL, bb = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(a), &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(b), &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, a, sizeof(a)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, b, sizeof(b)) == ACE_OK);

    int arg_n = n, arg_c = c;
    void* args[] = {&arg_n, ba, bb, &arg_c, bo};
    size_t sizes[] = {sizeof(int), 0, 0, sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_dot4_i8(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 5) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        int expect = dot4_ref(a[i], b[i], c);
        ACE_TEST_CHECK_MSG(out[i] == expect,
                           "dot4_i8[%d] got=%d expected=%d", i, out[i], expect);
    }
    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int run_f16_to_f32(ace_device_t dev) {
    static const int in[] = {
        0x0000, 0x8000, /* +0 / -0 */
        0x3C00, 0xBC00, /* +1 / -1 */
        0x0400, 0x0001, 0x8001, /* 最小正规 / 正负最小次正规 */
        0x7BFF,         /* FP16 最大有限值 65504 */
        0x7C00, 0xFC00, /* +inf / -inf */
        0x7C01, 0xFC01, /* 正负 sNaN（应置 quiet 位并保留载荷） */
        0x7E00, 0xFE00, /* 正负规范 qNaN */
        0x7FFF, 0xFFFF, /* 满载荷 NaN */
    };
    static const unsigned int expect[] = {
        0x00000000u, 0x80000000u,
        0x3F800000u, 0xBF800000u,
        0x38800000u, 0x33800000u, 0xB3800000u,
        0x477FE000u,
        0x7F800000u, 0xFF800000u,
        0x7FC02000u, 0xFFC02000u,
        0x7FC00000u, 0xFFC00000u,
        0x7FFFE000u, 0xFFFFE000u,
    };
    const int n = (int)(sizeof(in) / sizeof(in[0]));
    float out[16] = {0};

    ace_buffer_t bin = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bo};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_f16_to_f32(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        unsigned int got;
        memcpy(&got, &out[i], sizeof(got));
        ACE_TEST_CHECK_MSG(got == expect[i], "f16_to_f32[%d] in=0x%04x got=0x%08x expected=0x%08x",
                           i, (unsigned)in[i], got, expect[i]);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

/* FP32 -> FP16 转换：边界位模式 + 8192 个确定性随机 FP32 位模式，
 * 与主机 ace_float_to_float16 逐位比对（RNE 舍入、次正规/下溢、Inf/NaN）。 */
static int run_f32_to_f16(ace_device_t dev) {
    static const unsigned int edge[] = {
        0x00000000u, 0x80000000u, /* ±0 */
        0x3F800000u, 0xBF800000u, /* ±1 */
        0x3F801000u, 0x3F801001u, /* RNE 平局偶舍入 / 略超平局 */
        0x38800000u, 0x387FE000u, /* 最小正规 / 略低于最小正规 */
        0x33000000u, 0x33000001u, /* 半个最小次正规（平局舍入到 0）/ 略超 */
        0x33800000u, 0x33C00000u, /* 最小次正规 / 1.5 倍最小次正规 */
        0x34000000u, 0x477FE000u, /* 2 倍最小次正规 / 最大有限值 65504 */
        0x477FF000u, 0x7F7FFFFFu, /* 上溢边界 / FLT_MAX */
        0x7F800000u, 0xFF800000u, /* ±Inf */
        0x7FC00000u, 0x7F800001u, /* qNaN / sNaN */
        0x7FC02000u, 0x7FFFFFFFu, /* NaN 载荷 / 全 1 NaN */
    };
    const int n_edge = (int)(sizeof(edge) / sizeof(edge[0]));
    const int n_rand = 8192;
    const int n = n_edge + n_rand;
    unsigned int* in = (unsigned int*)malloc((size_t)n * sizeof(unsigned int));
    unsigned int* out = (unsigned int*)malloc((size_t)n * sizeof(unsigned int));
    ACE_TEST_CHECK(in != NULL && out != NULL);

    for (int i = 0; i < n_edge; i++) in[i] = edge[i];
    unsigned int seed = 0xACE12345u;
    for (int i = n_edge; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        in[i] = seed;
    }
    for (int i = 0; i < n; i++) out[i] = 0xDEADBEEFu;

    ace_buffer_t bin = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(unsigned int), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(unsigned int), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, (size_t)n * sizeof(unsigned int)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bo};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_f32_to_f16(), ACE_DTYPE_INT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, (size_t)n * sizeof(unsigned int)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        float f;
        memcpy(&f, &in[i], sizeof(f));
        unsigned int expect = (unsigned int)ace_float_to_float16(f);
        ACE_TEST_CHECK_MSG(out[i] == expect,
                           "f32_to_f16[%d] in=0x%08x got=0x%04x expected=0x%04x",
                           i, in[i], out[i], expect);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bo);
    free(in);
    free(out);
    return ACE_TEST_PASS;
}

/* FP32 <-> u32 位模式往返：边界位模式 + 100 万个确定性随机 32 位模式，
 * 逐位校验 out_u 与 out_f 均与输入完全一致（不做 NaN quiet 化 / FTZ）。 */
static int run_f32_u32_bits(ace_device_t dev) {
    static const unsigned int edge[] = {
        0x00000000u, 0x80000000u,             /* +0 / -0 */
        0x7F800000u, 0xFF800000u,             /* +Inf / -Inf */
        0x7FC00000u, 0xFFC00000u, 0x7FC00001u, /* 规范 qNaN / 带 payload 的 qNaN */
        0x7F800001u, 0xFF800001u,             /* sNaN（位模式不得被 quiet 化） */
        0x00000001u, 0x80000001u, 0x007FFFFFu, /* 正/负最小次正规 / 最大次正规 */
        0x3F800000u, 0xBF800000u,             /* ±1.0 */
        0x7F7FFFFFu, 0xFF7FFFFFu,             /* ±FLT_MAX */
    };
    const int n_edge = (int)(sizeof(edge) / sizeof(edge[0]));
    const int n_rand = 1000000;
    const int n = n_edge + n_rand;
    unsigned int* in = (unsigned int*)malloc((size_t)n * sizeof(unsigned int));
    unsigned int* out_u = (unsigned int*)malloc((size_t)n * sizeof(unsigned int));
    float* out_f = (float*)malloc((size_t)n * sizeof(float));
    ACE_TEST_CHECK(in != NULL && out_u != NULL && out_f != NULL);

    memcpy(in, edge, sizeof(edge));
    unsigned int rng = 0x9E3779B9u;
    for (int i = 0; i < n; i++) {
        if (i >= n_edge) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            in[i] = rng;
        }
        out_u[i] = 0xDEADBEEFu;
        out_f[i] = 0.0f;
    }

    ace_buffer_t bin = NULL, bof = NULL, bou = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(unsigned int), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bof) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(unsigned int), &bou) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, (size_t)n * sizeof(unsigned int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bof, out_f, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bou, out_u, (size_t)n * sizeof(unsigned int)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, bin, bof, bou};
    size_t sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_f32_u32_bits(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bof, out_f, (size_t)n * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bou, out_u, (size_t)n * sizeof(unsigned int)) == ACE_OK);

    for (int i = 0; i < n; i++) {
        unsigned int got_f;
        memcpy(&got_f, &out_f[i], sizeof(got_f));
        ACE_TEST_CHECK_MSG(out_u[i] == in[i] && got_f == in[i],
                           "f32_u32_bits[%d] in=0x%08x out_u=0x%08x out_f=0x%08x",
                           i, in[i], out_u[i], got_f);
    }
    ace_buffer_free(bin);
    ace_buffer_free(bof);
    ace_buffer_free(bou);
    free(in);
    free(out_u);
    free(out_f);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 编译配置 API 测试（全局，不依赖设备）
 * ============================================================================ */

static int check_config_api(ace_device_t dev, void* ud) {
    (void)dev; (void)ud;
    ace_kernel_t k = _ace_get_port_wave_size();
    ACE_TEST_CHECK(k != NULL);

    ace_compile_config_t c1 = {16, 2, 1, 0xAu, 256, 64, 3, 2, 50, 4};
    ACE_TEST_CHECK(ace_kernel_set_config(k, &c1) == ACE_OK);

    ace_compile_config_t got;
    ACE_TEST_CHECK(ace_kernel_get_config(k, &got) == ACE_OK);
    ACE_TEST_CHECK(got.tile_size == 16 && got.unroll == 2 &&
                   got.fast_math == 1 && got.flags == 0xAu &&
                   got.max_threads == 256 && got.max_regs == 64 && got.opt_level == 3 &&
                   got.min_blocks_per_cu == 2 && got.shared_carveout == 50 &&
                   got.vector_width == 4);

    /* 恢复默认 */
    ACE_TEST_CHECK(ace_kernel_set_config(k, NULL) == ACE_OK);
    ACE_TEST_CHECK(ace_kernel_get_config(k, &got) == ACE_OK);
    ace_compile_config_t def = ace_compile_default();
    ACE_TEST_CHECK(got.tile_size == def.tile_size && got.unroll == def.unroll &&
                   got.fast_math == def.fast_math && got.flags == def.flags &&
                   got.max_threads == def.max_threads && got.max_regs == def.max_regs &&
                   got.opt_level == def.opt_level &&
                   got.min_blocks_per_cu == 0 && got.shared_carveout == 0 &&
                   got.vector_width == 0);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 测试用例表
 * ============================================================================ */

/* 不同编译配置下运行同一内核：验证缓存键隔离不串特化、结果仍正确 */
static int test_config_variants(ace_device_t dev, void* ud) {
    (void)ud;
    ace_kernel_t k = _ace_get_port_wave_size();
    ACE_TEST_CHECK(k != NULL);

    /* 六种配置分别运行，每种都应产出合法 wave_size（>=1） */
    ace_compile_config_t configs[7] = {
        {0, 0, 0, 0, 0, 0, 0},          /* 默认 */
        {16, 4, 1, 0, 0, 0, 0},         /* tile+unroll+fast_math */
        {64, 0, 0, 0x10u, 0, 0, 0},     /* 不同 tile + 扩展 flags */
        {0, 0, 0, 0, 256, 0, 0},        /* __launch_bounds__(256) */
        {0, 0, 0, 0, 0, 64, 3},         /* maxrregcount=64 + HIP -O3 */
        {0, 0, 0, 0, 256, 0, 0, 2, 50}, /* occupancy hint + carveout */
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 4},  /* ACE_VEC_WIDTH=4 向量访存特化 */
    };
    for (int ci = 0; ci < 7; ci++) {
        ACE_TEST_CHECK(ace_kernel_set_config(k, &configs[ci]) == ACE_OK);
        ACE_TEST_CHECK(run_wave_size(dev) == ACE_TEST_PASS);
    }
    ace_kernel_set_config(k, NULL);  /* 恢复默认，避免影响后续用例 */
    return ACE_TEST_PASS;
}

static int test_subgroup_reduce(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 256;
    float in[256], os[256], om[256], on[256], ow[256];
    for (int i = 0; i < n; i++) {
        in[i] = (float)((i % 32) + 1);
        os[i] = om[i] = on[i] = ow[i] = -1.0f;
    }
    ace_buffer_t bin = NULL, bos = NULL, bom = NULL, bon = NULL, bow = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(os), &bos) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(om), &bom) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(on), &bon) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(ow), &bow) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bos, bom, bon, bow};
    size_t sizes[] = {sizeof(int), 0, 0, 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_subgroup_reduce(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 6) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bos, os, sizeof(os)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bom, om, sizeof(om)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bon, on, sizeof(on)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bow, ow, sizeof(ow)) == ACE_OK);

    int w = (int)ow[0];
    ACE_TEST_CHECK_MSG(w >= 1 && w <= 32, "subgroup_reduce invalid width=%d", w);
    /* 部分驱动（如 Intel ANV）的 gl_SubgroupSize 上报值与 subgroup 内建实际
     * 执行的 lane 宽度可能不一致。这里验证结果必须严格对应某个 2 的幂子组
     * 宽度 we <= w，且所有 lane 一致——既能捕获跨界串扰/归约错误，又不依赖
     * 驱动对 gl_SubgroupSize 的上报是否与其硬件执行宽度完全一致。 */
    int we = 0;
    for (int cand = w; cand >= 1; cand >>= 1) {
        int ok = 1;
        for (int i = 0; ok && i < n; i++) {
            int base = i - (i % cand);
            float es = 0.f, em = in[base], en = in[base];
            for (int j = 0; j < cand; j++) {
                es += in[base + j];
                if (in[base + j] > em) em = in[base + j];
                if (in[base + j] < en) en = in[base + j];
            }
            if (fabsf(os[i] - es) > 1e-2f || fabsf(om[i] - em) > 1e-4f ||
                fabsf(on[i] - en) > 1e-4f) ok = 0;
        }
        if (ok) { we = cand; break; }
    }
    ACE_TEST_CHECK_MSG(we > 0,
                       "subgroup_reduce no consistent effective width <= %d (sum[0]=%g max[0]=%g min[0]=%g)",
                       w, os[0], om[0], on[0]);
    ace_buffer_free(bin); ace_buffer_free(bos); ace_buffer_free(bom);
    ace_buffer_free(bon); ace_buffer_free(bow);
    return ACE_TEST_PASS;
}

/* 检测设备 subgroup 内建的实际执行宽度是否与 k_wave_size() 一致。
 * 部分驱动（如 Intel ANV）上报 gl_SubgroupSize=32，却按 16 lane 执行
 * subgroup 归约/洗牌；此时下移边界 lane 会读到驱动返回的未定义值。
 * 该探针仅用于测试端判断是否需要跳过边界用例，不影响引擎原语本身。 */
static int subgroup_driver_consistent(ace_device_t dev) {
    const int n = 256;
    float in[256], os[256], om[256], on[256], ow[256];
    for (int i = 0; i < n; i++) {
        in[i] = (float)((i % 32) + 1);
        os[i] = om[i] = on[i] = ow[i] = -1.0f;
    }
    ace_buffer_t bin = NULL, bos = NULL, bom = NULL, bon = NULL, bow = NULL;
    if (ace_buffer_alloc(dev, sizeof(in), &bin) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(os), &bos) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(om), &bom) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(on), &bon) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(ow), &bow) != ACE_OK) return 0;
    ace_buffer_write(bin, in, sizeof(in));
    int arg_n = n;
    void* args[] = {&arg_n, bin, bos, bom, bon, bow};
    size_t sizes[] = {sizeof(int), 0, 0, 0, 0, 0};
    ace_error_t e = ace_kernel_invoke(dev, _ace_get_port_subgroup_reduce(), ACE_DTYPE_FLOAT32,
                                      (size_t)n, args, sizes, 6);
    if (e == ACE_OK) e = ace_device_sync(dev);
    if (e == ACE_OK) {
        ace_buffer_read(bos, os, sizeof(os));
        ace_buffer_read(bom, om, sizeof(om));
        ace_buffer_read(bon, on, sizeof(on));
        ace_buffer_read(bow, ow, sizeof(ow));
    }
    ace_buffer_free(bin); ace_buffer_free(bos); ace_buffer_free(bom);
    ace_buffer_free(bon); ace_buffer_free(bow);
    if (e != ACE_OK) return 0;
    int w = (int)ow[0];
    if (w < 1 || w > 32) return 0;
    /* w 即内核请求的宽度；若全子组归约结果与 w 一致，则驱动宽度自洽 */
    int base = 0;
    float es = 0.f;
    for (int j = 0; j < w; j++) es += in[j];
    (void)base;
    return fabsf(os[0] - es) <= 1e-2f && fabsf(om[0] - (float)w) <= 1e-4f &&
           fabsf(on[0] - 1.0f) <= 1e-4f;
}

/* 固定宽度 subgroup 下移：n=256，in[i]=i+1，有效宽度 w 由内核自报。
 * 子组末尾 lane（i%w == w-1）应返回自身，其余取 in[i+1]。 */
static int test_subgroup_shuffle_down(ace_device_t dev, void* ud) {
    (void)ud;
    if (!subgroup_driver_consistent(dev)) return ACE_TEST_SKIP;
    const int n = 256;
    float in[256], out[256], ow[256];
    for (int i = 0; i < n; i++) { in[i] = (float)(i + 1); out[i] = ow[i] = -1.0f; }
    ace_buffer_t bin = NULL, bo = NULL, bow = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(ow), &bow) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bo, bow};
    size_t sizes[] = {sizeof(int), 0, 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_subgroup_shuffle_down(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 4) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bow, ow, sizeof(ow)) == ACE_OK);

    int w = (int)ow[0];
    ACE_TEST_CHECK_MSG(w >= 1 && w <= 32, "subgroup_shuffle_down invalid width=%d", w);
    for (int i = 0; i < n; i++) {
        float e = (w > 1 && (i % w) != w - 1) ? in[i + 1] : in[i];
        ACE_TEST_CHECK_MSG(fabsf(out[i] - e) <= 1e-4f,
                           "subgroup_shuffle_down[%d] w=%d got=%g expected=%g", i, w, out[i], e);
    }
    ace_buffer_free(bin); ace_buffer_free(bo); ace_buffer_free(bow);
    return ACE_TEST_PASS;
}

static int test_threadfence(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 256;
    float in[256], out[512];
    for (int i = 0; i < n; i++) { in[i] = (float)i; out[i] = out[n + i] = -1.0f; }
    ace_buffer_t bin = NULL, bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(in), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, sizeof(in)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, sizeof(out)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bin, bo};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_threadfence(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(fabsf(out[i] - (in[i] + 1.0f)) <= 1e-4f,
                           "threadfence[%d] got=%g expected=%g", i, out[i], in[i] + 1.0f);
        ACE_TEST_CHECK_MSG(fabsf(out[n + i] - (in[i] * 2.0f)) <= 1e-4f,
                           "threadfence_system[%d] got=%g expected=%g", i, out[n + i], in[i] * 2.0f);
    }
    ace_buffer_free(bin); ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static int test_lane_id(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 64;
    int lanes[64];
    float waves[64];
    for (int i = 0; i < n; i++) { lanes[i] = -1; waves[i] = -1.0f; }
    ace_buffer_t bl = NULL, bw = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(lanes), &bl) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(waves), &bw) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bl, bw};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_lane_id(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bl, lanes, sizeof(lanes)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bw, waves, sizeof(waves)) == ACE_OK);
    for (int i = 0; i < n; i++) {
        ACE_TEST_CHECK_MSG(lanes[i] >= 0 && lanes[i] < 32,
                           "lane_id[%d]=%d out of [0,32)", i, lanes[i]);
        ACE_TEST_CHECK_MSG(waves[i] >= 1.0f, "wave_size[%d]=%g < 1", i, waves[i]);
        if (waves[i] == 1.0f)
            ACE_TEST_CHECK_MSG(lanes[i] == 0, "wave=1 requires lane_id=0, got %d", lanes[i]);
    }
    ace_buffer_free(bl); ace_buffer_free(bw);
    return ACE_TEST_PASS;
}

static int test_clock_ns(ace_device_t dev, void* ud) {
    (void)ud;
    /* 宿主侧 CPU 单调时钟自检 */
    unsigned long long t0 = ace_cpu_clock_ns();
    unsigned long long t1 = ace_cpu_clock_ns();
    ACE_TEST_CHECK_MSG(t1 >= t0, "ace_cpu_clock_ns not monotonic");

    const int n = 32;
    float out[32];
    for (int i = 0; i < n; i++) out[i] = -1.0f;
    ace_buffer_t bo = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, sizeof(out)) == ACE_OK);
    int arg_n = n;
    void* args[] = {&arg_n, bo};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_clock_ns(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);
    for (int i = 0; i < n; i++)
        ACE_TEST_CHECK_MSG(out[i] >= 0.0f, "k_clock_ns[%d]=%g negative", i, out[i]);
    ace_buffer_free(bo);
    return ACE_TEST_PASS;
}

static unsigned int pack_f16x2(float lo, float hi) {
    return (unsigned int)ace_float_to_float16(lo) |
           ((unsigned int)ace_float_to_float16(hi) << 16);
}

static float ref_a(int row, int k) { return (float)((row + k) % 7) - 3.0f; }
static float ref_b(int col, int k) { return (float)((col * 3 + k) % 5) - 2.0f; }

static int test_mma_f16(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 32;
    unsigned int A[16 * 8], B[32 * 8];
    /* A[row][2p], A[row][2p+1] 打包为 half2，行步长 lda=8 */
    for (int row = 0; row < 16; ++row)
        for (int p = 0; p < 8; ++p)
            A[row * 8 + p] = pack_f16x2(ref_a(row, 2 * p), ref_a(row, 2 * p + 1));
    /* B[col][2p], B[col][2p+1] 打包为 half2，行步长 ldb=8 */
    for (int col = 0; col < 32; ++col)
        for (int p = 0; p < 8; ++p)
            B[col * 8 + p] = pack_f16x2(ref_b(col, 2 * p), ref_b(col, 2 * p + 1));

    float out[32 * 16];
    int lanes[32];
    for (int i = 0; i < 32 * 16; i++) out[i] = -1.0f;
    for (int i = 0; i < n; i++) lanes[i] = -1;

    ace_buffer_t ba = NULL, bb = NULL, bo = NULL, bl = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(A), &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(B), &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &bo) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(lanes), &bl) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, A, sizeof(A)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, B, sizeof(B)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bo, out, sizeof(out)) == ACE_OK);

    int arg_n = n;
    void* args[] = {&arg_n, ba, bb, bo, bl};
    size_t sizes[] = {sizeof(int), 0, 0, 0, 0};
    ace_launch_config_t lcfg = ace_launch_1d((size_t)n, (size_t)n);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_port_mma_f16(), ACE_DTYPE_FLOAT32,
                                     &lcfg, args, sizes, 5) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bo, out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bl, lanes, sizeof(lanes)) == ACE_OK);

    for (int i = 0; i < n; ++i) {
        int lane = lanes[i];
        ACE_TEST_CHECK_MSG(lane >= 0 && lane < 32, "mma lane[%d]=%d", i, lane);
        int g = lane >> 2, t = lane & 3;
        for (int j = 0; j < 4; ++j) {
            int c0 = j * 8 + t * 2, c1 = c0 + 1;
            float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
            for (int k = 0; k < 16; ++k) {
                float av0 = ref_a(g, k), av1 = ref_a(g + 8, k);
                float bv0 = ref_b(c0, k), bv1 = ref_b(c1, k);
                e0 += av0 * bv0; e1 += av0 * bv1;
                e2 += av1 * bv0; e3 += av1 * bv1;
            }
            float exp[] = {e0, e1, e2, e3};
            for (int q = 0; q < 4; ++q) {
                float got = out[i * 16 + j * 4 + q];
                ACE_TEST_CHECK_MSG(fabsf(got - exp[q]) <= 1e-4f,
                                   "mma_f16[%d lane=%d j=%d q=%d] got=%g expected=%g",
                                   i, lane, j, q, got, exp[q]);
            }
        }
    }
    ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bo); ace_buffer_free(bl);
    return ACE_TEST_PASS;
}

static int test_wave_size(ace_device_t dev, void* ud) { (void)ud; return run_wave_size(dev); }
static int test_shuffle_self(ace_device_t dev, void* ud) { (void)ud; return run_shuffle_self(dev); }
static int test_shuffle_down(ace_device_t dev, void* ud) { (void)ud; return run_shuffle_down(dev); }
static int test_ballot(ace_device_t dev, void* ud) { (void)ud; return run_ballot(dev); }
static int test_atomic_add(ace_device_t dev, void* ud) { (void)ud; return run_atomic_add(dev); }
static int test_atomic_add_parallel(ace_device_t dev, void* ud) { (void)ud; return run_atomic_add_parallel(dev); }
static int test_vsum4(ace_device_t dev, void* ud) { (void)ud; return run_vsum4(dev); }
static int test_vfill4(ace_device_t dev, void* ud) { (void)ud; return run_vfill4(dev); }
static int test_loop_unroll(ace_device_t dev, void* ud) { (void)ud; return run_loop_unroll(dev); }
static int test_f16_to_f32(ace_device_t dev, void* ud) { (void)ud; return run_f16_to_f32(dev); }
static int test_f32_to_f16(ace_device_t dev, void* ud) { (void)ud; return run_f32_to_f16(dev); }
static int test_f32_u32_bits(ace_device_t dev, void* ud) { (void)ud; return run_f32_u32_bits(dev); }

/* 大容量共享内存：设备声明上限内的尺寸必须全部正确；超限尺寸跳过。 */
static int run_shared_sweep_size(ace_device_t dev, ace_kernel_t k, int count,
                                 const char* label) {
    ace_device_props_t props;
    ACE_TEST_CHECK(ace_device_props(dev, &props) == ACE_OK);
    size_t bytes = (size_t)count * sizeof(float);
    if (props.max_shared_memory > 0 && bytes > props.max_shared_memory) {
        printf("    skip %s LDS: %zuB > 设备上限 %zuB\n", label, bytes,
               props.max_shared_memory);
        return ACE_TEST_SKIP;
    }

    const int block = 256, nrows = 64;
    size_t in_n = (size_t)nrows * (size_t)count;
    float* in = (float*)malloc(in_n * sizeof(float));
    float* out = (float*)malloc(in_n * sizeof(float));
    ACE_TEST_CHECK_MSG(in && out, "%s: 宿主内存不足", label);
    for (size_t i = 0; i < in_n; i++) in[i] = (float)(i % 251);
    memset(out, 0, in_n * sizeof(float));

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_n * sizeof(float), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_n * sizeof(float), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, in_n * sizeof(float)) == ACE_OK);

    int arg_k = count;
    void* args[] = {&arg_k, bin, bout};
    size_t sizes[] = {sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)nrows * block, (size_t)block);
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args,
                                         sizes, 3) == ACE_OK,
                       "%s LDS launch 失败", label);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, in_n * sizeof(float)) == ACE_OK);

    /* 数据往返逐元素校验（值为 ≤250 的整数，fp16/bf16/fp32 均精确表示） */
    for (size_t i = 0; i < in_n; i++) {
        ACE_TEST_CHECK_MSG(fabsf(out[i] - in[i]) < 1e-3f,
                           "%s LDS 往返错误 [%zu]: got=%g expected=%g",
                           label, i, out[i], in[i]);
    }
    free(in);
    free(out);
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

static int test_shared_8k(ace_device_t dev, void* ud) {
    (void)ud; return run_shared_sweep_size(dev, _ace_get_port_shared_8k(), 2048, "8KB");
}
static int test_shared_16k(ace_device_t dev, void* ud) {
    (void)ud; return run_shared_sweep_size(dev, _ace_get_port_shared_16k(), 4096, "16KB");
}
static int test_shared_32k(ace_device_t dev, void* ud) {
    (void)ud; return run_shared_sweep_size(dev, _ace_get_port_shared_32k(), 8192, "32KB");
}
static int test_shared_64k(ace_device_t dev, void* ud) {
    (void)ud; return run_shared_sweep_size(dev, _ace_get_port_shared_64k(), 16384, "64KB");
}

/* 自适应共享内存：宿主规划与内核 ACE_SHARED_ELEMS 同源恒等校验。 */
static int run_shared_adaptive_case(ace_device_t dev, ace_kernel_t k,
                                    size_t bytes_per_item, size_t max_items,
                                    const char* label) {
    ace_device_props_t props;
    ACE_TEST_CHECK(ace_device_props(dev, &props) == ACE_OK);
    size_t max_shared = props.max_shared_memory ? (size_t)props.max_shared_memory : 32768u;
    size_t per_cu = props.max_shared_memory_per_cu ? (size_t)props.max_shared_memory_per_cu : max_shared;
    size_t budget = ACE_SHARED_POLICY_BUDGET(max_shared, per_cu, ACE_SHARED_POLICY_BLOCKS_PER_CU);
    ACE_TEST_CHECK_MSG(bytes_per_item <= budget, "%s: bytes_per_item > budget", label);

    const size_t nrows = 8;
    ace_shared_plan_t p0, plan;
    ACE_TEST_CHECK_MSG(ace_shared_plan_1d(dev, k, nrows * 256, bytes_per_item, max_items,
                                          &p0) == ACE_OK,
                       "%s: initial plan failed", label);
    ACE_TEST_CHECK_MSG(p0.budget_bytes == budget,
                       "%s: budget mismatch host=%zu props=%zu", label, p0.budget_bytes, budget);
    ACE_TEST_CHECK_MSG(ace_shared_plan_1d(dev, k, nrows * p0.block, bytes_per_item, max_items,
                                          &plan) == ACE_OK,
                       "%s: final plan failed", label);
    ACE_TEST_CHECK_MSG(plan.grid == nrows && plan.block == p0.block,
                       "%s: plan geometry mismatch grid=%zu block=%zu", label, plan.grid, plan.block);
    ACE_TEST_CHECK_MSG(plan.tile_elems * bytes_per_item <= budget,
                       "%s: tile exceeds budget: %zu*%zu > %zu",
                       label, plan.tile_elems, bytes_per_item, budget);
    if (max_items > 0) {
        ACE_TEST_CHECK_MSG(plan.tile_elems <= max_items, "%s: tile exceeds max_items", label);
    }

    size_t total = nrows * plan.tile_elems;
    float* in = (float*)malloc(total * sizeof(float));
    float* out = (float*)malloc(total * sizeof(float));
    ACE_TEST_CHECK_MSG(in && out, "%s: host memory insufficient", label);
    for (size_t i = 0; i < total; i++) in[i] = (float)(i % 251);
    memset(out, 0, total * sizeof(float));
    int meta = -1;

    ace_buffer_t bin = NULL, bout = NULL, bmeta = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, total * sizeof(float), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, total * sizeof(float), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(int), &bmeta) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, total * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bmeta, &meta, sizeof(int)) == ACE_OK);

    void* args[] = {bin, bout, bmeta};
    size_t sizes[] = {0, 0, 0};
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &plan.cfg, args,
                                         sizes, 3) == ACE_OK,
                       "%s: launch failed", label);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, total * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bmeta, &meta, sizeof(int)) == ACE_OK);

    ACE_TEST_CHECK_MSG(meta == (int)plan.tile_elems,
                       "%s: kernel ACE_SHARED_ELEMS=%d != host plan=%zu",
                       label, meta, plan.tile_elems);
    for (size_t i = 0; i < total; i++) {
        ACE_TEST_CHECK_MSG(fabsf(out[i] - (in[i] + 1.0f)) < 1e-5f,
                           "%s: adaptive shared roundtrip error [%zu]: got=%g expected=%g",
                           label, i, out[i], in[i] + 1.0f);
    }

    free(in); free(out);
    ace_buffer_free(bin); ace_buffer_free(bout); ace_buffer_free(bmeta);
    return ACE_TEST_PASS;
}

static int test_shared_adaptive(ace_device_t dev, void* ud) {
    (void)ud;
    return run_shared_adaptive_case(dev, _ace_get_port_shared_adaptive(), 4, 0, "adaptive");
}
static int test_shared_adaptive_cap(ace_device_t dev, void* ud) {
    (void)ud;
    return run_shared_adaptive_case(dev, _ace_get_port_shared_adaptive_cap(), 4, 128, "adaptive_cap");
}

/* 规划 API 的输入与预算边界诊断：单元素即超预算时明确拒绝，不崩溃、不静默钳制。 */
static int test_shared_adaptive_limits(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t props;
    ACE_TEST_CHECK(ace_device_props(dev, &props) == ACE_OK);
    size_t max_shared = props.max_shared_memory ? (size_t)props.max_shared_memory : 32768u;
    size_t per_cu = props.max_shared_memory_per_cu ? (size_t)props.max_shared_memory_per_cu : max_shared;
    size_t budget = ACE_SHARED_POLICY_BUDGET(max_shared, per_cu, ACE_SHARED_POLICY_BLOCKS_PER_CU);
    ace_shared_plan_t plan;
    ACE_TEST_CHECK(ace_shared_plan_1d(NULL, NULL, 256, 4, 0, &plan) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_shared_plan_1d(dev, NULL, 256, 0, 0, &plan) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_shared_plan_1d(dev, NULL, 256, budget + 4, 0, &plan)
                   == ACE_ERROR_NOT_SUPPORTED);
    ACE_TEST_CHECK(ace_shared_plan_1d(dev, NULL, 0, 4, 0, &plan) == ACE_OK);
    ACE_TEST_CHECK_MSG(plan.grid >= 1 && plan.tile_elems >= 1,
                       "n=0 plan geometry invalid: grid=%zu tile=%zu",
                       plan.grid, plan.tile_elems);
    return ACE_TEST_PASS;
}

/* 视图一致性：内核参数/同步读写/填充/拷贝/释放安全全部按视图数据区
 * 寻址；越界视图拒绝。盯住 ace_buffer_offset 的跨后端语义（Vulkan 经
 * descriptor 偏移、CPU/CUDA/HIP 经各自地址空间，调用方不区分设备）。 */
static int test_buffer_offset_view(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 1024, off = 128, vsize = n - off;
    float base[1024], tmp[1024];
    for (int i = 0; i < n; i++) base[i] = (float)i;

    ace_buffer_t buf = NULL, view = NULL, view2 = NULL, obuf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &buf) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(buf, base, sizeof(base)) == ACE_OK);

    /* 越界视图必须拒绝 */
    ace_buffer_t bad = NULL;
    ACE_TEST_CHECK(ace_buffer_offset(buf, (size_t)n * sizeof(float) + 4, 0, &bad)
                   == ACE_ERROR_INVALID);

    ACE_TEST_CHECK(ace_buffer_offset(buf, (size_t)off * sizeof(float),
                                     (size_t)vsize * sizeof(float), &view) == ACE_OK);

    /* 1) 内核参数：内核只能看到视图数据区 */
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)vsize * sizeof(float), &obuf) == ACE_OK);
    int arg_n = vsize;
    void* args[] = {&arg_n, view, obuf};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_view_scale(), ACE_DTYPE_FLOAT32,
                                     (size_t)vsize, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(obuf, tmp, (size_t)vsize * sizeof(float)) == ACE_OK);
    for (int i = 0; i < vsize; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - 2.0f * (float)(off + i)) < 1e-2f,
                           "视图内核 out[%d]=%g 期望=%g", i, tmp[i], 2.0f * (off + i));

    /* 2) 视图读：读视图数据区而非底层起始处 */
    ACE_TEST_CHECK(ace_buffer_read(view, tmp, (size_t)vsize * sizeof(float)) == ACE_OK);
    for (int i = 0; i < vsize; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)(off + i)) < 1e-3f,
                           "视图读[%d]=%g 期望=%g", i, tmp[i], (float)(off + i));

    /* 3) 视图写：写入视图数据区，底层前段不受影响 */
    for (int i = 0; i < vsize; i++) tmp[i] = (float)(1000 + i);
    ACE_TEST_CHECK(ace_buffer_write(view, tmp, (size_t)vsize * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(buf, tmp, sizeof(tmp)) == ACE_OK);
    for (int i = 0; i < off; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)i) < 1e-3f,
                           "视图写破坏底层前段 at %d: %g", i, tmp[i]);
    for (int i = off; i < n; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)(1000 + i - off)) < 1e-3f,
                           "视图写区域错误 at %d: %g", i, tmp[i]);

    /* 4) 视图填充：偏移相对视图数据区，不越出视图 */
    ACE_TEST_CHECK(ace_buffer_memset(view, 0, 0, (size_t)64 * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(buf, tmp, sizeof(tmp)) == ACE_OK);
    for (int i = off; i < off + 64; i++)
        ACE_TEST_CHECK_MSG(tmp[i] == 0.0f, "视图填充错误 at %d: %g", i, tmp[i]);
    for (int i = off + 64; i < n; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)(1000 + i - off)) < 1e-3f,
                           "视图填充越界 at %d: %g", i, tmp[i]);

    /* 5) 同设备视图间拷贝：view2 来自另一独立底层缓冲且偏移不同
     * （off2=100 != off=128）。若后端忽略任一视图偏移，读回内容必然
     * 错位（源读错区域或目的写错区域），测试双向严格。 */
    const int off2 = 100;
    ace_buffer_t buf2 = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &buf2) == ACE_OK);
    for (int i = 0; i < n; i++) tmp[i] = -1.0f;
    ACE_TEST_CHECK(ace_buffer_write(buf2, tmp, sizeof(tmp)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_offset(buf2, (size_t)off2 * sizeof(float),
                                     (size_t)vsize * sizeof(float), &view2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_copy(view2, view, (size_t)vsize * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(view2, tmp, (size_t)vsize * sizeof(float)) == ACE_OK);
    for (int i = 0; i < vsize; i++) {
        float expect = (i < 64) ? 0.0f : (float)(1000 + i);
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - expect) < 1e-3f,
                           "视图拷贝[%d]=%g 期望=%g", i, tmp[i], expect);
    }
    /* 拷贝不得触及 view2 数据区之外的底层区域 */
    ACE_TEST_CHECK(ace_buffer_read(buf2, tmp, sizeof(tmp)) == ACE_OK);
    for (int i = 0; i < off2; i++)
        ACE_TEST_CHECK_MSG(tmp[i] == -1.0f, "视图拷贝破坏底层前段 at %d: %g", i, tmp[i]);
    for (int i = off2 + vsize; i < n; i++)
        ACE_TEST_CHECK_MSG(tmp[i] == -1.0f, "视图拷贝越界 at %d: %g", i, tmp[i]);

    /* 6) 释放视图不影响底层缓冲：buf 须完整保留步骤 3/4 写入的内容 */
    ace_buffer_free(view);
    ace_buffer_free(view2);
    ace_buffer_free(obuf);
    ace_buffer_free(buf2);
    ACE_TEST_CHECK(ace_buffer_read(buf, tmp, sizeof(tmp)) == ACE_OK);
    for (int i = 0; i < off; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)i) < 1e-3f,
                           "视图释放后底层前段被破坏 at %d: %g", i, tmp[i]);
    for (int i = off; i < off + 64; i++)
        ACE_TEST_CHECK_MSG(tmp[i] == 0.0f,
                           "视图释放后填充区被破坏 at %d: %g", i, tmp[i]);
    for (int i = off + 64; i < n; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)(1000 + i - off)) < 1e-3f,
                           "视图释放后写入区被破坏 at %d: %g", i, tmp[i]);
    ace_buffer_free(buf);
    return ACE_TEST_PASS;
}

/* 嵌套视图：对视图再取视图时偏移必须累加，语义等价于从底层缓冲直接取同一区间。 */
static int test_buffer_offset_nested_view(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 1024, off1 = 64, off2 = 128, vsize = 256;
    float base[1024], tmp[1024];
    for (int i = 0; i < n; i++) base[i] = (float)i;

    ace_buffer_t buf = NULL, view = NULL, nested = NULL, obuf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &buf) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(buf, base, sizeof(base)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_offset(buf, (size_t)off1 * sizeof(float),
                                     (size_t)(n - off1) * sizeof(float), &view) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_offset(view, (size_t)off2 * sizeof(float),
                                     (size_t)vsize * sizeof(float), &nested) == ACE_OK);

    /* 1) 视图读：必须落在底层 [off1+off2, ...) */
    ACE_TEST_CHECK(ace_buffer_read(nested, tmp, (size_t)vsize * sizeof(float)) == ACE_OK);
    for (int i = 0; i < vsize; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)(off1 + off2 + i)) < 1e-3f,
                           "嵌套视图读[%d]=%g 期望=%g", i, tmp[i], (float)(off1 + off2 + i));

    /* 2) 内核参数：以嵌套视图为输入 */
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)vsize * sizeof(float), &obuf) == ACE_OK);
    int arg_n = vsize;
    void* args[] = {&arg_n, nested, obuf};
    size_t sizes[] = {sizeof(int), 0, 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_port_view_scale(), ACE_DTYPE_FLOAT32,
                                     (size_t)vsize, args, sizes, 3) == ACE_OK);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(obuf, tmp, (size_t)vsize * sizeof(float)) == ACE_OK);
    for (int i = 0; i < vsize; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - 2.0f * (float)(off1 + off2 + i)) < 1e-2f,
                           "嵌套视图内核[%d]=%g 期望=%g", i, tmp[i],
                           2.0f * (float)(off1 + off2 + i));

    /* 3) 视图填充：只影响底层 [off1+off2, off1+off2+vsize) */
    ACE_TEST_CHECK(ace_buffer_memset(nested, 0, 0, (size_t)vsize * sizeof(float)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(buf, tmp, sizeof(tmp)) == ACE_OK);
    for (int i = off1 + off2; i < off1 + off2 + vsize; i++)
        ACE_TEST_CHECK_MSG(tmp[i] == 0.0f, "嵌套视图填充错误 at %d: %g", i, tmp[i]);
    for (int i = 0; i < off1 + off2; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)i) < 1e-3f,
                           "嵌套视图填充破坏前段 at %d: %g", i, tmp[i]);
    for (int i = off1 + off2 + vsize; i < n; i++)
        ACE_TEST_CHECK_MSG(fabsf(tmp[i] - (float)i) < 1e-3f,
                           "嵌套视图填充越界 at %d: %g", i, tmp[i]);

    ace_buffer_free(nested);
    ace_buffer_free(view);
    ace_buffer_free(obuf);
    ace_buffer_free(buf);
    return ACE_TEST_PASS;
}

static ace_test_case_t cases[] = {
    {"threadfence",        test_threadfence,        NULL},
    {"wave_size",          test_wave_size,          NULL},
    {"shuffle_self",       test_shuffle_self,       NULL},
    {"shuffle_down",       test_shuffle_down,       NULL},
    {"subgroup_reduce",    test_subgroup_reduce,    NULL},
    {"subgroup_shuffle_down", test_subgroup_shuffle_down, NULL},
    {"ballot",             test_ballot,             NULL},
    {"atomic_add",         test_atomic_add,         NULL},
    {"atomic_add_parallel", test_atomic_add_parallel, NULL},
    {"reduce_sum",         test_reduce_sum,         NULL},
    {"reduce_max",         test_reduce_max,         NULL},
    {"reduce_min",         test_reduce_min,         NULL},
    {"reduce_odd",         test_reduce_odd,         NULL},
    {"reduce_big",         test_reduce_big,         NULL},
    {"scan",               test_scan,               NULL},
    {"scan_odd",           test_scan_odd,           NULL},
    {"scan_big",           test_scan_big,           NULL},
    {"dot4_i8",            test_dot4_i8,            NULL},
    {"vsum4",              test_vsum4,              NULL},
    {"vfill4",             test_vfill4,             NULL},
    {"loop_unroll",        test_loop_unroll,        NULL},
    {"f16_to_f32",         test_f16_to_f32,         NULL},
    {"f32_to_f16",         test_f32_to_f16,         NULL},
    {"f32_u32_bits",       test_f32_u32_bits,       NULL},
    {"lane_id",            test_lane_id,            NULL},
    {"clock_ns",           test_clock_ns,           NULL},
    {"mma_f16_16x32x16",   test_mma_f16,            NULL},
    {"config_variants",    test_config_variants,    NULL},
    {"shared_lds_8k",      test_shared_8k,          NULL},
    {"shared_lds_16k",     test_shared_16k,         NULL},
    {"shared_lds_32k",     test_shared_32k,         NULL},
    {"shared_lds_64k",     test_shared_64k,         NULL},
    {"shared_adaptive",            test_shared_adaptive,            NULL},
    {"shared_adaptive_cap",        test_shared_adaptive_cap,        NULL},
    {"shared_adaptive_limits",     test_shared_adaptive_limits,     NULL},
    {"buffer_offset_view", test_buffer_offset_view, NULL},
    {"buffer_offset_nested_view", test_buffer_offset_nested_view, NULL},
};

int main(void) {
    ace_test_case_t global_cases[] = {
        {"compile_config_api", check_config_api, NULL},
    };
    if (ace_test_run_once("Compile Config Tests", global_cases, 1) != 0) {
        return 1;
    }
    return ace_test_run_devices("Portability Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
