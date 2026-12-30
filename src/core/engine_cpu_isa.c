/**
 * @file engine_cpu_isa.c
 * @brief OPT-T09：CPU ISA 能力探测、确定性覆盖与运行时分派表
 *
 * 设计目的（与项目"设备差异内化"原则一致）：
 *   调用者与内核作者不感知 CPU 指令集差异——框架在运行期探测 ISA 能力
 *   （SSE2/AVX/AVX2/AVX512F/VNNI/NEON），按能力选择原语实现并通过函数表
 *   分派；上层 ACE_KERNEL 源码在五端保持同一份。
 *
 *   确定性覆盖：环境变量 ACE_FORCE_CPU_ISA 可把能力**降级**到指定层级
 *   （base/avx/avx2/avx512/vnni/all；未知值不限）。降级只会影响分派到的
 *   实现选择，不改变任何原语语义——用于回归测试与故障定位（对齐 Strata
 *   STRATA_FORCE_ISA 的工程实践）。覆盖只能收窄、不能伪造硬件不具备的
 *   能力位，保证确定性。
 */
#include "ace.h"
#include "engine_internal.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
  #include <intrin.h>
#endif

/* ---------------------------------------------------------------------------
 * 能力位（与 include/ace.h 的定义一致；此处重复定义避免头文件膨胀）
 * ------------------------------------------------------------------------- */
#define ISA_SSE2    ACE_CPU_ISA_SSE2
#define ISA_AVX     ACE_CPU_ISA_AVX
#define ISA_AVX2    ACE_CPU_ISA_AVX2
#define ISA_AVX512F ACE_CPU_ISA_AVX512F
#define ISA_VNNI    ACE_CPU_ISA_VNNI
#define ISA_NEON    ACE_CPU_ISA_NEON
#define ISA_FMA     ACE_CPU_ISA_FMA

/* ---------------------------------------------------------------------------
 * 原语实现：可移植基线 + ISA 特化变体（语义逐位一致，仅实现路径不同）
 *
 * 累加按 unsigned 中间量进行、末尾重解释为 int：与 GPU 后端 32 位回绕
 * 语义一致，且避免 C 标准下有符号整数溢出 UB 被编译器假设"未发生"而
 * 在不同实现间产生位级分歧（pshufb 符号扩展 vs 掩码截断在极端值下差 1）。
 * ------------------------------------------------------------------------- */
static int dot4_i8_portable(int a, int b, int c) {
    return ace_detail_dot4_i8(a, b, c);
}

/* 单次标量 dot4 的 AVX2 分派已移除：A/B 实测（OPT-A06 / PERFORMANCE.md §2.8.11）
 * 其四 lane 展开开销高于可移植标量路径（0.8002 vs 0.5766 ms，1.39× 回退），
 * 且内核热路径 k_dot4_i8 / k_vdot4_i8 已改为 ace.h 内联，不再跨 DLL 调用。
 * 能力位探测与分派表保留，供未来真正适合 SIMD 的打包/多 lane 原语使用。 */

/* ---------------------------------------------------------------------------
 * 运行时分派表：按 ISA 能力选择实现；初始化一次，之后只读
 * （ace_cpu_isa_fns_t 定义见 engine_internal.h）
 * ------------------------------------------------------------------------- */
static ace_cpu_isa_fns_t g_fns;
/* 0 = 未初始化。x86-64 基线必含 SSE2、ARM 基线必含 NEON，故探测结果恒非零；
 * ACE_FORCE_CPU_ISA=base 等覆盖亦保留基线位，不可能得到 0。
 * 极端情形（未来新增 ISA 且覆盖掩码为空）下允许重复探测，语义仍确定性。 */
static uint64_t g_caps;

static uint64_t isa_detect(void) {
    uint64_t caps = 0;
#if defined(__x86_64__) || defined(__i386__)
    caps |= ISA_SSE2;            /* x86-64 基线即含 SSE2 */
  #if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx"))     caps |= ISA_AVX;
    if (__builtin_cpu_supports("fma"))     caps |= ISA_FMA;
    if (__builtin_cpu_supports("avx2"))    caps |= ISA_AVX2;
    if (__builtin_cpu_supports("avx512f")) caps |= ISA_AVX512F;
    if (__builtin_cpu_supports("avx512vnni")) caps |= ISA_VNNI;
  #elif defined(_MSC_VER)
    int info[4];
    __cpuid(info, 1);
    /* ECX bit 27 = OSXSAVE, bit 28 = AVX；XGETBV 确认 OS 使能 */
    if ((info[2] & (1 << 27)) && (info[2] & (1 << 28))) {
        unsigned long long xgetbv = _xgetbv(0);
        if ((xgetbv & 0x6) == 0x6) {
            caps |= ISA_AVX;
            if (info[2] & (1 << 12)) caps |= ISA_FMA;
        }
    }
    __cpuidex(info, 7, 0);
    if ((info[1] & (1 << 5)) && (caps & ISA_AVX)) caps |= ISA_AVX2;
    if ((info[1] & (1 << 16)) && (info[1] & (1 << 17)) && (info[1] & (1 << 30)))
        caps |= ISA_AVX512F;
    if (caps & ISA_AVX512F) {
        /* CPUID.(EAX=7,ECX=1):EAX bit 4 = AVX512_VNNI（Leaf 7 子叶 1） */
        int info2[4];
        __cpuidex(info2, 7, 1);
        if (info2[0] & (1 << 4)) caps |= ISA_VNNI;
    }
  #endif
#elif defined(__aarch64__) || defined(__arm__)
    caps |= ISA_NEON;            /* ARMv8 基线必含 NEON */
#endif
    return caps;
}

/* ACE_FORCE_CPU_ISA：确定性降级覆盖。返回需要保留的能力位掩码。 */
static uint64_t isa_apply_override(uint64_t caps) {
    const char* f = getenv("ACE_FORCE_CPU_ISA");
    if (!f || !*f) return caps;
    uint64_t mask;
    if (strcmp(f, "base") == 0)        mask = ISA_SSE2 | ISA_NEON;
    else if (strcmp(f, "avx") == 0)    mask = ISA_SSE2 | ISA_NEON | ISA_AVX | ISA_FMA;
    else if (strcmp(f, "avx2") == 0)   mask = ISA_SSE2 | ISA_NEON | ISA_AVX | ISA_FMA | ISA_AVX2;
    else if (strcmp(f, "avx512") == 0) mask = ISA_SSE2 | ISA_NEON | ISA_AVX | ISA_FMA | ISA_AVX2 | ISA_AVX512F;
    else if (strcmp(f, "vnni") == 0)   mask = ISA_SSE2 | ISA_NEON | ISA_AVX | ISA_FMA | ISA_AVX2 | ISA_AVX512F | ISA_VNNI;
    else return caps;              /* 未知值：不限（确定性：行为同未设置） */
    return caps & mask;            /* 只降级，不伪造 */
}

static void isa_init(void) {
    uint64_t caps = isa_apply_override(isa_detect());
    g_fns.dot4_i8 = dot4_i8_portable;
    __atomic_store_n(&g_caps, caps, __ATOMIC_RELEASE);
}

uint64_t ace_cpu_isa_caps(void) {
    uint64_t caps = __atomic_load_n(&g_caps, __ATOMIC_ACQUIRE);
    if (caps == 0) {
        isa_init();
        caps = __atomic_load_n(&g_caps, __ATOMIC_ACQUIRE);
    }
    return caps;
}

const ace_cpu_isa_fns_t* ace_cpu_isa_fns(void) {
    (void)ace_cpu_isa_caps();   /* 确保已初始化 */
    return &g_fns;
}