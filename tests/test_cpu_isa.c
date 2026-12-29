/**
 * @file test_cpu_isa.c
 * @brief OPT-T09：CPU ISA 分层探测与运行时分派验证（全局测试，无需设备）
 *
 * 验证点（对齐"设备差异内化"原则）：
 *  1. ace_cpu_isa_caps() 能力位自洽：位序单调（AVX512F ⇒ AVX2 ⇒ AVX ⇒ SSE2，
 *     x86-64；aarch64 必有 NEON），且不含任何未定义位；
 *  2. ACE_FORCE_CPU_ISA=base 确定性降级：探测结果只剩基线位；
 *     降级后 dot4_i8 与可移植参考实现仍逐位一致——分派路径切换不改变语义；
 *  3. 原生（未覆盖）分派路径与可移植参考实现逐位一致（随机 + 边界样本）。
 *
 * 同一可执行文件由 ctest 以两种环境注册：普通（验证原生能力）与
 * ACE_FORCE_CPU_ISA=base（验证降级路径语义不变）。
 */
#include "ace_test.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* 可移植参考实现：与 engine_cpu_isa.c 中 dot4_i8_portable / AVX2 变体
 * 语义一致（int 累加按有符号回绕语义比较，不触发有符号溢出 UB），
 * 亦即 OPT-T09 之前 ace_cpu_dot4_i8 的原始标量实现。 */
static int dot4_ref(int a, int b, int c) {
    unsigned int s = (unsigned int)c;
    s += (unsigned int)(int)(signed char)(a & 255) * (unsigned int)(int)(signed char)(b & 255);
    s += (unsigned int)(int)(signed char)((a >> 8) & 255) * (unsigned int)(int)(signed char)((b >> 8) & 255);
    s += (unsigned int)(int)(signed char)((a >> 16) & 255) * (unsigned int)(int)(signed char)((b >> 16) & 255);
    s += (unsigned int)(int)(signed char)((a >> 24) & 255) * (unsigned int)(int)(signed char)((b >> 24) & 255);
    return (int)s;
}

/* ---------------------------------------------------------------------------
 * 1. 能力位自洽性
 * ------------------------------------------------------------------------- */
#define ISA_KNOWN_BITS (ACE_CPU_ISA_SSE2 | ACE_CPU_ISA_AVX | ACE_CPU_ISA_AVX2 | \
                        ACE_CPU_ISA_AVX512F | ACE_CPU_ISA_VNNI | ACE_CPU_ISA_NEON | \
                        ACE_CPU_ISA_FMA)

static int test_caps_sane(ace_device_t dev, void* user_data) {
    (void)dev; (void)user_data;
    uint64_t caps = ace_cpu_isa_caps();

    /* 只允许已知位 */
    ACE_TEST_CHECK_MSG((caps & ~ISA_KNOWN_BITS) == 0,
                       "unknown ISA bits set: 0x%llx", (unsigned long long)caps);

#if defined(__x86_64__) || defined(__i386__)
    /* x86-64 基线即含 SSE2 */
    ACE_TEST_CHECK_MSG((caps & ACE_CPU_ISA_SSE2) != 0, "SSE2 baseline missing on x86-64");
    /* 位序单调：高层能力蕴含低层能力 */
    ACE_TEST_CHECK_MSG(!(caps & ACE_CPU_ISA_FMA) || (caps & ACE_CPU_ISA_AVX),
                       "FMA without AVX");
    ACE_TEST_CHECK_MSG(!(caps & ACE_CPU_ISA_AVX2) || (caps & ACE_CPU_ISA_AVX),
                       "AVX2 without AVX");
    ACE_TEST_CHECK_MSG(!(caps & ACE_CPU_ISA_AVX) || (caps & ACE_CPU_ISA_SSE2),
                       "AVX without SSE2");
    ACE_TEST_CHECK_MSG(!(caps & ACE_CPU_ISA_AVX512F) || (caps & ACE_CPU_ISA_AVX2),
                       "AVX512F without AVX2");
    ACE_TEST_CHECK_MSG(!(caps & ACE_CPU_ISA_VNNI) || (caps & ACE_CPU_ISA_AVX512F),
                       "VNNI without AVX512F");
    /* x86 上不应报告 ARM 能力 */
    ACE_TEST_CHECK_MSG((caps & ACE_CPU_ISA_NEON) == 0, "NEON reported on x86");
#elif defined(__aarch64__) || defined(__arm__)
    /* ARMv8 基线必含 NEON */
    ACE_TEST_CHECK_MSG((caps & ACE_CPU_ISA_NEON) != 0, "NEON baseline missing on ARM");
#endif

    /* 缓存语义：重复调用返回同一值（首次已初始化） */
    ACE_TEST_CHECK_MSG(ace_cpu_isa_caps() == caps, "isa caps not stable across calls");
    return ACE_TEST_PASS;
}

/* ---------------------------------------------------------------------------
 * 2. dot4_i8 与参考实现逐位一致（原生或降级分派路径均适用）
 * ------------------------------------------------------------------------- */
static int test_dot4_parity(ace_device_t dev, void* user_data) {
    (void)dev; (void)user_data;

    /* 边界样本：全 0 / 全 1 / 符号边界 / 累加器极值 */
    const int edge_a[] = { 0, 0x00000000, (int)0xFFFFFFFFu, 0x01010101,
                           (int)0x80808080u, (int)0x7F7F7F7Fu, -1, 1 };
    const int edge_b[] = { 0, (int)0xFFFFFFFFu, 1, (int)0x80808080u,
                           0x01010101, -1, 0x7F7F7F7F, 3 };
    const int edge_c[] = { 0, 1, -1, (int)0x7FFFFFFFu, (int)0x80000000u, 12345, -54321, 99 };
    for (int i = 0; i < 8; i++) {
        int got  = ace_cpu_dot4_i8(edge_a[i], edge_b[i], edge_c[i]);
        int want = dot4_ref(edge_a[i], edge_b[i], edge_c[i]);
        ACE_TEST_CHECK_MSG(got == want,
                           "dot4 edge mismatch a=%08x b=%08x c=%d: got %d want %d",
                           edge_a[i], edge_b[i], edge_c[i], got, want);
    }

    /* 随机样本：xorshift PRNG 覆盖符号/进位组合（含大累加器，回绕语义比较） */
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 100000; i++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        int a = (int)(uint32_t)x;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        int b = (int)(uint32_t)x;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        int c = (int)(uint32_t)(x >> 32);
        int got  = ace_cpu_dot4_i8(a, b, c);
        int want = dot4_ref(a, b, c);
        if (got != want) {
            ACE_TEST_CHECK_MSG(0, "dot4 random mismatch a=%08x b=%08x c=%d: got %d want %d",
                               a, b, c, got, want);
        }
    }
    return ACE_TEST_PASS;
}

/* ---------------------------------------------------------------------------
 * 3. ACE_FORCE_CPU_ISA=base 降级校验（仅在覆盖环境生效）
 * ------------------------------------------------------------------------- */
static int test_force_base(ace_device_t dev, void* user_data) {
    (void)dev; (void)user_data;
    const char* forced = getenv("ACE_FORCE_CPU_ISA");
    if (!forced || strcmp(forced, "base") != 0) {
        return ACE_TEST_PASS;   /* 未处于 base 覆盖环境，跳过（另一 ctest 条目覆盖） */
    }
    uint64_t caps = ace_cpu_isa_caps();
    /* base 覆盖只保留 SSE2|NEON 基线位 */
    ACE_TEST_CHECK_MSG((caps & ~(ACE_CPU_ISA_SSE2 | ACE_CPU_ISA_NEON)) == 0,
                       "ACE_FORCE_CPU_ISA=base did not restrict caps: 0x%llx",
                       (unsigned long long)caps);
    /* 降级不得伪造硬件不具备的能力 */
#if defined(__x86_64__) || defined(__i386__)
    ACE_TEST_CHECK_MSG((caps & ACE_CPU_ISA_AVX) == 0, "base override kept AVX bit");
    ACE_TEST_CHECK_MSG((caps & ACE_CPU_ISA_FMA) == 0, "base override kept FMA bit");
    ACE_TEST_CHECK_MSG((caps & ACE_CPU_ISA_AVX2) == 0, "base override kept AVX2 bit");
#endif
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        { "caps_sane",   test_caps_sane,   NULL },
        { "dot4_parity", test_dot4_parity, NULL },
        { "force_base",  test_force_base,  NULL },
    };
    return ace_test_run_once("Cpu_Isa", cases, sizeof(cases) / sizeof(cases[0]));
}