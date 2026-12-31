/**
 * @file test_arch_guards.c
 * @brief OPT-C04：JIT 期设备无关架构守卫宏验证
 *
 * 验证点（调用者/内核作者视角，不需要知道设备差异）：
 *  1. 内核内 ACE_DEVICE_ARCH_TIER 与宿主侧 ace_arch_tier_for(props.arch) 一致
 *     —— 各后端 JIT 注入的分层与框架映射表（单一事实源）严格同源；
 *  2. ACE_ARCH_IS(x) 恰有一个分层命中（UNKNOWN 时全 0），与 TIER 自洽；
 *  3. ACE_ARCH_AT_LEAST(MODERN) 与 TIER 单调关系一致；
 *  4. ACE_WAVE_SIZE 与 props.warp_size 一致（未知时为 1）；
 *  5. 同一份内核源码在全部后端编译通过且语义一致（本用例即编译冒烟）；
 *  6. 设备资源参数宏（MAX_THREADS / COMPUTE_UNITS / MAX_THREADS_PER_CU /
 *     WAVES_PER_CU / MAX_SHARED_MEMORY*）与宿主 props 同源，未知字段按
 *     文档约定的保守值回退，内核可据此写设备自适应分块而无需感知厂商。
 */
#include "ace_test.h"
#include "../src/ace_backend_api.h"

#include <stdlib.h>
#include <string.h>

ACE_KERNEL(arch_probe,
    void arch_probe(int n, int* out) {
        int i = GID;
        if (i < n) {
            if (i == 0)      out[0] = ACE_DEVICE_ARCH_TIER;
            else if (i == 1) out[1] = ACE_ARCH_IS(ACE_ARCH_TIER_BASE);
            else if (i == 2) out[2] = ACE_ARCH_IS(ACE_ARCH_TIER_MODERN);
            else if (i == 3) out[3] = ACE_ARCH_IS(ACE_ARCH_TIER_ADVANCED);
            else if (i == 4) out[4] = ACE_ARCH_AT_LEAST(ACE_ARCH_TIER_MODERN);
            else if (i == 5) out[5] = ACE_WAVE_SIZE;
            else if (i == 6) out[6] = (int)(ACE_DEVICE_CAPS & ACE_DEVICE_CAP_ALL);
            else if (i == 7) out[7] = ACE_HAS_NATIVE_F16;
            else if (i == 8) out[8] = ACE_DEVICE_MAX_THREADS;
            else if (i == 9) out[9] = ACE_DEVICE_COMPUTE_UNITS;
            else if (i == 10) out[10] = ACE_DEVICE_MAX_THREADS_PER_CU;
            else if (i == 11) out[11] = ACE_DEVICE_WAVES_PER_CU;
            else if (i == 12) out[12] = (int)ACE_DEVICE_MAX_SHARED_MEMORY;
            else if (i == 13) out[13] = (int)ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU;
            else if (i == 14) out[14] = (int)ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN;
            else             out[i] = -1;
        }
    }
)

enum { PROBE_N = 15 };

static int test_arch_guards(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);

    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)PROBE_N * sizeof(int), &out) == ACE_OK);

    int arg_n = PROBE_N;
    void* args[] = { &arg_n, out };
    size_t sizes[] = { sizeof(int), ACE_ARG_BUFFER };
    ace_launch_config_t lcfg = ace_launch_1d(PROBE_N, 1);
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, _ace_get_arch_probe(), ACE_DTYPE_INT32,
                                         &lcfg, args, sizes, 2) == ACE_OK,
                       "arch_probe launch failed");

    int vals[PROBE_N] = {0};
    ACE_TEST_CHECK(ace_buffer_read(out, vals, sizeof(vals)) == ACE_OK);
    ace_buffer_free(out);

    /* 1. 注入分层与框架映射表同源 */
    int expected_tier = ace_arch_tier_for(p.arch, p.compute_major, p.compute_minor);
    ACE_TEST_CHECK_MSG(vals[0] == expected_tier,
                       "tier mismatch: kernel=%d host=%d (arch=%s cc=%d.%d)",
                       vals[0], expected_tier, p.arch, p.compute_major, p.compute_minor);

    /* 2. ACE_ARCH_IS 与 TIER 自洽：恰一命中（UNKNOWN 全 0） */
    int hits = vals[1] + vals[2] + vals[3];
    ACE_TEST_CHECK_MSG(hits == (vals[0] >= ACE_ARCH_TIER_BASE ? 1 : 0),
                       "ACE_ARCH_IS self-inconsistent: tier=%d hits=%d", vals[0], hits);
    ACE_TEST_CHECK(vals[1] == (vals[0] == ACE_ARCH_TIER_BASE));
    ACE_TEST_CHECK(vals[2] == (vals[0] == ACE_ARCH_TIER_MODERN));
    ACE_TEST_CHECK(vals[3] == (vals[0] == ACE_ARCH_TIER_ADVANCED));

    /* 3. ACE_ARCH_AT_LEAST 单调一致 */
    ACE_TEST_CHECK(vals[4] == (vals[0] >= ACE_ARCH_TIER_MODERN));

    /* 4. ACE_WAVE_SIZE 与 props.warp_size 一致 */
    int expected_wave = p.warp_size > 0 ? (int)p.warp_size : 1;
    ACE_TEST_CHECK_MSG(vals[5] == expected_wave,
                       "ACE_WAVE_SIZE=%d != props.warp_size=%zu", vals[5], p.warp_size);

    /* 5. OPT-T04：JIT 注入的能力位与宿主侧 props.capabilities 同源
     * （内核只认识 ACE_HAS_* 中立能力词汇，不感知厂商差异） */
    ACE_TEST_CHECK_MSG((unsigned)(vals[6] & ACE_DEVICE_CAP_ALL) ==
                       (unsigned)(p.capabilities & ACE_DEVICE_CAP_ALL),
                       "caps mismatch: kernel=0x%x host=0xllx",
                       vals[6], (unsigned long long)p.capabilities);
    ACE_TEST_CHECK_MSG(vals[7] == ((p.capabilities & ACE_DEVICE_CAP_NATIVE_F16) ? 1 : 0),
                       "ACE_HAS_NATIVE_F16 inconsistent with props.capabilities=0xllx",
                       (unsigned long long)p.capabilities);

    /* 6. 设备资源参数宏与宿主 props 同源（内核按设备资源自适应分块的基础）：
     *  - MAX_THREADS / MAX_SHARED* 精确一致；
     *  - MAX_THREADS_PER_CU 在设备未上报(0)时按 max_threads 保守回退；
     *  - WAVES_PER_CU = max(1, threads_per_cu / wave)；
     *  - CPU 静态编译的 COMPUTE_UNITS 是保守下界（默认 1），GPU 等于 props。 */
    ACE_TEST_CHECK_MSG(vals[8] > 0 && (size_t)vals[8] == p.max_threads,
                       "ACE_DEVICE_MAX_THREADS=%d != props.max_threads=%zu",
                       vals[8], p.max_threads);
    if (p.type == ACE_DEVICE_CPU) {
        ACE_TEST_CHECK_MSG(vals[9] >= 1 && vals[9] <= p.compute_units,
                           "CPU ACE_DEVICE_COMPUTE_UNITS=%d not in [1,%d]",
                           vals[9], p.compute_units);
    } else {
        ACE_TEST_CHECK_MSG(vals[9] >= 1 && vals[9] == p.compute_units,
                           "ACE_DEVICE_COMPUTE_UNITS=%d != props.compute_units=%d",
                           vals[9], p.compute_units);
    }
    int expected_tpc = p.max_threads_per_cu > 0 ? p.max_threads_per_cu : (int)p.max_threads;
    ACE_TEST_CHECK_MSG(vals[10] == expected_tpc,
                       "ACE_DEVICE_MAX_THREADS_PER_CU=%d expected=%d (props=%d)",
                       vals[10], expected_tpc, p.max_threads_per_cu);
    int expected_waves = expected_tpc / expected_wave;
    if (expected_waves < 1) expected_waves = 1;
    ACE_TEST_CHECK_MSG(vals[11] == expected_waves,
                       "ACE_DEVICE_WAVES_PER_CU=%d expected=%d", vals[11], expected_waves);
    size_t optin = p.max_shared_memory_optin > 0 ? p.max_shared_memory_optin
                                                 : p.max_shared_memory;
    ACE_TEST_CHECK_MSG(vals[12] > 0 && (size_t)vals[12] == p.max_shared_memory,
                       "ACE_DEVICE_MAX_SHARED_MEMORY=%d != props=%zu",
                       vals[12], p.max_shared_memory);
    size_t per_cu = p.max_shared_memory_per_cu > 0 ? p.max_shared_memory_per_cu
                                                   : p.max_shared_memory;
    ACE_TEST_CHECK_MSG((size_t)vals[13] == per_cu,
                       "ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU=%d != props=%zu",
                       vals[13], per_cu);
    ACE_TEST_CHECK_MSG((size_t)vals[14] == optin,
                       "ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN=%d != props=%zu",
                       vals[14], optin);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        { "arch_guards", test_arch_guards, NULL },
    };
    return ace_test_run_devices("Arch_Guards", cases,
                                sizeof(cases) / sizeof(cases[0]));
}