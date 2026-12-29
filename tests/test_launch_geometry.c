/**
 * @file test_launch_geometry.c
 * @brief OPT-O02/B16：核心层内部启动几何自动策略（设备无关）
 *
 * 调用方只使用 ace_kernel_invoke，不指定 block、不查询设备类型/厂商。
 * 核心层依据通用设备元信息（compute_units / warp_size / max_threads）
 * 与内核是否含块级屏障自动推导 1D 启动几何；本测试验证：
 *   1. 各后端上块级内核（ACE_SHARED + BARRIER）的结果与推导出的
 *      grid/block 一致，数值语义不因 block 变化而漂移；
 *   2. 非块级内核维持默认 256 线程块，不改变既有行为；
 *   3. CPU 软件 SIMT 设备上，块级内核的 OpenMP 团队规模被自动收敛到
 *      约一半硬件并发（避免超订阅屏障风暴）；其它无 subgroup 上报的
 *      设备保持 32 线程块。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "ace_test.h"

ACE_KERNEL(lg_block_sum,
    void lg_block_sum(int n, ACE_T* out) {
        ACE_SHARED(float, work, 256);
        int tid = LID;
        float s = 0.0f;
        for (int k = GID; k < n; k += BSIZE * NBLOCKS) {
            s += (float)(k + 1);
        }
        work[tid] = s;
        BARRIER();
        for (int stride = BSIZE >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) work[tid] += work[tid + stride];
            BARRIER();
        }
        if (tid == 0) out[BID] = k_from_float(work[0]);
    }
)

ACE_KERNEL(lg_scale,
    void lg_scale(int n, ACE_T* x) {
        int i = GID;
        if (i < n) x[i] = k_from_float(k_to_float(x[i]) * 2.0f);
    }
)

typedef struct {
    int valid;
    size_t grid;
    size_t block;
    int count;
} lg_probe_t;

static lg_probe_t g_probe;

static void lg_on_profile(const ace_kernel_profile_record_t* r, void* ud) {
    (void)ud;
    g_probe.valid = 1;
    g_probe.grid = r->grid[0];
    g_probe.block = r->block[0];
    g_probe.count++;
}

static int test_auto_geometry(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);

    const int n = 1000;
    /* CPU 软件 SIMT 自动 block 最小可为 4，按最小块预留输出缓冲 */
    size_t max_blocks = (size_t)(n + 3) / 4;
    float* hout = (float*)calloc(max_blocks, sizeof(float));
    ACE_TEST_CHECK(hout != NULL);
    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, max_blocks * sizeof(float), &bout) == ACE_OK);

    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);

    int arg_n = n;
    void* args[] = {&arg_n, bout};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_lg_block_sum(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, args, sizes, 2) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.count == 1);
    ACE_TEST_CHECK(g_probe.block >= 1 && g_probe.block <= 256);
    ACE_TEST_CHECK(g_probe.grid == ((size_t)n + g_probe.block - 1) / g_probe.block);

    /* CPU 软件 SIMT：块级内核团队规模 = 约一半硬件并发的 2 的幂，[4,64]。
     * 其它无 subgroup 上报的设备：32；有硬件 subgroup 的设备：256。 */
    if (p.type == ACE_DEVICE_CPU && p.compute_units > 0) {
        size_t expected = 4;
        while (expected < 64 && expected * 2 < (size_t)p.compute_units) expected <<= 1;
        if (p.max_threads > 0 && expected > p.max_threads) expected = p.max_threads;
        ACE_TEST_CHECK_MSG(g_probe.block == expected,
                           "CPU software-SIMT auto block=%zu, expected=%zu",
                           g_probe.block, expected);
    } else if (p.warp_size <= 1) {
        ACE_TEST_CHECK_MSG(g_probe.block == 32,
                           "no-subgroup auto block=%zu, expected=32",
                           g_probe.block);
    } else {
        ACE_TEST_CHECK_MSG(g_probe.block == 256,
                           "hardware-subgroup auto block=%zu, expected=256",
                           g_probe.block);
    }

    ACE_TEST_CHECK(ace_buffer_read(bout, hout, g_probe.grid * sizeof(float)) == ACE_OK);
    for (size_t b = 0; b < g_probe.grid; b++) {
        float want = 0.0f;
        size_t begin = b * g_probe.block;
        size_t end = begin + g_probe.block;
        if (end > (size_t)n) end = (size_t)n;
        for (size_t k = begin; k < end; k++) want += (float)(k + 1);
        ACE_TEST_NEAR(hout[b], want, 1e-3f);
    }

    /* 非块级内核维持 256 线程块 */
    ace_buffer_t bx = NULL;
    float* hx = (float*)malloc((size_t)n * sizeof(float));
    ACE_TEST_CHECK(hx != NULL);
    for (int i = 0; i < n; i++) hx[i] = (float)i * 0.25f;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)n * sizeof(float)) == ACE_OK);

    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);
    void* sargs[] = {&arg_n, bx};
    size_t ssize[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_lg_scale(), ACE_DTYPE_FLOAT32,
                                     (size_t)n, sargs, ssize, 2) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.block == 256);
    ACE_TEST_CHECK(ace_buffer_read(bx, hx, (size_t)n * sizeof(float)) == ACE_OK);
    for (int i = 0; i < n; i++) ACE_TEST_NEAR(hx[i], (float)i * 0.5f, 1e-4f);

    ace_buffer_free(bout);
    ace_buffer_free(bx);
    free(hout);
    free(hx);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"auto_launch_geometry", test_auto_geometry, NULL},
    };
    return ace_test_run_devices("Launch_Geometry_Test", cases, 1);
}
