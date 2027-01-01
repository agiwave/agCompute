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

ACE_KERNEL(lg_2d_fill,
    void lg_2d_fill(int nx, int ny, ACE_T* out) {
        int x = GID_X;
        int y = GID_Y;
        if (x < nx && y < ny) out[y * nx + x] = k_from_float((float)(x + 100 * y));
    }
)

ACE_KERNEL(lg_3d_fill,
    void lg_3d_fill(int nx, int ny, int nz, ACE_T* out) {
        int x = GID_X;
        int y = GID_Y;
        int z = GID_Z;
        if (x < nx && y < ny && z < nz)
            out[(z * ny + y) * nx + x] = k_from_float((float)(x + 10 * y + 1000 * z));
    }
)

typedef struct {
    int valid;
    size_t grid;
    size_t block;
    size_t grid1, grid2;
    size_t block1, block2;
    int count;
} lg_probe_t;

static lg_probe_t g_probe;

static void lg_on_profile(const ace_kernel_profile_record_t* r, void* ud) {
    (void)ud;
    g_probe.valid = 1;
    g_probe.grid = r->grid[0];
    g_probe.block = r->block[0];
    g_probe.grid1 = r->grid[1];
    g_probe.grid2 = r->grid[2];
    g_probe.block1 = r->block[1];
    g_probe.block2 = r->block[2];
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

/* OPT-B19：CPU 块组并发（小 block 铺满非 2 幂核心数）在大量块下必须保持
 * 每块独立的共享内存/屏障语义；高规模输入下 CPU 自动启动应选择 block=4，
 * 其余设备维持各自自适应块大小。 */
static int test_concurrent_block_groups(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    size_t n = 8192;
    if (p.type == ACE_DEVICE_CPU && p.compute_units > 0) {
        size_t need = (size_t)p.compute_units * 256u;
        if (n < need) n = need;
    }
    size_t max_blocks = (n + 3) / 4;
    float* hout = (float*)calloc(max_blocks, sizeof(float));
    ACE_TEST_CHECK(hout != NULL);
    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, max_blocks * sizeof(float), &bout) == ACE_OK);
    int arg_n = (int)n;
    void* args[] = { &arg_n, bout };
    size_t sizes[] = { sizeof(int), 0 };

    /* 自动几何在大量块场景下执行；CPU 应选 block=4 让多组并发铺满核心 */
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);
    ace_launch_config_t bigcfg = ACE_1D(n);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_lg_block_sum(), ACE_DTYPE_FLOAT32,
                                     &bigcfg, args, sizes, 2) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.block >= 1);
    if (p.type == ACE_DEVICE_CPU && p.compute_units > 0) {
        size_t expected = 4;
        if (p.max_threads > 0 && expected > p.max_threads) expected = p.max_threads;
        ACE_TEST_CHECK_MSG(g_probe.block == expected,
                           "large-n CPU auto block=%zu, expected=%zu", g_probe.block, expected);
    }
    ACE_TEST_CHECK(g_probe.grid == (n + g_probe.block - 1) / g_probe.block);
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, g_probe.grid * sizeof(float)) == ACE_OK);
    for (size_t b = 0; b < g_probe.grid; b++) {
        float want = 0.0f;
        size_t begin = b * g_probe.block;
        size_t end = begin + g_probe.block;
        if (end > n) end = n;
        for (size_t k = begin; k < end; k++) want += (float)(k + 1);
        ACE_TEST_NEAR(hout[b], want, 1e-1f);
    }
    ace_buffer_free(bout);
    free(hout);
    return ACE_TEST_PASS;
}

/* ACE_1D(n) 自动配置哨兵通过 ace_kernel_launch 路径生效：同一内核用
 * ACE_1D(n) 启动与 ace_kernel_invoke 自动推导得到相同 block/grid 与结果；
 * 显式 ACE_1D_BLOCK(n,b) 仍严格被尊重。 */
static int test_launch_auto_config(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    const int n = 1000;
    size_t max_blocks = (size_t)(n + 3) / 4;
    float* hout = (float*)calloc(max_blocks, sizeof(float));
    ACE_TEST_CHECK(hout != NULL);
    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, max_blocks * sizeof(float), &bout) == ACE_OK);

    /* 1) 块级内核：ACE_1D(n) 解析出的几何必须与 invoke 自动几何一致 */
    ace_launch_config_t incfg = ACE_1D(n);
    ACE_TEST_CHECK_MSG(incfg.block[0] == 0 && incfg.grid[0] == (size_t)n,
                       "ACE_1D sentinel malformed: block=%zu grid=%zu",
                       incfg.block[0], incfg.grid[0]);
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);
    int arg_n = n;
    void* args[] = {&arg_n, bout};
    size_t sizes[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_lg_block_sum(), ACE_DTYPE_FLOAT32,
                                     &incfg, args, sizes, 2) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.count == 1);
    ACE_TEST_CHECK(g_probe.block >= 1 && g_probe.block <= p.max_threads);
    ACE_TEST_CHECK(g_probe.grid == ((size_t)n + g_probe.block - 1) / g_probe.block);

    /* 与既有自动策略的预期 block 一致 */
    size_t expected;
    if (p.type == ACE_DEVICE_CPU && p.compute_units > 0) {
        expected = 4;
        while (expected < 64 && expected * 2 < (size_t)p.compute_units) expected <<= 1;
        if (p.max_threads > 0 && expected > p.max_threads) expected = p.max_threads;
    } else if (p.warp_size <= 1) {
        expected = 32;
    } else {
        size_t wave = p.warp_size;
        size_t target = 256;
        if (p.max_threads > 0 && target > p.max_threads) target = p.max_threads;
        if (p.max_threads_per_cu > 0 && target > (size_t)p.max_threads_per_cu)
            target = (size_t)p.max_threads_per_cu;
        target = (target / wave) * wave;
        expected = target ? target : wave;
    }
    ACE_TEST_CHECK_MSG(g_probe.block == expected,
                       "ACE_1D auto block=%zu expected=%zu (wave=%zu max_threads=%zu tpc=%d)",
                       g_probe.block, expected, p.warp_size, p.max_threads,
                       p.max_threads_per_cu);

    ACE_TEST_CHECK(ace_buffer_read(bout, hout, g_probe.grid * sizeof(float)) == ACE_OK);
    for (size_t b = 0; b < g_probe.grid; b++) {
        float want = 0.0f;
        size_t begin = b * g_probe.block;
        size_t end = begin + g_probe.block;
        if (end > (size_t)n) end = (size_t)n;
        for (size_t k = begin; k < end; k++) want += (float)(k + 1);
        ACE_TEST_NEAR(hout[b], want, 1e-3f);
    }

    /* 2) 显式 ACE_1D_BLOCK(n, 64)：块大小严格保持 64 */
    ace_buffer_t bx = NULL;
    float* hx = (float*)malloc((size_t)n * sizeof(float));
    ACE_TEST_CHECK(hx != NULL);
    for (int i = 0; i < n; i++) hx[i] = (float)i * 0.25f;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bx) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bx, hx, (size_t)n * sizeof(float)) == ACE_OK);
    ace_launch_config_t ecfg = ACE_1D_BLOCK(n, 64);
    ACE_TEST_CHECK(ecfg.block[0] == 64 && ecfg.grid[0] == (size_t)((n + 63) / 64));
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);
    void* sargs[] = {&arg_n, bx};
    size_t ssize[] = {sizeof(int), 0};
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_lg_scale(), ACE_DTYPE_FLOAT32,
                                     &ecfg, sargs, ssize, 2) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.block == 64);
    ACE_TEST_CHECK(g_probe.grid == (size_t)((n + 63) / 64));
    ACE_TEST_CHECK(ace_buffer_read(bx, hx, (size_t)n * sizeof(float)) == ACE_OK);
    for (int i = 0; i < n; i++) ACE_TEST_NEAR(hx[i], (float)i * 0.5f, 1e-4f);

    ace_buffer_free(bout);
    ace_buffer_free(bx);
    free(hout);
    free(hx);
    return ACE_TEST_PASS;
}

/* ACE_2D/ACE_3D 自动几何：保留 2D/3D grid 形状，block 按设备自适应，
 * 结果逐元素正确且显式哨兵未被误当作 1D。 */
static int test_auto_2d_3d(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);

    /* 2D */
    const int nx = 37, ny = 23;
    ace_launch_config_t c2 = ACE_2D(nx, ny);
    ACE_TEST_CHECK(c2.block[0] == 0 && c2.block[1] == 0 && c2.block[2] == 1);
    ACE_TEST_CHECK(c2.grid[0] == (size_t)nx && c2.grid[1] == (size_t)ny && c2.grid[2] == 1);

    size_t n2 = (size_t)nx * (size_t)ny;
    ace_buffer_t b2 = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, n2 * sizeof(float), &b2) == ACE_OK);
    float* h2 = (float*)calloc(n2, sizeof(float));
    ACE_TEST_CHECK(h2 != NULL);
    int a_nx = nx, a_ny = ny;
    void* args2[] = {&a_nx, &a_ny, b2};
    size_t sizes2[] = {sizeof(int), sizeof(int), ACE_ARG_BUFFER};
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_lg_2d_fill(), ACE_DTYPE_FLOAT32,
                                     &c2, args2, sizes2, 3) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.count == 1);
    ACE_TEST_CHECK(g_probe.block >= 1 && g_probe.block1 >= 1 && g_probe.block2 == 1);
    ACE_TEST_CHECK(g_probe.grid * g_probe.block >= (size_t)nx);
    ACE_TEST_CHECK(g_probe.grid1 * g_probe.block1 >= (size_t)ny);
    ACE_TEST_CHECK(g_probe.block * g_probe.block1 <= (size_t)p.max_threads);
    /* 有硬件 wave 且 x 维覆盖一个 wave 时，自动 2D 几何应把 x 对齐到 wave */
    if (p.warp_size > 1 && (size_t)nx >= p.warp_size)
        ACE_TEST_CHECK_MSG((g_probe.block % p.warp_size) == 0,
                           "2D auto block x=%zu not aligned to wave=%zu",
                           g_probe.block, p.warp_size);
    ACE_TEST_CHECK(ace_buffer_read(b2, h2, n2 * sizeof(float)) == ACE_OK);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++)
            ACE_TEST_NEAR(h2[(size_t)y * nx + x], (float)(x + 100 * y), 1e-4f);

    /* 3D */
    const int zx = 9, zy = 7, zz = 5;
    ace_launch_config_t c3 = ACE_3D(zx, zy, zz);
    ACE_TEST_CHECK(c3.block[0] == 0 && c3.block[1] == 0 && c3.block[2] == 0);
    ACE_TEST_CHECK(c3.grid[0] == (size_t)zx && c3.grid[1] == (size_t)zy &&
                   c3.grid[2] == (size_t)zz);
    size_t n3 = (size_t)zx * (size_t)zy * (size_t)zz;
    ace_buffer_t b3 = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, n3 * sizeof(float), &b3) == ACE_OK);
    float* h3 = (float*)calloc(n3, sizeof(float));
    ACE_TEST_CHECK(h3 != NULL);
    int a_zx = zx, a_zy = zy, a_zz = zz;
    void* args3[] = {&a_zx, &a_zy, &a_zz, b3};
    size_t sizes3[] = {sizeof(int), sizeof(int), sizeof(int), ACE_ARG_BUFFER};
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(lg_on_profile, ACE_PROFILE_HOST, NULL);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_lg_3d_fill(), ACE_DTYPE_FLOAT32,
                                     &c3, args3, sizes3, 4) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.valid && g_probe.count == 1);
    ACE_TEST_CHECK(g_probe.block >= 1 && g_probe.block1 >= 1 && g_probe.block2 >= 1);
    ACE_TEST_CHECK(g_probe.grid * g_probe.block >= (size_t)zx);
    ACE_TEST_CHECK(g_probe.grid1 * g_probe.block1 >= (size_t)zy);
    ACE_TEST_CHECK(g_probe.grid2 * g_probe.block2 >= (size_t)zz);
    ACE_TEST_CHECK(g_probe.block * g_probe.block1 * g_probe.block2 <= (size_t)p.max_threads);
    ACE_TEST_CHECK(ace_buffer_read(b3, h3, n3 * sizeof(float)) == ACE_OK);
    for (int z = 0; z < zz; z++)
        for (int y = 0; y < zy; y++)
            for (int x = 0; x < zx; x++)
                ACE_TEST_NEAR(h3[((size_t)z * zy + y) * zx + x],
                              (float)(x + 10 * y + 1000 * z), 1e-4f);

    ace_buffer_free(b2);
    ace_buffer_free(b3);
    free(h2);
    free(h3);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"auto_launch_geometry", test_auto_geometry, NULL},
        {"launch_auto_config", test_launch_auto_config, NULL},
        {"concurrent_block_groups", test_concurrent_block_groups, NULL},
        {"auto_2d_3d_geometry", test_auto_2d_3d, NULL},
    };
    return ace_test_run_devices("Launch_Geometry_Test", cases, 4);
}
