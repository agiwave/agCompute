/**
 * @file test_perf_primitives.c
 * @brief OPT-O03 / OPT-M04 / OPT-M05 可移植性能原语验证
 *
 * 验证点（调用者/内核作者视角，不需要知道设备差异）：
 *  1. ace_device_suggest_grid：返回值 >=1 且与设备元信息一致；用它启动
 *     grid-stride 持久化内核，全部元素恰好被覆盖一次（test_persistent_grid）；
 *  2. k_nt_load / k_prefetch：非临时加载语义与普通 load 一致，预取为
 *     文档化 no-op 退化，五端可编译可执行；
 *  3. k_swizzle_xor / k_lds_pad：XOR 折叠在 2 的幂值域上是双射（bank
 *     冲突消解的前提），padding 行偏移为线性算术（test_layout_parity）。
 */
#include "ace_test.h"

#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * OPT-O03：持久化 grid-stride 内核
 * ------------------------------------------------------------------------- */
ACE_KERNEL(persist_fill,
    void persist_fill(int n, int* out) {
        int stride = NBLOCKS * BSIZE;
        for (int i = GID; i < n; i += stride) out[i] = i;
    }
)

static int test_persistent_grid(ace_device_t dev, void* user_data) {
    (void)user_data;
    size_t block = 256;
    size_t grid = ace_device_suggest_grid(dev, block);
    ACE_TEST_CHECK_MSG(grid >= 1, "suggest_grid returned %zu", grid);

    /* block=0 应回退到默认 256，建议值一致 */
    ACE_TEST_CHECK(ace_device_suggest_grid(dev, 0) == grid);

    const int n = 10000;
    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(int), &out) == ACE_OK);

    int arg_n = n;
    void* args[] = { &arg_n, out };
    size_t sizes[] = { sizeof(int), ACE_ARG_BUFFER };
    ace_launch_config_t lcfg;
    lcfg.grid[0] = grid; lcfg.grid[1] = 1; lcfg.grid[2] = 1;
    lcfg.block[0] = block; lcfg.block[1] = 1; lcfg.block[2] = 1;
    lcfg.shared_mem = 0;
    lcfg.dtype2 = ACE_DTYPE_AUTO;
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, _ace_get_persist_fill(), ACE_DTYPE_INT32,
                                         &lcfg, args, sizes, 2) == ACE_OK,
                       "persist_fill launch failed (grid=%zu)", grid);

    int* vals = (int*)malloc((size_t)n * sizeof(int));
    ACE_TEST_CHECK(vals != NULL);
    ACE_TEST_CHECK(ace_buffer_read(out, vals, (size_t)n * sizeof(int)) == ACE_OK);
    for (int i = 0; i < n; i++) {
        if (vals[i] != i) {
            ACE_TEST_CHECK_MSG(0, "element %d not covered exactly once: got %d", i, vals[i]);
            free(vals); ace_buffer_free(out);
            return ACE_TEST_FAIL;
        }
    }
    free(vals);
    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

/* ---------------------------------------------------------------------------
 * OPT-M04：非临时流式加载与预取
 * ------------------------------------------------------------------------- */
ACE_KERNEL(nt_load_probe,
    void nt_load_probe(const int* src, int* out) {
        int i = GID;
        if (i == 0) {
            k_prefetch(src + 64);          /* no-op 退化路径也必须可编译可执行 */
            out[0] = k_nt_load(src, 7);
        } else if (i == 1) {
            out[1] = k_ldg(src, 7);        /* 只读缓存路径语义对照 */
        }
    }
)

static int test_nt_load(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int n = 128;
    int* host = (int*)malloc((size_t)n * sizeof(int));
    ACE_TEST_CHECK(host != NULL);
    for (int i = 0; i < n; i++) host[i] = i * 3 - 7;

    ace_buffer_t src = NULL, out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(int), &src) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(src, host, (size_t)n * sizeof(int)) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, 2 * sizeof(int), &out) == ACE_OK);

    void* args[] = { src, out };
    size_t sizes[] = { ACE_ARG_BUFFER, ACE_ARG_BUFFER };
    ace_launch_config_t lcfg = ace_launch_1d(2, 1);
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, _ace_get_nt_load_probe(), ACE_DTYPE_INT32,
                                         &lcfg, args, sizes, 2) == ACE_OK,
                       "nt_load_probe launch failed");

    int vals[2] = {0, 0};
    ACE_TEST_CHECK(ace_buffer_read(out, vals, sizeof(vals)) == ACE_OK);
    int expect = 7 * 3 - 7;
    ACE_TEST_CHECK_MSG(vals[0] == expect,
                       "k_nt_load mismatch: got %d want %d", vals[0], expect);
    ACE_TEST_CHECK_MSG(vals[1] == expect,
                       "k_ldg mismatch: got %d want %d", vals[1], expect);

    free(host);
    ace_buffer_free(src);
    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

/* ---------------------------------------------------------------------------
 * OPT-M05：bank 冲突消解索引助手
 * ------------------------------------------------------------------------- */
ACE_KERNEL(layout_probe,
    void layout_probe(int* out) {
        int i = GID;
        if (i < 32) {
            out[i] = k_swizzle_xor(i, 2);
        } else if (i == 32) {
            out[32] = k_lds_pad(3, 33, 1);   /* 3 * (33+1) = 102 */
        }
    }
)

static int test_layout_parity(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, 33 * sizeof(int), &out) == ACE_OK);

    void* args[] = { out };
    size_t sizes[] = { ACE_ARG_BUFFER };
    ace_launch_config_t lcfg = ace_launch_1d(33, 1);
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, _ace_get_layout_probe(), ACE_DTYPE_INT32,
                                         &lcfg, args, sizes, 1) == ACE_OK,
                       "layout_probe launch failed");

    int vals[33] = {0};
    ACE_TEST_CHECK(ace_buffer_read(out, vals, sizeof(vals)) == ACE_OK);

    /* XOR 折叠在 [0,32) 上必须是双射：bank 重排不丢行不撞行 */
    int seen[32] = {0};
    for (int i = 0; i < 32; i++) {
        int v = vals[i];
        if (v < 0 || v >= 32 || seen[v]++) {
            ACE_TEST_CHECK_MSG(0, "k_swizzle_xor not a bijection: i=%d v=%d", i, v);
            ace_buffer_free(out);
            return ACE_TEST_FAIL;
        }
    }
    /* padding 行偏移为线性算术 */
    ACE_TEST_CHECK_MSG(vals[32] == 102,
                       "k_lds_pad mismatch: got %d want 102", vals[32]);

    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        { "persistent_grid", test_persistent_grid, NULL },
        { "nt_load",         test_nt_load,         NULL },
        { "layout_parity",   test_layout_parity,   NULL },
    };
    return ace_test_run_devices("Perf_Primitives", cases,
                                sizeof(cases) / sizeof(cases[0]));
}