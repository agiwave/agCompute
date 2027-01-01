/**
 * @file test_dynamic_smem.c
 * @brief OPT-O01：设备无关动态共享内存（含 >48KB opt-in 与 carveout）测试
 *
 * 内核仅使用 ACE_SHARED_DYN / BARRIER，不感知后端差异：
 *   CUDA/HIP → extern __shared__（按 ace_launch_config_t.shared_mem 运行期定长，
 *              超过 48KB 时框架自动调用 cu/hipFuncSetAttribute opt-in）
 *   OpenCL   → __local 数组（按启动 shared_mem 编译期定长）
 *   Vulkan   → shared 数组（按启动 shared_mem/4 编译期定长）
 *   CPU      → ace_cpu_shared_alloc（按启动 shared_mem 分配）
 *
 * 验证点：
 *  1. 同一内核在多种共享内存尺寸下往返正确，且尺寸切换不串编译特化；
 *  2. 设备声明 opt-in 上限允许的 >48KB 动态共享内存能正常 opt-in 并正确执行
 *     （CUDA/HIP），超出设备能力的尺寸明确跳过而非误报；
 *  3. CUDA/HIP 上 shared_carveout=100 与默认 carveout 均逐位一致。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace.h"
#include "ace_runtime.h"
#include "ace_compile_config.h"
#include "ace_test.h"

ACE_KERNEL(dyn_smem_roundtrip,
    void dyn_smem_roundtrip(int n, int elems, const float* in, float* out) {
        ACE_SHARED_DYN(float, work, elems);
        int row = BID;
        int base = row * elems;
        for (int i = LID; i < elems && base + i < n; i += BSIZE) {
            work[i] = in[base + i];
        }
        BARRIER();
        for (int i = LID; i < elems && base + i < n; i += BSIZE) {
            out[base + i] = work[i] + 1.0f;
        }
    }
)

static int run_case(ace_device_t dev, size_t bytes, int use_carveout) {
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    size_t limit = p.max_shared_memory_optin ? (size_t)p.max_shared_memory_optin
                                             : (size_t)p.max_shared_memory;
    if (limit > 0 && bytes > limit) {
        printf("    skip dynamic shared %zuB: device opt-in limit %zuB\n", bytes, limit);
        return ACE_TEST_SKIP;
    }
    if (p.type != ACE_DEVICE_CPU && p.max_shared_memory_per_cu > 0 &&
        bytes > (size_t)p.max_shared_memory_per_cu) {
        printf("    skip dynamic shared %zuB: per-CU limit %zuB\n",
               bytes, (size_t)p.max_shared_memory_per_cu);
        return ACE_TEST_SKIP;
    }

    ace_kernel_t k = _ace_get_dyn_smem_roundtrip();
    ace_compile_config_t cfg_comp = ace_compile_default();
    if (use_carveout) cfg_comp.shared_carveout = 100;
    ACE_TEST_CHECK(ace_kernel_set_config(k, use_carveout ? &cfg_comp : NULL) == ACE_OK);

    int elems = (int)(bytes / sizeof(float));
    const int rows = 2;
    size_t total = (size_t)rows * (size_t)elems;
    float* in = (float*)malloc(total * sizeof(float));
    float* out = (float*)calloc(total, sizeof(float));
    ACE_TEST_CHECK(in && out);
    for (size_t i = 0; i < total; i++) in[i] = (float)(i % 251) * 0.5f;

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, total * sizeof(float), &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, total * sizeof(float), &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, in, total * sizeof(float)) == ACE_OK);

    int arg_elems = elems;
    void* args[] = { &total, &arg_elems, bin, bout };
    size_t sizes[] = { sizeof(size_t), sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER };
    /* kernel 首参为 int n；用 int 实参避免 64 位/32 位签名差异 */
    int arg_n = (int)total;
    args[0] = &arg_n;
    sizes[0] = sizeof(int);

    const size_t block = 256;
    ace_launch_config_t lc = ace_launch_1d(total, block);
    lc.shared_mem = bytes;
    ACE_TEST_CHECK_MSG(ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &lc, args, sizes, 4) == ACE_OK,
                       "dynamic shared launch failed (%zuB, carveout=%d)", bytes, use_carveout);
    ACE_TEST_CHECK(ace_device_sync(dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bout, out, total * sizeof(float)) == ACE_OK);
    for (size_t i = 0; i < total; i++) {
        ACE_TEST_CHECK_MSG(fabsf(out[i] - (in[i] + 1.0f)) < 1e-5f,
                           "dynamic shared mismatch [%zu] (%zuB): got=%g expected=%g",
                           i, bytes, out[i], in[i] + 1.0f);
    }

    ace_buffer_free(bin);
    ace_buffer_free(bout);
    free(in);
    free(out);
    ace_kernel_set_config(k, NULL);
    return ACE_TEST_PASS;
}

static int test_dyn_8k(ace_device_t dev, void* ud) {
    (void)ud; return run_case(dev, 8u * 1024u, 0);
}
static int test_dyn_16k(ace_device_t dev, void* ud) {
    (void)ud; return run_case(dev, 16u * 1024u, 0);
}
static int test_dyn_8k_again(ace_device_t dev, void* ud) {
    (void)ud; return run_case(dev, 8u * 1024u, 0);
}
static int test_dyn_64k(ace_device_t dev, void* ud) {
    (void)ud; return run_case(dev, 64u * 1024u, 0);
}
static int test_dyn_64k_carveout(ace_device_t dev, void* ud) {
    (void)ud; return run_case(dev, 64u * 1024u, 1);
}

int main(void) {
    ace_test_case_t cases[] = {
        { "dyn_smem_8k", test_dyn_8k, NULL },
        { "dyn_smem_16k", test_dyn_16k, NULL },
        { "dyn_smem_8k_again", test_dyn_8k_again, NULL },
        { "dyn_smem_64k", test_dyn_64k, NULL },
        { "dyn_smem_64k_carveout", test_dyn_64k_carveout, NULL },
    };
    return ace_test_run_devices("Dynamic_Shared_Memory", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
