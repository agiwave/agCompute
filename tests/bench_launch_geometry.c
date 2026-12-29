/**
 * @file bench_launch_geometry.c
 * @brief OPT-O02/B16：内部启动几何策略的实测 A/B
 *
 * 同一份内核源码、同一组参数：
 *   - auto   : ace_kernel_invoke（核心层按设备元信息自动推导 block）
 *   - fixed256: ace_kernel_launch + 显式 block=256（调优前基线）
 * 调用方代码不出现任何设备/厂商判断。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

ACE_KERNEL(bg_block_reduce,
    void bg_block_reduce(int n, ACE_T* out) {
        ACE_SHARED(float, work, 256);
        int tid = LID;
        float s = 0.0f;
        for (int k = GID; k < n; k += BSIZE * NBLOCKS) s += (float)(k + 1);
        work[tid] = s;
        BARRIER();
        for (int stride = BSIZE >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) work[tid] += work[tid + stride];
            BARRIER();
        }
        if (tid == 0) out[BID] = k_from_float(work[0]);
    }
)

int main(int argc, char** argv) {
    ace_device_type_t type = ACE_DEVICE_ALL;
    int idx = 0;
    if (argc >= 2) {
        if (strcmp(argv[1], "CPU") == 0) type = ACE_DEVICE_CPU;
        else if (strcmp(argv[1], "CUDA") == 0) type = ACE_DEVICE_CUDA;
        else if (strcmp(argv[1], "OPENCL") == 0) type = ACE_DEVICE_OPENCL;
        else if (strcmp(argv[1], "VULKAN") == 0) type = ACE_DEVICE_VULKAN;
        if (argc >= 3) idx = atoi(argv[2]);
    }
    ace_device_t dev = NULL;
    if (ace_device_get(type, idx, &dev) != ACE_OK || !dev) {
        printf("device unavailable\n");
        return 1;
    }
    ace_device_props_t p;
    ace_device_props(dev, &p);
    printf("=== Internal Launch Geometry A/B [%s: %s] ===\n",
           (p.type == ACE_DEVICE_CPU) ? "CPU" :
           (p.type == ACE_DEVICE_CUDA) ? "CUDA" :
           (p.type == ACE_DEVICE_OPENCL) ? "OPENCL" : "VULKAN", p.name);

    const int n = 2048;
    const size_t max_blocks = 1024;
    ace_buffer_t out = NULL;
    if (ace_buffer_alloc(dev, max_blocks * sizeof(float), &out) != ACE_OK) return 1;

    int arg_n = n;
    void* args[] = {&arg_n, out};
    size_t sizes[] = {sizeof(int), 0};
    ace_kernel_t k = _ace_get_bg_block_reduce();
    ace_launch_config_t fixed = ace_launch_1d((size_t)n, 256);

    /* 两条路径各自预热后再计时：CPU 块级调度在显式 block=256 超订阅后会
     * 改变 OpenMP 线程池状态，先跑 256 预热会污染后续 auto 的计时。 */
    const int iters = 8;
    for (int i = 0; i < 2; i++)
        ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n, args, sizes, 2);
    double t0 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n, args, sizes, 2);
    double t1 = ace_bench_ms();
    for (int i = 0; i < 2; i++)
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &fixed, args, sizes, 2);
    double t2 = ace_bench_ms();
    for (int i = 0; i < iters; i++)
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &fixed, args, sizes, 2);
    double t3 = ace_bench_ms();

    double auto_ms = (t1 - t0) / iters;
    double fixed_ms = (t3 - t2) / iters;
    printf("  auto (ace_kernel_invoke) : %8.3f ms/launch\n", auto_ms);
    printf("  fixed block=256          : %8.3f ms/launch\n", fixed_ms);
    printf("  speedup                  : %8.2fx\n",
           auto_ms > 0.0 ? fixed_ms / auto_ms : 0.0);

    ace_buffer_free(out);
    ace_device_release(dev);
    return 0;
}
