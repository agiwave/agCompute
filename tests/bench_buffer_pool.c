/**
 * @file bench_buffer_pool.c
 * @brief OPT-M09：内部设备缓冲复用池 A/B 基准
 *
 * 用法：bench_buffer_pool [CPU|CUDA|OPENCL|VULKAN] [on|off]
 *   on  = 默认启用内部复用池；off = ACE_BUFFER_POOL=0（直接分配/释放）
 * 调用方代码完全相同，仅通过内部开关测量核心层池化收益。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "lib/ace_bench.h"

int main(int argc, char** argv) {
    ace_device_type_t type = ACE_DEVICE_ALL;
    if (argc >= 2) {
        if (strcmp(argv[1], "CPU") == 0) type = ACE_DEVICE_CPU;
        else if (strcmp(argv[1], "CUDA") == 0) type = ACE_DEVICE_CUDA;
        else if (strcmp(argv[1], "OPENCL") == 0) type = ACE_DEVICE_OPENCL;
        else if (strcmp(argv[1], "VULKAN") == 0) type = ACE_DEVICE_VULKAN;
    }
    /* 必须在首次 ACE 缓冲分配之前设置（内部开关只读取一次） */
    if (argc >= 3 && strcmp(argv[2], "off") == 0)
        putenv((char*)"ACE_BUFFER_POOL=0");
    else
        putenv((char*)"ACE_BUFFER_POOL=1");

    ace_device_t dev = NULL;
    if (ace_device_get(type, 0, &dev) != ACE_OK || !dev) {
        printf("device unavailable\n");
        return 1;
    }
    ace_device_props_t p;
    ace_device_props(dev, &p);
    printf("=== Buffer Pool A/B [%s] mode=%s ===\n", p.name,
           (argc >= 3 && strcmp(argv[2], "off") == 0) ? "off" : "on");

    const int n = 500;
    const size_t sizes[] = {1024, 32768, 1048576};
    for (int s = 0; s < 3; s++) {
        size_t sz = sizes[s];
        /* 预热：让池达到稳态（off 模式无池，仅一次热身后测量） */
        for (int i = 0; i < 4; i++) {
            ace_buffer_t b = NULL;
            if (ace_buffer_alloc(dev, sz, &b) != ACE_OK) return 1;
            ace_buffer_free(b);
        }
        double t0 = ace_bench_ms();
        for (int i = 0; i < n; i++) {
            ace_buffer_t b = NULL;
            if (ace_buffer_alloc(dev, sz, &b) != ACE_OK) return 1;
            ace_buffer_free(b);
        }
        double t1 = ace_bench_ms();
        printf("  size=%8zu B : %8.3f us/alloc+free\n", sz, (t1 - t0) * 1000.0 / n);
    }
    ace_device_release(dev);
    return 0;
}
