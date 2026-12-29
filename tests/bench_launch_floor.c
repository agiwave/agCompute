/**
 * @file bench_launch_floor.c
 * @brief OPT-O06：启动地板（launch floor）基准——N×sync vs N×async+单次
 *        stream_sync vs graph capture/replay，覆盖本机所有可用后端。
 *
 * 测量目标（对齐 Strata ACE A/B 的 3.7 µs/call sync tax 对照）：
 *   1. launch_sync_us   ：每次 ace_kernel_launch（API 自身同步）的均摊开销；
 *   2. launch_async_us  ：连续 batch 次 ace_kernel_launch_async 后单次
 *                         ace_stream_sync 的均摊提交开销；
 *   3. graph_replay_us  ：捕获 N 个空内核为图、实例化后单次
 *                         ace_graph_launch 重放的均摊开销（N 取 32，与
 *                         async 批大小一致，直接可比）；
 *   4. graph_capture_ms ：一次性捕获+实例化延迟（冷路径，不计入重放）。
 *
 * 判读：graph/batch 模式的 per-call 开销显著低于 sync 模式即说明
 * decode 路径应走批量提交/图重放（OPT-O06 验收：CUDA/HIP ≤2 µs/call）。
 *
 * 用法: bench_launch_floor [device_type]
 *   device_type 省略时测量所有可用设备（含 CPU）；指定时只测该类型。
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "lib/ace_bench.h"

/* 空内核：单线程写一个 int，用于测纯启动/同步/图重放开销 */
ACE_KERNEL(lf_noop,
    void lf_noop(int* out) {
        if (GID == 0) out[0] = 1;
    }
)

/* 批大小：与 bench_backends 的 measure_launch_async 一致，保证可比 */
#define LF_BATCH 32

static const char* dev_type_name(ace_device_type_t t) {
    switch (t) {
        case ACE_DEVICE_CPU:    return "CPU";
        case ACE_DEVICE_CUDA:   return "CUDA";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        case ACE_DEVICE_HIP:    return "HIP";
        default:                return "UNKNOWN";
    }
}

typedef struct {
    int valid;
    const char* type_name;
    char name[128];
    double launch_sync_us;
    double launch_async_us;
    double graph_replay_us;   /* -1 = 后端不支持图 */
    double graph_capture_ms;  /* -1 = 不支持/失败 */
} lf_result_t;

/* --- 1. 同步启动地板：每次 launch 均含完整同步 --- */
static double measure_sync(ace_device_t dev, ace_buffer_t out) {
    ace_kernel_t k = _ace_get_lf_noop();
    ace_launch_config_t cfg = ace_launch_1d(1, 1);
    void* args[1] = { out };
    size_t sizes[1] = { 0 };
    for (int i = 0; i < 8; i++)
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
    int iters = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        for (int i = 0; i < 16; i++)
            ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        iters += 16;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 150.0);
    return (t1 - t0) * 1000.0 / (double)iters;
}

/* --- 2. 异步批量提交地板：batch 次提交 + 单次 stream_sync 均摊 --- */
static double measure_async(ace_device_t dev, ace_buffer_t out, ace_stream_t stream) {
    ace_kernel_t k = _ace_get_lf_noop();
    ace_launch_config_t cfg = ace_launch_1d(1, 1);
    void* args[1] = { out };
    size_t sizes[1] = { 0 };
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < LF_BATCH; i++)
            ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1, stream);
        ace_stream_sync(stream);
    }
    int total = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        for (int i = 0; i < LF_BATCH; i++)
            ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1, stream);
        ace_stream_sync(stream);
        total += LF_BATCH;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 150.0);
    return (t1 - t0) * 1000.0 / (double)total;
}

/* --- 3. 图捕获/实例化/重放地板 --- */
static double measure_graph(ace_device_t dev, ace_buffer_t out, ace_stream_t stream,
                            double* capture_ms) {
    *capture_ms = -1.0;
    ace_kernel_t k = _ace_get_lf_noop();
    ace_launch_config_t cfg = ace_launch_1d(1, 1);
    void* args[1] = { out };
    size_t sizes[1] = { 0 };

    /* 捕获 LF_BATCH 个空内核 */
    if (ace_graph_begin_capture(stream) != ACE_OK) return -1.0;
    for (int i = 0; i < LF_BATCH; i++) {
        if (ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1,
                                    stream) != ACE_OK) {
            ace_graph_cancel_capture(stream);
            return -1.0;
        }
    }
    ace_graph_t graph = NULL;
    if (ace_graph_end_capture(stream, &graph) != ACE_OK || !graph) {
        ace_graph_cancel_capture(stream);
        return -1.0;
    }
    void* exec = NULL;
    double tc0 = ace_bench_ms();
    if (ace_graph_instantiate(graph, &exec) != ACE_OK || !exec) {
        ace_graph_destroy(graph);
        return -1.0;
    }
    *capture_ms = (ace_bench_ms() - tc0);
    /* 预上传（不支持的后端返回 NOT_SUPPORTED，忽略） */
    ace_graph_upload(stream, exec);

    /* 预热重放 */
    for (int i = 0; i < 8; i++)
        ace_graph_launch(stream, exec);
    ace_stream_sync(stream);

    int total = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        for (int i = 0; i < LF_BATCH; i++)
            ace_graph_launch(stream, exec);
        ace_stream_sync(stream);
        total += LF_BATCH;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 150.0);
    ace_graph_exec_destroy(exec);
    ace_graph_destroy(graph);
    return (t1 - t0) * 1000.0 / (double)total;
}

static void bench_device(ace_device_t dev, const ace_device_props_t* props, lf_result_t* r) {
    memset(r, 0, sizeof(*r));
    r->valid = 1;
    r->type_name = dev_type_name(props->type);
    snprintf(r->name, sizeof(r->name), "%s", props->name);
    r->launch_sync_us = -1.0;
    r->launch_async_us = -1.0;
    r->graph_replay_us = -1.0;
    r->graph_capture_ms = -1.0;

    printf("\n[%s] %s\n", r->type_name, props->name);

    ace_buffer_t out = NULL;
    if (ace_buffer_alloc(dev, 64, &out) != ACE_OK) {
        printf("  (buffer alloc failed, skip)\n");
        return;
    }

    r->launch_sync_us = measure_sync(dev, out);
    printf("  launch_sync    : %10.2f us/call (N x sync)\n", r->launch_sync_us);

    ace_stream_t stream = NULL;
    if (ace_stream_create(dev, &stream) == ACE_OK && stream) {
        r->launch_async_us = measure_async(dev, out, stream);
        printf("  launch_async   : %10.2f us/call (batch %d + 1 sync)\n",
               r->launch_async_us, LF_BATCH);
        r->graph_replay_us = measure_graph(dev, out, stream, &r->graph_capture_ms);
        if (r->graph_replay_us >= 0.0) {
            printf("  graph_replay    : %10.2f us/call (graph of %d, capture %.2f ms)\n",
                   r->graph_replay_us, LF_BATCH, r->graph_capture_ms);
        } else {
            printf("  graph_replay    :        N/A (后端不支持图捕获)\n");
        }
        ace_stream_destroy(stream);
    } else {
        printf("  (stream create failed, async/graph N/A)\n");
    }

    ace_buffer_free(out);
}

static void print_matrix(const lf_result_t* rs, int n) {
    printf("\n==================== launch floor 对比矩阵 (us/call) ====================\n");
    printf("%-16s", "metric");
    for (int i = 0; i < n; i++) printf(" %14s", rs[i].type_name);
    printf("\n");
    struct { const char* name; double lf_result_t::*field; } rows[] = {
        { "launch_sync",  &lf_result_t::launch_sync_us },
        { "launch_async", &lf_result_t::launch_async_us },
        { "graph_replay", &lf_result_t::graph_replay_us },
    };
    for (size_t r = 0; r < sizeof(rows) / sizeof(rows[0]); r++) {
        printf("%-16s", rows[r].name);
        for (int i = 0; i < n; i++) {
            double v = rs[i].*(rows[r].field);
            if (v < 0.0) printf(" %14s", "N/A");
            else printf(" %14.2f", v);
        }
        printf("\n");
    }
    printf("=========================================================================\n");
    printf("判读：graph_replay / launch_async 显著低于 launch_sync 即 decode 路径\n"
           "应走批量提交或图重放（OPT-O06 验收：GPU 后端 <=2 us/call）。\n");
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &count) != ACE_OK) {
        printf("device discovery failed\n");
        return 1;
    }
    lf_result_t results[8];
    int nres = 0;
    for (int i = 0; i < count && nres < 8; i++) {
        ace_device_t dev = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK || !dev) continue;
        ace_device_props_t props;
        ace_device_props(dev, &props);
        const char* dn = dev_type_name(props.type);
        if (filter && strcmp(filter, dn) != 0) {
            ace_device_release(dev);
            continue;
        }
        bench_device(dev, &props, &results[nres]);
        nres++;
        ace_device_release(dev);
    }
    if (nres == 0) {
        printf("no matching device\n");
        return 1;
    }
    print_matrix(results, nres);
    return 0;
}