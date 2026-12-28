/**
 * @file bench_backends.c
 * @brief 跨后端逐段性能对比基准（CPU / CUDA / OpenCL / Vulkan / HIP 通用）
 *
 * 测量同一条 ACE 公共 API 在每一段的开销，用于定位后端间差异与回归：
 *   - 启动延迟：同步启动（含等待）、异步提交均摊开销
 *   - 事件往返：ace_event_record + ace_event_sync
 *   - 主机/设备带宽：H2D / D2H / D2D / memset
 *   - 计算吞吐：vec_add 带宽、FP32 tiled GEMM、纯 FMA 峰值估算
 *   - 首次 JIT 编译延迟（冷启动）
 *   - 网关分发开销（ace_gateway_launch_on_stream，热算子路径）
 *   - 跨设备拷贝带宽（存在多个不同后端设备时，经主机暂存路径）
 *
 * 用法: bench_backends [device_type]
 *   device_type 省略时测量所有可用设备（含 CPU）；指定时只测该类型，
 *   例如 bench_backends CUDA / bench_backends OPENCL。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "lib/ace_bench.h"

/* ============================================================================
 * 基准内核
 * ============================================================================ */

/* 空内核：单线程写一个 int，用于测纯启动/同步/分发开销 */
ACE_KERNEL(bb_noop,
    void bb_noop(int* out) {
        if (GID == 0) out[0] = 1;
    }
)

/* 纯计算：每线程 8 路独立 FMA × 256 轮 = 4096 FLOPs/线程 */
ACE_KERNEL(bb_fma,
    void bb_fma(int n, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float a0 = (float)(i & 7) * 0.001f + 1.0f;
            float a1 = a0 + 0.1f;
            float a2 = a0 + 0.2f;
            float a3 = a0 + 0.3f;
            float a4 = a0 + 0.4f;
            float a5 = a0 + 0.5f;
            float a6 = a0 + 0.6f;
            float a7 = a0 + 0.7f;
            float b = 1.000001f;
            float c = 0.000001f;
            for (int k = 0; k < 256; k++) {
                a0 = k_fma(a0, b, c); a1 = k_fma(a1, b, c);
                a2 = k_fma(a2, b, c); a3 = k_fma(a3, b, c);
                a4 = k_fma(a4, b, c); a5 = k_fma(a5, b, c);
                a6 = k_fma(a6, b, c); a7 = k_fma(a7, b, c);
            }
            out[i] = k_from_float(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
        }
    }
)

/* 访存流式：c[i] = a[i] + b[i] */
ACE_KERNEL(bb_vec_add,
    void bb_vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
)

/* 64x64 tiled FP32 GEMM（与 bench_gemm 的 bench_gemm_tile 同构，仅测 tb=0） */
ACE_KERNEL(bb_gemm_tile,
    void bb_gemm_tile(int M, int N, int K, ACE_T* A, ACE_T* B, ACE_T* C,
                      int lda, int ldb, int ldc, int tb) {
        ACE_SHARED(float, As, 64 * 16);
        ACE_SHARED(float, Bs, 16 * 64);
        int lid = LID;
        int tx = lid & 15;
        int ty = lid >> 4;
        int bm = BID_Y * 64;
        int bn = BID_X * 64;
        float acc[4][4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            for (int e = 0; e < 4; e++) {
                int ix = lid + e * 256;
                int r = ix >> 4;
                int c = ix & 15;
                int gm = bm + r;
                int gk = k0 + c;
                As[r * 16 + c] = (gm < M && gk < K) ? k_to_float(A[gm * lda + gk]) : 0.0f;
            }
            if (tb) {
                for (int e = 0; e < 4; e++) {
                    int ix = lid + e * 256;
                    int cn = ix >> 4;
                    int rk = ix & 15;
                    int gk = k0 + rk;
                    int gn = bn + cn;
                    float v = 0.0f;
                    if (gk < K && gn < N) v = k_to_float(B[gn * ldb + gk]);
                    Bs[rk * 64 + cn] = v;
                }
            } else {
                for (int e = 0; e < 4; e++) {
                    int ix = lid + e * 256;
                    int rk = ix >> 6;
                    int cn = ix & 63;
                    int gk = k0 + rk;
                    int gn = bn + cn;
                    float v = 0.0f;
                    if (gk < K && gn < N) v = k_to_float(B[gk * ldb + gn]);
                    Bs[rk * 64 + cn] = v;
                }
            }
            BARRIER();
            for (int kk = 0; kk < 16; kk++) {
                float a[4];
                float b[4];
                for (int i = 0; i < 4; i++)
                    a[i] = As[(ty * 4 + i) * 16 + kk];
                for (int j = 0; j < 4; j++)
                    b[j] = Bs[kk * 64 + (tx * 4 + j)];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
            }
            BARRIER();
        }
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                int gm = bm + ty * 4 + i;
                int gn = bn + tx * 4 + j;
                if (gm < M && gn < N) C[gm * ldc + gn] = k_from_float(acc[i][j]);
            }
    }
)

/* ============================================================================
 * 结果收集
 * ============================================================================ */

typedef struct {
    int valid;
    const char* type_name;
    char name[128];
    /* 各段指标；-1 表示不适用/未测 */
    double launch_sync_us;
    double launch_async_us;
    double event_us;
    double h2d_gbps;
    double d2h_gbps;
    double d2d_gbps;
    double memset_gbps;
    double vec_add_gbps;
    double fma_gflops;
    double gemm_gflops;
    double compile_ms;
    double gateway_us;
    double direct_async_us;
    int has_gateway;
} dev_result_t;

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

/* ============================================================================
 * 分段测量
 * ============================================================================ */

/* 同步启动延迟：单线程空内核 + 后端同步（API 自身已同步），返回 us/次 */
static double measure_launch_sync(ace_device_t dev, ace_buffer_t out) {
    ace_kernel_t k = _ace_get_bb_noop();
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

/* 异步提交均摊开销：连续提交 batch 个空内核后同步一次 */
static double measure_launch_async(ace_device_t dev, ace_buffer_t out,
                                   ace_stream_t stream) {
    ace_kernel_t k = _ace_get_bb_noop();
    ace_launch_config_t cfg = ace_launch_1d(1, 1);
    void* args[1] = { out };
    size_t sizes[1] = { 0 };
    const int batch = 32;
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < batch; i++)
            ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1, stream);
        ace_stream_sync(stream);
    }
    int total = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        for (int i = 0; i < batch; i++)
            ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1, stream);
        ace_stream_sync(stream);
        total += batch;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 150.0);
    return (t1 - t0) * 1000.0 / (double)total;
}

/* 事件往返：record + sync */
static double measure_event_roundtrip(ace_device_t dev, ace_stream_t stream) {
    ace_event_t ev = NULL;
    if (ace_event_create(dev, 0, &ev) != ACE_OK) return -1.0;
    for (int i = 0; i < 4; i++) {
        ace_event_record(stream, ev);
        ace_event_sync(ev);
    }
    int iters = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        for (int i = 0; i < 8; i++) {
            ace_event_record(stream, ev);
            ace_event_sync(ev);
        }
        iters += 8;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 120.0);
    ace_event_destroy(ev);
    return (t1 - t0) * 1000.0 / (double)iters;
}

/* 时间驱动循环：每次回调处理 bytes 字节，返回 GB/s */
static double measure_bw(size_t bytes, double (*op)(void* ctx), void* ctx) {
    /* 预热 */
    for (int i = 0; i < 2; i++) op(ctx);
    int iters = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        op(ctx);
        iters++;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 200.0);
    double sec = (t1 - t0) / 1000.0;
    return (double)bytes * (double)iters / sec / 1e9;
}

typedef struct {
    ace_device_t dev;
    ace_buffer_t dst;
    ace_buffer_t src;
    void* host;
    size_t bytes;
} mem_ctx_t;

static double op_h2d(void* p) {
    mem_ctx_t* c = (mem_ctx_t*)p;
    ace_buffer_write(c->dst, c->host, c->bytes);
    return 0.0;
}
static double op_d2h(void* p) {
    mem_ctx_t* c = (mem_ctx_t*)p;
    ace_buffer_read(c->src, c->host, c->bytes);
    return 0.0;
}
static double op_d2d(void* p) {
    mem_ctx_t* c = (mem_ctx_t*)p;
    ace_buffer_copy(c->dst, c->src, c->bytes);
    return 0.0;
}
static double op_memset(void* p) {
    mem_ctx_t* c = (mem_ctx_t*)p;
    ace_buffer_memset(c->dst, 0, 0, c->bytes);
    return 0.0;
}

/* 核函数吞吐计时：每次回调执行 batch 次启动，返回 GB/s 或 GFLOPS */
typedef struct {
    ace_device_t dev;
    ace_kernel_t k;
    ace_launch_config_t cfg;
    void* args[16];
    size_t sizes[16];
    int nargs;
    double work;     /* 每次启动的字节数或 FLOPs */
    int batch;
} kctx_t;

static double op_kernel(void* p) {
    kctx_t* c = (kctx_t*)p;
    for (int i = 0; i < c->batch; i++)
        ace_kernel_launch(c->dev, c->k, ACE_DTYPE_FLOAT32, &c->cfg, c->args, c->sizes, c->nargs);
    return 0.0;
}

static double measure_kernel_rate(kctx_t* c, double* rate_out) {
    for (int i = 0; i < 2; i++) op_kernel(c);
    int rounds = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        op_kernel(c);
        rounds++;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 250.0);
    double sec = (t1 - t0) / 1000.0;
    double total = (double)rounds * (double)c->batch;
    *rate_out = c->work * total / sec / 1e9;
    return sec / total;
}

/* 首次 JIT 编译延迟（ms）：注册一个全新内核名，计时首次启动 */
static double measure_compile_ms(ace_device_t dev, ace_buffer_t out) {
    const char* base = getenv("ACE_BENCH_COLD");
    static int seq = 0;
    double best = -1.0;
    int trials = 3;
    for (int t = 0; t < trials; t++) {
        char name[96];
        char src[256];
        char tag[32];
        size_t ti = 0;
        if (base) {
            for (; base[ti] && ti + 1 < sizeof(tag); ti++) {
                char c = base[ti];
                tag[ti] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9') || c == '_') ? c : '_';
            }
        }
        tag[ti] = '\0';
        snprintf(name, sizeof(name), "bb_cold_%s_%u_%u",
                 tag[0] ? tag : "k", (unsigned)(uintptr_t)&seq & 0xffffu,
                 (unsigned)++seq);
        snprintf(src, sizeof(src),
                 "void %s(ACE_T* out) { if (GID == 0) out[0] = k_from_float(1.0f); }", name);
        ace_kernel_t k = ace_kernel_register(name, src);
        if (!k) continue;
        ace_launch_config_t cfg = ace_launch_1d(1, 1);
        void* args[1] = { out };
        size_t sizes[1] = { 0 };
        double t0 = ace_bench_ms();
        ace_error_t err = ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1);
        double dt = ace_bench_ms() - t0;
        if (err != ACE_OK) return -1.0;
        if (best < 0.0 || dt < best) best = dt;
    }
    return best;
}

/* 网关分发开销：热算子经 ace_gateway_launch_on_stream 提交（不含同步） */
static double measure_gateway_us(ace_device_t dev, ace_buffer_t out, ace_stream_t stream,
                                 int* has_gw, double* direct_us) {
    *has_gw = 0;
    *direct_us = -1.0;
    void* native_out = NULL;
    if (ace_buffer_native_ptr(out, &native_out) != ACE_OK || !native_out) return -1.0;

    const void* tag = (const void*)(uintptr_t)0xBEEF0001u;
    size_t arg_sizes[1] = { 0 };
    if (ace_gateway_register_kernel(tag, _ace_get_bb_noop(), ACE_DTYPE_FLOAT32,
                                    arg_sizes, 1, NULL) != ACE_OK)
        return -1.0;

    size_t grid[3] = { 1, 1, 1 };
    size_t block[3] = { 1, 1, 1 };
    void* gargs[1] = { &native_out };
    if (ace_gateway_launch_on_stream(tag, grid, block, gargs, 0, stream, NULL) != ACE_OK)
        return -1.0;
    ace_stream_sync(stream);
    *has_gw = 1;

    const int batch = 32;
    int total = 0;
    double t0 = ace_bench_ms();
    double t1;
    do {
        for (int i = 0; i < batch; i++)
            ace_gateway_launch_on_stream(tag, grid, block, gargs, 0, stream, NULL);
        ace_stream_sync(stream);
        total += batch;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 150.0);
    double gw_us = (t1 - t0) * 1000.0 / (double)total;

    /* 对照：同一内核直接走 ace_kernel_launch_async（相同流/相同批大小） */
    ace_kernel_t k = _ace_get_bb_noop();
    ace_launch_config_t cfg = ace_launch_1d(1, 1);
    void* args[1] = { out };
    size_t sizes[1] = { 0 };
    for (int i = 0; i < batch; i++)
        ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1, stream);
    ace_stream_sync(stream);
    total = 0;
    t0 = ace_bench_ms();
    do {
        for (int i = 0; i < batch; i++)
            ace_kernel_launch_async(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, 1, stream);
        ace_stream_sync(stream);
        total += batch;
        t1 = ace_bench_ms();
    } while (t1 - t0 < 150.0);
    *direct_us = (t1 - t0) * 1000.0 / (double)total;
    return gw_us;
}

/* ============================================================================
 * 单设备全段测量
 * ============================================================================ */

static void bench_device(ace_device_t dev, const ace_device_props_t* props, dev_result_t* r) {
    memset(r, 0, sizeof(*r));
    r->valid = 1;
    r->type_name = dev_type_name(props->type);
    snprintf(r->name, sizeof(r->name), "%s", props->name);
    r->compile_ms = -1.0;
    r->gateway_us = -1.0;
    r->direct_async_us = -1.0;

    printf("\n[%s] %s\n", r->type_name, props->name);
    printf("  props: cu=%d clock=%dMHz warp=%d max_threads=%zu smem=%zuKB l2=%zuKB integrated=%d\n",
           props->compute_units, props->clock_rate_khz / 1000, (int)props->warp_size,
           props->max_threads, props->max_shared_memory / 1024,
           props->l2_cache_size / 1024, props->integrated);

    ace_stream_t stream = NULL;
    if (ace_stream_create(dev, &stream) != ACE_OK) stream = NULL;

    /* --- 启动/同步/事件（1 block x 1 thread 空内核） --- */
    {
        ace_buffer_t out = NULL;
        if (ace_buffer_alloc(dev, 64, &out) == ACE_OK) {
            r->launch_sync_us = measure_launch_sync(dev, out);
            printf("  launch_sync   : %10.2f us/launch\n", r->launch_sync_us);
            if (stream) {
                r->launch_async_us = measure_launch_async(dev, out, stream);
                printf("  launch_async  : %10.2f us/launch\n", r->launch_async_us);
                r->event_us = measure_event_roundtrip(dev, stream);
                printf("  event_roundtrip: %9.2f us\n", r->event_us);
            }
            r->compile_ms = measure_compile_ms(dev, out);
            if (r->compile_ms >= 0.0)
                printf("  compile_cold  : %10.2f ms (首次 JIT 编译+加载)\n", r->compile_ms);
            else
                printf("  compile_cold  :        N/A (无 JIT)\n");
            if (stream) {
                r->gateway_us = measure_gateway_us(dev, out, stream, &r->has_gateway,
                                                   &r->direct_async_us);
                if (r->has_gateway)
                    printf("  gateway_hot   : %10.2f us/launch (direct async %.2f us)\n",
                           r->gateway_us, r->direct_async_us);
                else
                    printf("  gateway_hot   :        N/A\n");
            }
            ace_buffer_free(out);
        }
    }

    /* --- 内存带宽（64MB） --- */
    {
        const size_t bytes = 64u * 1024u * 1024u;
        void* host = malloc(bytes);
        ace_buffer_t a = NULL, b = NULL;
        if (host && ace_buffer_alloc(dev, bytes, &a) == ACE_OK &&
            ace_buffer_alloc(dev, bytes, &b) == ACE_OK) {
            memset(host, 0x3f, bytes);
            mem_ctx_t mc = { dev, a, b, host, bytes };
            r->h2d_gbps = measure_bw(bytes, op_h2d, &mc);
            r->d2h_gbps = measure_bw(bytes, op_d2h, &mc);
            r->d2d_gbps = measure_bw(bytes, op_d2d, &mc);
            r->memset_gbps = measure_bw(bytes, op_memset, &mc);
            printf("  h2d / d2h     : %10.2f / %.2f GB/s\n", r->h2d_gbps, r->d2h_gbps);
            printf("  d2d / memset  : %10.2f / %.2f GB/s\n", r->d2d_gbps, r->memset_gbps);
        }
        if (a) ace_buffer_free(a);
        if (b) ace_buffer_free(b);
        free(host);
    }

    /* --- vec_add 带宽（4M floats，读 2 写 1） --- */
    {
        int n = 4 * 1024 * 1024;
        const size_t bytes = (size_t)n * sizeof(float);
        ace_buffer_t a = NULL, b = NULL, c = NULL;
        if (ace_buffer_alloc(dev, bytes, &a) == ACE_OK &&
            ace_buffer_alloc(dev, bytes, &b) == ACE_OK &&
            ace_buffer_alloc(dev, bytes, &c) == ACE_OK) {
            ace_buffer_memset(a, 0, 0, bytes);
            ace_buffer_memset(b, 0, 0, bytes);
            kctx_t kc;
            memset(&kc, 0, sizeof(kc));
            kc.dev = dev;
            kc.k = _ace_get_bb_vec_add();
            kc.cfg = ace_launch_1d((size_t)n, 256);
            kc.args[0] = &n; kc.sizes[0] = sizeof(int);
            kc.args[1] = a;  kc.sizes[1] = 0;
            kc.args[2] = b;  kc.sizes[2] = 0;
            kc.args[3] = c;  kc.sizes[3] = 0;
            kc.nargs = 4;
            kc.work = 3.0 * (double)bytes;
            kc.batch = 1;
            double rate = 0.0;
            double per = measure_kernel_rate(&kc, &rate);
            r->vec_add_gbps = rate;
            printf("  vec_add       : %10.2f GB/s (%.3f ms/launch)\n", rate, per * 1000.0);
        }
        if (a) ace_buffer_free(a);
        if (b) ace_buffer_free(b);
        if (c) ace_buffer_free(c);
    }

    /* --- 纯 FMA 算力（1M 线程 × 4096 FLOPs） --- */
    {
        int n = 1024 * 1024;
        ace_buffer_t out = NULL;
        if (ace_buffer_alloc(dev, (size_t)n * sizeof(float), &out) == ACE_OK) {
            kctx_t kc;
            memset(&kc, 0, sizeof(kc));
            kc.dev = dev;
            kc.k = _ace_get_bb_fma();
            kc.cfg = ace_launch_1d((size_t)n, 256);
            kc.args[0] = &n;   kc.sizes[0] = sizeof(int);
            kc.args[1] = out;  kc.sizes[1] = 0;
            kc.nargs = 2;
            kc.work = 2.0 * 2048.0 * (double)n;
            kc.batch = 1;
            double rate = 0.0;
            double per = measure_kernel_rate(&kc, &rate);
            r->fma_gflops = rate;
            printf("  fma_peak_est  : %10.2f GFLOPS (%.3f ms/launch)\n", rate, per * 1000.0);
            ace_buffer_free(out);
        }
    }

    /* --- FP32 tiled GEMM（512x2048x1024） --- */
    {
        const int M = 512, N = 2048, K = 1024;
        const int lda = K, ldb = N, ldc = N, tb = 0;
        size_t abytes = (size_t)M * lda * sizeof(float);
        size_t bbytes = (size_t)K * ldb * sizeof(float);
        size_t cbytes = (size_t)M * ldc * sizeof(float);
        ace_buffer_t bA = NULL, bB = NULL, bC = NULL;
        if (ace_buffer_alloc(dev, abytes, &bA) == ACE_OK &&
            ace_buffer_alloc(dev, bbytes, &bB) == ACE_OK &&
            ace_buffer_alloc(dev, cbytes, &bC) == ACE_OK) {
            ace_buffer_memset(bA, 0, 0, abytes);
            ace_buffer_memset(bB, 0, 0, bbytes);
            kctx_t kc;
            memset(&kc, 0, sizeof(kc));
            kc.dev = dev;
            kc.k = _ace_get_bb_gemm_tile();
            kc.cfg.grid[0] = (size_t)((N + 63) / 64);
            kc.cfg.grid[1] = (size_t)((M + 63) / 64);
            kc.cfg.grid[2] = 1;
            kc.cfg.block[0] = 16; kc.cfg.block[1] = 16; kc.cfg.block[2] = 1;
            kc.cfg.shared_mem = 0;
            kc.cfg.dtype2 = ACE_DTYPE_AUTO;
            int aM = M, aN = N, aK = K, alda = lda, aldb = ldb, aldc = ldc, atb = tb;
            kc.args[0] = &aM; kc.sizes[0] = sizeof(int);
            kc.args[1] = &aN; kc.sizes[1] = sizeof(int);
            kc.args[2] = &aK; kc.sizes[2] = sizeof(int);
            kc.args[3] = bA;  kc.sizes[3] = 0;
            kc.args[4] = bB;  kc.sizes[4] = 0;
            kc.args[5] = bC;  kc.sizes[5] = 0;
            kc.args[6] = &alda; kc.sizes[6] = sizeof(int);
            kc.args[7] = &aldb; kc.sizes[7] = sizeof(int);
            kc.args[8] = &aldc; kc.sizes[8] = sizeof(int);
            kc.args[9] = &atb;  kc.sizes[9] = sizeof(int);
            kc.nargs = 10;
            kc.work = 2.0 * (double)M * (double)N * (double)K;
            kc.batch = 2;
            double rate = 0.0;
            double per = measure_kernel_rate(&kc, &rate);
            r->gemm_gflops = rate;
            printf("  gemm_fp32     : %10.2f GFLOPS (%.3f ms/launch)\n", rate, per * 1000.0);
        }
        if (bA) ace_buffer_free(bA);
        if (bB) ace_buffer_free(bB);
        if (bC) ace_buffer_free(bC);
    }

    if (stream) ace_stream_destroy(stream);
}

/* ============================================================================
 * 跨设备拷贝带宽（不同后端设备之间，经主机暂存）
 * ============================================================================ */

static void bench_cross_device(void) {
    ace_device_t devs[8];
    int nd = 0;
    int count = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &count) != ACE_OK) return;
    for (int i = 0; i < count && nd < 8; i++) {
        ace_device_t d = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &d) == ACE_OK && d) devs[nd++] = d;
    }
    int a = -1, b = -1;
    for (int i = 0; i < nd && a < 0; i++) {
        ace_device_props_t pa;
        ace_device_props(devs[i], &pa);
        for (int j = 0; j < nd; j++) {
            if (i == j) continue;
            ace_device_props_t pb;
            ace_device_props(devs[j], &pb);
            if (pa.type != pb.type) { a = i; b = j; break; }
        }
    }
    if (a < 0 || b < 0) {
        for (int i = 0; i < nd; i++) ace_device_release(devs[i]);
        return;
    }
    ace_device_props_t pa, pb;
    ace_device_props(devs[a], &pa);
    ace_device_props(devs[b], &pb);
    const size_t bytes = 16u * 1024u * 1024u;
    ace_buffer_t src = NULL, dst = NULL;
    if (ace_buffer_alloc(devs[a], bytes, &src) == ACE_OK &&
        ace_buffer_alloc(devs[b], bytes, &dst) == ACE_OK) {
        mem_ctx_t mc = { devs[a], dst, src, NULL, bytes };
        double gbps = measure_bw(bytes, op_d2d, &mc);
        printf("\n[cross-device] %s -> %s  ace_buffer_copy %zuMB : %.2f GB/s (host staged)\n",
               dev_type_name(pa.type), dev_type_name(pb.type), bytes / (1024 * 1024), gbps);
    }
    if (src) ace_buffer_free(src);
    if (dst) ace_buffer_free(dst);
    for (int i = 0; i < nd; i++) ace_device_release(devs[i]);
}

/* ============================================================================
 * 对比矩阵
 * ============================================================================ */

static void print_matrix(const dev_result_t* rs, int n) {
    printf("\n==================================== 对比矩阵 ====================================\n");
    printf("%-16s", "metric");
    for (int i = 0; i < n; i++) printf(" %14s", rs[i].type_name);
    printf("\n");
    struct { const char* name; const char* unit; double dev_result_t::*field; } rows[] = {
        { "launch_sync",  "us",   &dev_result_t::launch_sync_us },
        { "launch_async", "us",   &dev_result_t::launch_async_us },
        { "event_rt",     "us",   &dev_result_t::event_us },
        { "h2d",          "GB/s", &dev_result_t::h2d_gbps },
        { "d2h",          "GB/s", &dev_result_t::d2h_gbps },
        { "d2d",          "GB/s", &dev_result_t::d2d_gbps },
        { "memset",       "GB/s", &dev_result_t::memset_gbps },
        { "vec_add",      "GB/s", &dev_result_t::vec_add_gbps },
        { "fma_peak_est", "GF/s", &dev_result_t::fma_gflops },
        { "gemm_fp32",    "GF/s", &dev_result_t::gemm_gflops },
        { "compile_cold", "ms",   &dev_result_t::compile_ms },
        { "gateway_hot",  "us",   &dev_result_t::gateway_us },
        { "direct_async", "us",   &dev_result_t::direct_async_us },
    };
    for (size_t r = 0; r < sizeof(rows) / sizeof(rows[0]); r++) {
        printf("%-16s", rows[r].name);
        for (int i = 0; i < n; i++) {
            double v = rs[i].*(rows[r].field);
            if (v < 0.0) printf(" %14s", "N/A");
            else printf(" %14.2f", v);
        }
        printf("   %s\n", rows[r].unit);
    }
    printf("=================================================================================\n");
}

int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : NULL;
    int count = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &count) != ACE_OK) {
        printf("device discovery failed\n");
        return 1;
    }
    dev_result_t results[8];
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
    bench_cross_device();
    return 0;
}
