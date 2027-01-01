/**
 * @file bench_autotune.c
 * @brief OPT-O12 自动调优 A/B 基准：热核增益与冷核路径开销
 *
 * 用法：bench_autotune [all|cpu|cuda|opencl|vulkan|hip]（默认 all 遍历可用设备）
 * 输出 CSV 行：backend,workload,metric,value,base_info,tuned_info
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ace.h"
#include "ace_runtime.h"
#include "engine_internal.h"
#include "engine_autotune.h"

ACE_KERNEL(at_bench_scale,
    void at_bench_scale(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(in[i]) * k_to_float(alpha));
    }
)

ACE_KERNEL(at_bench_reduce,
    void at_bench_reduce(int n, const ACE_T* in, ACE_T* out) {
        /* work[512] 同时是块候选的安全上界（调优器读取 ACE_SHARED 字面量容量） */
        ACE_SHARED(float, work, 512);
        int tid = LID;
        /* 多输出桶块级归约：多轮 BARRIER 使块尺寸对屏障与并行效率的影响真实可见 */
        for (int ob = BID; ob < 64; ob += NBLOCKS) {
            float s = 0.0f;
            for (int k = ob + tid * 64; k < n; k += BSIZE * 64) {
                s += k_to_float(in[k]) * 1.0001f;
            }
            work[tid] = s;
            BARRIER();
            for (int stride = BSIZE >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) work[tid] += work[tid + stride];
                BARRIER();
            }
            if (tid == 0) out[ob] = k_from_float(work[0]);
            BARRIER();
        }
    }
)

static double now_us(void) {
#ifdef _WIN32
    return 0.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

static void env_set(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static size_t g_obs_block = 0;
static size_t g_obs_grid = 0;
static void bench_probe(const ace_kernel_profile_record_t* r, void* ud) {
    (void)ud;
    g_obs_block = r->block[0];
    g_obs_grid = r->grid[0];
}

/* 网格步进内核（引用 NBLOCKS）：验证 O12 在块尺寸之外还探索持久化网格规模 */
ACE_KERNEL(at_bench_grid_scale,
    void at_bench_grid_scale(int n, const ACE_T* in, ACE_T* out) {
        int stride = NBLOCKS * BSIZE;
        for (int i = GID; i < n; i += stride) {
            float v = k_to_float(in[i]);
            for (int r = 0; r < 8; ++r) v = v * 1.0001f + 0.0001f;
            out[i] = k_from_float(v);
        }
    }
)

/* OPT-C12：设备无关向量访存工作负载，与标量基线逐位一致；
 * 源码不引用任何后端或设备属性，向量宽度由框架自动搜索（1/2/4）。 */
ACE_KERNEL(at_bench_vec_scale,
    void at_bench_vec_scale(int n, float alpha, const float* in, float* out) {
        int base = GID * ACE_VEC_WIDTH;
        ACE_VEC_LOAD(in, base, n, v);
        for (int l = 0; l < ACE_VEC_WIDTH; ++l) v[l] = v[l] * alpha + 0.0001f;
        ACE_VEC_STORE(out, base, n, v);
    }
)

static double time_fixed(ace_device_t dev, ace_kernel_t k, size_t block, size_t n,
                         void** args, size_t* sizes, int nargs, int iters) {
    ace_launch_config_t cfg = ace_launch_1d(n, block);
    double best = 1e30;
    for (int b = 0; b < 5; b++) {
        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, nargs);
        }
        ace_device_sync(dev);
        double dt = (now_us() - t0) / (double)iters;
        if (dt < best) best = dt;
    }
    return best;
}

static double time_fixed_grid(ace_device_t dev, ace_kernel_t k, size_t block, size_t grid,
                              size_t n, void** args, size_t* sizes, int nargs, int iters) {
    ace_launch_config_t cfg = ace_launch_1d(n, block);
    if (grid > 0) cfg.grid[0] = grid;
    double best = 1e30;
    for (int b = 0; b < 5; b++) {
        double t0 = now_us();
        for (int i = 0; i < iters; i++) {
            ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &cfg, args, sizes, nargs);
        }
        ace_device_sync(dev);
        double dt = (now_us() - t0) / (double)iters;
        if (dt < best) best = dt;
    }
    return best;
}

static int bench_hot(ace_device_t dev, ace_kernel_t k, const char* label, size_t n, int is_red,
                     double* best_speedup) {
    size_t bytes = n * sizeof(float);
    ace_buffer_t in = NULL, out = NULL;
    if (ace_buffer_alloc(dev, bytes, &in) != ACE_OK ||
        ace_buffer_alloc(dev, bytes, &out) != ACE_OK) {
        if (in) ace_buffer_free(in);
        if (out) ace_buffer_free(out);
        return 0;
    }
    float* host = (float*)calloc(n, sizeof(float));
    if (host) {
        for (size_t i = 0; i < n; i++) host[i] = 0.25f;
        ace_buffer_write(in, host, bytes);
        free(host);
    }
    int bn = (int)n;
    float alpha = 1.25f;
    void* el_args[] = { &bn, &alpha, in, out };
    size_t el_sizes[] = { sizeof(int), sizeof(float), ACE_ARG_BUFFER, ACE_ARG_BUFFER };
    void* rd_args[] = { &bn, in, out };
    size_t rd_sizes[] = { sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER };
    void** args = is_red ? rd_args : el_args;
    size_t* sizes = is_red ? rd_sizes : el_sizes;
    int nargs = is_red ? 3 : 4;

    size_t base_block = ace_device_auto_launch_1d(dev, k, n).block[0];
    ace_launch_config_t auto_cfg = ace_launch_1d(n, 0); /* block=0 -> O12 自动几何 */
    for (int i = 0; i < 10; i++) {
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, nargs);
    }
    g_obs_block = base_block;
    ace_kernel_profile_set(bench_probe, ACE_PROFILE_HOST, NULL);
    ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, nargs);
    ace_kernel_profile_set(NULL, 0, NULL);
    size_t tuned_block = g_obs_block;

    double bu = time_fixed(dev, k, base_block, n, args, sizes, nargs, 80);
    /* 测调优后自动入口稳态（含 resolve 缓存命中成本），与显式启发式入口直接对比 */
    double best_tu = 1e30;
    for (int b = 0; b < 5; b++) {
        double t0 = now_us();
        for (int i = 0; i < 80; i++) {
            ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, nargs);
        }
        ace_device_sync(dev);
        double dt = (now_us() - t0) / 80.0;
        if (dt < best_tu) best_tu = dt;
    }
    double tu = best_tu;
    double speedup = tu > 0.0 ? bu / tu : 1.0;
    printf("%s,hot,speedup,%.3f,block=%zu/%.2fus,block=%zu/%.2fus\n",
           label, speedup, base_block, bu, tuned_block, tu);
    if (speedup > *best_speedup) *best_speedup = speedup;

    ace_buffer_free(in);
    ace_buffer_free(out);
    return 1;
}

static int bench_grid(ace_device_t dev, size_t n, double* best_speedup) {
    ace_kernel_t k = _ace_get_at_bench_grid_scale();
    size_t bytes = n * sizeof(float);
    ace_buffer_t in = NULL, out = NULL;
    if (ace_buffer_alloc(dev, bytes, &in) != ACE_OK ||
        ace_buffer_alloc(dev, bytes, &out) != ACE_OK) {
        if (in) ace_buffer_free(in);
        if (out) ace_buffer_free(out);
        return 0;
    }
    float* host = (float*)calloc(n, sizeof(float));
    if (host) {
        for (size_t i = 0; i < n; i++) host[i] = 0.25f;
        ace_buffer_write(in, host, bytes);
        free(host);
    }
    int bn = (int)n;
    void* args[] = { &bn, in, out };
    size_t sizes[] = { sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER };

    size_t base_block = ace_device_auto_launch_1d(dev, k, n).block[0];
    size_t base_grid = (n + base_block - 1) / base_block;
    ace_launch_config_t auto_cfg = ace_launch_1d(n, 0);
    for (int i = 0; i < 10; i++)
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, 3);

    g_obs_block = base_block;
    g_obs_grid = base_grid;
    ace_kernel_profile_set(bench_probe, ACE_PROFILE_HOST, NULL);
    ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, 3);
    ace_kernel_profile_set(NULL, 0, NULL);
    size_t tuned_block = g_obs_block;
    size_t tuned_grid = g_obs_grid;

    double bu = time_fixed_grid(dev, k, base_block, base_grid, n, args, sizes, 3, 40);
    double tu = time_fixed_grid(dev, k, tuned_block, tuned_grid, n, args, sizes, 3, 40);
    double speedup = tu > 0.0 ? bu / tu : 1.0;
    printf("%s,grid,speedup,%.3f,block=%zu grid=%zu/%.2fus,block=%zu grid=%zu/%.2fus\n",
           "grid_stride", speedup, base_block, base_grid, bu, tuned_block, tuned_grid, tu);
    if (speedup > *best_speedup) *best_speedup = speedup;

    ace_buffer_free(in);
    ace_buffer_free(out);
    return 1;
}

/* OPT-C12：向量宽度维度 A/B（标量基线 vs 自动调优），同一内核与同一几何，
 * 只改变框架选定的 ACE_VEC_WIDTH 编译特化，逐位一致门禁保证语义不变。 */
static int bench_vec(ace_device_t dev, size_t n, double* best_speedup) {
    ace_kernel_t k = _ace_get_at_bench_vec_scale();
    size_t bytes = n * sizeof(float);
    ace_buffer_t in = NULL, out = NULL;
    if (ace_buffer_alloc(dev, bytes, &in) != ACE_OK ||
        ace_buffer_alloc(dev, bytes, &out) != ACE_OK) {
        if (in) ace_buffer_free(in);
        if (out) ace_buffer_free(out);
        return 0;
    }
    float* host = (float*)calloc(n, sizeof(float));
    if (host) {
        for (size_t i = 0; i < n; i++) host[i] = 0.25f;
        ace_buffer_write(in, host, bytes);
        free(host);
    }
    int bn = (int)n;
    float alpha = 1.25f;
    void* args[] = { &bn, &alpha, in, out };
    size_t sizes[] = { sizeof(int), sizeof(float), ACE_ARG_BUFFER, ACE_ARG_BUFFER };
    size_t base_block = ace_device_auto_launch_1d(dev, k, n).block[0];

    /* 预热标量 JIT 产物；显式默认配置禁止 O12 介入，作为纯标量基线 */
    ace_compile_config_t scalar_cfg = ace_compile_default();
    ace_launch_config_t scalar_lc = ace_launch_1d(n, base_block);
    ace_kernel_set_config(k, &scalar_cfg);
    for (int i = 0; i < 3; i++)
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &scalar_lc, args, sizes, 4);
    double bu = time_fixed(dev, k, base_block, n, args, sizes, 4, 40);

    /* 恢复未设置显式配置，触发 O12 向量宽度（及块）自动搜索 */
    ace_kernel_set_config(k, NULL);
    ace_launch_config_t auto_cfg = ace_launch_1d(n, 0);
    for (int i = 0; i < 12; i++)
        ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, 4);
    double best_tu = 1e30;
    for (int b = 0; b < 5; b++) {
        double t0 = now_us();
        for (int i = 0; i < 40; i++)
            ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &auto_cfg, args, sizes, 4);
        ace_device_sync(dev);
        double dt = (now_us() - t0) / 40.0;
        if (dt < best_tu) best_tu = dt;
    }
    double speedup = best_tu > 0.0 ? bu / best_tu : 1.0;
    printf("vec_scale,vector,speedup,%.3f,scalar=%.2fus,tuned=%.2fus\n",
           speedup, bu, best_tu);
    if (speedup > *best_speedup) *best_speedup = speedup;
    ace_buffer_free(in);
    ace_buffer_free(out);
    return 1;
}

/* 4 个真实元素内核（支持全部 dtype），各配 13 个桶 × 8 种主 dtype = 416 个独立 O12 键。
 * 用主 dtype 区分缓存键走的是完全常规的用户调用路径，不触碰 dtype2 特殊分支。 */
#define AT_DEF_COLD_KERNEL(name, expr) \
    ACE_KERNEL(name, \
        void name(int n, const ACE_T* in, ACE_T* out) { \
            int i = GID; \
            if (i < n) out[i] = k_from_float(expr); \
        } \
    )
AT_DEF_COLD_KERNEL(at_cold_0, k_to_float(in[i]) * 1.0f + 1.0f)
AT_DEF_COLD_KERNEL(at_cold_1, k_to_float(in[i]) * 1.0f + 2.0f)
AT_DEF_COLD_KERNEL(at_cold_2, k_to_float(in[i]) * 1.0f + 3.0f)
AT_DEF_COLD_KERNEL(at_cold_3, k_to_float(in[i]) * 1.0f + 4.0f)
#undef AT_DEF_COLD_KERNEL

static ace_kernel_t cold_kernel_at(int idx) {
    ace_kernel_t ks[4] = { _ace_get_at_cold_0(), _ace_get_at_cold_1(),
                           _ace_get_at_cold_2(), _ace_get_at_cold_3() };
    return ks[idx & 3];
}

static void bench_cold(ace_device_t dev) {
    const int dtypes[8] = {
        ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT16, ACE_DTYPE_BFLOAT16, ACE_DTYPE_INT32,
        ACE_DTYPE_INT16, ACE_DTYPE_INT8, ACE_DTYPE_UINT8, ACE_DTYPE_BOOL
    };
    const int nkeys = 4 * 8 * 13; /* 416 */
    size_t* key_n = (size_t*)malloc(sizeof(size_t) * (size_t)nkeys);
    int* key_dt = (int*)malloc(sizeof(int) * (size_t)nkeys);
    int* key_k = (int*)malloc(sizeof(int) * (size_t)nkeys);
    if (!key_n || !key_dt || !key_k) { free(key_n); free(key_dt); free(key_k); return; }
    int m = 0;
    for (int ki = 0; ki < 4; ki++)
        for (int di = 0; di < 8; di++)
            for (int b = 4; b <= 16; b++) {
                key_k[m] = ki; key_dt[m] = dtypes[di]; key_n[m] = (size_t)1 << b; m++;
            }

    /* 1) 纯冷 resolve 单次开销：3 轮 × 416 个键（每键累计 ≤3 次 < HOT=4） */
    ace_launch_config_t hcfg = { { 16, 1, 1 }, { 256, 1, 1 }, 0, ACE_DTYPE_AUTO };
    /* 纯 resolve 测试使用独立 dtype2 标记空间（1000+d2），与下方端到端启动的
     * (dtype2=dtype) 键完全不重叠，两组各自累计 ≤3 次，绝不触发热点调优。 */
    double t0 = now_us();
    for (int r = 0; r < 3; r++) {
        for (int j = 0; j < nkeys; j++) {
            ace_launch_config_t out_cfg = ace_autotune_resolve(
                dev, cold_kernel_at(key_k[j]), (ace_dtype_t)key_dt[j], (ace_dtype_t)(1000 + key_dt[j]),
                key_n[j], &hcfg, NULL, NULL, 0, NULL);
            (void)out_cfg;
        }
    }
    double resolve_ns = (now_us() - t0) * 1e3 / (double)(3 * nkeys);

    /* 2) 端到端冷启动：预热同 dtype 的 JIT 后，每个键恰好一次自动几何启动 vs 显式块启动 */
    const int cn = 65536;
    size_t bytes = (size_t)cn * sizeof(float);
    ace_buffer_t in = NULL, out = NULL;
    if (ace_buffer_alloc(dev, bytes, &in) == ACE_OK &&
        ace_buffer_alloc(dev, bytes, &out) == ACE_OK) {
        float* hz = (float*)calloc((size_t)cn, sizeof(float));
        ace_buffer_write(in, hz, bytes);
        free(hz);
        /* 预热所有 32 个 (kernel × dtype) 组合（O12 键按桶分开，此处只预热其中一个桶，
         * 其余桶的 JIT 产物同 dtype 已入后端缓存；O12 键计数仍各自为 0） */
        for (int ki = 0; ki < 4; ki++) {
            for (int di = 0; di < 8; di++) {
                int kn = 16;
                void* a2[] = { &kn, in, out };
                size_t sz[] = { sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER };
                ace_launch_config_t ec = ace_launch_1d(16, hcfg.block[0]);
                ace_kernel_launch(dev, cold_kernel_at(ki), (ace_dtype_t)dtypes[di],
                                  &ec, a2, sz, 3);
            }
        }
        double auto_sum = 0.0, expl_sum = 0.0;
        for (int j = 0; j < nkeys; j++) {
            int kn = (int)key_n[j];
            void* a2[] = { &kn, in, out };
            size_t sz[] = { sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER };
            ace_kernel_t k = cold_kernel_at(key_k[j]);
            ace_dtype_t dt = (ace_dtype_t)key_dt[j];

            ace_launch_config_t ec = ace_launch_1d((size_t)kn, hcfg.block[0]);
            double ea = now_us();
            ace_kernel_launch(dev, k, dt, &ec, a2, sz, 3);
            expl_sum += now_us() - ea;

            ace_launch_config_t ac = ace_launch_1d((size_t)kn, 0);
            double ca = now_us();
            ace_kernel_launch(dev, k, dt, &ac, a2, sz, 3);
            auto_sum += now_us() - ca;
        }
        double expl_avg = expl_sum / nkeys;
        double cold_avg = auto_sum / nkeys;
        double overhead_pct = expl_avg > 0.0 ? (cold_avg - expl_avg) / expl_avg * 100.0 : 0.0;
        printf("cold,launch,cold_overhead_pct,%.3f,expl=%.2fus,cold=%.2fus\n",
               overhead_pct, expl_avg, cold_avg);
        ace_buffer_free(in);
        ace_buffer_free(out);
    }
    printf("cold,resolve,cold_resolve_ns,%.1f,threshold=4,calls_per_key<=3\n", resolve_ns);
    free(key_n); free(key_dt); free(key_k);
}

int main(int argc, char** argv) {
    env_set("ACE_AUTOTUNE", "1");
    env_set("ACE_AUTOTUNE_HOT", "4");
    env_set("ACE_AUTOTUNE_PERSIST", "0");

    const char* filter = argc > 1 ? argv[1] : "all";
    ace_device_type_t types[] = {
        ACE_DEVICE_CPU, ACE_DEVICE_CUDA, ACE_DEVICE_OPENCL, ACE_DEVICE_VULKAN, ACE_DEVICE_HIP
    };
    const char* names[] = { "cpu", "cuda", "opencl", "vulkan", "hip" };

    int devices = 0;
    for (int t = 0; t < 5; t++) {
        if (strcmp(filter, "all") != 0 && strcmp(filter, names[t]) != 0) continue;
        int count = 0;
        if (ace_device_count(types[t], &count) != ACE_OK || count <= 0) continue;
        for (int idx = 0; idx < count; idx++) {
            ace_device_t dev = NULL;
            if (ace_device_get(types[t], idx, &dev) != ACE_OK || !dev) continue;
            devices++;
            double best_speedup = 1.0;
            bench_hot(dev, _ace_get_at_bench_reduce(), "reduction_4k", 4096, 1, &best_speedup);
            bench_hot(dev, _ace_get_at_bench_reduce(), "reduction_16k", 16384, 1, &best_speedup);
            bench_hot(dev, _ace_get_at_bench_scale(), "scale_4k", 4096, 0, &best_speedup);
            bench_grid(dev, (size_t)1 << 17, &best_speedup);
            bench_vec(dev, (size_t)1 << 20, &best_speedup);
            bench_cold(dev);
            printf("# device=%s:%d best_hot_speedup=%.3f\n", names[t], idx, best_speedup);
            ace_device_release(dev);
        }
    }
    return devices > 0 ? 0 : 2;
}
