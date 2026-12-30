/**
 * @file test_cpu_isa_tiers.c
 * @brief OPT-B17: CPU 内核 ISA 多版本（基线 vs AVX2+FMA 特化）逐位等价门禁
 *
 * 机制（复用 OPT-A06 的 restart-per-arm A/B 设施）：
 *  - 同一可执行文件父进程分别以 ACE_FORCE_CPU_ISA=base（强制基线版本）、
 *    ACE_FORCE_CPU_ISA=all（允许 AVX2+FMA 特化版本）与默认环境重启子进程；
 *  - 子进程在 CPU 上运行一组覆盖全部 CPU 执行路径的内核：
 *      1. 1D 区间路径元素级加法（可自动向量化）；
 *      2. 1D 区间路径 k_fma 链（基线走运行期 FMA3 分派，AVX2 版本走硬件 vfmadd）；
 *      3. ACE_KERNEL_MIXED 混合 dtype 内核（dtype2 分派路径）；
 *      4. ACE_SHARED + BARRIER 块级归约内核（逐元素线程入口路径）；
 *      5. ACE_DEVICE_LIB helper 内核（设备库展开路径）；
 *      6. double 内核（非 float 模板实例）。
 *    对全部输出计算 FNV-1a 64 位摘要并输出中位耗时；
 *  - 父进程门禁要求各臂摘要逐位一致（ISA 特化只改变指令序列，不改变数值结果），
 *    耗时比值仅作信息输出（可为负结果，不作为失败条件）。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "ace.h"
#include "lib/ace_bench.h"
#include "lib/ace_ab.h"

#define TIER_N       16384
#define TIER_TRIALS  3
#define TIER_WARMUP  1
#define TIER_ROUNDS  2
/* 块级路径的 team 大小：不超过本机逻辑核数，避免超订阅时 MinGW libgomp 退出回收偶发挂起 */
#define TIER_BLOCK   8

/* 1. 元素级加法（1D 区间快速路径，编译器可自动向量化） */
ACE_KERNEL(tier_vec_add,
    void tier_vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
)

/* 2. k_fma 依赖链：基线版本经运行期 FMA3 分派，AVX2 特化版本直接生成 vfmadd */
ACE_KERNEL(tier_fma_chain,
    void tier_fma_chain(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) {
            float v = k_to_float(c[i]);
            float x = k_to_float(a[i]);
            float y = k_to_float(b[i]);
            for (int t = 0; t < 8; ++t) v = k_fma(v, x, y);
            c[i] = k_from_float(v);
        }
    }
)

/* 3. 混合 dtype 内核（dtype2 分派路径）：ACE_T(float) × ACE_T2(int32) -> ACE_T2(int32) */
ACE_KERNEL_MIXED(tier_mixed_mul,
    void tier_mixed_mul(ACE_T* a, ACE_T2* b, ACE_T2* o, int n) {
        int i = GID;
        if (i < n) o[i] = k_from_float2(k_to_float(a[i]) * k_to_float2(b[i]) + 0.25f);
    }
)

/* 4. 块级共享内存归约（阻塞内核，走逐元素线程入口路径） */
ACE_KERNEL(tier_block_sum,
    void tier_block_sum(int n, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, s, TIER_BLOCK);
        int lid = LID;
        s[lid] = (GID < n) ? in[GID] : ACE_T(0);
        BARRIER();
        for (int stride = BSIZE / 2; stride > 0; stride >>= 1) {
            if (lid < stride) s[lid] = s[lid] + s[lid + stride];
            BARRIER();
        }
        if (lid == 0) out[BID] = s[0];
    }
)

/* 5. 设备库 helper 内核 */
ACE_DEVICE_LIB(tier_devlib,
    float tier_devlib_affine(float x, float y, float z) { return x * y + z; }
)
ACE_KERNEL(tier_devlib_kernel,
    void tier_devlib_kernel(int n, ACE_T* a, ACE_T* b, ACE_T* c, ACE_T* o) {
        int i = GID;
        if (i < n) {
            o[i] = k_from_float(tier_devlib_affine(k_to_float(a[i]), k_to_float(b[i]),
                                                   k_to_float(c[i])));
        }
    }
)

static int run_child(const char* arm_name) {
    ace_device_t dev = NULL;
    setvbuf(stdout, NULL, _IONBF, 0);
    ace_buffer_t ba = NULL, bb = NULL, bc = NULL, bo = NULL, bi = NULL;
    ace_buffer_t bdi = NULL, bdo = NULL;
    float *ha = NULL, *hb = NULL, *hc = NULL, *out = NULL;
    int* hi = NULL;
    double* hdi = NULL;
    double* hdo = NULL;
    int n = TIER_N;
    int nblocks = 32;
    size_t sizes4[4] = {sizeof(int), 0, 0, 0};
    size_t sizes_mlast[4] = {0, 0, 0, sizeof(int)};
    size_t sizes5[5] = {sizeof(int), 0, 0, 0, 0};
    double samples[TIER_TRIALS];
    uint64_t digest;
    int i, t;
    int failures = 0;

    if (ace_device_get(ACE_DEVICE_CPU, 0, &dev) != ACE_OK || !dev) {
        printf("tier_child %s: no CPU device\n", arm_name);
        return 2;
    }
    ha = (float*)malloc(sizeof(float) * (size_t)n);
    hb = (float*)malloc(sizeof(float) * (size_t)n);
    hc = (float*)malloc(sizeof(float) * (size_t)n);
    out = (float*)malloc(sizeof(float) * (size_t)n);
    hdi = (double*)malloc(sizeof(double) * (size_t)n);
    hdo = (double*)malloc(sizeof(double) * (size_t)n);
    hi = (int*)malloc(sizeof(int) * (size_t)n);
    if (!ha || !hb || !hc || !out || !hdi || !hdo || !hi) return 2;
    for (i = 0; i < n; i++) {
        ha[i] = (float)((i % 97) * 0.125f - 3.0f);
        hb[i] = (float)((i % 53) * 0.25f + 1.0f);
        hc[i] = (float)((i % 29) * 0.5f - 2.0f);
        hdi[i] = (double)(i % 131) * 0.0625 - 1.5;
        hi[i] = i * 37 - 11;
    }

    if (ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &ba) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &bb) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &bc) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &bo) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(int) * (size_t)n, &bi) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(double) * (size_t)n, &bdi) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(double) * (size_t)n, &bdo) != ACE_OK ||
        ace_buffer_write(ba, ha, sizeof(float) * (size_t)n) != ACE_OK ||
        ace_buffer_write(bb, hb, sizeof(float) * (size_t)n) != ACE_OK ||
        ace_buffer_write(bc, hc, sizeof(float) * (size_t)n) != ACE_OK ||
        ace_buffer_write(bi, hi, sizeof(int) * (size_t)n) != ACE_OK ||
        ace_buffer_write(bdi, hdi, sizeof(double) * (size_t)n) != ACE_OK) {
        printf("tier_child %s: buffer setup failed\n", arm_name);
        return 2;
    }

    printf("tier_child %s: use_avx2_tier=%d\n", arm_name, (int)ace::cpu::use_avx2_tier());

    digest = 14695981039346656037ULL;
    for (t = -TIER_WARMUP; t < TIER_TRIALS; t++) {
        double t0 = ace_bench_ms();
        for (i = 0; i < TIER_ROUNDS && failures == 0; i++) {
            void* a4[4];
            /* 1. 元素级加法 */
            a4[0] = &n; a4[1] = ba; a4[2] = bb; a4[3] = bc;
            if (ace_kernel_invoke(dev, _ace_get_tier_vec_add(), ACE_DTYPE_FLOAT32,
                                  (size_t)n, a4, sizes4, 4) != ACE_OK) failures++;
            /* 2. k_fma 链（输入 c 用 bc 的初值？改用 bo 作为输出，a/b 为输入） */
            a4[0] = &n; a4[1] = ba; a4[2] = bb; a4[3] = bo;
            if (ace_kernel_invoke(dev, _ace_get_tier_fma_chain(), ACE_DTYPE_FLOAT32,
                                  (size_t)n, a4, sizes4, 4) != ACE_OK) failures++;
            /* 3. 混合 dtype：float(ba) × int32(bi) -> int32(bo) */
            {
                ace_launch_config_t cfg = ace_launch_1d((size_t)n, 128);
                cfg.dtype2 = ACE_DTYPE_INT32;
                a4[0] = ba; a4[1] = bi; a4[2] = bo; a4[3] = &n;
                if (ace_kernel_launch(dev, _ace_get_tier_mixed_mul(), ACE_DTYPE_FLOAT32,
                                      &cfg, a4, sizes_mlast, 4) != ACE_OK) failures++;
            }
            /* 4. 块级共享内存归约：in=ba, out=bo */
            {
                ace_launch_config_t cfg = ace_launch_1d((size_t)(nblocks * TIER_BLOCK), TIER_BLOCK);
                void* a3[3];
                a3[0] = &n; a3[1] = ba; a3[2] = bo;
                if (ace_kernel_launch(dev, _ace_get_tier_block_sum(), ACE_DTYPE_FLOAT32,
                                      &cfg, a3, sizes4, 3) != ACE_OK) failures++;
            }
            /* 5. 设备库 helper：a=ba,b=bb,c=bc -> o=bo */
            {
                void* a5[5];
                a5[0] = &n; a5[1] = ba; a5[2] = bb; a5[3] = bc; a5[4] = bo;
                if (ace_kernel_invoke(dev, _ace_get_tier_devlib_kernel(), ACE_DTYPE_FLOAT32,
                                      (size_t)n, a5, sizes5, 5) != ACE_OK) failures++;
            }
            /* 6. double 内核：bdi + bdi -> bdo */
            a4[0] = &n; a4[1] = bdi; a4[2] = bdi; a4[3] = bdo;
            if (ace_kernel_invoke(dev, _ace_get_tier_vec_add(), ACE_DTYPE_FLOAT64,
                                  (size_t)n, a4, sizes4, 4) != ACE_OK) failures++;
        }
        if (t >= 0) samples[t] = ace_bench_ms() - t0;
    }

    /* 输出摘要：逐内核执行一次并读取结果 */
    if (failures == 0) {
        void* a4[4];
        void* a5[5];
        a4[0] = &n; a4[1] = ba; a4[2] = bb; a4[3] = bo;
        ace_kernel_invoke(dev, _ace_get_tier_vec_add(), ACE_DTYPE_FLOAT32,
                          (size_t)n, a4, sizes4, 4);
        ace_buffer_read(bo, out, sizeof(float) * (size_t)n);
        digest = ace_ab_digest_bytes(digest, out, sizeof(float) * (size_t)n);

        ace_kernel_invoke(dev, _ace_get_tier_fma_chain(), ACE_DTYPE_FLOAT32,
                          (size_t)n, a4, sizes4, 4);
        ace_buffer_read(bo, out, sizeof(float) * (size_t)n);
        digest = ace_ab_digest_bytes(digest, out, sizeof(float) * (size_t)n);

        {
            ace_launch_config_t cfg = ace_launch_1d((size_t)n, 128);
            cfg.dtype2 = ACE_DTYPE_INT32;
            a4[0] = ba; a4[1] = bi; a4[2] = bo; a4[3] = &n;
            ace_kernel_launch(dev, _ace_get_tier_mixed_mul(), ACE_DTYPE_FLOAT32,
                              &cfg, a4, sizes_mlast, 4);
            ace_buffer_read(bo, out, sizeof(float) * (size_t)n);
            digest = ace_ab_digest_bytes(digest, out, sizeof(float) * (size_t)n);
        }
        {
            ace_launch_config_t cfg = ace_launch_1d((size_t)(nblocks * TIER_BLOCK), TIER_BLOCK);
            void* a3[3];
            a3[0] = &n; a3[1] = ba; a3[2] = bo;
            ace_kernel_launch(dev, _ace_get_tier_block_sum(), ACE_DTYPE_FLOAT32,
                              &cfg, a3, sizes4, 3);
            ace_buffer_read(bo, out, sizeof(float) * (size_t)nblocks);
            digest = ace_ab_digest_bytes(digest, out, sizeof(float) * (size_t)nblocks);
        }
        a5[0] = &n; a5[1] = ba; a5[2] = bb; a5[3] = bc; a5[4] = bo;
        ace_kernel_invoke(dev, _ace_get_tier_devlib_kernel(), ACE_DTYPE_FLOAT32,
                          (size_t)n, a5, sizes5, 5);
        ace_buffer_read(bo, out, sizeof(float) * (size_t)n);
        digest = ace_ab_digest_bytes(digest, out, sizeof(float) * (size_t)n);

        a4[0] = &n; a4[1] = bdi; a4[2] = bdi; a4[3] = bdo;
        ace_kernel_invoke(dev, _ace_get_tier_vec_add(), ACE_DTYPE_FLOAT64,
                          (size_t)n, a4, sizes4, 4);
        ace_buffer_read(bdo, hdo, sizeof(double) * (size_t)n);
        digest = ace_ab_digest_bytes(digest, hdo, sizeof(double) * (size_t)n);
    }

    {
        ace_ab_result_t result;
        result.median_ms = ace_ab_median(samples, failures ? 1 : TIER_TRIALS);
        result.digest = digest;
        result.trials = TIER_TRIALS;
        result.ok = (failures == 0);
        if (!result.ok) {
            printf("tier_child %s: %d kernel launch failures\n", arm_name, failures);
            return 2;
        }
        ace_ab_print_result(arm_name, &result);
    }

    ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
    ace_buffer_free(bo); ace_buffer_free(bi); ace_buffer_free(bdi); ace_buffer_free(bdo);
    free(ha); free(hb); free(hc); free(out); free(hi); free(hdi); free(hdo);
    ace_device_release(dev);
    return 0;
}

int main(int argc, char** argv) {
    char exe[1200];
    ace_ab_arm_t arms[3];
    ace_ab_result_t res[3];
    char err[512];
    int i, all_ok = 1;

    if (argc >= 3 && strcmp(argv[1], "--ace-ab-child") == 0)
        return run_child(argv[2]);

    setvbuf(stdout, NULL, _IONBF, 0);
    ace_ab_self_path(argv[0], exe, sizeof(exe));
    memset(arms, 0, sizeof(arms));
    strcpy(arms[0].name, "base");
    arms[0].env[0] = "ACE_FORCE_CPU_ISA=base";
    strcpy(arms[1].name, "avx2");
    arms[1].env[0] = "ACE_FORCE_CPU_ISA=all";
    strcpy(arms[2].name, "default");
    arms[2].env[0] = NULL;

    printf("=== CPU ISA tiers: base vs avx2+fma vs default (restart-per-arm, median of %d) ===\n",
           TIER_TRIALS);
    for (i = 0; i < 3; i++) {
        if (!ace_ab_run_arm(exe, &arms[i], &res[i], err, sizeof(err))) {
            printf("  [ARM FAIL] %s\n", err);
            all_ok = 0;
        } else {
            printf("  %-8s median=%8.4f ms  digest=%016llx\n", arms[i].name,
                   res[i].median_ms, (unsigned long long)res[i].digest);
        }
    }
    if (!all_ok) {
        printf("CPU_ISA_Tiers_Test: FAIL (arm failed)\n");
        return 1;
    }
    if (!ace_ab_gate(arms, res, 3)) {
        printf("CPU_ISA_Tiers_Test: FAIL (bit-equivalence gate)\n");
        return 1;
    }
    {
        double ratio = res[1].median_ms > 1e-9 ? res[0].median_ms / res[1].median_ms : 0.0;
        printf("  base/avx2 speedup=%.3fx (informational)\n", ratio);
    }
    printf("CPU_ISA_Tiers_Test: PASS (base/avx2/default bit-identical)\n");
    return 0;
}
