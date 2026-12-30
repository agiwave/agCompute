/**
 * @file test_ab_harness.c
 * @brief OPT-A06: reproducible A/B harness + numerical-equivalence gate (CTest).
 *
 * The harness lives in tests/lib/ace_ab.h (test-only, no public API change):
 *   - restart-per-arm: each arm is a fresh child process, so one-shot internal env
 *     switches and JIT/back-end caches never leak between arms;
 *   - median of N measured trials after warm-up;
 *   - output-equality gate: bit-exact digest of kernel output + CPU dot4 accumulator.
 *
 * Two real A/B pairs on the same device-agnostic kernel source:
 *   1. ACE_BUFFER_POOL=0 vs 1 (core-internal device buffer reuse pool)
 *   2. ACE_FORCE_CPU_ISA=base vs all (CPU ISA-tiered dot4 dispatch)
 * Both pairs must pass the output-equality gate; performance direction is reported
 * (including negative results) instead of being used to fail the correctness test.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cmath>
#include "ace.h"
#include "lib/ace_bench.h"
#include "lib/ace_ab.h"

#define AB_N_FLOATS      16384
#define AB_CHURN_BYTES   (256u * 1024u)
#define AB_CHURN_ROUNDS  16
#define AB_DOT4_ROUNDS   65536
#define AB_WARMUP        2
#define AB_TRIALS        5

ACE_KERNEL(ab_vec_add,
    void ab_vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

static int unit_checks(void) {
    double s[5] = {9.0, 1.0, 7.0, 3.0, 5.0};
    double e[4] = {9.0, 1.0, 7.0, 3.0};
    uint64_t d1, d2;
    char buf[1024];
    ace_ab_arm_t arms[2];
    ace_ab_result_t res[2];
    const char zero[8] = {0};
    const char one[8] = {1};

    if (ace_ab_median(s, 5) != 5.0 || ace_ab_median(e, 4) != 5.0) {
        printf("unit_checks: median failed\n");
        return 0;
    }
    d1 = ace_ab_digest(zero, sizeof(zero));
    d2 = ace_ab_digest(one, sizeof(one));
    if (d1 == d2 || d1 != ace_ab_digest(zero, sizeof(zero))) {
        printf("unit_checks: digest failed\n");
        return 0;
    }
    snprintf(buf, sizeof(buf), "noise\n%s arm=alpha median_ms=1.250000 digest=%016llx trials=5\n",
             ACE_AB_RESULT_LINE, (unsigned long long)d1);
    memset(arms, 0, sizeof(arms));
    strcpy(arms[0].name, "alpha");
    strcpy(arms[1].name, "beta");
    res[0].ok = res[1].ok = 1;
    res[0].trials = res[1].trials = 5;
    res[0].digest = res[1].digest = d1;
    if (!ace_ab_parse_result(buf, "alpha", &res[0]) ||
        res[0].median_ms != 1.25 || res[0].digest != d1 || res[0].trials != 5) {
        printf("unit_checks: parse failed\n");
        return 0;
    }
    /* Negative gate check: identical code with divergent outputs must be rejected. */
    res[1].digest = d2;
    if (ace_ab_gate(arms, res, 2)) {
        printf("unit_checks: gate failed to reject output mismatch\n");
        return 0;
    }
    res[1].digest = d1;
    if (!ace_ab_gate(arms, res, 2)) {
        printf("unit_checks: gate rejected identical outputs\n");
        return 0;
    }
    /* OPT-T10/G9: inline FMA3 dispatch must stay bit-exact vs the IEEE-754
     * single-rounding reference over finite, subnormal and Inf inputs (NaN
     * payloads are excluded: hardware FMA and libm may canonicalize them
     * differently). Reference is computed in double: float×float is exact in
     * double (24+24 <= 53 bits) and one rounding back to float equals the
     * hardware FMA. std::fma is deliberately NOT used as the oracle because
     * MinGW/UCRT libm fmaf is not correctly rounded (~23% bit mismatch vs
     * hardware FMA on this host). */
    {
        static const float edge[] = {
            0.0f, -0.0f, 1.0f, -1.0f, 1.401298464324817e-45f,
            -1.401298464324817e-45f, 3.4028234663852886e38f,
            -3.4028234663852886e38f, 1.0e30f, -1.0e30f
        };
        uint64_t x = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 100000; i++) {
            float fa, fb, fc, got, want;
            if (i < 100) {
                int e = i % 10;
                fa = edge[e];
                fb = edge[(i / 2 + 3) % 10];
                fc = edge[(i / 5 + 7) % 10];
            } else {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                fa = (float)((int)(x & 0x7FFFFFFFu) % 100000) * 1e-5f - 0.5f;
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                fb = (float)((int)(x & 0x7FFFFFFFu) % 100000) * 1e-5f - 0.5f;
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                fc = (float)((int)(x & 0x7FFFFFFFu) % 100000) * 1e-5f - 0.5f;
            }
            got = ace::cpu::k_fma(fa, fb, fc);
            want = (float)((double)fa * (double)fb + (double)fc);
            if (memcmp(&got, &want, sizeof(float)) != 0) {
                printf("unit_checks: k_fma mismatch i=%d got=%a want=%a\n", i, got, want);
                return 0;
            }
        }
    }
    printf("Harness_Unit: PASS (median, digest, parse, gate pass+reject, fma parity)\n");
    return 1;
}

static int run_child(const char* arm_name) {
    ace_device_t dev = NULL;
    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    float *ha = NULL, *hb = NULL, *out = NULL;
    int n = AB_N_FLOATS;
    void* args[4];
    size_t sizes[4] = {sizeof(int), 0, 0, 0};
    double samples[AB_TRIALS];
    ace_ab_result_t result;
    uint64_t digest;
    int i, t, trials = AB_TRIALS;
    const char* env_trials;
    const char* env_warmup;
    int warmup = AB_WARMUP;

    env_trials = getenv("ACE_AB_TRIALS");
    if (env_trials) {
        int v = atoi(env_trials);
        if (v > 0 && v <= 64) trials = v;
    }
    env_warmup = getenv("ACE_AB_WARMUP");
    if (env_warmup) {
        int v = atoi(env_warmup);
        if (v >= 0 && v <= 64) warmup = v;
    }
    if (trials > (int)(sizeof(samples) / sizeof(samples[0]))) trials = (int)(sizeof(samples) / sizeof(samples[0]));

    /* Prefer CUDA when present (larger internal pool effect), else CPU. */
    if (ace_device_get(ACE_DEVICE_CUDA, 0, &dev) != ACE_OK || !dev) {
        if (ace_device_get(ACE_DEVICE_CPU, 0, &dev) != ACE_OK || !dev) {
            printf("ace_ab_child %s: no device\n", arm_name);
            return 2;
        }
    }
    ha = (float*)malloc(sizeof(float) * (size_t)n);
    hb = (float*)malloc(sizeof(float) * (size_t)n);
    out = (float*)malloc(sizeof(float) * (size_t)n);
    if (!ha || !hb || !out) return 2;
    for (i = 0; i < n; i++) {
        ha[i] = (float)((i % 97) * 0.25f - 3.0f);
        hb[i] = (float)((i % 53) * 0.5f + 1.0f);
    }
    if (ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &ba) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &bb) != ACE_OK ||
        ace_buffer_alloc(dev, sizeof(float) * (size_t)n, &bc) != ACE_OK ||
        ace_buffer_write(ba, ha, sizeof(float) * (size_t)n) != ACE_OK ||
        ace_buffer_write(bb, hb, sizeof(float) * (size_t)n) != ACE_OK) {
        printf("ace_ab_child %s: buffer setup failed\n", arm_name);
        return 2;
    }
    args[0] = &n;
    args[1] = ba;
    args[2] = bb;
    args[3] = bc;

    digest = 14695981039346656037ULL;
    for (t = -warmup; t < trials; t++) {
        double t0 = ace_bench_ms();
        for (i = 0; i < AB_CHURN_ROUNDS; i++) {
            ace_buffer_t tmp = NULL;
            if (ace_buffer_alloc(dev, AB_CHURN_BYTES, &tmp) != ACE_OK) return 2;
            ace_buffer_free(tmp);
        }
        if (ace_kernel_invoke(dev, _ace_get_ab_vec_add(), ACE_DTYPE_FLOAT32,
                              (size_t)n, args, sizes, 4) != ACE_OK) return 2;
        memset(out, 0, sizeof(float) * (size_t)n);
        if (ace_buffer_read(bc, out, sizeof(float) * (size_t)n) != ACE_OK) return 2;
        /* Numeric paths sensitive only to CPU ISA dispatch, identical across arms. */
        {
            int acc = 0;
            float fma_acc = 0.0f;
            for (i = 0; i < AB_DOT4_ROUNDS; i++) {
                acc = ace_cpu_dot4_i8((int)(i * 7 + 1), (int)(i * 13 + 3), acc);
                fma_acc = ace::cpu::k_fma((float)((i % 97) * 0.001) - 0.05f,
                                          1.0f + (float)(i % 7) * 0.01f,
                                          fma_acc * 0.5f);
            }
            digest = ace_ab_digest_bytes(digest, &acc, sizeof(acc));
            digest = ace_ab_digest_bytes(digest, &fma_acc, sizeof(fma_acc));
        }
        digest = ace_ab_digest_bytes(digest, out, sizeof(float) * (size_t)n);
        if (t >= 0) samples[t] = ace_bench_ms() - t0;
    }

    result.median_ms = ace_ab_median(samples, trials);
    result.digest = digest;
    result.trials = trials;
    result.ok = 1;
    ace_ab_print_result(arm_name, &result);

    ace_buffer_free(ba);
    ace_buffer_free(bb);
    ace_buffer_free(bc);
    free(ha); free(hb); free(out);
    ace_device_release(dev);
    return 0;
}

static int run_pair(const char* argv0, const char* label,
                    const ace_ab_arm_t* arms, int count) {
    ace_ab_result_t results[ACE_AB_MAX_ARMS];
    char err[512];
    int i;
    int all_ok = 1;

    printf("=== A/B pair: %s (%d arms, restart-per-arm, median of %d) ===\n",
           label, count, AB_TRIALS);
    for (i = 0; i < count; i++) {
        if (!ace_ab_run_arm(argv0, &arms[i], &results[i], err, sizeof(err))) {
            printf("  [ARM FAIL] %s\n", err);
            all_ok = 0;
        } else {
            printf("  %-12s median=%8.4f ms  digest=%016llx\n", arms[i].name,
                   results[i].median_ms, (unsigned long long)results[i].digest);
        }
    }
    if (all_ok && ace_ab_gate(arms, results, count)) {
        double base = results[0].median_ms;
        double tuned = results[1].median_ms;
        double ratio = tuned > 1e-9 ? base / tuned : 0.0;
        printf("  [%s] baseline=%s tuned=%s speedup=%.3fx %s\n", label,
               arms[0].name, arms[1].name, ratio,
               ratio >= 1.0 ? "(positive)" : "(negative result logged)");
        return 1;
    }
    return 0;
}

int main(int argc, char** argv) {
    char exe[1200];
    ace_ab_arm_t pool_arms[2], isa_arms[2];
    int ok = 1;

    if (argc >= 3 && strcmp(argv[1], "--ace-ab-child") == 0)
        return run_child(argv[2]);

    if (!unit_checks()) return 1;
    ace_ab_self_path(argv[0], exe, sizeof(exe));

    memset(pool_arms, 0, sizeof(pool_arms));
    strcpy(pool_arms[0].name, "pool_off");
    pool_arms[0].env[0] = "ACE_BUFFER_POOL=0";
    pool_arms[0].env[1] = "ACE_FORCE_CPU_ISA=all";
    strcpy(pool_arms[1].name, "pool_on");
    pool_arms[1].env[0] = "ACE_BUFFER_POOL=1";
    pool_arms[1].env[1] = "ACE_FORCE_CPU_ISA=all";

    memset(isa_arms, 0, sizeof(isa_arms));
    strcpy(isa_arms[0].name, "isa_base");
    isa_arms[0].env[0] = "ACE_FORCE_CPU_ISA=base";
    isa_arms[0].env[1] = "ACE_BUFFER_POOL=1";
    strcpy(isa_arms[1].name, "isa_all");
    isa_arms[1].env[0] = "ACE_FORCE_CPU_ISA=all";
    isa_arms[1].env[1] = "ACE_BUFFER_POOL=1";

    if (!run_pair(exe, "buffer_pool", pool_arms, 2)) ok = 0;
    if (!run_pair(exe, "cpu_isa", isa_arms, 2)) ok = 0;
    printf("AB_Harness_Test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
