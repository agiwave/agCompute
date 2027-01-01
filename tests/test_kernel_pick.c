/**
 * @file test_kernel_pick.c
 * @brief ace_kernel_launch_pick 等价候选自动择优测试
 *
 * 覆盖：
 *  - 候选实测择优（语义等价但快慢不同 -> 选快者），逐位一致校验；
 *  - 逐位一致门禁（错误候选即使更快也必须拒绝）；
 *  - 调用方缓冲只真实累加一次；内部试验不触发剖析回调；
 *  - 标量内容变化不导致重复调优（形状键稳定，缓存命中）；
 *  - ACE_AUTOTUNE=0 时直接启动首个候选且不访问候选缓存；
 *  - 跨进程持久化表读写（fixture 保证 write -> read 顺序）。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "ace.h"
#include "ace_runtime.h"
#include "engine_autotune.h"
#include "ace_test.h"

ACE_KERNEL(pk_acc,
    void pk_acc(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(out[i]) + k_to_float(alpha) * k_to_float(in[i]));
    }
)

/* 语义与 pk_acc 相同，但仅单线程串行执行，并附带无法被优化器消除的
 * 冗余读计算，确保在 CPU/GPU 上都稳定地显著慢于并行候选（避免计时噪声
 * 使“更快候选”测试出现假阴性）。冗余分支永不命中，输出逐位一致。 */
ACE_KERNEL(pk_acc_slow,
    void pk_acc_slow(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i == 0) {
            /* 依赖链冗余计算：不访问全局内存，CPU/GPU 上都稳定产生额外串行
             * 开销，但编译器无法证明条件分支永不成立，因而不能消除。 */
            float sink = k_to_float(in[0]);
            for (int rep = 0; rep < 32; rep++) {
                for (int k = 0; k < n; k++) sink = sink * 0.5f + 0.25f;
            }
            if (sink == -12345.678f) out[0] = k_from_float(sink);
            for (int k = 0; k < n; k++)
                out[k] = k_from_float(k_to_float(out[k]) + k_to_float(alpha) * k_to_float(in[k]));
        }
    }
)

/* 语义错误但可能更快的候选：用于验证逐位一致门禁 */
ACE_KERNEL(pk_wrong,
    void pk_wrong(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(out[i]) + k_to_float(alpha) * k_to_float(in[i]) + 1.0f);
    }
)

typedef struct {
    int count;
    char last_name[64];
} pick_probe_t;

static pick_probe_t g_probe;

static void pick_on_profile(const ace_kernel_profile_record_t* r, void* ud) {
    (void)ud;
    g_probe.count++;
    snprintf(g_probe.last_name, sizeof(g_probe.last_name), "%s", r->kernel_name);
}

typedef struct {
    ace_buffer_t in, out;
    int n;
    float alpha;
    void* args[4];
    size_t sizes[4];
} pick_args_t;

static int pick_alloc(ace_device_t dev, pick_args_t* a, int n) {
    memset(a, 0, sizeof(*a));
    a->n = n;
    a->alpha = 0.5f;
    size_t bytes = (size_t)n * sizeof(float);
    if (ace_buffer_alloc(dev, bytes, &a->in) != ACE_OK) return 0;
    if (ace_buffer_alloc(dev, bytes, &a->out) != ACE_OK) {
        ace_buffer_free(a->in);
        return 0;
    }
    float* host = (float*)malloc(bytes * 2);
    if (!host) {
        ace_buffer_free(a->in);
        ace_buffer_free(a->out);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        host[i] = (float)(i % 31);
        host[n + i] = 100.0f;
    }
    int ok = ace_buffer_write(a->in, host, bytes) == ACE_OK &&
             ace_buffer_write(a->out, host + n, bytes) == ACE_OK;
    free(host);
    if (!ok) {
        ace_buffer_free(a->in);
        ace_buffer_free(a->out);
        return 0;
    }
    a->args[0] = &a->n;
    a->args[1] = &a->alpha;
    a->args[2] = a->in;
    a->args[3] = a->out;
    a->sizes[0] = sizeof(int);
    a->sizes[1] = sizeof(float);
    a->sizes[2] = ACE_ARG_BUFFER;
    a->sizes[3] = ACE_ARG_BUFFER;
    return 1;
}

static void pick_free(pick_args_t* a) {
    if (a->in) ace_buffer_free(a->in);
    if (a->out) ace_buffer_free(a->out);
    a->in = a->out = NULL;
}

static int pick_reset_output(ace_device_t dev, pick_args_t* a) {
    (void)dev;
    size_t bytes = (size_t)a->n * sizeof(float);
    float* host = (float*)malloc(bytes);
    ACE_TEST_CHECK(host != NULL);
    for (int i = 0; i < a->n; i++) host[i] = 100.0f;
    ace_error_t err = ace_buffer_write(a->out, host, bytes);
    free(host);
    return err == ACE_OK ? ACE_TEST_PASS : ACE_TEST_FAIL;
}

static int pick_check_output(ace_device_t dev, pick_args_t* a, int times) {
    (void)dev;
    size_t bytes = (size_t)a->n * sizeof(float);
    float* got = (float*)malloc(bytes);
    ACE_TEST_CHECK(got != NULL);
    ace_error_t err = ace_buffer_read(a->out, got, bytes);
    if (err != ACE_OK) { free(got); return ACE_TEST_FAIL; }
    int ok = 1;
    for (int i = 0; i < a->n; i++) {
        float want = 100.0f + (float)times * a->alpha * (float)(i % 31);
        if (!(fabsf(got[i] - want) <= 1e-3f)) {
            ace_test_failf(__FILE__, __LINE__, "output[%d]=%g want=%g", i, got[i], want);
            ok = 0;
            break;
        }
    }
    free(got);
    return ok ? ACE_TEST_PASS : ACE_TEST_FAIL;
}

static int pick_check_input_unchanged(ace_device_t dev, pick_args_t* a) {
    (void)dev;
    size_t bytes = (size_t)a->n * sizeof(float);
    float* got = (float*)malloc(bytes);
    ACE_TEST_CHECK(got != NULL);
    ace_error_t err = ace_buffer_read(a->in, got, bytes);
    if (err != ACE_OK) { free(got); return ACE_TEST_FAIL; }
    int ok = 1;
    for (int i = 0; i < a->n; i++) {
        if (got[i] != (float)(i % 31)) { ok = 0; break; }
    }
    free(got);
    if (!ok) ace_test_failf(__FILE__, __LINE__, "caller input buffer was modified");
    return ok ? ACE_TEST_PASS : ACE_TEST_FAIL;
}

static int case_pick_selects_fast_and_caches(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 65536;
    pick_args_t a;
    ACE_TEST_CHECK(pick_alloc(dev, &a, n));

    ace_kernel_candidate_t cands[2];
    memset(cands, 0, sizeof(cands));
    cands[0].kernel = _ace_get_pk_acc_slow();
    cands[0].dtype = ACE_DTYPE_FLOAT32;
    cands[0].config = ACE_1D((size_t)n);
    cands[1].kernel = _ace_get_pk_acc();
    cands[1].dtype = ACE_DTYPE_FLOAT32;
    cands[1].config = ACE_1D((size_t)n);

    unsigned long long h0 = 0, m0 = 0, h1 = 0, m1 = 0;
    ace_autotune_pick_stats(&h0, &m0);

    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(pick_on_profile, ACE_PROFILE_HOST, NULL);
    ACE_TEST_CHECK(ace_kernel_launch_pick(dev, cands, 2, a.args, a.sizes, 4) == ACE_OK);
    ACE_TEST_CHECK_MSG(g_probe.count == 1,
                       "trials must not invoke profile callback (got %d)", g_probe.count);
    ACE_TEST_CHECK_MSG(strcmp(g_probe.last_name, "pk_acc") == 0,
                       "expected fast candidate pk_acc, got %s", g_probe.last_name);
    if (pick_check_output(dev, &a, 1) != ACE_TEST_PASS) return ACE_TEST_FAIL;
    if (pick_check_input_unchanged(dev, &a) != ACE_TEST_PASS) return ACE_TEST_FAIL;

    ace_autotune_pick_stats(&h1, &m1);
    ACE_TEST_CHECK_MSG(m1 == m0 + 1 && h1 == h0,
                       "first pick expected miss+1: hits %llu->%llu misses %llu->%llu",
                       h0, h1, m0, m1);

    /* 改变标量参数值不改变形状键：应命中缓存，不再重新实测 */
    if (pick_reset_output(dev, &a) != ACE_TEST_PASS) return ACE_TEST_FAIL;
    a.alpha = 1.0f;
    ACE_TEST_CHECK(ace_kernel_launch_pick(dev, cands, 2, a.args, a.sizes, 4) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK_MSG(g_probe.count == 2,
                       "one profile callback per real pick call (got %d)", g_probe.count);
    ACE_TEST_CHECK(strcmp(g_probe.last_name, "pk_acc") == 0);
    if (pick_check_output(dev, &a, 1) != ACE_TEST_PASS) return ACE_TEST_FAIL;

    ace_autotune_pick_stats(&h1, &m1);
    ACE_TEST_CHECK_MSG(h1 == h0 + 1 && m1 == m0 + 1,
                       "second pick expected cache hit: hits %llu->%llu misses %llu->%llu",
                       h0, h1, m0, m1);

    pick_free(&a);
    return ACE_TEST_PASS;
}

static int case_pick_bitexact_gate(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 8192;
    pick_args_t a;
    ACE_TEST_CHECK(pick_alloc(dev, &a, n));

    ace_kernel_candidate_t cands[2];
    memset(cands, 0, sizeof(cands));
    cands[0].kernel = _ace_get_pk_acc_slow();
    cands[0].dtype = ACE_DTYPE_FLOAT32;
    cands[0].config = ACE_1D((size_t)n);
    cands[1].kernel = _ace_get_pk_wrong(); /* 更快的错误候选必须被拒绝 */
    cands[1].dtype = ACE_DTYPE_FLOAT32;
    cands[1].config = ACE_1D((size_t)n);

    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(pick_on_profile, ACE_PROFILE_HOST, NULL);
    ACE_TEST_CHECK(ace_kernel_launch_pick(dev, cands, 2, a.args, a.sizes, 4) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.count == 1);
    ACE_TEST_CHECK_MSG(strcmp(g_probe.last_name, "pk_acc_slow") == 0,
                       "non-bit-exact candidate must be rejected, got %s", g_probe.last_name);
    if (pick_check_output(dev, &a, 1) != ACE_TEST_PASS) return ACE_TEST_FAIL;

    pick_free(&a);
    return ACE_TEST_PASS;
}

static int case_pick_disabled_first_candidate(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 8192;
    pick_args_t a;
    ACE_TEST_CHECK(pick_alloc(dev, &a, n));

    ace_kernel_candidate_t cands[2];
    memset(cands, 0, sizeof(cands));
    cands[0].kernel = _ace_get_pk_acc_slow();
    cands[0].dtype = ACE_DTYPE_FLOAT32;
    cands[0].config = ACE_1D((size_t)n);
    cands[1].kernel = _ace_get_pk_acc();
    cands[1].dtype = ACE_DTYPE_FLOAT32;
    cands[1].config = ACE_1D((size_t)n);

    unsigned long long h0 = 0, m0 = 0, h1 = 0, m1 = 0;
    ace_autotune_pick_stats(&h0, &m0);
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(pick_on_profile, ACE_PROFILE_HOST, NULL);
    ACE_TEST_CHECK(ace_kernel_launch_pick(dev, cands, 2, a.args, a.sizes, 4) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.count == 1);
    ACE_TEST_CHECK_MSG(strcmp(g_probe.last_name, "pk_acc_slow") == 0,
                       "ACE_AUTOTUNE=0 must launch first candidate, got %s", g_probe.last_name);
    if (pick_check_output(dev, &a, 1) != ACE_TEST_PASS) return ACE_TEST_FAIL;
    ace_autotune_pick_stats(&h1, &m1);
    ACE_TEST_CHECK(h1 == h0 && m1 == m0);

    pick_free(&a);
    return ACE_TEST_PASS;
}

static int run_persist_pick(ace_device_t dev, int expect_hit) {
    const int n = 65536;
    pick_args_t a;
    ACE_TEST_CHECK(pick_alloc(dev, &a, n));

    ace_kernel_candidate_t cands[2];
    memset(cands, 0, sizeof(cands));
    cands[0].kernel = _ace_get_pk_acc_slow();
    cands[0].dtype = ACE_DTYPE_FLOAT32;
    cands[0].config = ACE_1D((size_t)n);
    cands[1].kernel = _ace_get_pk_acc();
    cands[1].dtype = ACE_DTYPE_FLOAT32;
    cands[1].config = ACE_1D((size_t)n);

    if (expect_hit) {
        const char* dir = getenv("ACE_AUTOTUNE_DIR");
        ACE_TEST_CHECK(dir && dir[0]);
        namespace fs = std::filesystem;
        int found = 0;
        for (const auto& ent : fs::directory_iterator(dir)) {
            if (!ent.is_regular_file() && !ent.is_symlink()) continue;
            if (ent.path().extension() != ".tbl") continue;
            std::ifstream f(ent.path());
            std::string line;
            if (std::getline(f, line)) {
                ACE_TEST_CHECK_MSG(line.rfind("# ACE-PICK-TABLE v1", 0) == 0,
                                   "bad pick table header: %s", line.c_str());
                found++;
            }
        }
        ACE_TEST_CHECK_MSG(found > 0, "no persisted pick table found in %s", dir);
    }

    /* 读进程使用不同标量值，验证形状键不含标量内容 */
    a.alpha = expect_hit ? 1.0f : 0.5f;

    unsigned long long h0 = 0, m0 = 0, h1 = 0, m1 = 0;
    ace_autotune_pick_stats(&h0, &m0);
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(pick_on_profile, ACE_PROFILE_HOST, NULL);
    ACE_TEST_CHECK(ace_kernel_launch_pick(dev, cands, 2, a.args, a.sizes, 4) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.count == 1);
    ACE_TEST_CHECK_MSG(strcmp(g_probe.last_name, "pk_acc") == 0,
                       "persist pick expected pk_acc, got %s", g_probe.last_name);
    if (pick_check_output(dev, &a, 1) != ACE_TEST_PASS) return ACE_TEST_FAIL;

    ace_autotune_pick_stats(&h1, &m1);
    if (expect_hit) {
        ACE_TEST_CHECK_MSG(h1 == h0 + 1 && m1 == m0,
                           "persisted pick expected hit: hits %llu->%llu misses %llu->%llu",
                           h0, h1, m0, m1);
    } else {
        ACE_TEST_CHECK_MSG(m1 == m0 + 1 && h1 == h0,
                           "fresh pick expected miss: hits %llu->%llu misses %llu->%llu",
                           h0, h1, m0, m1);
    }

    pick_free(&a);
    return ACE_TEST_PASS;
}

static int case_persist_write(ace_device_t dev, void* ud) {
    (void)ud;
    return run_persist_pick(dev, 0);
}

static int case_persist_read(ace_device_t dev, void* ud) {
    (void)ud;
    return run_persist_pick(dev, 1);
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "online";
    if (strcmp(mode, "disabled") == 0) {
        ace_test_case_t cases[] = {
            { "pick_disabled_first", case_pick_disabled_first_candidate, NULL },
        };
        return ace_test_run_devices("PickDisabled", cases, sizeof(cases) / sizeof(cases[0]));
    }
    if (strcmp(mode, "persist_write") == 0) {
        /* 每个设备独立写自己的表，目录只在进程入口清理一次（不能在每个
         * 设备的 case 里清理，否则会删掉前面设备刚写入的表）。 */
        const char* dir = getenv("ACE_AUTOTUNE_DIR");
        if (!dir || !dir[0]) {
            fprintf(stderr, "ACE_AUTOTUNE_DIR is required for persist_write\n");
            return 2;
        }
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            fprintf(stderr, "cannot prepare persist dir %s: %s\n", dir, ec.message().c_str());
            return 2;
        }
        ace_test_case_t cases[] = {
            { "pick_persist_write", case_persist_write, NULL },
        };
        return ace_test_run_devices("PickPersistWrite", cases, sizeof(cases) / sizeof(cases[0]));
    }
    if (strcmp(mode, "persist_read") == 0) {
        ace_test_case_t cases[] = {
            { "pick_persist_read", case_persist_read, NULL },
        };
        return ace_test_run_devices("PickPersistRead", cases, sizeof(cases) / sizeof(cases[0]));
    }
    ace_test_case_t cases[] = {
        { "pick_selects_fast", case_pick_selects_fast_and_caches, NULL },
        { "pick_bitexact_gate", case_pick_bitexact_gate, NULL },
    };
    return ace_test_run_devices("PickOnline", cases, sizeof(cases) / sizeof(cases[0]));
}
