/**
 * @file test_autotune.c
 * @brief OPT-O12 / OPT-A04 自动化测试
 *
 * 两种运行模式（由 CTest 用不同环境变量分进程启动，避免 env 缓存串扰）：
 *   test_autotune unit   —— ACE_AUTOTUNE=0：候选、快照隔离、逐位门禁正反例、
 *                           版本守卫读写、离线种子过滤、默认关闭零调优
 *   test_autotune online —— ACE_AUTOTUNE=1：离线种子首轮命中、热点触发缓存、
 *                           剖析回调零污染、调用方缓冲语义不变、显式配置优先
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ace.h"
#include "ace_runtime.h"
#include "engine_internal.h"
#include "engine_autotune.h"
#include "ace_test.h"

ACE_KERNEL(at_acc_scale,
    void at_acc_scale(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(out[i]) + k_to_float(alpha) * k_to_float(in[i]));
    }
)

ACE_KERNEL(at_hot_acc,
    void at_hot_acc(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(out[i]) + k_to_float(alpha) * k_to_float(in[i]));
    }
)

ACE_KERNEL(at_block_dep,
    void at_block_dep(int n, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float((float)(BID + 1));
    }
)

/* 设备无关参数化内核：ACE_TILE 表达编译期分块自由度，未调优时缺省 1；
 * 输入取小整数与 0.5 系数，任意 2 的幂 tile（4..128）下结果逐位一致。 */
ACE_KERNEL(at_tunable_scale,
    void at_tunable_scale(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float acc = 0.0f;
            for (int t = 0; t < ACE_TILE; ++t) {
                acc += k_to_float(in[i]) * k_to_float(alpha) * (1.0f / (float)ACE_TILE);
            }
            out[i] = k_from_float(acc);
        }
    }
)

/* 块级参数化内核：同时引用 ACE_TILE 与共享内存/屏障，供 carveout 候选验证 */
ACE_KERNEL(at_tunable_block,
    void at_tunable_block(int n, ACE_T* out) {
        ACE_SHARED(ACE_T, work, 64);
        int lid = LID;
        work[lid % 64] = k_from_float((float)(lid + 1));
        BARRIER();
        int i = GID;
        if (i < n) {
            float acc = k_to_float(work[lid % 64]);
            for (int t = 0; t < ACE_TILE; ++t) acc = acc + 0.0f;
            out[i] = k_from_float(acc);
        }
    }
)

ACE_KERNEL(at_unroll_probe,
    void at_unroll_probe(int n, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float acc = 0.0f;
            for (int r = 0; r < ACE_UNROLL; ++r) acc += 0.0f;
            out[i] = k_from_float(k_to_float(out[i]) + acc);
        }
    }
)

typedef struct {
    int count;
    size_t last_block;
    size_t first_block;
    size_t prev_block;
    int block_changed;
} tune_probe_t;

static tune_probe_t g_probe;
static ace_device_t g_table_dev = NULL;

static void tune_on_profile(const ace_kernel_profile_record_t* r, void* ud) {
    (void)ud;
    if (g_probe.count == 0) g_probe.first_block = r->block[0];
    if (r->block[0] != g_probe.first_block) g_probe.block_changed = 1;
    g_probe.prev_block = g_probe.last_block;
    g_probe.last_block = r->block[0];
    g_probe.count++;
}

/* 为该缓冲组构造标量常驻参数（调用方栈帧在同步 invoke 内有效） */
typedef struct {
    ace_buffer_t in, out;
    int n;
    float alpha;
    void* args[4];
    size_t sizes[4];
} acc_args_t;

static int acc_alloc(ace_device_t dev, acc_args_t* a, int n) {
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
        host[i] = (float)(i % 31);          /* in: 精确二进制可表示 */
        host[n + i] = 100.0f;               /* out 初值 */
    }
    ace_buffer_write(a->in, host, bytes);
    ace_buffer_write(a->out, host + n, bytes);
    free(host);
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

static void acc_free(acc_args_t* a) {
    if (a->in) ace_buffer_free(a->in);
    if (a->out) ace_buffer_free(a->out);
    a->in = a->out = NULL;
}

static size_t find_alt_block(ace_device_t dev, ace_kernel_t k, size_t n, size_t base_block) {
    ace_autotune_choice_t c[16];
    int nc = ace_autotune_candidates(dev, k, n, c, 16);
    for (int i = 0; i < nc; i++) if (c[i].block != base_block) return c[i].block;
    return base_block;
}

/* ============================================================================
 * unit 模式测试（ACE_AUTOTUNE=0）
 * ============================================================================ */

static int case_shape_bucket(ace_device_t dev, void* ud) {
    (void)dev; (void)ud;
    ACE_TEST_CHECK(ace_autotune_shape_bucket(0) == 1);
    ACE_TEST_CHECK(ace_autotune_shape_bucket(1) == 1);
    ACE_TEST_CHECK(ace_autotune_shape_bucket(4096) == 4096);
    ACE_TEST_CHECK(ace_autotune_shape_bucket(4097) == 4096);
    ACE_TEST_CHECK(ace_autotune_shape_bucket(16383) == 8192);
    return ACE_TEST_PASS;
}

static int case_candidates(ace_device_t dev, void* ud) {
    (void)ud;
    ace_kernel_t k = _ace_get_at_acc_scale();
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    ace_launch_config_t h = ace_device_auto_launch_1d(dev, k, 8192);
    ace_autotune_choice_t c[16];
    int nc = ace_autotune_candidates(dev, k, 8192, c, 16);
    ACE_TEST_CHECK(nc >= 1 && nc <= 16);
    ACE_TEST_CHECK(c[0].block == h.block[0]); /* 首项即默认启发式 */
    for (int i = 0; i < nc; i++) {
        ACE_TEST_CHECK(c[i].block > 0);
        if (p.max_threads > 0) ACE_TEST_CHECK(c[i].block <= p.max_threads);
    }

    /* 内部设备画像与公共设备属性同源，且归一化字段自洽 */
    ace_device_profile_t prof;
    ACE_TEST_CHECK(ace_device_profile_get(dev, &prof) == 1);
    ACE_TEST_CHECK(prof.valid == 1);
    ACE_TEST_CHECK(prof.props.compute_units == p.compute_units);
    ACE_TEST_CHECK(prof.props.max_threads == p.max_threads);
    ACE_TEST_CHECK(prof.arch_tier ==
                   (unsigned)ace_arch_tier_for(p.arch, p.compute_major, p.compute_minor));
    ACE_TEST_CHECK(prof.wave == (p.warp_size > 1 ? p.warp_size : (size_t)1));
    ACE_TEST_CHECK(prof.has_wave == (prof.wave > 1 ? 1 : 0));
    if (p.max_threads > 0) ACE_TEST_CHECK(prof.thread_limit <= p.max_threads);
    if (p.max_shared_memory > 0) ACE_TEST_CHECK(prof.shared_budget > 0);
    if (prof.has_wave && prof.threads_per_cu > 0)
        ACE_TEST_CHECK(prof.resident_waves == prof.threads_per_cu / prof.wave);

    /* 完整搜索空间：块候选受设备上限与 wave 对齐约束；编译变体只写后端
     * 实际消费的字段。CPU 不消费 ace_compile_config_t，不得产生非默认配置。 */
    ace_autotune_choice_t sc[32];
    int nsc = ace_autotune_search_candidates(dev, k, 8192, sc, 32);
    ACE_TEST_CHECK(nsc >= nc && nsc <= 32);
    ACE_TEST_CHECK(sc[0].block == c[0].block);
    unsigned int knobs = dev->backend ? dev->backend->ops.compile_knobs : 0u;
    int nondefault = 0;
    for (int i = 0; i < nsc; i++) {
        ACE_TEST_CHECK(sc[i].block > 0);
        if (p.max_threads > 0) ACE_TEST_CHECK(sc[i].block <= p.max_threads);
        if (prof.has_wave)
            ACE_TEST_CHECK_MSG((sc[i].block % prof.wave) == 0,
                               "candidate block %zu not aligned to wave %zu",
                               sc[i].block, prof.wave);
        const ace_compile_config_t* cc = &sc[i].config;
        if (cc->tile_size) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_TILE) != 0);
        if (cc->unroll) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_UNROLL) != 0);
        if (cc->fast_math) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_FAST_MATH) != 0);
        if (cc->max_threads) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MAX_THREADS) != 0);
        if (cc->max_regs) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MAX_REGS) != 0);
        if (cc->opt_level) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_OPT_LEVEL) != 0);
        if (cc->min_blocks_per_cu) {
            ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MIN_BLOCKS) != 0);
            ACE_TEST_CHECK(cc->min_blocks_per_cu >= 1 && cc->min_blocks_per_cu <= 8);
        }
        if (cc->shared_carveout) {
            ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_CARVEOUT) != 0);
            ACE_TEST_CHECK(cc->shared_carveout >= 1 && cc->shared_carveout <= 100);
        }
        if (cc->max_threads > 0)
            ACE_TEST_CHECK((size_t)cc->max_threads >= sc[i].block);
        if (cc->tile_size || cc->unroll || cc->fast_math || cc->max_threads ||
            cc->max_regs || cc->opt_level || cc->min_blocks_per_cu ||
            cc->shared_carveout)
            nondefault++;
    }
    if (p.type == ACE_DEVICE_CPU || knobs == 0)
        ACE_TEST_CHECK(nondefault == 0);
    else
        ACE_TEST_CHECK_MSG(nondefault > 0,
                           "backend compile_knobs=0x%x produced no compile candidates",
                           knobs);
    return ACE_TEST_PASS;
}

static int case_session_isolation(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 4096;
    ace_kernel_t k = _ace_get_at_acc_scale();
    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));

    size_t bytes = (size_t)n * sizeof(float);
    float* in_before = (float*)malloc(bytes);
    float* out_before = (float*)malloc(bytes);
    float* tmp = (float*)malloc(bytes);
    ACE_TEST_CHECK(in_before && out_before && tmp);
    ace_buffer_read(a.in, in_before, bytes);
    ace_buffer_read(a.out, out_before, bytes);

    ace_launch_config_t h = ace_device_auto_launch_1d(dev, k, n);
    ace_autotune_choice_t base = { h.block[0], ace_compile_default() };
    ace_autotune_session_t* s = ace_autotune_session_create(
        dev, k, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32, (size_t)n,
        a.args, a.sizes, 4, &base);
    ACE_TEST_CHECK_MSG(s != NULL, "session_create failed");
    double base_us = 0.0;
    ACE_TEST_CHECK(ace_autotune_session_baseline(s, 4, &base_us) == ACE_OK);
    ACE_TEST_CHECK(base_us > 0.0);

    /* 基线与多次候选测量后，调用方原始输入/输出缓冲必须分毫未动 */
    size_t alt_b = find_alt_block(dev, k, n, base.block);
    ace_autotune_choice_t cand = { alt_b, ace_compile_default() };
    double us = 0.0, gain = 0.0;
    int exact = 0;
    ACE_TEST_CHECK(ace_autotune_session_measure(s, &cand, 4, &us, &exact, &gain) == ACE_OK);
    ACE_TEST_CHECK_MSG(exact == 1, "elementwise candidate not bit-exact (block %zu -> %zu)",
                       base.block, alt_b);

    ace_buffer_read(a.in, tmp, bytes);
    ACE_TEST_CHECK(memcmp(tmp, in_before, bytes) == 0);
    ace_buffer_read(a.out, tmp, bytes);
    ACE_TEST_CHECK_MSG(memcmp(tmp, out_before, bytes) == 0,
                       "caller output buffer modified by tuning session");

    ace_autotune_session_destroy(s);
    free(in_before);
    free(out_before);
    free(tmp);
    acc_free(&a);
    return ACE_TEST_PASS;
}

static int case_bitexact_negative_gate(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 4096;
    ace_kernel_t k = _ace_get_at_block_dep();
    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &bout) == ACE_OK);
    int bn = n;
    void* args[] = { &bn, bout };
    size_t sizes[] = { sizeof(int), ACE_ARG_BUFFER };

    /* 显式用 block=128 做基线、block=32 做候选：out[i] 依赖 BID，必然逐位不一致 */
    ace_autotune_choice_t base = { 128, ace_compile_default() };
    ace_autotune_session_t* s = ace_autotune_session_create(
        dev, k, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32, (size_t)n,
        args, sizes, 2, &base);
    if (!s) { ace_buffer_free(bout); return ACE_TEST_SKIP; }
    double us = 0.0, gain = 0.0;
    int exact = -1;
    ace_autotune_choice_t cand = { 32, ace_compile_default() };
    ace_error_t err = ace_autotune_session_measure(s, &cand, 2, &us, &exact, &gain);
    ace_autotune_session_destroy(s);
    ace_buffer_free(bout);
    ACE_TEST_CHECK(err == ACE_OK);
    ACE_TEST_CHECK_MSG(exact == 0, "BID-dependent kernel must fail bit-exact gate across block sizes");
    return ACE_TEST_PASS;
}

static int case_table_guard_and_seeds(ace_device_t dev, void* ud) {
    dev = g_table_dev ? g_table_dev : dev;
    (void)ud;
    const char* path = "test_autotune_unit_tbl.tbl";
    const char* bad_path = "test_autotune_unit_bad.tbl";
    ace_kernel_t k = _ace_get_at_acc_scale();

    ace_autotune_record_t rows[3];
    memset(rows, 0, sizeof(rows));
    for (int i = 0; i < 3; i++) {
        snprintf(rows[i].kernel_name, sizeof(rows[i].kernel_name), "%s", "at_acc_scale");
        rows[i].kernel_hash = ace_autotune_kernel_hash(k);
        rows[i].dtype = ACE_DTYPE_FLOAT32;
        rows[i].dtype2 = ACE_DTYPE_FLOAT32;
        rows[i].bucket = 4096ULL << i; /* 三个互不相同的键：4096 / 8192 / 16384 */
        rows[i].shape_n = (size_t)rows[i].bucket;
        rows[i].choice.block = 64 + (size_t)i * 32;
        rows[i].bit_exact = 1;
    }
    rows[0].gain_pct = 12.5;  /* 达标 */
    rows[1].gain_pct = 1.5;   /* 增益不足 */
    rows[2].gain_pct = 20.0; rows[2].bit_exact = 0; /* 非逐位一致 */

    ACE_TEST_CHECK(ace_autotune_write_table(path, dev, rows, 3, 0) == 1);
    ace_autotune_record_t back[8];
    int guard_ok = 0, count = 0;
    int have = ace_autotune_read_table(path, dev, back, 8, &guard_ok, &count);
    ACE_TEST_CHECK(guard_ok == 1 && have == 3 && count == 3);
    ACE_TEST_CHECK(back[0].choice.block == 64 && back[0].shape_n == 4096);
    ACE_TEST_CHECK(back[2].choice.block == 128);
    ACE_TEST_CHECK(fabs(back[0].gain_pct - 12.5) < 0.01);

    /* 种子加载只接收逐位一致且增益 ≥3% 的行 */
    int loaded = -1;
    ACE_TEST_CHECK(ace_autotune_load_seed_table(path, dev, &loaded) == 1);
    ACE_TEST_CHECK(loaded == 1);
    ace_autotune_choice_t choice;
    ACE_TEST_CHECK(ace_autotune_lookup_seed(k, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32,
                                           dev, 4096, &choice) == 1);
    ACE_TEST_CHECK(choice.block == 64);
    ACE_TEST_CHECK(ace_autotune_lookup_seed(k, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32,
                                           dev, 8192, &choice) == 0); /* row1 增益 <3% 被拒 */

    /* 破坏 guard 字段：读取与种子加载必须整体拒绝（回退启发式） */
    FILE* fi = fopen(path, "r");
    FILE* fo = fopen(bad_path, "w");
    ACE_TEST_CHECK(fi && fo);
    char line[2048];
    int tampered = 0;
    while (fgets(line, sizeof(line), fi)) {
        unsigned long long g = 0;
        if (!tampered && sscanf(line, "# guard=%llx", &g) == 1) {
            fprintf(fo, "# guard=%016llx\n", g ^ 0xffffffffull);
            tampered = 1;
        } else {
            fputs(line, fo);
        }
    }
    fclose(fi);
    fclose(fo);
    ACE_TEST_CHECK(tampered == 1);

    guard_ok = 1; count = -1;
    int have_bad = ace_autotune_read_table(bad_path, dev, back, 8, &guard_ok, &count);
    ACE_TEST_CHECK(guard_ok == 0 && have_bad == 0);
    loaded = -1;
    ACE_TEST_CHECK(ace_autotune_load_seed_table(bad_path, dev, &loaded) == 0);
    ACE_TEST_CHECK(loaded == 0);

    /* merge_existing=0 覆盖旧表为空表（合法表头 + guard，0 行） */
    ACE_TEST_CHECK(ace_autotune_write_table(path, dev, rows, 1, 0) == 1);
    ACE_TEST_CHECK(ace_autotune_write_table(path, dev, NULL, 0, 0) == 1);
    guard_ok = 0; count = -1;
    have = ace_autotune_read_table(path, dev, back, 8, &guard_ok, &count);
    ACE_TEST_CHECK(guard_ok == 1 && have == 0);

    remove(path);
    remove(bad_path);
    return ACE_TEST_PASS;
}

static int case_default_off_no_tuning(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 8192;
    ace_kernel_t k = _ace_get_at_acc_scale();
    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));
    size_t bytes = (size_t)n * sizeof(float);
    float* before = (float*)malloc(bytes);
    float* after = (float*)malloc(bytes);
    ACE_TEST_CHECK(before && after);
    ace_buffer_read(a.out, before, bytes);

    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(tune_on_profile, ACE_PROFILE_HOST, NULL);
    for (int i = 0; i < 64; i++) {
        ACE_TEST_CHECK(ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n,
                                         a.args, a.sizes, 4) == ACE_OK);
    }
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.count == 64);
    ACE_TEST_CHECK(g_probe.block_changed == 0); /* 默认关闭：几何始终为启发式 */

    ace_buffer_read(a.out, after, bytes);
    for (int i = 0; i < n; i++) {
        float want = before[i] + 64.0f * a.alpha * (float)(i % 31);
        ACE_TEST_NEAR(after[i], want, 1e-4f);
    }
    free(before);
    free(after);
    acc_free(&a);
    return ACE_TEST_PASS;
}

static int case_tunable_knobs(ace_device_t dev, void* ud) {
    (void)ud;
    ACE_TEST_CHECK(ace_autotune_kernel_tunables(_ace_get_at_tunable_scale()) ==
                   ACE_AUTOTUNE_KNOB_TILE);
    ACE_TEST_CHECK(ace_autotune_kernel_tunables(_ace_get_at_unroll_probe()) ==
                   ACE_AUTOTUNE_KNOB_UNROLL);
    ACE_TEST_CHECK(ace_autotune_kernel_tunables(_ace_get_at_acc_scale()) == 0);

    ace_autotune_choice_t cc[16];
    ACE_TEST_CHECK(ace_autotune_compile_candidates(dev, _ace_get_at_acc_scale(),
                                                   64, cc, 16) == 0);
    int nc = ace_autotune_compile_candidates(dev, _ace_get_at_tunable_scale(),
                                             64, cc, 16);
    unsigned int knobs = dev->backend ? dev->backend->ops.compile_knobs : 0u;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    ace_device_profile_t prof;
    ACE_TEST_CHECK(ace_device_profile_get(dev, &prof) == 1);
    if (p.type == ACE_DEVICE_CPU || knobs == 0) {
        ACE_TEST_CHECK(nc == 0);
    } else {
        ACE_TEST_CHECK_MSG(nc > 0, "tunable kernel produced no compile candidates");
    }
    for (int i = 0; i < nc; i++) {
        ACE_TEST_CHECK(cc[i].block == 64);
        const ace_compile_config_t* c = &cc[i].config;
        if (c->tile_size) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_TILE) != 0);
        if (c->unroll) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_UNROLL) != 0);
        if (c->fast_math) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_FAST_MATH) != 0);
        if (c->max_threads) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MAX_THREADS) != 0);
        if (c->max_regs) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MAX_REGS) != 0);
        if (c->opt_level) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_OPT_LEVEL) != 0);
        if (c->min_blocks_per_cu) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MIN_BLOCKS) != 0);
        if (c->shared_carveout) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_CARVEOUT) != 0);
        /* 内核未引用 ACE_UNROLL：不生成无效展开变体 */
        ACE_TEST_CHECK_MSG(c->unroll == 0, "unused ACE_UNROLL variant generated");
        ACE_TEST_CHECK_MSG(c->shared_carveout == 0,
                           "carveout variant generated for non-block kernel");
    }

    /* 块级 tunable 内核：允许 carveout 候选，且候选值合法 */
    ace_autotune_choice_t bc[16];
    int nbc = ace_autotune_compile_candidates(dev, _ace_get_at_tunable_block(), 64, bc, 16);
    if (p.type != ACE_DEVICE_CPU && knobs != 0)
        ACE_TEST_CHECK_MSG(nbc > 0, "block kernel produced no compile candidates");
    int saw_carveout = 0;
    for (int i = 0; i < nbc; i++) {
        ACE_TEST_CHECK(bc[i].block == 64);
        const ace_compile_config_t* c = &bc[i].config;
        if (c->shared_carveout) {
            ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_CARVEOUT) != 0);
            ACE_TEST_CHECK(c->shared_carveout >= 1 && c->shared_carveout <= 100);
            saw_carveout = 1;
        }
        if (c->min_blocks_per_cu) ACE_TEST_CHECK((knobs & ACE_COMPILE_KNOB_MIN_BLOCKS) != 0);
    }
    if (knobs & ACE_COMPILE_KNOB_CARVEOUT)
        ACE_TEST_CHECK_MSG(saw_carveout, "carveout knob declared but no candidate generated");
    int saw_min_blocks = 0;
    for (int i = 0; i < nbc; i++)
        if (bc[i].config.min_blocks_per_cu > 0) saw_min_blocks = 1;
    if ((knobs & ACE_COMPILE_KNOB_MIN_BLOCKS) && prof.threads_per_cu >= 2 * 64)
        ACE_TEST_CHECK_MSG(saw_min_blocks,
                           "min_blocks knob declared but no candidate generated");

    /* 自动块候选不得越过 ACE_SHARED 字面量容量（baseline 首项除外）：
     * 该内核声明 work[64]，试验块 >64 会越界访问共享内存。 */
    ace_autotune_choice_t ac[16];
    int nac = ace_autotune_candidates(dev, _ace_get_at_tunable_block(), 8192, ac, 16);
    ACE_TEST_CHECK(nac >= 1);
    for (int i = 1; i < nac; i++)
        ACE_TEST_CHECK_MSG(ac[i].block <= 64,
                           "candidate block %zu exceeds ACE_SHARED capacity 64", ac[i].block);

    /* 单元模式环境 ACE_AUTOTUNE=0：固定几何路径必须零介入 */
    ace_launch_config_t lc = ace_launch_1d(4096, 64);
    ACE_TEST_CHECK(ace_autotune_resolve_compile(dev, _ace_get_at_tunable_scale(),
                                                ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32,
                                                &lc, NULL, NULL, 0) == NULL);
    return ACE_TEST_PASS;
}

/* 全后端验证：固定几何编译候选必须可编译、可启动，且在该参数化内核上
 * 逐位一致。这里直接使用内部测量会话（不依赖 ACE_AUTOTUNE 开关），
 * 覆盖 tile=4..128 以及后端声明的其它编译字段。 */
static int case_compile_candidate_bitexact(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 1024;
    ace_kernel_t k = _ace_get_at_tunable_scale();
    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));

    ace_autotune_choice_t cands[16];
    int nc = ace_autotune_compile_candidates(dev, k, 64, cands, 16);
    if (nc <= 0) { acc_free(&a); return ACE_TEST_PASS; }

    ace_launch_config_t lc = ace_launch_1d((size_t)n, 64);
    ace_autotune_choice_t base = { 64, ace_compile_default() };
    ace_autotune_session_t* s = ace_autotune_session_create_geom(
        dev, k, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32, &lc,
        a.args, a.sizes, 4, &base);
    ACE_TEST_CHECK_MSG(s != NULL, "geom session create failed");
    double base_us = 0.0;
    ACE_TEST_CHECK(ace_autotune_session_baseline(s, 2, &base_us) == ACE_OK);
    ACE_TEST_CHECK(base_us > 0.0);
    for (int i = 0; i < nc; i++) {
        double us = 0.0, gain = 0.0;
        int exact = -1;
        ace_error_t err = ace_autotune_session_measure(s, &cands[i], 2, &us, &exact, &gain);
        if (err != ACE_OK) {
            ace_test_failf(__FILE__, __LINE__,
                           "candidate %d (tile=%d unroll=%d fm=%d) failed on %s: err=%d",
                           i, cands[i].config.tile_size, cands[i].config.unroll,
                           cands[i].config.fast_math, "device", (int)err);
            ace_autotune_session_destroy(s);
            acc_free(&a);
            return ACE_TEST_FAIL;
        }
        if (exact != 1) {
            ace_test_failf(__FILE__, __LINE__,
                           "candidate %d (tile=%d unroll=%d fm=%d) not bit-exact",
                           i, cands[i].config.tile_size, cands[i].config.unroll,
                           cands[i].config.fast_math);
            ace_autotune_session_destroy(s);
            acc_free(&a);
            return ACE_TEST_FAIL;
        }
    }
    ace_autotune_session_destroy(s);
    acc_free(&a);

    /* 块级 tunable 内核：carveout/min_blocks 候选必须可编译、可启动且逐位一致 */
    ace_kernel_t bk = _ace_get_at_tunable_block();
    int bn = 1024;
    ace_buffer_t bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)bn * sizeof(float), &bout) == ACE_OK);
    float* zeros = (float*)calloc((size_t)bn, sizeof(float));
    ACE_TEST_CHECK(zeros != NULL);
    ACE_TEST_CHECK(ace_buffer_write(bout, zeros, (size_t)bn * sizeof(float)) == ACE_OK);
    free(zeros);
    void* bargs[2] = { &bn, bout };
    size_t bsizes[2] = { sizeof(int), ACE_ARG_BUFFER };
    ace_autotune_choice_t bcands[16];
    int nbc = ace_autotune_compile_candidates(dev, bk, 64, bcands, 16);
    if (nbc > 0) {
        ace_launch_config_t blc = ace_launch_1d((size_t)bn, 64);
        ace_autotune_choice_t bbase = { 64, ace_compile_default() };
        ace_autotune_session_t* bs = ace_autotune_session_create_geom(
            dev, bk, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32, &blc,
            bargs, bsizes, 2, &bbase);
        ACE_TEST_CHECK_MSG(bs != NULL, "block geom session create failed");
        double bus = 0.0;
        ACE_TEST_CHECK(ace_autotune_session_baseline(bs, 2, &bus) == ACE_OK);
        for (int i = 0; i < nbc; i++) {
            double us = 0.0, gain = 0.0;
            int exact = -1;
            ace_error_t err = ace_autotune_session_measure(bs, &bcands[i], 2,
                                                           &us, &exact, &gain);
            if (err != ACE_OK) {
                ace_test_failf(__FILE__, __LINE__,
                               "block candidate %d (tile=%d mb=%d carve=%d) failed: err=%d",
                               i, bcands[i].config.tile_size,
                               bcands[i].config.min_blocks_per_cu,
                               bcands[i].config.shared_carveout, (int)err);
                ace_autotune_session_destroy(bs);
                ace_buffer_free(bout);
                return ACE_TEST_FAIL;
            }
            if (exact != 1) {
                ace_test_failf(__FILE__, __LINE__,
                               "block candidate %d not bit-exact", i);
                ace_autotune_session_destroy(bs);
                ace_buffer_free(bout);
                return ACE_TEST_FAIL;
            }
        }
        ace_autotune_session_destroy(bs);
    }
    ace_buffer_free(bout);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * online 模式测试（ACE_AUTOTUNE=1）
 * ============================================================================ */

static int case_offline_seed_first_call(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 8192;
    ace_kernel_t k = _ace_get_at_acc_scale();
    size_t bucket = ace_autotune_shape_bucket((size_t)n);
    ace_launch_config_t h = ace_device_auto_launch_1d(dev, k, (size_t)n);
    size_t seed_block = find_alt_block(dev, k, (size_t)n, h.block[0]);

    char path[160];
    snprintf(path, sizeof(path), "test_autotune_seed_%p.tbl", (void*)dev);
    ace_autotune_record_t row;
    memset(&row, 0, sizeof(row));
    snprintf(row.kernel_name, sizeof(row.kernel_name), "%s", "at_acc_scale");
    row.kernel_hash = ace_autotune_kernel_hash(k);
    row.dtype = ACE_DTYPE_FLOAT32;
    row.dtype2 = ACE_DTYPE_FLOAT32;
    row.bucket = (unsigned long long)bucket;
    row.shape_n = (size_t)n;
    row.choice.block = seed_block;
    row.choice.config = ace_compile_default();
    row.gain_pct = 10.0;
    row.bit_exact = 1;
    ACE_TEST_CHECK(ace_autotune_write_table(path, dev, &row, 1, 0) == 1);
    setenv("ACE_AUTOTUNE_TABLE", path, 1);

    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(tune_on_profile, ACE_PROFILE_HOST, NULL);
    for (int i = 0; i < 5; i++) {
        ACE_TEST_CHECK(ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n,
                                         a.args, a.sizes, 4) == ACE_OK);
        /* 若 seed 行本身等价于启发式，后续仍应稳定使用同一个块尺寸 */
    }
    ace_kernel_profile_set(NULL, 0, NULL);

    ACE_TEST_CHECK(g_probe.count == 5); /* 只有真实启动进入剖析回调 */
    ACE_TEST_CHECK_MSG(g_probe.first_block == seed_block && g_probe.last_block == seed_block,
                       "seed first_block=%zu last_block=%zu expected seed_block=%zu",
                       g_probe.first_block, g_probe.last_block, seed_block);

    size_t bytes = (size_t)n * sizeof(float);
    float* after = (float*)malloc(bytes);
    ACE_TEST_CHECK(after != NULL);
    ace_buffer_read(a.out, after, bytes);
    for (int i = 0; i < n; i++) {
        float want = 100.0f + 5.0f * a.alpha * (float)(i % 31);
        ACE_TEST_NEAR(after[i], want, 1e-4f);
    }
    free(after);
    acc_free(&a);
    remove(path);
    return ACE_TEST_PASS;
}

static int case_hotspot_trigger_and_caller_semantics(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 16384;
    ace_kernel_t k = _ace_get_at_hot_acc();
    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));
    size_t bytes = (size_t)n * sizeof(float);
    float* before = (float*)malloc(bytes);
    float* after = (float*)malloc(bytes);
    ACE_TEST_CHECK(before && after);
    ace_buffer_read(a.out, before, bytes);

    /* 冷调用期（ACE_AUTOTUNE_HOT 默认由 CTest 设为 4）保持启发式块尺寸 */
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(tune_on_profile, ACE_PROFILE_HOST, NULL);
    ace_launch_config_t h = ace_device_auto_launch_1d(dev, k, (size_t)n);
    for (int i = 0; i < 2; i++) {
        ACE_TEST_CHECK(ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n,
                                         a.args, a.sizes, 4) == ACE_OK);
        ACE_TEST_CHECK(g_probe.last_block == h.block[0]);
    }
    /* 继续触发热点与缓存命中，总数达到 10 次 */
    for (int i = 2; i < 10; i++) {
        ACE_TEST_CHECK(ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n,
                                         a.args, a.sizes, 4) == ACE_OK);
    }
    ace_kernel_profile_set(NULL, 0, NULL);

    /* 剖析回调次数 == 真实 invoke 次数（内部调优试验零剖析污染） */
    ACE_TEST_CHECK_MSG(g_probe.count == 10, "profile callbacks=%d expected 10", g_probe.count);

    /* 调用方缓冲严格每次真实启动只累加一次，调优试验未泄漏到调用方缓冲 */
    ace_buffer_read(a.out, after, bytes);
    for (int i = 0; i < n; i++) {
        float want = before[i] + 10.0f * a.alpha * (float)(i % 31);
        ACE_TEST_NEAR(after[i], want, 1e-3f);
    }
    free(before);
    free(after);
    acc_free(&a);
    return ACE_TEST_PASS;
}

static int case_explicit_config_wins(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 16384;
    ace_kernel_t k = _ace_get_at_acc_scale();
    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));

    /* 显式 launch 几何：连续 12 次均固定为显式 block=96 */
    ace_launch_config_t lc = ace_launch_1d((size_t)n, 96);
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(tune_on_profile, ACE_PROFILE_HOST, NULL);
    for (int i = 0; i < 12; i++) {
        ACE_TEST_CHECK(ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &lc,
                                         a.args, a.sizes, 4) == ACE_OK);
    }
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(g_probe.count == 12);
    ACE_TEST_CHECK(g_probe.first_block == 96 && g_probe.last_block == 96);
    ACE_TEST_CHECK(g_probe.block_changed == 0);

    /* 显式编译配置：模板 has_config 后 ace_autotune_resolve 原样返回启发式 */
    ace_compile_config_t cc = ace_compile_default();
    cc.unroll = 2;
    ACE_TEST_CHECK(ace_kernel_set_config(k, &cc) == ACE_OK);
    ace_launch_config_t h = ace_device_auto_launch_1d(dev, k, (size_t)n);
    ace_launch_config_t resolved = ace_autotune_resolve(dev, k, ACE_DTYPE_FLOAT32,
                                                        ACE_DTYPE_FLOAT32, (size_t)n, &h,
                                                        a.args, a.sizes, 4, NULL);
    ACE_TEST_CHECK(resolved.block[0] == h.block[0]);
    ACE_TEST_CHECK(ace_kernel_set_config(k, NULL) == ACE_OK); /* 恢复默认 */

    acc_free(&a);
    return ACE_TEST_PASS;
}

static int case_explicit_block_compile(ace_device_t dev, void* ud) {
    (void)ud;
    const int n = 4096;
    ace_kernel_t k = _ace_get_at_tunable_scale();
    acc_args_t a;
    ACE_TEST_CHECK(acc_alloc(dev, &a, n));

    /* 显式 block（agServe 风格 MakeLaunch1D）：框架只自适配编译配置，
     * 绝不改动调用方给定的块几何；调优试验不经剖析回调、不污染缓冲。 */
    ace_launch_config_t lc = ace_launch_1d((size_t)n, 64);
    memset(&g_probe, 0, sizeof(g_probe));
    ace_kernel_profile_set(tune_on_profile, ACE_PROFILE_HOST, NULL);
    for (int i = 0; i < 12; i++) {
        ACE_TEST_CHECK(ace_kernel_launch(dev, k, ACE_DTYPE_FLOAT32, &lc,
                                         a.args, a.sizes, 4) == ACE_OK);
    }
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK_MSG(g_probe.count == 12, "profile callbacks=%d expected 12",
                       g_probe.count);
    ACE_TEST_CHECK(g_probe.first_block == 64 && g_probe.last_block == 64);
    ACE_TEST_CHECK(g_probe.block_changed == 0);

    size_t bytes = (size_t)n * sizeof(float);
    float* after = (float*)malloc(bytes);
    ACE_TEST_CHECK(after != NULL);
    ACE_TEST_CHECK(ace_buffer_read(a.out, after, bytes) == ACE_OK);
    for (int i = 0; i < n; i++) {
        float want = (float)(i % 31) * a.alpha;
        ACE_TEST_NEAR(after[i], want, 1e-4f);
    }
    free(after);

    /* 显式编译配置（模板级）始终优先：固定几何解析不得覆盖 */
    ace_compile_config_t cc = ace_compile_default();
    cc.unroll = 2;
    ACE_TEST_CHECK(ace_kernel_set_config(k, &cc) == ACE_OK);
    const ace_compile_config_t* tuned = ace_autotune_resolve_compile(
        dev, k, ACE_DTYPE_FLOAT32, ACE_DTYPE_FLOAT32, &lc, a.args, a.sizes, 4);
    ACE_TEST_CHECK(tuned == NULL);
    ACE_TEST_CHECK(ace_kernel_set_config(k, NULL) == ACE_OK);

    acc_free(&a);
    return ACE_TEST_PASS;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "unit";
    if (strcmp(mode, "online") == 0) {
        ace_test_case_t cases[] = {
            { "offline_seed_first_call", case_offline_seed_first_call, NULL },
            { "hotspot_trigger_semantics", case_hotspot_trigger_and_caller_semantics, NULL },
            { "explicit_config_wins", case_explicit_config_wins, NULL },
            { "explicit_block_compile", case_explicit_block_compile, NULL },
        };
        return ace_test_run_devices("AutotuneOnline", cases, sizeof(cases) / sizeof(cases[0]));
    }

    ace_test_case_t unit_once[] = {
        { "shape_bucket", case_shape_bucket, NULL },
    };
    ace_test_case_t unit_dev[] = {
        { "candidates", case_candidates, NULL },
        { "session_isolation_bitexact", case_session_isolation, NULL },
        { "bitexact_negative_gate", case_bitexact_negative_gate, NULL },
        { "default_off_no_tuning", case_default_off_no_tuning, NULL },
        { "tunable_knobs", case_tunable_knobs, NULL },
        { "compile_candidate_bitexact", case_compile_candidate_bitexact, NULL },
    };
    int rc = ace_test_run_once("AutotuneUnitOnce", unit_once,
                              sizeof(unit_once) / sizeof(unit_once[0]));
    /* 表守卫测试用固定设备 CPU，确保 loaded 计数断言不受跨设备种子缓存影响 */
    ace_device_t cpu = NULL;
    if (ace_device_get(ACE_DEVICE_CPU, 0, &cpu) == ACE_OK && cpu) {
        g_table_dev = cpu;
        ace_test_case_t tbl_case[] = { { "table_guard_seeds", case_table_guard_and_seeds, NULL } };
        if (ace_test_run_once("AutotuneTableGuard", tbl_case, 1) != 0) rc = 1;
        g_table_dev = NULL;
        ace_device_release(cpu);
    } else {
        rc = 1;
    }
    if (ace_test_run_devices("AutotuneUnitDevices", unit_dev,
                             sizeof(unit_dev) / sizeof(unit_dev[0])) != 0) rc = 1;
    (void)argc;
    return rc;
}
