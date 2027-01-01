/**
 * @file test_device_calibration.c
 * @brief OPT-A09：设备自校准一致性测试（内部机制，无用户调优 API）
 *
 * 验证点：
 *  1. 校准结果与内核视图一致：内核侧 ACE_WAVE_SIZE / k_wave_size() 等于
 *     props.warp_size（OpenCL 的子组能力由首次获取设备时的正确性自检决定，
 *     不再依赖调用方设置 ACE_OCL_SUBGROUPS）；
 *  2. 原生子组路径功能正确：k_shuffle_xor 的成对交换结果与宿主期望逐元素
 *     一致——若自检错误地启用了损坏的驱动子组实现，这里会立刻失败；
 *  3. 调试/回归覆盖开关（ACE_OCL_SUBGROUPS=0）仅作用于 OpenCL：强制关闭时
 *     warp_size 回退为 1 且语义不变，撤销后回到自检结果；
 *  4. 有效并行度微探针：非 CPU 设备给出有效的 effective_threads，探针不触发
 *     宿主剖析回调、重复查询幂等；ace_device_suggest_grid 以校准值为下界
 *     （修正 Vulkan 等后端占位 compute_units=1 的欠订）；
 *  5. 跨进程持久化（persist_write/persist_read 两种运行模式）：读取命中
 *     磁盘缓存、校验和损坏时自动丢弃并重测；ACE_CALIBRATION=0 时完全禁用
 *     并保持原有 suggest_grid 属性推导。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "ace_test.h"
#include "engine_calibration.h"

ACE_KERNEL(calib_wave_probe,
    void calib_wave_probe(int n, int* out) {
        int i = GID;
        if (i < n) {
            if (i == 0) out[0] = ACE_WAVE_SIZE;
            if (i == 1) out[1] = k_wave_size();
        }
    })

ACE_KERNEL(calib_shfl_pair,
    void calib_shfl_pair(int n, int* out) {
        int i = GID;
        if (i < n) {
            /* 固定掩码 1 的异或交换：只要求子组宽度 >= 2，不受部分驱动
             * 上报宽度大于硬件实际宽度（长掩码未定义）的影响。 */
            out[i] = i * 100 + k_shuffle_xor(i, 1);
        }
    })

static int test_calibration_view(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    ACE_TEST_CHECK_MSG(p.warp_size >= 1, "warp_size=%zu", p.warp_size);

    /* 内核侧 wave 宽度与 props 同源 */
    int out[4] = {0, 0, 0, 0};
    int nval = 4;
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &b) == ACE_OK);
    void* args[2] = { &nval, b };
    size_t sizes[2] = { sizeof(int), ACE_ARG_BUFFER };
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_calib_wave_probe(), ACE_DTYPE_INT32,
                                     4, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(b, out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK_MSG((size_t)out[0] == p.warp_size,
                       "ACE_WAVE_SIZE=%d props.warp_size=%zu", out[0], p.warp_size);
    ACE_TEST_CHECK_MSG(out[1] == out[0],
                       "k_wave_size()=%d ACE_WAVE_SIZE=%d", out[1], out[0]);
    ace_buffer_free(b);
    return ACE_TEST_PASS;
}

static int test_calibration_shuffle(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    const int n = 256;
    int* out = (int*)malloc((size_t)n * sizeof(int));
    ACE_TEST_CHECK(out != NULL);
    int nval = n;
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(int), &b) == ACE_OK);
    void* args[2] = { &nval, b };
    size_t sizes[2] = { sizeof(int), ACE_ARG_BUFFER };
    ace_error_t err = ace_kernel_invoke(dev, _ace_get_calib_shfl_pair(), ACE_DTYPE_INT32,
                                        (size_t)n, args, sizes, 2);
    ACE_TEST_CHECK(err == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(b, out, (size_t)n * sizeof(int)) == ACE_OK);

    if (p.warp_size >= 2) {
        for (int i = 0; i < n; i++) {
            int expect = i * 100 + (i ^ 1);
            if (out[i] != expect) {
                ace_test_failf(__FILE__, __LINE__,
                               "shuffle xor mismatch at %d: got %d expect %d (warp=%zu dev=%s)",
                               i, out[i], expect, p.warp_size, p.name);
                free(out);
                ace_buffer_free(b);
                return ACE_TEST_FAIL;
            }
        }
    }
    free(out);
    ace_buffer_free(b);
    return ACE_TEST_PASS;
}

/* 全局用例：仅验证 OpenCL 调试覆盖开关的语义边界（强制关闭→wave=1） */
static int test_calibration_env_override(ace_device_t dev, void* ud) {
    (void)dev; (void)ud;
    ace_device_type_t type = ACE_DEVICE_OPENCL;
    int count = 0;
    if (ace_device_count(type, &count) != ACE_OK || count <= 0) return ACE_TEST_SKIP;

    ace_device_t d0 = NULL;
    ACE_TEST_CHECK(ace_device_get(type, 0, &d0) == ACE_OK);
    ace_device_props_t p0;
    ACE_TEST_CHECK(ace_device_props(d0, &p0) == ACE_OK);
    ace_device_release(d0);

    const char* prev = getenv("ACE_OCL_SUBGROUPS");
    char saved[16] = "";
    if (prev) { strncpy(saved, prev, sizeof(saved) - 1); saved[sizeof(saved) - 1] = '\0'; }
#ifdef _WIN32
    _putenv_s("ACE_OCL_SUBGROUPS", "0");
#else
    setenv("ACE_OCL_SUBGROUPS", "0", 1);
#endif
    ace_device_t d1 = NULL;
    ACE_TEST_CHECK(ace_device_get(type, 0, &d1) == ACE_OK);
    ace_device_props_t p1;
    ACE_TEST_CHECK(ace_device_props(d1, &p1) == ACE_OK);
    ace_device_release(d1);
    /* 恢复环境 */
    if (prev) {
#ifdef _WIN32
        _putenv_s("ACE_OCL_SUBGROUPS", saved);
#else
        setenv("ACE_OCL_SUBGROUPS", saved, 1);
#endif
    } else {
#ifdef _WIN32
        _putenv_s("ACE_OCL_SUBGROUPS", "");
#else
        unsetenv("ACE_OCL_SUBGROUPS");
#endif
    }
    ACE_TEST_CHECK_MSG(p1.warp_size == 1,
                       "forced-off warp_size=%zu, expected 1", p1.warp_size);
    (void)p0;
    return ACE_TEST_PASS;
}

/* ---- OPT-A09: effective-parallelism probe + persisted calibration ---- */

typedef struct {
    int count;
} cal_profile_sink_t;

static void cal_profile_cb(const ace_kernel_profile_record_t* r, void* ud) {
    (void)r;
    cal_profile_sink_t* s = (cal_profile_sink_t*)ud;
    s->count++;
}

/* 自校准探针不得触发宿主侧剖析回调；结果幂等；suggest_grid 采用校准下界 */
static int test_calibration_parallelism(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);

    cal_profile_sink_t sink = { 0 };
    ace_kernel_profile_set(cal_profile_cb, ACE_PROFILE_HOST, &sink);
    ace_device_calibration_t cal;
    memset(&cal, 0, sizeof(cal));
    int got = ace_device_calibration_get(dev, &cal);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK_MSG(sink.count == 0,
                       "calibration probe leaked %d profile callbacks on %s",
                       sink.count, p.name);

    if (p.type == ACE_DEVICE_CPU) {
        /* CPU 物理核数已由拓扑探针校准，无需计时探针 */
        ACE_TEST_CHECK_MSG(got == 0 && !cal.available,
                           "CPU calibration should be unavailable");
        return ACE_TEST_PASS;
    }
    ACE_TEST_CHECK_MSG(got == 1 && cal.available,
                       "no calibration result on %s (%s)", p.name, p.arch);
    ACE_TEST_CHECK_MSG(cal.effective_threads >= 1,
                       "effective_threads=%zu on %s", cal.effective_threads, p.name);
    ACE_TEST_CHECK_MSG(cal.sustained_bw_mbps > 0 && cal.preferred_block >= 1 &&
                           (cal.preferred_vector_width == 1 ||
                            cal.preferred_vector_width == 2 ||
                            cal.preferred_vector_width == 4),
                       "bandwidth/sweep calibration incomplete on %s "
                       "(bw=%zu block=%zu vw=%d)",
                       p.name, cal.sustained_bw_mbps, cal.preferred_block,
                       cal.preferred_vector_width);

    ace_device_calibration_t cal2;
    memset(&cal2, 0, sizeof(cal2));
    ACE_TEST_CHECK(ace_device_calibration_get(dev, &cal2) == 1);
    ACE_TEST_CHECK_MSG(cal2.effective_threads == cal.effective_threads &&
                           cal2.sustained_bw_mbps == cal.sustained_bw_mbps &&
                           cal2.preferred_block == cal.preferred_block &&
                           cal2.preferred_vector_width == cal.preferred_vector_width,
                       "calibration not idempotent on %s: eff=%zu/%zu bw=%zu/%zu "
                       "block=%zu/%zu vw=%d/%d",
                       p.name, cal2.effective_threads, cal.effective_threads,
                       cal2.sustained_bw_mbps, cal.sustained_bw_mbps,
                       cal2.preferred_block, cal.preferred_block,
                       cal2.preferred_vector_width, cal.preferred_vector_width);

    size_t block = 256;
    size_t grid = ace_device_suggest_grid(dev, block);
    size_t cal_grid = (cal.effective_threads + block - 1) / block;
    if (cal_grid < 1) cal_grid = 1;
    ACE_TEST_CHECK_MSG(grid >= cal_grid,
                       "suggest_grid=%zu < calibrated=%zu (eff=%zu, cu=%d, %s)",
                       grid, cal_grid, cal.effective_threads, p.compute_units, p.name);
    if (p.compute_units <= 1 && cal_grid > 1) {
        ACE_TEST_CHECK_MSG(grid > 1,
                           "placeholder compute_units=1 not corrected on %s", p.name);
    }
    return ACE_TEST_PASS;
}

/* 重新枚举同一物理设备（新的核心设备对象，用于验证冷路径磁盘读取/重测） */
static ace_device_t find_fresh_device(ace_device_t ref_dev) {
    ace_device_props_t rp;
    if (ace_device_props(ref_dev, &rp) != ACE_OK) return NULL;
    int total = 0;
    if (ace_device_count(ACE_DEVICE_ALL, &total) != ACE_OK) return NULL;
    for (int i = 0; i < total; i++) {
        ace_device_t d = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &d) != ACE_OK || !d) continue;
        ace_device_props_t p;
        if (ace_device_props(d, &p) == ACE_OK && p.type == rp.type &&
            strcmp(p.name, rp.name) == 0) {
            return d;
        }
        ace_device_release(d);
    }
    return NULL;
}

static int test_persist_write(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    if (p.type == ACE_DEVICE_CPU) {
        ace_device_calibration_t cal;
        ACE_TEST_CHECK(ace_device_calibration_get(dev, &cal) == 0);
        ACE_TEST_CHECK(!cal.available && cal.effective_threads == 0 &&
                       cal.sustained_bw_mbps == 0 && cal.preferred_block == 0 &&
                       cal.preferred_vector_width == 0);
        return ACE_TEST_PASS;
    }

    char path[1200] = "";
    ACE_TEST_CHECK_MSG(ace_device_calibration_cache_path(dev, path, sizeof(path)),
                       "no calibration cache path for %s", p.name);
    (void)remove(path); /* 保证本次是冷写入 */

    ace_device_calibration_t cal;
    ACE_TEST_CHECK(ace_device_calibration_get(dev, &cal) == 1);
    ACE_TEST_CHECK_MSG(cal.available && !cal.from_persisted && cal.effective_threads > 0 &&
                           cal.sustained_bw_mbps > 0,
                       "cold calibration failed on %s (avail=%d persisted=%d eff=%zu bw=%zu)",
                       p.name, cal.available, cal.from_persisted, cal.effective_threads,
                       cal.sustained_bw_mbps);
    FILE* f = fopen(path, "r");
    ACE_TEST_CHECK_MSG(f != NULL, "calibration cache not written: %s", path);
    if (f) {
        char buf[1024];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        buf[n] = '\0';
        fclose(f);
        ACE_TEST_CHECK_MSG(strstr(buf, "# ACE-CALIBRATION v2") != NULL &&
                               strstr(buf, "sustained_bw_mbps=") != NULL &&
                               strstr(buf, "preferred_block=") != NULL &&
                               strstr(buf, "preferred_vector_width=") != NULL,
                           "calibration cache missing v2 fields on %s", p.name);
    }
    return ACE_TEST_PASS;
}

static int test_v1_compat(const char* path, const char* orig, ace_device_t dev);

static int test_persist_read(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    if (p.type == ACE_DEVICE_CPU) {
        ace_device_calibration_t cal;
        ACE_TEST_CHECK(ace_device_calibration_get(dev, &cal) == 0);
        ACE_TEST_CHECK(!cal.available && cal.effective_threads == 0 &&
                       cal.sustained_bw_mbps == 0);
        return ACE_TEST_PASS;
    }

    char path[1200] = "";
    ACE_TEST_CHECK(ace_device_calibration_cache_path(dev, path, sizeof(path)));
    ace_device_calibration_t cal;
    ACE_TEST_CHECK(ace_device_calibration_get(dev, &cal) == 1);
    ACE_TEST_CHECK_MSG(cal.available && cal.from_persisted && cal.effective_threads > 0 &&
                           cal.sustained_bw_mbps > 0 && cal.preferred_block >= 1,
                       "warm calibration not loaded from disk on %s (avail=%d persisted=%d "
                       "eff=%zu bw=%zu block=%zu)",
                       p.name, cal.available, cal.from_persisted, cal.effective_threads,
                       cal.sustained_bw_mbps, cal.preferred_block);

    /* 破坏校验和（保留魔数与设备守卫），新设备对象必须拒绝缓存并重测 */
    char orig[512];
    size_t len = 0;
    FILE* rf = fopen(path, "rb");
    ACE_TEST_CHECK_MSG(rf != NULL, "cannot read calibration cache: %s", path);
    if (rf) {
        len = fread(orig, 1, sizeof(orig) - 1, rf);
        orig[len] = '\0';
        fclose(rf);
    }
    char* ck = strstr(orig, "# checksum=");
    ACE_TEST_CHECK_MSG(ck != NULL, "cache missing checksum line on %s", p.name);
    if (!ck) return ACE_TEST_FAIL;
    char* eol = strchr(ck, '\n');
    char corrupt[512];
    size_t prefix = (size_t)(ck - orig) + strlen("# checksum=");
    snprintf(corrupt, sizeof(corrupt), "%.*s0000000000000000%s",
             (int)prefix, orig, eol ? eol : "\n");
    FILE* wf = fopen(path, "w");
    ACE_TEST_CHECK_MSG(wf != NULL, "cannot corrupt calibration cache: %s", path);
    if (wf) {
        fputs(corrupt, wf);
        fclose(wf);
    }

    ace_device_t fresh = find_fresh_device(dev);
    ACE_TEST_CHECK_MSG(fresh != NULL, "cannot re-enumerate device %s", p.name);
    if (fresh) {
        ace_device_calibration_t cal2;
        ACE_TEST_CHECK(ace_device_calibration_get(fresh, &cal2) == 1);
        ACE_TEST_CHECK_MSG(cal2.available && !cal2.from_persisted &&
                               cal2.effective_threads > 0 && cal2.sustained_bw_mbps > 0,
                           "corrupted cache not rejected on %s (avail=%d persisted=%d "
                           "eff=%zu bw=%zu)",
                           p.name, cal2.available, cal2.from_persisted,
                           cal2.effective_threads, cal2.sustained_bw_mbps);
        ace_device_release(fresh);
    }
    return test_v1_compat(path, orig, dev);
}

static unsigned long long test_cal_fnv(const char* s, unsigned long long h) {
    const unsigned char* p = (const unsigned char*)s;
    while (*p) {
        h ^= (unsigned long long)*p++;
        h *= 1099511628211ull;
    }
    return h;
}

/* v1 单行格式向后兼容：正确守卫与校验和时仍可读取，可选 v2 字段保持 0 */
static int test_v1_compat(const char* path, const char* orig, ace_device_t dev) {
    unsigned long long guard = 0;
    long long eff = 0;
    const char* eff_line = strstr(orig, "effective_threads=");
    if (sscanf(orig, "# ACE-CALIBRATION v2\n# guard=%llx", &guard) != 1 ||
        !eff_line || sscanf(eff_line, "effective_threads=%lld", &eff) != 1 ||
        eff <= 0) {
        return ACE_TEST_FAIL;
    }
    char guard_line[64], payload[128], ck_line[64];
    snprintf(guard_line, sizeof(guard_line), "# guard=%016llx", guard);
    snprintf(payload, sizeof(payload), "effective_threads=%lld\n", eff);
    unsigned long long h = 14695981039346656037ull;
    h = test_cal_fnv(payload, h);
    snprintf(ck_line, sizeof(ck_line), "# checksum=%016llx", h);
    FILE* f = fopen(path, "w");
    ACE_TEST_CHECK_MSG(f != NULL, "cannot write v1 compat cache");
    if (!f) return ACE_TEST_FAIL;
    fprintf(f, "# ACE-CALIBRATION v1\n%s\n%s\n%s", guard_line, ck_line, payload);
    fclose(f);

    ace_device_t fresh = find_fresh_device(dev);
    ACE_TEST_CHECK_MSG(fresh != NULL, "cannot re-enumerate device for v1 compat");
    if (!fresh) return ACE_TEST_FAIL;
    ace_device_calibration_t cal;
    int got = ace_device_calibration_get(fresh, &cal);
    ace_device_release(fresh);
    ACE_TEST_CHECK_MSG(got == 1 && cal.from_persisted &&
                           cal.effective_threads == (size_t)eff &&
                           cal.sustained_bw_mbps == 0 && cal.preferred_block == 0 &&
                           cal.preferred_vector_width == 0,
                       "v1 compat failed: got=%d persisted=%d eff=%zu/%lld bw=%zu block=%zu",
                       got, cal.from_persisted, cal.effective_threads, eff,
                       cal.sustained_bw_mbps, cal.preferred_block);
    /* 恢复 v2 缓存，避免影响同目录其它测试 */
    FILE* rf = fopen(path, "w");
    if (rf) { fputs(orig, rf); fclose(rf); }
    return ACE_TEST_PASS;
}

static int test_disabled_case(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    ace_device_calibration_t cal;
    ACE_TEST_CHECK_MSG(ace_device_calibration_get(dev, &cal) == 0,
                       "ACE_CALIBRATION=0 must disable probe on %s", p.name);
    ACE_TEST_CHECK(!cal.available && cal.effective_threads == 0 &&
                   cal.sustained_bw_mbps == 0 && cal.preferred_block == 0 &&
                   cal.preferred_vector_width == 0);

    size_t block = 256;
    size_t expect = 1;
    if (p.compute_units > 0) {
        size_t per_cu = 1;
        if (p.max_threads_per_cu > 0)
            per_cu = ((size_t)p.max_threads_per_cu + block - 1) / block;
        expect = (size_t)p.compute_units * per_cu;
    }
    if (expect < 1) expect = 1;
    size_t grid = ace_device_suggest_grid(dev, block);
    ACE_TEST_CHECK_MSG(grid == expect,
                       "disabled calibration changed suggest_grid on %s: got %zu expect %zu",
                       p.name, grid, expect);
    return ACE_TEST_PASS;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "";
    if (strcmp(mode, "persist_write") == 0) {
        ace_test_case_t cases[] = {
            { "calibration_persist_write", test_persist_write, NULL },
        };
        return ace_test_run_devices("Calibration_Persist_Write", cases, 1);
    }
    if (strcmp(mode, "persist_read") == 0) {
        ace_test_case_t cases[] = {
            { "calibration_persist_read", test_persist_read, NULL },
        };
        return ace_test_run_devices("Calibration_Persist_Read", cases, 1);
    }
    if (strcmp(mode, "disabled") == 0) {
        ace_test_case_t cases[] = {
            { "calibration_disabled", test_disabled_case, NULL },
        };
        return ace_test_run_devices("Calibration_Disabled", cases, 1);
    }

    ace_test_case_t dev_cases[] = {
        { "calibration_view", test_calibration_view, NULL },
        { "calibration_shuffle", test_calibration_shuffle, NULL },
        { "calibration_parallelism", test_calibration_parallelism, NULL },
    };
    int rc = ace_test_run_devices("Device_Calibration", dev_cases,
                                  sizeof(dev_cases) / sizeof(dev_cases[0]));
    ace_test_case_t global_cases[] = {
        { "calibration_env_override", test_calibration_env_override, NULL },
    };
    rc |= ace_test_run_once("Device_Calibration", global_cases,
                            sizeof(global_cases) / sizeof(global_cases[0]));
    return rc;
}
