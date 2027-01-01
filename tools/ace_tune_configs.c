/**
 * @file ace_tune_configs.c
 * @brief OPT-A04 形状扫描校准工具（tune_rocblas 的 ACE 原生对应物）
 *
 * 对内置代表性内核做 (shape × launch/compile config) 扫描，用与 OPT-O12
 * 完全一致的私有缓冲测量会话与逐位一致门禁，产出带版本守卫的解表；
 * 解表可直接被 OPT-O12 通过 ACE_AUTOTUNE_TABLE 加载为离线种子。
 *
 * 用法示例：
 *   ace_tune_configs --device cuda:0 --out /tmp/ace_tuned.tbl \
 *                    --shapes 4096,16384,65536 --repeats 8
 *   ace_tune_configs --device cuda:0 --verify /tmp/ace_tuned.tbl
 *   ace_tune_configs --list-kernels
 *
 * 门禁：候选必须相对默认启发式增益 ≥ --min-gain（默认 3%）且输出逐位一致；
 * 守卫：表头含 ACE_VERSION + 后端/架构/设备/属性哈希，行含内核名+源码哈希，
 *       任一失配时 O12 自动回退启发式，绝不误用过期解。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
    #define strcasecmp _stricmp
#else
    #include <strings.h>
#endif
#include "ace.h"
#include "ace_runtime.h"
#include "engine_internal.h"
#include "engine_autotune.h"

static const char* ace_dev_type_name(ace_device_type_t t) {
    switch (t) {
        case ACE_DEVICE_CPU:    return "cpu";
        case ACE_DEVICE_CUDA:   return "cuda";
        case ACE_DEVICE_OPENCL: return "opencl";
        case ACE_DEVICE_VULKAN: return "vulkan";
        case ACE_DEVICE_HIP:    return "hip";
        case ACE_DEVICE_METAL:  return "metal";
        default:                return "all";
    }
}

/* ============================================================================
 * Calibration kernels (portable across CPU/CUDA/HIP/OpenCL/Vulkan)
 * ============================================================================ */

ACE_KERNEL(at_vec_scale,
    void at_vec_scale(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float(k_to_float(in[i]) * k_to_float(alpha));
    }
)

ACE_KERNEL(at_vec_axpy,
    void at_vec_axpy(int n, ACE_T alpha, const ACE_T* x, ACE_T* y) {
        int i = GID;
        if (i < n) {
            y[i] = k_from_float(k_to_float(alpha) * k_to_float(x[i]) + k_to_float(y[i]));
        }
    }
)

ACE_KERNEL(at_vec_loop,
    void at_vec_loop(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float acc = k_to_float(in[i]);
            float a = k_to_float(alpha);
            for (int r = 0; r < 16; r++) acc = acc * 1.00001f + a;
            out[i] = k_from_float(acc);
        }
    }
)

/* 固定写出 out[0..31]：块尺寸变化只改变内部并行归约方式，不改变输出区间；
 * 输入取 0.25 的整数倍，各桶累加值精确可表示，保证跨块尺寸逐位一致。 */
ACE_KERNEL(at_block_sum,
    void at_block_sum(int n, const ACE_T* in, ACE_T* out) {
        ACE_SHARED(float, work, 512);
        int tid = LID;
        for (int ob = BID; ob < 32; ob += NBLOCKS) {
            float s = 0.0f;
            for (int k = ob + tid * 32; k < n; k += BSIZE * 32) s += k_to_float(in[k]);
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

typedef struct {
    const char* name;
    ace_kernel_t (*get)(void);
    const char* desc;
} tune_kernel_t;

static const tune_kernel_t g_kernels[] = {
    { "at_vec_scale",  _ace_get_at_vec_scale,  "bandwidth-bound 1-in/1-out elementwise scale" },
    { "at_vec_axpy",   _ace_get_at_vec_axpy,   "1-in/1-inout saxpy" },
    { "at_vec_loop",   _ace_get_at_vec_loop,   "compile-config (ACE_UNROLL) sensitive loop" },
    { "at_block_sum",  _ace_get_at_block_sum,  "block-level reduction (BSIZE/barrier sensitive)" },
};
#define TUNE_KERNEL_COUNT ((int)(sizeof(g_kernels) / sizeof(g_kernels[0])))

/* ============================================================================
 * Shape argument marshalling
 * ============================================================================ */

typedef struct {
    ace_buffer_t bufs[4];
    void* args[8];
    size_t sizes[8];
    int nargs;
    int nbufs;
    int bn;          /* 标量参数常驻，避免指向已返回的栈帧 */
    float alpha;
} tune_args_t;

static void tune_args_free(tune_args_t* a) {
    for (int i = 0; i < a->nbufs; i++) ace_buffer_free(a->bufs[i]);
    memset(a, 0, sizeof(*a));
}

static int tune_args_init(tune_args_t* a, ace_device_t dev, int kid, size_t n,
                          ace_dtype_t dtype) {
    memset(a, 0, sizeof(*a));
    (void)dtype; /* 校准固定 float32 路径 */
    size_t bytes = n * sizeof(float);
    if (bytes == 0) return 0;

    float* host = (float*)malloc(bytes);
    if (!host) return 0;
    /* 简单确定性初值，保证不同 dtype 均可表示且无 NaN/Inf */
    for (size_t i = 0; i < n; i++) host[i] = (float)((i % 97) + 1) * 0.25f;

#define ARGS_CHECK(call) do { \
    ace_error_t _e = (call); \
    if (_e != ACE_OK) { \
        fprintf(stderr, "[ace_tune] arg setup failed at line %d: %s (%d)\n", \
                __LINE__, ace_error_string(_e), (int)_e); \
        goto fail; \
    } \
} while (0)

    a->bn = (int)n;
    a->alpha = 1.25f;
    if (kid == 3) { /* at_block_sum: n, in[n], out[32..]（out 预留 n 个槽位，足够） */
        ARGS_CHECK(ace_buffer_alloc(dev, bytes, &a->bufs[0]));
        ARGS_CHECK(ace_buffer_alloc(dev, bytes, &a->bufs[1]));
        ARGS_CHECK(ace_buffer_write(a->bufs[0], host, bytes));
        a->args[0] = &a->bn;     a->sizes[0] = sizeof(int);
        a->args[1] = a->bufs[0]; a->sizes[1] = ACE_ARG_BUFFER;
        a->args[2] = a->bufs[1]; a->sizes[2] = ACE_ARG_BUFFER;
        a->nargs = 3; a->nbufs = 2;
    } else if (kid == 1) { /* at_vec_axpy: n, alpha, x[n], y[n] */
        ARGS_CHECK(ace_buffer_alloc(dev, bytes, &a->bufs[0]));
        ARGS_CHECK(ace_buffer_alloc(dev, bytes, &a->bufs[1]));
        ARGS_CHECK(ace_buffer_write(a->bufs[0], host, bytes));
        ARGS_CHECK(ace_buffer_write(a->bufs[1], host, bytes));
        a->args[0] = &a->bn;     a->sizes[0] = sizeof(int);
        a->args[1] = &a->alpha;  a->sizes[1] = sizeof(float);
        a->args[2] = a->bufs[0]; a->sizes[2] = ACE_ARG_BUFFER;
        a->args[3] = a->bufs[1]; a->sizes[3] = ACE_ARG_BUFFER;
        a->nargs = 4; a->nbufs = 2;
    } else { /* at_vec_scale / at_vec_loop: n, alpha, in[n], out[n] */
        ARGS_CHECK(ace_buffer_alloc(dev, bytes, &a->bufs[0]));
        ARGS_CHECK(ace_buffer_alloc(dev, bytes, &a->bufs[1]));
        ARGS_CHECK(ace_buffer_write(a->bufs[0], host, bytes));
        a->args[0] = &a->bn;     a->sizes[0] = sizeof(int);
        a->args[1] = &a->alpha;  a->sizes[1] = sizeof(float);
        a->args[2] = a->bufs[0]; a->sizes[2] = ACE_ARG_BUFFER;
        a->args[3] = a->bufs[1]; a->sizes[3] = ACE_ARG_BUFFER;
        a->nargs = 4; a->nbufs = 2;
    }
#undef ARGS_CHECK
    free(host);
    return 1;
fail:
    free(host);
    tune_args_free(a);
    return 0;
}

/* ============================================================================
 * Device selection & shape/config parsing
 * ============================================================================ */

static ace_device_t select_device(const char* spec) {
    ace_device_type_t prefer[6] = {
        ACE_DEVICE_CUDA, ACE_DEVICE_HIP, ACE_DEVICE_VULKAN,
        ACE_DEVICE_OPENCL, ACE_DEVICE_CPU, ACE_DEVICE_ALL
    };
    ace_device_type_t type = ACE_DEVICE_ALL;
    int idx = 0;
    if (spec && spec[0]) {
        char tname[32];
        if (sscanf(spec, "%31[^:]:%d", tname, &idx) == 2) {
            /* explicit index */
        } else {
            snprintf(tname, sizeof(tname), "%s", spec);
            idx = 0;
        }
        for (int i = 0; i < (int)ACE_DEVICE_COUNT; i++) {
            if (strcasecmp(tname, ace_dev_type_name((ace_device_type_t)i)) == 0) {
                type = (ace_device_type_t)i;
                break;
            }
        }
        if (type == ACE_DEVICE_ALL) {
            /* 数字形式：--device 1 视为设备类型序号 */
            char* end = NULL;
            long v = strtol(spec, &end, 10);
            if (end && *end == '\0' && v >= 0 && v < (int)ACE_DEVICE_COUNT) {
                type = (ace_device_type_t)v;
                idx = 0;
            } else {
                fprintf(stderr, "[ace_tune] unknown device spec: %s\n", spec);
                return NULL;
            }
        }
    } else {
        /* 默认：优先第一台可用 GPU，否则 CPU */
        for (int i = 0; i < 4; i++) {
            int count = 0;
            if (ace_device_count(prefer[i], &count) == ACE_OK && count > 0) {
                type = prefer[i];
                break;
            }
        }
        if (type == ACE_DEVICE_ALL) type = ACE_DEVICE_CPU;
    }

    int count = 0;
    if (ace_device_count(type, &count) != ACE_OK || idx < 0 || idx >= count) {
        fprintf(stderr, "[ace_tune] device %s:%d unavailable\n",
                ace_dev_type_name(type), idx);
        return NULL;
    }
    ace_device_t dev = NULL;
    if (ace_device_get(type, idx, &dev) != ACE_OK) return NULL;
    return dev;
}

static int parse_shapes(const char* spec, size_t* out, int max_out) {
    if (!spec || !spec[0]) return 0;
    char* copy = strdup(spec);
    if (!copy) return 0;
    int n = 0;
    char* tok = strtok(copy, ",; ");
    while (tok && n < max_out) {
        char* end = NULL;
        unsigned long long v = strtoull(tok, &end, 10);
        if (!end || *end != '\0' || v == 0) { free(copy); return 0; }
        out[n++] = (size_t)v;
        tok = strtok(NULL, ",; ");
    }
    free(copy);
    return n;
}

static const int g_extra_unroll[] = {2, 4, 8};
#define MAX_CANDIDATES 48

static int build_candidates(ace_device_t dev, ace_kernel_t kernel, size_t n, int kid,
                            ace_autotune_choice_t* out) {
    ace_autotune_choice_t raw[MAX_CANDIDATES];
    int nraw = ace_autotune_candidates(dev, kernel, n, raw, MAX_CANDIDATES);
    int count = 0;
    for (int i = 0; i < nraw && count < MAX_CANDIDATES; i++) {
        size_t b = raw[i].block;
        if (kid == 3) {
            /* 共享内存数组 512 项且树形归约要求 2 的幂块尺寸 */
            if (b == 0 || b > 512 || (b & (b - 1)) != 0) continue;
        }
        out[count++] = raw[i];
    }
    if (count <= 0) return 0;
    int base_count = count;
    /* 附加编译配置变体（unroll / max_regs）：不支持的旋钮由后端忽略，
     * 数值变化由逐位一致门禁自动筛除。 */
    for (int i = 0; ace_autotune_supports_compile_cfg(dev) && i < base_count && i < 2; i++) {
        for (int u = 0; u < 3 && count < MAX_CANDIDATES; u++) {
            out[count] = out[i];
            out[count].config.unroll = g_extra_unroll[u];
            count++;
        }
    }
    const int extra_regs[] = {32, 64, 128};
    for (int i = 0; ace_autotune_supports_compile_cfg(dev) && i < base_count && i < 2; i++) {
        for (int r = 0; r < 3 && count < MAX_CANDIDATES; r++) {
            out[count] = out[i];
            out[count].config.max_regs = extra_regs[r];
            count++;
        }
    }
    return count;
}

static void print_usage(const char* argv0) {
    printf("Usage: %s [options]\n"
           "  --device <type>[:<idx>]   cpu/cuda/opencl/vulkan/hip (default: first GPU)\n"
           "  --kernel <name>           calibration kernel (default: all)\n"
           "  --shapes <n1,n2,...>      element counts (default: 4096,16384,65536)\n"
           "  --out <path> | --emit-table <path>   emit version-guarded solution table\n"
           "  --verify <path>           re-measure and verify a solution table\n"
           "  --min-gain <pct>          acceptance gain threshold (default: 3.0%%)\n"
           "  --repeats <N>             timed launches per config (default: 8)\n"
           "  --list-kernels            list built-in calibration kernels\n", argv0);
}

static int verify_table(const char* path, ace_device_t dev, double min_gain, int repeats) {
    ace_autotune_record_t rows[4096];
    int guard_ok = 0, count = 0;
    int have = ace_autotune_read_table(path, dev, rows, 4096, &guard_ok, &count);
    if (!guard_ok) {
        printf("[ace_tune] GUARD MISMATCH or invalid table: %s -> O12 falls back to heuristic\n", path);
        return 2;
    }
    char guard[512];
    ace_autotune_guard_string(dev, guard, sizeof(guard));
    printf("[ace_tune] guard OK: %s\n", guard);

    int pass = 0, fail = 0;
    for (int i = 0; i < have; i++) {
        const ace_autotune_record_t* r = &rows[i];
        int kid = -1;
        for (int k = 0; k < TUNE_KERNEL_COUNT; k++) {
            if (strcmp(g_kernels[k].name, r->kernel_name) == 0) { kid = k; break; }
        }
        size_t n = r->shape_n ? r->shape_n : (size_t)r->bucket;
        if (kid < 0 || ace_autotune_kernel_hash(g_kernels[kid].get()) != r->kernel_hash ||
            ace_autotune_shape_bucket(n) != (size_t)r->bucket) {
            printf("  [FAIL] row %d: kernel/key mismatch\n", i);
            fail++;
            continue;
        }
        tune_args_t a;
        if (!tune_args_init(&a, dev, kid, n, (ace_dtype_t)r->dtype)) {
            printf("  [FAIL] row %d: cannot allocate shape %zu\n", i, n);
            fail++;
            continue;
        }
        ace_launch_config_t hcfg = ace_device_auto_launch_1d(dev, g_kernels[kid].get(), n);
        ace_autotune_choice_t base = { hcfg.block[0], ace_compile_default(), 0 };
        double measured_gain = 0.0;
        int exact = 0;
        ace_autotune_session_t* sess = ace_autotune_session_create(
            dev, g_kernels[kid].get(), (ace_dtype_t)r->dtype, (ace_dtype_t)r->dtype2,
            n, a.args, a.sizes, a.nargs, &base);
        ace_error_t err = ACE_ERROR_INVALID;
        if (sess) {
            err = ace_autotune_session_measure(sess, &r->choice, repeats,
                                               NULL, &exact, &measured_gain);
            ace_autotune_session_destroy(sess);
        }
        int ok = (err == ACE_OK && exact && measured_gain >= min_gain);
        printf("  [%s] %s/%zu block=%zu gain=%.2f%% (recorded %.2f%%) exact=%d\n",
               ok ? "PASS" : "FAIL", r->kernel_name, n, r->choice.block,
               measured_gain, r->gain_pct, exact);
        if (ok) pass++; else fail++;
        tune_args_free(&a);
    }
    printf("[ace_tune] verify summary: %d passed, %d failed (total %d)\n", pass, fail, count);
    return fail ? 1 : 0;
}

int main(int argc, char** argv) {
    const char* dev_spec = NULL;
    const char* kernel_name = NULL;
    const char* shapes_spec = NULL;
    const char* out_path = NULL;
    const char* verify_path = NULL;
    double min_gain = ACE_AUTOTUNE_MIN_GAIN_PCT;
    int repeats = 8;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--device") && i + 1 < argc) dev_spec = argv[++i];
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc) kernel_name = argv[++i];
        else if (!strcmp(argv[i], "--shapes") && i + 1 < argc) shapes_spec = argv[++i];
        else if ((!strcmp(argv[i], "--out") || !strcmp(argv[i], "--emit-table")) && i + 1 < argc)
            out_path = argv[++i];
        else if (!strcmp(argv[i], "--verify") && i + 1 < argc) verify_path = argv[++i];
        else if (!strcmp(argv[i], "--min-gain") && i + 1 < argc) min_gain = atof(argv[++i]);
        else if (!strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--list-kernels")) {
            for (int k = 0; k < TUNE_KERNEL_COUNT; k++)
                printf("  %-16s %s\n", g_kernels[k].name, g_kernels[k].desc);
            return 0;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "[ace_tune] unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }
    if (repeats < 1) repeats = 1;
    if (repeats > 64) repeats = 64;
    if (min_gain < 0.0) min_gain = 0.0;

    ace_device_t dev = select_device(dev_spec);
    if (!dev) return 1;
    ace_device_props_t props;
    if (ace_device_props(dev, &props) != ACE_OK) {
        fprintf(stderr, "[ace_tune] cannot query device props\n");
        ace_device_release(dev);
        return 1;
    }
    printf("[ace_tune] device: %s (%s) backend=%s arch=%s cu=%d warp=%zu\n",
           props.name, ace_dev_type_name(props.type),
           dev->backend->ops.backend_name, props.arch,
           props.compute_units, props.warp_size);

    char guard[512];
    ace_autotune_guard_string(dev, guard, sizeof(guard));
    printf("[ace_tune] guard: %s\n", guard);

    if (verify_path) {
        int rc = verify_table(verify_path, dev, min_gain, repeats);
        ace_device_release(dev);
        return rc;
    }

    int kbegin = 0, kend = TUNE_KERNEL_COUNT;
    if (kernel_name) {
        kbegin = kend = -1;
        for (int k = 0; k < TUNE_KERNEL_COUNT; k++) {
            if (strcmp(g_kernels[k].name, kernel_name) == 0) { kbegin = k; kend = k + 1; break; }
        }
        if (kbegin < 0) {
            fprintf(stderr, "[ace_tune] unknown kernel: %s (use --list-kernels)\n", kernel_name);
            ace_device_release(dev);
            return 1;
        }
    }

    size_t shapes[64];
    int nshapes = shapes_spec ? parse_shapes(shapes_spec, shapes, 64) : 0;
    if (!nshapes) {
        const size_t def[] = {4096, 16384, 65536};
        for (int i = 0; i < 3; i++) shapes[i] = def[i];
        nshapes = 3;
    }

    ace_autotune_record_t rows[512];
    int nrows = 0;
    ace_dtype_t dtype = ACE_DTYPE_FLOAT32;

    for (int k = kbegin; k < kend; k++) {
        ace_kernel_t kernel = g_kernels[k].get();
        unsigned long long khash = ace_autotune_kernel_hash(kernel);
        for (int s = 0; s < nshapes && nrows < 512; s++) {
            size_t n = shapes[s];
            tune_args_t a;
            if (!tune_args_init(&a, dev, k, n, dtype)) {
                fprintf(stderr, "[ace_tune] failed to allocate shape %zu\n", n);
                continue;
            }
            ace_launch_config_t hcfg = ace_device_auto_launch_1d(dev, kernel, n);
            ace_autotune_choice_t base = { hcfg.block[0], ace_compile_default(), 0 };
            ace_autotune_session_t* sess = ace_autotune_session_create(
                dev, kernel, dtype, dtype, n, a.args, a.sizes, a.nargs, &base);
            if (!sess) {
                fprintf(stderr, "[ace_tune] session unavailable for %s/%zu\n",
                        g_kernels[k].name, n);
                tune_args_free(&a);
                continue;
            }
            double base_us = 0.0;
            ace_error_t berr = ace_autotune_session_baseline(sess, repeats, &base_us);
            if (berr != ACE_OK) {
                fprintf(stderr, "[ace_tune] baseline failed for %s/%zu: %s (%d)\n",
                        g_kernels[k].name, n, ace_error_string(berr), (int)berr);
                ace_autotune_session_destroy(sess);
                tune_args_free(&a);
                continue;
            }

            ace_autotune_choice_t cands[MAX_CANDIDATES];
            int ncand = build_candidates(dev, kernel, n, k, cands);
            ace_autotune_choice_t best = base;
            double best_gain = 0.0;
            (void)ace_autotune_search_best(dev, kernel, sess, &base, cands, ncand,
                                          repeats, min_gain, &best, &best_gain);
            ace_autotune_session_destroy(sess);
            tune_args_free(&a);

            ace_autotune_record_t row;
            memset(&row, 0, sizeof(row));
            snprintf(row.kernel_name, sizeof(row.kernel_name), "%s", g_kernels[k].name);
            row.kernel_hash = khash;
            row.dtype = (int)dtype;
            row.dtype2 = (int)dtype;
            row.bucket = (unsigned long long)ace_autotune_shape_bucket(n);
            row.shape_n = n;
            row.choice = best;
            row.gain_pct = best_gain;
            row.bit_exact = (best_gain >= min_gain) ? 1 : 0;
            rows[nrows++] = row;
            printf("  %-14s n=%-8zu base=block:%zu %.2fus -> %s block=%zu "
                   "(unroll=%d, max_regs=%d) gain=%.2f%% %s\n",
                   g_kernels[k].name, n, hcfg.block[0], base_us,
                   best_gain >= min_gain ? "TUNED" : "KEEP",
                   best.block, best.config.unroll, best.config.max_regs,
                   best_gain, best_gain >= min_gain ? "[GATED PASS]" : "[NO GAIN]");
        }
    }

    if (out_path) {
        /* 仅写入达标条目（未达标行即隐式回退到默认启发式） */
        ace_autotune_record_t gated[512];
        int ngated = 0;
        for (int i = 0; i < nrows; i++) {
            if (rows[i].bit_exact && rows[i].gain_pct >= min_gain) gated[ngated++] = rows[i];
        }
        if (!ace_autotune_write_table(out_path, dev, gated, ngated, 0)) {
            fprintf(stderr, "[ace_tune] failed to write table: %s\n", out_path);
            ace_device_release(dev);
            return 1;
        }
        printf("[ace_tune] wrote %d gated entries to %s\n", ngated, out_path);
    } else {
        printf("[ace_tune] calibration done (%d shapes); specify --out to emit a table\n", nrows);
    }
    ace_device_release(dev);
    return 0;
}
