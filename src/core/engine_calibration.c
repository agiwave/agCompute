/**
 * @file engine_calibration.c
 * @brief OPT-A09 内部设备自校准：有效并行度微探针与跨进程持久化缓存
 *
 * 问题：通用设备属性中的 compute_units / max_threads_per_cu 在部分后端只是
 * 占位值（典型如 Vulkan 无厂商属性扩展时 compute_units 恒为 1），使
 * ace_device_suggest_grid() 只给出 1 个工作组、持久化 grid-stride 内核严重
 * 欠订。框架内部用与设备无关的极小依赖链计算探针扫描并发线程数，找到
 * “吞吐饱和拐点”得到 effective_threads，写入内部校准表供性能决策消费。
 *
 * 约束（与 AGENTS.md 原则一致）：
 *  1. 无公共调优 API、无新增调用方旋钮：调用方与内核作者仍不感知设备差异；
 *     仅保留内部 A/B/排障环境变量 ACE_CALIBRATION（0=关闭）、
 *     ACE_CALIBRATION_PERSIST（0=不读写磁盘）、ACE_CALIBRATION_DIR（缓存目录）、
 *     ACE_CALIBRATION_DEBUG（1=打印内部决策）。
 *  2. 探针经后端原生 ops（mem_alloc / streams / kernel_launch_async）直接执行：
 *     不经过宿主剖析回调、不触发自动调优、不触碰用户缓冲；探针内核是源码级
 *     设备无关计算核，由各后端正常 JIT 编译并复用编译缓存。
 *  3. 任何失败/超时/异常都保守回退（available=0），行为与未校准完全一致；
 *     不臆造硬件事实。
 *  4. 结果按与 O12 解表同源的设备守卫（ACE 版本/后端/架构/设备名/CU/wave/
 *     线程与共享内存上限/能力位/设备库版本）生效，并带校验和；文件损坏、
 *     守卫不符或数值异常时忽略并重测。守卫不包含驱动版本（通用属性中暂无
 *     该字段），与现有解表口径一致。
 *  5. CPU 后端无需该探针：其通用属性（物理核数）已由 CPU 拓扑探针校准，
 *     且 CPU 后端执行静态编译入口，不走 JIT 源码路径。
 */
#include "engine_internal.h"
#include "engine_calibration.h"
#include "engine_autotune.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
    #include <direct.h>
    #include <process.h>
    #define CAL_MKDIR(p)    _mkdir(p)
    #define CAL_PID()       (int)_getpid()
    #define CAL_RENAME(a,b) (MoveFileExA((a), (b), MOVEFILE_REPLACE_EXISTING) ? 0 : -1)
#else
    #include <errno.h>
    #include <sys/stat.h>
    #include <unistd.h>
    #define CAL_MKDIR(p)    mkdir((p), 0755)
    #define CAL_PID()       (int)getpid()
    #define CAL_RENAME(a,b) rename((a), (b))
#endif

#define ACE_CALIB_MAGIC      "# ACE-CALIBRATION v2"
#define ACE_CALIB_MAGIC_V1   "# ACE-CALIBRATION v1"
#define CAL_PROBE_ID         0x7ACEC001
#define CAL_PROBE_NAME       "ace_calib_parallel_probe"
#define CAL_PROBE_BLOCK      64
#define CAL_MAX_BLOCKS       4096
/* 单次微探针的设备缓冲上限（float 元素数）：64 × 4096 = 256K 元素 = 1 MiB */
#define CAL_MAX_ELEMS        ((size_t)CAL_PROBE_BLOCK * (size_t)CAL_MAX_BLOCKS)

/* 设备无关流式带宽 / block / vector-width sweep 探针 */
#define CAL_BW_ID            0x7ACEC002
#define CAL_BW_NAME          "ace_calib_bw_probe"
/* 8M float = 32 MiB 流式读缓冲，显著超过常见 L2，避免测到 L2 命中带宽；
 * 输出仅按 BID 写回每块一个累加值，故 out 缓冲远小于 in。 */
#define CAL_BW_ELEMS         ((size_t)1 << 23)

/* ============================================================================
 * Env knobs (cached once; internal A/B switches, no public API)
 * ============================================================================ */

static int cal_env_flag(const char* name, int def) {
    const char* v = getenv(name);
    if (!v || !v[0]) return def;
    return (v[0] != '0' && strcmp(v, "false") != 0) ? 1 : 0;
}

static int cal_enabled(void) {
    static int v = -1;
    if (v < 0) v = cal_env_flag("ACE_CALIBRATION", 1);
    return v;
}
static int cal_persist_enabled(void) {
    static int v = -1;
    if (v < 0) v = cal_env_flag("ACE_CALIBRATION_PERSIST", 1);
    return v;
}
static int cal_debug_enabled(void) {
    static int v = -1;
    if (v < 0) v = cal_env_flag("ACE_CALIBRATION_DEBUG", 0);
    return v;
}

/* ============================================================================
 * Guard hash / cache path / persistence
 * ============================================================================ */

static void cal_fnv_str(unsigned long long* h, const char* s) {
    const unsigned char* p = (const unsigned char*)s;
    while (*p) {
        *h ^= (unsigned long long)*p++;
        *h *= 1099511628211ull;
    }
}

static unsigned long long cal_guard_hash(ace_device_t dev) {
    char guard[512];
    ace_autotune_guard_string(dev, guard, sizeof(guard));
    unsigned long long h = 14695981039346656037ull;
    /* 格式版本纳入守卫：v1→v2 升级后旧单行缓存自动失配并重测。 */
    cal_fnv_str(&h, ACE_CALIB_MAGIC);
    cal_fnv_str(&h, guard);
    return h;
}

static void cal_dir_of(const char* path, char* out, size_t cap) {
    size_t len = strlen(path);
    while (len > 0 && path[len - 1] != '/' && path[len - 1] != '\\') len--;
    if (len >= cap) len = cap - 1;
    memcpy(out, path, len);
    out[len] = '\0';
}

static int cal_mkdir_p(const char* dir) {
    if (!dir || !dir[0]) return -1;
    size_t len = strlen(dir);
    char* tmp = (char*)malloc(len + 1);
    if (!tmp) return -1;
    memcpy(tmp, dir, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            tmp[i] = '\0';
            if (tmp[0]) (void)CAL_MKDIR(tmp);
            tmp[i] = (i == len - 1 && (dir[i] == '/' || dir[i] == '\\'))
                         ? dir[i] : '/';
        }
    }
    (void)CAL_MKDIR(tmp);
    free(tmp);
    return 0;
}

static int cal_default_dir(char* out, size_t cap) {
    const char* d = getenv("ACE_CALIBRATION_DIR");
    if (d && d[0]) {
        snprintf(out, cap, "%s", d);
        return 1;
    }
#ifdef _WIN32
    const char* base = getenv("LOCALAPPDATA");
    if (!base || !base[0]) base = getenv("TEMP");
    if (!base || !base[0]) return 0;
    snprintf(out, cap, "%s\\agcompute\\calibration", base);
#else
    const char* base = getenv("XDG_CACHE_HOME");
    if (base && base[0]) {
        snprintf(out, cap, "%s/agcompute/calibration", base);
    } else {
        base = getenv("HOME");
        if (!base || !base[0]) return 0;
        snprintf(out, cap, "%s/.cache/agcompute/calibration", base);
    }
#endif
    return 1;
}

int ace_device_calibration_cache_path(ace_device_t dev, char* out, size_t cap) {
    if (out && cap) out[0] = '\0';
    if (!dev || !dev->backend || !out || cap == 0) return 0;
    if (!cal_persist_enabled()) return 0;
    char dir[1024];
    if (!cal_default_dir(dir, sizeof(dir))) return 0;
    const char* be = (dev->backend->ops.backend_name && dev->backend->ops.backend_name[0])
                         ? dev->backend->ops.backend_name : "CPU";
    snprintf(out, cap, "%s/%s_%016llx.cal", dir, be, cal_guard_hash(dev));
    return 1;
}

/* 读取持久化结果：校验魔数（兼容 v1 单行）、设备守卫与 FNV 校验和，
 * 任一不符或数值异常返回 0（调用方重测）。缺失的可选 v2 字段保持 0。 */
static int cal_load(ace_device_t dev, ace_device_calibration_t* out) {
    char path[1200];
    if (!ace_device_calibration_cache_path(dev, path, sizeof(path))) return 0;
    FILE* f = fopen(path, "r");
    if (!f) return 0;

    char line[256];
    int magic = 0, guard_ok = 0, have_ck = 0;
    unsigned long long file_guard = 0, file_ck = 0;
    unsigned long long expect_guard = cal_guard_hash(dev);
    char payload[512] = "";
    size_t plen = 0;
    ace_device_calibration_t r;
    memset(&r, 0, sizeof(r));
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = '\0';
        if (len == 0) continue;
        if (line[0] == '#') {
            if (strcmp(line, ACE_CALIB_MAGIC) == 0 ||
                strcmp(line, ACE_CALIB_MAGIC_V1) == 0) {
                magic = 1;
            } else if (sscanf(line, "# guard=%llx", &file_guard) == 1) {
                guard_ok = (file_guard == expect_guard);
            } else if (sscanf(line, "# checksum=%llx", &file_ck) == 1) {
                have_ck = 1;
            }
            continue;
        }
        long long v = 0;
        int matched = 0;
        if (sscanf(line, "effective_threads=%lld", &v) == 1) {
            if (v <= 0 || v > (long long)(CAL_MAX_ELEMS * 64)) break;
            r.effective_threads = (size_t)v;
            matched = 1;
        } else if (sscanf(line, "sustained_bw_mbps=%lld", &v) == 1) {
            if (v < 0 || v > 10000000LL) break;
            r.sustained_bw_mbps = (size_t)v;
            matched = 1;
        } else if (sscanf(line, "preferred_block=%lld", &v) == 1) {
            if (v < 1 || v > 65536) break;
            r.preferred_block = (size_t)v;
            matched = 1;
        } else if (sscanf(line, "preferred_vector_width=%lld", &v) == 1) {
            if (v != 0 && v != 1 && v != 2 && v != 4) break;
            r.preferred_vector_width = (int)v;
            matched = 1;
        }
        if (matched) {
            int w = snprintf(payload + plen, sizeof(payload) - plen, "%s\n", line);
            if (w <= 0 || (size_t)w >= sizeof(payload) - plen) break;
            plen += (size_t)w;
        }
    }
    fclose(f);
    if (!magic || !guard_ok || !have_ck || r.effective_threads == 0 || plen == 0) return 0;
    unsigned long long h = 14695981039346656037ull;
    cal_fnv_str(&h, payload);
    if (h != file_ck) return 0;
    *out = r;
    return 1;
}

static void cal_store(ace_device_t dev, const ace_device_calibration_t* cal) {
    if (!cal || cal->effective_threads == 0) return;
    if (!cal_persist_enabled()) return;
    char path[1200];
    if (!ace_device_calibration_cache_path(dev, path, sizeof(path))) return;
    char dir[1024];
    cal_dir_of(path, dir, sizeof(dir));
    (void)cal_mkdir_p(dir);

    char payload[512];
    int plen = snprintf(payload, sizeof(payload),
                        "effective_threads=%zu\n"
                        "sustained_bw_mbps=%zu\n"
                        "preferred_block=%zu\n"
                        "preferred_vector_width=%d\n",
                        cal->effective_threads, cal->sustained_bw_mbps,
                        cal->preferred_block, cal->preferred_vector_width);
    if (plen <= 0 || (size_t)plen >= sizeof(payload)) return;
    unsigned long long h = 14695981039346656037ull;
    cal_fnv_str(&h, payload);

    char tmp[1300];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, CAL_PID());
    FILE* f = fopen(tmp, "w");
    if (!f) return;
    int ok = fprintf(f, "%s\n# guard=%016llx\n# checksum=%016llx\n%s",
                     ACE_CALIB_MAGIC, cal_guard_hash(dev), h, payload) > 0;
    if (fclose(f) != 0) ok = 0;
    if (ok) {
        if (CAL_RENAME(tmp, path) != 0) (void)remove(tmp);
    } else {
        (void)remove(tmp);
    }
}

/* ============================================================================
 * Portable micro-probe kernel: dependent FMA chain per logical thread.
 * 运行时 iters 参数防止编译器完全展开/闭式化简；结果写回设备缓冲防止死代码
 * 消除。所有后端都以 float 作为存储类型，无需 dtype 相关原语。
 * ============================================================================ */

static const char* const CAL_PROBE_SRC =
    "void ace_calib_parallel_probe(int n, int iters, float* out) {\n"
    "    int i = GID;\n"
    "    if (i < n) {\n"
    "        float a = (float)i * 0.001f + 1.0f;\n"
    "        for (int k = 0; k < iters; ++k) a = a * 0.999999f + 0.000001f;\n"
    "        out[i] = a;\n"
    "    }\n"
    "}\n";

#define CAL_SWEEP_MAX 12

typedef struct {
    ace_device_t dev;
    const ace_backend_ops_t* ops;
    ace_kernel_def_t kdef;
    const ace_compile_config_t* cfg; /* 可选编译配置（带宽探针切换 ACE_VEC_WIDTH） */
    void* stream;   /* 后端原生流句柄；无流能力时为 NULL */
    void* buf;      /* 后端原生缓冲对象（有效并行度探针输出 / 带宽探针 in） */
    void* buf2;     /* 带宽探针 out；NULL 表示 3 参有效并行度探针 */
    size_t block;
} cal_probe_ctx_t;

static ace_error_t cal_sync(cal_probe_ctx_t* c) {
    if (c->stream && c->ops->streams && c->ops->streams->sync)
        return c->ops->streams->sync(c->stream);
    if (c->ops->finish) return c->ops->finish(c->dev->handle);
    return ACE_OK;
}

static ace_error_t cal_launch_n(cal_probe_ctx_t* c, int n, int iters, int repeats) {
    ace_launch_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    size_t grid = ((size_t)n + c->block - 1) / c->block;
    if (grid == 0) grid = 1;
    cfg.grid[0] = grid; cfg.grid[1] = 1; cfg.grid[2] = 1;
    cfg.block[0] = c->block; cfg.block[1] = 1; cfg.block[2] = 1;
    cfg.shared_mem = 0;
    cfg.dtype2 = ACE_DTYPE_AUTO;
    c->kdef.config = c->cfg;
    void* args[4] = { &n, &iters, c->buf, c->buf2 };
    size_t sizes[4] = { sizeof(int), sizeof(int), 0, 0 };
    int nargs = c->buf2 ? 4 : 3;

    for (int r = 0; r < repeats; r++) {
        ace_error_t err;
        if (c->stream && c->ops->kernel_launch_async) {
            err = c->ops->kernel_launch_async(c->dev->handle, &c->kdef, &cfg,
                                              args, sizes, nargs, c->stream);
        } else if (c->ops->kernel_launch) {
            err = c->ops->kernel_launch(c->dev->handle, &c->kdef, &cfg,
                                        args, sizes, nargs);
        } else {
            return ACE_ERROR_NOT_SUPPORTED;
        }
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
}

/* 计时一整批连续启动（仅一次同步），返回单次启动平均耗时（µs） */
static double cal_measure(cal_probe_ctx_t* c, int n, int iters, int repeats,
                          int batches, int* ok) {
    double best = 0.0;
    for (int b = 0; b < batches; b++) {
        double t0 = ace_host_now_us();
        ace_error_t err = cal_launch_n(c, n, iters, repeats);
        if (err == ACE_OK) err = cal_sync(c);
        double dt = ace_host_now_us() - t0;
        if (err != ACE_OK) {
            *ok = 0;
            return 0.0;
        }
        double per = dt / (double)repeats;
        if (best <= 0.0 || per < best) best = per;
    }
    *ok = 1;
    return best;
}

static int cal_probe_effective_threads(ace_device_t dev, const ace_device_props_t* p,
                                       size_t* out) {
    if (!dev || !dev->backend || !p || !out) return 0;
    const ace_backend_ops_t* ops = &dev->backend->ops;
    if (!ops->mem_alloc || !ops->mem_free) return 0;
    if (!ops->kernel_launch && !ops->kernel_launch_async) return 0;

    /* 探针块大小：起点 64，按硬件 wave 对齐并受单块线程上限约束 */
    size_t block = CAL_PROBE_BLOCK;
    size_t wave = p->warp_size > 1 ? p->warp_size : 1;
    if (p->max_threads > 0 && block > p->max_threads) block = p->max_threads;
    if (wave > 1 && block >= wave) block = (block / wave) * wave;
    if (block == 0) block = (wave > 0) ? wave : CAL_PROBE_BLOCK;

    size_t max_elems = CAL_MAX_ELEMS;
    if (max_elems < block * 64) max_elems = block * 64;

    void* buf = NULL;
    if (ops->mem_alloc(dev->handle, max_elems * sizeof(float), &buf) != ACE_OK || !buf)
        return 0;

    cal_probe_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.dev = dev;
    c.ops = ops;
    c.buf = buf;
    c.block = block;
    c.kdef.id = CAL_PROBE_ID;
    c.kdef.name = CAL_PROBE_NAME;
    c.kdef.src = CAL_PROBE_SRC;
    c.kdef.dtype = (int)ACE_DTYPE_FLOAT32;
    c.kdef.dtype2 = (int)ACE_DTYPE_FLOAT32;
    c.kdef.cpu_launch = NULL;
    c.kdef.config = NULL;
    if (ops->streams && ops->streams->create) {
        if (ops->streams->create(dev->handle, &c.stream) != ACE_OK) c.stream = NULL;
    }

    int success = 0;
    int iters = 2048;
    size_t eff = 0;
    size_t small = block * 2;
    if (small > max_elems) small = block;

    /* 未计时预热：完成 JIT 编译与首次管线创建 */
    ace_error_t err = cal_launch_n(&c, (int)small, iters, 1);
    if (err == ACE_OK) err = cal_sync(&c);

    if (err == ACE_OK) {
        /* 调整单线程工作量，使小规模批次耗时显著高于启动/同步开销 */
        int stage_ok = 1;
        for (int step = 0; step < 12; step++) {
            int ok = 0;
            double per = cal_measure(&c, (int)small, iters, 2, 1, &ok);
            if (!ok) { stage_ok = 0; break; }
            if (per >= 150.0) break;
            if (iters >= (1 << 22)) break;
            long long next = (per < 30.0) ? (long long)iters * 8 : (long long)iters * 4;
            if (next > (1 << 22)) next = 1 << 22;
            iters = (int)next;
        }
        if (!stage_ok) err = ACE_ERROR_LAUNCH;
    }

    if (err == ACE_OK) {
        /* 并发线程数扫描：T <= 饱和并行度时耗时近似恒定，超过后随 T 增长；
         * 以最短耗时为基准取仍处平台期的最大 T 作为有效并行度估计。 */
        size_t ts[CAL_SWEEP_MAX];
        double tm[CAL_SWEEP_MAX];
        int ns = 0;
        double tmin = 0.0;
        for (int blocks = 1; blocks <= CAL_MAX_BLOCKS && ns < CAL_SWEEP_MAX; blocks <<= 1) {
            size_t T = (size_t)blocks * block;
            if (T > max_elems) break;
            int ok = 0;
            double per = cal_measure(&c, (int)T, iters, 3, 2, &ok);
            if (!ok) { ns = 0; break; }
            if (cal_debug_enabled())
                printf("[ACE calibration] %s: T=%zu time=%.1f us\n", p->name, T, per);
            ts[ns] = T;
            tm[ns] = per;
            if (tmin <= 0.0 || per < tmin) tmin = per;
            ns++;
            if (ns >= 3 && per > tmin * 4.0) break;
        }
        if (ns >= 2 && tmin > 0.0) {
            double thr = tmin * 1.35;
            size_t best = 0;
            for (int i = 0; i < ns; i++) {
                if (tm[i] <= thr) best = ts[i];
            }
            if (best >= block) {
                eff = best;
                success = 1;
            }
        }
    }

    (void)cal_sync(&c);
    if (c.stream && ops->streams && ops->streams->destroy)
        ops->streams->destroy(c.stream);
    ops->mem_free(dev->handle, buf);

    if (cal_debug_enabled()) {
        if (success)
            printf("[ACE calibration] %s: effective_threads=%zu (block=%zu iters=%d)\n",
                   p->name, eff, block, iters);
        else
            printf("[ACE calibration] %s: probe unavailable (block=%zu iters=%d)\n",
                   p->name, block, iters);
    }
    if (success) *out = eff;
    return success;
}

/* ============================================================================
 * Portable streaming-bandwidth / block / vector-width sweep probe (OPT-A09)
 *
 * 复用 OPT-C12 的设备无关 ACE_VEC_WIDTH / ACE_VEC_LOAD DSL：内核按 stride
 * 顺序流式遍历整个缓冲，迭代地址随 k 递增（编译器无法外提循环），写回 acc
 * 防止死代码消除。同一探针同时测得：
 *  - sustained_bw_mbps：设备实测持续读带宽（十进制 MB/s）；
 *  - preferred_block / preferred_vector_width：block×向量宽度组合的最快值。
 * 结果仅作框架内部相对决策，不臆造硬件规格；任一失败保守返回 0。
 * ============================================================================ */

static const char* const CAL_BW_SRC =
    "void ace_calib_bw_probe(int n, int iters, const float* src, float* dst) {\n"
    "    int stride = GRID_X * BSIZE * ACE_VEC_WIDTH;\n"
    "    float acc = 0.0f;\n"
    "    for (int k = 0; k < iters; ++k) {\n"
    "        int base = GID * ACE_VEC_WIDTH + k * stride;\n"
    "        if (base + ACE_VEC_WIDTH > n) break;\n"
    "        ACE_VEC_LOAD(src, base, n, vals);\n"
    "        for (int j = 0; j < ACE_VEC_WIDTH; ++j) acc += vals[j];\n"
    "    }\n"
    "    dst[BID] = acc;\n"
    "}\n";

static size_t cal_align_block(size_t want, size_t wave, size_t thread_limit) {
    if (thread_limit > 0 && want > thread_limit) want = thread_limit;
    if (wave > 1 && want >= wave) want = (want / wave) * wave;
    if (want == 0) want = wave > 0 ? wave : 1;
    return want;
}

static int cal_probe_bw_and_sweep(ace_device_t dev, const ace_device_props_t* p,
                                  size_t* bw_out, size_t* block_out, int* vw_out) {
    if (!dev || !dev->backend || !p || !bw_out || !block_out || !vw_out) return 0;
    const ace_backend_ops_t* ops = &dev->backend->ops;
    if (!ops->mem_alloc || !ops->mem_free) return 0;
    if (!ops->kernel_launch && !ops->kernel_launch_async) return 0;

    size_t wave = p->warp_size > 1 ? (size_t)p->warp_size : 1;
    size_t limit = p->max_threads > 0 ? (size_t)p->max_threads : 0;
    if (p->max_threads_per_cu > 0 &&
        (limit == 0 || (size_t)p->max_threads_per_cu < limit))
        limit = (size_t)p->max_threads_per_cu;

    /* 输出缓冲按可能的最小块大小分配，避免 wave/线程上限收窄时
     * dst[BID] 越界（BID 最大为 ceil(CAL_BW_ELEMS / min_block)）。 */
    size_t min_block = cal_align_block(64, wave, limit);
    size_t out_elems = CAL_BW_ELEMS / (min_block > 0 ? min_block : 1) + 1;

    void* buf_in = NULL;
    void* buf_out = NULL;
    if (ops->mem_alloc(dev->handle, CAL_BW_ELEMS * sizeof(float), &buf_in) != ACE_OK ||
        !buf_in)
        return 0;
    if (ops->mem_alloc(dev->handle, out_elems * sizeof(float), &buf_out) != ACE_OK ||
        !buf_out) {
        ops->mem_free(dev->handle, buf_in);
        return 0;
    }

    cal_probe_ctx_t c;
    memset(&c, 0, sizeof(c));
    c.dev = dev;
    c.ops = ops;
    c.buf = buf_in;
    c.buf2 = buf_out;
    c.block = cal_align_block(256, wave, limit);
    c.kdef.id = CAL_BW_ID;
    c.kdef.name = CAL_BW_NAME;
    c.kdef.src = CAL_BW_SRC;
    c.kdef.dtype = (int)ACE_DTYPE_FLOAT32;
    c.kdef.dtype2 = (int)ACE_DTYPE_FLOAT32;
    c.kdef.cpu_launch = NULL;
    c.kdef.config = NULL;
    if (ops->streams && ops->streams->create) {
        if (ops->streams->create(dev->handle, &c.stream) != ACE_OK) c.stream = NULL;
    }

    /* 32 MiB 单遍流式遍历已显著高于启动/同步开销：内核 stride=grid*block*vw，
     * 一次遍历即覆盖整个缓冲（k>=1 直接 break），故固定 iters=1，带宽按单遍
     * 字节数计算，不乘任何迭代次数。 */
    const int iters = 1;
    int success = 0;
    ace_error_t err = cal_launch_n(&c, (int)CAL_BW_ELEMS, iters, 1);
    if (err == ACE_OK) err = cal_sync(&c);

    if (err == ACE_OK) {
        /* block sweep（固定标量向量宽度 1）：3 个候选，尽量兼顾不同 wave/CU */
        const size_t bvals[3] = { 64, 256, 512 };
        size_t blocks[3];
        int nb = 0;
        for (int i = 0; i < 3; i++) {
            size_t b = cal_align_block(bvals[i], wave, limit);
            int dup = 0;
            for (int j = 0; j < nb; j++) if (blocks[j] == b) dup = 1;
            if (!dup && nb < 3) blocks[nb++] = b;
        }
        ace_compile_config_t vcfg = ace_compile_default();
        size_t best_block = 0;
        double best_us = 0.0;
        for (int i = 0; i < nb; i++) {
            c.block = blocks[i];
            c.cfg = &vcfg; /* vector_width=1 */
            int ok = 0;
            double per = cal_measure(&c, (int)(CAL_BW_ELEMS / 1), iters, 2, 2, &ok);
            if (!ok) { nb = 0; break; }
            if (cal_debug_enabled())
                printf("[ACE calibration] %s: bw probe block=%zu vw=1 time=%.1f us\n",
                       p->name, c.block, per);
            if (best_us <= 0.0 || per < best_us) {
                best_us = per;
                best_block = c.block;
            }
        }
        if (best_block > 0 && best_us > 0.0) {
            /* vector-width sweep（固定最快 block）：{2,4}，默认 1 为基线 */
            c.block = best_block;
            size_t winner_block = best_block;
            int winner_vw = 1;
            double winner_us = best_us;
            const int vvals[2] = { 2, 4 };
            for (int i = 0; i < 2; i++) {
                vcfg.vector_width = vvals[i];
                c.cfg = &vcfg;
                int ok = 0;
                double per = cal_measure(&c, (int)(CAL_BW_ELEMS / (size_t)vvals[i]),
                                         iters, 2, 2, &ok);
                if (!ok) { winner_vw = 0; break; }
                if (cal_debug_enabled())
                    printf("[ACE calibration] %s: bw probe block=%zu vw=%d time=%.1f us\n",
                           p->name, c.block, vvals[i], per);
                /* 10% 以上的耗时优势才切换向量宽度，避免噪声导致臆造偏好 */
                if (per < winner_us * 0.9) {
                    winner_us = per;
                    winner_vw = vvals[i];
                    winner_block = c.block;
                }
            }
            if (winner_vw > 0) {
                double bytes = (double)CAL_BW_ELEMS * (double)sizeof(float);
                double mbps = bytes / (winner_us * 1e-6) / 1e6;
                if (mbps > 0.0 && mbps < 1e7) {
                    *bw_out = (size_t)mbps;
                    *block_out = winner_block;
                    *vw_out = winner_vw;
                    success = 1;
                }
            }
        }
    }

    (void)cal_sync(&c);
    if (c.stream && ops->streams && ops->streams->destroy)
        ops->streams->destroy(c.stream);
    ops->mem_free(dev->handle, buf_out);
    ops->mem_free(dev->handle, buf_in);

    if (cal_debug_enabled()) {
        if (success)
            printf("[ACE calibration] %s: sustained_bw=%zu MB/s preferred_block=%zu vw=%d\n",
                   p->name, *bw_out, *block_out, *vw_out);
        else
            printf("[ACE calibration] %s: bandwidth/sweep probe unavailable\n", p->name);
    }
    return success;
}

/* ============================================================================
 * Public-to-core entry
 * ============================================================================ */

int ace_device_calibration_get(ace_device_t dev, ace_device_calibration_t* out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!dev || !dev->backend || !out) return 0;
    if (!cal_enabled()) return 0;

    int st = __atomic_load_n(&dev->calib_state, __ATOMIC_ACQUIRE);
    if (st == 2) {
        out->available = dev->calib_available;
        out->from_persisted = dev->calib_from_persisted;
        out->effective_threads = dev->calib_effective_threads;
        out->sustained_bw_mbps = dev->calib_sustained_bw_mbps;
        out->preferred_block = dev->calib_preferred_block;
        out->preferred_vector_width = dev->calib_preferred_vector_width;
        return dev->calib_available ? 1 : 0;
    }
    if (st == 1) return 0; /* 另一线程正在探测：本次保守回退 */

    int expected = 0;
    if (!__atomic_compare_exchange_n(&dev->calib_state, &expected, 1, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return 0;

    ace_device_calibration_t r;
    memset(&r, 0, sizeof(r));
    ace_device_props_t p;
    if (ace_device_props(dev, &p) == ACE_OK && p.type != ACE_DEVICE_CPU) {
        if (cal_load(dev, &r)) {
            r.available = 1;
            r.from_persisted = 1;
        } else {
            if (cal_probe_effective_threads(dev, &p, &r.effective_threads)) {
                r.available = 1;
                r.from_persisted = 0;
                /* 带宽与 block/vector sweep 是可选维度：失败仅保留该维度为 0，
                 * 不影响已测得的有效并行度结果。 */
                (void)cal_probe_bw_and_sweep(dev, &p, &r.sustained_bw_mbps,
                                             &r.preferred_block,
                                             &r.preferred_vector_width);
                cal_store(dev, &r);
            }
        }
    }

    dev->calib_available = r.available;
    dev->calib_from_persisted = r.from_persisted;
    dev->calib_effective_threads = r.effective_threads;
    dev->calib_sustained_bw_mbps = r.sustained_bw_mbps;
    dev->calib_preferred_block = r.preferred_block;
    dev->calib_preferred_vector_width = r.preferred_vector_width;
    __atomic_store_n(&dev->calib_state, 2, __ATOMIC_RELEASE);

    *out = r;
    return r.available ? 1 : 0;
}
