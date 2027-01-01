/**
 * @file engine_autotune.c
 * @brief OPT-O12 内部启动/编译配置自动调优器 + OPT-A04 版本守卫解表
 *
 * 设计要点（与 AGENTS.md 原则一致）：
 *  1. 不扩展任何公共 API：调用方仅 ACE_KERNEL / ace_kernel_invoke / ACE_1D(n)，
 *     不感知设备、后端、调优过程；显式 ace_launch_config_t /
 *     ace_compile_config_t 始终优先，本模块不触碰模板配置。
 *  2. 语义一致门禁：所有试验在私有设备缓冲副本上进行，恢复初始输入后执行
 *     候选并与默认启发式输出逐位比对；不达标（非逐位一致或增益 <3%）一律回退。
 *  3. 不污染剖析：试验直接调用后端 kernel_launch[_async]，绕开
 *     ace_profile_begin/end，公共 host_us 回调仍只看到最终一次真实启动。
 *  4. 热点触发：默认开启（ACE_AUTOTUNE=0 可关闭）；开启后冷核仅
 *     一次缓存标志与计数，达到阈值才支付调优成本。
 *  5. 版本守卫：解表头含 ACE 版本/后端/架构/设备/校准属性守卫哈希，行含
 *     内核名+源码哈希；任一失配自动回退启发式（STATA 风格 guarded fallback）。
 */
#include "engine_internal.h"
#include "engine_autotune.h"
#include "engine_calibration.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
    #include <direct.h>
    #include <process.h>
    #define AT_MKDIR(p)   _mkdir(p)
    #define AT_PID()      (int)_getpid()
    #define AT_RENAME(a,b) (MoveFileExA((a), (b), MOVEFILE_REPLACE_EXISTING) ? 0 : -1)
#else
    #include <errno.h>
    #include <sys/stat.h>
    #include <unistd.h>
    #define AT_MKDIR(p)   mkdir((p), 0755)
    #define AT_PID()      (int)getpid()
    #define AT_RENAME(a,b) rename((a), (b))
#endif

#define AT_MAX_INVOKE_ARGS 32
#define AT_MAX_ENTRIES     4096
#define AT_MAX_SEEDS       2048
#define AT_MAX_ROWS        4096
#define AT_LINE_MAX        4096
#define AT_DEFAULT_HOT     32
#define AT_DEFAULT_REPEATS 8

#define AT_LOCK()   do { engine_ensure_mutex(); ACE_MUTEX_LOCK(g_engine.mutex); } while (0)
#define AT_UNLOCK() ACE_MUTEX_UNLOCK(g_engine.mutex)

/* ============================================================================
 * Env knobs (cached once; internal A/B switches, no public API)
 * ============================================================================ */

static int at_env_int(const char* name, int def) {
    const char* v = getenv(name);
    if (!v || !v[0]) return def;
    char* end = NULL;
    long x = strtol(v, &end, 10);
    return end && *end == '\0' ? (int)x : def;
}

static int at_env_flag(const char* name, int def) {
    const char* v = getenv(name);
    if (!v || !v[0]) return def;
    return (v[0] != '0' && strcmp(v, "false") != 0) ? 1 : 0;
}

static int at_enabled(void) {
    static int v = -1;
    if (v < 0) v = at_env_flag("ACE_AUTOTUNE", 1);
    return v;
}
static int at_hot_threshold(void) {
    static int v = -1;
    if (v < 0) v = at_env_int("ACE_AUTOTUNE_HOT", AT_DEFAULT_HOT);
    return v > 1 ? v : 1;
}
static int at_repeats(void) {
    static int v = -1;
    if (v < 0) {
        v = at_env_int("ACE_AUTOTUNE_REPEATS", AT_DEFAULT_REPEATS);
        if (v < 1) v = 1;
        if (v > 64) v = 64;
    }
    return v;
}
static int at_persist_enabled(void) {
    static int v = -1;
    if (v < 0) v = at_env_flag("ACE_AUTOTUNE_PERSIST", 1);
    return v;
}
static int at_debug_enabled(void) {
    static int v = -1;
    if (v < 0) v = at_env_flag("ACE_AUTOTUNE_DEBUG", 0);
    return v;
}

/* ============================================================================
 * Guard / hash helpers
 * ============================================================================ */

static void fnv_update(unsigned long long* h, const void* data, size_t len) {
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < len; i++) {
        *h ^= p[i];
        *h *= 1099511628211ull;
    }
}
static void fnv_str(unsigned long long* h, const char* s) {
    fnv_update(h, s, strlen(s));
    fnv_update(h, "\0", 1);
}
static void fnv_u64(unsigned long long* h, unsigned long long v) {
    fnv_update(h, &v, sizeof(v));
}

unsigned long long ace_autotune_kernel_hash(ace_kernel_t kernel) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    static struct { kernel_template_t* tmpl; unsigned long long serial; unsigned long long h; } cache[128];
    static int count = 0;
    unsigned long long serial = tmpl ? tmpl->serial : 0;
    for (int i = 0; i < count; i++)
        if (cache[i].tmpl == tmpl && cache[i].serial == serial) return cache[i].h;
    unsigned long long h = 14695981039346656037ull;
    fnv_str(&h, tmpl && tmpl->name ? tmpl->name : "(unknown)");
    fnv_str(&h, tmpl && tmpl->src ? tmpl->src : "");
    fnv_u64(&h, (unsigned long long)ace_device_lib_version());
    if (count < 128) {
        cache[count].tmpl = tmpl;
        cache[count].serial = serial;
        cache[count].h = h;
        count++;
    }
    return h;
}

void ace_autotune_guard_string(ace_device_t dev, char* out, size_t cap) {
    if (!out || cap == 0) return;
    ace_device_props_t p;
    if (!dev || !dev->backend || ace_device_props(dev, &p) != ACE_OK) {
        snprintf(out, cap, "unknown");
        return;
    }
    const char* be = dev->backend->ops.backend_name ? dev->backend->ops.backend_name : "CPU";
    snprintf(out, cap,
             "v=%s|be=%s|arch=%s|dev=%s|cu=%d|warp=%zu|maxth=%zu|tpc=%d|smem=%zu|caps=%llu|lib=%d",
             ACE_VERSION, be, p.arch[0] ? p.arch : "?", p.name[0] ? p.name : "?",
             p.compute_units, p.warp_size, p.max_threads, p.max_threads_per_cu,
             p.max_shared_memory, (unsigned long long)p.capabilities,
             ace_device_lib_version());
}

static unsigned long long at_device_guard_hash(ace_device_t dev) {
    /* 缓存键包含设备实例号：ace_device_release 释放后堆地址可被下一个设备复用，
     * 仅按指针缓存会把旧设备的守卫哈希（及调优条目）错配到新设备上。 */
    unsigned long long id = dev ? dev->instance_id : 0;
    static struct { ace_device_t dev; unsigned long long id; unsigned long long h; } cache[64];
    static int count = 0;
    for (int i = 0; i < count; i++)
        if (cache[i].dev == dev && cache[i].id == id) return cache[i].h;
    char guard[512];
    ace_autotune_guard_string(dev, guard, sizeof(guard));
    unsigned long long h = 14695981039346656037ull;
    fnv_str(&h, guard);
    if (count < 64) {
        cache[count].dev = dev;
        cache[count].id = id;
        cache[count].h = h;
        count++;
    }
    return h;
}

unsigned long long ace_autotune_guard_hash(ace_device_t dev, ace_kernel_t kernel) {
    unsigned long long h = at_device_guard_hash(dev);
    fnv_u64(&h, ace_autotune_kernel_hash(kernel));
    return h;
}

size_t ace_autotune_shape_bucket(size_t n) {
    if (n <= 1) return 1;
    size_t b = 1;
    while (b <= n / 2) b <<= 1;
    return b;
}

static int at_config_nondefault(const ace_compile_config_t* c) {
    return c->tile_size || c->unroll || c->fast_math || c->flags ||
           c->max_threads || c->max_regs || c->opt_level ||
           c->min_blocks_per_cu || c->shared_carveout || c->vector_width;
}

/* ============================================================================
 * In-memory cache + offline seed table
 * ============================================================================ */

typedef struct {
    unsigned long long guard;
    unsigned long long kernel_hash;
    int dtype;
    int dtype2;
    unsigned long long bucket;
    ace_autotune_choice_t choice; /* block==0 表示已探测但无达标候选 */
    unsigned int calls;
    int populated;
} at_entry_t;

typedef struct {
    unsigned long long device_guard;
    ace_autotune_record_t rec;
} at_seed_t;

static at_entry_t g_at_entries[AT_MAX_ENTRIES];
static int g_at_count = 0;
static at_seed_t g_at_seeds[AT_MAX_SEEDS];
static int g_at_seed_count = 0;

static at_entry_t* at_find_entry(unsigned long long guard, unsigned long long khash,
                                 int dtype, int dtype2, unsigned long long bucket) {
    for (int i = 0; i < g_at_count; i++) {
        at_entry_t* e = &g_at_entries[i];
        if (e->guard == guard && e->kernel_hash == khash &&
            e->dtype == dtype && e->dtype2 == dtype2 && e->bucket == bucket)
            return e;
    }
    return NULL;
}

static at_entry_t* at_get_or_create_entry(unsigned long long guard, unsigned long long khash,
                                          int dtype, int dtype2, unsigned long long bucket) {
    at_entry_t* e = at_find_entry(guard, khash, dtype, dtype2, bucket);
    if (e) return e;
    if (g_at_count >= AT_MAX_ENTRIES) return NULL;
    e = &g_at_entries[g_at_count++];
    memset(e, 0, sizeof(*e));
    e->guard = guard;
    e->kernel_hash = khash;
    e->dtype = dtype;
    e->dtype2 = dtype2;
    e->bucket = bucket;
    return e;
}

static void at_dir_of(const char* path, char* out, size_t cap) {
    size_t len = strlen(path);
    while (len > 0 && path[len - 1] != '/' && path[len - 1] != '\\') len--;
    if (len >= cap) len = cap - 1;
    memcpy(out, path, len);
    out[len] = '\0';
}

static int at_mkdir_p(const char* dir) {
    if (!dir || !dir[0]) return -1;
    size_t len = strlen(dir);
    char* tmp = (char*)malloc(len + 1);
    if (!tmp) return -1;
    memcpy(tmp, dir, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            tmp[i] = '\0';
            if (tmp[0]) (void)AT_MKDIR(tmp);
            tmp[i] = (i == len - 1 && (dir[i] == '/' || dir[i] == '\\'))
                         ? dir[i] : '/';
        }
    }
    (void)AT_MKDIR(tmp);
    free(tmp);
    return 0;
}

static int at_default_dir(char* out, size_t cap) {
    const char* d = getenv("ACE_AUTOTUNE_DIR");
    if (d && d[0]) {
        snprintf(out, cap, "%s", d);
        return 1;
    }
#ifdef _WIN32
    const char* base = getenv("LOCALAPPDATA");
    if (!base || !base[0]) base = getenv("TEMP");
    if (!base || !base[0]) return 0;
    snprintf(out, cap, "%s\\agcompute\\autotune", base);
#else
    const char* base = getenv("XDG_CACHE_HOME");
    if (base && base[0]) {
        snprintf(out, cap, "%s/agcompute/autotune", base);
    } else {
        base = getenv("HOME");
        if (!base || !base[0]) return 0;
        snprintf(out, cap, "%s/.cache/agcompute/autotune", base);
    }
#endif
    return 1;
}

static void at_persist_path(ace_device_t dev, char* out, size_t cap) {
    char dir[1024];
    const char* be = (dev && dev->backend && dev->backend->ops.backend_name)
                         ? dev->backend->ops.backend_name : "CPU";
    if (!at_default_dir(dir, sizeof(dir))) {
        snprintf(out, cap, "ace_autotune_%016llx.tbl", at_device_guard_hash(dev));
        return;
    }
    snprintf(out, cap, "%s/%s_%016llx.tbl", dir, be, at_device_guard_hash(dev));
}

/* ============================================================================
 * Version-guarded solution table I/O
 * ============================================================================ */

static int at_parse_record(const char* line, ace_autotune_record_t* r) {
    char kname[128];
    unsigned long long khash = 0, bucket = 0;
    int dtype = 0, dtype2 = 0, block = 0, mt = 0, mr = 0, ol = 0;
    int unroll = 0, tile = 0, fm = 0, bit_exact = 0;
    int mb = 0, carve = 0, vec = 0;
    double gain = 0.0;
    unsigned long long shape_n = 0;
    unsigned long long grid = 0;
    int n = sscanf(line,
                   "%127s %llu %d %d %llu %llu %d %d %d %d %d %d %d %lf %d %d %d %llu %d",
                   kname, &khash, &dtype, &dtype2, &bucket, &shape_n,
                   &block, &mt, &mr, &ol, &unroll, &tile, &fm,
                   &gain, &bit_exact, &mb, &carve, &grid, &vec);
    if ((n != 15 && n != 17 && n != 18 && n != 19) || block <= 0) return 0;
    memset(r, 0, sizeof(*r));
    snprintf(r->kernel_name, sizeof(r->kernel_name), "%s", kname);
    r->kernel_hash = khash;
    r->dtype = dtype;
    r->dtype2 = dtype2;
    r->bucket = bucket;
    r->shape_n = (size_t)shape_n;
    r->choice.block = (size_t)block;
    r->choice.config.max_threads = mt;
    r->choice.config.max_regs = mr;
    r->choice.config.opt_level = ol;
    r->choice.config.unroll = unroll;
    r->choice.config.tile_size = tile;
    r->choice.config.fast_math = fm;
    r->choice.config.min_blocks_per_cu = mb;
    r->choice.config.shared_carveout = carve;
    r->choice.config.vector_width = (n == 19) ? vec : 0;
    r->choice.grid = (n >= 18 && grid > 0 && grid <= (1ull << 30)) ? (size_t)grid : 0;
    r->gain_pct = gain;
    r->bit_exact = bit_exact ? 1 : 0;
    return 1;
}

static void at_format_record(char* buf, size_t cap, const ace_autotune_record_t* r) {
    snprintf(buf, cap,
             "%.127s %llu %d %d %llu %zu %zu %d %d %d %d %d %d %.3f %d %d %d %zu %d",
             r->kernel_name, r->kernel_hash, r->dtype, r->dtype2, r->bucket,
             (size_t)r->shape_n, r->choice.block, r->choice.config.max_threads, r->choice.config.max_regs,
             r->choice.config.opt_level, r->choice.config.unroll,
             r->choice.config.tile_size, r->choice.config.fast_math,
             r->gain_pct, r->bit_exact ? 1 : 0,
             r->choice.config.min_blocks_per_cu, r->choice.config.shared_carveout,
             r->choice.grid, r->choice.config.vector_width);
}

int ace_autotune_read_table(const char* path, ace_device_t dev,
                            ace_autotune_record_t* out, int max_out,
                            int* guard_ok, int* count_out) {
    if (guard_ok) *guard_ok = 0;
    if (count_out) *count_out = 0;
    if (!path || !dev) return 0;
    FILE* f = fopen(path, "r");
    if (!f) return 0;

    unsigned long long expected_guard = at_device_guard_hash(dev);
    int header_ok = 0, guard_match = 0;
    char line[AT_LINE_MAX];
    int count = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (line[0] == '#') {
            if (strncmp(line, ACE_AUTOTUNE_TABLE_MAGIC, strlen(ACE_AUTOTUNE_TABLE_MAGIC)) == 0)
                header_ok = 1;
            unsigned long long g = 0;
            if (sscanf(line, "# guard=%llx", &g) == 1) {
                guard_match = (g == expected_guard);
            }
            continue;
        }
        if (!header_ok || !guard_match) continue;
        ace_autotune_record_t r;
        if (!at_parse_record(line, &r)) continue;
        if (out && count < max_out) out[count] = r;
        count++;
    }
    fclose(f);
    if (guard_ok) *guard_ok = (header_ok && guard_match);
    if (count_out) *count_out = count;
    return (header_ok && guard_match) ? count : 0;
}

int ace_autotune_write_table(const char* path, ace_device_t dev,
                             const ace_autotune_record_t* rows, int count,
                             int merge_existing) {
    if (!path || !dev || (!rows && count > 0) || count < 0) return 0;
    char dir[1024];
    at_dir_of(path, dir, sizeof(dir));
    (void)at_mkdir_p(dir);

    /* 合并同守卫表中已有条目（按 kernel_hash+dtype+dtype2+bucket 覆盖） */
    ace_autotune_record_t merged[AT_MAX_ROWS];
    int total = 0;
    int guard_ok = 0, existing = 0;
    int have = ace_autotune_read_table(path, dev, merged, AT_MAX_ROWS, &guard_ok, &existing);
    if (merge_existing && guard_ok) total = have < AT_MAX_ROWS ? have : AT_MAX_ROWS;

    for (int i = 0; i < count; i++) {
        int idx = -1;
        for (int j = 0; j < total; j++) {
            if (merged[j].kernel_hash == rows[i].kernel_hash &&
                merged[j].dtype == rows[i].dtype && merged[j].dtype2 == rows[i].dtype2 &&
                merged[j].bucket == rows[i].bucket) { idx = j; break; }
        }
        if (idx >= 0) merged[idx] = rows[i];
        else if (total < AT_MAX_ROWS) merged[total++] = rows[i];
    }

    char tmp[1200];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, AT_PID());
    FILE* f = fopen(tmp, "w");
    if (!f) return 0;
    char guard[512];
    ace_autotune_guard_string(dev, guard, sizeof(guard));
    fprintf(f, "%s\n", ACE_AUTOTUNE_TABLE_MAGIC);
    fprintf(f, "# ace_version=%s\n", ACE_VERSION);
    fprintf(f, "# guard=%016llx\n", at_device_guard_hash(dev));
    fprintf(f, "# guard_string=%s\n", guard);
    fprintf(f, "# columns=kernel,kernel_hash,dtype,dtype2,bucket,shape_n,block,max_threads,"
               "max_regs,opt_level,unroll,tile_size,fast_math,gain_pct,bit_exact,"
               "min_blocks,shared_carveout,grid,vector_width\n");
    char buf[AT_LINE_MAX];
    for (int i = 0; i < total; i++) {
        at_format_record(buf, sizeof(buf), &merged[i]);
        fprintf(f, "%s\n", buf);
    }
    if (fclose(f) != 0) { (void)remove(tmp); return 0; }
    return AT_RENAME(tmp, path) == 0;
}

static unsigned long long g_at_seed_guards_loaded[64];
static int g_at_seed_guards_loaded_count = 0;

static void at_ensure_seeds_loaded(ace_device_t dev) {
    unsigned long long dg = at_device_guard_hash(dev);
    AT_LOCK();
    int known = 0;
    for (int i = 0; i < g_at_seed_guards_loaded_count; i++) {
        if (g_at_seed_guards_loaded[i] == dg) { known = 1; break; }
    }
    if (!known && g_at_seed_guards_loaded_count < 64) {
        g_at_seed_guards_loaded[g_at_seed_guards_loaded_count++] = dg;
    }
    AT_UNLOCK();
    if (known) return;

    /* 在锁外读文件与合并，避免非递归互斥锁重入死锁 */
    const char* env_table = getenv("ACE_AUTOTUNE_TABLE");
    if (env_table && env_table[0]) {
        (void)ace_autotune_load_seed_table(env_table, dev, NULL);
    }
    if (at_persist_enabled()) {
        char path[1200];
        at_persist_path(dev, path, sizeof(path));
        (void)ace_autotune_load_seed_table(path, dev, NULL);
    }
}

int ace_autotune_load_seed_table(const char* path, ace_device_t dev, int* loaded_entries) {
    if (loaded_entries) *loaded_entries = 0;
    ace_autotune_record_t rows[AT_MAX_ROWS];
    int guard_ok = 0, count = 0;
    int have = ace_autotune_read_table(path, dev, rows, AT_MAX_ROWS, &guard_ok, &count);
    if (!guard_ok || have <= 0) return 0; /* 版本/设备失配：静默回退 */

    unsigned long long dg = at_device_guard_hash(dev);
    int added = 0;
    AT_LOCK();
    for (int i = 0; i < have && g_at_seed_count < AT_MAX_SEEDS; i++) {
        /* 离线表采纳门禁：逐位一致且实测增益 ≥3%，否则忽略该行 */
        if (!rows[i].bit_exact || rows[i].gain_pct < ACE_AUTOTUNE_MIN_GAIN_PCT) continue;
        if (rows[i].choice.block == 0) continue;
        int dup = 0;
        for (int j = 0; j < g_at_seed_count; j++) {
            if (g_at_seeds[j].device_guard == dg &&
                g_at_seeds[j].rec.kernel_hash == rows[i].kernel_hash &&
                g_at_seeds[j].rec.dtype == rows[i].dtype &&
                g_at_seeds[j].rec.dtype2 == rows[i].dtype2 &&
                g_at_seeds[j].rec.bucket == rows[i].bucket) { dup = 1; break; }
        }
        if (dup) continue;
        g_at_seeds[g_at_seed_count].device_guard = dg;
        g_at_seeds[g_at_seed_count].rec = rows[i];
        g_at_seed_count++;
        added++;
    }
    AT_UNLOCK();
    if (loaded_entries) *loaded_entries = added;
    return added;
}

static int at_lookup_seed_key(ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
                              ace_device_t dev, unsigned long long bucket,
                              ace_autotune_choice_t* out) {
    unsigned long long dg = at_device_guard_hash(dev);
    unsigned long long kh = ace_autotune_kernel_hash(kernel);
    AT_LOCK();
    for (int i = 0; i < g_at_seed_count; i++) {
        const ace_autotune_record_t* r = &g_at_seeds[i].rec;
        if (g_at_seeds[i].device_guard == dg && r->kernel_hash == kh &&
            r->dtype == (int)dtype && r->dtype2 == (int)dtype2 &&
            r->bucket == bucket) {
            if (out) *out = r->choice;
            AT_UNLOCK();
            return 1;
        }
    }
    AT_UNLOCK();
    return 0;
}

int ace_autotune_lookup_seed(ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
                             ace_device_t dev, size_t bucket, ace_autotune_choice_t* out) {
    return at_lookup_seed_key(kernel, dtype, dtype2, dev,
                              (unsigned long long)bucket, out);
}

/* ============================================================================
 * Candidate generation from calibrated device properties (OPT-A09)
 * ============================================================================ */

int ace_autotune_supports_compile_cfg(ace_device_t dev) {
    const char* be = (dev && dev->backend) ? dev->backend->ops.backend_name : NULL;
    /* CPU 后端运行预编译函数指针，不消费 JIT ace_compile_config_t */
    return be && strcmp(be, "CPU") != 0;
}

static int at_choice_equal(const ace_autotune_choice_t* a, const ace_autotune_choice_t* b);
static void at_push_choice(ace_autotune_choice_t* out, int* count, int max,
                           const ace_autotune_choice_t* c);

/* 源码标识符（非子串）检测：避免误判 ACE_TILE_EXTRA 之类的近似名 */
static int at_src_has_ident(const char* src, const char* ident) {
    if (!src || !ident || !ident[0]) return 0;
    size_t n = strlen(ident);
    const char* p = src;
    while ((p = strstr(p, ident)) != NULL) {
        int before_ok = (p == src) ||
            !(isalnum((unsigned char)p[-1]) || p[-1] == '_');
        unsigned char after = (unsigned char)p[n];
        int after_ok = !(isalnum(after) || after == '_');
        if (before_ok && after_ok) return 1;
        p += n;
    }
    return 0;
}

int ace_autotune_kernel_tunables(ace_kernel_t kernel) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !tmpl->src) return 0;
    if (tmpl->tunable_mask >= 0) return tmpl->tunable_mask;
    int mask = 0;
    if (at_src_has_ident(tmpl->src, "ACE_TILE")) mask |= ACE_AUTOTUNE_KNOB_TILE;
    if (at_src_has_ident(tmpl->src, "ACE_UNROLL")) mask |= ACE_AUTOTUNE_KNOB_UNROLL;
    if (at_src_has_ident(tmpl->src, "ACE_VEC_WIDTH") ||
        at_src_has_ident(tmpl->src, "ACE_VEC_LOAD") ||
        at_src_has_ident(tmpl->src, "ACE_VEC_STORE")) mask |= ACE_AUTOTUNE_KNOB_VECTOR;
    tmpl->tunable_mask = mask;
    return mask;
}

/* 网格步进内核检测：源码引用 NBLOCKS 或 GRID_X 即表明启动网格大小参与了
 * 索引计算（典型模式 for (i = GID; i < n; i += NBLOCKS * BSIZE)），只有这类
 * 内核才允许把 1D grid 大小作为自动调优维度；普通 GID<n 内核改小 grid 会
 * 漏算元素。即使检测命中，所有候选仍须通过逐位一致门禁才会被采纳。 */
static int at_kernel_grid_stride(ace_kernel_t kernel) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !tmpl->src) return 0;
    if (tmpl->grid_stride >= 0) return tmpl->grid_stride;
    int v = (at_src_has_ident(tmpl->src, "NBLOCKS") ||
             at_src_has_ident(tmpl->src, "GRID_X")) ? 1 : 0;
    tmpl->grid_stride = v;
    return v;
}

/* 由选择项构造 1D 启动配置：block 生效；grid>0 时覆盖 grid[0]（网格步进
 * 内核的持久化网格候选），并按当前形状裁剪到默认满网格以内，避免多余空闲块。 */
static ace_launch_config_t at_choice_launch(size_t n, const ace_autotune_choice_t* c) {
    ace_launch_config_t cfg = ace_launch_1d(n, c->block);
    if (c->grid > 0 && c->block > 0) {
        size_t full = (n + c->block - 1) / c->block;
        size_t g = c->grid;
        if (full > 0 && g > full) g = full;
        if (g < 1) g = 1;
        cfg.grid[0] = g;
    }
    return cfg;
}

/* 设备画像推导的分块候选（2 的幂，上限随 wave 宽度扩展；无 wave 时上限 64）。
 * 与 ACE_TILE 的语义无关，只提供覆盖常见 tile 规模的一小组试验值，
 * 由实测门禁筛选，避免内核作者手工枚举。 */
static int at_tile_values(const ace_device_profile_t* prof, int* out, int max_out) {
    int max_tile = (prof && prof->has_wave) ? (int)(prof->wave * 2) : 64;
    if (max_tile < 32) max_tile = 32;
    if (max_tile > 128) max_tile = 128;
    int n = 0;
    for (int t = 4; t <= max_tile && n < max_out; t <<= 1) out[n++] = t;
    return n;
}

/* 解析内核源码中 ACE_SHARED(type, name, count) 的字面量元素数，取最小值
 * 作为自动调优块候选的安全上界（0 = 未发现字面量/不限制）。内核常以
 * ACE_SHARED 声明按 LID 索引的工作区，若调优试验把块扩大到数组容量以上
 * 会触发越界（CUDA 上为粘性非法地址错误），因此在候选生成阶段保守裁剪。
 * 仅接受纯十进制字面量且后随右括号的声明；宏/表达式则视为未知不限制。 */
static int at_shared_block_cap(ace_kernel_t kernel) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !tmpl->src) return 0;
    if (tmpl->shared_block_cap >= 0) return tmpl->shared_block_cap;
    const char* src = tmpl->src;
    int cap = 0;
    const char* p = src;
    while ((p = strstr(p, "ACE_SHARED(")) != NULL) {
        const char* q = p + strlen("ACE_SHARED(");
        int depth = 0;
        const char* comma2 = NULL;
        int commas = 0;
        const char* end = NULL;
        for (const char* c = q; *c; c++) {
            if (*c == '(') depth++;
            else if (*c == ')') {
                if (depth == 0) { end = c; break; }
                depth--;
            } else if (*c == ',' && depth == 0) {
                commas++;
                if (commas == 2) comma2 = c + 1;
            }
        }
        if (comma2 && end && comma2 < end) {
            const char* d = comma2;
            while (d < end && (*d == ' ' || *d == '\t' || *d == '\n' || *d == '\r')) d++;
            int val = 0;
            int digits = 0;
            while (d < end && isdigit((unsigned char)*d)) {
                val = val * 10 + (*d - '0');
                digits++;
                d++;
            }
            while (d < end && (*d == ' ' || *d == '\t')) d++;
            if (digits > 0 && d == end && val > 0) {
                if (cap == 0 || val < cap) cap = val;
            }
        }
        p = q;
    }
    tmpl->shared_block_cap = cap;
    return cap;
}

/* OPT-A09：校准实测偏好向量宽度优先探索（仅调整顺序，不改变逐位一致 +
 * ≥3% 增益门禁）。校准不可用时保持默认 {2,4}。 */
static void at_vector_values(ace_device_t dev, int vvals[2]) {
    vvals[0] = 2;
    vvals[1] = 4;
    ace_device_calibration_t cal;
    if (dev && ace_device_calibration_get(dev, &cal) &&
        (cal.preferred_vector_width == 2 || cal.preferred_vector_width == 4)) {
        vvals[0] = cal.preferred_vector_width;
        vvals[1] = cal.preferred_vector_width == 2 ? 4 : 2;
    }
}

/* 设备画像推导的目标驻留工作组数候选（每个 CU 同时驻留的块数）。
 * slots = 每 CU 可驻留线程 / 当前块线程；只取保守的 2 与接近满占用的上限，
 * 交由逐位一致 + ≥3% 增益门禁筛选，避免凭空臆造硬件事实。 */
static int at_min_blocks_values(const ace_device_profile_t* prof, size_t block,
                                int* out, int max_out) {
    if (!prof || block == 0 || prof->threads_per_cu == 0 || max_out <= 0) return 0;
    size_t slots = prof->threads_per_cu / block;
    if (slots < 2) return 0;
    if (slots > 8) slots = 8;
    int n = 0;
    out[n++] = 2;
    if (slots > 2 && n < max_out) out[n++] = (int)slots;
    return n;
}

/* 固定几何（显式 block / 多维自动几何）下的编译配置候选生成：
 * 只写后端 compile_knobs 声明的字段，且只对内核源码实际引用的调优宏
 * （ACE_TILE/ACE_UNROLL）生成对应维度的变体；其余通用后端字段一并探索。
 * 块尺寸不变，交给实测门禁判断是否值得采纳。 */
static int at_fixed_compile_candidates(ace_device_t dev, ace_kernel_t kernel,
                                       const ace_device_profile_t* prof, size_t block,
                                       int tunables, ace_autotune_choice_t* out, int max_out) {
    if (!out || max_out <= 0 || !dev || !dev->backend || !prof) return 0;
    unsigned int knobs = dev->backend->ops.compile_knobs;
    if (!knobs) return 0;
    int count = 0;
    ace_autotune_choice_t c;
    memset(&c, 0, sizeof(c));
    c.block = block;
    c.config = ace_compile_default();

    if ((knobs & ACE_COMPILE_KNOB_UNROLL) && (tunables & ACE_AUTOTUNE_KNOB_UNROLL)) {
        const int uvals[3] = { 2, 4, 8 };
        int nu = 1;
        if (prof->arch_tier >= ACE_ARCH_TIER_MODERN) nu = 2;
        if (prof->arch_tier >= ACE_ARCH_TIER_ADVANCED) nu = 3;
        for (int u = 0; u < nu && count < max_out; u++) {
            c.config = ace_compile_default();
            c.config.unroll = uvals[u];
            at_push_choice(out, &count, max_out, &c);
        }
    }
    if ((knobs & ACE_COMPILE_KNOB_TILE) && (tunables & ACE_AUTOTUNE_KNOB_TILE)) {
        int tiles[8];
        int nt = at_tile_values(prof, tiles, 6);
        for (int ti = 0; ti < nt && count < max_out; ti++) {
            c.config = ace_compile_default();
            c.config.tile_size = tiles[ti];
            at_push_choice(out, &count, max_out, &c);
        }
    }
    if ((knobs & ACE_COMPILE_KNOB_VECTOR_WIDTH) && (tunables & ACE_AUTOTUNE_KNOB_VECTOR)) {
        /* OPT-C12：内核引用 ACE_VEC_WIDTH / ACE_VEC_LOAD / ACE_VEC_STORE，
         * 探索每线程 2/4 分量向量访存；默认 1 为基线，逐位一致门禁兜底。 */
        int vvals[2];
        at_vector_values(dev, vvals);
        for (int vi = 0; vi < 2 && count < max_out; vi++) {
            c.config = ace_compile_default();
            c.config.vector_width = vvals[vi];
            at_push_choice(out, &count, max_out, &c);
        }
    }
    if ((knobs & ACE_COMPILE_KNOB_FAST_MATH) && count < max_out) {
        c.config = ace_compile_default();
        c.config.fast_math = 1;
        at_push_choice(out, &count, max_out, &c);
    }
    if ((knobs & ACE_COMPILE_KNOB_MAX_THREADS) && count < max_out) {
        if (prof->thread_limit >= block && prof->thread_limit <= 65536) {
            c.config = ace_compile_default();
            c.config.max_threads = (int)prof->thread_limit;
            at_push_choice(out, &count, max_out, &c);
        }
    }
    if ((knobs & ACE_COMPILE_KNOB_MAX_REGS) && count < max_out) {
        c.config = ace_compile_default();
        if (prof->resident_waves >= 32) c.config.max_regs = 64;
        else if (prof->resident_waves >= 16) c.config.max_regs = 96;
        else c.config.max_regs = 128;
        at_push_choice(out, &count, max_out, &c);
    }
    if ((knobs & ACE_COMPILE_KNOB_OPT_LEVEL) && count < max_out) {
        c.config = ace_compile_default();
        c.config.opt_level = prof->arch_tier >= ACE_ARCH_TIER_MODERN ? 3 : 2;
        at_push_choice(out, &count, max_out, &c);
    }
    if ((knobs & ACE_COMPILE_KNOB_MIN_BLOCKS) && count < max_out) {
        int mb[4];
        int nmb = at_min_blocks_values(prof, block, mb, 4);
        for (int i = 0; i < nmb && count < max_out; i++) {
            c.config = ace_compile_default();
            c.config.min_blocks_per_cu = mb[i];
            at_push_choice(out, &count, max_out, &c);
        }
    }
    if ((knobs & ACE_COMPILE_KNOB_CARVEOUT) && count < max_out &&
        kernel && ace_kernel_needs_block(kernel)) {
        c.config = ace_compile_default();
        c.config.shared_carveout = 100;
        at_push_choice(out, &count, max_out, &c);
    }
    return count;
}

int ace_autotune_compile_candidates(ace_device_t dev, ace_kernel_t kernel,
                                    size_t block, ace_autotune_choice_t* out, int max_out) {
    if (!out || max_out <= 0 || block == 0) return 0;
    if (!dev || !dev->backend || !ace_autotune_supports_compile_cfg(dev)) return 0;
    unsigned int knobs = dev->backend->ops.compile_knobs;
    if (!knobs) return 0;
    int tunables = ace_autotune_kernel_tunables(kernel);
    if (!tunables) return 0;
    ace_device_profile_t prof;
    if (!ace_device_profile_get(dev, &prof) || prof.is_cpu) return 0;
    return at_fixed_compile_candidates(dev, kernel, &prof, block, tunables, out, max_out);
}

static void at_push_block(size_t* pool, int* npool, int max,
                          size_t b, const ace_device_profile_t* prof) {
    if (!pool || !npool || b == 0 || *npool >= max) return;
    if (prof && prof->valid) {
        if (prof->thread_limit > 0 && b > prof->thread_limit) return;
        if (prof->has_wave && (b % prof->wave) != 0) return;
    }
    for (int i = 0; i < *npool; i++)
        if (pool[i] == b) return;
    pool[(*npool)++] = b;
}

int ace_autotune_candidates(ace_device_t dev, ace_kernel_t kernel, size_t n,
                            ace_autotune_choice_t* out, int max_out) {
    if (!out || max_out <= 0) return 0;
    ace_device_profile_t prof;
    int ok = dev && ace_device_profile_get(dev, &prof);
    size_t pool[16];
    int npool = 0;
    int needs_block = ok && ace_kernel_needs_block(kernel);

    /* 默认启发式（OPT-O10/B19）始终作为基线首项 */
    pool[npool++] = ace_device_auto_launch_1d(dev, kernel, n).block[0];

    /* ACE_SHARED 字面量容量作为自动块候选的安全上限（基线首项始终保留） */
    int shared_cap = at_shared_block_cap(kernel);
    if (ok && shared_cap > 0 &&
        (prof.thread_limit == 0 || (size_t)shared_cap < prof.thread_limit)) {
        prof.thread_limit = (size_t)shared_cap;
    }

    /* OPT-A09：优先探索实测校准出的最快块大小；仍受波对齐/线程上限与
     * 逐位一致 + ≥3% 增益门禁约束，不改变默认启发式基线首项。 */
    if (ok && !prof.is_cpu) {
        ace_device_calibration_t cal;
        if (ace_device_calibration_get(dev, &cal) && cal.preferred_block > 0)
            at_push_block(pool, &npool, 16, cal.preferred_block, &prof);
    }

    if (ok) {
        if (prof.is_cpu) {
            if (needs_block) {
                /* CPU 软件 SIMT 块级：团队规模受块内屏障成本约束，候选
                 * 上限与 1D 启发式一致（[4,64]，并受设备线程上限约束）。 */
                size_t cap = prof.thread_limit < 64 ? prof.thread_limit : 64;
                for (size_t b = 4; b <= cap && b <= 256; b <<= 1)
                    at_push_block(pool, &npool, 16, b, &prof);
            } else {
                size_t lim = prof.thread_limit < 256 ? prof.thread_limit : 256;
                for (size_t b = 16; b <= lim; b <<= 1)
                    at_push_block(pool, &npool, 16, b, &prof);
            }
        } else if (prof.has_wave) {
            /* 硬件 wave 设备：候选按 wave 整数倍递增，上限取单块线程
             * 上限与该设备可并发的 wave 数（未知时仍受线程上限约束）。 */
            size_t lim = prof.thread_limit;
            size_t max_waves = lim / prof.wave;
            if (max_waves == 0) max_waves = 1;
            for (size_t k = 1; k <= 32 && k <= max_waves; k <<= 1)
                at_push_block(pool, &npool, 16, prof.wave * k, &prof);
            size_t top = max_waves * prof.wave;
            if (top > 0) at_push_block(pool, &npool, 16, top, &prof);
        } else {
            /* 无 wave 上报的设备：不假定硬件宽度，使用保守的 2 的幂序列 */
            size_t lim = prof.thread_limit;
            const size_t vals[] = {16, 32, 64, 128, 256};
            for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++)
                if (vals[i] <= lim) at_push_block(pool, &npool, 16, vals[i], &prof);
        }
    } else {
        const size_t vals[] = {16, 32, 64, 128, 256};
        for (size_t i = 0; i < sizeof(vals)/sizeof(vals[0]); i++)
            at_push_block(pool, &npool, 16, vals[i], NULL);
    }

    int count = npool < max_out ? npool : max_out;
    for (int i = 0; i < count; i++) {
        out[i].block = pool[i];
        out[i].config = ace_compile_default();
        out[i].grid = 0;
    }
    return count;
}

/* 把候选加入搜索空间（按 block+config 去重，保持插入顺序/预算）。 */
static void at_push_choice(ace_autotune_choice_t* out, int* count, int max,
                           const ace_autotune_choice_t* c) {
    if (!out || !count || !c || *count >= max) return;
    for (int i = 0; i < *count; i++)
        if (at_choice_equal(&out[i], c)) return;
    out[(*count)++] = *c;
}

/* 完整搜索空间：块候选来自设备画像，编译配置候选只包含后端 ops 中如实
 * 声明会消费的字段，并从设备画像（wave/线程上限/驻留 wave 数/架构分层）
 * 推导取值。所有非默认配置仍需逐位一致与 ≥3% 增益门禁才会被采纳。 */
int ace_autotune_search_candidates(ace_device_t dev, ace_kernel_t kernel, size_t n,
                                   ace_autotune_choice_t* out, int max_out) {
    if (!out || max_out <= 0) return 0;
    ace_autotune_choice_t blocks[16];
    int nb = ace_autotune_candidates(dev, kernel, n, blocks, 16);
    int count = 0;
    for (int i = 0; i < nb && count < max_out; i++) at_push_choice(out, &count, max_out, &blocks[i]);

    /* 持久化网格策略候选（OPT-O03/O12）：仅对网格步进内核（源码引用
     * NBLOCKS/GRID_X）探索小于默认满网格的 grid 规模，起点为设备校准/画像
     * 推导的饱和驻留网格（ace_device_suggest_grid，Vulkan 等占位 compute_units
     * 由 OPT-A09 有效并行度探针修正），再按 2/4 倍覆盖中间策略区间；默认满
     * 网格仍是基线，所有候选经逐位一致与 ≥3% 增益门禁。 */
    if (kernel && nb > 0 && n > 0 && count < max_out && at_kernel_grid_stride(kernel)) {
        size_t b0 = blocks[0].block;
        size_t full = b0 ? (n + b0 - 1) / b0 : 0;
        if (full > 1) {
            size_t pg = ace_device_suggest_grid(dev, b0);
            if (pg < 1) pg = 1;
            for (int mult = 1; mult <= 4 && count < max_out; mult <<= 1) {
                size_t g = pg > ((size_t)-1) / (size_t)mult ? (size_t)-1 : pg * (size_t)mult;
                if (g >= full) break;
                ace_autotune_choice_t gc;
                memset(&gc, 0, sizeof(gc));
                gc.block = b0;
                gc.config = ace_compile_default();
                gc.grid = g;
                at_push_choice(out, &count, max_out, &gc);
            }
        }
    }

    unsigned int knobs = (dev && dev->backend) ? dev->backend->ops.compile_knobs : 0u;
    ace_device_profile_t prof;
    if (!knobs || !dev || !ace_device_profile_get(dev, &prof)) return count;
    if (prof.is_cpu || !ace_autotune_supports_compile_cfg(dev)) return count;
    int tunables = ace_autotune_kernel_tunables(kernel);

    /* 编译配置变体优先绑定启发式基线块，其次绑定首个替代块；每个变体
     * 只改动后端实际消费的单个字段（坐标搜索，避免组合爆炸）。 */
    int nbase = nb < 2 ? nb : 2;
    for (int bi = 0; bi < nbase && count < max_out; bi++) {
        size_t b = blocks[bi].block;
        ace_autotune_choice_t c = { b, ace_compile_default(), 0 };

        if ((knobs & ACE_COMPILE_KNOB_UNROLL) && (tunables & ACE_AUTOTUNE_KNOB_UNROLL)) {
            int uvals[3] = {2, 4, 8};
            int nu = 1;
            if (prof.arch_tier >= ACE_ARCH_TIER_MODERN) nu = 2;
            if (prof.arch_tier >= ACE_ARCH_TIER_ADVANCED) nu = 3;
            for (int u = 0; u < nu && count < max_out; u++) {
                c.config = ace_compile_default();
                c.config.unroll = uvals[u];
                at_push_choice(out, &count, max_out, &c);
            }
        }
        if ((knobs & ACE_COMPILE_KNOB_TILE) && (tunables & ACE_AUTOTUNE_KNOB_TILE) &&
            count < max_out) {
            /* 内核显式以 ACE_TILE 参数化：探索设备画像允许的 tile 序列 */
            int tiles[8];
            int nt = at_tile_values(&prof, tiles, 6);
            for (int ti = 0; ti < nt && count < max_out; ti++) {
                c.config = ace_compile_default();
                c.config.tile_size = tiles[ti];
                at_push_choice(out, &count, max_out, &c);
            }
        }
        if (bi == 0 && (knobs & ACE_COMPILE_KNOB_VECTOR_WIDTH) &&
            (tunables & ACE_AUTOTUNE_KNOB_VECTOR) && count < max_out) {
            /* OPT-C12：向量宽度维度绑定启发式基线块，逐位一致 + ≥3% 增益门禁。
             * OPT-A09：校准实测偏好宽度优先探索（仅调整顺序，不改变门禁）。 */
            int vvals[2];
            at_vector_values(dev, vvals);
            for (int vi = 0; vi < 2 && count < max_out; vi++) {
                c.config = ace_compile_default();
                c.config.vector_width = vvals[vi];
                at_push_choice(out, &count, max_out, &c);
            }
        }
        if ((knobs & ACE_COMPILE_KNOB_FAST_MATH) && count < max_out) {
            c.config = ace_compile_default();
            c.config.fast_math = 1;
            at_push_choice(out, &count, max_out, &c);
        }
        if ((knobs & ACE_COMPILE_KNOB_MAX_THREADS) && count < max_out) {
            /* 以设备单块安全线程上限作为 launch bounds 候选（需覆盖当前块）。 */
            if (prof.thread_limit >= b && prof.thread_limit <= 65536) {
                c.config = ace_compile_default();
                c.config.max_threads = (int)prof.thread_limit;
                at_push_choice(out, &count, max_out, &c);
            }
        }
        if ((knobs & ACE_COMPILE_KNOB_MAX_REGS) && count < max_out) {
            /* 驻留 wave 越多（线程并发越高），越需要收紧单线程寄存器预算；
             * 取值只作为试验候选，最终由实测门禁决定是否采纳。 */
            c.config = ace_compile_default();
            if (prof.resident_waves >= 32) c.config.max_regs = 64;
            else if (prof.resident_waves >= 16) c.config.max_regs = 96;
            else c.config.max_regs = 128;
            at_push_choice(out, &count, max_out, &c);
        }
        if ((knobs & ACE_COMPILE_KNOB_OPT_LEVEL) && count < max_out) {
            c.config = ace_compile_default();
            c.config.opt_level = prof.arch_tier >= ACE_ARCH_TIER_MODERN ? 3 : 2;
            at_push_choice(out, &count, max_out, &c);
        }
        if ((knobs & ACE_COMPILE_KNOB_MIN_BLOCKS) && count < max_out) {
            int mb[4];
            int nmb = at_min_blocks_values(&prof, b, mb, 4);
            for (int mi = 0; mi < nmb && count < max_out; mi++) {
                c.config = ace_compile_default();
                c.config.min_blocks_per_cu = mb[mi];
                at_push_choice(out, &count, max_out, &c);
            }
        }
        if (bi == 0 && (knobs & ACE_COMPILE_KNOB_CARVEOUT) && count < max_out &&
            kernel && ace_kernel_needs_block(kernel)) {
            /* 块级内核探索共享内存优先的 carveout 偏好；L1 敏感内核会由门禁拒绝 */
            c.config = ace_compile_default();
            c.config.shared_carveout = 100;
            at_push_choice(out, &count, max_out, &c);
        }
    }
    return count;
}

/* ============================================================================
 * Measurement session: private buffers + internal event timing + bit-exact gate
 * ============================================================================ */

struct ace_autotune_session_s {
    ace_device_t dev;
    ace_kernel_def_t kdef;
    ace_compile_config_t eff_config;
    size_t n;
    int nargs;
    int nbufs;
    void** args;
    size_t* arg_sizes;
    struct ace_buffer_** priv;
    size_t* buf_len;
    int* buf_arg;
    unsigned char** initial_in;
    unsigned char** baseline_out;
    unsigned char** cand_out;
    ace_stream_t stream;
    ace_event_t ev0;
    ace_event_t ev1;
    ace_autotune_choice_t baseline;
    double baseline_us;
    int baseline_ready;
    int valid;
    ace_launch_config_t geom;   /* 固定几何调优：候选共用该 grid/block/shared_mem */
    int has_geom;
};

static ace_error_t at_launch(ace_autotune_session_t* s, const ace_autotune_choice_t* choice,
                             int repeats) {
    if (!s || !choice || repeats <= 0) return ACE_ERROR_INVALID;
    const ace_backend_ops_t* ops = &s->dev->backend->ops;
    ace_kernel_def_t def = s->kdef;
    s->eff_config = choice->config;
    def.config = (ace_autotune_supports_compile_cfg(s->dev) && at_config_nondefault(&choice->config))
                     ? &s->eff_config : NULL;
    ace_launch_config_t cfg;
    if (s->has_geom) {
        cfg = s->geom;
    } else {
        cfg = ace_launch_1d(s->n, choice->block);
        size_t g = choice->grid;
        if (g > 0) {
            size_t full = (s->n + choice->block - 1) / choice->block;
            if (full > 0 && g > full) g = full;
            if (g < 1) g = 1;
            cfg.grid[0] = g;
        }
        if (cfg.grid[0] == 0) cfg.grid[0] = 1;
    }
    void* stream_handle = s->stream ? s->stream->handle : NULL;

    for (int r = 0; r < repeats; r++) {
        ace_error_t err;
        if (ops->kernel_launch_async) {
            err = ops->kernel_launch_async(s->dev->handle, &def, &cfg,
                                           s->args, s->arg_sizes, s->nargs, stream_handle);
        } else if (ops->kernel_launch) {
            err = ops->kernel_launch(s->dev->handle, &def, &cfg,
                                     s->args, s->arg_sizes, s->nargs);
        } else {
            return ACE_ERROR_NOT_SUPPORTED;
        }
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
}

static ace_error_t at_sync_all(ace_autotune_session_t* s) {
    if (!s || !s->dev) return ACE_ERROR_INVALID;
    if (s->stream) {
        ace_error_t err = ace_stream_sync(s->stream);
        if (err == ACE_OK) return ACE_OK;
    }
    return ace_device_sync(s->dev);
}

static ace_error_t at_restore(ace_autotune_session_t* s, unsigned char** src) {
    for (int i = 0; i < s->nbufs; i++) {
        if (s->buf_len[i] == 0) continue;
        ace_error_t err = ace_buffer_write(s->priv[i], src[i], s->buf_len[i]);
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
}

/* 恢复私有缓冲并确保拷入对内部流可见：ace_buffer_write 走宿主→设备默认流
 * 拷贝（CUDA 页锁定外的页内存 HtoD 返回时 DMA 仍在排队），而测量在自建非阻塞流
 * 上启动，默认流与非阻塞流之间没有顺序保证；不设备级同步就可能在输入尚未到位
 * 时启动内核，或让迟到的拷贝覆盖刚写出的输出（表现为间歇性逐位不一致）。
 * 仅在存在独立内部流时需要；无流时走同步启动路径，默认流本身有序。 */
static ace_error_t at_restore_synced(ace_autotune_session_t* s, unsigned char** src) {
    ace_error_t err = at_restore(s, src);
    if (err != ACE_OK) return err;
    if (s->stream && s->dev && s->dev->backend && s->dev->backend->ops.finish)
        err = ace_device_sync(s->dev);
    return err;
}

static ace_error_t at_read_private(ace_autotune_session_t* s, unsigned char** dst) {
    for (int i = 0; i < s->nbufs; i++) {
        if (s->buf_len[i] == 0) continue;
        ace_error_t err = ace_buffer_read(s->priv[i], dst[i], s->buf_len[i]);
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
}

static double at_timed_launch(ace_autotune_session_t* s, const ace_autotune_choice_t* choice,
                              int repeats, ace_error_t* out_err) {
    ace_error_t err = at_restore_synced(s, s->initial_in);
    if (err != ACE_OK) { *out_err = err; return 0.0; }

    /* 内部流事件定界 + 宿主单调时钟：事件包住整批启动，ev1 同步后停止计时，
     * 不经过 ace_profile_begin/end，因此宿主侧剖析回调零污染。 */
    double t0 = ace_host_now_us();
    if (s->ev0 && s->ev1) (void)ace_event_record(s->stream, s->ev0);
    err = at_launch(s, choice, repeats);
    if (s->ev0 && s->ev1) {
        if (err == ACE_OK) err = ace_event_record(s->stream, s->ev1);
        if (err == ACE_OK) err = ace_event_sync(s->ev1);
    } else if (err == ACE_OK) {
        err = at_sync_all(s);
    }
    double us = ace_host_now_us() - t0;
    *out_err = err;
    return err == ACE_OK ? (us / (double)repeats) : 0.0;
}

static int at_choice_equal(const ace_autotune_choice_t* a, const ace_autotune_choice_t* b) {
    return a->block == b->block &&
           a->grid == b->grid &&
           a->config.tile_size == b->config.tile_size &&
           a->config.unroll == b->config.unroll &&
           a->config.fast_math == b->config.fast_math &&
           a->config.flags == b->config.flags &&
           a->config.max_threads == b->config.max_threads &&
           a->config.max_regs == b->config.max_regs &&
           a->config.opt_level == b->config.opt_level &&
           a->config.min_blocks_per_cu == b->config.min_blocks_per_cu &&
           a->config.shared_carveout == b->config.shared_carveout &&
           a->config.vector_width == b->config.vector_width;
}

/* min-of-batches：多批计时取最小值，抑制宿主调度与频率抖动 */
static double at_measure_min(ace_autotune_session_t* s, const ace_autotune_choice_t* choice,
                             int repeats, ace_error_t* out_err) {
    const int batches = 3;
    double best = 0.0;
    for (int b = 0; b < batches; b++) {
        double us = at_timed_launch(s, choice, repeats, out_err);
        if (*out_err != ACE_OK) return 0.0;
        if (b == 0 || us < best) best = us;
    }
    return best;
}

static ace_error_t at_warmup(ace_autotune_session_t* s, const ace_autotune_choice_t* choice) {
    /* 未计时预热：使 JIT 编译发生在计时区间之外 */
    ace_error_t err = at_restore_synced(s, s->initial_in);
    if (err != ACE_OK) return err;
    err = at_launch(s, choice, 1);
    if (err == ACE_OK) err = at_sync_all(s);
    return err;
}

static int at_outputs_equal(const ace_autotune_session_t* s, unsigned char** cand_out) {
    for (int i = 0; i < s->nbufs; i++) {
        if (memcmp(s->baseline_out[i], cand_out[i], s->buf_len[i]) != 0) return 0;
    }
    return 1;
}

static ace_autotune_session_t* at_session_create_impl(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    size_t n, const ace_launch_config_t* geom,
    void** args, const size_t* sizes, int nargs,
    const ace_autotune_choice_t* baseline) {
    if (!dev || !kernel || !dev->backend || !args || !sizes || nargs <= 0 ||
        nargs > AT_MAX_INVOKE_ARGS || !baseline) return NULL;
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !tmpl->src) return NULL;

    ace_autotune_session_t* s = (ace_autotune_session_t*)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->dev = dev;
    s->n = n;
    s->nargs = nargs;
    s->baseline = *baseline;
    if (geom) {
        s->geom = *geom;
        s->geom.dtype2 = dtype2;
        s->has_geom = 1;
    }

    s->kdef.id = (int)(intptr_t)kernel;
    s->kdef.name = tmpl->name;
    s->kdef.src = tmpl->src;
    s->kdef.dtype = (int)dtype;
    s->kdef.dtype2 = (int)dtype2;
    s->kdef.cpu_launch = tmpl->cpu_launch;
    s->kdef.config = NULL;
    s->kdef.shared_mem = geom ? geom->shared_mem : 0;

    s->args = (void**)calloc((size_t)nargs, sizeof(void*));
    s->arg_sizes = (size_t*)calloc((size_t)nargs, sizeof(size_t));
    s->priv = (struct ace_buffer_**)calloc((size_t)nargs, sizeof(*s->priv));
    s->buf_len = (size_t*)calloc((size_t)nargs, sizeof(size_t));
    s->buf_arg = (int*)calloc((size_t)nargs, sizeof(int));
    s->initial_in = (unsigned char**)calloc((size_t)nargs, sizeof(*s->initial_in));
    s->baseline_out = (unsigned char**)calloc((size_t)nargs, sizeof(*s->baseline_out));
    s->cand_out = (unsigned char**)calloc((size_t)nargs, sizeof(*s->cand_out));
    if (!s->args || !s->arg_sizes || !s->priv || !s->buf_len || !s->buf_arg ||
        !s->initial_in || !s->baseline_out || !s->cand_out) {
        ace_autotune_session_destroy(s);
        return NULL;
    }
    memcpy(s->arg_sizes, sizes, (size_t)nargs * sizeof(size_t));

    size_t total_bytes = 0;
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] != ACE_ARG_BUFFER) {
            /* 标量参数：透传调用方指针（生命周期覆盖同步会话测量过程） */
            s->args[i] = args[i];
            s->arg_sizes[i] = sizes[i];
            continue;
        }
        struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
        if (!buf) { s->args[i] = NULL; s->arg_sizes[i] = 0; continue; }
        size_t len = buf->size; /* 视图 size 即视图长度，偏移由 ace_buffer_read/write 处理 */
        if (len > ACE_AUTOTUNE_MAX_SNAPSHOT - total_bytes) {
            ace_autotune_session_destroy(s);
            return NULL; /* 快照超限：放弃调优，保持调用方语义 */
        }
        total_bytes += len;

        unsigned char* host = len ? (unsigned char*)malloc(len) : NULL;
        if (len && !host) { ace_autotune_session_destroy(s); return NULL; }
        ace_error_t err = len ? ace_buffer_read(buf, host, len) : ACE_OK;
        struct ace_buffer_* priv = NULL;
        if (err == ACE_OK) {
            err = ace_buffer_alloc(dev, len ? len : 1, &priv);
            if (err == ACE_OK && len) err = ace_buffer_write(priv, host, len);
        }
        if (err != ACE_OK) {
            free(host);
            if (priv) ace_buffer_free(priv);
            ace_autotune_session_destroy(s);
            return NULL;
        }
        int k = s->nbufs++;
        s->buf_arg[k] = i;
        s->priv[k] = priv;
        s->buf_len[k] = len;
        s->initial_in[k] = host;
        s->baseline_out[k] = len ? (unsigned char*)malloc(len) : NULL;
        s->cand_out[k] = len ? (unsigned char*)malloc(len) : NULL;
        if (len && (!s->baseline_out[k] || !s->cand_out[k])) {
            ace_autotune_session_destroy(s);
            return NULL;
        }
        /* 后端启动参数契约：args[i] 为后端缓冲对象指针（buf->ptr），sizes[i]=0；
         * 私有缓冲 offset=0，因此后端 kernel_launch_async 直接可用。 */
        s->args[i] = priv ? priv->ptr : NULL;
        s->arg_sizes[i] = 0;
    }

    /* 创建独立内部流：所有后端事件/异步启动均要求非空原生流句柄
     * （包装默认流的 handle=NULL 会被 OpenCL/Vulkan 事件接口拒绝）。
     * 每次计时前都会恢复初始输入并同步该流，与调用方缓冲完全隔离。 */
    if (ace_stream_create(dev, &s->stream) != ACE_OK) s->stream = NULL;
    if (s->stream) {
        if (ace_event_create(dev, 0, &s->ev0) != ACE_OK) s->ev0 = NULL;
        if (ace_event_create(dev, 0, &s->ev1) != ACE_OK) s->ev1 = NULL;
    }
    if (!s->ev0 || !s->ev1) {
        if (s->ev0) { ace_event_destroy(s->ev0); s->ev0 = NULL; }
        if (s->ev1) { ace_event_destroy(s->ev1); s->ev1 = NULL; }
    }
    s->valid = 1;
    return s;
}

ace_autotune_session_t* ace_autotune_session_create(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    size_t n, void** args, const size_t* sizes, int nargs,
    const ace_autotune_choice_t* baseline) {
    return at_session_create_impl(dev, kernel, dtype, dtype2, n, NULL,
                                  args, sizes, nargs, baseline);
}

ace_autotune_session_t* ace_autotune_session_create_geom(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    const ace_launch_config_t* geom, void** args, const size_t* sizes, int nargs,
    const ace_autotune_choice_t* baseline) {
    return at_session_create_impl(dev, kernel, dtype, dtype2, 0, geom,
                                  args, sizes, nargs, baseline);
}

void ace_autotune_session_destroy(ace_autotune_session_t* s) {
    if (!s) return;
    (void)at_sync_all(s);
    for (int i = 0; i < s->nbufs; i++) {
        if (s->priv[i]) ace_buffer_free(s->priv[i]);
        free(s->initial_in[i]);
        free(s->baseline_out[i]);
        free(s->cand_out[i]);
    }
    if (s->ev0) ace_event_destroy(s->ev0);
    if (s->ev1) ace_event_destroy(s->ev1);
    if (s->stream) ace_stream_destroy(s->stream);
    free(s->args);
    free(s->arg_sizes);
    free(s->priv);
    free(s->buf_len);
    free(s->buf_arg);
    free(s->initial_in);
    free(s->baseline_out);
    free(s->cand_out);
    free(s);
}

ace_error_t ace_autotune_session_baseline(ace_autotune_session_t* s, int repeats,
                                          double* us_out) {
    if (!s || !s->valid) return ACE_ERROR_INVALID;
    if (repeats < 1) repeats = 1;
    if (s->baseline_ready) {
        if (us_out) *us_out = s->baseline_us;
        return ACE_OK;
    }
    ace_error_t err = at_warmup(s, &s->baseline);
    if (err != ACE_OK) return err;
    double us = at_measure_min(s, &s->baseline, repeats, &err);
    if (err != ACE_OK) return err;

    /* 基线单次输出快照：与候选在同一份初始输入上做单次执行比对 */
    err = at_restore_synced(s, s->initial_in);
    if (err != ACE_OK) return err;
    err = at_launch(s, &s->baseline, 1);
    if (err == ACE_OK) err = at_sync_all(s);
    if (err != ACE_OK) return err;
    err = at_read_private(s, s->baseline_out);
    if (err != ACE_OK) return err;

    s->baseline_us = us > 0.0 ? us : 1e-3;
    s->baseline_ready = 1;
    if (us_out) *us_out = s->baseline_us;
    return ACE_OK;
}

ace_error_t ace_autotune_session_retime_baseline(ace_autotune_session_t* s,
                                                 int repeats, double* us_out) {
    if (!s || !s->valid) return ACE_ERROR_INVALID;
    if (repeats < 1) repeats = 1;
    ace_error_t err = at_warmup(s, &s->baseline);
    if (err != ACE_OK) return err;
    double us = at_measure_min(s, &s->baseline, repeats, &err);
    if (err != ACE_OK) return err;
    if (us_out) *us_out = us > 0.0 ? us : 1e-3;
    return ACE_OK;
}

ace_error_t ace_autotune_session_measure(ace_autotune_session_t* s,
                                         const ace_autotune_choice_t* choice,
                                         int repeats, double* us_out,
                                         int* bit_exact_out, double* gain_pct_out) {
    if (!s || !s->valid || !choice) return ACE_ERROR_INVALID;
    if (repeats < 1) repeats = 1;
    ace_error_t err = ace_autotune_session_baseline(s, repeats, NULL);
    if (err != ACE_OK) return err;
    if (choice->block == 0) return ACE_ERROR_INVALID;

    err = at_warmup(s, choice);
    if (err != ACE_OK) return err;
    double us = at_measure_min(s, choice, repeats, &err);
    if (err != ACE_OK) return err;

    /* 逐位一致门禁：相同初始输入单次执行，与基线输出逐字节比对 */
    err = at_restore_synced(s, s->initial_in);
    if (err != ACE_OK) return err;
    err = at_launch(s, choice, 1);
    if (err == ACE_OK) err = at_sync_all(s);
    if (err != ACE_OK) return err;
    err = at_read_private(s, s->cand_out);
    if (err != ACE_OK) return err;
    int exact = at_outputs_equal(s, s->cand_out);

    if (us_out) *us_out = us;
    if (bit_exact_out) *bit_exact_out = exact;
    if (gain_pct_out) *gain_pct_out = (s->baseline_us - us) / s->baseline_us * 100.0;
    return ACE_OK;
}

/* 搜索候选并做二次确认：首轮回合剔除自比/重复项，胜出者再与重测基线做
 * 背靠背确认（增益仍 ≥ min_gain_pct 才采纳）。返回 1=采纳，0=保持基线。 */
ACE_API int ace_autotune_search_best(ace_device_t dev, ace_kernel_t kernel,
                                     ace_autotune_session_t* sess,
                                     const ace_autotune_choice_t* base,
                                     const ace_autotune_choice_t* cands, int ncand,
                                     int repeats, double min_gain_pct,
                                     ace_autotune_choice_t* best_out,
                                     double* best_gain_out) {
    ace_autotune_choice_t best = *base;
    double best_gain = 0.0;
    for (int i = 0; i < ncand; i++) {
        if (at_choice_equal(&cands[i], base)) continue; /* 自比无意义 */
        int dup = 0;
        for (int j = 0; j < i; j++) if (at_choice_equal(&cands[i], &cands[j])) { dup = 1; break; }
        if (dup) continue;
        double gain = 0.0;
        int exact = 0;
        if (ace_autotune_session_measure(sess, &cands[i], repeats,
                                         NULL, &exact, &gain) != ACE_OK) continue;
        if (exact && gain >= min_gain_pct && gain > best_gain) {
            best = cands[i];
            best_gain = gain;
        }
    }
    if (best_gain < min_gain_pct) {
        if (best_out) *best_out = *base;
        if (best_gain_out) *best_gain_out = 0.0;
        return 0;
    }

    /* 二次背靠背确认：基线重测 min-of-batches vs 胜出候选重测 min-of-batches */
    double base_us2 = 0.0, cand_us2 = 0.0;
    int exact2 = 0;
    if (ace_autotune_session_retime_baseline(sess, repeats, &base_us2) != ACE_OK ||
        ace_autotune_session_measure(sess, &best, repeats, &cand_us2, &exact2, NULL) != ACE_OK ||
        !exact2 || base_us2 <= 0.0) {
        if (best_out) *best_out = *base;
        if (best_gain_out) *best_gain_out = 0.0;
        return 0;
    }
    double confirmed = (base_us2 - cand_us2) / base_us2 * 100.0;
    if (confirmed < min_gain_pct) {
        if (best_out) *best_out = *base;
        if (best_gain_out) *best_gain_out = 0.0;
        return 0;
    }
    (void)kernel; (void)dev;
    if (best_out) *best_out = best;
    if (best_gain_out) *best_gain_out = confirmed;
    return 1;
}

/* ============================================================================
 * Core launch-path integration
 * ============================================================================ */

ace_launch_config_t ace_autotune_resolve(ace_device_t dev, ace_kernel_t kernel,
                                         ace_dtype_t dtype, ace_dtype_t dtype2,
                                         size_t n, const ace_launch_config_t* heuristic,
                                         void** args, const size_t* sizes, int nargs,
                                         const ace_compile_config_t** out_config) {
    if (out_config) *out_config = NULL;
    if (!at_enabled() || !heuristic || !dev || !kernel)
        return heuristic ? *heuristic : ace_launch_1d(1, 1);
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || tmpl->has_config) return *heuristic; /* 显式编译配置始终优先 */

    size_t bucket = ace_autotune_shape_bucket(n);
    unsigned long long guard = ace_autotune_guard_hash(dev, kernel);
    unsigned long long khash = ace_autotune_kernel_hash(kernel);

    AT_LOCK();
    at_entry_t* e = at_find_entry(guard, khash, (int)dtype, (int)dtype2,
                                  (unsigned long long)bucket);
    if (e && e->populated) {
        int has_cfg = at_config_nondefault(&e->choice.config);
        size_t chosen_block = e->choice.block;
        ace_launch_config_t chosen = ace_launch_1d(1, 1);
        if (chosen_block > 0) chosen = at_choice_launch(n, &e->choice);
        if (out_config && has_cfg) *out_config = &e->choice.config;
        AT_UNLOCK();
        return chosen_block > 0 ? chosen : *heuristic;
    }
    if (!e) e = at_get_or_create_entry(guard, khash, (int)dtype, (int)dtype2,
                                       (unsigned long long)bucket);
    if (e) e->calls++;
    unsigned int calls = e ? e->calls : 1u;
    AT_UNLOCK();

    /* 离线种子表（版本守卫 + ≥3% 增益 + 逐位一致门禁） */
    at_ensure_seeds_loaded(dev);
    ace_autotune_choice_t seed;
    if (at_lookup_seed_key(kernel, dtype, dtype2, dev, (unsigned long long)bucket, &seed)) {
        AT_LOCK();
        at_entry_t* se = at_get_or_create_entry(guard, khash, (int)dtype, (int)dtype2,
                                                (unsigned long long)bucket);
        if (se && !se->populated) { se->choice = seed; se->populated = 1; }
        if (out_config && se && se->populated && at_config_nondefault(&se->choice.config))
            *out_config = &se->choice.config;
        AT_UNLOCK();
        if (at_debug_enabled()) {
            printf("[ACE autotune] seed hit: kernel=%s bucket=%zu block=%zu grid=%zu\n",
                   tmpl->name, bucket, seed.block, seed.grid);
        }
        return at_choice_launch(n, &seed);
    }

    if (calls < (unsigned int)at_hot_threshold()) return *heuristic;

    /* 热点触发：在私有缓冲副本上搜索块尺寸与 unroll 编译变体，
     * 逐位一致且增益 ≥3% 才采纳；失败或无增益缓存为 block=0 回退项，避免重复调优。 */
    ace_autotune_choice_t baseline;
    baseline.block = heuristic->block[0];
    baseline.config = ace_compile_default();
    baseline.grid = 0;
    ace_autotune_choice_t best = baseline;
    double best_gain = 0.0;
    int best_gain_confirmed = 0;
    ace_autotune_session_t* sess = (args && sizes && nargs > 0)
        ? ace_autotune_session_create(dev, kernel, dtype, dtype2, n, args, sizes, nargs, &baseline)
        : NULL;
    if (sess) {
        ace_autotune_choice_t candidates[64];
        int ncand = ace_autotune_search_candidates(dev, kernel, n, candidates, 64);
        int ok = ace_autotune_search_best(dev, kernel, sess, &baseline,
                                          candidates, ncand, at_repeats(),
                                          ACE_AUTOTUNE_MIN_GAIN_PCT, &best, &best_gain);
        ace_autotune_session_destroy(sess);
        sess = NULL;
        if (!ok) best_gain = 0.0;
        else best_gain_confirmed = 1;
    }

    int adopted = best_gain_confirmed;
    AT_LOCK();
    at_entry_t* te = at_get_or_create_entry(guard, khash, (int)dtype, (int)dtype2,
                                            (unsigned long long)bucket);
    if (te) {
        te->populated = 1;
        te->choice = adopted ? best : baseline;
        te->choice.block = adopted ? best.block : 0; /* 0 = 已探测，无达标候选 */
        if (out_config && adopted && at_config_nondefault(&te->choice.config))
            *out_config = &te->choice.config;
    }
    AT_UNLOCK();

    if (adopted && at_persist_enabled()) {
        ace_autotune_record_t row;
        memset(&row, 0, sizeof(row));
        snprintf(row.kernel_name, sizeof(row.kernel_name), "%s", tmpl->name);
        row.kernel_hash = khash;
        row.dtype = (int)dtype;
        row.dtype2 = (int)dtype2;
        row.bucket = (unsigned long long)bucket;
        row.shape_n = n;
        row.choice = best;
        row.gain_pct = best_gain;
        row.bit_exact = 1;
        char path[1200];
        at_persist_path(dev, path, sizeof(path));
        (void)ace_autotune_write_table(path, dev, &row, 1, 1);
    }
    if (at_debug_enabled()) {
        printf("[ACE autotune] kernel=%s bucket=%zu default_block=%zu -> %s%zu (grid=%zu gain=%.2f%%)\n",
               tmpl->name, bucket, heuristic->block[0],
               adopted ? "block=" : "keep block=", adopted ? best.block : heuristic->block[0],
               adopted ? best.grid : heuristic->grid[0], best_gain);
    }
    return adopted ? at_choice_launch(n, &best) : *heuristic;
}

/* ============================================================================
 * 固定几何路径的编译配置自适配（显式 block / 2D / 3D 自动几何）
 *
 * 与自动 1D 路径共用私有快照、逐位一致 + ≥3% 增益 + 二次确认门禁、版本
 * 守卫解表与剖析隔离；区别只在于启动几何由调用方/多维解析给定，本路径
 * 仅选择编译配置（ACE_TILE/ACE_UNROLL 等），绝不改动 grid/block/shared_mem。
 * 缓存键用最高位标记固定几何命名空间，与自动 1D 路径的形状桶互不碰撞，
 * 并纳入完整 (bucket, block, grid, shared_mem) 摘要以区分形状/几何。
 * ============================================================================ */

#define AT_FIXED_KEY_FLAG 0x8000000000000000ull

static size_t at_safe_mul(size_t a, size_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > ((size_t)-1) / b) return (size_t)-1;
    return a * b;
}

static unsigned long long at_fixed_geom_key(const ace_launch_config_t* cfg, size_t total_n) {
    unsigned long long h = 14695981039346656037ull;
    fnv_u64(&h, (unsigned long long)ace_autotune_shape_bucket(total_n));
    for (int i = 0; i < 3; i++) fnv_u64(&h, (unsigned long long)cfg->block[i]);
    for (int i = 0; i < 3; i++) fnv_u64(&h, (unsigned long long)cfg->grid[i]);
    fnv_u64(&h, (unsigned long long)cfg->shared_mem);
    return AT_FIXED_KEY_FLAG | (h & 0x1fffffffffffffffull);
}

const ace_compile_config_t* ace_autotune_resolve_compile(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    const ace_launch_config_t* launch_cfg, void** args, const size_t* sizes, int nargs) {
    if (!at_enabled() || !dev || !dev->backend || !kernel || !launch_cfg)
        return NULL;
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !tmpl->src || tmpl->has_config)
        return NULL; /* 显式编译配置始终优先 */
    int tunables = ace_autotune_kernel_tunables(kernel);
    if (!tunables) return NULL; /* 普通内核零开销退出 */
    unsigned int knobs = dev->backend->ops.compile_knobs;
    if (!knobs || !ace_autotune_supports_compile_cfg(dev)) return NULL;
    if (!args || !sizes || nargs <= 0 || nargs > AT_MAX_INVOKE_ARGS) return NULL;

    size_t block_total = 1;
    for (int i = 0; i < 3; i++) {
        size_t v = launch_cfg->block[i] ? launch_cfg->block[i] : 1;
        block_total = at_safe_mul(block_total, v);
    }
    if (block_total == 0 || block_total == (size_t)-1) return NULL;
    size_t total_n = block_total;
    for (int i = 0; i < 3; i++) {
        size_t v = launch_cfg->grid[i] ? launch_cfg->grid[i] : 1;
        total_n = at_safe_mul(total_n, v);
    }
    if (total_n == 0) total_n = block_total;

    ace_device_profile_t prof;
    if (!ace_device_profile_get(dev, &prof) || prof.is_cpu) return NULL;

    unsigned long long guard = ace_autotune_guard_hash(dev, kernel);
    unsigned long long khash = ace_autotune_kernel_hash(kernel);
    unsigned long long key = at_fixed_geom_key(launch_cfg, total_n);

    AT_LOCK();
    at_entry_t* e = at_find_entry(guard, khash, (int)dtype, (int)dtype2, key);
    if (e && e->populated) {
        const ace_compile_config_t* cached =
            (e->choice.block > 0 && at_config_nondefault(&e->choice.config))
                ? &e->choice.config : NULL;
        AT_UNLOCK();
        return cached;
    }
    if (!e) e = at_get_or_create_entry(guard, khash, (int)dtype, (int)dtype2, key);
    if (e) e->calls++;
    unsigned int calls = e ? e->calls : 1u;
    AT_UNLOCK();

    /* 离线种子表（守卫/增益/逐位一致门禁已在加载时过滤） */
    at_ensure_seeds_loaded(dev);
    ace_autotune_choice_t seed;
    if (at_lookup_seed_key(kernel, dtype, dtype2, dev, key, &seed) &&
        seed.block > 0 && at_config_nondefault(&seed.config)) {
        AT_LOCK();
        at_entry_t* se = at_get_or_create_entry(guard, khash, (int)dtype, (int)dtype2, key);
        const ace_compile_config_t* result = NULL;
        if (se && !se->populated) {
            se->choice = seed;
            se->choice.block = block_total;
            se->populated = 1;
        }
        if (se && se->populated && se->choice.block > 0 &&
            at_config_nondefault(&se->choice.config))
            result = &se->choice.config;
        AT_UNLOCK();
        if (at_debug_enabled()) {
            printf("[ACE autotune] compile seed hit: kernel=%s block=%zu tile=%d unroll=%d\n",
                   tmpl->name, block_total, seed.config.tile_size, seed.config.unroll);
        }
        if (result) return result;
    }

    if (calls < (unsigned int)at_hot_threshold()) return NULL;

    ace_autotune_choice_t baseline;
    baseline.block = block_total;
    baseline.config = ace_compile_default();
    baseline.grid = 0;
    ace_autotune_choice_t candidates[32];
    int ncand = at_fixed_compile_candidates(dev, kernel, &prof, block_total,
                                            tunables, candidates, 32);
    if (ncand <= 0) return NULL;

    ace_autotune_choice_t best = baseline;
    double best_gain = 0.0;
    int confirmed = 0;
    ace_autotune_session_t* sess = ace_autotune_session_create_geom(
        dev, kernel, dtype, dtype2, launch_cfg, args, sizes, nargs, &baseline);
    if (sess) {
        int ok = ace_autotune_search_best(dev, kernel, sess, &baseline,
                                          candidates, ncand, at_repeats(),
                                          ACE_AUTOTUNE_MIN_GAIN_PCT, &best, &best_gain);
        ace_autotune_session_destroy(sess);
        if (ok) confirmed = 1;
    }
    int adopted = confirmed && at_config_nondefault(&best.config);

    const ace_compile_config_t* result = NULL;
    AT_LOCK();
    at_entry_t* te = at_get_or_create_entry(guard, khash, (int)dtype, (int)dtype2, key);
    if (te) {
        te->populated = 1;
        te->choice = adopted ? best : baseline;
        te->choice.block = adopted ? block_total : 0; /* 0 = 已探测，无达标候选 */
        if (adopted && at_config_nondefault(&te->choice.config))
            result = &te->choice.config;
    }
    AT_UNLOCK();

    if (adopted && at_persist_enabled()) {
        ace_autotune_record_t row;
        memset(&row, 0, sizeof(row));
        snprintf(row.kernel_name, sizeof(row.kernel_name), "%s", tmpl->name);
        row.kernel_hash = khash;
        row.dtype = (int)dtype;
        row.dtype2 = (int)dtype2;
        row.bucket = key;
        row.shape_n = total_n;
        row.choice = best;
        row.choice.block = block_total;
        row.gain_pct = best_gain;
        row.bit_exact = 1;
        char path[1200];
        at_persist_path(dev, path, sizeof(path));
        (void)ace_autotune_write_table(path, dev, &row, 1, 1);
    }
    if (at_debug_enabled()) {
        printf("[ACE autotune] compile kernel=%s block=%zu -> %s(tile=%d unroll=%d fm=%d) gain=%.2f%%\n",
               tmpl->name, block_total, adopted ? "adopt " : "keep default ",
               adopted ? best.config.tile_size : 0, adopted ? best.config.unroll : 0,
               adopted ? best.config.fast_math : 0, best_gain);
    }
    return result;
}

/* ============================================================================
 * ace_kernel_launch_pick: 等价候选自动择优（设备无关、后端统一）
 *
 * 关键保证：
 *  - key 只包含设备守卫 + 候选集合 + 参数结构（标量字节数、缓冲大小），
 *    不包含标量内容：alpha / 指针等每次变化的值不会导致重复调优；
 *  - 试用候选在私有设备缓冲副本上进行，绝不触碰调用方缓冲；
 *  - 试验直接调用后端 kernel_launch[_async]，绕开剖析回调；最终只通过
 *    正常启动路径执行一次，因此 profile 回调次数始终等于真实调用次数；
 *  - 逐位一致门禁 + ≥3% 增益门限，失败/无增益候选不会替换默认候选 0；
 *  - 持久化表带版本与设备守卫头，原子替换写入；ACE_AUTOTUNE_PERSIST=0 时
 *    既不读取也不写入磁盘（仍使用进程内缓存）。
 * ============================================================================ */

#define AT_PICK_MAX 2048
#define AT_PICK_MAX_CANDIDATES 64

typedef struct {
    unsigned long long key;
    unsigned long long dev_guard;
    int winner;
    unsigned char valid;
} at_pick_entry_t;

static at_pick_entry_t g_pick[AT_PICK_MAX];
static int g_pick_count = 0;
static int g_pick_rr = 0;
static unsigned long long g_pick_hits = 0;
static unsigned long long g_pick_misses = 0;

static unsigned long long at_pick_hash_config(unsigned long long h, const ace_launch_config_t* c) {
    for (int i = 0; i < 3; i++) fnv_u64(&h, (unsigned long long)(c ? c->grid[i] : 0));
    for (int i = 0; i < 3; i++) fnv_u64(&h, (unsigned long long)(c ? c->block[i] : 0));
    fnv_u64(&h, (unsigned long long)(c ? c->shared_mem : 0));
    fnv_u64(&h, (unsigned long long)(c ? (unsigned int)c->dtype2 : 0));
    return h;
}

static unsigned long long at_pick_make_key(unsigned long long dev_guard,
                                           const ace_kernel_candidate_t* cands, int n,
                                           void** args, const size_t* sizes, int nargs) {
    unsigned long long h = 14695981039346656037ull;
    fnv_u64(&h, dev_guard);
    fnv_u64(&h, (unsigned long long)n);
    for (int i = 0; i < n; i++) {
        unsigned long long kh = ace_autotune_kernel_hash(cands[i].kernel);
        fnv_u64(&h, kh);
        kernel_template_t* t = engine_get_template(cands[i].kernel);
        if (t && t->name) fnv_str(&h, t->name);
        fnv_u64(&h, (unsigned long long)cands[i].dtype);
        h = at_pick_hash_config(h, &cands[i].config);
    }
    fnv_u64(&h, (unsigned long long)nargs);
    for (int i = 0; i < nargs; i++) {
        fnv_u64(&h, (unsigned long long)sizes[i]);
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* b = args ? (struct ace_buffer_*)args[i] : NULL;
            fnv_u64(&h, (unsigned long long)(b ? b->size : 0));
        }
        /* 标量参数只记录类型大小，不记录数值：调用之间变化的 alpha / 指针
         * 不会触发重复调优；形状变化由缓冲大小与参数签名体现。 */
    }
    return h;
}

static int at_pick_lookup(unsigned long long key, unsigned long long dg) {
    for (int i = 0; i < g_pick_count; i++) {
        if (g_pick[i].valid && g_pick[i].key == key && g_pick[i].dev_guard == dg)
            return g_pick[i].winner;
    }
    return -1;
}

static void at_pick_store(unsigned long long key, unsigned long long dg, int winner) {
    for (int i = 0; i < g_pick_count; i++) {
        if (g_pick[i].valid && g_pick[i].key == key) {
            g_pick[i].dev_guard = dg;
            g_pick[i].winner = winner;
            return;
        }
    }
    int idx;
    if (g_pick_count < AT_PICK_MAX) {
        idx = g_pick_count++;
    } else {
        idx = g_pick_rr;
        g_pick_rr = (g_pick_rr + 1) % AT_PICK_MAX;
    }
    g_pick[idx].key = key;
    g_pick[idx].dev_guard = dg;
    g_pick[idx].winner = winner;
    g_pick[idx].valid = 1;
}

/* 持久化表：<dir>/<backend>_pick_<guard>.tbl
 * 头部 "# ACE-PICK-TABLE v1" + "# guard=<guard>"，行 "<key> <winner>"。 */
static void at_pick_table_path(char* out, size_t cap, ace_device_t dev,
                               unsigned long long dg) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    char dir[1024];
    if (!at_default_dir(dir, sizeof(dir))) return;
    const char* be = (dev && dev->backend && dev->backend->ops.backend_name)
                         ? dev->backend->ops.backend_name : "CPU";
    snprintf(out, cap, "%s/%s_pick_%016llx.tbl", dir, be, dg);
}

static void at_pick_load(ace_device_t dev, unsigned long long dg) {
    static unsigned long long loaded_guards[64];
    static int loaded_n = 0;
    for (int i = 0; i < loaded_n; i++) if (loaded_guards[i] == dg) return;
    if (loaded_n < 64) loaded_guards[loaded_n++] = dg;

    char path[1280];
    at_pick_table_path(path, sizeof(path), dev, dg);
    if (!path[0]) return;
    FILE* f = fopen(path, "r");
    if (at_debug_enabled()) {
        printf("[ACE pick] load %s %s\n", path, f ? "ok" : "missing");
    }
    if (!f) return;

    int header_ok = 0;
    int guard_ok = 0;
    unsigned long long file_guard = 0;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') {
            char magic[64] = {0};
            if (sscanf(line, "# %63[^\n]", magic) == 1 &&
                strncmp(magic, "ACE-PICK-TABLE v1", 17) == 0) {
                header_ok = 1;
            } else if (sscanf(line, "# guard=%llx", &file_guard) == 1) {
                guard_ok = (file_guard == dg);
            }
            continue;
        }
        if (!header_ok || !guard_ok) continue;
        unsigned long long key = 0;
        int winner = -1;
        if (sscanf(line, "%llx %d", &key, &winner) == 2 &&
            winner >= 0 && winner < AT_PICK_MAX_CANDIDATES) {
            if (at_pick_lookup(key, dg) < 0 && g_pick_count < AT_PICK_MAX) {
                g_pick[g_pick_count].key = key;
                g_pick[g_pick_count].dev_guard = dg;
                g_pick[g_pick_count].winner = winner;
                g_pick[g_pick_count].valid = 1;
                g_pick_count++;
            }
        }
    }
    fclose(f);
}

static void at_pick_persist(ace_device_t dev, unsigned long long dg) {
    if (!at_persist_enabled()) return;
    char dir[1024];
    if (!at_default_dir(dir, sizeof(dir))) return;
    (void)at_mkdir_p(dir);

    char path[1280];
    at_pick_table_path(path, sizeof(path), dev, dg);
    if (!path[0]) return;
    char tmp[1400];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, AT_PID());
    FILE* f = fopen(tmp, "w");
    if (!f) return;
    fprintf(f, "# ACE-PICK-TABLE v1\n");
    fprintf(f, "# guard=%016llx\n", dg);
    for (int i = 0; i < g_pick_count; i++) {
        if (g_pick[i].valid && g_pick[i].dev_guard == dg) {
            fprintf(f, "%016llx %d\n", g_pick[i].key, g_pick[i].winner);
        }
    }
    int bad = ferror(f);
    if (fclose(f) != 0) bad = 1;
    if (bad) {
        remove(tmp);
        return;
    }
    if (AT_RENAME(tmp, path) != 0) remove(tmp);
}

void ace_autotune_pick_stats(unsigned long long* hits, unsigned long long* misses) {
    AT_LOCK();
    if (hits) *hits = g_pick_hits;
    if (misses) *misses = g_pick_misses;
    AT_UNLOCK();
}

/* 恢复私有输入并同步设备后再由内部流启动：默认流上的宿主→设备拷贝对页内存
 * 返回时 DMA 可能尚未完成，内部非阻塞流与之无序（同 at_restore_synced）。 */
static ace_error_t at_pick_restore_synced(ace_device_t dev, ace_buffer_t* priv,
                                          unsigned char** orig, const size_t* blen, int nargs) {
    for (int i = 0; i < nargs; i++) {
        if (priv[i] && orig[i] && blen[i]) {
            ace_error_t err = ace_buffer_write(priv[i], orig[i], blen[i]);
            if (err != ACE_OK) return err;
        }
    }
    if (dev && dev->backend && dev->backend->ops.finish)
        return ace_device_sync(dev);
    return ACE_OK;
}

/* 解析候选自动几何并直接调用后端启动（不经过 public launch / 剖析回调）。 */
static ace_error_t at_pick_launch_one(ace_device_t dev, ace_kernel_t kernel,
                                      ace_dtype_t dtype, ace_dtype_t dtype2,
                                      const ace_launch_config_t* cfg_in,
                                      void** args, const size_t* sizes, int nargs,
                                      ace_stream_t stream) {
    if (!dev || !dev->backend || !kernel || !cfg_in) return ACE_ERROR_INVALID;
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;
    if (nargs < 0 || nargs > AT_MAX_INVOKE_ARGS) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    ace_launch_config_t cfg;
    const ace_compile_config_t* tuned_cfg = NULL;
    ace_error_t resolve_err = engine_kernel_resolve_config(
        dev, kernel, dtype, dtype2, cfg_in, args, sizes, nargs, 0,
        &cfg, &tuned_cfg);
    if (resolve_err != ACE_OK) return resolve_err;

    ace_kernel_def_t def;
    memset(&def, 0, sizeof(def));
    def.id = (int)(intptr_t)kernel;
    def.name = tmpl->name;
    def.src = tmpl->src;
    def.dtype = (int)dtype;
    def.dtype2 = (int)dtype2;
    def.cpu_launch = tmpl->cpu_launch;
    def.config = tmpl->has_config ? &tmpl->config : NULL;
    if (tuned_cfg) def.config = tuned_cfg;
    def.shared_mem = cfg.shared_mem;

    void* processed[AT_MAX_INVOKE_ARGS];
    size_t arg_sizes[AT_MAX_INVOKE_ARGS];
    size_t offs[AT_MAX_INVOKE_ARGS];
    int has_offs = 0;
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed[i] = buf ? buf->ptr : NULL;
            arg_sizes[i] = 0;
            offs[i] = buf ? buf->offset : 0;
            if (offs[i]) has_offs = 1;
        } else {
            processed[i] = args[i];
            arg_sizes[i] = sizes[i];
            offs[i] = 0;
        }
    }

    const ace_backend_ops_t* ops = &dev->backend->ops;
    if (stream && ops->kernel_launch_async) {
        return ops->kernel_launch_async(dev->handle, &def, &cfg,
                                        processed, arg_sizes, nargs,
                                        stream->handle);
    }
    if (has_offs && ops->kernel_launch_ex) {
        return ops->kernel_launch_ex(dev->handle, &def, &cfg,
                                     processed, arg_sizes, nargs, offs);
    }
    if (has_offs) return ACE_ERROR_NOT_SUPPORTED;
    if (ops->kernel_launch) {
        return ops->kernel_launch(dev->handle, &def, &cfg,
                                  processed, arg_sizes, nargs);
    }
    return ACE_ERROR_NOT_SUPPORTED;
}

static ace_error_t at_pick_sync(ace_device_t dev, ace_stream_t stream) {
    if (stream) {
        ace_error_t e = ace_stream_sync(stream);
        if (e == ACE_OK) return ACE_OK;
    }
    return ace_device_sync(dev);
}

#define AT_PICK_TIMING_REPEATS 4
#define AT_PICK_TIMING_BATCHES 3

static ace_error_t at_pick_measure(ace_device_t dev, const ace_kernel_candidate_t* c,
                                   ace_dtype_t dtype2,
                                   void** pargs, const size_t* psizes, int nargs,
                                   ace_buffer_t* priv, unsigned char** orig,
                                   const size_t* blen,
                                   ace_stream_t stream, ace_event_t ev0, ace_event_t ev1,
                                   double* us_out) {
    *us_out = 0.0;
    ace_error_t err = at_pick_restore_synced(dev, priv, orig, blen, nargs);
    if (err != ACE_OK) return err;
    err = at_pick_launch_one(dev, c->kernel, c->dtype, dtype2,
                             &c->config, pargs, psizes, nargs, stream);
    if (err == ACE_OK) err = at_pick_sync(dev, stream);
    if (err != ACE_OK) return err;

    /* 每批连续启动多次再同步，摊薄宿主侧提交/同步开销；多批取最小值抑制
     * 调度与频率抖动。事件仅界定批次，不经过公共剖析路径。 */
    double us_min = 0.0;
    for (int batch = 0; batch < AT_PICK_TIMING_BATCHES; batch++) {
        err = at_pick_restore_synced(dev, priv, orig, blen, nargs);
        if (err != ACE_OK) return err;
        double t0 = ace_host_now_us();
        int use_events = (ev0 && ev1);
        if (use_events && ace_event_record(stream, ev0) != ACE_OK)
            use_events = 0;
        err = ACE_OK;
        for (int r = 0; r < AT_PICK_TIMING_REPEATS; r++) {
            err = at_pick_launch_one(dev, c->kernel, c->dtype, dtype2,
                                     &c->config, pargs, psizes, nargs, stream);
            if (err != ACE_OK) break;
        }
        if (err == ACE_OK) {
            if (use_events) {
                if (ace_event_record(stream, ev1) == ACE_OK)
                    err = ace_event_sync(ev1);
                else
                    err = at_pick_sync(dev, stream);
            } else {
                err = at_pick_sync(dev, stream);
            }
        }
        double dt = ace_host_now_us() - t0;
        if (err != ACE_OK) {
            (void)at_pick_sync(dev, stream);
            return err;
        }
        dt /= (double)AT_PICK_TIMING_REPEATS;
        if (batch == 0 || dt < us_min) us_min = dt;
    }
    *us_out = us_min;
    return ACE_OK;
}

static void at_pick_cleanup(ace_buffer_t* priv, unsigned char** orig,
                            unsigned char** base_out, int nargs,
                            unsigned char* scratch,
                            ace_event_t ev0, ace_event_t ev1,
                            ace_stream_t stream) {
    for (int i = 0; i < nargs; i++) {
        if (priv[i]) ace_buffer_free(priv[i]);
        free(orig[i]);
        free(base_out[i]);
    }
    free(scratch);
    if (ev0) ace_event_destroy(ev0);
    if (ev1) ace_event_destroy(ev1);
    if (stream) ace_stream_destroy(stream);
}

ace_error_t ace_kernel_launch_pick(ace_device_t dev,
                                   const ace_kernel_candidate_t* candidates,
                                   int num_candidates,
                                   void** args, const size_t* sizes, int nargs) {
    if (!dev || !candidates || num_candidates <= 0 ||
        num_candidates > AT_PICK_MAX_CANDIDATES)
        return ACE_ERROR_INVALID;
    if (nargs < 0 || nargs > AT_MAX_INVOKE_ARGS)
        return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes))
        return ACE_ERROR_INVALID;

    const ace_kernel_candidate_t* first = &candidates[0];
    if (num_candidates == 1 || !at_enabled()) {
        return ace_kernel_launch(dev, first->kernel, first->dtype,
                                 (ace_launch_config_t*)&first->config,
                                 args, sizes, nargs);
    }
    for (int i = 0; i < num_candidates; i++) {
        if (!candidates[i].kernel) return ACE_ERROR_INVALID;
    }

    unsigned long long dg = at_device_guard_hash(dev);
    unsigned long long key = at_pick_make_key(dg, candidates, num_candidates,
                                              args, sizes, nargs);
    int persist = at_persist_enabled();
    if (at_debug_enabled()) {
        printf("[ACE pick] key=%016llx guard=%016llx persist=%d\n",
               key, dg, persist);
    }

    AT_LOCK();
    if (persist) at_pick_load(dev, dg);
    int cached = at_pick_lookup(key, dg);
    if (cached >= 0 && cached < num_candidates) {
        g_pick_hits++;
    } else {
        cached = -1;
        g_pick_misses++;
    }
    AT_UNLOCK();

    if (cached >= 0) {
        const ace_kernel_candidate_t* c = &candidates[cached];
        return ace_kernel_launch(dev, c->kernel, c->dtype,
                                 (ace_launch_config_t*)&c->config,
                                 args, sizes, nargs);
    }

    /* 建立私有缓冲快照（不触碰调用方缓冲） */
    ace_buffer_t priv[AT_MAX_INVOKE_ARGS];
    unsigned char* orig[AT_MAX_INVOKE_ARGS];
    unsigned char* base_out[AT_MAX_INVOKE_ARGS];
    size_t blen[AT_MAX_INVOKE_ARGS];
    memset(priv, 0, sizeof(priv));
    memset(orig, 0, sizeof(orig));
    memset(base_out, 0, sizeof(base_out));
    memset(blen, 0, sizeof(blen));

    ace_stream_t stream = NULL;
    ace_event_t ev0 = NULL, ev1 = NULL;
    (void)ace_stream_create(dev, &stream);
    if (stream) {
        (void)ace_event_create(dev, 0, &ev0);
        (void)ace_event_create(dev, 0, &ev1);
        if (!ev0 || !ev1) {
            if (ev0) { ace_event_destroy(ev0); ev0 = NULL; }
            if (ev1) { ace_event_destroy(ev1); ev1 = NULL; }
        }
    }

    ace_error_t setup_err = ACE_OK;
    size_t total = 0;
    for (int i = 0; i < nargs; i++) {
        if (sizes[i] != ACE_ARG_BUFFER) continue;
        struct ace_buffer_* b = (struct ace_buffer_*)args[i];
        if (!b) continue;
        blen[i] = b->size;
        if (blen[i] == 0) continue;
        if (blen[i] > ACE_AUTOTUNE_MAX_SNAPSHOT - total) {
            setup_err = ACE_ERROR_MEM;
            break;
        }
        total += blen[i];
        orig[i] = (unsigned char*)malloc(blen[i]);
        base_out[i] = (unsigned char*)malloc(blen[i]);
        if (!orig[i] || !base_out[i]) { setup_err = ACE_ERROR_MEM; break; }
        setup_err = ace_buffer_read(b, orig[i], blen[i]);
        if (setup_err != ACE_OK) break;
        setup_err = ace_buffer_alloc(dev, blen[i], &priv[i]);
        if (setup_err != ACE_OK) break;
        setup_err = ace_buffer_write(priv[i], orig[i], blen[i]);
        if (setup_err != ACE_OK) break;
    }

    void* pargs[AT_MAX_INVOKE_ARGS];
    size_t psizes[AT_MAX_INVOKE_ARGS];
    for (int i = 0; i < nargs; i++) {
        psizes[i] = sizes[i];
        if (sizes[i] == ACE_ARG_BUFFER) pargs[i] = priv[i] ? (void*)priv[i] : args[i];
        else pargs[i] = args[i];
    }

    int winner = 0;
    int selection_ok = 0;
    double best_us = 0.0;
    unsigned char* scratch = NULL;
    size_t scratch_cap = 0;

    if (setup_err == ACE_OK) {
        const ace_kernel_candidate_t* c0 = &candidates[0];
        ace_dtype_t dt2_0 = ace_resolve_dtype2(c0->dtype, &c0->config);
        double base_us = 0.0;

        /* 候选 0：先执行一次取得基线输出，再计时 */
        setup_err = at_pick_restore_synced(dev, priv, orig, blen, nargs);
        if (setup_err == ACE_OK)
            setup_err = at_pick_launch_one(dev, c0->kernel, c0->dtype, dt2_0,
                                           &c0->config, pargs, psizes, nargs, stream);
        if (setup_err == ACE_OK) setup_err = at_pick_sync(dev, stream);
        if (setup_err == ACE_OK) {
            for (int i = 0; i < nargs; i++) {
                if (priv[i] && base_out[i] && blen[i]) {
                    setup_err = ace_buffer_read(priv[i], base_out[i], blen[i]);
                    if (setup_err != ACE_OK) break;
                }
            }
        }
        if (setup_err == ACE_OK)
            setup_err = at_pick_measure(dev, c0, dt2_0, pargs, psizes, nargs,
                                        priv, orig, blen, stream, ev0, ev1,
                                        &base_us);
        if (setup_err == ACE_OK) {
            winner = 0;
            best_us = base_us;
            selection_ok = 1;
            if (at_debug_enabled())
                printf("[ACE pick] candidate 0 %.2fus (baseline)\n", base_us);
        }
    }

    if (setup_err == ACE_OK) {
        double threshold = 1.0 - (double)ACE_AUTOTUNE_MIN_GAIN_PCT / 100.0;
        for (int ci = 1; ci < num_candidates; ci++) {
            const ace_kernel_candidate_t* c = &candidates[ci];
            ace_dtype_t dt2 = ace_resolve_dtype2(c->dtype, &c->config);

            /* 先做逐位一致校验，避免为语义不等价候选浪费时间 */
            ace_error_t err = at_pick_restore_synced(dev, priv, orig, blen, nargs);
            if (err == ACE_OK)
                err = at_pick_launch_one(dev, c->kernel, c->dtype, dt2,
                                         &c->config, pargs, psizes, nargs, stream);
            if (err == ACE_OK) err = at_pick_sync(dev, stream);
            if (err != ACE_OK) {
                if (at_debug_enabled())
                    printf("[ACE pick] candidate %d rejected: launch error %d\n", ci, (int)err);
                continue;
            }

            int bit_exact = 1;
            for (int i = 0; i < nargs; i++) {
                if (!priv[i] || !base_out[i] || !blen[i]) continue;
                if (blen[i] > scratch_cap) {
                    unsigned char* ns = (unsigned char*)realloc(scratch, blen[i]);
                    if (!ns) { bit_exact = 0; break; }
                    scratch = ns;
                    scratch_cap = blen[i];
                }
                if (ace_buffer_read(priv[i], scratch, blen[i]) != ACE_OK ||
                    memcmp(scratch, base_out[i], blen[i]) != 0) {
                    bit_exact = 0;
                    break;
                }
            }
            if (!bit_exact) {
                if (at_debug_enabled()) {
                    printf("[ACE pick] candidate %d rejected: not bit-exact\n", ci);
                }
                continue;
            }

            double us = 0.0;
            err = at_pick_measure(dev, c, dt2, pargs, psizes, nargs,
                                  priv, orig, blen, stream, ev0, ev1, &us);
            if (err != ACE_OK) {
                if (at_debug_enabled())
                    printf("[ACE pick] candidate %d rejected: measure error %d\n", ci, (int)err);
                continue;
            }
            int improved = (best_us > 0.0 && us < best_us * threshold);
            if (improved) {
                winner = ci;
                best_us = us;
            }
            if (at_debug_enabled()) {
                printf("[ACE pick] candidate %d %.2fus%s\n", ci, us,
                       improved ? " (new best)" : "");
            }
        }
    }

    at_pick_cleanup(priv, orig, base_out, nargs, scratch, ev0, ev1, stream);

    if (!selection_ok) {
        /* 测量失败/内存不足：回退首个候选，且不写入失败缓存。 */
        return ace_kernel_launch(dev, first->kernel, first->dtype,
                                 (ace_launch_config_t*)&first->config,
                                 args, sizes, nargs);
    }

    AT_LOCK();
    at_pick_store(key, dg, winner);
    if (persist) at_pick_persist(dev, dg);
    AT_UNLOCK();

    if (at_debug_enabled() && winner != 0) {
        const ace_kernel_candidate_t* w = &candidates[winner];
        kernel_template_t* wt = engine_get_template(w->kernel);
        printf("[ACE pick] chose candidate %d (%s, %.2fus)\n", winner,
               wt && wt->name ? wt->name : "?", best_us);
    }

    const ace_kernel_candidate_t* wc = &candidates[winner];
    return ace_kernel_launch(dev, wc->kernel, wc->dtype,
                             (ace_launch_config_t*)&wc->config,
                             args, sizes, nargs);
}
