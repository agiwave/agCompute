/**
 * @file engine_cache.c
 * @brief OPT-C11: 跨进程持久化编译产物缓存（框架内部机制）
 *
 * 后端把 JIT 编译得到的原生产物（CUDA PTX、HIP code object、OpenCL 程序
 * 二进制、Vulkan SPIR-V）按内容哈希写入用户缓存目录，下次进程启动直接
 * 加载，省去重复编译。调用方无感知、无任何调优 API：键与失效策略完全由
 * 各后端在内部构造（源文件/类型/编译配置/设备架构/驱动版本/框架版本）。
 *
 * 可靠性约定：
 *  - 文件头含魔数、格式版本、完整键、长度与载荷哈希；任一不匹配即视为
 *    未命中并回退重新编译，绝不加载损坏/过期的产物；
 *  - 写入走临时文件 + 原子重命名，避免并发进程读到半截文件；
 *  - 目录总大小/条目数超限时按最近使用时间淘汰最旧条目（LRU 近似）；
 *  - ACE_CACHE=0 可整体禁用（A/B 对比/排障），ACE_CACHE_DIR 可覆盖目录；
 *    ACE_DEBUG_CACHE=1 打印命中/未命中（仅调试）。
 */
#include "../ace_backend_api.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
    #include <windows.h>
    #include <direct.h>
    #include <io.h>
    #define ACE_MKDIR(p) _mkdir(p)
    #define ACE_GETPID() ((long)_getpid())
#else
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <dirent.h>
    #include <unistd.h>
    #define ACE_MKDIR(p) mkdir((p), 0755)
    #define ACE_GETPID() ((long)getpid())
#endif

/* 缓存条目默认预算：单文件 64MB、目录 256MB、条目 4096 个 */
#define ACE_CACHE_MAX_ENTRY   (64ull * 1024ull * 1024ull)
#define ACE_CACHE_MAX_TOTAL   (256ull * 1024ull * 1024ull)
#define ACE_CACHE_MAX_ENTRIES 4096
#define ACE_CACHE_MAGIC       "ACECACH1"
#define ACE_CACHE_FORMAT      1u

static unsigned long long fnv1a64_update(unsigned long long h, const void* data, size_t len) {
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned long long)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static unsigned long long fnv1a64_bytes(const void* data, size_t len) {
    return fnv1a64_update(14695981039346656037ull, data, len);
}

/* 两个独立种子/不同遍历方向，输出 128 位键，降低碰撞概率 */
ACE_API void ace_cache_hash_init(ace_cache_hash_t* h) {
    if (!h) return;
    memset(h, 0, sizeof(*h));
    h->h1 = 14695981039346656037ull ^ (0x9e3779b97f4a7c15ull * (unsigned long long)ACE_CACHE_FORMAT);
    h->h2 = 1099511628211ull ^ 0xc2b2ae3d27d4eb4full;
}

ACE_API void ace_cache_hash_update(ace_cache_hash_t* h, const void* data, size_t len) {
    if (!h || !data || len == 0) return;
    h->h1 = fnv1a64_update(h->h1, data, len);
    /* 第二通道逐字节反序混合，保证两路不相关 */
    const unsigned char* p = (const unsigned char*)data;
    unsigned long long h2 = h->h2;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = p[len - 1 - i];
        h2 ^= (unsigned long long)c;
        h2 *= 1099511628211ull;
        h2 ^= (h2 >> 29);
    }
    h->h2 = h2;
}

ACE_API void ace_cache_hash_update_str(ace_cache_hash_t* h, const char* s) {
    if (!h || !s) return;
    /* 长度前缀分隔，避免 "ab"+"c" 与 "a"+"bc" 冲突 */
    size_t len = strlen(s);
    ace_cache_hash_update(h, &len, sizeof(len));
    ace_cache_hash_update(h, s, len);
}

ACE_API void ace_cache_hash_update_u64(ace_cache_hash_t* h, unsigned long long v) {
    if (!h) return;
    ace_cache_hash_update(h, &v, sizeof(v));
}

ACE_API void ace_cache_hash_bytes(const ace_cache_hash_t* h, unsigned char out[16]) {
    if (!h || !out) return;
    memcpy(out, &h->h1, 8);
    memcpy(out + 8, &h->h2, 8);
}

/* 解析缓存根目录；返回 0 表示缓存被禁用或无法确定目录 */
static int ace_cache_root(char* buf, size_t cap) {
    const char* off = getenv("ACE_CACHE");
    if (off && (off[0] == '0' || strcmp(off, "off") == 0 ||
                strcmp(off, "OFF") == 0 || strcmp(off, "false") == 0))
        return 0;
    const char* dir = getenv("ACE_CACHE_DIR");
    if (!dir || !dir[0]) {
        int n = 0;
#ifdef _WIN32
        const char* base = getenv("LOCALAPPDATA");
        if (!base || !base[0]) base = getenv("TEMP");
        if (!base || !base[0]) return 0;
        n = snprintf(buf, cap, "%s\\agcompute\\kernels", base);
#else
        const char* base = getenv("XDG_CACHE_HOME");
        if (base && base[0]) {
            n = snprintf(buf, cap, "%s/agcompute/kernels", base);
        } else {
            base = getenv("HOME");
            if (!base || !base[0]) return 0;
            n = snprintf(buf, cap, "%s/.cache/agcompute/kernels", base);
        }
#endif
        return (n > 0 && (size_t)n < cap) ? 1 : 0;
    }
    /* 目录过长则禁用而不是截断到未知位置 */
    size_t len = strlen(dir);
    if (len == 0 || len + 32 >= cap) return 0;
    memcpy(buf, dir, len + 1);
    return 1;
}

static void ace_cache_mkdir_p(const char* path) {
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return;
    memcpy(tmp, path, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            tmp[i] = '\0';
            ACE_MKDIR(tmp);
            tmp[i] = saved;
        }
    }
    ACE_MKDIR(tmp);
}

static int ace_cache_debug(void) {
    const char* v = getenv("ACE_DEBUG_CACHE");
    return v && v[0] && v[0] != '0';
}

static int ace_cache_make_paths(const char* ns, const ace_cache_hash_t* key,
                                char* file, size_t fcap, char* nsdir, size_t dcap) {
    char root[1024];
    if (!ace_cache_root(root, sizeof(root))) return 0;
    if (!ns || !ns[0]) return 0;
    unsigned char raw[16];
    ace_cache_hash_bytes(key, raw);
    char hex[33];
    static const char* digits = "0123456789abcdef";
    for (int i = 0; i < 16; i++) {
        hex[i * 2] = digits[raw[i] >> 4];
        hex[i * 2 + 1] = digits[raw[i] & 0xf];
    }
    hex[32] = '\0';
    int n1 = snprintf(nsdir, dcap, "%s%c%s", root,
#ifdef _WIN32
                      '\\',
#else
                      '/',
#endif
                      ns);
    if (n1 <= 0 || (size_t)n1 >= dcap) return 0;
    int n2 = snprintf(file, fcap, "%s%c%s.bin", nsdir,
#ifdef _WIN32
                      '\\',
#else
                      '/',
#endif
                      hex);
    return (n2 > 0 && (size_t)n2 < fcap) ? 1 : 0;
}

/* 小端/本机字节序直接写字段（同机器内复用；跨架构由键中的架构标识区分） */
static int ace_cache_read_exact(FILE* f, void* buf, size_t n) {
    return fread(buf, 1, n, f) == n;
}
static int ace_cache_write_exact(FILE* f, const void* buf, size_t n) {
    return fwrite(buf, 1, n, f) == n;
}

ACE_API int ace_cache_get(const char* ns, const ace_cache_hash_t* key,
                  void** out_data, size_t* out_size) {
    if (out_data) *out_data = NULL;
    if (out_size) *out_size = 0;
    if (!key || !out_data || !out_size) return 0;
    char file[1200], nsdir[1100];
    if (!ace_cache_make_paths(ns, key, file, sizeof(file), nsdir, sizeof(nsdir))) return 0;

    FILE* f = fopen(file, "rb");
    if (!f) {
        if (ace_cache_debug())
            printf("[ace-cache] miss ns=%s (no file)\n", ns ? ns : "?");
        return 0;
    }
    char magic[8];
    unsigned int fmt = 0;
    unsigned char stored_key[16];
    unsigned long long payload_size = 0;
    unsigned long long payload_hash = 0;
    unsigned char key_raw[16];
    ace_cache_hash_bytes(key, key_raw);
    int ok = ace_cache_read_exact(f, magic, 8) &&
             memcmp(magic, ACE_CACHE_MAGIC, 8) == 0 &&
             ace_cache_read_exact(f, &fmt, sizeof(fmt)) && fmt == ACE_CACHE_FORMAT &&
             ace_cache_read_exact(f, stored_key, 16) &&
             memcmp(stored_key, key_raw, 16) == 0 &&
             ace_cache_read_exact(f, &payload_size, sizeof(payload_size)) &&
             ace_cache_read_exact(f, &payload_hash, sizeof(payload_hash));
    if (!ok || payload_size == 0 || payload_size > ACE_CACHE_MAX_ENTRY) {
        fclose(f);
        if (ace_cache_debug()) printf("[ace-cache] miss ns=%s (bad header)\n", ns);
        return 0;
    }
    void* data = malloc((size_t)payload_size);
    if (!data) {
        fclose(f);
        return 0;
    }
    if (!ace_cache_read_exact(f, data, (size_t)payload_size)) {
        free(data);
        fclose(f);
        if (ace_cache_debug()) printf("[ace-cache] miss ns=%s (truncated)\n", ns);
        return 0;
    }
    fclose(f);
    if (fnv1a64_bytes(data, (size_t)payload_size) != payload_hash) {
        free(data);
        if (ace_cache_debug()) printf("[ace-cache] miss ns=%s (hash mismatch)\n", ns);
        return 0;
    }
    *out_data = data;
    *out_size = (size_t)payload_size;
    if (ace_cache_debug()) printf("[ace-cache] hit ns=%s bytes=%llu\n", ns, payload_size);
    return 1;
}

typedef struct {
    char* name;
    unsigned long long size;
    unsigned long long mtime;
} ace_cache_entry_t;

static int ace_cache_entry_cmp(const void* a, const void* b) {
    const ace_cache_entry_t* ea = (const ace_cache_entry_t*)a;
    const ace_cache_entry_t* eb = (const ace_cache_entry_t*)b;
    if (ea->mtime < eb->mtime) return -1;
    if (ea->mtime > eb->mtime) return 1;
    return 0;
}

/* 近似 LRU：命名空间目录总大小或条目数超限时删除最旧文件 */
static void ace_cache_trim(const char* nsdir) {
    size_t dlen = strlen(nsdir);
    ace_cache_entry_t* entries = NULL;
    size_t count = 0, cap = 0;
    unsigned long long total = 0;

#ifdef _WIN32
    char pattern[1200];
    snprintf(pattern, sizeof(pattern), "%s\\*.bin", nsdir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        if (count == cap) {
            size_t ncap = cap ? cap * 2 : 64;
            ace_cache_entry_t* ne = (ace_cache_entry_t*)realloc(entries, ncap * sizeof(*ne));
            if (!ne) break;
            entries = ne; cap = ncap;
        }
        char* nm = (char*)malloc(strlen(fd.cFileName) + 1);
        if (!nm) break;
        strcpy(nm, fd.cFileName);
        entries[count].name = nm;
        entries[count].size = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        unsigned long long mt = ((unsigned long long)fd.ftLastWriteTime.dwHighDateTime << 32) |
                                fd.ftLastWriteTime.dwLowDateTime;
        entries[count].mtime = mt;
        total += entries[count].size;
        count++;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR* dir = opendir(nsdir);
    if (!dir) return;
    struct dirent* de;
    while ((de = readdir(dir)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char path[1300];
        int n = snprintf(path, sizeof(path), "%s/%s", nsdir, de->d_name);
        if (n <= 0 || (size_t)n >= sizeof(path)) continue;
        struct stat st;
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (count == cap) {
            size_t ncap = cap ? cap * 2 : 64;
            ace_cache_entry_t* ne = (ace_cache_entry_t*)realloc(entries, ncap * sizeof(*ne));
            if (!ne) break;
            entries = ne; cap = ncap;
        }
        char* nm = (char*)malloc(strlen(de->d_name) + 1);
        if (!nm) break;
        strcpy(nm, de->d_name);
        entries[count].name = nm;
        entries[count].size = (unsigned long long)st.st_size;
        entries[count].mtime = (unsigned long long)st.st_mtime;
        total += entries[count].size;
        count++;
    }
    closedir(dir);
#endif
    (void)dlen;
    if (count == 0 || (total <= ACE_CACHE_MAX_TOTAL && count <= ACE_CACHE_MAX_ENTRIES)) {
        for (size_t i = 0; i < count; i++) free(entries[i].name);
        free(entries);
        return;
    }
    qsort(entries, count, sizeof(*entries), ace_cache_entry_cmp);
    size_t idx = 0;
    unsigned long long limit = ACE_CACHE_MAX_TOTAL * 3 / 4;
    while (idx < count &&
           (total > limit || (count - idx) > ACE_CACHE_MAX_ENTRIES / 2)) {
        char path[1300];
        snprintf(path, sizeof(path), "%s%c%s", nsdir,
#ifdef _WIN32
                 '\\',
#else
                 '/'
#endif
                 , entries[idx].name);
#ifdef _WIN32
        DeleteFileA(path);
#else
        unlink(path);
#endif
        total = total > entries[idx].size ? total - entries[idx].size : 0;
        idx++;
    }
    for (size_t i = 0; i < count; i++) free(entries[i].name);
    free(entries);
}

ACE_API int ace_cache_put(const char* ns, const ace_cache_hash_t* key,
                  const void* data, size_t size) {
    if (!key || !data || size == 0 || size > ACE_CACHE_MAX_ENTRY) return 0;
    char file[1200], nsdir[1100];
    if (!ace_cache_make_paths(ns, key, file, sizeof(file), nsdir, sizeof(nsdir))) return 0;
    /* 目录按需创建（根目录可能包含多级） */
    char root[1024];
    if (!ace_cache_root(root, sizeof(root))) return 0;
    ace_cache_mkdir_p(root);
    ACE_MKDIR(nsdir);

    char tmpfile[1300];
    int tn = snprintf(tmpfile, sizeof(tmpfile), "%s.tmp.%ld", file, ACE_GETPID());
    if (tn <= 0 || (size_t)tn >= sizeof(tmpfile)) return 0;
    FILE* f = fopen(tmpfile, "wb");
    if (!f) return 0;
    unsigned char key_raw[16];
    ace_cache_hash_bytes(key, key_raw);
    unsigned int fmt = ACE_CACHE_FORMAT;
    unsigned long long payload_size = (unsigned long long)size;
    unsigned long long payload_hash = fnv1a64_bytes(data, size);
    int ok = ace_cache_write_exact(f, ACE_CACHE_MAGIC, 8) &&
             ace_cache_write_exact(f, &fmt, sizeof(fmt)) &&
             ace_cache_write_exact(f, key_raw, 16) &&
             ace_cache_write_exact(f, &payload_size, sizeof(payload_size)) &&
             ace_cache_write_exact(f, &payload_hash, sizeof(payload_hash)) &&
             ace_cache_write_exact(f, data, size);
    if (fclose(f) != 0) ok = 0;
    if (!ok) {
        remove(tmpfile);
        return 0;
    }
#ifdef _WIN32
    if (!MoveFileExA(tmpfile, file, MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileA(tmpfile);
        return 0;
    }
#else
    if (rename(tmpfile, file) != 0) {
        unlink(tmpfile);
        return 0;
    }
#endif
    /* 写路径低频执行：写入后检查一次预算并淘汰最旧条目 */
    ace_cache_trim(nsdir);
    if (ace_cache_debug()) printf("[ace-cache] store ns=%s bytes=%zu\n", ns, size);
    return 1;
}
