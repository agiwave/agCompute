/**
 * @file test_compile_cache.c
 * @brief OPT-C11 持久化编译产物缓存测试
 *
 * 验证（对每个可用的 JIT 设备，跨进程）：
 *   1. 首次运行编译并落盘缓存，计算结果正确（输出包含 store）；
 *   2. 第二次运行从磁盘加载产物，不再编译（输出包含 hit），结果正确；
 *   3. 缓存文件被破坏后自动判定未命中并重新编译，结果仍正确；
 *   4. ACE_CACHE=0 完全关闭缓存，不读写缓存文件；
 *   5. 不同内核名产生不同缓存条目（键不串用）。
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"

#ifdef _WIN32
    #include <windows.h>
    #include <direct.h>
    #include <io.h>
    #define ACE_POPEN _popen
    #define ACE_PCLOSE _pclose
#else
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <dirent.h>
    #include <unistd.h>
    #define ACE_POPEN popen
    #define ACE_PCLOSE pclose
#endif

#include "ace_test.h"

ACE_KERNEL(cc_probe_a,
    void cc_probe_a(int n, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float((float)(i + 1));
    }
)

ACE_KERNEL(cc_probe_b,
    void cc_probe_b(int n, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = k_from_float((float)(i * 2 + 1));
    }
)

/* 子进程入口：在指定设备上运行固定内核并校验结果；返回 0 成功、2 设备不可用 */
static int child_run(const char* type_s, int idx, int kidx) {
    ace_device_type_t type;
    if (strcmp(type_s, "CUDA") == 0) type = ACE_DEVICE_CUDA;
    else if (strcmp(type_s, "OPENCL") == 0) type = ACE_DEVICE_OPENCL;
    else if (strcmp(type_s, "VULKAN") == 0) type = ACE_DEVICE_VULKAN;
    else if (strcmp(type_s, "HIP") == 0) type = ACE_DEVICE_HIP;
    else return 2;

    ace_device_t dev = NULL;
    if (ace_device_get(type, idx, &dev) != ACE_OK || !dev) return 2;

    const int n = 64;
    float out[64];
    memset(out, 0, sizeof(out));
    int nval = n;
    ace_buffer_t buf = NULL;
    if (ace_buffer_alloc(dev, sizeof(out), &buf) != ACE_OK) return 1;
    void* args[2] = { &nval, buf };
    size_t sizes[2] = { sizeof(int), 0 };
    ace_kernel_t k = kidx ? _ace_get_cc_probe_b() : _ace_get_cc_probe_a();
    ace_error_t err = ace_kernel_invoke(dev, k, ACE_DTYPE_FLOAT32, (size_t)n, args, sizes, 2);
    int ok = (err == ACE_OK) && (ace_buffer_read(buf, out, sizeof(out)) == ACE_OK);
    for (int i = 0; ok && i < n; i++) {
        float expect = kidx ? (float)(i * 2 + 1) : (float)(i + 1);
        if (out[i] != expect) ok = 0;
    }
    ace_buffer_free(buf);
    ace_device_release(dev);
    return ok ? 0 : 1;
}

static void set_env_str(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

/* 运行自身子进程，捕获合并后的 stdout/stderr；返回子进程退出码 */
static int run_child(const char* self, const char* type_s, int idx, int kidx,
                     char* out, size_t cap) {
    char cmd[1400];
    snprintf(cmd, sizeof(cmd),
#ifdef _WIN32
             "\"%s\" --child %s %d %d 2>&1",
#else
             "\"%s\" --child %s %d %d 2>&1",
#endif
             self, type_s, idx, kidx);
    FILE* f = ACE_POPEN(cmd, "r");
    if (!f) return -1;
    size_t used = 0;
    if (out && cap > 0) {
        size_t n = fread(out, 1, cap - 1, f);
        used = n;
        out[used] = '\0';
    } else {
        char tmp[256];
        while (fread(tmp, 1, sizeof(tmp), f) > 0) {}
    }
    int st = ACE_PCLOSE(f);
#ifndef _WIN32
    if (st != -1 && WIFEXITED(st)) st = WEXITSTATUS(st);
    else st = -1;
#endif
    return st;
}

static int path_exists(const char* p) {
#ifdef _WIN32
    return GetFileAttributesA(p) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat st;
    return stat(p, &st) == 0;
#endif
}

/* 统计缓存目录内 .bin 文件数量，并把它们截断破坏（corrupt=1） */
static int scan_cache_files(const char* dir, int corrupt, int depth) {
    int count = 0;
#ifdef _WIN32
    char pattern[1200];
    snprintf(pattern, sizeof(pattern), "%s\\*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
        char path[1300];
        snprintf(path, sizeof(path), "%s\\%s", dir, fd.cFileName);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            count += scan_cache_files(path, corrupt, depth + 1);
        } else if (strstr(fd.cFileName, ".bin")) {
            count++;
            if (corrupt) {
                FILE* f = fopen(path, "wb");
                if (f) { fputs("BROKEN", f); fclose(f); }
            }
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR* d = opendir(dir);
    if (!d) return 0;
    struct dirent* de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char path[1300];
        snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
        struct stat st;
        if (stat(path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (depth < 3) count += scan_cache_files(path, corrupt, depth + 1);
        } else if (strstr(de->d_name, ".bin")) {
            count++;
            if (corrupt) {
                FILE* f = fopen(path, "wb");
                if (f) { fputs("BROKEN", f); fclose(f); }
            }
        }
    }
    closedir(d);
#endif
    (void)depth;
    return count;
}

static int test_compile_cache(ace_device_t dev, void* ud) {
    (void)dev; (void)ud;
    const char* self = (const char*)ud;
    static const char* types[] = { "CUDA", "OPENCL", "VULKAN", "HIP" };
    /* 先探测哪些设备可用（避免为不可用设备留下空断言） */
    char body[4096];
    int ran = 0;
    for (int ti = 0; ti < 4; ti++) {
        for (int idx = 0; idx < 8; idx++) {
            char dir[512];
#ifdef _WIN32
            snprintf(dir, sizeof(dir), "%s\\ace_cc_%s_%d", getenv("TEMP") ? getenv("TEMP") : ".",
                     types[ti], idx);
            _mkdir(dir);
#else
            snprintf(dir, sizeof(dir), "/tmp/ace_cc_%s_%d_%ld", types[ti], idx, (long)getpid());
            mkdir(dir, 0755);
#endif
            /* 清空目录（避免旧测试残留） */
#ifdef _WIN32
            char cmdrm[700];
            snprintf(cmdrm, sizeof(cmdrm), "rmdir /s /q \"%s\" >nul 2>&1", dir);
            system(cmdrm);
            _mkdir(dir);
#else
            char cmdrm[700];
            snprintf(cmdrm, sizeof(cmdrm), "rm -rf '%s' 2>/dev/null", dir);
            (void)system(cmdrm);
            mkdir(dir, 0755);
#endif
            set_env_str("ACE_CACHE_DIR", dir);
            set_env_str("ACE_CACHE", "1");
            set_env_str("ACE_DEBUG_CACHE", "1");

            int st = run_child(self, types[ti], idx, 0, body, sizeof(body));
            if (st == 2) {
                /* 设备不存在：清理并试下一个索引 */
#ifdef _WIN32
                _rmdir(dir);
#else
                rmdir(dir);
#endif
                continue;
            }
            ACE_TEST_CHECK_MSG(st == 0, "cold compile failed for %s[%d] status=%d out=%s",
                               types[ti], idx, st, body);
            ACE_TEST_CHECK_MSG(strstr(body, "store") != NULL,
                               "cold run did not store cache for %s[%d]: %s",
                               types[ti], idx, body);
            ACE_TEST_CHECK_MSG(strstr(body, "hit") == NULL,
                               "cold run unexpectedly hit cache for %s[%d]", types[ti], idx);
            int files1 = scan_cache_files(dir, 0, 0);
            ACE_TEST_CHECK_MSG(files1 >= 1, "no cache file written for %s[%d]", types[ti], idx);

            /* 第二次独立进程：应命中缓存并得到相同结果 */
            st = run_child(self, types[ti], idx, 0, body, sizeof(body));
            ACE_TEST_CHECK_MSG(st == 0, "warm run failed for %s[%d] status=%d out=%s",
                               types[ti], idx, st, body);
            ACE_TEST_CHECK_MSG(strstr(body, "hit") != NULL,
                               "warm run did not hit cache for %s[%d]: %s",
                               types[ti], idx, body);
            ACE_TEST_CHECK_MSG(strstr(body, "store") == NULL,
                               "warm run recompiled for %s[%d]: %s", types[ti], idx, body);

            /* 不同内核名应各自生成缓存条目 */
            st = run_child(self, types[ti], idx, 1, body, sizeof(body));
            ACE_TEST_CHECK_MSG(st == 0, "second kernel failed for %s[%d] status=%d",
                               types[ti], idx, st);
            ACE_TEST_CHECK_MSG(strstr(body, "store") != NULL,
                               "second kernel cold run did not store for %s[%d]", types[ti], idx);
            int files2 = scan_cache_files(dir, 0, 0);
            ACE_TEST_CHECK_MSG(files2 > files1, "distinct kernels shared cache entry for %s[%d]",
                               types[ti], idx);

            /* 破坏缓存文件：必须回退重新编译并产出正确结果 */
            scan_cache_files(dir, 1, 0);
            st = run_child(self, types[ti], idx, 0, body, sizeof(body));
            ACE_TEST_CHECK_MSG(st == 0, "corrupt-cache fallback failed for %s[%d] status=%d out=%s",
                               types[ti], idx, st, body);
            ACE_TEST_CHECK_MSG(strstr(body, "hit") == NULL,
                               "corrupted cache still hit for %s[%d]: %s", types[ti], idx, body);
            ACE_TEST_CHECK_MSG(strstr(body, "store") != NULL,
                               "corrupt-cache fallback did not rewrite cache for %s[%d]: %s",
                               types[ti], idx, body);

            /* 重新破坏后关闭缓存：不读写缓存，结果仍正确 */
            scan_cache_files(dir, 1, 0);
            set_env_str("ACE_CACHE", "0");
            st = run_child(self, types[ti], idx, 0, body, sizeof(body));
            ACE_TEST_CHECK_MSG(st == 0, "cache-disabled run failed for %s[%d] status=%d out=%s",
                               types[ti], idx, st, body);
            ACE_TEST_CHECK_MSG(strstr(body, "ace-cache") == NULL,
                               "cache access while ACE_CACHE=0 for %s[%d]: %s",
                               types[ti], idx, body);
            set_env_str("ACE_CACHE", "1");

            /* 只测每个类型的第一个可用设备，避免重复耗时 */
            ran++;
            break;
        }
    }
    (void)ran;
    return ACE_TEST_PASS;
}

int main(int argc, char** argv) {
    if (argc >= 5 && strcmp(argv[1], "--child") == 0) {
        return child_run(argv[2], atoi(argv[3]), atoi(argv[4]));
    }
    printf("=== OPT-C11 Persistent Compile Cache Test ===\n");
    char self[1024];
    if (argc > 0 && argv[0] && path_exists(argv[0])) {
        snprintf(self, sizeof(self), "%s", argv[0]);
    } else {
        snprintf(self, sizeof(self), "%s", "test_compile_cache");
    }
    ace_test_case_t cases[] = {
        { "compile_cache", test_compile_cache, self },
    };
    return ace_test_run_once("Compile Cache", cases, sizeof(cases) / sizeof(cases[0]));
}
