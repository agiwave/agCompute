/**
 * @file ace_ab.h
 * @brief OPT-A06: reproducible A/B harness (test-only, not part of the public ACE API).
 *
 * Three properties that ad-hoc benchmarks in tests/bench_*.c do not provide:
 *
 *  1. **Restart-per-arm**: every arm runs in a fresh child process. Framework-internal
 *     env switches (ACE_BUFFER_POOL, ACE_FORCE_CPU_ISA, ACE_OCL_SUBGROUPS, ...) are read
 *     once at first init, and JIT/back-end caches live for the process lifetime; running
 *     arms in one process leaks state and invalidates the comparison.
 *  2. **Median of N**: the child performs warm-up iterations, then N measured trials and
 *     reports the median trial time (robust against host noise / turbo transients).
 *  3. **Output-equality gate**: each arm emits a 64-bit digest of its computed outputs.
 *     A speedup is only accepted when all arms produce identical digests; a mismatch is
 *     a failure, never a tuned win.
 *
 * A single executable plays both parent and child:
 *
 *   int main(int argc, char** argv) {
 *       if (argc >= 3 && strcmp(argv[1], "--ace-ab-child") == 0)
 *           return run_child(argv[2]);   // fills ace_ab_result_t and prints one result line
 *       ... ace_ab_run_arm(argv[0], &arm, &res, err, sizeof(err)) ...
 *       ... ace_ab_gate(arms, results, arm_count) ...
 *   }
 *
 * Portable across Windows (MSVC / MinGW) and POSIX (Linux / macOS).
 */
#ifndef ACE_AB_H
#define ACE_AB_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#define ACE_AB_MAX_ARMS     4
#define ACE_AB_MAX_ENV      4
#define ACE_AB_MAX_NAME     48
#define ACE_AB_RESULT_LINE  "ACE_AB_RESULT"

typedef struct {
    char name[ACE_AB_MAX_NAME];
    /* Up to ACE_AB_MAX_ENV "KEY=VALUE" assignments applied only to this arm's process. */
    const char* env[ACE_AB_MAX_ENV];
} ace_ab_arm_t;

typedef struct {
    double median_ms;
    uint64_t digest;
    int trials;
    int ok;
} ace_ab_result_t;

typedef struct {
    char key[96];
    char value[256];
    int had_value;
} ace_ab_env_backup_t;

/* FNV-1a 64-bit over raw bytes; bit-exact output-equality gate across arms. */
static uint64_t ace_ab_digest_bytes(uint64_t acc, const void* data, size_t bytes) {
    const unsigned char* p = (const unsigned char*)data;
    uint64_t h = acc;
    size_t i;
    for (i = 0; i < bytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t ace_ab_digest(const void* data, size_t bytes) {
    return ace_ab_digest_bytes(14695981039346656037ULL, data, bytes);
}

/* Median of trial durations (odd: middle; even: mean of the two middle values). */
static double ace_ab_median(double* samples, int n) {
    int i, j;
    double tmp;
    if (n <= 0) return 0.0;
    for (i = 1; i < n; i++) {
        tmp = samples[i];
        j = i - 1;
        while (j >= 0 && samples[j] > tmp) {
            samples[j + 1] = samples[j];
            j--;
        }
        samples[j + 1] = tmp;
    }
    if (n & 1) return samples[n / 2];
    return 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

/* Child prints exactly one machine-readable line; parent parses it. */
static void ace_ab_print_result(const char* arm, const ace_ab_result_t* r) {
    printf("%s arm=%s median_ms=%.6f digest=%016llx trials=%d\n",
           ACE_AB_RESULT_LINE, arm, r->median_ms,
           (unsigned long long)r->digest, r->trials);
    fflush(stdout);
}

static int ace_ab_parse_result(const char* text, const char* arm, ace_ab_result_t* r) {
    const char* p = text;
    char tag[32], name[ACE_AB_MAX_NAME];
    unsigned long long d = 0;
    int trials = 0;
    double ms = 0.0;
    while (p && *p) {
        p = strstr(p, ACE_AB_RESULT_LINE " arm=");
        if (!p) return 0;
        if (sscanf(p, "%31s arm=%47s median_ms=%lf digest=%llx trials=%d",
                   tag, name, &ms, &d, &trials) == 5 &&
            strcmp(tag, ACE_AB_RESULT_LINE) == 0 &&
            strcmp(name, arm) == 0 && trials > 0) {
            r->median_ms = ms;
            r->digest = (uint64_t)d;
            r->trials = trials;
            r->ok = 1;
            return 1;
        }
        p += strlen(ACE_AB_RESULT_LINE);
    }
    return 0;
}

static void ace_ab_env_apply(const char* assignment, ace_ab_env_backup_t* backup) {
    const char* eq = strchr(assignment, '=');
    const char* old;
    size_t klen;
    if (!eq) {
        backup->key[0] = '\0';
        return;
    }
    klen = (size_t)(eq - assignment);
    if (klen >= sizeof(backup->key)) {
        backup->key[0] = '\0';
        return;
    }
    memcpy(backup->key, assignment, klen);
    backup->key[klen] = '\0';
    old = getenv(backup->key);
    backup->had_value = old != NULL;
    if (old) {
        strncpy(backup->value, old, sizeof(backup->value) - 1);
        backup->value[sizeof(backup->value) - 1] = '\0';
    } else {
        backup->value[0] = '\0';
    }
#if defined(_WIN32)
    _putenv((char*)assignment);
#else
    setenv(backup->key, eq + 1, 1);
#endif
}

static void ace_ab_env_restore(const ace_ab_env_backup_t* backup) {
    if (!backup->key[0]) return;
#if defined(_WIN32)
    {
        static char buf[384];
        if (backup->had_value)
            snprintf(buf, sizeof(buf), "%s=%s", backup->key, backup->value);
        else
            snprintf(buf, sizeof(buf), "%s=", backup->key);
        _putenv(buf);
    }
#else
    if (backup->had_value) setenv(backup->key, backup->value, 1);
    else unsetenv(backup->key);
#endif
}

static void ace_ab_self_path(const char* argv0, char* out, size_t cap) {
    out[0] = '\0';
#ifdef _WIN32
    if (GetModuleFileNameA(NULL, out, (DWORD)cap) > 0) return;
#else
    {
        ssize_t len = readlink("/proc/self/exe", out, cap - 1);
        if (len > 0) {
            out[len] = '\0';
            return;
        }
    }
#endif
    strncpy(out, argv0 ? argv0 : "", cap - 1);
    out[cap - 1] = '\0';
}

/* Spawn one arm in a fresh process with its own environment; parse its result line.
 * Returns 1 on success (child exit code 0 and valid result line), 0 on failure. */
static int ace_ab_run_arm(const char* exe, const ace_ab_arm_t* arm,
                          ace_ab_result_t* result, char* errbuf, size_t errcap) {
    char cmd[1200];
    char output[8192];
    ace_ab_env_backup_t saved[ACE_AB_MAX_ENV];
    int e;
    int status = -1;
    FILE* pipe = NULL;
    size_t used = 0;

    memset(result, 0, sizeof(*result));
    if (errbuf && errcap) errbuf[0] = '\0';
    if (!exe || !arm || !arm->name[0]) return 0;
    for (e = 0; e < ACE_AB_MAX_ENV; e++) {
        saved[e].key[0] = '\0';
        if (arm->env[e]) ace_ab_env_apply(arm->env[e], &saved[e]);
    }
    snprintf(cmd, sizeof(cmd), "\"%s\" --ace-ab-child %s", exe, arm->name);
#if defined(_MSC_VER)
    pipe = _popen(cmd, "r");
#else
    pipe = popen(cmd, "r");
#endif
    if (!pipe) {
        if (errbuf && errcap) snprintf(errbuf, errcap, "cannot spawn: %s", cmd);
        for (e = 0; e < ACE_AB_MAX_ENV; e++) ace_ab_env_restore(&saved[e]);
        return 0;
    }
    while (used < sizeof(output) - 1 && fgets(output + used, (int)(sizeof(output) - used), pipe)) {
        used += strlen(output + used);
    }
    output[used] = '\0';
#if defined(_MSC_VER)
    status = _pclose(pipe);
#else
    status = pclose(pipe);
#endif
    for (e = 0; e < ACE_AB_MAX_ENV; e++) ace_ab_env_restore(&saved[e]);
    if (status != 0) {
        if (errbuf && errcap)
            snprintf(errbuf, errcap, "arm '%s' child exit=%d: %s", arm->name, status, output);
        return 0;
    }
    if (!ace_ab_parse_result(output, arm->name, result)) {
        if (errbuf && errcap)
            snprintf(errbuf, errcap, "arm '%s' missing %s line: %s",
                     arm->name, ACE_AB_RESULT_LINE, output);
        return 0;
    }
    return 1;
}

/* Numerical-equivalence gate: requires every arm to succeed with the exact same digest.
 * Returns 1 when the comparison is valid, 0 when results diverge. */
static int ace_ab_gate(const ace_ab_arm_t* arms, const ace_ab_result_t* results, int count) {
    int i;
    int ok = 1;
    if (count < 2) return 0;
    for (i = 0; i < count; i++) {
        if (!results[i].ok || results[i].trials <= 0) {
            printf("  [GATE FAIL] arm '%s' did not produce a valid result\n", arms[i].name);
            ok = 0;
        }
    }
    for (i = 1; i < count; i++) {
        if (results[i].digest != results[0].digest) {
            printf("  [GATE FAIL] output mismatch: %s=%016llx vs %s=%016llx\n",
                   arms[0].name, (unsigned long long)results[0].digest,
                   arms[i].name, (unsigned long long)results[i].digest);
            ok = 0;
        }
    }
    printf("  [GATE %s] %s\n", ok ? "PASS" : "FAIL",
           ok ? "all arms bit-identical" : "speedup rejected");
    return ok;
}

#endif /* ACE_AB_H */
