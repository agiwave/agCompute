/**
 * @file test_multidevice.c
 * @brief Multi-device buffer copy / launch tests (compiled as C++)
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "ace_test.h"

ACE_KERNEL(md_scale,
    void md_scale(int n, float alpha, ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) out[i] = in[i] * alpha;
    }
)

static const char* device_type_name(ace_device_type_t type) {
    switch (type) {
        case ACE_DEVICE_CPU: return "CPU";
        case ACE_DEVICE_CUDA: return "CUDA";
        case ACE_DEVICE_OPENCL: return "OPENCL";
        case ACE_DEVICE_VULKAN: return "VULKAN";
        case ACE_DEVICE_HIP: return "HIP";
        default: return "UNKNOWN";
    }
}

static int test_same_and_cross_device(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    int total = 0;
    ACE_TEST_CHECK(ace_device_count(ACE_DEVICE_ALL, &total) == ACE_OK);
    if (total < 2) {
        printf("  SKIP: need at least 2 devices, found %d\n", total);
        return ACE_TEST_SKIP;
    }

    enum { MAX_DEVICES = 16 };
    if (total > MAX_DEVICES) total = MAX_DEVICES;
    ace_device_t devs[MAX_DEVICES] = {0};
    ace_device_props_t props[MAX_DEVICES];
    int found = 0;
    for (int i = 0; i < total; i++) {
        if (ace_device_get(ACE_DEVICE_ALL, i, &devs[found]) != ACE_OK || !devs[found]) {
            continue;
        }
        if (ace_device_props(devs[found], &props[found]) != ACE_OK) {
            ace_device_release(devs[found]);
            devs[found] = NULL;
            continue;
        }
        found++;
    }
    if (found < 2) {
        for (int i = 0; i < found; i++) ace_device_release(devs[i]);
        printf("  SKIP: fewer than 2 usable devices\n");
        return ACE_TEST_SKIP;
    }

    const int n = 128;
    const size_t bytes = (size_t)n * sizeof(float);
    float host_src[128], host_out[128];

    /* Per-device same-device copy and kernel launch. */
    for (int d = 0; d < found; d++) {
        for (int i = 0; i < n; i++) host_src[i] = (float)((i % 23) - 11) * 0.25f;
        ace_buffer_t bsrc = NULL, bdst = NULL, bout = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bsrc) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bdst) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bout) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_write(bsrc, host_src, bytes) == ACE_OK);
        ACE_TEST_CHECK(ace_buffer_copy(bdst, bsrc, bytes) == ACE_OK);
        memset(host_out, 0, sizeof(host_out));
        ACE_TEST_CHECK(ace_buffer_read(bdst, host_out, bytes) == ACE_OK);
        ACE_TEST_CHECK(memcmp(host_out, host_src, bytes) == 0);

        int arg_n = n;
        float alpha = 2.5f;
        void* args[] = {&arg_n, &alpha, bsrc, bout};
        size_t sizes[] = {sizeof(int), sizeof(float), 0, 0, 0};
        ACE_TEST_CHECK(ace_kernel_invoke(devs[d], _ace_get_md_scale(), ACE_DTYPE_FLOAT32,
                                         (size_t)n, args, sizes, 4) == ACE_OK);
        ACE_TEST_CHECK(ace_device_sync(devs[d]) == ACE_OK);
        memset(host_out, 0, sizeof(host_out));
        ACE_TEST_CHECK(ace_buffer_read(bout, host_out, bytes) == ACE_OK);
        for (int i = 0; i < n; i++) {
            if (fabsf(host_out[i] - host_src[i] * alpha) > 1e-4f) {
                ace_test_failf(__FILE__, __LINE__,
                               "[%s] kernel mismatch at %d: got %g expected %g",
                               device_type_name(props[d].type), i, host_out[i],
                               host_src[i] * alpha);
                ace_buffer_free(bsrc);
                ace_buffer_free(bdst);
                ace_buffer_free(bout);
                for (int k = 0; k < found; k++) ace_device_release(devs[k]);
                return ACE_TEST_FAIL;
            }
        }
        ace_buffer_free(bsrc);
        ace_buffer_free(bdst);
        ace_buffer_free(bout);
    }

    /* Cross-device copies in every direction. */
    for (int s = 0; s < found; s++) {
        for (int d = 0; d < found; d++) {
            if (s == d) continue;
            for (int i = 0; i < n; i++) {
                host_src[i] = (float)((s * 17 + d * 5 + i * 3) % 97) * 0.125f;
            }
            ace_buffer_t bsrc = NULL, bdst = NULL;
            ACE_TEST_CHECK(ace_buffer_alloc(devs[s], bytes, &bsrc) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_alloc(devs[d], bytes, &bdst) == ACE_OK);
            ACE_TEST_CHECK(ace_buffer_write(bsrc, host_src, bytes) == ACE_OK);
            ace_error_t err = ace_buffer_copy(bdst, bsrc, bytes);
            if (err != ACE_OK) {
                ace_test_failf(__FILE__, __LINE__, "copy %s -> %s failed: %s",
                               device_type_name(props[s].type),
                               device_type_name(props[d].type),
                               ace_error_string(err));
                ace_buffer_free(bsrc);
                ace_buffer_free(bdst);
                for (int k = 0; k < found; k++) ace_device_release(devs[k]);
                return ACE_TEST_FAIL;
            }
            memset(host_out, 0, sizeof(host_out));
            ACE_TEST_CHECK(ace_buffer_read(bdst, host_out, bytes) == ACE_OK);
            if (memcmp(host_out, host_src, bytes) != 0) {
                ace_test_failf(__FILE__, __LINE__, "cross-device data mismatch %s -> %s",
                               device_type_name(props[s].type),
                               device_type_name(props[d].type));
                ace_buffer_free(bsrc);
                ace_buffer_free(bdst);
                for (int k = 0; k < found; k++) ace_device_release(devs[k]);
                return ACE_TEST_FAIL;
            }
            ace_buffer_free(bsrc);
            ace_buffer_free(bdst);
        }
    }

    for (int k = 0; k < found; k++) ace_device_release(devs[k]);
    return ACE_TEST_PASS;
}

/* 跨设备带偏移拷贝：ace_buffer_copy_async 与 ace_buffer_copy_2d（含 pitch/offset） */
static int test_cross_device_offset_copy(ace_device_t dev, void* user_data) {
    (void)dev;
    (void)user_data;

    int total = 0;
    ACE_TEST_CHECK(ace_device_count(ACE_DEVICE_ALL, &total) == ACE_OK);
    if (total < 2) return ACE_TEST_SKIP;

    ace_device_t devs[2] = {NULL, NULL};
    int found = 0;
    for (int i = 0; i < total && found < 2; i++) {
        ace_device_t d = NULL;
        if (ace_device_get(ACE_DEVICE_ALL, i, &d) == ACE_OK && d) devs[found++] = d;
    }
    if (found < 2) {
        for (int i = 0; i < found; i++) ace_device_release(devs[i]);
        return ACE_TEST_SKIP;
    }

    /* 1) 1D 带偏移异步拷贝 */
    enum { N = 128, SRC_OFF = 7, DST_OFF = 11, LEN = 64 };
    unsigned char src[N], init[N], out[N];
    for (int i = 0; i < N; i++) src[i] = (unsigned char)(i * 3 + 1);
    memset(init, 0xEE, sizeof(init));

    ace_buffer_t bsrc = NULL, bdst = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(devs[0], N, &bsrc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(devs[1], N, &bdst) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bsrc, src, N) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bdst, init, N) == ACE_OK);

    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(devs[1], &stream) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_copy_async(bdst, DST_OFF, bsrc, SRC_OFF, LEN, stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(bdst, out, N) == ACE_OK);
    for (int i = 0; i < N; i++) {
        unsigned char expect = (i >= DST_OFF && i < DST_OFF + LEN)
                               ? src[SRC_OFF + (i - DST_OFF)] : 0xEE;
        ACE_TEST_CHECK_MSG(out[i] == expect, "offset copy mismatch at %d: %02x != %02x",
                           i, out[i], expect);
    }
    ace_stream_destroy(stream);
    ace_buffer_free(bsrc);
    ace_buffer_free(bdst);

    /* 2) 2D 带 pitch/offset 跨设备拷贝 */
    enum { W = 20, H = 4, SP = 32, DP = 40, SO = 5, DO = 9,
           SN = SO + SP * H, DN = DO + DP * H };
    unsigned char s2[SN], d2_init[DN], d2_out[DN];
    for (int i = 0; i < SN; i++) s2[i] = (unsigned char)(i * 5 + 9);
    memset(d2_init, 0xDD, sizeof(d2_init));

    ace_buffer_t bs2 = NULL, bd2 = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(devs[0], SN, &bs2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(devs[1], DN, &bd2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bs2, s2, SN) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bd2, d2_init, DN) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_copy_2d(bd2, DO, DP, bs2, SO, SP, W, H) == ACE_OK);
    memset(d2_out, 0, sizeof(d2_out));
    ACE_TEST_CHECK(ace_buffer_read(bd2, d2_out, DN) == ACE_OK);
    for (int r = 0; r < H; r++) {
        for (int c = 0; c < DP; c++) {
            int di = DO + r * DP + c;
            unsigned char expect = (c < W) ? s2[SO + r * SP + c] : 0xDD;
            ACE_TEST_CHECK_MSG(d2_out[di] == expect,
                               "cross-device copy_2d mismatch at row %d col %d", r, c);
        }
    }
    ace_buffer_free(bs2);
    ace_buffer_free(bd2);
    for (int i = 0; i < found; i++) ace_device_release(devs[i]);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"copy_and_launch", test_same_and_cross_device, NULL},
        {"cross_device_offset_copy", test_cross_device_offset_copy, NULL},
    };
    return ace_test_run_once("Multi-Device Tests", cases,
                             sizeof(cases) / sizeof(cases[0]));
}
