/**
 * @file test_buffer_pool.c
 * @brief OPT-M09：内部设备缓冲复用池正确性与隔离性验证
 *
 * 调用方只使用 ace_buffer_alloc / ace_buffer_free，不感知池化；
 * 验证反复分配释放、best-fit 复用、多缓冲同时存活以及跨尺寸交替时
 * 读写内容不被复用缓冲污染，且两个同时存活的缓冲不互相别名。
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

static void fill_pattern(unsigned char* p, size_t n, unsigned int seed) {
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)((i * 31u + seed * 17u) & 0xFFu);
}

static int check_round(ace_device_t dev, size_t size, unsigned int seed) {
    unsigned char* src = (unsigned char*)malloc(size);
    unsigned char* dst = (unsigned char*)calloc(size, 1);
    if (!src || !dst) { free(src); free(dst); return ACE_TEST_FAIL; }
    fill_pattern(src, size, seed);

    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, size, &b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(b, src, size) == ACE_OK);
    memset(dst, 0, size);
    ACE_TEST_CHECK(ace_buffer_read(b, dst, size) == ACE_OK);
    ACE_TEST_CHECK(memcmp(src, dst, size) == 0);
    ace_buffer_free(b);
    free(src);
    free(dst);
    return ACE_TEST_PASS;
}

static int test_pool(ace_device_t dev, void* user_data) {
    (void)user_data;
    const size_t sizes[] = {1024, 32768, 262144, 1024, 65536};

    /* 反复分配/释放同一组尺寸，覆盖池的 best-fit 复用路径 */
    for (int round = 0; round < 3; round++) {
        for (int s = 0; s < (int)(sizeof(sizes) / sizeof(sizes[0])); s++) {
            int rc = check_round(dev, sizes[s], (unsigned int)(round * 16 + s + 1));
            if (rc != ACE_TEST_PASS) return rc;
        }
    }

    /* 三个同时存活的缓冲必须有独立存储，并且乱序释放后可再次复用 */
    const size_t sz_a = 4096, sz_b = 8192, sz_c = 2048;
    unsigned char *ha = (unsigned char*)malloc(sz_a);
    unsigned char *hb = (unsigned char*)malloc(sz_b);
    unsigned char *hc = (unsigned char*)malloc(sz_c);
    unsigned char *ra = (unsigned char*)calloc(sz_a, 1);
    unsigned char *rb = (unsigned char*)calloc(sz_b, 1);
    unsigned char *rc = (unsigned char*)calloc(sz_c, 1);
    ACE_TEST_CHECK(ha && hb && hc && ra && rb && rc);
    fill_pattern(ha, sz_a, 11);
    fill_pattern(hb, sz_b, 22);
    fill_pattern(hc, sz_c, 33);

    ace_buffer_t ba = NULL, bb = NULL, bc = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sz_a, &ba) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sz_b, &bb) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sz_c, &bc) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(ba, ha, sz_a) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bb, hb, sz_b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bc, hc, sz_c) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(ba, ra, sz_a) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bb, rb, sz_b) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(bc, rc, sz_c) == ACE_OK);
    ACE_TEST_CHECK(memcmp(ha, ra, sz_a) == 0);
    ACE_TEST_CHECK(memcmp(hb, rb, sz_b) == 0);
    ACE_TEST_CHECK(memcmp(hc, rc, sz_c) == 0);

    ace_buffer_free(bb);
    ace_buffer_free(ba);
    ace_buffer_free(bc);

    /* 从池中取回小于原块的尺寸（best-fit），写入后校验长度与内容 */
    int sub = check_round(dev, 1500, 99);
    free(ha); free(hb); free(hc);
    free(ra); free(rb); free(rc);
    return sub;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"buffer_pool_reuse", test_pool, NULL},
    };
    return ace_test_run_devices("Buffer_Pool_Test", cases, 1);
}
