/**
 * @file test_async_copy.c
 * @brief OPT-M08：五端统一的可移植异步全局->共享内存拷贝机制
 *
 * 内核源码仅使用 ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT，不含任何设备、
 * 厂商或指令集判断；框架内部映射到 CUDA cp.async / OpenCL
 * async_work_group_copy / 其它后端等价同步退化路径。
 *
 * 验证内容：
 *   1. 多段拷贝（事件链/拷贝组）与提交后重叠计算的正确性；
 *   2. 尾块非整除长度与未对齐源指针的边界安全；
 *   3. FLOAT32/FLOAT16/BFLOAT16 多类型逐元素数值一致性。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(ac_two_copy,
    void ac_two_copy(int n, int offset, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, smem, 128);
        int tid = LID;
        int base = BID * 64;
        int cnt = n - base;
        if (cnt > 64) cnt = 64;
        if (cnt < 0) cnt = 0;
        int first = cnt >> 1;

        ACE_ASYNC_COPY_BEGIN();
        ACE_ASYNC_COPY(smem, 0, in, offset + base, first);
        ACE_ASYNC_COPY(smem, first, in, offset + base + first, cnt - first);
        ACE_ASYNC_COPY_COMMIT();
        /* 与拷贝重叠的独立标量计算（不依赖 smem） */
        float bias = (float)(BID + 1) * 0.125;
        ACE_ASYNC_COPY_WAIT();

        float s = bias;
        for (int i = tid; i < cnt; i += BSIZE) s += k_to_float(smem[i]);
        out[BID * BSIZE + tid] = k_from_float(s);
    }
)

/* dtype 描述（与 test_llm_kernels.c 一致的轻量宿主读写） */
typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} ac_dtype_t;

static const ac_dtype_t g_dtypes[] = {
    {ACE_DTYPE_FLOAT32,  "FLOAT32",  4, 1e-4f},
    {ACE_DTYPE_FLOAT16,  "FLOAT16",  2, 2e-2f},
    {ACE_DTYPE_BFLOAT16, "BFLOAT16", 2, 5e-2f},
};

static float host_read(const unsigned char* p, ace_dtype_t dt) {
    if (dt == ACE_DTYPE_FLOAT32) { float v; memcpy(&v, p, 4); return v; }
    if (dt == ACE_DTYPE_FLOAT16) {
        unsigned short h; memcpy(&h, p, 2);
        unsigned int sign = (unsigned int)(h & 0x8000u) << 16;
        unsigned int exp = (h >> 10) & 0x1Fu;
        unsigned int man = h & 0x3FFu;
        unsigned int u;
        if (exp == 0u) {
            float v = (float)man * 5.9604644775390625e-8f;
            return sign ? -v : v;
        }
        if (exp == 31u) {
            u = sign | (man ? 0x7FC00000u : 0x7F800000u) | (man << 13);
        } else {
            u = sign | ((exp + 112u) << 23) | (man << 13);
        }
        float v; memcpy(&v, &u, 4); return v;
    }
    unsigned short b; memcpy(&b, p, 2);
    unsigned int u = (unsigned int)b << 16;
    float v; memcpy(&v, &u, 4); return v;
}

static void host_write(unsigned char* p, ace_dtype_t dt, float f) {
    if (dt == ACE_DTYPE_FLOAT32) { memcpy(p, &f, 4); return; }
    unsigned int u; memcpy(&u, &f, 4);
    unsigned short h = 0;
    if (dt == ACE_DTYPE_BFLOAT16) {
        h = (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    } else {
        unsigned int sign = (u >> 16) & 0x8000u;
        int e = (int)((u >> 23) & 0xFFu) - 127 + 15;
        unsigned int man = (u >> 13) & 0x3FFu;
        if (e <= 0) h = (unsigned short)sign;
        else if (e >= 31) h = (unsigned short)(sign | 0x7C00u);
        else h = (unsigned short)(sign | ((unsigned int)e << 10) | man);
    }
    memcpy(p, &h, 2);
}

static int run_case(ace_device_t dev, const ac_dtype_t* dt, int n, int offset_elems) {
    const int block = 32;
    const int grid = (n + 63) / 64;
    const size_t out_elems = (size_t)grid * block;
    size_t in_elems = (size_t)offset_elems + (size_t)n;

    unsigned char* hin = (unsigned char*)calloc(in_elems, dt->elem_size);
    unsigned char* hout = (unsigned char*)calloc(out_elems, dt->elem_size);
    if (!hin || !hout) { free(hin); free(hout); return ACE_TEST_FAIL; }
    /* 从非对齐元素偏移开始填充，覆盖 cp.async 4B/16B 对齐回退分支 */
    for (int i = 0; i < n; i++)
        host_write(hin + (size_t)(offset_elems + i) * dt->elem_size, dt->dtype,
                   (float)((i * 3) % 17 - 8) * 0.25f);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_elems * dt->elem_size, &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_elems * dt->elem_size, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, hin, in_elems * dt->elem_size) == ACE_OK);

    int arg_n = n, arg_off = offset_elems;
    void* args[] = {&arg_n, &arg_off, bin, bout};
    size_t sizes[] = {sizeof(int), sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)grid * block, (size_t)block);
    cfg.grid[0] = (size_t)grid;
    ace_error_t err = ace_kernel_launch(dev, _ace_get_ac_two_copy(), dt->dtype,
                                        &cfg, args, sizes, 4);
    if (err != ACE_OK) {
        printf("  launch failed err=%d dtype=%s n=%d\n", err, dt->name, n);
        ace_buffer_free(bin); ace_buffer_free(bout);
        free(hin); free(hout);
        return ACE_TEST_FAIL;
    }
    ACE_TEST_CHECK(ace_buffer_read(bout, hout, out_elems * dt->elem_size) == ACE_OK);

    int fail = 0;
    for (int b = 0; b < grid; b++) {
        int cnt = n - b * 64;
        if (cnt > 64) cnt = 64;
        if (cnt < 0) cnt = 0;
        float bias = (float)(b + 1) * 0.125f;
        for (int tid = 0; tid < block; tid++) {
            float want = bias;
            for (int i = tid; i < cnt; i += block)
                want += host_read(hin + (size_t)(offset_elems + b * 64 + i) * dt->elem_size,
                                  dt->dtype);
            float got = host_read(hout + ((size_t)b * block + tid) * dt->elem_size, dt->dtype);
            if (!(fabsf(got - want) <= dt->tolerance * (1.0f + fabsf(want)))) {
                ace_test_failf(__FILE__, __LINE__,
                               "%s n=%d block=%d tid=%d: got=%g want=%g",
                               dt->name, n, b, tid, got, want);
                fail = 1;
                break;
            }
        }
        if (fail) break;
    }
    ace_buffer_free(bin);
    ace_buffer_free(bout);
    free(hin);
    free(hout);
    return fail ? ACE_TEST_FAIL : ACE_TEST_PASS;
}

static int test_async_copy(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int sizes[] = {64, 65, 129, 193};
    for (int d = 0; d < (int)(sizeof(g_dtypes) / sizeof(g_dtypes[0])); d++) {
        for (int s = 0; s < 4; s++) {
            int rc = run_case(dev, &g_dtypes[d], sizes[s], s & 1);
            if (rc != ACE_TEST_PASS) return rc;
        }
    }
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"portable_async_copy", test_async_copy, NULL},
    };
    return ace_test_run_devices("Async_Copy_Test", cases, 1);
}
