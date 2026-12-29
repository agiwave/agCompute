/**
 * @file test_pipeline.c
 * @brief OPT-B02：基于 OPT-M08 的可移植双缓冲全局->共享内存流水线
 *
 * 内核源码不含任何设备/厂商/ISA 判断，仅使用 ACE_SHARED、ACE_ASYNC_COPY*
 * 与 BARRIER 等价语义。每个块处理 4 个 64 元素 tile：计算当前 tile 的同时
 * 异步预取下一 tile 到另一半共享内存，验证双缓冲重叠与尾块边界安全。
 *
 * 验证内容：
 *   1. 双缓冲流水线（4 tile × 64）在提交后重叠计算的数值正确性；
 *   2. 尾块非整除长度与未对齐源偏移的边界安全；
 *   3. FLOAT32/FLOAT16/BFLOAT16 多类型逐元素数值一致性。
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(pl_double_buffer,
    void pl_double_buffer(int n, int offset, ACE_T* in, ACE_T* out) {
        ACE_SHARED(ACE_T, smem, 128);
        int tid = LID;
        int base = BID * 256;
        float acc = 0.0f;

        /* ACE_ASYNC_COPY_BEGIN 在 OpenCL 路径声明事件变量，必须与后续
         * COPY/COMMIT/WAIT 处于同一作用域，此处置于函数体顶层。 */
        ACE_ASYNC_COPY_BEGIN();
        int cnt0 = n - base;
        if (cnt0 > 64) cnt0 = 64;
        if (cnt0 < 0) cnt0 = 0;
        ACE_ASYNC_COPY(smem, 0, in, offset + base, cnt0);
        ACE_ASYNC_COPY_COMMIT();
        ACE_ASYNC_COPY_WAIT();

        for (int t = 0; t < 4; ++t) {
            int cur = t & 1;
            int cur_off = base + t * 64;
            int cnt = n - cur_off;
            if (cnt > 64) cnt = 64;
            if (cnt < 0) cnt = 0;
            int nxt = t + 1;
            if (nxt < 4) {
                int nxt_off = base + nxt * 64;
                int cnt1 = n - nxt_off;
                if (cnt1 > 64) cnt1 = 64;
                if (cnt1 < 0) cnt1 = 0;
                /* 计算当前 tile 的同时，异步预取下一 tile 到另一半共享内存 */
                ACE_ASYNC_COPY(smem, (nxt & 1) * 64, in, offset + nxt_off, cnt1);
            }
            ACE_ASYNC_COPY_COMMIT();
            float weight = (float)(t + 1) * 0.25f;
            for (int i = tid; i < cnt; i += BSIZE)
                acc += weight * k_to_float(smem[cur * 64 + i]);
            /* 等待下一 tile 拷贝完成，同时作为块屏障保证当前 tile 读取结束 */
            ACE_ASYNC_COPY_WAIT();
        }
        out[BID * BSIZE + tid] = k_from_float(acc);
    }
)

typedef struct {
    ace_dtype_t dtype;
    const char* name;
    size_t elem_size;
    float tolerance;
} pl_dtype_t;

static const pl_dtype_t g_dtypes[] = {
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
        if (exp == 31u)
            u = sign | (man ? 0x7FC00000u : 0x7F800000u) | (man << 13);
        else
            u = sign | ((exp + 112u) << 23) | (man << 13);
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

static int run_case(ace_device_t dev, const pl_dtype_t* dt, int n, int offset_elems) {
    const int block = 32;
    const int grid = (n + 255) / 256;
    const size_t out_elems = (size_t)grid * block;
    size_t in_elems = (size_t)offset_elems + (size_t)n;

    unsigned char* hin = (unsigned char*)calloc(in_elems, dt->elem_size);
    unsigned char* hout = (unsigned char*)calloc(out_elems, dt->elem_size);
    if (!hin || !hout) { free(hin); free(hout); return ACE_TEST_FAIL; }
    for (int i = 0; i < n; i++)
        host_write(hin + (size_t)(offset_elems + i) * dt->elem_size, dt->dtype,
                   (float)((i * 5) % 19 - 9) * 0.25f);

    ace_buffer_t bin = NULL, bout = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, in_elems * dt->elem_size, &bin) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_alloc(dev, out_elems * dt->elem_size, &bout) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_write(bin, hin, in_elems * dt->elem_size) == ACE_OK);

    int arg_n = n, arg_off = offset_elems;
    void* args[] = {&arg_n, &arg_off, bin, bout};
    size_t sizes[] = {sizeof(int), sizeof(int), 0, 0};
    ace_launch_config_t cfg = ace_launch_1d((size_t)grid * block, (size_t)block);
    cfg.grid[0] = (size_t)grid;
    ace_error_t err = ace_kernel_launch(dev, _ace_get_pl_double_buffer(), dt->dtype,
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
        int base = b * 256;
        for (int tid = 0; tid < block; tid++) {
            float want = 0.0f;
            for (int t = 0; t < 4; ++t) {
                int cur_off = base + t * 64;
                int cnt = n - cur_off;
                if (cnt > 64) cnt = 64;
                if (cnt < 0) cnt = 0;
                float weight = (float)(t + 1) * 0.25f;
                for (int i = tid; i < cnt; i += block)
                    want += weight * host_read(
                        hin + (size_t)(offset_elems + cur_off + i) * dt->elem_size, dt->dtype);
            }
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

static int test_pipeline(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int sizes[] = {64, 256, 317, 769};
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
        {"double_buffer_pipeline", test_pipeline, NULL},
    };
    return ace_test_run_devices("Pipeline_Test", cases, 1);
}
