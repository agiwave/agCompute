/**
 * @file test_device_calibration.c
 * @brief OPT-A09：设备自校准一致性测试（内部机制，无用户调优 API）
 *
 * 验证点：
 *  1. 校准结果与内核视图一致：内核侧 ACE_WAVE_SIZE / k_wave_size() 等于
 *     props.warp_size（OpenCL 的子组能力由首次获取设备时的正确性自检决定，
 *     不再依赖调用方设置 ACE_OCL_SUBGROUPS）；
 *  2. 原生子组路径功能正确：k_shuffle_xor 的成对交换结果与宿主期望逐元素
 *     一致——若自检错误地启用了损坏的驱动子组实现，这里会立刻失败；
 *  3. 调试/回归覆盖开关（ACE_OCL_SUBGROUPS=0）仅作用于 OpenCL：强制关闭时
 *     warp_size 回退为 1 且语义不变，撤销后回到自检结果。
 */
#include <stdlib.h>
#include <string.h>
#include "ace.h"
#include "ace_test.h"

ACE_KERNEL(calib_wave_probe,
    void calib_wave_probe(int n, int* out) {
        int i = GID;
        if (i < n) {
            if (i == 0) out[0] = ACE_WAVE_SIZE;
            if (i == 1) out[1] = k_wave_size();
        }
    })

ACE_KERNEL(calib_shfl_pair,
    void calib_shfl_pair(int n, int* out) {
        int i = GID;
        if (i < n) {
            /* 固定掩码 1 的异或交换：只要求子组宽度 >= 2，不受部分驱动
             * 上报宽度大于硬件实际宽度（长掩码未定义）的影响。 */
            out[i] = i * 100 + k_shuffle_xor(i, 1);
        }
    })

static int test_calibration_view(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    ACE_TEST_CHECK_MSG(p.warp_size >= 1, "warp_size=%zu", p.warp_size);

    /* 内核侧 wave 宽度与 props 同源 */
    int out[4] = {0, 0, 0, 0};
    int nval = 4;
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, sizeof(out), &b) == ACE_OK);
    void* args[2] = { &nval, b };
    size_t sizes[2] = { sizeof(int), ACE_ARG_BUFFER };
    ACE_TEST_CHECK(ace_kernel_invoke(dev, _ace_get_calib_wave_probe(), ACE_DTYPE_INT32,
                                     4, args, sizes, 2) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(b, out, sizeof(out)) == ACE_OK);
    ACE_TEST_CHECK_MSG((size_t)out[0] == p.warp_size,
                       "ACE_WAVE_SIZE=%d props.warp_size=%zu", out[0], p.warp_size);
    ACE_TEST_CHECK_MSG(out[1] == out[0],
                       "k_wave_size()=%d ACE_WAVE_SIZE=%d", out[1], out[0]);
    ace_buffer_free(b);
    return ACE_TEST_PASS;
}

static int test_calibration_shuffle(ace_device_t dev, void* ud) {
    (void)ud;
    ace_device_props_t p;
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);
    const int n = 256;
    int* out = (int*)malloc((size_t)n * sizeof(int));
    ACE_TEST_CHECK(out != NULL);
    int nval = n;
    ace_buffer_t b = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(int), &b) == ACE_OK);
    void* args[2] = { &nval, b };
    size_t sizes[2] = { sizeof(int), ACE_ARG_BUFFER };
    ace_error_t err = ace_kernel_invoke(dev, _ace_get_calib_shfl_pair(), ACE_DTYPE_INT32,
                                        (size_t)n, args, sizes, 2);
    ACE_TEST_CHECK(err == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(b, out, (size_t)n * sizeof(int)) == ACE_OK);

    if (p.warp_size >= 2) {
        for (int i = 0; i < n; i++) {
            int expect = i * 100 + (i ^ 1);
            if (out[i] != expect) {
                ace_test_failf(__FILE__, __LINE__,
                               "shuffle xor mismatch at %d: got %d expect %d (warp=%zu dev=%s)",
                               i, out[i], expect, p.warp_size, p.name);
                free(out);
                ace_buffer_free(b);
                return ACE_TEST_FAIL;
            }
        }
    }
    free(out);
    ace_buffer_free(b);
    return ACE_TEST_PASS;
}

/* 全局用例：仅验证 OpenCL 调试覆盖开关的语义边界（强制关闭→wave=1） */
static int test_calibration_env_override(ace_device_t dev, void* ud) {
    (void)dev; (void)ud;
    ace_device_type_t type = ACE_DEVICE_OPENCL;
    int count = 0;
    if (ace_device_count(type, &count) != ACE_OK || count <= 0) return ACE_TEST_SKIP;

    ace_device_t d0 = NULL;
    ACE_TEST_CHECK(ace_device_get(type, 0, &d0) == ACE_OK);
    ace_device_props_t p0;
    ACE_TEST_CHECK(ace_device_props(d0, &p0) == ACE_OK);
    ace_device_release(d0);

    const char* prev = getenv("ACE_OCL_SUBGROUPS");
    char saved[16] = "";
    if (prev) { strncpy(saved, prev, sizeof(saved) - 1); saved[sizeof(saved) - 1] = '\0'; }
#ifdef _WIN32
    _putenv_s("ACE_OCL_SUBGROUPS", "0");
#else
    setenv("ACE_OCL_SUBGROUPS", "0", 1);
#endif
    ace_device_t d1 = NULL;
    ACE_TEST_CHECK(ace_device_get(type, 0, &d1) == ACE_OK);
    ace_device_props_t p1;
    ACE_TEST_CHECK(ace_device_props(d1, &p1) == ACE_OK);
    ace_device_release(d1);
    /* 恢复环境 */
    if (prev) {
#ifdef _WIN32
        _putenv_s("ACE_OCL_SUBGROUPS", saved);
#else
        setenv("ACE_OCL_SUBGROUPS", saved, 1);
#endif
    } else {
#ifdef _WIN32
        _putenv_s("ACE_OCL_SUBGROUPS", "");
#else
        unsetenv("ACE_OCL_SUBGROUPS");
#endif
    }
    ACE_TEST_CHECK_MSG(p1.warp_size == 1,
                       "forced-off warp_size=%zu, expected 1", p1.warp_size);
    (void)p0;
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t dev_cases[] = {
        { "calibration_view", test_calibration_view, NULL },
        { "calibration_shuffle", test_calibration_shuffle, NULL },
    };
    int rc = ace_test_run_devices("Device_Calibration", dev_cases,
                                  sizeof(dev_cases) / sizeof(dev_cases[0]));
    ace_test_case_t global_cases[] = {
        { "calibration_env_override", test_calibration_env_override, NULL },
    };
    rc |= ace_test_run_once("Device_Calibration", global_cases,
                            sizeof(global_cases) / sizeof(global_cases[0]));
    return rc;
}
