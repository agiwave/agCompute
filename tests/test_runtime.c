/**
 * @file test_runtime.c
 * @brief 跨后端运行时契约测试（设备属性 / 能力宏 / 流与事件 / 异步调用 / 包装所有权）
 *
 * 目标：同一份上层代码在 CPU / CUDA / OpenCL 等后端上获得一致的可观察语义，
 * 用户无需按设备类型分支。所有用例通过 ace_test_run_devices 在每个可用设备上运行。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
  #include <windows.h>
#else
  #include <sched.h>
#endif
#include "ace.h"
#include "ace_runtime.h"
#include "ace_test.h"

/* ============================================================================
 * Kernels
 * ============================================================================ */

/* 写入 out[0..n) = val */
ACE_KERNEL(rt_fill,
    void rt_fill(ACE_T* out, int n, ACE_T val) {
        int i = GID;
        if (i < n) out[i] = val;
    }
)

/* 导出设备能力编译宏取值，供与运行时 props 对照 */
ACE_KERNEL(rt_caps,
    void rt_caps(int* out) {
        if (GID == 0) {
            out[0] = (int)ACE_DEVICE_MAX_SHARED_MEMORY;
            out[1] = (int)ACE_DEVICE_MAX_THREADS;
            out[2] = (int)ACE_DEVICE_COMPUTE_UNITS;
            out[3] = (int)ACE_DEVICE_WARP_SIZE;
        }
    }
)

/* ============================================================================
 * 1. 设备属性契约：跨后端统一字段必须有效且自洽
 * ============================================================================ */

static int test_device_props_contract(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    memset(&p, 0, sizeof(p));
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);

    ACE_TEST_CHECK_MSG(p.name[0] != '\0', "empty device name");
    ACE_TEST_CHECK_MSG(p.vendor[0] != '\0', "empty device vendor");
    ACE_TEST_CHECK_MSG(p.arch[0] != '\0', "empty device arch");
    ACE_TEST_CHECK_MSG(p.total_memory > 0, "total_memory must be > 0");
    ACE_TEST_CHECK_MSG(p.max_threads > 0, "max_threads must be > 0");
    ACE_TEST_CHECK_MSG(p.compute_units > 0, "compute_units must be > 0");
    ACE_TEST_CHECK_MSG(p.max_shared_memory > 0, "max_shared_memory must be > 0");
    ACE_TEST_CHECK_MSG(p.integrated == 0 || p.integrated == 1,
                       "integrated must be 0 or 1, got %d", p.integrated);

    /* warp_size：0 表示未知，运行时统一契约要求给出确定值（无 shuffle 时为 1） */
    ACE_TEST_CHECK_MSG(p.warp_size >= 1, "warp_size must be >= 1, got %zu", p.warp_size);
    ACE_TEST_CHECK_MSG((p.warp_size & (p.warp_size - 1)) == 0,
                       "warp_size must be a power of two, got %zu", p.warp_size);

    /* optin 为 0 表示“同 max_shared_memory”，否则不得小于默认上限 */
    ACE_TEST_CHECK_MSG(p.max_shared_memory_optin == 0 ||
                       p.max_shared_memory_optin >= p.max_shared_memory,
                       "optin shared memory %zu < default %zu",
                       p.max_shared_memory_optin, p.max_shared_memory);

    /* 若报告了每 CU 上限，则不得小于每工作组上限 */
    if (p.max_threads_per_cu > 0) {
        ACE_TEST_CHECK_MSG((size_t)p.max_threads_per_cu >= p.max_threads,
                           "max_threads_per_cu %d < max_threads %zu",
                           p.max_threads_per_cu, p.max_threads);
    }
    if (p.clock_rate_khz > 0) {
        ACE_TEST_CHECK_MSG(p.clock_rate_khz >= 1000 && p.clock_rate_khz <= 10000000,
                           "implausible clock_rate_khz %d", p.clock_rate_khz);
    }
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 2. 能力编译宏与运行时设备属性一致
 * ============================================================================ */

static int test_capability_macros(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_device_props_t p;
    memset(&p, 0, sizeof(p));
    ACE_TEST_CHECK(ace_device_props(dev, &p) == ACE_OK);

    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, 16, &out) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_memset(out, 0, 0xFF, 16) == ACE_OK);

    int args_dummy = 0;
    void* args[] = { out };
    size_t sizes[] = { 0 };
    (void)args_dummy;
    ace_error_t err = ace_kernel_invoke(dev, _ace_get_rt_caps(), ACE_DTYPE_FLOAT32,
                                        1, args, sizes, 1);
    ACE_TEST_CHECK_MSG(err == ACE_OK, "rt_caps invoke failed: %s", ace_error_string(err));

    int vals[4] = {0, 0, 0, 0};
    ACE_TEST_CHECK(ace_buffer_read(out, vals, sizeof(vals)) == ACE_OK);
    ace_buffer_free(out);

    ACE_TEST_CHECK_MSG(vals[0] > 0, "ACE_DEVICE_MAX_SHARED_MEMORY must be > 0");
    ACE_TEST_CHECK_MSG((size_t)vals[0] == p.max_shared_memory,
                       "ACE_DEVICE_MAX_SHARED_MEMORY=%d != props.max_shared_memory=%zu",
                       vals[0], p.max_shared_memory);
    ACE_TEST_CHECK_MSG(vals[1] > 0 && (size_t)vals[1] == p.max_threads,
                       "ACE_DEVICE_MAX_THREADS=%d != props.max_threads=%zu",
                       vals[1], p.max_threads);
    /* CPU 为静态编译，ACE_DEVICE_COMPUTE_UNITS 是保守下界；GPU 后端与 props 相等 */
    ACE_TEST_CHECK_MSG(vals[2] >= 1 && vals[2] <= p.compute_units,
                       "ACE_DEVICE_COMPUTE_UNITS=%d not in [1, props.compute_units=%d]",
                       vals[2], p.compute_units);
    ACE_TEST_CHECK_MSG(vals[3] >= 1 && (size_t)vals[3] == p.warp_size,
                       "ACE_DEVICE_WARP_SIZE=%d != props.warp_size=%zu",
                       vals[3], p.warp_size);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 3. 流 / 事件生命周期：create -> record -> sync -> query
 * ============================================================================ */

static int test_event_lifecycle(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);
    ACE_TEST_CHECK(stream != NULL);

    ACE_TEST_CHECK(ace_stream_query(stream) == ACE_OK);
    int capturing = -1;
    ace_error_t cap_err = ace_stream_is_capturing(stream, &capturing);
    if (cap_err == ACE_OK) ACE_TEST_CHECK(capturing == 0);

    ace_event_t e0 = NULL, e1 = NULL;
    ACE_TEST_CHECK(ace_event_create(dev, 0, &e0) == ACE_OK);
    ACE_TEST_CHECK(ace_event_create(dev, 0, &e1) == ACE_OK);

    ACE_TEST_CHECK(ace_event_record(stream, e0) == ACE_OK);
    ACE_TEST_CHECK(ace_event_sync(e0) == ACE_OK);
    ACE_TEST_CHECK(ace_event_query(e0) == ACE_OK);

    ACE_TEST_CHECK(ace_event_record(stream, e1) == ACE_OK);
    ACE_TEST_CHECK(ace_event_sync(e1) == ACE_OK);
    ACE_TEST_CHECK(ace_event_query(e1) == ACE_OK);

    /* 流等待事件 + 事件重复记录（覆盖旧记录，不得泄漏/失败）。
     * wait_event 是与性能直接相关的核心能力，五端都必须支持，
     * 不接受降级为 NOT_SUPPORTED。 */
    ACE_TEST_CHECK(ace_event_record(stream, e0) == ACE_OK);
    ACE_TEST_CHECK_MSG(ace_stream_wait_event(stream, e0, 0) == ACE_OK,
                       "wait_event: unexpected error %s",
                       ace_error_string(ace_stream_wait_event(stream, e0, 0)));
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    /* 事件完成点是「record 之前入队的流工作完成」，须显式等待事件本身 */
    ACE_TEST_CHECK(ace_event_sync(e0) == ACE_OK);
    ACE_TEST_CHECK(ace_event_query(e0) == ACE_OK);

    /* 非法参数 */
    ACE_TEST_CHECK(ace_event_create(dev, 0, NULL) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_stream_wait_event(stream, NULL, 0) == ACE_ERROR_INVALID);

    ace_event_destroy(e0);
    ace_event_destroy(e1);
    ace_stream_destroy(stream);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 4. ace_kernel_invoke_async：所有后端（含无原生异步入口的 CPU）都可用
 * ============================================================================ */

static int test_invoke_async(ace_device_t dev, void* user_data) {
    (void)user_data;
    enum { N = 1024 };
    float val = 7.25f;

    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, N * sizeof(float), &out) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_memset(out, 0, 0, N * sizeof(float)) == ACE_OK);

    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);

    int n = N;
    void* args[] = { out, &n, &val };
    size_t sizes[] = { 0, sizeof(int), sizeof(float) };
    ace_error_t err = ace_kernel_invoke_async(dev, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                              N, args, sizes, 3, stream);
    ACE_TEST_CHECK_MSG(err == ACE_OK, "invoke_async failed: %s", ace_error_string(err));
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    float host[N];
    memset(host, 0, sizeof(host));
    ACE_TEST_CHECK(ace_buffer_read(out, host, sizeof(host)) == ACE_OK);
    for (int i = 0; i < N; i++) {
        ACE_TEST_CHECK_MSG(host[i] == val, "invoke_async mismatch at %d: %g != %g",
                           i, host[i], val);
    }

    /* 参数校验 */
    ACE_TEST_CHECK(ace_kernel_invoke_async(NULL, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                           N, args, sizes, 3, stream) == ACE_ERROR_INVALID);
    ACE_TEST_CHECK(ace_kernel_invoke_async(dev, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                           N, args, sizes, 3, NULL) == ACE_ERROR_INVALID);

    ace_stream_destroy(stream);
    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 5. ace_buffer_wrap_native 所有权：释放包装不得释放原生内存
 * ============================================================================ */

static int test_wrap_native_ownership(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_buffer_t buf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, 64, &buf) == ACE_OK);

    void* native = NULL;
    ace_error_t perr = ace_buffer_native_ptr(buf, &native);
    if (perr == ACE_ERROR_NOT_SUPPORTED) {
        ace_buffer_free(buf);
        return ACE_TEST_SKIP;
    }
    ACE_TEST_CHECK_MSG(perr == ACE_OK && native != NULL,
                       "buffer_native_ptr failed: %s", ace_error_string(perr));

    ace_buffer_t wrap = NULL;
    ace_error_t werr = ace_buffer_wrap_native(dev, native, 64, &wrap);
    if (werr == ACE_ERROR_NOT_SUPPORTED) {
        ace_buffer_free(buf);
        return ACE_TEST_SKIP;
    }
    ACE_TEST_CHECK_MSG(werr == ACE_OK && wrap != NULL,
                       "wrap_native failed: %s", ace_error_string(werr));

    float data[4] = {1.5f, -2.25f, 3.75f, 4.0f};
    ACE_TEST_CHECK(ace_buffer_write(wrap, data, sizeof(data)) == ACE_OK);

    float out[4] = {0, 0, 0, 0};
    ACE_TEST_CHECK(ace_buffer_read(buf, out, sizeof(out)) == ACE_OK);
    for (int i = 0; i < 4; i++) {
        ACE_TEST_CHECK_MSG(out[i] == data[i], "wrap write mismatch at %d", i);
    }

    /* 释放包装对象后，原缓冲区的内存与数据仍须有效 */
    ace_buffer_free(wrap);
    memset(out, 0, sizeof(out));
    ACE_TEST_CHECK(ace_buffer_read(buf, out, sizeof(out)) == ACE_OK);
    for (int i = 0; i < 4; i++) {
        ACE_TEST_CHECK_MSG(out[i] == data[i], "native memory corrupted after wrap free at %d", i);
    }

    ace_buffer_free(buf);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 6. ace_stream_launch_host_func：流宿主回调在所有支持后端语义一致
 * ============================================================================ */

typedef struct {
    int called;
} rt_host_cb_state_t;

static void rt_host_cb(void* user_data) {
    rt_host_cb_state_t* st = (rt_host_cb_state_t*)user_data;
    st->called = 1;
}

static int test_stream_host_func(ace_device_t dev, void* user_data) {
    (void)user_data;
    enum { N = 256 };
    float val = 3.5f;

    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, N * sizeof(float), &out) == ACE_OK);
    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);

    int n = N;
    void* args[] = { out, &n, &val };
    size_t sizes[] = { 0, sizeof(int), sizeof(float) };
    ace_error_t err = ace_kernel_invoke_async(dev, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                              N, args, sizes, 3, stream);
    ACE_TEST_CHECK_MSG(err == ACE_OK, "invoke_async before host func failed: %s",
                       ace_error_string(err));

    rt_host_cb_state_t st = { 0 };
    err = ace_stream_launch_host_func(stream, rt_host_cb, &st);
    ACE_TEST_CHECK_MSG(err == ACE_OK, "launch_host_func failed: %s", ace_error_string(err));
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    /* CUDA/OpenCL 回调可能在驱动线程上触发，短暂等待覆盖异步回调语义。 */
    for (int i = 0; i < 100000 && !st.called; i++) {
#ifdef _WIN32
        SwitchToThread();
#else
        sched_yield();
#endif
    }
    ACE_TEST_CHECK_MSG(st.called == 1, "stream host callback did not run");

    float host[N];
    memset(host, 0, sizeof(host));
    ACE_TEST_CHECK(ace_buffer_read(out, host, sizeof(host)) == ACE_OK);
    for (int i = 0; i < N; i++) {
        ACE_TEST_CHECK_MSG(host[i] == val, "host func ordering mismatch at %d: %g != %g",
                           i, host[i], val);
    }

    ACE_TEST_CHECK(ace_stream_launch_host_func(stream, NULL, NULL) == ACE_ERROR_INVALID);
    ace_stream_destroy(stream);
    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

/* 多 host func 的流序契约：入队顺序 == 执行顺序且串行（CUDA
 * cuLaunchHostFunc 语义）。每对 host func 之间穿插设备内核制造顺序依赖，
 * 乱序或并发执行都会让日志校验失败。盯住 OpenCL ICD 回调延迟/注册竞态
 * 的修复（触发式串行派发：marker 资格判定 + 队列 in_flight 串行）。 */
typedef struct {
    int* log;
    int* count; /* 共享派发计数：串行按序执行时 log 恰为 [0..K) */
    int id;
} rt_order_cb_t;

static void rt_order_fn(void* user_data) {
    rt_order_cb_t* c = (rt_order_cb_t*)user_data;
    c->log[(*c->count)++] = c->id;
}

static int test_stream_host_func_order(ace_device_t dev, void* user_data) {
    (void)user_data;
    enum { K = 4, N = 64 };
    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);

    ace_buffer_t buf = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, N * sizeof(float), &buf) == ACE_OK);
    int n = N;
    float val = 1.0f;
    void* args[] = { buf, &n, &val };
    size_t sizes[] = { 0, sizeof(int), sizeof(float) };

    int log[K];
    int count = 0;
    memset(log, -1, sizeof(log));
    rt_order_cb_t cbs[K];
    for (int i = 0; i < K; i++) {
        /* host func 之间穿插设备工作，强化"此前工作完成"的顺序依赖 */
        ACE_TEST_CHECK_MSG(
            ace_kernel_invoke_async(dev, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                    N, args, sizes, 3, stream) == ACE_OK,
            "invoke_async #%d failed", i);
        cbs[i].log = log;
        cbs[i].count = &count;
        cbs[i].id = i;
        ACE_TEST_CHECK_MSG(
            ace_stream_launch_host_func(stream, rt_order_fn, &cbs[i]) == ACE_OK,
            "launch_host_func #%d failed", i);
    }
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);

    for (int i = 0; i < K; i++) {
        ACE_TEST_CHECK_MSG(log[i] == i,
                           "host func ordering violation: log[%d]=%d expected=%d",
                           i, log[i], i);
    }
    ace_stream_destroy(stream);
    ace_buffer_free(buf);
    return ACE_TEST_PASS;
}

/* ============================================================================
 * 自适应契约：视图异步内核/读写、分配退化与提示型 API 不再要求调用方判断
 * NOT_SUPPORTED；仅不可模拟的原生互操作通过 ace_runtime_caps 一次性查询。
 * ============================================================================ */

static int test_adaptive_view_async(ace_device_t dev, void* user_data) {
    (void)user_data;
    enum { N = 64, OFF = 16, VIEW = 32 };
    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);

    ace_buffer_t base = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, N * sizeof(float), &base) == ACE_OK);
    float host[N];
    for (int i = 0; i < N; i++) host[i] = -1.0f;
    ACE_TEST_CHECK(ace_buffer_write(base, host, sizeof(host)) == ACE_OK);

    ace_buffer_t view = NULL;
    ACE_TEST_CHECK(ace_buffer_offset(base, OFF * sizeof(float), VIEW * sizeof(float),
                                      &view) == ACE_OK);
    int n = VIEW;
    float val = 3.5f;
    void* args[] = { view, &n, &val };
    size_t sizes[] = { 0, sizeof(int), sizeof(float) };

    ACE_TEST_CHECK_MSG(ace_kernel_invoke_async(dev, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                               VIEW, args, sizes, 3, stream) == ACE_OK,
                       "invoke_async with view failed");
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(base, host, sizeof(host)) == ACE_OK);
    for (int i = 0; i < N; i++) {
        float expected = (i >= OFF && i < OFF + VIEW) ? 3.5f : -1.0f;
        ACE_TEST_CHECK_MSG(fabsf(host[i] - expected) < 1e-5f,
                           "invoke_async view wrote wrong region [%d]: %g vs %g",
                           i, host[i], expected);
    }

    float val2 = 7.25f;
    void* args2[] = { view, &n, &val2 };
    ace_launch_config_t cfg = ace_launch_1d(VIEW, 32);
    ACE_TEST_CHECK_MSG(ace_kernel_launch_async(dev, _ace_get_rt_fill(), ACE_DTYPE_FLOAT32,
                                               &cfg, args2, sizes, 3, stream) == ACE_OK,
                       "launch_async with view failed");
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_read(base, host, sizeof(host)) == ACE_OK);
    for (int i = 0; i < N; i++) {
        float expected = (i >= OFF && i < OFF + VIEW) ? 7.25f : -1.0f;
        ACE_TEST_CHECK_MSG(fabsf(host[i] - expected) < 1e-5f,
                           "launch_async view wrote wrong region [%d]: %g vs %g",
                           i, host[i], expected);
    }

    float pattern[VIEW];
    for (int i = 0; i < VIEW; i++) pattern[i] = (float)(i + 10);
    ACE_TEST_CHECK_MSG(ace_buffer_write_async(view, pattern, sizeof(pattern), stream) == ACE_OK,
                       "write_async with view failed");
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    float got[VIEW];
    ACE_TEST_CHECK_MSG(ace_buffer_read_async(view, got, sizeof(got), stream) == ACE_OK,
                       "read_async with view failed");
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    for (int i = 0; i < VIEW; i++) {
        ACE_TEST_CHECK_MSG(fabsf(got[i] - pattern[i]) < 1e-5f,
                           "view async readback [%d]: %g vs %g", i, got[i], pattern[i]);
    }
    ACE_TEST_CHECK(ace_buffer_read(base, host, sizeof(host)) == ACE_OK);
    for (int i = 0; i < N; i++) {
        float expected = (i >= OFF && i < OFF + VIEW) ? pattern[i - OFF] : -1.0f;
        ACE_TEST_CHECK_MSG(fabsf(host[i] - expected) < 1e-5f,
                           "async view write guard [%d]: %g vs %g", i, host[i], expected);
    }

    ace_buffer_free(view);
    ace_buffer_free(base);
    ace_stream_destroy(stream);
    return ACE_TEST_PASS;
}

static void rt_adaptive_cb(void* user_data) {
    (*(int*)user_data)++;
}

static int test_adaptive_alloc_and_hints(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_stream_t stream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);

    /* 无统一内存后端自动退化为常规设备分配，语义等价 */
    ace_buffer_t mb = NULL;
    ACE_TEST_CHECK_MSG(ace_buffer_alloc_managed(dev, 128, &mb) == ACE_OK,
                       "alloc_managed failed");
    ACE_TEST_CHECK(ace_buffer_memset(mb, 0, 0x5A, 128) == ACE_OK);
    unsigned char tmp[128];
    ACE_TEST_CHECK(ace_buffer_read(mb, tmp, sizeof(tmp)) == ACE_OK);
    ACE_TEST_CHECK(tmp[0] == 0x5A && tmp[127] == 0x5A);
    ACE_TEST_CHECK(ace_buffer_prefetch(mb, dev) == ACE_OK);
    ACE_TEST_CHECK(ace_buffer_free_async(mb, stream) == ACE_OK);

    /* 无流序分配后端自动退化为同步分配/释放 */
    ace_buffer_t ab = NULL;
    ACE_TEST_CHECK_MSG(ace_buffer_alloc_async(dev, 64, &ab, stream) == ACE_OK,
                       "alloc_async failed");
    ACE_TEST_CHECK(ace_buffer_memset_async(ab, 0, 0x33, 64, stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    unsigned char tmp2[64];
    ACE_TEST_CHECK(ace_buffer_read(ab, tmp2, sizeof(tmp2)) == ACE_OK);
    ACE_TEST_CHECK(tmp2[0] == 0x33 && tmp2[63] == 0x33);
    ACE_TEST_CHECK(ace_buffer_free_async(ab, stream) == ACE_OK);

    /* 基础查询/宿主回调在缺少原生入口时等价降级 */
    int capturing = -1;
    ACE_TEST_CHECK(ace_stream_is_capturing(stream, &capturing) == ACE_OK);
    ACE_TEST_CHECK(capturing == 0);
    /* 流序异步释放后，非阻塞 query 允许返回 NOT_READY；同步完成后须为 ACE_OK。 */
    ace_error_t query_err = ace_stream_query(stream);
    ACE_TEST_CHECK(query_err == ACE_OK || query_err == ACE_ERROR_NOT_READY);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_query(stream) == ACE_OK);
    int called = 0;
    ACE_TEST_CHECK(ace_stream_launch_host_func(stream, rt_adaptive_cb, &called) == ACE_OK);
    ACE_TEST_CHECK(ace_stream_sync(stream) == ACE_OK);
    ACE_TEST_CHECK_MSG(called == 1, "host func fallback did not execute");
    (void)tmp; (void)tmp2;

    ace_stream_destroy(stream);
    return ACE_TEST_PASS;
}

static int test_runtime_caps_contract(ace_device_t dev, void* user_data) {
    (void)user_data;
    uint64_t caps = ace_runtime_caps(dev);
    ace_device_props_t props;
    ACE_TEST_CHECK(ace_device_props(dev, &props) == ACE_OK);

    /* CPU 后端已实现主机可见地址的 value wait */
    if (props.type == ACE_DEVICE_CPU) {
        ACE_TEST_CHECK((caps & ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT) != 0);
        uint32_t val = 1;
        ace_stream_t stream = NULL;
        ACE_TEST_CHECK(ace_stream_create(dev, &stream) == ACE_OK);
        ACE_TEST_CHECK(ace_stream_wait_value32(stream, &val, 1,
                                               ACE_STREAM_WAIT_VALUE_GEQ) == ACE_OK);
        ace_stream_destroy(stream);
    }
    /* 能力位是只读自报：未置位的原生互操作必然返回 NOT_SUPPORTED */
    if ((caps & ACE_RUNTIME_CAP_IPC_HANDLE) == 0) {
        ace_buffer_t buf = NULL;
        ACE_TEST_CHECK(ace_buffer_alloc(dev, 64, &buf) == ACE_OK);
        void* handle = NULL;
        ACE_TEST_CHECK(ace_buffer_export_mem_handle(buf, &handle)
                       == ACE_ERROR_NOT_SUPPORTED);
        ace_buffer_free(buf);
    }
    ace_stream_t gstream = NULL;
    ACE_TEST_CHECK(ace_stream_create(dev, &gstream) == ACE_OK);
    if ((caps & ACE_RUNTIME_CAP_GRAPH_CAPTURE) == 0) {
        ACE_TEST_CHECK(ace_graph_begin_capture(gstream) == ACE_ERROR_NOT_SUPPORTED);
    } else {
        ACE_TEST_CHECK(ace_graph_begin_capture(gstream) == ACE_OK);
        ACE_TEST_CHECK(ace_graph_cancel_capture(gstream) == ACE_OK);
    }
    ace_stream_destroy(gstream);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"device_props_contract", test_device_props_contract, NULL},
        {"capability_macros", test_capability_macros, NULL},
        {"event_lifecycle", test_event_lifecycle, NULL},
        {"invoke_async", test_invoke_async, NULL},
        {"stream_host_func", test_stream_host_func, NULL},
        {"stream_host_func_order", test_stream_host_func_order, NULL},
        {"wrap_native_ownership", test_wrap_native_ownership, NULL},
        {"adaptive_view_async", test_adaptive_view_async, NULL},
        {"adaptive_alloc_and_hints", test_adaptive_alloc_and_hints, NULL},
        {"runtime_caps_contract", test_runtime_caps_contract, NULL},
    };
    return ace_test_run_devices("Runtime Contract Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
