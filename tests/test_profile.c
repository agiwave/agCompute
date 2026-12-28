/**
 * @file test_profile.c
 * @brief 内核剖析回调契约测试（宿主侧即时计时 / 设备侧异步计时 / 关闭零回调）
 *
 * 目标：所有后端在启用回调后都能按启动顺序收到一致的记录；
 * 不支持设备侧计时的后端须以 device_ms = -1 优雅降级，而非报错或阻塞。
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ace.h"
#include "ace_runtime.h"
#include "ace_test.h"

ACE_KERNEL(pf_scale,
    void pf_scale(T* out, int n, T v) {
        int i = GID;
        if (i < n) out[i] = v;
    }
)

typedef struct {
    ace_kernel_profile_record_t recs[64];
    int count;
    int overflow;
} pf_sink_t;

static void pf_callback(const ace_kernel_profile_record_t* rec, void* user_data) {
    pf_sink_t* s = (pf_sink_t*)user_data;
    if (s->count >= 64) { s->overflow = 1; return; }
    s->recs[s->count++] = *rec;
}

static int test_profile_host_only(ace_device_t dev, void* user_data) {
    (void)user_data;
    int n = 1024;
    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &out) == ACE_OK);

    pf_sink_t sink;
    memset(&sink, 0, sizeof(sink));
    ace_kernel_profile_set(pf_callback, ACE_PROFILE_HOST, &sink);

    void* args[3] = { out, &n, NULL };
    int sizes[3] = { 0, (int)sizeof(int), (int)sizeof(float) };
    float v = 3.5f;
    args[2] = &v;
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 256);
    ace_error_t err = ace_kernel_launch(dev, _ace_get_pf_scale(), ACE_DTYPE_FLOAT32,
                                        &cfg, args, sizes, 3);
    ace_kernel_profile_set(NULL, 0, NULL);
    ACE_TEST_CHECK(err == ACE_OK);
    ACE_TEST_CHECK_MSG(sink.count == 1 && !sink.overflow,
                       "expected 1 profile record, got %d", sink.count);
    ACE_TEST_CHECK(strcmp(sink.recs[0].kernel_name, "pf_scale") == 0);
    ACE_TEST_CHECK(sink.recs[0].status == ACE_OK);
    ACE_TEST_CHECK(sink.recs[0].dtype == ACE_DTYPE_FLOAT32);
    ACE_TEST_CHECK(sink.recs[0].grid[0] >= 1 && sink.recs[0].block[0] >= 1);
    ACE_TEST_CHECK(sink.recs[0].host_us >= 0.0);
    ACE_TEST_CHECK(sink.recs[0].device_ms < 0.0); /* 未启用设备侧计时 */

    float data[4] = {0, 0, 0, 0};
    ACE_TEST_CHECK(ace_buffer_read(out, data, sizeof(data)) == ACE_OK);
    for (int i = 0; i < 4; i++) ACE_TEST_CHECK(data[i] == 3.5f);
    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

static int test_profile_device_async(ace_device_t dev, void* user_data) {
    (void)user_data;
    ace_stream_t st = NULL;
    ace_error_t serr = ace_stream_create(dev, &st);
    if (serr == ACE_ERROR_NOT_SUPPORTED) {
        return ACE_TEST_SKIP;
    }
    ACE_TEST_CHECK(serr == ACE_OK && st != NULL);

    int n = 1024;
    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &out) == ACE_OK);

    pf_sink_t sink;
    memset(&sink, 0, sizeof(sink));
    ace_kernel_profile_set(pf_callback, ACE_PROFILE_HOST | ACE_PROFILE_DEVICE, &sink);

    void* args[3] = { out, &n, NULL };
    int sizes[3] = { 0, (int)sizeof(int), (int)sizeof(float) };
    float v = 7.25f;
    args[2] = &v;
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 256);
    for (int i = 0; i < 4; i++) {
        ace_error_t err = ace_kernel_launch_async(dev, _ace_get_pf_scale(), ACE_DTYPE_FLOAT32,
                                                  &cfg, args, sizes, 3, st);
        ACE_TEST_CHECK(err == ACE_OK);
    }
    /* 在同步流之前不应阻塞，且异步回报的记录数可能为 0..4；flush 后必须全部到齐 */
    ACE_TEST_CHECK(ace_stream_sync(st) == ACE_OK);
    ace_kernel_profile_flush();
    ace_kernel_profile_set(NULL, 0, NULL);

    ACE_TEST_CHECK_MSG(sink.count == 4 && !sink.overflow,
                       "expected 4 async profile records, got %d", sink.count);
    /* 计时事件是可选能力：用一对已执行的事件探测，避免把「后端不支持」
     * 误判为缺陷。Vulkan 的事件是 CPU 侧信号，不代表 GPU 完成点。 */
    ace_event_t probe_a = NULL, probe_b = NULL;
    int device_timed = 0;
    if (ace_event_create(dev, 0, &probe_a) == ACE_OK &&
        ace_event_create(dev, 0, &probe_b) == ACE_OK &&
        ace_event_record(st, probe_a) == ACE_OK &&
        ace_event_record(st, probe_b) == ACE_OK &&
        ace_stream_sync(st) == ACE_OK) {
        float probe_ms = -1.0f;
        device_timed = (ace_event_elapsed_time(probe_a, probe_b, &probe_ms) == ACE_OK);
    }
    if (probe_a) ace_event_destroy(probe_a);
    if (probe_b) ace_event_destroy(probe_b);

    for (int i = 0; i < sink.count; i++) {
        ACE_TEST_CHECK(strcmp(sink.recs[i].kernel_name, "pf_scale") == 0);
        ACE_TEST_CHECK(sink.recs[i].status == ACE_OK);
        ACE_TEST_CHECK(sink.recs[i].host_us >= 0.0);
        /* 序号单调递增；支持计时事件的后端 device_ms 应 >= 0 */
        if (i > 0) ACE_TEST_CHECK(sink.recs[i].seq > sink.recs[i - 1].seq);
        ace_device_props_t p;
        memset(&p, 0, sizeof(p));
        ace_device_props(dev, &p);
        if (device_timed && p.type != ACE_DEVICE_CPU) {
            ACE_TEST_CHECK_MSG(sink.recs[i].device_ms >= 0.0,
                               "backend with timing events should report device_ms, got %f",
                               sink.recs[i].device_ms);
        } else if (!device_timed) {
            ACE_TEST_CHECK_MSG(sink.recs[i].device_ms < 0.0,
                               "backend without timing events must report device_ms < 0, got %f",
                               sink.recs[i].device_ms);
        }
    }

    float data[4] = {0, 0, 0, 0};
    ACE_TEST_CHECK(ace_buffer_read(out, data, sizeof(data)) == ACE_OK);
    for (int i = 0; i < 4; i++) ACE_TEST_CHECK(data[i] == 7.25f);

    ace_buffer_free(out);
    ace_stream_destroy(st);
    return ACE_TEST_PASS;
}

static int test_profile_disable(ace_device_t dev, void* user_data) {
    (void)user_data;
    int n = 64;
    ace_buffer_t out = NULL;
    ACE_TEST_CHECK(ace_buffer_alloc(dev, (size_t)n * sizeof(float), &out) == ACE_OK);

    pf_sink_t sink;
    memset(&sink, 0, sizeof(sink));
    ace_kernel_profile_set(pf_callback, ACE_PROFILE_HOST | ACE_PROFILE_DEVICE, &sink);
    void* args[3] = { out, &n, NULL };
    int sizes[3] = { 0, (int)sizeof(int), (int)sizeof(float) };
    float v = 1.0f;
    args[2] = &v;
    ace_launch_config_t cfg = ace_launch_1d((size_t)n, 256);
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_pf_scale(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ace_kernel_profile_set(NULL, 0, NULL);
    int after_disable = sink.count;

    /* 关闭后再启动不应再派发回调 */
    ACE_TEST_CHECK(ace_kernel_launch(dev, _ace_get_pf_scale(), ACE_DTYPE_FLOAT32,
                                     &cfg, args, sizes, 3) == ACE_OK);
    ace_kernel_profile_flush();
    ACE_TEST_CHECK_MSG(sink.count == after_disable,
                       "callback fired after disable: %d -> %d", after_disable, sink.count);
    ace_buffer_free(out);
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"profile_host_only", test_profile_host_only, NULL},
        {"profile_device_async", test_profile_device_async, NULL},
        {"profile_disable", test_profile_disable, NULL},
    };
    return ace_test_run_devices("Kernel Profile Callback Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
