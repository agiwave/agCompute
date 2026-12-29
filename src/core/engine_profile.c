/**
 * @file engine_profile.c
 * @brief 可选内核剖析回调：宿主侧即时计时
 *
 * 目标是为内核深度调优提供低开销、跨后端一致的原语，而不改变执行语义：
 *   - 关闭时（默认）启动热路径只有一次回调指针判空；
 *   - 开启时 host_us 即时回报，绝不为了计时而同步启动流；
 *   - 不提供设备侧执行耗时：事件只表达完成点、不携带设备时间戳，
 *     五端统一如此，避免出现只在部分后端成立的字段。
 */
#include "engine_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
double ace_host_now_us(void) {
    static LARGE_INTEGER freq = { { 0, 0 } };
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return freq.QuadPart ? (double)cnt.QuadPart * 1.0e6 / (double)freq.QuadPart : 0.0;
}
#else
#include <time.h>
double ace_host_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec / 1.0e3;
}
#endif

static ace_kernel_profile_cb g_profile_cb = NULL;
static unsigned int g_profile_flags = 0;
static void* g_profile_user = NULL;
static unsigned long long g_profile_seq = 0;

#define PROFILE_LOCK()   do { engine_ensure_mutex(); ACE_MUTEX_LOCK(g_engine.mutex); } while (0)
#define PROFILE_UNLOCK() ACE_MUTEX_UNLOCK(g_engine.mutex)

void ace_kernel_profile_set(ace_kernel_profile_cb cb, unsigned int flags, void* user_data) {
    PROFILE_LOCK();
    g_profile_cb = cb;
    g_profile_flags = cb ? (flags & ACE_PROFILE_HOST) : 0u;
    g_profile_user = user_data;
    PROFILE_UNLOCK();
}

void ace_profile_begin(ace_device_t dev, ace_kernel_t kernel, const char* name_override,
                       ace_dtype_t dtype, const ace_launch_config_t* cfg,
                       ace_stream_t stream, ace_profile_ctx_t* ctx) {
    (void)stream;
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    if (!g_profile_cb) return; /* 默认关闭：零开销快路径 */

    ctx->active = 1;
    ctx->t0 = ace_host_now_us();
    ctx->dev = dev;
    ctx->dtype = dtype;

    if (name_override) {
        snprintf(ctx->name_buf, sizeof(ctx->name_buf), "%s", name_override);
    } else {
        kernel_template_t* tmpl = engine_get_template(kernel);
        snprintf(ctx->name_buf, sizeof(ctx->name_buf), "%s",
                 tmpl && tmpl->name ? tmpl->name : "(unknown)");
    }
    ctx->name = ctx->name_buf;
    if (cfg) {
        memcpy(ctx->grid, cfg->grid, sizeof(ctx->grid));
        memcpy(ctx->block, cfg->block, sizeof(ctx->block));
    }

    PROFILE_LOCK();
    ctx->seq = ++g_profile_seq;
    PROFILE_UNLOCK();
}

void ace_profile_end(ace_profile_ctx_t* ctx, ace_error_t status) {
    if (!ctx || !ctx->active) return;
    ctx->active = 0;

    ace_kernel_profile_cb cb = g_profile_cb;
    if (!cb) return;

    ace_kernel_profile_record_t rec;
    memset(&rec, 0, sizeof(rec));
    memcpy(rec.kernel_name, ctx->name_buf, sizeof(rec.kernel_name));
    rec.device = ctx->dev;
    rec.dtype = ctx->dtype;
    memcpy(rec.grid, ctx->grid, sizeof(rec.grid));
    memcpy(rec.block, ctx->block, sizeof(rec.block));
    rec.host_us = ace_host_now_us() - ctx->t0;
    rec.seq = ctx->seq;
    rec.status = (int)status;

    cb(&rec, g_profile_user);
}
