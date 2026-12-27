/**
 * @file engine_profile.c
 * @brief 可选内核剖析回调：宿主侧即时计时 + 设备侧事件异步计时
 *
 * 目标是为内核深度调优提供低开销、跨后端一致的原语，而不改变执行语义：
 *   - 关闭时（默认）启动热路径只有一次回调指针判空；
 *   - 开启时 host_us 即时回报；device_ms 通过事件对在流完成后异步回报，
 *     绝不为了计时而同步启动流（避免破坏异步流水与 100us 级同步开销）；
 *   - 记录按启动顺序派发；回调在解锁后调用，允许回调内调用 ACE API。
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

#define PROFILE_PENDING_CAP 256

static ace_kernel_profile_cb g_profile_cb = NULL;
static unsigned int g_profile_flags = 0;
static void* g_profile_user = NULL;
static unsigned long long g_profile_seq = 0;

typedef struct {
    ace_event_t start;
    ace_event_t end;
    ace_kernel_profile_record_t rec;
} profile_pending_t;

static profile_pending_t g_pending[PROFILE_PENDING_CAP];
static int g_pending_head = 0;
static int g_pending_tail = 0;
static int g_pending_count = 0;

#define PROFILE_LOCK()   do { engine_ensure_mutex(); ACE_MUTEX_LOCK(g_engine.mutex); } while (0)
#define PROFILE_UNLOCK() ACE_MUTEX_UNLOCK(g_engine.mutex)

void ace_kernel_profile_set(ace_kernel_profile_cb cb, unsigned int flags, void* user_data) {
    PROFILE_LOCK();
    g_profile_cb = cb;
    g_profile_flags = cb ? (flags & (ACE_PROFILE_HOST | ACE_PROFILE_DEVICE)) : 0u;
    g_profile_user = user_data;
    PROFILE_UNLOCK();
}

/* 尝试派发队首已完成的设备侧记录；wait=1 时阻塞等待队首完成。
 * 返回 1 表示派发了一条，0 表示队首尚未完成或队列为空。 */
static int profile_dispatch_one(int wait) {
    PROFILE_LOCK();
    if (g_pending_count == 0) {
        PROFILE_UNLOCK();
        return 0;
    }
    profile_pending_t* s = &g_pending[g_pending_head];
    ace_error_t q = ace_event_query(s->end);
    if (q == ACE_ERROR_NOT_READY && wait) {
        ace_event_sync(s->end);
        q = ACE_OK;
    }
    if (q != ACE_OK) {
        PROFILE_UNLOCK();
        return 0;
    }
    float ms = -1.0f;
    if (ace_event_elapsed_time(s->start, s->end, &ms) == ACE_OK && ms >= 0.0f) {
        s->rec.device_ms = (double)ms;
    }
    ace_kernel_profile_record_t rec = s->rec;
    ace_kernel_profile_cb cb = g_profile_cb;
    void* ud = g_profile_user;
    ace_event_destroy(s->start);
    ace_event_destroy(s->end);
    memset(s, 0, sizeof(*s));
    g_pending_head = (g_pending_head + 1) % PROFILE_PENDING_CAP;
    g_pending_count--;
    PROFILE_UNLOCK();

    if (cb) cb(&rec, ud);
    return 1;
}

void ace_kernel_profile_flush(void) {
    while (profile_dispatch_one(1)) { }
}

static int profile_events_supported(ace_device_t dev, ace_stream_t stream) {
    if (!dev || !stream || !dev->backend || !dev->backend->ops.events) return 0;
    const ace_event_ops_t* ev = dev->backend->ops.events;
    return ev->create && ev->destroy && ev->record && ev->query &&
           ev->sync && ev->elapsed_time;
}

void ace_profile_begin(ace_device_t dev, ace_kernel_t kernel, const char* name_override,
                       ace_dtype_t dtype, const ace_launch_config_t* cfg,
                       ace_stream_t stream, ace_profile_ctx_t* ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    if (!g_profile_cb) return; /* 默认关闭：零开销快路径 */

    ctx->active = 1;
    ctx->t0 = ace_host_now_us();
    ctx->dev = dev;
    ctx->dtype = dtype;
    ctx->stream = stream;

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

    /* 设备侧计时：仅在显式启用 ACE_PROFILE_DEVICE 且后端/流支持时记录事件对。
     * 先做非阻塞轮询回收已完成记录，避免快速连续提交时占满环形队列。 */
    if ((g_profile_flags & ACE_PROFILE_DEVICE) && profile_events_supported(dev, stream)) {
        profile_dispatch_one(0);
        PROFILE_LOCK();
        int has_room = (g_pending_count < PROFILE_PENDING_CAP);
        PROFILE_UNLOCK();
        if (has_room) {
            ace_event_t st = NULL, en = NULL;
            if (ace_event_create(dev, 0, &st) == ACE_OK &&
                ace_event_create(dev, 0, &en) == ACE_OK &&
                ace_event_record(stream, st) == ACE_OK) {
                ctx->ev_start = st;
                ctx->ev_end = en;
            } else {
                if (st) ace_event_destroy(st);
                if (en) ace_event_destroy(en);
            }
        }
    }
}

void ace_profile_end(ace_profile_ctx_t* ctx, ace_error_t status) {
    if (!ctx || !ctx->active) return;
    ctx->active = 0;

    ace_kernel_profile_record_t rec;
    memset(&rec, 0, sizeof(rec));
    memcpy(rec.kernel_name, ctx->name_buf, sizeof(rec.kernel_name));
    rec.device = ctx->dev;
    rec.dtype = ctx->dtype;
    memcpy(rec.grid, ctx->grid, sizeof(rec.grid));
    memcpy(rec.block, ctx->block, sizeof(rec.block));
    rec.host_us = ace_host_now_us() - ctx->t0;
    rec.device_ms = -1.0;
    rec.seq = ctx->seq;
    rec.status = (int)status;

    if (ctx->ev_start && ctx->ev_end) {
        if (ace_event_record(ctx->stream, ctx->ev_end) == ACE_OK) {
            PROFILE_LOCK();
            if (g_pending_count < PROFILE_PENDING_CAP) {
                g_pending[g_pending_tail].start = ctx->ev_start;
                g_pending[g_pending_tail].end = ctx->ev_end;
                g_pending[g_pending_tail].rec = rec;
                g_pending_tail = (g_pending_tail + 1) % PROFILE_PENDING_CAP;
                g_pending_count++;
                ctx->ev_start = NULL;
                ctx->ev_end = NULL;
            }
            PROFILE_UNLOCK();
            if (!ctx->ev_start) {
                profile_dispatch_one(0);
                return;
            }
        }
        /* 入队失败：释放事件并退化为仅回报 host_us */
        ace_event_destroy(ctx->ev_start);
        ace_event_destroy(ctx->ev_end);
    }

    ace_kernel_profile_cb cb = g_profile_cb;
    void* ud = g_profile_user;
    if (cb) cb(&rec, ud);
}
