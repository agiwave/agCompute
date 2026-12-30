/**
 * @file opencl_runtime_ext.c
 * @brief OpenCL backend runtime extensions (ace_runtime.h surface).
 *
 * Mapping decisions (device-agnostic, follows the CUDA/HIP ext pattern):
 *   stream handle = cl_command_queue (created with CL 2.0 queue API when
 *                   available, else 1.x clCreateCommandQueue).
 *   event  handle = cl_event. record() enqueues a marker on the stream and
 *                   attaches a callback that flips a user event to CL_COMPLETE,
 *                   so sync(user_event) blocks until prior stream work done.
 *   graph         = NOT_SUPPORTED (OpenCL has no capture API; core layer
 *                   degrades to explicit enqueues).
 *   mem_ext       = async H2D/D2H/D2D via clEnqueue*Buffer on the stream;
 *                   P2P probe via clGetDeviceInfo(CL_DEVICE_P2P_DEVICES_AMD)
 *                   when the platform exposes it, else 0; managed memory via
 *                   clSVMAlloc (flags adapted to platform: fine-grain system
 *                   allocator on ROCm, coarse-grain device memory otherwise);
 *                   prefetch forces migration with a blocking SVM self-copy.
 *   native        = module from SPIR-V (CL 2.1 clCreateProgramWithIL) or
 *                   prebuilt OpenCL binary (clCreateProgramWithBinary);
 *                   get_kernel = clCreateKernel; launch = clSetKernelArg +
 *                   clEnqueueNDRangeKernel on the given queue (non-blocking).
 *
 * Marshalling contract (same as all backends): pointer args (sizes[i] == 0)
 * arrive as backend buffer objects (ocl_buffer_t* for normal buffers,
 * ocl_svm_wrap_t* for managed memory). We dispatch on the wrapper tag.
 *
 * Registration: ocl_register_ext_ops() is called from ace_backend_init_extra()
 * which the core engine invokes right after loading the backend .so.
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * Shared with opencl_kernel.c
 * ============================================================================ */

/* Provided by opencl_kernel.c: compile (or fetch from cache) the kernel and
 * set all arguments. args[] entries with sizes[i] == 0 are ocl_buffer_t*. */
ace_error_t ocl_prepare_kernel(ocl_device_t* d, ace_kernel_def_t* kernel_def,
                               void** args, size_t* sizes, int n,
                               cl_kernel* kernel_out);

/* ============================================================================
 * SVM wrapper (ocl_svm_wrap_t, defined in opencl_backend.h):
 * managed-memory allocations are NOT cl_mem objects. Managed allocations
 * are created only through ocl_alloc_managed below, so the core layer only
 * ever sees an ocl_svm_wrap_t where a managed buffer is expected.
 * ocl_mem_free (opencl_memory.c) detects the wrapper by its is_svm sentinel.
 * Kernel-arg paths treat sizes[i] == 0 as ocl_buffer_t*; if an SVM wrapper
 * ever reached a kernel arg, clSetKernelArg would fail loudly (CL_INVALID_VALUE)
 * rather than corrupt memory.
 * ============================================================================ */

/* ============================================================================
 * Stream ops  (stream handle == cl_command_queue)
 * ============================================================================ */

static ace_error_t ocl_stream_create(void* dev, void** stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !stream) return ACE_ERROR_DEVICE;

    cl_int err = CL_SUCCESS;
    cl_command_queue q = NULL;
#ifdef CL_VERSION_2_0
    cl_queue_properties props[] = { CL_QUEUE_PROPERTIES, 0, 0 };
    q = clCreateCommandQueueWithProperties(d->context, d->device, props, &err);
#endif
    if (!q || err != CL_SUCCESS) {
        /* 回退到 OpenCL 1.2 API 以兼容仅支持 1.2 的驱动 */
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        q = clCreateCommandQueue(d->context, d->device, 0, &err);
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    }
    if (err != CL_SUCCESS || !q) {
        if (q) clReleaseCommandQueue(q);
        printf("[OpenCL] clCreateCommandQueue failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    *stream = (void*)q;
    return ACE_OK;
}

/* 定义于下方 host function 派发区：按入队顺序串行执行本队列 marker
 * 已完成的全部 host func；销毁流时回收队列状态表项 */
static void ocl_hostfn_deliver_queue(void* queue);
static void ocl_hostfn_drain_queue(void* queue);
static void ocl_hostfn_qstate_release(void* queue);

static void ocl_stream_destroy(void* stream) {
    if (stream) {
        /* 契约保证 host func 至多一次且必被执行：销毁前尽力等待并排空，
         * 未 sync 的用户也不丢回调（clReleaseCommandQueue 本身会 flush） */
        clFinish((cl_command_queue)stream);
        ocl_hostfn_drain_queue(stream);
        clReleaseCommandQueue((cl_command_queue)stream);
        ocl_hostfn_qstate_release(stream);
    }
}

static ace_error_t ocl_stream_sync(void* stream) {
    cl_int err = clFinish((cl_command_queue)stream);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clFinish(stream) failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    /* 对齐 CUDA 强保证：sync 返回时流上 host func 已全部执行（含由 ICD
     * 线程正在执行的 in_flight 回调，必须等其完成，不能仅做一次触发） */
    ocl_hostfn_drain_queue(stream);
    return ACE_OK;
}

/* 事件句柄：内部持排队 cl_event 与设备指针（用于 profiling 记录缓冲） */
typedef struct ocl_event_s {
    ocl_device_t* dev;
    cl_event marker;
} ocl_event_t;

static ace_error_t ocl_stream_wait_event(void* stream, void* event, unsigned int flags) {
    (void)flags;
    cl_command_queue q = (cl_command_queue)stream;
    ocl_event_t* e = (ocl_event_t*)event;
    if (!q || !e) return ACE_ERROR_INVALID;
    if (!e->marker) return ACE_OK;
    cl_int err = clEnqueueBarrierWithWaitList(q, 1, &e->marker, NULL);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clEnqueueBarrierWithWaitList failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

/* 有界自旋的单次让出：POSIX 用 2µs nanosleep，Windows 用 SwitchToThread
 * （MinGW 无 nanosleep；Sleep(0) 可能让出完整时间片，开销更高）。 */
static void ocl_query_spin_pause(void) {
#ifdef _WIN32
    SwitchToThread();
#else
    struct timespec ts = { 0, 2000 }; /* 2µs */
    nanosleep(&ts, NULL);
#endif
}

/* 非阻塞查询流是否完成：入队一个空 marker 并有界轮询其状态。
 * 语义对齐其余后端（Vulkan 空闲流立即 OK / CUDA cudaStreamQuery）：
 * 空闲或已完成的流必须返回 ACE_OK，仅当仍有未完成工作时返回
 * ACE_ERROR_NOT_READY。
 * 探针 marker 入队后状态为 QUEUED，部分 ICD（如 NVIDIA）在入队
 * 瞬间查询不会立即执行到该 marker；单次取值会把空闲流误报为
 * NOT_READY。此处以有界自旋吸收 ICD 差异：轮询窗口内完成即 OK，
 * 窗口耗尽仍未完成判为忙（NOT_READY），不阻塞调用方。
 * 契约要求 query 为非阻塞轻量操作，轮询预算保持毫秒级以下。 */
static ace_error_t ocl_stream_query(void* stream) {
    cl_command_queue q = (cl_command_queue)stream;
    if (!q) return ACE_ERROR_INVALID;
    cl_event m = NULL;
    cl_int err = clEnqueueMarkerWithWaitList(q, 0, NULL, &m);
    if (err != CL_SUCCESS || !m) return ACE_ERROR_LAUNCH;
    /* 部分 ICD（如 NVIDIA）不会自动派发用户态队列中的命令，
     * 未 flush 时 marker 会一直停留在 CL_QUEUED；clFlush 为非阻塞操作。 */
    err = clFlush(q);
    if (err != CL_SUCCESS) {
        clReleaseEvent(m);
        return ACE_ERROR_LAUNCH;
    }
    cl_int status = 0;
    err = clGetEventInfo(m, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, NULL);
    if (err != CL_SUCCESS) {
        clReleaseEvent(m);
        return ACE_ERROR_LAUNCH;
    }
    /* 有界自旋：约 2000 次 × ~2µs/次 ≈ 数毫秒上限，空闲流首次或前
     * 几次取值即命中 CL_COMPLETE，几乎零开销 */
    for (int spin = 0;
         status != CL_COMPLETE && spin < 2000 &&
         (status == CL_QUEUED || status == CL_SUBMITTED || status == CL_RUNNING);
         spin++) {
        ocl_query_spin_pause();
        err = clGetEventInfo(m, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, NULL);
        if (err != CL_SUCCESS) break;
    }
    clReleaseEvent(m);
    if (status == CL_COMPLETE) return ACE_OK;
    if (status == CL_QUEUED || status == CL_SUBMITTED || status == CL_RUNNING)
        return ACE_ERROR_NOT_READY;
    return ACE_ERROR_LAUNCH;
}

static ace_error_t ocl_stream_is_capturing(void* stream, int* capturing) {
    (void)stream;
    if (!capturing) return ACE_ERROR_INVALID;
    *capturing = 0;
    return ACE_OK;
}

/* ============================================================================
 * Host function 派发（marker + clSetEventCallback 仿真 cuLaunchHostFunc）
 *
 * OpenCL 没有 cudaLaunchHostFunc 等价物。用 marker 事件回调仿真时，NVIDIA
 * ICD 实测（RTX A3000，200 次采样）存在两处设备行为差异：
 *   1) 注册竞态：marker 在 clSetEventCallback 之前完成时，ICD 不再触发
 *      回调（无状态跳变）——flush-before-register 变体 miss 率 25%；
 *   2) 派发延迟：回调在 ICD 内部线程触发，到达可晚于调用方等待窗口
 *      ——紧循环 spin 窗口 miss 率 12.5%（单次交付延迟约 1ms）。
 * 修复（对齐 CUDA cuLaunchHostFunc 契约）：
 *   - 触发式串行派发：ICD 回调 / sync / destroy / 入队补偿都只触发
 *     deliver_queue——按入队顺序领取本队列"marker 确已完成"的队首节点，
 *     且同一队列同一时刻至多一个 host func 在执行（in_flight）。这保证
 *     流序串行（CUDA 语义），且任何触发上下文都不会提前执行 marker 未完成
 *     的节点（ICD 上下文里较旧节点的 marker 可能仍在飞）。
 *   - sync/destroy 在 clFinish 后排空：sync 返回即 host func 已执行
 *     （不依赖 ICD 线程时序，确定性）。
 *   - 槽位池 + 代际计数 + marker 事件常驻：ICD 回调无法注销，固定槽位
 *     永不释放（无泄漏、无 UAF）；代际失配的过期回调自动失效；marker
 *     事件保留到派发完成（资格判定依据），派发后才释放。
 *   - 注册竞态封堵：入队后立即触发一次派发，marker 已完成则当场执行。
 * 已知取舍：
 *   - ICD 回调与 sync 排空微秒级竞态时若 ICD 抢先，fn 在 ICD 线程执行、
 *     sync 可能先于 fn 完成返回——但 ICD 能抢先说明其线程已活跃，交付
 *     延迟恰为最快档（探针 A：1ms），调用方短暂等待即可覆盖；
 *   - 用户回调在派发期间重入 enqueue 的 host func 留待其自身 marker
 *     完成后的 ICD 回调或下一次 sync 触发（不提前执行）。
 * ============================================================================ */

#define OCL_HOSTFN_SLOTS 256
#define OCL_HOSTFN_IDX_BITS 24 /* 回调 data 低 24 位存槽位号，高位存代际 */
#define OCL_HOSTFN_QUEUES 64   /* 并发携带 host func 的队列上限（索引常驻不回收） */

typedef struct ocl_hostfn_slot_s {
    struct ocl_hostfn_slot_s* next_pending; /* 待派发链（FIFO，全局锁内） */
    void* queue;                            /* 所属 cl_command_queue */
    void (*fn)(void*);
    void* user_data;
    cl_event marker;                        /* 派发资格凭据，派发后释放 */
    unsigned generation;                    /* 每次复用 +1；过期回调按代际失效 */
    int invoked;                            /* 至多一次执行（全局锁内读写） */
    int armed;                              /* marker 已创建并登记回调，允许参与资格判定 */
    int in_use;
} ocl_hostfn_slot_t;

typedef struct {
    void* queue;    /* cl_command_queue 指针；NULL = 空位 */
    int in_flight;  /* 本队列是否有 host func 正在执行（流序串行化） */
    unsigned long in_flight_tid; /* 正在执行回调的线程 ID（防回调内重入 sync 死锁） */
} ocl_hostfn_qstate_t;

static unsigned long ocl_hostfn_tid(void) {
#ifdef _WIN32
    return (unsigned long)GetCurrentThreadId();
#else
    return (unsigned long)(uintptr_t)pthread_self();
#endif
}

static ocl_hostfn_slot_t g_hostfn_slots[OCL_HOSTFN_SLOTS];
static ocl_hostfn_slot_t* g_hostfn_pending; /* FIFO 头（入队序），全局锁内 */
static ocl_hostfn_qstate_t g_hostfn_qstates[OCL_HOSTFN_QUEUES];

#if defined(_WIN32)
static CRITICAL_SECTION g_hostfn_lock;
static INIT_ONCE g_hostfn_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK ocl_hostfn_init_cb(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_hostfn_lock);
    return TRUE;
}
/* 用 InitOnce 保证并发首用时初始化完整完成（CAS+标志位会在
 * InitializeCriticalSection 尚未返回时放行其它线程，破坏互斥） */
#define OCL_HOSTFN_LOCK()                                                     \
    do {                                                                       \
        InitOnceExecuteOnce(&g_hostfn_once, ocl_hostfn_init_cb, NULL, NULL);   \
        EnterCriticalSection(&g_hostfn_lock);                                  \
    } while (0)
#define OCL_HOSTFN_UNLOCK() LeaveCriticalSection(&g_hostfn_lock)
#else
static pthread_mutex_t g_hostfn_lock = PTHREAD_MUTEX_INITIALIZER;
#define OCL_HOSTFN_LOCK()   pthread_mutex_lock(&g_hostfn_lock)
#define OCL_HOSTFN_UNLOCK() pthread_mutex_unlock(&g_hostfn_lock)
#endif

/* 全局锁内：只查找队列状态条目，不创建（-1 = 无） */
static int ocl_hostfn_qstate_find_locked(void* queue) {
    for (int i = 0; i < OCL_HOSTFN_QUEUES; i++) {
        if (g_hostfn_qstates[i].queue == queue) return i;
    }
    return -1;
}

/* 全局锁内：查找/创建队列状态条目，返回索引（-1 = 表满） */
static int ocl_hostfn_qstate_index_locked(void* queue) {
    int i = ocl_hostfn_qstate_find_locked(queue);
    if (i >= 0) return i;
    for (i = 0; i < OCL_HOSTFN_QUEUES; i++) {
        if (!g_hostfn_qstates[i].queue) {
            g_hostfn_qstates[i].queue = queue;
            g_hostfn_qstates[i].in_flight = 0;
            g_hostfn_qstates[i].in_flight_tid = 0;
            return i;
        }
    }
    return -1;
}

/* 队列销毁后回收状态表项：避免长期运行中反复创建流耗尽固定表。
 * 仅当本队列无 in_flight 回调且 pending 链无残留节点时回收。 */
static void ocl_hostfn_qstate_release(void* queue) {
    OCL_HOSTFN_LOCK();
    for (int i = 0; i < OCL_HOSTFN_QUEUES; i++) {
        if (g_hostfn_qstates[i].queue != queue || g_hostfn_qstates[i].in_flight) continue;
        int pending = 0;
        for (ocl_hostfn_slot_t* p = g_hostfn_pending; p; p = p->next_pending) {
            if (p->queue == queue) { pending = 1; break; }
        }
        if (!pending) {
            g_hostfn_qstates[i].queue = NULL;
            g_hostfn_qstates[i].in_flight_tid = 0;
        }
    }
    OCL_HOSTFN_UNLOCK();
}

/* 全局锁内：从待派发链摘除槽位 */
static void ocl_hostfn_unlink_locked(ocl_hostfn_slot_t* s) {
    ocl_hostfn_slot_t** pp = &g_hostfn_pending;
    while (*pp) {
        if (*pp == s) { *pp = s->next_pending; return; }
        pp = &(*pp)->next_pending;
    }
}

/* 全局锁内：领取一次派发（标记 invoked、摘链、释放槽位），fn/ud/marker
 * 经出参带回给调用方在锁外执行并释放事件（用户回调可重入 API，
 * 不得持锁调用） */
static void ocl_hostfn_claim_locked(ocl_hostfn_slot_t* s,
                                    void (**fn)(void*), void** ud,
                                    cl_event* marker_out) {
    s->invoked = 1;
    ocl_hostfn_unlink_locked(s);
    s->armed = 0;
    s->in_use = 0; /* 代际保留：过期 ICD 回调按 in_use==0 或代际失配失效 */
    *fn = s->fn;
    *ud = s->user_data;
    *marker_out = s->marker;
    s->marker = NULL;
}

/* 触发式派发：领取并执行本队列队首（入队序最前）且 marker 确已完成的
 * host func；队列 in_flight 期间不领取（流序串行，对齐 CUDA）。
 * 触发来源：ICD 回调（异步交付路径）、sync/destroy（clFinish 后确定性
 * 排空）、入队补偿（封堵注册竞态）。
 * 关键约束：
 *  - 任何 OpenCL API 调用都不得在全局锁内执行：部分 ICD 会在 API 调用线程
 *    同步触发事件回调，Windows CRITICAL_SECTION 可重入会导致嵌套 deliver
 *    摘走同一槽位，使外层持过期指针重复执行 host func；
 *  - 领取前重新校验槽位状态（invoked/in_use/armed/marker），保证至多一次。 */
static void ocl_hostfn_deliver_queue(void* queue) {
    for (;;) {
        ocl_hostfn_slot_t* s = NULL;
        void (*fn)(void*) = NULL;
        void* ud = NULL;
        cl_event marker = NULL;
        int qi = -1;

        OCL_HOSTFN_LOCK();
        qi = ocl_hostfn_qstate_index_locked(queue);
        if (qi >= 0 && !g_hostfn_qstates[qi].in_flight) {
            for (ocl_hostfn_slot_t* p = g_hostfn_pending; p; p = p->next_pending) {
                if (p->queue != queue) continue;
                /* 仅 ARMED 节点可判定资格；RESERVED（marker 尚未创建）视为未完成 */
                if (p->in_use && !p->invoked && p->armed && p->marker) {
                    s = p;
                    marker = p->marker;
                    clRetainEvent(marker); /* 锁外查询期间保活 */
                }
                /* 队首未完成即停：同队列后续节点入队更晚，
                 * FIFO 执行序下必然更未完成 */
                break;
            }
        }
        OCL_HOSTFN_UNLOCK();
        if (!s) break;

        cl_int st = CL_COMPLETE;
        clGetEventInfo(marker, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(st), &st, NULL);
        clReleaseEvent(marker);
        if (st != CL_COMPLETE) break;

        OCL_HOSTFN_LOCK();
        if (qi >= 0 && !g_hostfn_qstates[qi].in_flight &&
            s->in_use && !s->invoked && s->armed && s->marker == marker &&
            ocl_hostfn_qstate_find_locked(queue) == qi) {
            ocl_hostfn_claim_locked(s, &fn, &ud, &marker);
            g_hostfn_qstates[qi].in_flight = 1;
            g_hostfn_qstates[qi].in_flight_tid = ocl_hostfn_tid();
        }
        OCL_HOSTFN_UNLOCK();
        if (!fn) continue; /* 已被其它触发路径领取，重新从头扫描 */
        if (marker) clReleaseEvent(marker); /* 资格凭据用毕释放 */
        fn(ud); /* 锁外调用；同队列同一时刻至多一个 host func */
        OCL_HOSTFN_LOCK();
        if (qi >= 0) {
            g_hostfn_qstates[qi].in_flight = 0;
            g_hostfn_qstates[qi].in_flight_tid = 0;
        }
        OCL_HOSTFN_UNLOCK();
    }
}

/* 同步排空：clFinish 之后等待本队列 host func 全部执行完毕。
 * 与 CUDA cuStreamSynchronize 对齐——触发式派发可能由 ICD 工作线程执行，
 * 单次 deliver_queue 会在 in_flight==1 时直接返回，必须自旋等待其完成。 */
static void ocl_hostfn_drain_queue(void* queue) {
    for (;;) {
        ocl_hostfn_deliver_queue(queue);
        OCL_HOSTFN_LOCK();
        int qi = ocl_hostfn_qstate_find_locked(queue);
        int inflight = (qi >= 0) ? g_hostfn_qstates[qi].in_flight : 0;
        int self = inflight && g_hostfn_qstates[qi].in_flight_tid == ocl_hostfn_tid();
        int pending = 0;
        for (ocl_hostfn_slot_t* p = g_hostfn_pending; p; p = p->next_pending) {
            if (p->queue == queue && p->in_use && p->armed) { pending = 1; break; }
        }
        OCL_HOSTFN_UNLOCK();
        /* 回调内重入 sync：不能等待自身持有的 in_flight，避免死锁 */
        if (self || (!inflight && !pending)) break;
        ocl_query_spin_pause();
    }
}

static void CL_CALLBACK ocl_host_cb(cl_event ev, cl_int status, void* data) {
    (void)ev;
    if (status != CL_COMPLETE || !data) return;
    uintptr_t v = (uintptr_t)data;
    unsigned idx = (unsigned)(v & ((1u << OCL_HOSTFN_IDX_BITS) - 1));
    unsigned gen = (unsigned)(v >> OCL_HOSTFN_IDX_BITS);
    if (idx >= OCL_HOSTFN_SLOTS) return;
    /* 回调仅作触发器：定位所属队列后走统一的串行派发。代际失配（槽位
     * 已复用）或已派发时跳过——对应工作已由派发方完成或另有触发。 */
    ocl_hostfn_slot_t* s = &g_hostfn_slots[idx];
    void* queue = NULL;
    OCL_HOSTFN_LOCK();
    if (s->in_use && s->armed && s->generation == gen && !s->invoked) queue = s->queue;
    OCL_HOSTFN_UNLOCK();
    if (queue) ocl_hostfn_deliver_queue(queue);
}

static ace_error_t ocl_stream_launch_host_func(void* stream, void (*fn)(void*), void* user_data) {
    cl_command_queue q = (cl_command_queue)stream;
    if (!q || !fn) return ACE_ERROR_INVALID;

    OCL_HOSTFN_LOCK();
    int idx = -1;
    for (int i = 0; i < OCL_HOSTFN_SLOTS; i++) {
        if (!g_hostfn_slots[i].in_use) { idx = i; break; }
    }
    if (idx < 0) { OCL_HOSTFN_UNLOCK(); return ACE_ERROR_MEM; }
    ocl_hostfn_slot_t* s = &g_hostfn_slots[idx];
    unsigned gen = ++s->generation; /* 新一代际：同槽位的过期 ICD 回调自动失效 */
    s->fn = fn;
    s->user_data = user_data;
    s->queue = (void*)q;
    s->marker = NULL;
    s->armed = 0; /* RESERVED：marker 就绪前不参与派发，杜绝 NULL marker 被当成已完成 */
    s->invoked = 0;
    s->in_use = 1;
    s->next_pending = NULL;
    if (!g_hostfn_pending) {
        g_hostfn_pending = s;
    } else {
        ocl_hostfn_slot_t* t = g_hostfn_pending;
        while (t->next_pending) t = t->next_pending;
        t->next_pending = s; /* FIFO 尾插：派发按入队顺序执行 */
    }
    OCL_HOSTFN_UNLOCK();

    /* marker 写入局部变量而非槽位，避免在锁外写 s->marker 与派发线程竞争 */
    cl_event m = NULL;
    cl_int err = clEnqueueMarkerWithWaitList(q, 0, NULL, &m);
    if (err != CL_SUCCESS || !m) goto fail;
    {
        uintptr_t packed = (uintptr_t)idx | ((uintptr_t)gen << OCL_HOSTFN_IDX_BITS);
        err = clSetEventCallback(m, CL_COMPLETE, ocl_host_cb, (void*)packed);
    }
    if (err != CL_SUCCESS) {
        clReleaseEvent(m);
        goto fail;
    }

    OCL_HOSTFN_LOCK();
    if (s->in_use && !s->invoked && !s->armed) {
        s->marker = m;
        s->armed = 1;
        OCL_HOSTFN_UNLOCK();
    } else {
        OCL_HOSTFN_UNLOCK();
        clReleaseEvent(m);
        goto fail;
    }

    /* 提交命令促使 ICD 派发（非阻塞）；随后立即触发一次派发封堵注册竞态：
     * 若 marker 在回调注册前已完成，NVIDIA 系 ICD 不会触发回调（实测
     * miss 25%），此处按资格判定当场补跑 */
    clFlush(q);
    ocl_hostfn_deliver_queue((void*)q);
    return ACE_OK;

fail:
    OCL_HOSTFN_LOCK();
    cl_event leftover = s->marker; /* 锁内取出，锁外释放 */
    s->marker = NULL;
    s->armed = 0;
    ocl_hostfn_unlink_locked(s);
    s->in_use = 0;
    OCL_HOSTFN_UNLOCK();
    if (leftover) clReleaseEvent(leftover);
    return ACE_ERROR_LAUNCH;
}

static const ace_stream_ops_t g_ocl_stream_ops = {
    .create  = ocl_stream_create,
    .destroy = ocl_stream_destroy,
    .sync    = ocl_stream_sync,
    .wait_event = ocl_stream_wait_event,
    .query   = ocl_stream_query,
    .is_capturing = ocl_stream_is_capturing,
    .launch_host_func = ocl_stream_launch_host_func,
};

/* ============================================================================
 * Event ops  (event handle == ocl_event_t*, 内部持 cl_event 排队命令)
 *
 * record(stream, event):
 *   在流上入队一个 16 字节内部缓冲拷贝（带 profiling 时间戳），其 cl_event
 *   按队列顺序在所有先前工作之后完成。
 * sync(event): clWaitForEvents。
 * query(event): 查询排队命令执行状态（CL_COMPLETE -> OK, 否则 NOT_READY）。
 * ============================================================================ */

static ace_error_t ocl_event_create(void* dev, int flags, void** event) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !event) return ACE_ERROR_DEVICE;
    ocl_event_t* e = (ocl_event_t*)calloc(1, sizeof(*e));
    if (!e) return ACE_ERROR_MEM;
    (void)flags;
    e->dev = d;
    *event = e;
    return ACE_OK;
}

static void ocl_event_destroy(void* event) {
    ocl_event_t* e = (ocl_event_t*)event;
    if (!e) return;
    if (e->marker) clReleaseEvent(e->marker);
    free(e);
}

static ace_error_t ocl_event_record(void* stream, void* event) {
    cl_command_queue q = (cl_command_queue)stream;
    ocl_event_t* e = (ocl_event_t*)event;
    if (!q || !e) return ACE_ERROR_DEVICE;

    cl_event marker = NULL;
    cl_int err = clEnqueueMarkerWithWaitList(q, 0, NULL, &marker);
    if (err != CL_SUCCESS || !marker) {
        printf("[OpenCL] event record enqueue failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    if (e->marker) clReleaseEvent(e->marker);
    e->marker = marker;
    return ACE_OK;
}

static ace_error_t ocl_event_sync(void* event) {
    ocl_event_t* e = (ocl_event_t*)event;
    if (!e) return ACE_ERROR_INVALID;
    if (!e->marker) return ACE_OK;
    cl_int err = clWaitForEvents(1, &e->marker);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clWaitForEvents failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t ocl_event_query(void* event) {
    ocl_event_t* e = (ocl_event_t*)event;
    if (!e) return ACE_ERROR_INVALID;
    if (!e->marker) return ACE_ERROR_NOT_READY;
    cl_int status = 0;
    cl_int err = clGetEventInfo(e->marker, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                sizeof(status), &status, NULL);
    if (err != CL_SUCCESS) return ACE_ERROR_LAUNCH;
    if (status == CL_COMPLETE) return ACE_OK;
    if (status == CL_QUEUED || status == CL_SUBMITTED || status == CL_RUNNING)
        return ACE_ERROR_NOT_READY;
    return ACE_ERROR_LAUNCH;
}

static const ace_event_ops_t g_ocl_event_ops = {
    .create  = ocl_event_create,
    .destroy = ocl_event_destroy,
    .record  = ocl_event_record,
    .sync    = ocl_event_sync,
    .query   = ocl_event_query,
};

/* ============================================================================
 * Memory extension ops
 * ============================================================================ */

static ace_error_t ocl_write_async(void* dev, void* dst, const void* src,
                                   size_t size, void* stream) {
    (void)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)dst;
    cl_command_queue q = (cl_command_queue)stream;
    if (!buf || !buf->mem || !q) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueWriteBuffer(q, buf->mem, CL_FALSE, 0, size, src,
                                      0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t ocl_read_async(void* dev, void* dst, const void* src,
                                  size_t size, void* stream) {
    (void)dev;
    ocl_buffer_t* buf = (ocl_buffer_t*)src;
    cl_command_queue q = (cl_command_queue)stream;
    if (!buf || !buf->mem || !q) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueReadBuffer(q, buf->mem, CL_FALSE, 0, size, dst,
                                     0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t ocl_copy_async(void* dev, void* dst, const void* src,
                                  size_t dst_offset, size_t src_offset,
                                  size_t size, void* stream) {
    (void)dev;
    ocl_buffer_t* dbuf = (ocl_buffer_t*)dst;
    ocl_buffer_t* sbuf = (ocl_buffer_t*)src;
    cl_command_queue q = (cl_command_queue)stream;
    if (!dbuf || !dbuf->mem || !sbuf || !sbuf->mem || !q) return ACE_ERROR_DEVICE;
    cl_int err = clEnqueueCopyBuffer(q, sbuf->mem, dbuf->mem,
                                     src_offset, dst_offset, size,
                                     0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

/* P2P probe: query CL_DEVICE_P2P_DEVICES_AMD (ROCm) for a bitmask of P2P
 * capable peer devices. We map the peer ocl_device_t to its cl_device_id and
 * check whether that device appears in the P2P list. Returns *supported = 1
 * when both devices share a context and the peer bit is set. */
static ace_error_t ocl_can_access_peer(void* dev, void* peer, int* supported) {
    if (!supported) return ACE_ERROR_INVALID;
    *supported = 0;
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_device_t* p = (ocl_device_t*)peer;
    if (!d || !p) return ACE_ERROR_DEVICE;

#ifdef CL_DEVICE_P2P_DEVICES_AMD
    size_t num_p2p = 0;
    clGetDeviceInfo(p->device, CL_DEVICE_NUM_P2P_DEVICES_AMD, 0, NULL, &num_p2p);
    if (num_p2p == 0) return ACE_OK;

    cl_device_id* p2p_list = (cl_device_id*)malloc(num_p2p * sizeof(cl_device_id));
    if (!p2p_list) return ACE_ERROR_MEM;
    clGetDeviceInfo(p->device, CL_DEVICE_P2P_DEVICES_AMD,
                    num_p2p * sizeof(cl_device_id), p2p_list, NULL);

    /* Both devices must live in the same context for P2P to be usable. */
    size_t nctx = 0;
    clGetContextInfo(d->context, CL_CONTEXT_NUM_DEVICES, 0, NULL, &nctx);
    if (nctx == 0) { free(p2p_list); return ACE_OK; }

    cl_device_id* ctx_devices = (cl_device_id*)malloc(nctx * sizeof(cl_device_id));
    if (!ctx_devices) { free(p2p_list); return ACE_ERROR_MEM; }
    clGetContextInfo(d->context, CL_CONTEXT_DEVICES,
                     nctx * sizeof(cl_device_id), ctx_devices, NULL);

    int self_in_ctx = 0, peer_in_ctx = 0;
    for (size_t i = 0; i < nctx; i++) {
        if (ctx_devices[i] == d->device) self_in_ctx = 1;
        if (ctx_devices[i] == p->device) peer_in_ctx = 1;
    }
    if (self_in_ctx && peer_in_ctx) {
        for (size_t i = 0; i < num_p2p; i++) {
            if (p2p_list[i] == p->device) { *supported = 1; break; }
        }
    }
    free(p2p_list);
    free(ctx_devices);
#else
    (void)0;
#endif
    return ACE_OK;
}

static ace_error_t ocl_enable_peer(void* dev, void* peer) {
    (void)dev; (void)peer;
    /* OpenCL negotiates P2P at context creation; no explicit enable step. */
    return ACE_OK;
}

/* Cross-process IPC is not portable in OpenCL; report NOT_SUPPORTED so the
 * core layer falls back to host staging. */
static ace_error_t ocl_export_mem_handle(void* dev, void* buf_ptr, void** handle) {
    (void)dev; (void)buf_ptr; (void)handle;
    return ACE_ERROR_NOT_SUPPORTED;
}

static ace_error_t ocl_import_mem_handle(void* dev, const void* handle,
                                         void** ptr, size_t* size) {
    (void)dev; (void)handle; (void)ptr; (void)size;
    return ACE_ERROR_NOT_SUPPORTED;
}

static ace_error_t ocl_release_mapped_ptr(void* dev, void* ptr) {
    (void)dev; (void)ptr;
    return ACE_ERROR_NOT_SUPPORTED;
}

/* Managed memory: prefer fine-grain system SVM when the platform supports
 * it (CPU + GPU coherent); otherwise fall back to coarse-grain device SVM.
 * The wrapper lets ocl_mem_free / native launch recognize SVM objects. */
static ace_error_t ocl_alloc_managed(void* dev, size_t size, void** ptr) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !ptr) return ACE_ERROR_DEVICE;

    void* svm = NULL;

    /* Try fine-grain system allocator first (ROCm supports it on integrated
     * and, with xGMI, on discrete setups). */
    svm = clSVMAlloc(d->context,
                     CL_MEM_READ_WRITE | CL_MEM_SVM_FINE_GRAIN_BUFFER |
                     CL_MEM_SVM_ATOMICS,
                     size, 0);
    if (!svm) {
        /* Coarse-grain device memory fallback. */
        svm = clSVMAlloc(d->context, CL_MEM_READ_WRITE, size, 0);
    }
    if (!svm) {
        printf("[OpenCL] clSVMAlloc failed (%llu bytes)\n", (unsigned long long)size);
        return ACE_ERROR_MEM;
    }

    ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)calloc(1, sizeof(*w));
    if (!w) { clSVMFree(d->context, svm); return ACE_ERROR_MEM; }
    w->svm_ptr = svm;
    w->size = size;
    w->context = d->context;
    w->is_svm = 1;
    *ptr = (void*)w;
    return ACE_OK;
}

/* Prefetch: force page migration by enqueuing a blocking self-copy through
 * the target device's queue. For coarse-grain SVM this moves the allocation
 * to the target; for fine-grain system SVM it is a coherence point. */
static ace_error_t ocl_prefetch(void* dev, void* buf_ptr, void* target) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)buf_ptr;
    ocl_device_t* t = (ocl_device_t*)target;
    (void)d;
    if (!w || !w->is_svm || !t || !t->queue) return ACE_ERROR_DEVICE;

    cl_int err = clEnqueueSVMMemcpy(t->queue, CL_TRUE, w->svm_ptr,
                                    w->svm_ptr, w->size, 0, NULL, NULL);
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_IO;
}

static ace_error_t ocl_device_native_handle(void* dev, void** native) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !native) return ACE_ERROR_DEVICE;
    *native = (void*)d->device;
    return ACE_OK;
}

static ace_error_t ocl_buffer_native_ptr(void* buf_ptr, void** native) {
    if (!native) return ACE_ERROR_INVALID;
    ocl_svm_wrap_t* w = (ocl_svm_wrap_t*)buf_ptr;
    if (w && w->is_svm) { *native = w->svm_ptr; return ACE_OK; }
    ocl_buffer_t* buf = (ocl_buffer_t*)buf_ptr;
    if (buf && buf->mem) { *native = (void*)buf->mem; return ACE_OK; }
    return ACE_ERROR_NOT_SUPPORTED;
}

static ace_error_t ocl_wrap_native(void* dev, void* native_ptr, size_t size, void** buf_out) {
    (void)dev;
    if (!native_ptr || !buf_out) return ACE_ERROR_INVALID;
    ocl_buffer_t* buf = (ocl_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    buf->mem = (cl_mem)native_ptr;
    buf->size = size;
    *buf_out = buf;
    return ACE_OK;
}

static const ace_mem_ext_ops_t g_ocl_mem_ext_ops = {
    .write_async          = ocl_write_async,
    .read_async           = ocl_read_async,
    .copy_async           = ocl_copy_async,
    .can_access_peer      = ocl_can_access_peer,
    .enable_peer          = ocl_enable_peer,
    .export_mem_handle    = ocl_export_mem_handle,
    .import_mem_handle    = ocl_import_mem_handle,
    .release_mapped_ptr   = ocl_release_mapped_ptr,
    .alloc_managed        = ocl_alloc_managed,
    .prefetch             = ocl_prefetch,
    .device_native_handle = ocl_device_native_handle,
    .buffer_native_ptr    = ocl_buffer_native_ptr,
    .wrap_native          = ocl_wrap_native,
};

/* ============================================================================
 * Native module ops
 *
 * Module handle == cl_program. Load paths:
 *   fmt "spirv"   -> clCreateProgramWithIL (CL 2.1+)
 *   fmt "binary"  -> clCreateProgramWithBinary (prebuilt device binary)
 * Kernel launch mirrors the JIT path: pointer args are ocl_buffer_t*.
 * ============================================================================ */

typedef struct {
    cl_program program;
    ocl_device_t* dev;
} ocl_native_module_t;

static ace_error_t ocl_native_module_load(void* dev, const void* image,
                                          size_t image_size, const char* fmt,
                                          void** module_out) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !image || !module_out) return ACE_ERROR_DEVICE;

    cl_int err;
    cl_program prog = NULL;

    if (fmt && strcmp(fmt, "spirv") == 0) {
#ifdef CL_VERSION_2_1
        prog = clCreateProgramWithIL(d->context, image, image_size, &err);
#else
        (void)image; (void)image_size;
        return ACE_ERROR_NOT_SUPPORTED;
#endif
    } else if (fmt && strcmp(fmt, "binary") == 0) {
        cl_device_id devs[1] = { d->device };
        size_t lengths[1] = { image_size };
        const unsigned char* bins[1] = { (const unsigned char*)image };
        cl_int bin_status = CL_SUCCESS;
        prog = clCreateProgramWithBinary(d->context, 1, devs, lengths, bins,
                                         &bin_status, &err);
        if (err == CL_SUCCESS && bin_status != CL_SUCCESS) {
            printf("[OpenCL] native binary status: %d\n", bin_status);
            err = bin_status;
        }
    } else {
        return ACE_ERROR_NOT_SUPPORTED;
    }

    if (err != CL_SUCCESS || !prog) {
        printf("[OpenCL] native module load failed (%s): %d\n",
               fmt ? fmt : "?", err);
        return ACE_ERROR_COMPILE;
    }

    err = clBuildProgram(prog, 1, &d->device, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size = 0;
        clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG,
                              0, NULL, &log_size);
        if (log_size > 0) {
            char* log = (char*)malloc(log_size);
            if (log) {
                clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG,
                                      log_size, log, NULL);
                printf("[OpenCL] native program build log:\n%s\n", log);
                free(log);
            }
        }
        clReleaseProgram(prog);
        return ACE_ERROR_COMPILE;
    }

    ocl_native_module_t* m = (ocl_native_module_t*)calloc(1, sizeof(*m));
    if (!m) { clReleaseProgram(prog); return ACE_ERROR_MEM; }
    m->program = prog;
    m->dev = d;
    *module_out = (void*)m;
    return ACE_OK;
}

static ace_error_t ocl_native_module_load_file(void* dev, const char* path,
                                               void** module_out) {
    FILE* f = fopen(path, "rb");
    if (!f) return ACE_ERROR_IO;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return ACE_ERROR_IO; }

    unsigned char* image = (unsigned char*)malloc((size_t)sz);
    if (!image) { fclose(f); return ACE_ERROR_MEM; }
    size_t rd = fread(image, 1, (size_t)sz, f);
    fclose(f);
    if (rd != (size_t)sz) { free(image); return ACE_ERROR_IO; }

    /* Sniff format: SPIR-V magic 0x07230203 */
    const char* fmt = "binary";
    if (sz >= 4) {
        unsigned int magic;
        memcpy(&magic, image, 4);
        if (magic == 0x07230203u) fmt = "spirv";
    }

    ace_error_t err = ocl_native_module_load(dev, image, (size_t)sz, fmt,
                                             module_out);
    free(image);
    return err;
}

static void ocl_native_module_destroy(void* module) {
    ocl_native_module_t* m = (ocl_native_module_t*)module;
    if (m) {
        if (m->program) clReleaseProgram(m->program);
        free(m);
    }
}

static ace_error_t ocl_native_get_kernel(void* module, const char* name,
                                         void** func_out) {
    ocl_native_module_t* m = (ocl_native_module_t*)module;
    if (!m || !name || !func_out) return ACE_ERROR_INVALID;
    cl_int err;
    cl_kernel k = clCreateKernel(m->program, name, &err);
    if (err != CL_SUCCESS || !k) {
        printf("[OpenCL] clCreateKernel('%s') failed: %d\n", name, err);
        return ACE_ERROR_COMPILE;
    }
    *func_out = (void*)k;
    return ACE_OK;
}

static ace_error_t ocl_native_launch(void* dev, void* func,
                                     ace_launch_config_t* cfg,
                                     void** args, size_t* sizes, int n,
                                     void* stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    cl_kernel k = (cl_kernel)func;
    cl_command_queue q = stream ? (cl_command_queue)stream
                                : (d ? d->queue : NULL);
    if (!d || !k || !q) return ACE_ERROR_DEVICE;

    cl_int err = CL_SUCCESS;
    for (int i = 0; i < n && err == CL_SUCCESS; i++) {
        if (sizes[i] == 0) {
            ocl_buffer_t* buf = (ocl_buffer_t*)args[i];
            if (!buf || !buf->mem) { err = CL_INVALID_VALUE; break; }
            err = clSetKernelArg(k, i, sizeof(cl_mem), &buf->mem);
        } else {
            err = clSetKernelArg(k, i, sizes[i], args[i]);
        }
    }
    if (err != CL_SUCCESS) return ACE_ERROR_LAUNCH;

    size_t global[3] = {
        (size_t)cfg->grid[0] * (size_t)cfg->block[0],
        (size_t)cfg->grid[1] * (size_t)cfg->block[1],
        (size_t)cfg->grid[2] * (size_t)cfg->block[2]
    };
    size_t local[3] = { (size_t)cfg->block[0], (size_t)cfg->block[1],
                        (size_t)cfg->block[2] };

    err = clEnqueueNDRangeKernel(q, k, 3, NULL, global, local, 0, NULL, NULL);
    /* Non-blocking: caller synchronizes via stream/event. */
    return (err == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

static const ace_native_ops_t g_ocl_native_ops = {
    .module_load      = ocl_native_module_load,
    .module_load_file = ocl_native_module_load_file,
    .module_destroy   = ocl_native_module_destroy,
    .get_kernel       = ocl_native_get_kernel,
    .launch           = ocl_native_launch,
};

/* ============================================================================
 * Async JIT kernel launch on a stream
 * ============================================================================ */

static ace_error_t ocl_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                           ace_launch_config_t* cfg,
                                           void** args, size_t* sizes, int n,
                                           void* stream) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !kernel_def || !cfg) return ACE_ERROR_DEVICE;

    cl_command_queue q = stream ? (cl_command_queue)stream : d->queue;
    if (!q) return ACE_ERROR_DEVICE;

    cl_kernel k = NULL;
    ace_error_t err = ocl_prepare_kernel(d, kernel_def, args, sizes, n, &k);
    if (err != ACE_OK) return err;

    size_t global[3] = {
        (size_t)cfg->grid[0] * (size_t)cfg->block[0],
        (size_t)cfg->grid[1] * (size_t)cfg->block[1],
        (size_t)cfg->grid[2] * (size_t)cfg->block[2]
    };
    size_t local[3] = { (size_t)cfg->block[0], (size_t)cfg->block[1],
                        (size_t)cfg->block[2] };

    cl_uint dim = 3; /* 与同步路径一致 */

    cl_int cerr = clEnqueueNDRangeKernel(q, k, dim, NULL, global, local, 0, NULL, NULL);
    /* Async: no clFinish. Caller must sync the stream before reading. */
    if (cerr != CL_SUCCESS && getenv("ACE_DEBUG")) {
        printf("[OpenCL] Async launch %s failed: %d\n", kernel_def->name, (int)cerr);
    }
    return (cerr == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* ============================================================================
 * Registration
 * ============================================================================ */

/* Registration is wired up by opencl_backend.c via ocl_ops_init(), which
 * calls ocl_register_ext_ops() below. The core engine invokes the backend's
 * ace_backend_init_extra() entry point (defined in opencl_backend.c). */

void ocl_register_ext_ops(ace_backend_ops_t* ops) {
    if (!ops) return;
    ops->streams = &g_ocl_stream_ops;
    ops->events  = &g_ocl_event_ops;
    /* graphs: NULL - OpenCL has no graph capture API */
    ops->mem_ext = &g_ocl_mem_ext_ops;
    ops->native  = &g_ocl_native_ops;
    ops->kernel_launch_async = ocl_kernel_launch_async;
    ops->backend_name = "OpenCL";
}

#endif /* OPENCL_AVAILABLE */
