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

static void ocl_stream_destroy(void* stream) {
    if (stream) clReleaseCommandQueue((cl_command_queue)stream);
}

static ace_error_t ocl_stream_sync(void* stream) {
    cl_int err = clFinish((cl_command_queue)stream);
    if (err != CL_SUCCESS) {
        printf("[OpenCL] clFinish(stream) failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }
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

typedef struct {
    void (*fn)(void*);
    void* user_data;
} ocl_host_box_t;

static void CL_CALLBACK ocl_host_cb(cl_event ev, cl_int status, void* data) {
    (void)ev;
    ocl_host_box_t* box = (ocl_host_box_t*)data;
    if (box) {
        if (status == CL_COMPLETE && box->fn) box->fn(box->user_data);
        free(box);
    }
}

static ace_error_t ocl_stream_launch_host_func(void* stream, void (*fn)(void*), void* user_data) {
    cl_command_queue q = (cl_command_queue)stream;
    if (!q || !fn) return ACE_ERROR_INVALID;
    cl_event m = NULL;
    cl_int err = clEnqueueMarkerWithWaitList(q, 0, NULL, &m);
    if (err != CL_SUCCESS || !m) return ACE_ERROR_LAUNCH;
    ocl_host_box_t* box = (ocl_host_box_t*)malloc(sizeof(*box));
    if (!box) { clReleaseEvent(m); return ACE_ERROR_MEM; }
    box->fn = fn;
    box->user_data = user_data;
    err = clSetEventCallback(m, CL_COMPLETE, ocl_host_cb, box);
    if (err != CL_SUCCESS) {
        free(box);
        clReleaseEvent(m);
        return ACE_ERROR_LAUNCH;
    }
    clReleaseEvent(m); /* 排队中的命令保持事件存活，回调仍会被调用 */
    return ACE_OK;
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
