/**
 * @file hip_backend.c
 * @brief HIP backend entry point
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

static ace_backend_ops_t hip_ops;

/* 视图（buffer 偏移）在 HIP 后端的支持：args[i]（buffer 参数）是 hip_buffer_t*
 * 结构指针，其中 ptr 字段是真实设备指针。把 ptr 前移 offs[i] 即视图语义
 * （HIP 设备内存线性编址），随后转发 kernel_launch_async。与 CUDA 等价。 */
static ace_error_t hip_kernel_launch_ex(void* dev, ace_kernel_def_t* kernel_def,
                                         ace_launch_config_t* cfg, void** args, size_t* sizes,
                                         int n, const size_t* offs) {
    if (!dev || !kernel_def || !cfg || !args || !sizes || n <= 0 || n > 32 || !offs)
        return ACE_ERROR_INVALID;
    hip_buffer_t view_bufs[32];
    void* off_args[32];
    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0 && offs[i]) {
            hip_buffer_t* buf = (hip_buffer_t*)args[i];
            if (!buf) return ACE_ERROR_INVALID;
            if (offs[i] > buf->size) return ACE_ERROR_INVALID;
            view_bufs[i] = *buf;              /* 复制结构（含设备指针） */
            view_bufs[i].ptr = (char*)buf->ptr + offs[i];  /* 设备指针前移 */
            view_bufs[i].size -= offs[i];     /* 数据区缩减为视图大小 */
            view_bufs[i].owned = 0;           /* 视图不拥有内存 */
            view_bufs[i].async_alloc = 0;
            off_args[i] = &view_bufs[i];
        } else {
            off_args[i] = args[i];
        }
    }
    ace_error_t err = hip_kernel_launch_async(dev, kernel_def, cfg, off_args, sizes, n, NULL);
    if (err != ACE_OK) return err;
    /* 同步入口契约：与 hip_kernel_launch 一致，等待默认流完成后返回。 */
    return hipStreamSynchronize((hipStream_t)0) == hipSuccess
               ? ACE_OK : ACE_ERROR_LAUNCH;
}

static void hip_ops_init(void) {
    hip_ops.init = hip_init;
    hip_ops.shutdown = hip_shutdown;
    hip_ops.device_count = hip_device_count;
    hip_ops.device_get = hip_device_get;
    hip_ops.device_release = hip_device_release;
    hip_ops.device_props = hip_device_props;
    hip_ops.device_memory_info = hip_device_memory_info;
    hip_ops.mem_alloc = hip_mem_alloc;
    hip_ops.mem_free = hip_mem_free;
    hip_ops.mem_write = hip_mem_write;
    hip_ops.mem_read = hip_mem_read;
    hip_ops.mem_copy = hip_mem_copy;
    hip_ops.mem_memset = hip_mem_memset;
    hip_ops.mem_copy_2d = hip_mem_copy_2d;
    hip_ops.finish = hip_finish;
    hip_ops.kernel_launch = hip_kernel_launch;
    hip_ops.kernel_launch_ex = hip_kernel_launch_ex;
    hip_ops.kernel_launch_async = hip_kernel_launch_async;
    hip_ops.device_type = ACE_BACKEND_DEVICE_HIP;
    hip_ops.backend_name = "HIP";
    hip_ops.runtime_caps = ACE_RUNTIME_CAP_NATIVE_MODULE |
                           ACE_RUNTIME_CAP_NATIVE_HANDLE |
                           ACE_RUNTIME_CAP_PINNED_HOST |
                           ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT |
                           ACE_RUNTIME_CAP_P2P |
                           ACE_RUNTIME_CAP_GRAPH_CAPTURE;
    hip_ops.compile_knobs = ACE_COMPILE_KNOB_TILE | ACE_COMPILE_KNOB_UNROLL |
                            ACE_COMPILE_KNOB_FAST_MATH |
                            ACE_COMPILE_KNOB_MAX_THREADS |
                            ACE_COMPILE_KNOB_OPT_LEVEL |
                            ACE_COMPILE_KNOB_CARVEOUT |
                            ACE_COMPILE_KNOB_VECTOR_WIDTH;
    hip_register_ext_ops(&hip_ops);
}

void hip_register_ext_ops(ace_backend_ops_t* ops) {
    ops->streams = hip_get_stream_ops();
    ops->events = hip_get_event_ops();
    ops->graphs = hip_get_graph_ops();
    ops->mem_ext = hip_get_mem_ext_ops();
    ops->native = hip_get_native_ops();
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_HIP, "HIP", &hip_ops)

ACE_BACKEND_API void ace_backend_init_extra(void) {
    hip_ops_init();
}

#else

static ace_backend_ops_t hip_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_HIP, "HIP (unavailable)", &hip_ops)

#endif /* HIP_AVAILABLE */
