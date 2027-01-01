/**
 * @file cuda_backend.c
 * @brief CUDA backend entry point
 */
#include "cuda_backend.h"

#ifdef CUDA_AVAILABLE

/* Backend ops table */
static ace_backend_ops_t cuda_ops;

/* 视图（buffer 偏移）在 CUDA 后端的支持：args[i]（buffer 参数）是 cuda_buffer_t*
 * 结构指针，其中 ptr 字段是真实 CUdeviceptr 数据指针。把 ptr 前移 offs[i] 即视图
 * 语义（CUDA 设备内存线性编址，无 descriptor 概念），随后转发 kernel_launch_async。
 * 与 Vulkan 的 descriptor-offset 方案等价，但无需改动 kernel 参数编组。 */
static ace_error_t cuda_kernel_launch_ex(void* dev, ace_kernel_def_t* kernel_def,
                                          ace_launch_config_t* cfg, void** args, size_t* sizes,
                                          int n, const size_t* offs) {
    if (!dev || !kernel_def || !cfg || !args || !sizes || n <= 0 || n > 32 || !offs)
        return ACE_ERROR_INVALID;
    /* 有偏移的参数：替换为该 buffer 的"偏移视图"包装（ptr 前移 offs[i]），
     * 其余参数原样透传。cuda_kernel_launch_async 内部解引用 cuda_buffer_t*
     * 取 ptr 作为 CUdeviceptr，故视图对象只需 ptr/size 正确。 */
    cuda_buffer_t view_bufs[32];
    void* off_args[32];
    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0 && offs[i]) {
            cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
            if (!buf) return ACE_ERROR_INVALID;
            if (offs[i] > buf->size) return ACE_ERROR_INVALID;
            view_bufs[i] = *buf;                 /* 复制结构（含 CUdeviceptr） */
            view_bufs[i].ptr += offs[i];         /* 设备指针前移 */
            view_bufs[i].size -= offs[i];        /* 数据区缩减为视图大小 */
            view_bufs[i].owned = 0;              /* 视图不拥有内存 */
            view_bufs[i].async_alloc = 0;
            off_args[i] = &view_bufs[i];
        } else {
            off_args[i] = args[i];
        }
    }
    ace_error_t err = cuda_kernel_launch_async(dev, kernel_def, cfg, off_args, sizes, n, NULL);
    if (err != ACE_OK) return err;
    /* 同步入口契约：kernel_launch_ex 供 ace_kernel_invoke/launch 使用，
     * 必须像 cuda_kernel_launch 一样等待默认流完成再返回。 */
    return cuStreamSynchronize(CU_STREAM_LEGACY) == CUDA_SUCCESS
               ? ACE_OK : ACE_ERROR_LAUNCH;
}

static void cuda_ops_init(void) {
    cuda_ops.init = cuda_init;
    cuda_ops.shutdown = cuda_shutdown;
    cuda_ops.device_count = cuda_device_count;
    cuda_ops.device_get = cuda_device_get;
    cuda_ops.device_release = cuda_device_release;
    cuda_ops.device_props = cuda_device_props;
    cuda_ops.device_memory_info = cuda_device_memory_info;
    cuda_ops.mem_alloc = cuda_mem_alloc;
    cuda_ops.mem_free = cuda_mem_free;
    cuda_ops.mem_write = cuda_mem_write;
    cuda_ops.mem_read = cuda_mem_read;
    cuda_ops.mem_copy = cuda_mem_copy;
    cuda_ops.mem_memset = cuda_mem_memset;
    cuda_ops.mem_copy_2d = cuda_mem_copy_2d;
    cuda_ops.finish = cuda_finish;
    cuda_ops.kernel_launch = cuda_kernel_launch;
    cuda_ops.kernel_launch_ex = cuda_kernel_launch_ex;
    cuda_ops.kernel_launch_async = cuda_kernel_launch_async;
    cuda_ops.device_type = (ace_device_type_t)ACE_BACKEND_DEVICE_CUDA;
    cuda_ops.backend_name = "CUDA";
    cuda_ops.runtime_caps = ACE_RUNTIME_CAP_IPC_HANDLE |
                            ACE_RUNTIME_CAP_NATIVE_MODULE |
                            ACE_RUNTIME_CAP_NATIVE_HANDLE |
                            ACE_RUNTIME_CAP_PINNED_HOST |
                            ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT |
                            ACE_RUNTIME_CAP_P2P |
                            ACE_RUNTIME_CAP_GRAPH_CAPTURE;
    cuda_ops.compile_knobs = ACE_COMPILE_KNOB_TILE | ACE_COMPILE_KNOB_UNROLL |
                             ACE_COMPILE_KNOB_FAST_MATH |
                             ACE_COMPILE_KNOB_MAX_THREADS |
                             ACE_COMPILE_KNOB_MAX_REGS |
                             ACE_COMPILE_KNOB_MIN_BLOCKS |
                             ACE_COMPILE_KNOB_CARVEOUT |
                             ACE_COMPILE_KNOB_VECTOR_WIDTH;
    cuda_register_ext_ops(&cuda_ops);
}

void cuda_register_ext_ops(ace_backend_ops_t* ops) {
    ops->streams = cuda_get_stream_ops();
    ops->events = cuda_get_event_ops();
    ops->graphs = cuda_get_graph_ops();
    ops->mem_ext = cuda_get_mem_ext_ops();
    ops->native = cuda_get_native_ops();
    ops->kernel_launch_async = cuda_kernel_launch_async;
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CUDA, "CUDA", &cuda_ops)

ACE_BACKEND_API void ace_backend_init_extra(void) {
    cuda_ops_init();
}

#else

/* CUDA SDK not available - provide stub */
static ace_backend_ops_t cuda_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_CUDA, "CUDA (unavailable)", &cuda_ops)

#endif /* CUDA_AVAILABLE */
