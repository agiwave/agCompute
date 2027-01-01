/**
 * @file opencl_backend.c
 * @brief OpenCL backend entry point
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdlib.h>
#include <string.h>

/* Backend ops table */
static ace_backend_ops_t ocl_ops;

/* Runtime-extension ops registration (implemented in opencl_runtime_ext.c) */
void ocl_register_ext_ops(ace_backend_ops_t* ops);

/* Provided by opencl_kernel.c: compile (or fetch from cache) the kernel and
 * set all arguments. args[] entries with sizes[i] == 0 are ocl_buffer_t*. */
ace_error_t ocl_prepare_kernel(ocl_device_t* d, ace_kernel_def_t* kernel_def,
                               void** args, size_t* sizes, int n,
                               cl_kernel* kernel_out);

/* 视图（buffer 偏移）启动：OpenCL 内核参数没有"基址+偏移"形态，用
 * clCreateSubBuffer（REGION 模式）让子缓冲起点原生前移 offs[i] 字节——
 * 内核从视图偏移处看到数据，与 CUDA/HIP/Vulkan 后端的描述符/基址偏移
 * 语义完全一致，调用方不区分设备。子缓冲覆盖 [offs[i], 底层末尾)，
 * 内核访问范围由调用方的长度参数约束（与其他后端一致）。
 * 但 clCreateSubBuffer 要求 origin 按 CL_DEVICE_MEM_BASE_ADDR_ALIGN 对齐
 * （例如 NVIDIA CUDA 平台为 4096 bits = 512 字节），任意字节偏移的视图
 * 会返回 CL_INVALID_MEM_OBJECT。此时退化为临时缓冲暂存：启动前把视图区间
 * 拷到零偏移临时缓冲，启动后拷回，保证任意偏移语义正确。
 * 同步语义：clFinish 在返回前完成，子缓冲/临时缓冲随后释放（异步内核启动带
 * 视图已由核心层拦截为 NOT_SUPPORTED，不会进入此路径）。 */
static ace_error_t ocl_kernel_launch_ex(void* dev, ace_kernel_def_t* kernel_def,
                                         ace_launch_config_t* cfg, void** args, size_t* sizes,
                                         int n, const size_t* offs) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !d->queue) return ACE_ERROR_LAUNCH;
    if (n < 0 || n > OCL_ARG_CACHE_MAX) return ACE_ERROR_INVALID;

    /* 无视图偏移：直接走普通启动路径 */
    int has_offs = 0;
    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0 && offs && offs[i] != 0) { has_offs = 1; break; }
    }
    if (!has_offs) {
        return ocl_kernel_launch(dev, kernel_def, cfg, args, sizes, n);
    }

    size_t align_bits = 0;
    clGetDeviceInfo(d->device, CL_DEVICE_MEM_BASE_ADDR_ALIGN,
                    sizeof(align_bits), &align_bits, NULL);
    size_t align = align_bits >= 8 ? align_bits / 8 : 1;

    /* 为视图参数创建子缓冲（对齐时）或临时暂存缓冲（非对齐时）；
     * launch_args 指向栈上包装（prepare 只读 .mem） */
    cl_mem sub_mem[OCL_ARG_CACHE_MAX];
    ocl_buffer_t sub_buf[OCL_ARG_CACHE_MAX];
    void* launch_args[OCL_ARG_CACHE_MAX];
    int sub_flags[OCL_ARG_CACHE_MAX];
    int staging_flags[OCL_ARG_CACHE_MAX];
    ace_error_t rerr = ACE_ERROR_LAUNCH;
    for (int i = 0; i < n; i++) {
        sub_mem[i] = NULL;
        sub_flags[i] = 0;
        staging_flags[i] = 0;
        launch_args[i] = args[i];
        if (sizes[i] != 0) continue;
        ocl_buffer_t* buf = (ocl_buffer_t*)args[i];
        if (!buf || !buf->mem) goto cleanup_invalid;
        if (offs[i] == 0) continue;
        if (offs[i] >= buf->size) goto cleanup_invalid;

        cl_int cerr = CL_SUCCESS;
        size_t bytes = buf->size - offs[i];
        if (offs[i] % align == 0) {
            /* 子缓冲标志继承父缓冲（规范禁止 HOST_PTR/ALLOC_HOST_PTR 相关位） */
            cl_mem_flags flags = 0;
            clGetMemObjectInfo(buf->mem, CL_MEM_FLAGS, sizeof(flags), &flags, NULL);
            flags &= ~(cl_mem_flags)(CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR |
                                     CL_MEM_ALLOC_HOST_PTR);
            cl_buffer_region region;
            region.origin = offs[i];
            region.size = bytes;
            sub_mem[i] = clCreateSubBuffer(buf->mem, flags,
                                           CL_BUFFER_CREATE_TYPE_REGION,
                                           (const void*)&region, &cerr);
            if (cerr == CL_SUCCESS && sub_mem[i]) {
                sub_buf[i].size = bytes;
            } else {
                sub_mem[i] = NULL; /* 驱动不支持该子缓冲时回退到暂存路径 */
            }
        }

        if (!sub_mem[i]) {
            /* 非对齐（或驱动拒绝子缓冲）：在零偏移处建临时缓冲并拷入视图区间 */
            sub_mem[i] = clCreateBuffer(d->context, CL_MEM_READ_WRITE,
                                        bytes, NULL, &cerr);
            if (cerr != CL_SUCCESS || !sub_mem[i]) {
                if (getenv("ACE_DEBUG")) {
                    printf("[OpenCL] staging buffer(view, arg=%d, off=%zu) failed: %d\n",
                           i, offs[i], (int)cerr);
                }
                goto cleanup_launch;
            }
            cerr = clEnqueueCopyBuffer(d->queue, buf->mem, sub_mem[i],
                                       offs[i], 0, bytes, 0, NULL, NULL);
            if (cerr != CL_SUCCESS) {
                clReleaseMemObject(sub_mem[i]);
                sub_mem[i] = NULL;
                goto cleanup_launch;
            }
            staging_flags[i] = 1;
            sub_buf[i].size = bytes;
        }
        sub_buf[i].mem = sub_mem[i];
        launch_args[i] = &sub_buf[i];
        sub_flags[i] = 1;
    }

    cl_kernel k = NULL;
    rerr = ocl_prepare_kernel(d, kernel_def, launch_args, sizes, n, &k);

    if (rerr == ACE_OK) {
        size_t global[3] = {
            (size_t)cfg->grid[0] * (size_t)cfg->block[0],
            (size_t)cfg->grid[1] * (size_t)cfg->block[1],
            (size_t)cfg->grid[2] * (size_t)cfg->block[2]
        };
        size_t local[3] = { (size_t)cfg->block[0], (size_t)cfg->block[1],
                            (size_t)cfg->block[2] };
        cl_int cerr = clEnqueueNDRangeKernel(d->queue, k, 3, NULL,
                                             global, local, 0, NULL, NULL);
        if (cerr == CL_SUCCESS) cerr = clFinish(d->queue);
        /* 暂存视图：内核完成后把结果拷回底层视图区间 */
        if (cerr == CL_SUCCESS) {
            for (int i = 0; i < n; i++) {
                if (!staging_flags[i]) continue;
                ocl_buffer_t* buf = (ocl_buffer_t*)args[i];
                cerr = clEnqueueCopyBuffer(d->queue, sub_mem[i], buf->mem,
                                           0, offs[i], buf->size - offs[i],
                                           0, NULL, NULL);
                if (cerr != CL_SUCCESS) break;
            }
            if (cerr == CL_SUCCESS) cerr = clFinish(d->queue);
        }
        if (cerr != CL_SUCCESS && getenv("ACE_DEBUG")) {
            printf("[OpenCL] View launch %s failed: clEnqueueNDRangeKernel/clFinish=%d\n",
                   kernel_def->name, (int)cerr);
        }
        rerr = (cerr == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
    }

cleanup_launch:
    /* 同步路径已 clFinish，释放全部子缓冲/临时缓冲 */
    for (int i = 0; i < n; i++) {
        if (sub_flags[i]) clReleaseMemObject(sub_mem[i]);
    }
    return rerr;

cleanup_invalid:
    for (int i = 0; i < n; i++) {
        if (sub_flags[i]) clReleaseMemObject(sub_mem[i]);
    }
    return ACE_ERROR_INVALID;
}

static void ocl_ops_init(void) {
    ocl_ops.init = ocl_init;
    ocl_ops.shutdown = ocl_shutdown;
    ocl_ops.device_count = ocl_device_count;
    ocl_ops.device_get = ocl_device_get;
    ocl_ops.device_release = ocl_device_release;
    ocl_ops.device_props = ocl_device_props;
    ocl_ops.mem_alloc = ocl_mem_alloc;
    ocl_ops.mem_free = ocl_mem_free;
    ocl_ops.mem_write = ocl_mem_write;
    ocl_ops.mem_read = ocl_mem_read;
    ocl_ops.mem_copy = ocl_mem_copy;
    ocl_ops.mem_memset = ocl_mem_memset;
    ocl_ops.mem_copy_2d = ocl_mem_copy_2d;
    ocl_ops.finish = ocl_finish;
    ocl_ops.kernel_launch = ocl_kernel_launch;
    ocl_ops.kernel_launch_ex = ocl_kernel_launch_ex;
    ocl_ops.device_type = (ace_device_type_t)ACE_BACKEND_DEVICE_OPENCL;
    ocl_ops.backend_name = "OpenCL";
    ocl_ops.runtime_caps = ACE_RUNTIME_CAP_NATIVE_HANDLE;
    ocl_ops.compile_knobs = ACE_COMPILE_KNOB_TILE | ACE_COMPILE_KNOB_UNROLL |
                            ACE_COMPILE_KNOB_FAST_MATH |
                            ACE_COMPILE_KNOB_VECTOR_WIDTH;
    ocl_register_ext_ops(&ocl_ops);
}

ACE_BACKEND_API void ace_backend_init_extra(void) {
    ocl_ops_init();
}

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_OPENCL, "OpenCL", &ocl_ops)

#else

/* OpenCL SDK not available - provide stub */
static ace_backend_ops_t ocl_ops = {0};

ACE_DEFINE_BACKEND(ACE_BACKEND_DEVICE_OPENCL, "OpenCL (unavailable)", &ocl_ops)

#endif /* OPENCL_AVAILABLE */
