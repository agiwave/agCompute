/**
 * @file opencl_kernel.c
 * @brief OpenCL backend kernel compilation and execution
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ocl_kernel_debug_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("ACE_DEBUG_KERNEL");
        enabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return enabled;
}

/* ============================================================================
 * Kernel preparation: compile (or fetch from the per-device cache) the kernel
 * and set all arguments. args[] entries with sizes[i] == 0 are ocl_buffer_t*.
 * Shared by the synchronous launch path below and the async launch in
 * opencl_runtime_ext.c.
 * ============================================================================ */
ace_error_t ocl_prepare_kernel(ocl_device_t* d, ace_kernel_def_t* kernel_def,
                               void** args, size_t* sizes, int n,
                               cl_kernel* kernel_out) {
    if (!d || !kernel_def || !kernel_out) return ACE_ERROR_DEVICE;

    /* 查找缓存的内核 */
    int kernel_id = ace_kernel_cache_key(kernel_def);
    int bucket = kernel_id % KERNEL_CACHE_SIZE;
    ocl_kernel_t* cached = d->kernel_cache.buckets[bucket];
    while (cached) {
        if (cached->id == kernel_id) {
            break;
        }
        cached = cached->next;
    }

    /* 如果未缓存，编译内核 */
    if (!cached) {
        ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
        ace_dtype_t dtype2 = (ace_dtype_t)kernel_def->dtype2;
        char* translated = ocl_translate_code(d, kernel_def->name, kernel_def->src, dtype, dtype2);
        if (!translated) return ACE_ERROR_MEM;

        /* 设备守卫前奏（OPT-C04 架构分层 + OPT-T04 能力位）：注入设备无关的
         * ACE_ARCH_* / ACE_HAS_* 宏，内核源码按中立能力词汇特化 */
        {
            char prelude[2048];
            unsigned caps = 0;
            if (d->dtype_table.exts.has_fp16) caps |= ACE_DEVICE_CAP_NATIVE_F16;
            if (d->dtype_table.exts.has_dot_product) caps |= ACE_DEVICE_CAP_DP4A;
            ace_device_guards_prelude(ace_arch_tier_for(d->arch, 0, 0),
                                      ocl_effective_warp_size(d), caps,
                                      prelude, sizeof(prelude));
            size_t plen = strlen(prelude), slen = strlen(translated);
            char* with_guards = (char*)malloc(plen + slen + 1);
            if (with_guards) {
                memcpy(with_guards, prelude, plen);
                memcpy(with_guards + plen, translated, slen + 1);
                free(translated);
                translated = with_guards;
            }
        }

        /* 可选调试输出：ACE_DEBUG_KERNEL=1 时打印生成的 OpenCL 代码 */
        if (ocl_kernel_debug_enabled()) {
            printf("[OpenCL] Generated code for %s:\n---\n%s\n---\n", kernel_def->name, translated);
        }

        cl_int err;
        const char* srcs[1] = { translated };
        size_t lens[1] = { strlen(translated) };

        cl_program prog = clCreateProgramWithSource(d->context, 1, srcs, lens, &err);
        if (err != CL_SUCCESS) {
            free(translated);
            return ACE_ERROR_COMPILE;
        }

        char build_opts[512];
        ace_ocl_build_options(kernel_def, build_opts, sizeof(build_opts));
        {
            size_t used = strlen(build_opts);
            snprintf(build_opts + used, sizeof(build_opts) - used,
                     " -DACE_DEVICE_MAX_SHARED_MEMORY=%zu -DACE_DEVICE_MAX_SHARED_MEMORY_PER_CU=%zu"
                     " -DACE_DEVICE_MAX_THREADS=%d -DACE_DEVICE_COMPUTE_UNITS=%d -DACE_DEVICE_WARP_SIZE=%d",
                     d->max_shared_memory ? d->max_shared_memory : (size_t)32768,
                     d->max_shared_memory ? d->max_shared_memory : (size_t)32768,
                     d->max_threads > 0 ? d->max_threads : 256,
                     d->compute_units > 0 ? d->compute_units : 1,
                     ocl_effective_warp_size(d));
        }
        const char* opts_ptr = build_opts[0] ? build_opts : NULL;
        err = clBuildProgram(prog, 1, &d->device, opts_ptr, NULL, NULL);
        if (err != CL_SUCCESS) {
            size_t log_size = 0;
            clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
            char* log = NULL;
            if (log_size > 0) {
                log = (char*)malloc(log_size);
            }
            if (log) {
                clGetProgramBuildInfo(prog, d->device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
            }
            printf("[OpenCL] Compile error for %s (%s):\n%s\n", kernel_def->name,
                   ocl_get_type_name(d, dtype), log ? log : "(no log)");
            free(log);
            clReleaseProgram(prog);
            free(translated);
            return ACE_ERROR_COMPILE;
        }

        cl_kernel krn = clCreateKernel(prog, kernel_def->name, &err);
        free(translated);

        if (err != CL_SUCCESS) {
            clReleaseProgram(prog);
            return ACE_ERROR_COMPILE;
        }

        /* 创建缓存条目 */
        ocl_kernel_t* k = (ocl_kernel_t*)calloc(1, sizeof(*k));
        if (!k) { clReleaseProgram(prog); return ACE_ERROR_MEM; }
        k->id = kernel_id;
        k->name = strdup(kernel_def->name);
        k->kernel = krn;
        k->program = prog;

        /* 添加到缓存 */
        k->next = d->kernel_cache.buckets[bucket];
        d->kernel_cache.buckets[bucket] = k;
        cached = k;
    }

    /* 设置参数：按值比对缓存，仅在参数变化时调用 clSetKernelArg。
     * OpenCL 规范要求同一 cl_kernel 的设参串行化，因此用设备级锁保护
     * 缓存与驱动调用（对齐 cuda_kernel_launch_async 的多流安全语义）。 */
    if (n > OCL_ARG_CACHE_MAX) return ACE_ERROR_INVALID;
    OCL_MUTEX_LOCK(d->arg_mutex);
    cl_int err = CL_SUCCESS;
    int i = 0;
    for (; i < n; i++) {
        unsigned char val[OCL_ARG_VALUE_MAX];
        size_t sz;
        if (sizes[i] == 0) {
            /* cl_mem 句柄不可按值缓存：旧缓冲释放后运行时可能复用同一句柄地址，
             * 缓存命中会把内核留在已释放对象上（导致写入丢失/越界）。每次都设参。 */
            ocl_buffer_t* buf = (ocl_buffer_t*)args[i];
            if (!buf || !buf->mem) {
                err = CL_INVALID_MEM_OBJECT;
                break;
            }
            err = clSetKernelArg(cached->kernel, i, sizeof(cl_mem), &buf->mem);
            if (err != CL_SUCCESS) break;
            if (i < cached->arg_count) cached->arg_sizes[i] = SIZE_MAX;
            continue;
        }
        sz = sizes[i];
        if (sz > sizeof(val)) {
            err = clSetKernelArg(cached->kernel, i, sz, args[i]);
            if (i < cached->arg_count) cached->arg_sizes[i] = SIZE_MAX;
            if (err != CL_SUCCESS) break;
            continue;
        }
        memcpy(val, args[i], sz);
        if (i < cached->arg_count && cached->arg_sizes[i] == sz &&
            memcmp(cached->arg_values[i], val, sz) == 0) {
            continue;
        }
        err = clSetKernelArg(cached->kernel, i, sz, val);
        if (err != CL_SUCCESS) break;
        cached->arg_sizes[i] = sz;
        memcpy(cached->arg_values[i], val, sz);
        if (i >= cached->arg_count) cached->arg_count = i + 1;
    }
    OCL_MUTEX_UNLOCK(d->arg_mutex);
    if (err != CL_SUCCESS) {
        if (getenv("ACE_DEBUG")) {
            printf("[OpenCL] clSetKernelArg(%s, arg=%d) failed: %d\n",
                   kernel_def->name, i, (int)err);
        }
        return ACE_ERROR_LAUNCH;
    }

    *kernel_out = cached->kernel;
    return ACE_OK;
}

ace_error_t ocl_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                               ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (!d || !d->queue) return ACE_ERROR_LAUNCH;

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

    cl_uint dim = 3; /* 保持 3D NDRange：GID/LID/BID 宏按 3D 展开 */

    cl_int cerr = clEnqueueNDRangeKernel(d->queue, k, dim, NULL, global, local, 0, NULL, NULL);

    /* 同步等待内核执行完成，确保与 CUDA 后端行为一致 */
    if (cerr == CL_SUCCESS) {
        cerr = clFinish(d->queue);
    }

    if (cerr != CL_SUCCESS && getenv("ACE_DEBUG")) {
        printf("[OpenCL] Launch %s failed: clEnqueueNDRangeKernel/clFinish=%d\n",
               kernel_def->name, (int)cerr);
    }
    return (cerr == CL_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* OPENCL_AVAILABLE */
