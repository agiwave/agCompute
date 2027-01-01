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

        /* 设备参数与守卫前奏（统一由 ace_device_prelude 生成，五端同源） */
        {
            ace_kernel_device_env_t env;
            memset(&env, 0, sizeof(env));
            unsigned caps = 0;
            if (d->dtype_table.exts.has_fp16) caps |= ACE_DEVICE_CAP_NATIVE_F16;
            if (d->dtype_table.exts.has_dot_product) caps |= ACE_DEVICE_CAP_DP4A;
            env.arch_tier = (unsigned)ace_arch_tier_for(d->arch, d->compute_major,
                                                        d->compute_minor);
            env.caps = caps;
            env.warp_size = (unsigned)ocl_effective_warp_size(d);
            env.compute_units = (unsigned)(d->compute_units > 0 ? d->compute_units : 1);
            env.max_threads = (unsigned)(d->max_threads > 0 ? d->max_threads : 256);
            env.max_threads_per_cu = (unsigned)(d->max_threads_per_cu > 0
                                                    ? d->max_threads_per_cu : 0);
            env.max_shared_memory = (unsigned long long)(d->max_shared_memory
                                                             ? d->max_shared_memory : 32768);
            env.max_shared_memory_per_cu = (unsigned long long)(
                d->max_shared_memory_per_cu > 0 ? d->max_shared_memory_per_cu
                                                : env.max_shared_memory);
            env.max_shared_memory_optin = env.max_shared_memory;
            char prelude[4096];
            ace_device_prelude(&env, prelude, sizeof(prelude));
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

        char build_opts[512];
        ace_ocl_build_options(kernel_def, build_opts, sizeof(build_opts));

        /* OPT-C11：跨进程编译产物缓存（程序二进制）。键覆盖最终源码、构建
         * 选项、设备/驱动版本与框架版本；命中并以二进制重建程序后直接
         * 建核，省去 clBuildProgram。二进制损坏/不兼容时自动回退源码编译。 */
        ace_cache_hash_t ckey;
        ace_cache_hash_init(&ckey);
        ace_cache_hash_update_str(&ckey, "opencl.bin");
        ace_cache_hash_update_str(&ckey, ACE_VERSION);
        ace_cache_hash_update_str(&ckey, d->name);
        ace_cache_hash_update_str(&ckey, d->vendor);
        {
            char dv[256] = {0};
            clGetDeviceInfo(d->device, CL_DRIVER_VERSION, sizeof(dv), dv, NULL);
            ace_cache_hash_update_str(&ckey, dv);
            char devver[128] = {0};
            clGetDeviceInfo(d->device, CL_DEVICE_VERSION, sizeof(devver), devver, NULL);
            ace_cache_hash_update_str(&ckey, devver);
        }
        ace_cache_hash_update_str(&ckey, kernel_def->name);
        ace_cache_hash_update_str(&ckey, translated);
        ace_cache_hash_update_str(&ckey, build_opts);

        cl_int err = CL_SUCCESS;
        cl_program prog = NULL;
        void* cached_bin = NULL;
        size_t cached_len = 0;
        if (ace_cache_get("opencl.bin", &ckey, &cached_bin, &cached_len) &&
            cached_bin && cached_len > 0) {
            const unsigned char* bin = (const unsigned char*)cached_bin;
            size_t blen = cached_len;
            cl_int bstatus = CL_SUCCESS;
            prog = clCreateProgramWithBinary(d->context, 1, &d->device, &blen, &bin,
                                             &bstatus, &err);
            if (!prog || err != CL_SUCCESS || bstatus != CL_SUCCESS ||
                clBuildProgram(prog, 1, &d->device, NULL, NULL, NULL) != CL_SUCCESS) {
                if (prog) clReleaseProgram(prog);
                prog = NULL;
            }
            free(cached_bin);
        }
        if (!prog) {
            const char* srcs[1] = { translated };
            size_t lens[1] = { strlen(translated) };
            prog = clCreateProgramWithSource(d->context, 1, srcs, lens, &err);
            if (err != CL_SUCCESS || !prog) {
                free(translated);
                return ACE_ERROR_COMPILE;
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
            /* 编译成功：取程序二进制写入跨进程缓存（失败不影响本次运行） */
            size_t bsize = 0;
            if (clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(size_t), &bsize, NULL) == CL_SUCCESS &&
                bsize > 0) {
                unsigned char* bin = (unsigned char*)malloc(bsize);
                if (bin) {
                    unsigned char* bins[1] = { bin };
                    if (clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(bins), bins, NULL) == CL_SUCCESS)
                        ace_cache_put("opencl.bin", &ckey, bin, bsize);
                    free(bin);
                }
            }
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
