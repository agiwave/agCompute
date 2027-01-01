/**
 * @file hip_kernel.c
 * @brief HIP backend kernel compilation and execution
 */
#include "hip_backend.h"

#ifdef HIPRTC_AVAILABLE
#include <hip/hiprtc.h>
#endif

#ifdef HIP_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HIPRTC_AVAILABLE

static ace_error_t compile_and_cache_kernel(hip_device_t* d, ace_kernel_def_t* kernel_def,
                                             int kernel_id, int bucket, hip_kernel_t** out_kernel) {
    ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
    ace_dtype_t dtype2 = (ace_dtype_t)kernel_def->dtype2;
    char* hip_src = hip_translate_code(d, kernel_def->name, kernel_def->src, dtype, dtype2,
                                       (const ace_compile_config_t*)kernel_def->config);
    if (!hip_src) return ACE_ERROR_MEM;
    /* 设备参数与守卫前奏（统一由 ace_device_prelude 生成，五端同源）：
     * 注入资源上限（共享内存/线程/每 CU 线程与 wave 数）、架构分层与能力位 */
    {
        ace_kernel_device_env_t env;
        memset(&env, 0, sizeof(env));
        env.arch_tier = (unsigned)ace_arch_tier_for(d->gcn_arch, 0, 0);
        env.caps = (unsigned)hip_arch_caps(d->gcn_arch);
        env.warp_size = (unsigned)(d->props.warpSize > 0 ? d->props.warpSize : 64);
        env.compute_units = (unsigned)(d->compute_units > 0 ? d->compute_units : 1);
        env.max_threads = (unsigned)(d->max_threads > 0 ? d->max_threads : 256);
        env.max_threads_per_cu = (unsigned)(d->props.maxThreadsPerMultiProcessor > 0
                                                ? d->props.maxThreadsPerMultiProcessor : 0);
        env.max_shared_memory = (unsigned long long)(d->props.sharedMemPerBlock > 0
                                                         ? d->props.sharedMemPerBlock : 32768);
        env.max_shared_memory_per_cu = (unsigned long long)(
            d->props.sharedMemPerMultiprocessor > 0
                ? d->props.sharedMemPerMultiprocessor : (size_t)env.max_shared_memory);
        env.max_shared_memory_optin = (unsigned long long)(
            d->props.sharedMemPerBlockOptin > 0
                ? d->props.sharedMemPerBlockOptin : (size_t)env.max_shared_memory);
        char prelude[4096];
        ace_device_prelude(&env, prelude, sizeof(prelude));
        size_t plen = strlen(prelude), slen = strlen(hip_src);
        char* with_guards = (char*)malloc(plen + slen + 1);
        if (with_guards) {
            memcpy(with_guards, prelude, plen);
            memcpy(with_guards + plen, hip_src, slen + 1);
            free(hip_src);
            hip_src = with_guards;
        }
    }
    const char* dump_dir = getenv("ACE_DUMP_HIP_SRC");
    if (dump_dir && dump_dir[0]) {
        char dump_path[1024];
        snprintf(dump_path, sizeof(dump_path), "%s/%s.hip", dump_dir, kernel_def->name);
        FILE* df = fopen(dump_path, "w");
        if (df) { fputs(hip_src, df); fclose(df); }
    }

    char arch_opt[320];
    snprintf(arch_opt, sizeof(arch_opt), "--offload-arch=%s",
             d->gcn_arch[0] ? d->gcn_arch : "native");

    char include_opt[512];
#ifdef ACE_HIP_INCLUDE_DIR
    snprintf(include_opt, sizeof(include_opt), "-I%s", ACE_HIP_INCLUDE_DIR);
#else
    snprintf(include_opt, sizeof(include_opt), "-I/opt/rocm/include");
#endif

    const char* opts[24];
    int opt_count = 0;

    const ace_compile_config_t* hcc = (const ace_compile_config_t*)kernel_def->config;
    opts[opt_count++] = arch_opt;
    opts[opt_count++] = "--std=c++17";
    /* 优化级别：默认 -O3；opt_level<=2 时显式降级 */
    opts[opt_count++] = (hcc && hcc->opt_level > 0 && hcc->opt_level <= 2) ? "-O2" : "-O3";
    opts[opt_count++] = include_opt;
    opts[opt_count++] = "-D__HIP_PLATFORM_AMD__=1";

    /* 每核编译配置 */
    char hip_unroll_opt[128], hip_tile_opt[128], hip_vec_opt[128], hip_shmem_opt[128];
    if (kernel_def && kernel_def->shared_mem > 0) {
        snprintf(hip_shmem_opt, sizeof(hip_shmem_opt), "-DACE_DYN_SHARED_BYTES=%zu", kernel_def->shared_mem);
        opts[opt_count++] = hip_shmem_opt;
    }
    if (kernel_def->config) {
        const ace_compile_config_t* cc = (const ace_compile_config_t*)kernel_def->config;
        if (cc->fast_math) opts[opt_count++] = "-ffast-math";
        if (cc->unroll > 0) {
            snprintf(hip_unroll_opt, sizeof(hip_unroll_opt), "-DACE_UNROLL=%d", cc->unroll);
            opts[opt_count++] = hip_unroll_opt;
        }
        if (cc->tile_size > 0) {
            snprintf(hip_tile_opt, sizeof(hip_tile_opt), "-DACE_TILE=%d", cc->tile_size);
            opts[opt_count++] = hip_tile_opt;
        }
        if (cc->vector_width > 0) {
            snprintf(hip_vec_opt, sizeof(hip_vec_opt), "-DACE_VEC_WIDTH=%d", cc->vector_width);
            opts[opt_count++] = hip_vec_opt;
        }
    }

    /* OPT-C11：跨进程编译产物缓存（键含最终源码、编译选项、gfx 架构、
     * 驱动/运行时版本）；命中直接加载 code object，跳过 hipRTC 编译。 */
    ace_cache_hash_t ckey;
    ace_cache_hash_init(&ckey);
    ace_cache_hash_update_str(&ckey, "hip.code");
    ace_cache_hash_update_str(&ckey, ACE_VERSION);
    ace_cache_hash_update_str(&ckey, d->gcn_arch);
    {
        int drv = 0;
        if (hipDriverGetVersion(&drv) == hipSuccess)
            ace_cache_hash_update_u64(&ckey, (unsigned long long)drv);
    }
    ace_cache_hash_update_str(&ckey, kernel_def->name);
    ace_cache_hash_update_str(&ckey, hip_src);
    for (int oi = 0; oi < opt_count; oi++)
        ace_cache_hash_update_str(&ckey, opts[oi]);

    char* code = NULL;
    size_t code_size = 0;
    void* cached_code = NULL;
    if (ace_cache_get("hip_code", &ckey, &cached_code, &code_size) && cached_code) {
        code = (char*)cached_code;
        free(hip_src);
    } else {
        hiprtcProgram prog;
        hiprtcResult res = hiprtcCreateProgram(&prog, hip_src, kernel_def->name, 0, NULL, NULL);
        if (res != HIPRTC_SUCCESS) {
            printf("[HIP] hiprtcCreateProgram failed for %s: %s\n",
                   kernel_def->name, hiprtcGetErrorString(res));
            free(hip_src);
            return ACE_ERROR_COMPILE;
        }
        res = hiprtcCompileProgram(prog, opt_count, opts);
        if (res != HIPRTC_SUCCESS) {
            size_t log_size = 0;
            hiprtcGetProgramLogSize(prog, &log_size);
            if (log_size > 1) {
                char* log = (char*)malloc(log_size);
                if (log) {
                    hiprtcGetProgramLog(prog, log);
                    printf("[HIP] Compile error for %s (%s):\n%s\n", kernel_def->name,
                           hip_get_type_name(d, dtype), log);
                    free(log);
                }
            }
            hiprtcDestroyProgram(&prog);
            free(hip_src);
            return ACE_ERROR_COMPILE;
        }
        res = hiprtcGetCodeSize(prog, &code_size);
        if (res != HIPRTC_SUCCESS || code_size == 0) {
            printf("[HIP] hiprtcGetCodeSize failed for %s: %s\n",
                   kernel_def->name, hiprtcGetErrorString(res));
            hiprtcDestroyProgram(&prog);
            free(hip_src);
            return ACE_ERROR_COMPILE;
        }
        code = (char*)malloc(code_size);
        if (!code) {
            hiprtcDestroyProgram(&prog);
            free(hip_src);
            return ACE_ERROR_MEM;
        }
        res = hiprtcGetCode(prog, code);
        hiprtcDestroyProgram(&prog);
        free(hip_src);
        if (res != HIPRTC_SUCCESS) {
            printf("[HIP] hiprtcGetCode failed for %s: %s\n", kernel_def->name, hiprtcGetErrorString(res));
            free(code);
            return ACE_ERROR_COMPILE;
        }
        ace_cache_put("hip_code", &ckey, code, code_size);
    }

    hip_kernel_t* k = (hip_kernel_t*)calloc(1, sizeof(*k));
    if (!k) {
        free(code);
        return ACE_ERROR_MEM;
    }

    k->id = kernel_id;
    k->name = strdup(kernel_def->name);

    hipError_t err = hipModuleLoadData(&k->module, code);
    free(code);
    if (err != hipSuccess) {
        printf("[HIP] hipModuleLoadData failed for %s: %s\n",
               kernel_def->name, hipGetErrorString(err));
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }

    err = hipModuleGetFunction(&k->func, k->module, kernel_def->name);
    if (err != hipSuccess) {
        printf("[HIP] hipModuleGetFunction failed for %s: %s\n",
               kernel_def->name, hipGetErrorString(err));
        hipModuleUnload(k->module);
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }

    k->next = d->kernel_cache.buckets[bucket];
    d->kernel_cache.buckets[bucket] = k;
    *out_kernel = k;
    return ACE_OK;
}

#endif /* HIPRTC_AVAILABLE */

static ace_error_t hip_launch_kernel_internal(hip_device_t* d, ace_kernel_def_t* kernel_def,
                                              ace_launch_config_t* cfg, void** args,
                                              size_t* sizes, int n, hipStream_t stream) {
    if (!d || !kernel_def || !cfg) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);

    /* 自动生成 __launch_bounds__：在 gfx906 上缺省上限 1024 会把 VGPR 压到
     * 64 导致大量私有段溢出；调用方显式配置 max_threads 时优先，不同线程数
     * 的编译产物按缓存键自然区分。
     * 另一方面，若只取实际 block 线程数，小工作组（如 64 线程）几乎不设寄存器
     * 上限，编译器会把 VGPR 膨胀到 128 以上：gfx906 (wave64) 每个 SIMD 的
     * 16384 VGPR 文件在 128 VGPR 时尚可驻留 2 个 wave，超过后只剩 1 个，
     * 小网格内核因此直接掉一半占用率。这里按设备 wave 宽度把上限抬升到至少
     * 2 wave/SIMD（8 wave/CU）的占用率目标，并受设备单块上限约束；设备未上报
     * wave 宽度或大块启动时保持原行为，编译产物仍按缓存键区分。 */
    ace_kernel_def_t eff_def = *kernel_def;
    ace_compile_config_t auto_cfg;
    const ace_compile_config_t* given_cfg = (const ace_compile_config_t*)kernel_def->config;
    const int launch_threads = (int)(cfg->block[0] * cfg->block[1] * cfg->block[2]);
    if (launch_threads > 0 && (!given_cfg || given_cfg->max_threads <= 0)) {
        auto_cfg = given_cfg ? *given_cfg : ace_compile_default();
        int bound = launch_threads;
        const unsigned wave = (unsigned)(d->props.warpSize > 0 ? d->props.warpSize : 0);
        if (wave >= 32u) {
            int floor_threads = (int)(wave * 8u);
            if (d->max_threads > 0 && floor_threads > d->max_threads)
                floor_threads = d->max_threads;
            if (floor_threads > bound) bound = floor_threads;
        }
        auto_cfg.max_threads = bound;
        eff_def.config = &auto_cfg;
    }

    int kernel_id = ace_kernel_cache_key(&eff_def);
    int bucket = kernel_id % KERNEL_CACHE_SIZE;
    hip_kernel_t* cached = d->kernel_cache.buckets[bucket];
    while (cached) {
        if (cached->id == kernel_id) {
            break;
        }
        cached = cached->next;
    }

    if (!cached) {
#ifdef HIPRTC_AVAILABLE
        ace_error_t err = compile_and_cache_kernel(d, &eff_def, kernel_id, bucket, &cached);
        if (err != ACE_OK) {
            return err;
        }
#else
        return ACE_ERROR_COMPILE;
#endif
    }

    /* OPT-O01/O02: 共享内存/L1 划分偏好（属性只是提示，部分设备忽略或失败不影响语义） */
    {
        const ace_compile_config_t* eff_cfg = (const ace_compile_config_t*)eff_def.config;
        if (eff_cfg && eff_cfg->shared_carveout > 0 && eff_cfg->shared_carveout <= 100 &&
            cached->carveout != eff_cfg->shared_carveout) {
            (void)hipFuncSetAttribute(cached->func,
                hipFuncAttributePreferredSharedMemoryCarveout,
                eff_cfg->shared_carveout);
            cached->carveout = eff_cfg->shared_carveout;
        }
    }

    /* 动态共享内存超过 48KB 时需为函数设置上限属性（LDS 64KB 等） */
    if (cfg->shared_mem > 48u * 1024u && cfg->shared_mem > cached->max_dyn_shared) {
        hipError_t ar = hipFuncSetAttribute(cached->func,
            hipFuncAttributeMaxDynamicSharedMemorySize, (int)cfg->shared_mem);
        if (ar != hipSuccess) {
            printf("[HIP] hipFuncSetAttribute(max dynamic shared) failed: %s\n", hipGetErrorString(ar));
            return ACE_ERROR_LAUNCH;
        }
        cached->max_dyn_shared = cfg->shared_mem;
    }

    if (n > 32) return ACE_ERROR_INVALID;
    void* kernel_args[32];
    void* ptr_values[32];

    for (int i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            hip_buffer_t* buf = (hip_buffer_t*)args[i];
            ptr_values[i] = buf ? buf->ptr : NULL;
            kernel_args[i] = &ptr_values[i];
        } else {
            kernel_args[i] = args[i];
        }
    }

    hipError_t err = hipModuleLaunchKernel(
        cached->func,
        (unsigned int)cfg->grid[0], (unsigned int)cfg->grid[1], (unsigned int)cfg->grid[2],
        (unsigned int)cfg->block[0], (unsigned int)cfg->block[1], (unsigned int)cfg->block[2],
        (unsigned int)cfg->shared_mem, stream,
        kernel_args, NULL
    );

    if (err != hipSuccess) {
        printf("[HIP] hipModuleLaunchKernel failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }

    return ACE_OK;
}

ace_error_t hip_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    ace_error_t err = hip_launch_kernel_internal(d, kernel_def, cfg, args, sizes, n, 0);
    if (err != ACE_OK) return err;

    /* 同步启动仅等待默认流，避免无谓等待其它异步流；与 CUDA/OpenCL 对齐。 */
    err = hipStreamSynchronize((hipStream_t)0);
    if (err != hipSuccess) {
        printf("[HIP] hipStreamSynchronize(default) failed: %s\n", hipGetErrorString(err));
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

ace_error_t hip_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                    ace_launch_config_t* cfg, void** args,
                                    size_t* sizes, int n, void* stream) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    return hip_launch_kernel_internal(d, kernel_def, cfg, args, sizes, n, (hipStream_t)stream);
}

#endif /* HIP_AVAILABLE */
