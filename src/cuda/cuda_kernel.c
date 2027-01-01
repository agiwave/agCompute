/**
 * @file cuda_kernel.c
 * @brief CUDA backend kernel compilation and execution
 */
#include "cuda_backend.h"

#ifdef NVRTC_AVAILABLE
#include <nvrtc.h>
#endif

#ifdef CUDA_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NVRTC_AVAILABLE

static int cuda_kernel_debug_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("ACE_DEBUG_KERNEL");
        enabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return enabled;
}

/* OPT-C10：可选 JIT 资源报告（ACE_JIT_REPORT=1）。CI 基准运行时开启即可
 * 采集寄存器/本地内存（含溢出）与静态共享内存，无需改动调用方代码。 */
static int cuda_jit_report_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("ACE_JIT_REPORT");
        enabled = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return enabled;
}

static ace_error_t compile_and_cache_kernel(cuda_device_t* d, ace_kernel_def_t* kernel_def,
                                             int kernel_id, int bucket, cuda_kernel_t** out_kernel) {
    ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
    ace_dtype_t dtype2 = (ace_dtype_t)kernel_def->dtype2;
    char* cuda_src = cuda_translate_code(d, kernel_def->name, kernel_def->src, dtype, dtype2,
                                         (const ace_compile_config_t*)kernel_def->config);
    
    /* 设备参数与守卫前奏（统一由 ace_device_prelude 生成，五端同源）：
     * 注入资源上限、架构分层与能力位，内核按中立词汇做编译期特化 */
    {
        ace_kernel_device_env_t env;
        memset(&env, 0, sizeof(env));
        int major = d->compute_major, minor = d->compute_minor;
        env.arch_tier = (unsigned)ace_arch_tier_for(NULL, major, minor);
        env.caps = (unsigned)cuda_compute_caps(major, minor);
        env.warp_size = (unsigned)(d->warp_size > 0 ? d->warp_size : 32);
        env.compute_units = (unsigned)(d->sm_count > 0 ? d->sm_count : 1);
        env.max_threads = (unsigned)(d->max_threads > 0 ? d->max_threads : 256);
        int v = 0;
        if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                                 d->device) == CUDA_SUCCESS && v > 0)
            env.max_threads_per_cu = (unsigned)v;
        env.max_shared_memory = (unsigned long long)(d->max_shared_memory
                                                         ? d->max_shared_memory : 32768);
        int per_cu_shared = 0;
        if (cuDeviceGetAttribute(&per_cu_shared,
                                 CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                                 d->device) != CUDA_SUCCESS || per_cu_shared <= 0) {
            per_cu_shared = (int)env.max_shared_memory;
        }
        env.max_shared_memory_per_cu = (unsigned long long)per_cu_shared;
        int optin_shared = 0;
        if (cuDeviceGetAttribute(&optin_shared,
                                 CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                                 d->device) == CUDA_SUCCESS && optin_shared > 0) {
            env.max_shared_memory_optin = (unsigned long long)optin_shared;
        } else {
            env.max_shared_memory_optin = env.max_shared_memory;
        }
        char prelude[4096];
        ace_device_prelude(&env, prelude, sizeof(prelude));
        size_t plen = strlen(prelude), slen = strlen(cuda_src);
        char* with_guards = (char*)malloc(plen + slen + 1);
        if (with_guards) {
            memcpy(with_guards, prelude, plen);
            memcpy(with_guards + plen, cuda_src, slen + 1);
            free(cuda_src);
            cuda_src = with_guards;
        }
    }

    /* 可选调试输出：ACE_DEBUG_KERNEL=1 时打印生成的 CUDA 代码 */
    if (cuda_kernel_debug_enabled()) {
        printf("[CUDA] Generated code for %s:\n---\n%s\n---\n", kernel_def->name, cuda_src);
    }

    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "-arch=compute_%d%d", d->compute_major, d->compute_minor);

    char include_opt[512];
#ifdef ACE_CUDA_INCLUDE_DIR
    snprintf(include_opt, sizeof(include_opt), "--include-path=%s", ACE_CUDA_INCLUDE_DIR);
#elif defined(_WIN32)
    snprintf(include_opt, sizeof(include_opt), "--include-path=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/include");
#else
    snprintf(include_opt, sizeof(include_opt), "--include-path=/usr/include");
#endif

    const char* opts[40];
    int opt_count = 4;

    opts[0] = arch_opt;
    opts[1] = "-default-device";
    opts[2] = "--std=c++11";
    opts[3] = include_opt;

    /* 每核编译配置：fast-math / 循环展开 / tile 特化宏 / 寄存器上限 */
    char unroll_opt[128], tile_opt[128], vec_opt[128], rreg_opt[64], shmem_opt[128];
    if (kernel_def && kernel_def->shared_mem > 0) {
        snprintf(shmem_opt, sizeof(shmem_opt), "-DACE_DYN_SHARED_BYTES=%zu", kernel_def->shared_mem);
        opts[opt_count++] = shmem_opt;
    }
    if (kernel_def->config) {
        const ace_compile_config_t* cc = (const ace_compile_config_t*)kernel_def->config;
        if (cc->fast_math) opts[opt_count++] = "--use_fast_math";
        if (cc->unroll > 0) {
            snprintf(unroll_opt, sizeof(unroll_opt), "-DACE_UNROLL=%d", cc->unroll);
            opts[opt_count++] = unroll_opt;
        }
        if (cc->tile_size > 0) {
            snprintf(tile_opt, sizeof(tile_opt), "-DACE_TILE=%d", cc->tile_size);
            opts[opt_count++] = tile_opt;
        }
        if (cc->vector_width > 0) {
            snprintf(vec_opt, sizeof(vec_opt), "-DACE_VEC_WIDTH=%d", cc->vector_width);
            opts[opt_count++] = vec_opt;
        }
        if (cc->max_regs > 0) {
            snprintf(rreg_opt, sizeof(rreg_opt), "--maxrregcount=%d", cc->max_regs);
            opts[opt_count++] = rreg_opt;
        }
    }

    /* 为 FP16/BF16 启用半精度支持 */
    if (dtype == ACE_DTYPE_FLOAT16 || dtype == ACE_DTYPE_BFLOAT16) {
        opts[opt_count++] = "--fmad=true";
        opts[opt_count++] = "--use_fast_math";

        int arch_version = d->compute_major * 10 + d->compute_minor;
        if (arch_version >= 60) {
            char arch_def[64];
            snprintf(arch_def, sizeof(arch_def), "-D__CUDA_ARCH__=%d%d", d->compute_major, d->compute_minor);
            opts[opt_count++] = arch_def;
        } else if (arch_version >= 50) {
            char arch_def[64];
            snprintf(arch_def, sizeof(arch_def), "-D__CUDA_ARCH__=%d0", d->compute_major);
            opts[opt_count++] = arch_def;
        }
    }

    /* OPT-C11：跨进程编译产物缓存。键覆盖最终源码（含设备前奏/类型/配置
     * 宏）、全部编译选项、设备架构名与驱动版本；命中直接加载 PTX，跳过
     * NVRTC 编译。失败/损坏由 ace_cache_get 内部校验后自动回退重新编译。 */
    ace_cache_hash_t ckey;
    ace_cache_hash_init(&ckey);
    ace_cache_hash_update_str(&ckey, "cuda.ptx");
    ace_cache_hash_update_str(&ckey, ACE_VERSION);
    ace_cache_hash_update_str(&ckey, d->name);
    ace_cache_hash_update_u64(&ckey, (unsigned long long)(d->compute_major * 100 + d->compute_minor));
    int drv = 0;
    if (cuDriverGetVersion(&drv) == CUDA_SUCCESS)
        ace_cache_hash_update_u64(&ckey, (unsigned long long)drv);
    ace_cache_hash_update_str(&ckey, kernel_def->name);
    ace_cache_hash_update_str(&ckey, cuda_src);
    for (int oi = 0; oi < opt_count; oi++)
        ace_cache_hash_update_str(&ckey, opts[oi]);

    char* ptx = NULL;
    size_t ptx_size = 0;
    void* cached_ptx = NULL;
    if (ace_cache_get("cuda_ptx", &ckey, &cached_ptx, &ptx_size) && cached_ptx) {
        ptx = (char*)cached_ptx;
        free(cuda_src);
    } else {
        nvrtcProgram prog;
        nvrtcResult res = nvrtcCreateProgram(&prog, cuda_src, kernel_def->name, 0, NULL, NULL);
        if (res != NVRTC_SUCCESS) {
            printf("[CUDA] nvrtcCreateProgram failed for %s: %d\n", kernel_def->name, (int)res);
            free(cuda_src);
            return ACE_ERROR_COMPILE;
        }
        res = nvrtcCompileProgram(prog, opt_count, opts);
        if (res != NVRTC_SUCCESS) {
            size_t log_size;
            nvrtcGetProgramLogSize(prog, &log_size);
            char* log = (char*)malloc(log_size);
            nvrtcGetProgramLog(prog, log);
            printf("[CUDA] Compile error for %s (%s):\n%s\n", kernel_def->name,
                   cuda_get_type_name(d, dtype), log);
            free(log);
            nvrtcDestroyProgram(&prog);
            free(cuda_src);
            return ACE_ERROR_COMPILE;
        }

        nvrtcGetPTXSize(prog, &ptx_size);
        ptx = (char*)malloc(ptx_size);
        if (!ptx) {
            nvrtcDestroyProgram(&prog);
            free(cuda_src);
            return ACE_ERROR_MEM;
        }
        nvrtcGetPTX(prog, ptx);
        nvrtcDestroyProgram(&prog);
        free(cuda_src);
        ace_cache_put("cuda_ptx", &ckey, ptx, ptx_size);
    }

    cuda_kernel_t* k = (cuda_kernel_t*)calloc(1, sizeof(*k));
    if (!k) {
        free(ptx);
        return ACE_ERROR_MEM;
    }

    k->id = kernel_id;
    k->name = strdup(kernel_def->name);

    CUresult lres = cuModuleLoadData(&k->module, ptx);
    if (lres != CUDA_SUCCESS) {
        printf("[CUDA] cuModuleLoadData failed for %s: %d (ptx %zu bytes)\n",
               kernel_def->name, (int)lres, ptx_size);
        free(ptx);
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }
    free(ptx);

    CUresult gres = cuModuleGetFunction(&k->func, k->module, kernel_def->name);
    if (gres != CUDA_SUCCESS) {
        printf("[CUDA] cuModuleGetFunction failed for %s: %d\n", kernel_def->name, (int)gres);
        cuModuleUnload(k->module);
        free(k->name);
        free(k);
        return ACE_ERROR_COMPILE;
    }

    /* OPT-C10：采集编译产物的寄存器/本地内存/静态共享内存用量 */
    {
        int regs = 0, local = 0, shared = 0;
        cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, k->func);
        cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, k->func);
        cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, k->func);
        k->num_regs = regs;
        k->local_bytes = (size_t)local;
        if (cuda_jit_report_enabled()) {
            printf("[CUDA] JIT '%s' regs=%d local_bytes=%d shared_bytes=%d\n",
                   k->name, regs, local, shared);
        }
    }

    /* 添加到缓存 */
    k->next = d->kernel_cache.buckets[bucket];
    d->kernel_cache.buckets[bucket] = k;
    *out_kernel = k;
    return ACE_OK;
}

#endif /* NVRTC_AVAILABLE */

ace_error_t cuda_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                                ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    ace_error_t err = cuda_kernel_launch_async(dev, kernel_def, cfg, args, sizes, n, NULL);
    if (err != ACE_OK) return err;
    /* 同步启动仅等待默认流（与本次启动所在流一致），避免 cuCtxSynchronize
     * 无谓等待同上下文其它异步流；与 HIP/OpenCL 的流级同步语义对齐。 */
    return cuStreamSynchronize(CU_STREAM_LEGACY) == CUDA_SUCCESS ? ACE_OK : ACE_ERROR_LAUNCH;
}

ace_error_t cuda_kernel_launch_async(void* dev, ace_kernel_def_t* kernel_def,
                                      ace_launch_config_t* cfg, void** args, size_t* sizes,
                                      int n, void* stream) {
    cuda_device_t* d = (cuda_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    cuCtxSetCurrent(d->context);

    /* 自动以实际启动线程数生成 __launch_bounds__（与 HIP 后端对齐）：
     * 缺省时 NVRTC 按最大 1024 线程/块约束寄存器用量；按真实块大小给出
     * 上界可让编译器在中小块上使用更多寄存器做指令级并行。调用方显式
     * 配置 max_threads 时优先；不同线程数的编译产物由缓存键自然区分。 */
    ace_kernel_def_t eff_def = *kernel_def;
    ace_compile_config_t auto_cfg;
    const ace_compile_config_t* given_cfg = (const ace_compile_config_t*)kernel_def->config;
    const int launch_threads = (int)(cfg->block[0] * cfg->block[1] * cfg->block[2]);
    if (launch_threads > 0 && (!given_cfg || given_cfg->max_threads <= 0)) {
        auto_cfg = given_cfg ? *given_cfg : ace_compile_default();
        auto_cfg.max_threads = launch_threads;
        eff_def.config = &auto_cfg;
    }

    /* 查找缓存的内核（键含编译配置，避免不同特化串缓存） */
    int kernel_id = ace_kernel_cache_key(&eff_def);
    int bucket = kernel_id % KERNEL_CACHE_SIZE;
    cuda_kernel_t* cached = d->kernel_cache.buckets[bucket];
    while (cached) {
        if (cached->id == kernel_id) {
            break;
        }
        cached = cached->next;
    }

    /* 如果未缓存，编译内核 */
    if (!cached) {
#ifdef NVRTC_AVAILABLE
        ace_error_t err = compile_and_cache_kernel(d, &eff_def, kernel_id, bucket, &cached);
        if (err != ACE_OK) {
            return err;
        }
#else
        return ACE_ERROR_COMPILE;
#endif
    }

    /* 执行内核。
     * 编组契约：ace_buffer_t 的 ptr 字段存放的是后端 buffer 对象
     * （此处为 cuda_buffer_t*，内含真实 CUdeviceptr）。核心层透传该对象，
     * 由后端自行解引用取真实设备指针。
     * sizes[i] == 0 表示该参数是 buffer 对象，否则是标量值指针。 */
    /* OPT-O01/O02: 共享内存/L1 划分偏好（编译配置内化，调用方无感知）。
     * 仅在配置显式给出 1..100 时设置一次；属性只是驱动提示，失败不影响启动语义。 */
    {
        const ace_compile_config_t* eff_cfg = (const ace_compile_config_t*)eff_def.config;
        if (eff_cfg && eff_cfg->shared_carveout > 0 && eff_cfg->shared_carveout <= 100 &&
            cached->carveout != eff_cfg->shared_carveout) {
            (void)cuFuncSetAttribute(cached->func,
                CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                eff_cfg->shared_carveout);
            cached->carveout = eff_cfg->shared_carveout;
        }
    }

    /* 动态共享内存超过 48KB 时需为函数设置上限属性，否则 cuLaunchKernel 失败 */
    if (cfg->shared_mem > 48u * 1024u && cfg->shared_mem > cached->max_dyn_shared) {
        CUresult ar = cuFuncSetAttribute(cached->func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)cfg->shared_mem);
        if (ar != CUDA_SUCCESS) {
            printf("[CUDA] cuFuncSetAttribute(max dynamic shared) failed: %d\n", ar);
            return ACE_ERROR_LAUNCH;
        }
        cached->max_dyn_shared = cfg->shared_mem;
    }

    if (n > 32) return ACE_ERROR_INVALID;
    void* kernel_args[32];
    CUdeviceptr ptr_values[32];

    for (int i = 0; i < n; i++) {
        if (sizes && sizes[i] == 0) {
            cuda_buffer_t* buf = (cuda_buffer_t*)args[i];
            ptr_values[i] = buf ? buf->ptr : 0;
            kernel_args[i] = &ptr_values[i];
        } else {
            kernel_args[i] = args[i];
        }
    }

    CUstream s = stream ? (CUstream)stream : CU_STREAM_LEGACY;
    CUresult err = cuLaunchKernel(
        cached->func,
        (unsigned int)cfg->grid[0], (unsigned int)cfg->grid[1], (unsigned int)cfg->grid[2],
        (unsigned int)cfg->block[0], (unsigned int)cfg->block[1], (unsigned int)cfg->block[2],
        (unsigned int)cfg->shared_mem, s,
        kernel_args, NULL
    );

    if (err != CUDA_SUCCESS) {
        printf("[CUDA] cuLaunchKernel failed: %d\n", err);
        return ACE_ERROR_LAUNCH;
    }

    return ACE_OK;
}

#endif /* CUDA_AVAILABLE */
