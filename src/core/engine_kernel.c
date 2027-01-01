/**
 * @file engine_kernel.c
 * @brief Kernel management API
 */
#include "engine_internal.h"
#include "engine_autotune.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ============================================================================
 * Configuration constants
 * ============================================================================ */

#define MAX_INVOKE_ARGS 32

/* Global kernel templates */
kernel_template_t g_templates[MAX_TEMPLATES];
int g_template_count = 0;

/* 前置声明（set/get config 用到） */
kernel_template_t* engine_get_template(ace_kernel_t kernel);

ace_kernel_t ace_kernel_register(const char* name, const char* src) {
    return ace_kernel_register_cpu(name, src, NULL);
}

ace_kernel_t ace_kernel_register_cpu(const char* name, const char* src,
                                     ace_cpu_launch_fn_t cpu_launch) {
    if (!name || !src) return NULL;
    if (g_template_count >= MAX_TEMPLATES) return NULL;

    /* 检查是否已注册 */
    for (int i = 0; i < g_template_count; i++) {
        if (strcmp(g_templates[i].name, name) == 0) {
            if (cpu_launch) g_templates[i].cpu_launch = cpu_launch;
            return (ace_kernel_t)(intptr_t)(i + 1);
        }
    }

    g_templates[g_template_count].name = strdup(name);
    g_templates[g_template_count].src = strdup(src);
    g_templates[g_template_count].cpu_launch = cpu_launch;
    g_templates[g_template_count].config = ace_compile_default();
    g_templates[g_template_count].has_config = 0;
    g_templates[g_template_count].needs_block = -1;
    g_templates[g_template_count].tunable_mask = -1;
    g_templates[g_template_count].shared_block_cap = -1;
    g_templates[g_template_count].grid_stride = -1;
    {
        static unsigned long long template_serial_seq = 0;
        g_templates[g_template_count].serial = ++template_serial_seq;
    }
    g_template_count++;

    return (ace_kernel_t)(intptr_t)g_template_count;
}

ace_error_t ace_kernel_set_config(ace_kernel_t kernel,
                                  const ace_compile_config_t* config) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;
    if (config) {
        tmpl->config = *config;
        tmpl->has_config = 1;
    } else {
        tmpl->config = ace_compile_default();
        tmpl->has_config = 0;
    }
    return ACE_OK;
}

ace_error_t ace_kernel_get_config(ace_kernel_t kernel,
                                  ace_compile_config_t* out) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl || !out) return ACE_ERROR_INVALID;
    *out = tmpl->config;
    return ACE_OK;
}

kernel_template_t* engine_get_template(ace_kernel_t kernel) {
    int idx = (int)(intptr_t)kernel - 1;
    if (idx < 0 || idx >= g_template_count) return NULL;
    return &g_templates[idx];
}

/* 解析自动几何哨兵（block[0]==0）并可选触发 O12 调优。
 * 1D: block={0,1,1}；2D: block={0,0,1}；3D: block={0,0,0}。
 * allow_autotune=0 时只做确定性的设备无关几何解析（供候选择优实测使用，
 * 避免候选测量期间嵌套调优或污染选择结果）。 */
ace_error_t engine_kernel_resolve_config(ace_device_t dev, ace_kernel_t kernel,
                                         ace_dtype_t dtype, ace_dtype_t dtype2,
                                         const ace_launch_config_t* requested,
                                         void** args, const size_t* sizes, int nargs,
                                         int allow_autotune,
                                         ace_launch_config_t* out_cfg,
                                         const ace_compile_config_t** out_compile_cfg) {
    if (!out_cfg) return ACE_ERROR_INVALID;
    if (out_compile_cfg) *out_compile_cfg = NULL;
    if (!requested) {
        *out_cfg = ace_launch_1d(1, 1);
        return ACE_OK;
    }
    *out_cfg = *requested;
    if (requested->block[0] != 0) {
        /* 显式/MakeLaunch 路径：块几何完全由调用方决定，但内核若声明了
         * 设备无关的调优宏（ACE_TILE/ACE_UNROLL），框架可在不改动几何的
         * 前提下自动选择编译配置（显式编译配置仍优先）。 */
        if (allow_autotune && out_compile_cfg) {
            *out_compile_cfg = ace_autotune_resolve_compile(
                dev, kernel, dtype, dtype2, requested, args, sizes, nargs);
        }
        return ACE_OK;
    }

    size_t gx = requested->grid[0] ? requested->grid[0] : 1;
    size_t gy = requested->grid[1] ? requested->grid[1] : 1;
    size_t gz = requested->grid[2] ? requested->grid[2] : 1;
    size_t auto_n = gx;
    if (gy > ((size_t)-1) / auto_n) auto_n = (size_t)-1;
    else auto_n *= gy;
    if (auto_n != (size_t)-1 && gz != 0 && auto_n > ((size_t)-1) / gz) auto_n = (size_t)-1;
    else if (auto_n != (size_t)-1) auto_n *= gz;

    ace_launch_config_t auto_base = ace_device_auto_launch_1d(dev, kernel, auto_n);
    size_t total_block = auto_base.block[0] ? auto_base.block[0] : 256;

    /* 2D/3D 自动几何与 1D 共用同一内部设备画像：线程目标受设备单块上限
     * 约束，有硬件 wave 的设备把 x 维对齐到 wave 整数倍，并按网格形状
     * 收敛各维上限；显式 shared_mem / dtype2 原样保留。 */
    ace_device_profile_t prof;
    int has_prof = dev && ace_device_profile_get(dev, &prof);
    if (has_prof) {
        if (prof.thread_limit > 0 && total_block > prof.thread_limit)
            total_block = prof.thread_limit;
        if (prof.has_wave && total_block >= prof.wave) {
            total_block = (total_block / prof.wave) * prof.wave;
            if (total_block == 0) total_block = prof.wave;
        }
    }
    int wave_align = has_prof && prof.has_wave && prof.wave > 1 && total_block >= prof.wave;
    size_t wave = wave_align ? prof.wave : 1;

    if (requested->block[1] == 0 && requested->block[2] == 0) {
        /* 3D auto：在网格维度上限内把总 block 线程分配到 (x,y,z)。 */
        size_t bz = 1;
        while (bz * 2 <= gz && bz * 2 <= 8 && (total_block / (bz * 2)) >= 16) bz *= 2;
        size_t rem = total_block / bz;
        if (rem < 1) rem = 1;
        size_t by = 1, bx = 1;
        if (wave_align && gx >= wave && rem >= wave) {
            size_t max_by = rem / wave;
            while (by * 2 <= gy && by * 2 <= max_by) by *= 2;
            bx = rem / by;
            if (bx > gx) bx = gx;
            if (bx >= wave) bx = (bx / wave) * wave;
        } else {
            while (by * 2 <= gy && by * 2 <= rem) by *= 2;
            bx = rem / by;
            if (bx > gx) bx = gx ? gx : 1;
        }
        if (bx < 1) bx = 1;
        if (by < 1) by = 1;
        *out_cfg = (ace_launch_config_t){
            .grid = {(gx + bx - 1) / bx, (gy + by - 1) / by, (gz + bz - 1) / bz},
            .block = {bx, by, bz},
            .shared_mem = requested->shared_mem,
            .dtype2 = requested->dtype2
        };
        if (allow_autotune && out_compile_cfg) {
            *out_compile_cfg = ace_autotune_resolve_compile(
                dev, kernel, dtype, dtype2, out_cfg, args, sizes, nargs);
        }
        return ACE_OK;
    }
    if (requested->block[1] == 0) {
        /* 2D auto：避免把全部线程压到 x 或 y 单一维度；wave 设备优先
         * 以 wave 为单位铺满 x 维，再将剩余线程按 y 网格上限分配。 */
        size_t by = 1, bx = 1;
        if (wave_align && gx >= wave) {
            size_t max_by = total_block / wave;
            while (by * 2 <= gy && by * 2 <= max_by) by *= 2;
            bx = total_block / by;
            if (bx > gx) bx = gx;
            if (bx >= wave) bx = (bx / wave) * wave;
        } else {
            while (by * 2 <= gy && by * 2 <= 16 && (total_block / (by * 2)) >= 16) by *= 2;
            bx = total_block / by;
            if (bx > gx) bx = gx ? gx : 1;
        }
        if (bx < 1) bx = 1;
        if (by < 1) by = 1;
        *out_cfg = (ace_launch_config_t){
            .grid = {(gx + bx - 1) / bx, (gy + by - 1) / by, gz},
            .block = {bx, by, 1},
            .shared_mem = requested->shared_mem,
            .dtype2 = requested->dtype2
        };
        if (allow_autotune && out_compile_cfg) {
            *out_compile_cfg = ace_autotune_resolve_compile(
                dev, kernel, dtype, dtype2, out_cfg, args, sizes, nargs);
        }
        return ACE_OK;
    }

    /* 1D auto (linear)：按设备与内核形态启发式推导，可选进入 O12 在线调优。 */
    ace_launch_config_t cfg = auto_base;
    if (allow_autotune) {
        cfg = ace_autotune_resolve(dev, kernel, dtype, dtype2, auto_n, &cfg,
                                   args, sizes, nargs, out_compile_cfg);
    }
    cfg.shared_mem = requested->shared_mem;
    cfg.dtype2 = requested->dtype2;
    *out_cfg = cfg;
    return ACE_OK;
}

ace_error_t ace_kernel_invoke(ace_device_t dev, ace_kernel_t kernel,
                               ace_dtype_t dtype, size_t n,
                               void** args, const size_t* sizes, int nargs) {
    if (!dev || !kernel) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.kernel_launch) {
        return ACE_ERROR_BACKEND;
    }
    if (dtype < ACE_DTYPE_FLOAT32 || dtype > ACE_DTYPE_BOOL) {
        return ACE_ERROR_INVALID;
    }

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;

    /* 参数数量检查 */
    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) {
        fprintf(stderr, "[ACE] Invalid argument count: %d\n", nargs);
        return ACE_ERROR_INVALID;
    }
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    /* 处理参数，找到第一个 buffer 所属的设备 */
    void* processed_args[MAX_INVOKE_ARGS];
    size_t arg_sizes[MAX_INVOKE_ARGS];
    ace_device_t actual_dev = dev;
    size_t offs[MAX_INVOKE_ARGS];

    for (int i = 0; i < nargs; i++) {
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed_args[i] = buf ? buf->ptr : NULL;
            arg_sizes[i] = 0;
            offs[i] = buf ? buf->offset : 0;
            if (buf && buf->dev && actual_dev == dev) {
                actual_dev = buf->dev;
            }
        } else {
            processed_args[i] = args[i];
            arg_sizes[i] = sizes[i];
            offs[i] = 0;
        }
    }

    ace_kernel_def_t kernel_def;
    kernel_def.id = (int)(intptr_t)kernel;
    kernel_def.name = tmpl->name;
    kernel_def.src = tmpl->src;
    kernel_def.dtype = (int)dtype;
    kernel_def.dtype2 = (int)dtype; /* ace_kernel_invoke 为单类型 1D 入口，dtype2 恒等于 dtype */
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t cfg = ace_device_auto_launch_1d(actual_dev, kernel, n);
    kernel_def.shared_mem = cfg.shared_mem;
    /* OPT-O12：自动几何路径上的内部启动配置调优（显式配置/编译配置始终优先，
     * 默认关闭；开启后热点触发，调优试验不经过剖析回调）。 */
    const ace_compile_config_t* tuned_cfg = NULL;
    cfg = ace_autotune_resolve(actual_dev, kernel, dtype, dtype, n, &cfg,
                               args, sizes, nargs, &tuned_cfg);
    if (tuned_cfg) kernel_def.config = tuned_cfg;
    ace_profile_ctx_t pc;
    ace_profile_begin(actual_dev, kernel, NULL, dtype, &cfg, NULL, &pc);
    /* 有视图参数（offset>0）时必须走 kernel_launch_ex：后端把偏移加到
     * descriptor/基址上。无视图时按原路径走 kernel_launch。 */
    int has_offs = 0;
    for (int i = 0; i < nargs; i++) if (offs[i]) { has_offs = 1; break; }
    ace_error_t err;
    if (has_offs && actual_dev->backend->ops.kernel_launch_ex) {
        err = actual_dev->backend->ops.kernel_launch_ex(actual_dev->handle, &kernel_def, &cfg,
                                                         processed_args, arg_sizes, nargs, offs);
    } else if (has_offs) {
        err = ACE_ERROR_NOT_SUPPORTED;
    } else {
        err = actual_dev->backend->ops.kernel_launch(actual_dev->handle, &kernel_def, &cfg,
                                                      processed_args, arg_sizes, nargs);
    }
    ace_profile_end(&pc, err);
    if (err != ACE_OK) {
        static int debug_enabled = -1;
        if (debug_enabled < 0) {
            const char* e = getenv("ACE_DEBUG");
            debug_enabled = (e && e[0] && e[0] != '0') ? 1 : 0;
        }
        if (debug_enabled) printf("[ACE] kernel_launch failed: err=%d dtype=%d\n", err, dtype);
    }
    return err;
}

ace_error_t ace_kernel_launch(ace_device_t dev, ace_kernel_t kernel,
                               ace_dtype_t dtype, ace_launch_config_t* config,
                               void** args, const size_t* sizes, int nargs) {
    if (!dev || !kernel) {
        return ACE_ERROR_INVALID;
    }
    if (!dev->backend || !dev->backend->ops.kernel_launch) {
        return ACE_ERROR_BACKEND;
    }
    if (dtype < ACE_DTYPE_FLOAT32 || dtype > ACE_DTYPE_BOOL) {
        return ACE_ERROR_INVALID;
    }

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;

    /* 参数数量检查 */
    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) {
        fprintf(stderr, "[ACE] Invalid argument count: %d\n", nargs);
        return ACE_ERROR_INVALID;
    }
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    void* processed_args[MAX_INVOKE_ARGS];
    size_t arg_sizes[MAX_INVOKE_ARGS];
    ace_device_t actual_dev = dev;
    size_t offs[MAX_INVOKE_ARGS];

    for (int i = 0; i < nargs; i++) {
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed_args[i] = buf ? buf->ptr : NULL;
            arg_sizes[i] = 0;
            offs[i] = buf ? buf->offset : 0;
            if (buf && buf->dev && actual_dev == dev) {
                actual_dev = buf->dev;
            }
        } else {
            processed_args[i] = args[i];
            arg_sizes[i] = sizes[i];
            offs[i] = 0;
        }
    }

    ace_kernel_def_t kernel_def;
    kernel_def.id = (int)(intptr_t)kernel;
    kernel_def.name = tmpl->name;
    kernel_def.src = tmpl->src;
    kernel_def.dtype = (int)dtype;
    kernel_def.dtype2 = (int)ace_resolve_dtype2(dtype, config);
    kernel_def.cpu_launch = tmpl->cpu_launch;
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t default_cfg = ace_launch_1d(1, 1);
    ace_launch_config_t* launch_cfg = config ? config : &default_cfg;
    /* block[0]==0 自动几何哨兵（ACE_1D/2D/3D）：按实际设备与内核形态解析为
     * 具体 block/grid；显式配置始终优先。 */
    ace_launch_config_t auto_cfg;
    const ace_compile_config_t* tuned_cfg = NULL;
    ace_error_t resolve_err = engine_kernel_resolve_config(
        actual_dev, kernel, dtype, ace_resolve_dtype2(dtype, launch_cfg),
        launch_cfg, args, sizes, nargs, 1, &auto_cfg, &tuned_cfg);
    if (resolve_err != ACE_OK) return resolve_err;
    if (tuned_cfg) kernel_def.config = tuned_cfg;
    if (launch_cfg->block[0] == 0) launch_cfg = &auto_cfg;
    kernel_def.shared_mem = launch_cfg->shared_mem;
    ace_profile_ctx_t pc;
    ace_profile_begin(actual_dev, kernel, NULL, dtype, launch_cfg, NULL, &pc);
    /* 有视图参数（offset>0）时必须走 kernel_launch_ex；后端不支持时报 NOT_SUPPORTED
     * （而不是静默执行错误数据区）。无视图时按原路径走 kernel_launch。 */
    int has_offs = 0;
    for (int i = 0; i < nargs; i++) if (offs[i]) { has_offs = 1; break; }
    ace_error_t err;
    if (has_offs && actual_dev->backend->ops.kernel_launch_ex) {
        err = actual_dev->backend->ops.kernel_launch_ex(actual_dev->handle, &kernel_def,
                                                         launch_cfg, processed_args,
                                                         arg_sizes, nargs, offs);
    } else if (has_offs) {
        err = ACE_ERROR_NOT_SUPPORTED;
    } else {
        err = actual_dev->backend->ops.kernel_launch(actual_dev->handle, &kernel_def,
                                                      launch_cfg, processed_args,
                                                      arg_sizes, nargs);
    }
    ace_profile_end(&pc, err);
    return err;
}

void ace_cleanup(void) {
    ace_buffer_pool_flush_all();
    ace_host_staging_release();
    /* 释放所有内核模板内存 */
    for (int i = 0; i < g_template_count; i++) {
        if (g_templates[i].name) {
            free(g_templates[i].name);
            g_templates[i].name = NULL;
        }
        if (g_templates[i].src) {
            free(g_templates[i].src);
            g_templates[i].src = NULL;
        }
        g_templates[i].cpu_launch = NULL;
    }
    g_template_count = 0;
    
    /* 关闭所有后端 */
    for (int i = 0; i < g_engine.count; i++) {
        if (g_engine.list[i].inited && g_engine.list[i].ops.shutdown) {
            g_engine.list[i].ops.shutdown(g_engine.list[i].info);
        }
        if (g_engine.list[i].handle) {
            CLOSE_LIB(g_engine.list[i].handle);
            g_engine.list[i].handle = 0;
        }
        g_engine.list[i].inited = 0;
    }
    g_engine.count = 0;
    g_engine.inited = 0;
    g_engine.auto_init_attempted = 0;
    
    printf("[ACE] Cleanup complete\n");
}
