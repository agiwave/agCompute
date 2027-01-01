/**
 * @file engine_device.c
 * @brief Device management API
 */
#include "engine_internal.h"
#include "engine_calibration.h"

#include <stdlib.h>
#include <string.h>

ace_error_t ace_device_count(ace_device_type_t type, int* count) {
    if (!count) return ACE_ERROR_INVALID;
    *count = 0;

    /* 枚举哨兵 ACE_DEVICE_COUNT 及越界值不是有效设备类型 */
    if ((int)type < 0 || (int)type >= ACE_DEVICE_COUNT)
        return ACE_ERROR_INVALID;

    engine_auto_init();

    if (type == ACE_DEVICE_ALL) {
        /* 统计所有类型设备总数 */
        for (int t = 0; t < ACE_DEVICE_COUNT - 1; t++) {
            int c = 0;
            ace_device_count((ace_device_type_t)t, &c);
            *count += c;
        }
        return ACE_OK;
    }

    backend_entry_t* b = engine_find_backend(type);
    if (!b || !b->ops.device_count) {
        *count = 0;
        return ACE_OK;
    }

    return b->ops.device_count(count);
}

ace_error_t ace_device_get(ace_device_type_t type, int idx, ace_device_t* dev) {
    if (!dev) return ACE_ERROR_INVALID;
    *dev = NULL;
    if (idx < 0 || (int)type < 0 || (int)type >= ACE_DEVICE_COUNT)
        return ACE_ERROR_INVALID;
    engine_auto_init();

    if (type == ACE_DEVICE_ALL) {
        /* 遍历所有类型查找第 idx 个设备 */
        int global_idx = 0;
        for (int t = 0; t < ACE_DEVICE_COUNT - 1; t++) {
            int count = 0;
            ace_device_count((ace_device_type_t)t, &count);

            if (idx < global_idx + count) {
                return ace_device_get((ace_device_type_t)t, idx - global_idx, dev);
            }
            global_idx += count;
        }
        return ACE_ERROR_NOT_FOUND;
    }

    backend_entry_t* b = engine_find_backend(type);
    if (!b) return ACE_ERROR_NOT_FOUND;

    ace_device_t d = (ace_device_t)calloc(1, sizeof(*d));
    if (!d) return ACE_ERROR_MEM;

    {
        static unsigned long long device_instance_seq = 0;
        d->instance_id = ++device_instance_seq;
    }
    d->backend = b;

    if (b->ops.device_get) {
        ace_error_t err = b->ops.device_get(idx, &d->handle);
        if (err != ACE_OK) {
            free(d);
            return err;
        }
    }

    *dev = d;
    return ACE_OK;
}

void ace_device_release(ace_device_t dev) {
    if (!dev) return;
    /* 归还该设备在内部缓冲复用池中的原生内存（OPT-M09），
     * 避免设备指针释放后残留失效条目。 */
    ace_buffer_pool_flush(dev);
    if (dev->backend && dev->backend->ops.device_release) {
        dev->backend->ops.device_release(dev->handle);
    }
    free(dev);
}

ace_error_t ace_device_props(ace_device_t dev, ace_device_props_t* props) {
    if (!dev || !props) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.device_props) return ACE_ERROR_BACKEND;

    engine_lock();
    if (dev->props_cached) {
        *props = dev->props_cache;
        engine_unlock();
        return ACE_OK;
    }
    engine_unlock();

    ace_device_props_t tmp;
    ace_error_t err = dev->backend->ops.device_props(dev->handle, &tmp);

    engine_lock();
    if (err == ACE_OK) {
        if (!dev->props_cached) {
            dev->props_cache = tmp;
            dev->props_cached = 1;
        }
        *props = dev->props_cache;
    }
    engine_unlock();
    return err;
}

ace_error_t ace_device_memory_info(ace_device_t dev, size_t* free_bytes,
                                   size_t* total_bytes) {
    if (free_bytes) *free_bytes = 0;
    if (total_bytes) *total_bytes = 0;
    if (!dev) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.device_memory_info)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.device_memory_info(dev->handle, free_bytes, total_bytes);
}

/* 持久化 grid 建议值（OPT-O03）：设备差异全部内化在本函数中，调用者只
 * 提供 block 大小。推导规则（与后端无关，只依赖通用 props 与内部校准）：
 *   每 CU 可驻留工作组数 = max_threads_per_cu / block_threads（向上取整，
 *   至少 1；max_threads_per_cu 未知时按 1 个工作组/CU 保守估计）
 *   grid = compute_units × 每 CU 工作组数
 * compute_units 未知（=0）时退回 1：宁可欠订也不超订——grid-stride 内核
 * 在欠订 grid 下语义仍正确，只是并行度低。OPT-A09 校准可用时，再以实测
 * 有效并行度推导的 grid 作为下界（修正 Vulkan 等后端的占位 compute_units）。 */
size_t ace_device_suggest_grid(ace_device_t dev, size_t block_threads) {
    if (!dev) return 1;
    if (block_threads == 0) block_threads = 256;
    ace_device_props_t p;
    if (ace_device_props(dev, &p) != ACE_OK) return 1;

    size_t grid = 1;
    if (p.compute_units > 0) {
        size_t blocks_per_cu = 1;
        if (p.max_threads_per_cu > 0) {
            blocks_per_cu = ((size_t)p.max_threads_per_cu + block_threads - 1) / block_threads;
            if (blocks_per_cu == 0) blocks_per_cu = 1;
        }
        grid = (size_t)p.compute_units * blocks_per_cu;
    }

    /* OPT-A09：通用属性里的 compute_units 在部分后端只是占位值（如 Vulkan
     * 无厂商扩展时恒为 1），直接用会导致持久化 grid 内核只起一个工作组。
     * 用内部校准得到的有效并行度对 grid 取下界修正；校准不可用时完全保持
     * 原有属性推导行为。 */
    ace_device_calibration_t cal;
    if (ace_device_calibration_get(dev, &cal) && cal.available &&
        cal.effective_threads > 0) {
        size_t cal_grid = (cal.effective_threads + block_threads - 1) / block_threads;
        if (cal_grid < 1) cal_grid = 1;
        if (cal_grid > grid) grid = cal_grid;
    }
    return grid > 0 ? grid : 1;
}

/* 内核是否含块级屏障/共享内存（与 CPU 后端同一判据，按内核模板缓存）。
 * 块级内核的 BSIZE 决定软件 SIMT 的 OpenMP team 规模，因此需要专门的
 * 启动几何策略；普通 1D 内核保持默认 256，不改变任何既有语义。 */
ACE_API int ace_kernel_needs_block(ace_kernel_t kernel) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return 0;
    if (tmpl->needs_block < 0) {
        tmpl->needs_block = (tmpl->src &&
            (strstr(tmpl->src, "BARRIER(") != NULL ||
             strstr(tmpl->src, "ACE_SHARED(") != NULL)) ? 1 : 0;
    }
    return tmpl->needs_block;
}

/* 设备无关的默认 1D 启动几何（OPT-O10/B16，内部机制）。
 *
 * 策略只依赖通用 ace_device_props_t，不出现厂商/后端名称：
 *  - 有硬件 subgroup（warp_size > 1）的 GPU：以 256 线程块为基准，按 wave
 *    宽度对齐并受 max_threads 与 max_threads_per_cu 约束；
 *  - CPU 软件 SIMT 的块级内核：块级屏障要求全部 BSIZE 逻辑线程同时在场，
 *    CPU 后端按块组并发执行（每组一个独立 BARRIER/共享内存上下文，组内
 *    线程数 = BSIZE），一个 OpenMP 团队承载多组。若团队超过硬件并发，
 *    超订阅会显著放大屏障风暴（实测 8 核 CPU 上 block=4/8/16/32/64/128/256
 *    串行团队分别约 330/401/478/556/641/715/805 ms/launch）。因此小规模
 *    输入按 compute_units 推导「约一半硬件并发」的 2 的幂块大小夹在
 *    [4,64]；输入规模足够大时改用 block=4 以铺满非 2 幂硬件并发；
 *  - 其它无 subgroup 上报的设备（warp_size <= 1，如某些 GPU 的 OpenCL ICD）
 *    只是缺少跨线程 shuffle 查询，并非软件 SIMT，保持 32 线程块（实测
 *    GTX 960M OpenCL 上 block=32 比 256 快约 2.1x）；
 *  - 最终夹在设备 max_threads 之内；调用者仍可通过 ace_launch_config_t
 *    显式指定任意 block（显式配置始终优先）。 */
/* 构造内部设备画像。读取（必要时首次探测并缓存）通用设备属性并做纯算术
 * 归一化；函数自身不持引擎锁，可在未持锁的宿主路径调用。若调用方已持
 * g_engine.mutex 或调优锁，必须先自行读取属性后再归一化，禁止在持锁路径
 * 调用本函数导致重入。失败返回 0 且 out 清零。 */
ACE_API int ace_device_profile_get(ace_device_t dev, ace_device_profile_t* out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!dev) return 0;
    ace_device_props_t p;
    if (ace_device_props(dev, &p) != ACE_OK) return 0;

    out->props = p;
    out->arch_tier = (unsigned int)ace_arch_tier_for(p.arch, p.compute_major, p.compute_minor);
    out->capabilities = (unsigned int)p.capabilities;
    out->wave = p.warp_size > 1 ? p.warp_size : 1;
    out->has_wave = out->wave > 1 ? 1 : 0;
    out->threads_per_cu = p.max_threads_per_cu > 0 ? (size_t)p.max_threads_per_cu : 0;
    out->resident_waves = (out->has_wave && out->threads_per_cu > 0)
                              ? out->threads_per_cu / out->wave : 0;

    size_t max_threads = p.max_threads > 0 ? p.max_threads : 256;
    if (out->threads_per_cu > 0 && out->threads_per_cu < max_threads)
        max_threads = out->threads_per_cu;
    out->thread_limit = max_threads > 0 ? max_threads : 1;

    out->shared_per_block = p.max_shared_memory;
    out->shared_per_cu = p.max_shared_memory_per_cu > 0
                             ? p.max_shared_memory_per_cu : p.max_shared_memory;
    out->shared_budget = p.max_shared_memory > 0
        ? (size_t)ACE_SHARED_POLICY_BUDGET(p.max_shared_memory, out->shared_per_cu,
                                           ACE_SHARED_POLICY_BLOCKS_PER_CU)
        : 0;
    out->is_cpu = p.type == ACE_DEVICE_CPU ? 1 : 0;
    out->valid = 1;
    return 1;
}

ACE_API ace_launch_config_t ace_device_auto_launch_1d(ace_device_t dev, ace_kernel_t kernel, size_t n) {
    size_t block = 256;
    ace_device_profile_t prof;
    int has_props = ace_device_profile_get(dev, &prof);
    const ace_device_props_t* p = &prof.props;
    int needs_block = has_props && ace_kernel_needs_block(kernel);

    if (has_props && needs_block && prof.is_cpu && p->compute_units > 0) {
        /* OPT-B19：CPU 块级调度支持块组并发（组数 = 硬件线程 / BSIZE）。
         * 小规模输入下启动团队本身的成本占主导，保持约一半硬件并发的
         * 2 的幂块大小以减少团队线程数；当每线程工作量足以摊薄启动成本
         * （n >= 物理核数 × 256）时改用 block=4，让 5 组×4 线程铺满
         * 20 核之类的非 2 幂硬件并发，同时把块内屏障缩到 4 线程，实测
         * 大规模块级内核较 block=16 快约 3 倍。 */
        size_t b = 4;
        while (b < 64 && b * 2 < (size_t)p->compute_units) b <<= 1;
        if (n >= (size_t)p->compute_units * 256u) b = 4;
        block = b;
    } else if (has_props && needs_block && !prof.has_wave) {
        block = 32;
    } else if (has_props && prof.has_wave) {
        /* 硬件 wave 设备：以 256 为基准，按 wave 宽度对齐并受单块上限与
         * 每 CU 可驻留线程上限约束（无实测占用率信息时选保守的 256，既
         * 保留既有 warp 归约行为又不会在低并发设备上超出单块资源）。 */
        size_t wave = prof.wave;
        size_t target = 256;
        if (p->max_threads > 0 && target > p->max_threads) target = p->max_threads;
        if (p->max_threads_per_cu > 0 && target > (size_t)p->max_threads_per_cu)
            target = (size_t)p->max_threads_per_cu;
        target = (target / wave) * wave;
        if (target == 0) target = wave;
        block = target;
    }
    if (has_props && p->max_threads > 0 && block > p->max_threads)
        block = p->max_threads;
    return ace_launch_1d(n, block);
}
