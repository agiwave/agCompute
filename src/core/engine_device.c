/**
 * @file engine_device.c
 * @brief Device management API
 */
#include "engine_internal.h"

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
    if (dev->backend && dev->backend->ops.device_release) {
        dev->backend->ops.device_release(dev->handle);
    }
    free(dev);
}

ace_error_t ace_device_props(ace_device_t dev, ace_device_props_t* props) {
    if (!dev || !props) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.device_props) return ACE_ERROR_BACKEND;
    return dev->backend->ops.device_props(dev->handle, props);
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
 * 提供 block 大小。推导规则（与后端无关，只依赖通用 props）：
 *   每 CU 可驻留工作组数 = max_threads_per_cu / block_threads（向上取整，
 *   至少 1；max_threads_per_cu 未知时按 1 个工作组/CU 保守估计）
 *   grid = compute_units × 每 CU 工作组数
 * compute_units 未知（=0）时退回 1：宁可欠订也不超订——grid-stride 内核
 * 在欠订 grid 下语义仍正确，只是并行度低。 */
size_t ace_device_suggest_grid(ace_device_t dev, size_t block_threads) {
    if (!dev) return 1;
    if (block_threads == 0) block_threads = 256;
    ace_device_props_t p;
    if (ace_device_props(dev, &p) != ACE_OK) return 1;
    if (p.compute_units <= 0) return 1;

    size_t blocks_per_cu = 1;
    if (p.max_threads_per_cu > 0) {
        blocks_per_cu = ((size_t)p.max_threads_per_cu + block_threads - 1) / block_threads;
        if (blocks_per_cu == 0) blocks_per_cu = 1;
    }
    size_t grid = (size_t)p.compute_units * blocks_per_cu;
    return grid > 0 ? grid : 1;
}

/* 内核是否含块级屏障/共享内存（与 CPU 后端同一判据，按内核模板缓存）。
 * 块级内核的 BSIZE 决定软件 SIMT 的 OpenMP team 规模，因此需要专门的
 * 启动几何策略；普通 1D 内核保持默认 256，不改变任何既有语义。 */
int ace_kernel_needs_block(ace_kernel_t kernel) {
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return 0;
    if (tmpl->needs_block < 0) {
        tmpl->needs_block = (tmpl->src &&
            (strstr(tmpl->src, "BARRIER(") != NULL ||
             strstr(tmpl->src, "ACE_SHARED(") != NULL)) ? 1 : 0;
    }
    return tmpl->needs_block;
}

/* 设备无关的默认 1D 启动几何（OPT-O02/B16，内部机制）。
 *
 * 策略只依赖通用 ace_device_props_t，不出现厂商/后端名称：
 *  - 有硬件 subgroup（warp_size > 1）的 GPU：保持 256 线程块，避免
 *    改变既有 warp 级归约/占用率行为；
 *  - 无跨线程 shuffle 的软件 SIMT 设备（warp_size <= 1，如 CPU）：
 *    块级屏障要求全部 BSIZE 逻辑线程同时在场，OpenMP team 规模 = BSIZE。
 *    固定 256 线程在少量核心上造成严重的屏障风暴（实测 8 核 CPU 上
 *    256 线程块比 32 线程块慢约 1.8x）。按 compute_units 推导 team 上限
 *    （4×compute_units，2 的幂，夹在 [32,64]），既保证常见 32/64 线程
 *    块级归约模式语义不变，又把同时参与屏障的线程数控制在硬件并发附近。
 *  - 最终夹在设备 max_threads 之内；调用者仍可通过 ace_launch_config_t
 *    显式指定任意 block（显式配置始终优先）。 */
ace_launch_config_t ace_device_auto_launch_1d(ace_device_t dev, ace_kernel_t kernel, size_t n) {
    size_t block = 256;
    ace_device_props_t p;
    int has_props = dev && (ace_device_props(dev, &p) == ACE_OK);

    if (has_props && p.warp_size <= 1 && p.compute_units > 0 &&
        ace_kernel_needs_block(kernel)) {
        size_t target = (size_t)p.compute_units * 4;
        size_t b = 16;
        while (b < target && b < 64) b <<= 1;
        if (b < 32) b = 32;
        block = b;
    }
    if (has_props && p.max_threads > 0 && block > p.max_threads)
        block = p.max_threads;
    return ace_launch_1d(n, block);
}
