/**
 * @file engine_shared.c
 * @brief 宿主侧共享内存自适应规划（与内核 ACE_SHARED_ELEMS 同源公式）
 */
#include "engine_internal.h"
#include <stdio.h>

ace_error_t ace_shared_plan_1d(ace_device_t dev, ace_kernel_t kernel,
                               size_t n, size_t bytes_per_item,
                               size_t max_items, ace_shared_plan_t* plan) {
    if (!dev || !plan) return ACE_ERROR_INVALID;
    if (bytes_per_item == 0) return ACE_ERROR_INVALID;

    ace_device_props_t p;
    ace_error_t err = ace_device_props(dev, &p);
    if (err != ACE_OK) return err;

    size_t max_shared = p.max_shared_memory ? (size_t)p.max_shared_memory : 32768u;
    /* per_cu 仅当严格大于单块上限时才有意义（CUDA/HIP 报告每 SM 总量）；
     * OpenCL/Vulkan/CPU 常把 per_cu 报成与单块上限相同，不能据此折半。 */
    size_t per_cu = p.max_shared_memory_per_cu ? (size_t)p.max_shared_memory_per_cu : max_shared;
    size_t budget = ACE_SHARED_POLICY_BUDGET(max_shared, per_cu,
                                             ACE_SHARED_POLICY_BLOCKS_PER_CU);
    if (bytes_per_item > budget) {
        fprintf(stderr,
                "[ACE] shared_plan_1d: bytes_per_item=%zu exceeds device shared budget=%zu "
                "(max_shared=%zu, per_cu=%zu); split the kernel into tiles\n",
                bytes_per_item, budget, max_shared, per_cu);
        return ACE_ERROR_NOT_SUPPORTED;
    }

    size_t elems = ACE_SHARED_POLICY_ELEMS(budget, bytes_per_item, max_items);
    ace_launch_config_t cfg = kernel ? ace_device_auto_launch_1d(dev, kernel, n)
                                     : ace_launch_1d(n, 256);
    size_t block = cfg.block[0] * cfg.block[1] * cfg.block[2];
    if (block == 0) block = 256;
    size_t grid = (n + block - 1) / block;
    if (grid == 0) grid = 1;
    cfg.grid[0] = grid;
    cfg.grid[1] = 1;
    cfg.grid[2] = 1;

    plan->tile_elems = elems;
    plan->budget_bytes = budget;
    plan->block = block;
    plan->grid = grid;
    plan->cfg = cfg;
    return ACE_OK;
}
