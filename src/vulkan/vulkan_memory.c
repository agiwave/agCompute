/**
 * @file vulkan_memory.c
 * @brief Vulkan backend memory management
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

static int vk_atomic_try_lock(volatile int* p) {
#ifdef _MSC_VER
    return _InterlockedCompareExchange((volatile long*)p, 1, 0) == 0;
#else
    int expected = 0;
    return __atomic_compare_exchange_n(p, &expected, 1, 0,
                                       __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
#endif
}

static void vk_atomic_unlock(volatile int* p) {
#ifdef _MSC_VER
    _InterlockedExchange((volatile long*)p, 0);
#else
    __atomic_store_n(p, 0, __ATOMIC_RELEASE);
#endif
}

uint32_t vk_find_memory_type(vk_device_t* dev, uint32_t filter, VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount; i++) {
        if ((filter & (1 << i)) && (dev->mem_props.memoryTypes[i].propertyFlags & props) == props)
            return i;
    }
    return 0;
}

/* 返回 -1 表示没有满足条件的内存类型（避免与索引 0 混淆） */
static int vk_find_memory_type_idx(vk_device_t* dev, uint32_t filter,
                                   VkMemoryPropertyFlags props) {
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount; i++) {
        if ((filter & (1u << i)) &&
            (dev->mem_props.memoryTypes[i].propertyFlags & props) == props)
            return (int)i;
    }
    return -1;
}

/* 同 vk_find_memory_type_idx，但要求该类型所在堆容量 >= min_heap（避免选到
 * 小容量 BAR 映射窗口）；min_heap=0 时等价于原函数。 */
static int vk_find_memory_type_idx_heap(vk_device_t* dev, uint32_t filter,
                                        VkMemoryPropertyFlags props, size_t min_heap) {
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount; i++) {
        if (!(filter & (1u << i))) continue;
        if ((dev->mem_props.memoryTypes[i].propertyFlags & props) != props) continue;
        size_t hs = dev->mem_props.memoryHeaps[
            dev->mem_props.memoryTypes[i].heapIndex].size;
        if (hs >= min_heap) return (int)i;
    }
    return -1;
}

/* 在满足属性的类型中选所在堆最大的一个（多 DEVICE_LOCAL 堆时优先大显存）。 */
static int vk_find_memory_type_best_heap(vk_device_t* dev, uint32_t filter,
                                         VkMemoryPropertyFlags props) {
    int best = -1;
    size_t best_sz = 0;
    for (uint32_t i = 0; i < dev->mem_props.memoryTypeCount; i++) {
        if (!(filter & (1u << i))) continue;
        if ((dev->mem_props.memoryTypes[i].propertyFlags & props) != props) continue;
        size_t hs = dev->mem_props.memoryHeaps[
            dev->mem_props.memoryTypes[i].heapIndex].size;
        if (best < 0 || hs > best_sz) { best = (int)i; best_sz = hs; }
    }
    return best;
}

/* ============================================================================
 * Staging / one-shot command helpers
 *
 * 离散 GPU 上设备本地内存通常不可映射，主机传输通过临时 host-visible 暂存
 * 缓冲 + vkCmdCopyBuffer 完成；提交后等待队列空闲，保证与同步内核启动一致的
 * 可见性。集成 GPU 若提供 HOST_VISIBLE|DEVICE_LOCAL|HOST_COHERENT 类型则仍走
 * 直接映射路径，无额外拷贝。
 * ============================================================================ */

/* 主机暂存内存的 flush/invalidate（仅非 HOST_COHERENT 内存需要）：
 * CPU 写入暂存缓冲后、队列拷贝前 flush；队列拷贝完成后、CPU 读取前 invalidate。
 * 用 offset=0 + VK_WHOLE_SIZE 覆盖整个分配，避免 nonCoherentAtomSize 对齐细节。 */
static void vk_stage_flush(vk_device_t* d, VkDeviceMemory mem, int coherent) {
    if (coherent || mem == VK_NULL_HANDLE) return;
    VkMappedMemoryRange r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = mem, .offset = 0, .size = VK_WHOLE_SIZE
    };
    vkFlushMappedMemoryRanges(d->device, 1, &r);
}
static void vk_stage_invalidate(vk_device_t* d, VkDeviceMemory mem, int coherent) {
    if (coherent || mem == VK_NULL_HANDLE) return;
    VkMappedMemoryRange r = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = mem, .offset = 0, .size = VK_WHOLE_SIZE
    };
    vkInvalidateMappedMemoryRanges(d->device, 1, &r);
}

static ace_error_t vk_create_host_staging(vk_device_t* d, size_t size,
                                          VkBuffer* out_buf, VkDeviceMemory* out_mem,
                                          void** out_map, int* out_coherent) {
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    *out_map = NULL;
    if (out_coherent) *out_coherent = 1;
    if (size == 0) return ACE_OK;

    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };
    if (vkCreateBuffer(d->device, &bi, NULL, out_buf) != VK_SUCCESS)
        return ACE_ERROR_MEM;

    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(d->device, *out_buf, &reqs);
    /* 暂存内存选择（机制性，覆盖各驱动暴露的合法组合）：
     *  - 首选 HOST_CACHED + HOST_COHERENT：CPU 读写都快且无需显式同步；
     *  - 其次 HOST_CACHED（非一致，配合 flush/invalidate）：部分集成 GPU 只把
     *    DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED 标为可缓存（不标 COHERENT），
     *    若退回非缓存的 write-combined 暂存，CPU 读取回传数据会慢一个数量级
     *    （实测 Intel ANV 0.18 GB/s vs 缓存 27 GB/s）；
     *  - 再退 HOST_COHERENT、最后任意 HOST_VISIBLE。 */
    int idx = vk_find_memory_type_idx(d, reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (idx < 0)
        idx = vk_find_memory_type_idx(d, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (idx < 0)
        idx = vk_find_memory_type_idx(d, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (idx < 0)
        idx = vk_find_memory_type_idx(d, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (idx < 0) {
        vkDestroyBuffer(d->device, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return ACE_ERROR_MEM;
    }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = reqs.size,
        .memoryTypeIndex = (uint32_t)idx
    };
    if (vkAllocateMemory(d->device, &ai, NULL, out_mem) != VK_SUCCESS) {
        vkDestroyBuffer(d->device, *out_buf, NULL);
        *out_buf = VK_NULL_HANDLE;
        return ACE_ERROR_MEM;
    }
    if (vkBindBufferMemory(d->device, *out_buf, *out_mem, 0) != VK_SUCCESS ||
        vkMapMemory(d->device, *out_mem, 0, size, 0, out_map) != VK_SUCCESS) {
        vkFreeMemory(d->device, *out_mem, NULL);
        vkDestroyBuffer(d->device, *out_buf, NULL);
        *out_mem = VK_NULL_HANDLE;
        *out_buf = VK_NULL_HANDLE;
        *out_map = NULL;
        return ACE_ERROR_MEM;
    }
    if (out_coherent)
        *out_coherent = (d->mem_props.memoryTypes[idx].propertyFlags &
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? 1 : 0;
    return ACE_OK;
}

static void vk_destroy_host_staging(vk_device_t* d, VkBuffer buf, VkDeviceMemory mem,
                                    void* map) {
    if (mem != VK_NULL_HANDLE) {
        if (map) vkUnmapMemory(d->device, mem);
        vkFreeMemory(d->device, mem, NULL);
    }
    if (buf != VK_NULL_HANDLE) vkDestroyBuffer(d->device, buf, NULL);
}

/* 获取暂存缓冲：优先复用设备级缓存（≤64MB），忙或过大时一次性分配。 */
static ace_error_t vk_stage_acquire(vk_device_t* d, size_t size,
                                    VkBuffer* out_buf, VkDeviceMemory* out_mem,
                                    void** out_map, int* out_pooled, int* out_coherent) {
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    *out_map = NULL;
    *out_pooled = 0;
    if (out_coherent) *out_coherent = 1;
    if (size == 0) return ACE_OK;
    if (size <= (size_t)64 * 1024 * 1024 && vk_atomic_try_lock(&d->stage_busy)) {
        if (d->stage_cap < size) {
            if (d->stage_mem != VK_NULL_HANDLE) {
                if (d->stage_map) vkUnmapMemory(d->device, d->stage_mem);
                vkFreeMemory(d->device, d->stage_mem, NULL);
            }
            if (d->stage_buf != VK_NULL_HANDLE)
                vkDestroyBuffer(d->device, d->stage_buf, NULL);
            d->stage_buf = VK_NULL_HANDLE;
            d->stage_mem = VK_NULL_HANDLE;
            d->stage_map = NULL;
            d->stage_cap = 0;
            int coh = 1;
            ace_error_t err = vk_create_host_staging(d, size, &d->stage_buf,
                                                     &d->stage_mem, &d->stage_map, &coh);
            if (err != ACE_OK) {
                vk_atomic_unlock(&d->stage_busy);
                return err;
            }
            d->stage_cap = size;
            d->stage_coherent = coh;
        }
        *out_buf = d->stage_buf;
        *out_mem = d->stage_mem;
        *out_map = d->stage_map;
        *out_pooled = 1;
        if (out_coherent) *out_coherent = d->stage_coherent;
        return ACE_OK;
    }
    return vk_create_host_staging(d, size, out_buf, out_mem, out_map, out_coherent);
}

static void vk_stage_release(vk_device_t* d, VkBuffer buf, VkDeviceMemory mem,
                             void* map, int pooled) {
    if (pooled) {
        vk_atomic_unlock(&d->stage_busy);
    } else {
        vk_destroy_host_staging(d, buf, mem, map);
    }
}

/* 同步传输命令缓冲：优先复用设备级缓存（原子忙标志，忙时退化为一次性池）。 */
static ace_error_t vk_cmd_begin(vk_device_t* d, VkCommandPool* pool,
                                VkCommandBuffer* cmd, int* pooled) {
    *pool = VK_NULL_HANDLE;
    *cmd = VK_NULL_HANDLE;
    *pooled = 0;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    if (vk_atomic_try_lock(&d->cmd_busy)) {
        if (!d->mem_cmd_pool) {
            VkCommandPoolCreateInfo pi = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                .queueFamilyIndex = d->queue_family,
                .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                         VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
            };
            if (vkCreateCommandPool(d->device, &pi, NULL, &d->mem_cmd_pool) != VK_SUCCESS) {
                vk_atomic_unlock(&d->cmd_busy);
                return ACE_ERROR_DEVICE;
            }
            VkCommandBufferAllocateInfo ai = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = d->mem_cmd_pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1
            };
            if (vkAllocateCommandBuffers(d->device, &ai, &d->mem_cmd) != VK_SUCCESS) {
                vkDestroyCommandPool(d->device, d->mem_cmd_pool, NULL);
                d->mem_cmd_pool = VK_NULL_HANDLE;
                d->mem_cmd = VK_NULL_HANDLE;
                vk_atomic_unlock(&d->cmd_busy);
                return ACE_ERROR_DEVICE;
            }
        }
        if (vkResetCommandBuffer(d->mem_cmd, 0) == VK_SUCCESS &&
            vkBeginCommandBuffer(d->mem_cmd, &bi) == VK_SUCCESS) {
            *pool = d->mem_cmd_pool;
            *cmd = d->mem_cmd;
            *pooled = 1;
            return ACE_OK;
        }
        vk_atomic_unlock(&d->cmd_busy);
        return ACE_ERROR_LAUNCH;
    }

    VkCommandPoolCreateInfo pi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = d->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT
    };
    if (vkCreateCommandPool(d->device, &pi, NULL, pool) != VK_SUCCESS)
        return ACE_ERROR_DEVICE;
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = *pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    if (vkAllocateCommandBuffers(d->device, &ai, cmd) != VK_SUCCESS) {
        vkDestroyCommandPool(d->device, *pool, NULL);
        *pool = VK_NULL_HANDLE;
        return ACE_ERROR_DEVICE;
    }
    if (vkBeginCommandBuffer(*cmd, &bi) != VK_SUCCESS) {
        vkFreeCommandBuffers(d->device, *pool, 1, cmd);
        vkDestroyCommandPool(d->device, *pool, NULL);
        *pool = VK_NULL_HANDLE;
        *cmd = VK_NULL_HANDLE;
        return ACE_ERROR_LAUNCH;
    }
    return ACE_OK;
}

static ace_error_t vk_cmd_end_submit(vk_device_t* d, VkCommandPool pool,
                                     VkCommandBuffer cmd, int pooled) {
    ace_error_t err = ACE_OK;
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        err = ACE_ERROR_LAUNCH;
    } else {
        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd
        };
        VkResult r = vkQueueSubmit(d->queue, 1, &si, VK_NULL_HANDLE);
        if (r == VK_SUCCESS) r = vkQueueWaitIdle(d->queue);
        if (r != VK_SUCCESS) err = ACE_ERROR_LAUNCH;
    }
    if (pooled) {
        vk_atomic_unlock(&d->cmd_busy);
    } else {
        vkFreeCommandBuffers(d->device, pool, 1, &cmd);
        vkDestroyCommandPool(d->device, pool, NULL);
    }
    return err;
}

static ace_error_t vk_copy_regions_sync(vk_device_t* d, VkBuffer src, VkBuffer dst,
                                        const VkBufferCopy* regions, uint32_t count) {
    if (count == 0) return ACE_OK;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    int pooled = 0;
    ace_error_t err = vk_cmd_begin(d, &pool, &cmd, &pooled);
    if (err != ACE_OK) return err;
    vkCmdCopyBuffer(cmd, src, dst, count, regions);
    return vk_cmd_end_submit(d, pool, cmd, pooled);
}

static ace_error_t vk_fill_sync(vk_device_t* d, VkBuffer dst, size_t offset, size_t size,
                                uint32_t pattern) {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    int pooled = 0;
    ace_error_t err = vk_cmd_begin(d, &pool, &cmd, &pooled);
    if (err != ACE_OK) return err;
    vkCmdFillBuffer(cmd, dst, (VkDeviceSize)offset, (VkDeviceSize)size, pattern);
    return vk_cmd_end_submit(d, pool, cmd, pooled);
}

/* 主机缓冲 -> 设备缓冲（支持偏移） */
static ace_error_t vk_host_to_device(vk_device_t* d, vk_buffer_t* buf, size_t offset,
                                     const void* src, size_t size) {
    if (size == 0) return ACE_OK;
    if (buf->host_visible) {
        if (buf->mapped) {
            memcpy((unsigned char*)buf->mapped + offset, src, size);
            return ACE_OK;
        }
        void* map = NULL;
        if (vkMapMemory(d->device, buf->memory, 0, buf->size, 0, &map) != VK_SUCCESS || !map)
            return ACE_ERROR_MEM;
        memcpy((unsigned char*)map + offset, src, size);
        vkUnmapMemory(d->device, buf->memory);
        return ACE_OK;
    }
    VkBuffer sb;
    VkDeviceMemory sm;
    void* map;
    int pooled = 0, coherent = 1;
    ace_error_t err = vk_stage_acquire(d, size, &sb, &sm, &map, &pooled, &coherent);
    if (err != ACE_OK) return err;
    memcpy(map, src, size);
    vk_stage_flush(d, sm, coherent);
    VkBufferCopy region = { .srcOffset = 0, .dstOffset = (VkDeviceSize)offset,
                            .size = (VkDeviceSize)size };
    err = vk_copy_regions_sync(d, sb, buf->buffer, &region, 1);
    vk_stage_release(d, sb, sm, map, pooled);
    return err;
}

/* 设备缓冲 -> 主机缓冲（支持偏移） */
static ace_error_t vk_device_to_host(vk_device_t* d, vk_buffer_t* buf, size_t offset,
                                     void* dst, size_t size) {
    if (size == 0) return ACE_OK;
    if (buf->host_visible) {
        if (buf->mapped && buf->host_cached) {
            memcpy(dst, (const unsigned char*)buf->mapped + offset, size);
            return ACE_OK;
        }
        /* 未缓存（write-combined）的 host-visible 内存直接 CPU 读取极慢：
         * 经缓存的暂存缓冲 + 队列拷贝回读。 */
        VkBuffer sb;
        VkDeviceMemory sm;
        void* map;
        int pooled = 0, coherent = 1;
        ace_error_t err = vk_stage_acquire(d, size, &sb, &sm, &map, &pooled, &coherent);
        if (err != ACE_OK) return err;
        VkBufferCopy region = { .srcOffset = (VkDeviceSize)offset, .dstOffset = 0,
                                .size = (VkDeviceSize)size };
        err = vk_copy_regions_sync(d, buf->buffer, sb, &region, 1);
        if (err == ACE_OK) {
            vk_stage_invalidate(d, sm, coherent);
            memcpy(dst, map, size);
        }
        vk_stage_release(d, sb, sm, map, pooled);
        return err;
    }
    VkBuffer sb;
    VkDeviceMemory sm;
    void* map;
    int pooled = 0, coherent = 1;
    ace_error_t err = vk_stage_acquire(d, size, &sb, &sm, &map, &pooled, &coherent);
    if (err != ACE_OK) return err;
    VkBufferCopy region = { .srcOffset = (VkDeviceSize)offset, .dstOffset = 0,
                            .size = (VkDeviceSize)size };
    err = vk_copy_regions_sync(d, buf->buffer, sb, &region, 1);
    if (err == ACE_OK) {
        vk_stage_invalidate(d, sm, coherent);
        memcpy(dst, map, size);
    }
    vk_stage_release(d, sb, sm, map, pooled);
    return err;
}

/* ============================================================================
 * Public memory operations
 * ============================================================================ */

ace_error_t vk_mem_alloc(void* dev, size_t size, void** ptr) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;

    VkBufferCreateInfo buf_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    vk_buffer_t* buf = (vk_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;
    buf->dev = d->dev;
    buf->size = size;

    if (vkCreateBuffer(d->dev->device, &buf_info, NULL, &buf->buffer) != VK_SUCCESS) {
        free(buf);
        return ACE_ERROR_MEM;
    }

    VkMemoryRequirements reqs;
    vkGetBufferMemoryRequirements(d->dev->device, buf->buffer, &reqs);

    /* 内存类型选择（内部自动决策，调用者无感）：
     * 1) 可映射且属于真实显存堆的 DEVICE_LOCAL|HOST_VISIBLE(±CACHED|COHERENT)：
     *    集成 GPU（UMA）全部显存都可映射，直连 CPU 读写免拷贝（延迟最低）；
     * 2) 其余情况一律选容量最大的纯 DEVICE_LOCAL 堆：离散 GPU 的显存，
     *    主机传输走暂存拷贝（OPT-M13）。仅当可映射的 device-local 堆容量
     *    达到最大本地堆的一半时才走 1)，避免把常规缓冲分配到显卡暴露的
     *    小容量 BAR 映射窗口（例如 256MB）导致大缓冲分配失败或落错堆；
     * 3) HOST_VISIBLE 兜底（无 DEVICE_LOCAL 类型时）。 */
    size_t max_local = 0;
    for (uint32_t i = 0; i < d->dev->mem_props.memoryTypeCount; i++) {
        if (d->dev->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            size_t hs = d->dev->mem_props.memoryHeaps[
                d->dev->mem_props.memoryTypes[i].heapIndex].size;
            if (hs > max_local) max_local = hs;
        }
    }
    size_t direct_min_heap = max_local / 2;
    int host_visible = 1;
    int idx = vk_find_memory_type_idx_heap(d->dev, reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        direct_min_heap);
    if (idx < 0)
        idx = vk_find_memory_type_idx_heap(d->dev, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, direct_min_heap);
    if (idx < 0)
        idx = vk_find_memory_type_idx_heap(d->dev, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT, direct_min_heap);
    if (idx < 0) {
        idx = vk_find_memory_type_best_heap(d->dev, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (idx >= 0) host_visible = 0;
    }
    if (idx < 0) {
        idx = vk_find_memory_type_idx(d->dev, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (idx < 0) {
        idx = vk_find_memory_type_idx(d->dev, reqs.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (idx < 0) {
        vkDestroyBuffer(d->dev->device, buf->buffer, NULL);
        free(buf);
        return ACE_ERROR_MEM;
    }

    VkMemoryAllocateInfo alloc_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = reqs.size,
        .memoryTypeIndex = (uint32_t)idx
    };
    if (vkAllocateMemory(d->dev->device, &alloc_info, NULL, &buf->memory) != VK_SUCCESS ||
        vkBindBufferMemory(d->dev->device, buf->buffer, buf->memory, 0) != VK_SUCCESS) {
        if (buf->memory) vkFreeMemory(d->dev->device, buf->memory, NULL);
        vkDestroyBuffer(d->dev->device, buf->buffer, NULL);
        free(buf);
        return ACE_ERROR_MEM;
    }

    buf->host_visible = host_visible;
    buf->host_cached = (d->dev->mem_props.memoryTypes[idx].propertyFlags &
                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0;
    if (host_visible) {
        /* 映射一次：host-visible 内存的写入（及缓存型内存的读取）退化为 memcpy。 */
        if (vkMapMemory(d->dev->device, buf->memory, 0, size, 0, &buf->mapped) != VK_SUCCESS)
            buf->mapped = NULL;
    }

    *ptr = buf;
    return ACE_OK;
}

void vk_mem_free(void* dev, void* ptr) {
    (void)dev;
    if (!ptr) return;

    /* Single buffer type: no casting, no out-of-bounds sentinel probe.
     * `is_managed` and `staging` are real fields of vk_buffer_t. */
    vk_buffer_t* buf = (vk_buffer_t*)ptr;

    if (buf->mapped) vkUnmapMemory(buf->dev->device, buf->memory);
    /* managed 缓冲的 staging 与 buffer 别名同一 VkBuffer，避免重复销毁 */
    if (buf->staging && buf->staging != buf->buffer)
        vkDestroyBuffer(buf->dev->device, buf->staging, NULL);
    if (buf->buffer) vkDestroyBuffer(buf->dev->device, buf->buffer, NULL);
    if (buf->memory) vkFreeMemory(buf->dev->device, buf->memory, NULL);
    free(buf);
}

ace_error_t vk_mem_write(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t size) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_buffer_t* buf = (vk_buffer_t*)dst;
    if (!d || !d->dev || !buf || !buf->dev) return ACE_ERROR_DEVICE;
    return vk_host_to_device(buf->dev, buf, dst_offset, src, size);
}

ace_error_t vk_mem_read(void* dev, void* dst, const void* src,
                        size_t src_offset, size_t size) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_buffer_t* buf = (vk_buffer_t*)src;
    if (!d || !d->dev || !buf || !buf->dev) return ACE_ERROR_DEVICE;
    return vk_device_to_host(buf->dev, buf, src_offset, dst, size);
}

ace_error_t vk_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_buffer_t* buf = (vk_buffer_t*)dst;
    if (!d || !d->dev || !buf || !buf->dev) return ACE_ERROR_DEVICE;
    if (size == 0) return ACE_OK;

    if (buf->host_visible) {
        if (buf->mapped) {
            memset((unsigned char*)buf->mapped + offset, value, size);
            return ACE_OK;
        }
        void* map = NULL;
        if (vkMapMemory(d->dev->device, buf->memory, 0, buf->size, 0, &map) != VK_SUCCESS || !map)
            return ACE_ERROR_MEM;
        memset((unsigned char*)map + offset, value, size);
        vkUnmapMemory(d->dev->device, buf->memory);
        return ACE_OK;
    }
    /* 设备本地：4 字节对齐时用 vkCmdFillBuffer 直接填充，否则经暂存缓冲。 */
    if ((offset % 4) == 0 && (size % 4) == 0) {
        uint32_t pattern = (uint32_t)(unsigned char)value * 0x01010101u;
        return vk_fill_sync(buf->dev, buf->buffer, offset, size, pattern);
    }
    VkBuffer sb;
    VkDeviceMemory sm;
    void* map;
    int pooled = 0, coherent = 1;
    ace_error_t err = vk_stage_acquire(buf->dev, size, &sb, &sm, &map, &pooled, &coherent);
    if (err != ACE_OK) return err;
    memset(map, value, size);
    vk_stage_flush(buf->dev, sm, coherent);
    VkBufferCopy region = { .srcOffset = 0, .dstOffset = (VkDeviceSize)offset,
                            .size = (VkDeviceSize)size };
    err = vk_copy_regions_sync(buf->dev, sb, buf->buffer, &region, 1);
    vk_stage_release(buf->dev, sb, sm, map, pooled);
    return err;
}

ace_error_t vk_mem_copy(void* dev, void* dst, const void* src,
                        size_t dst_offset, size_t src_offset, size_t size) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_buffer_t* dbuf = (vk_buffer_t*)dst;
    vk_buffer_t* sbuf = (vk_buffer_t*)src;
    if (!d || !d->dev || !dbuf || !sbuf || !dbuf->dev || !sbuf->dev) return ACE_ERROR_DEVICE;
    if (size == 0) return ACE_OK;

    if (dbuf->host_visible && sbuf->host_visible && dbuf->host_cached && sbuf->host_cached &&
        dbuf->mapped && sbuf->mapped) {
        memcpy((unsigned char*)dbuf->mapped + dst_offset,
               (const unsigned char*)sbuf->mapped + src_offset, size);
        return ACE_OK;
    }
    if (dbuf->dev != sbuf->dev) return ACE_ERROR_NOT_SUPPORTED;
    vk_device_t* vd = dbuf->dev;
    if ((dst_offset % 4) == 0 && (src_offset % 4) == 0 && (size % 4) == 0) {
        VkBufferCopy region = { .srcOffset = (VkDeviceSize)src_offset,
                                .dstOffset = (VkDeviceSize)dst_offset,
                                .size = (VkDeviceSize)size };
        return vk_copy_regions_sync(vd, sbuf->buffer, dbuf->buffer, &region, 1);
    }
    /* 非 4 字节对齐区域：经主机临时缓冲中转 */
    void* tmp = malloc(size);
    if (!tmp) return ACE_ERROR_MEM;
    ace_error_t err = vk_device_to_host(vd, sbuf, src_offset, tmp, size);
    if (err == ACE_OK) err = vk_host_to_device(vd, dbuf, dst_offset, tmp, size);
    free(tmp);
    return err;
}

ace_error_t vk_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                           const void* src, size_t src_offset, size_t src_pitch,
                           size_t width, size_t height) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    vk_buffer_t* dbuf = (vk_buffer_t*)dst;
    vk_buffer_t* sbuf = (vk_buffer_t*)src;
    if (!d || !d->dev || !dbuf || !sbuf || !dbuf->dev || !sbuf->dev) return ACE_ERROR_DEVICE;
    if (width == 0 || height == 0) return ACE_OK;

    if (dbuf->host_visible && sbuf->host_visible && dbuf->host_cached && sbuf->host_cached &&
        dbuf->mapped && sbuf->mapped) {
        for (size_t r = 0; r < height; r++) {
            memcpy((unsigned char*)dbuf->mapped + dst_offset + r * dst_pitch,
                   (const unsigned char*)sbuf->mapped + src_offset + r * src_pitch, width);
        }
        return ACE_OK;
    }
    if (dbuf->dev != sbuf->dev) return ACE_ERROR_NOT_SUPPORTED;
    vk_device_t* vd = dbuf->dev;
    void* tmp = malloc(width);
    if (!tmp) return ACE_ERROR_MEM;
    ace_error_t err = ACE_OK;
    for (size_t r = 0; r < height; r++) {
        err = vk_device_to_host(vd, sbuf, src_offset + r * src_pitch, tmp, width);
        if (err != ACE_OK) break;
        err = vk_host_to_device(vd, dbuf, dst_offset + r * dst_pitch, tmp, width);
        if (err != ACE_OK) break;
    }
    free(tmp);
    return err;
}

ace_error_t vk_finish(void* dev) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !d->dev->queue) return ACE_ERROR_DEVICE;
    return (vkQueueWaitIdle(d->dev->queue) == VK_SUCCESS) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* VULKAN_AVAILABLE */
