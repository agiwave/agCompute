/**
 * @file vulkan_wait.c
 * @brief Vulkan 同步等待辅助
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

static double vk_now_us(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000000.0 + (double)ts.tv_nsec / 1000.0;
#endif
}

int vk_wait_fence_fast(VkDevice device, VkFence fence) {
    /* 阻塞式 vkWaitForFences 在部分驱动（NVIDIA Linux 等）上单次等待开销
     * 可达 15–25 µs，对小内核的同步启动与事件同步占比很高；vkGetFenceStatus
     * 轮询单次只需几十纳秒。这里先限时轮询短时间，超时后再退回阻塞等待：
     *  - 已完成或很快完成的工作（解码小算子、空内核）避免驱动休眠唤醒延迟；
     *  - 长内核不会无限占用 CPU（预算用尽即转入阻塞等待）。 */
    const double budget_us = 40.0;
    double start = vk_now_us();
    for (;;) {
        VkResult r = vkGetFenceStatus(device, fence);
        if (r == VK_SUCCESS) return 1;
        if (r != VK_NOT_READY) return 0;
        if (vk_now_us() - start >= budget_us) break;
    }
    return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

#endif /* VULKAN_AVAILABLE */
