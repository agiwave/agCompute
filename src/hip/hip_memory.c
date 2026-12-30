/**
 * @file hip_memory.c
 * @brief HIP backend memory management
 */
#include "hip_backend.h"

#ifdef HIP_AVAILABLE

#include <stdlib.h>

ace_error_t hip_mem_alloc(void* dev, size_t size, void** ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;

    hipSetDevice(d->device_id);

    hip_buffer_t* buf = (hip_buffer_t*)calloc(1, sizeof(*buf));
    if (!buf) return ACE_ERROR_MEM;

    if (hipMalloc(&buf->ptr, size) != hipSuccess) {
        free(buf);
        return ACE_ERROR_MEM;
    }

    buf->size = size;
    buf->owned = 1;
    *ptr = buf;
    return ACE_OK;
}

void hip_mem_free(void* dev, void* ptr) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)ptr;
    if (d) hipSetDevice(d->device_id);
    if (buf) {
        if (buf->ptr && buf->owned) {
            if (buf->async_alloc) {
                hipFreeAsync(buf->ptr, (hipStream_t)0);
            } else {
                hipFree(buf->ptr);
            }
        }
        free(buf);
    }
}

ace_error_t hip_mem_write(void* dev, void* dst, const void* src,
                          size_t dst_offset, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)dst;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy((char*)buf->ptr + dst_offset, src, size, hipMemcpyHostToDevice) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t hip_mem_read(void* dev, void* dst, const void* src,
                         size_t src_offset, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)src;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy(dst, (char*)buf->ptr + src_offset, size, hipMemcpyDeviceToHost) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t hip_mem_copy(void* dev, void* dst, const void* src,
                         size_t dst_offset, size_t src_offset, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* dbuf = (hip_buffer_t*)dst;
    hip_buffer_t* sbuf = (hip_buffer_t*)src;
    if (!d || !dbuf || !sbuf || !dbuf->ptr || !sbuf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy((unsigned char*)dbuf->ptr + dst_offset,
                      (const unsigned char*)sbuf->ptr + src_offset,
                      size, hipMemcpyDeviceToDevice) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t hip_mem_memset(void* dev, void* dst, size_t offset, int value, size_t size) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* buf = (hip_buffer_t*)dst;
    if (!d) return ACE_ERROR_DEVICE;
    if (!buf || !buf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    if (hipMemset((unsigned char*)buf->ptr + offset, value, size) != hipSuccess)
        return ACE_ERROR_IO;
    /* ROCm 的 hipMemset 在首次调用（驱动初始化）后对主机异步返回，工作排在默认流
     * (stream 0) 上。ace_stream_create 使用 hipStreamNonBlocking 用户流，与默认流
     * 无隐式同步——若调用方在"同步"memset 后立即向用户流派发依赖数据的工作
     * （如 test_memory 的 async memset），会与默认流上尚未完成的 memset 竞态。
     * CUDA 侧 cuMemsetD8 真阻塞，构成设备不一致。此处显式等待默认流，恢复
     * "同步内存操作返回即数据就绪"的主机阻塞契约（对使用者屏蔽设备差异）。
     * 实测 hipStreamSynchronize(0) 能完整等待默认流上的异步工作。 */
    if (hipStreamSynchronize((hipStream_t)0) != hipSuccess)
        return ACE_ERROR_IO;
    return ACE_OK;
}

ace_error_t hip_mem_copy_2d(void* dev, void* dst, size_t dst_offset, size_t dst_pitch,
                            const void* src, size_t src_offset, size_t src_pitch,
                            size_t width, size_t height) {
    hip_device_t* d = (hip_device_t*)dev;
    hip_buffer_t* dbuf = (hip_buffer_t*)dst;
    hip_buffer_t* sbuf = (hip_buffer_t*)src;
    if (!d || !dbuf || !sbuf || !dbuf->ptr || !sbuf->ptr) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipMemcpy2D((unsigned char*)dbuf->ptr + dst_offset, dst_pitch,
                        (const unsigned char*)sbuf->ptr + src_offset, src_pitch,
                        width, height, hipMemcpyDeviceToDevice) == hipSuccess)
        ? ACE_OK : ACE_ERROR_IO;
}

ace_error_t hip_finish(void* dev) {
    hip_device_t* d = (hip_device_t*)dev;
    if (!d) return ACE_ERROR_DEVICE;
    hipSetDevice(d->device_id);
    return (hipDeviceSynchronize() == hipSuccess) ? ACE_OK : ACE_ERROR_LAUNCH;
}

#endif /* HIP_AVAILABLE */
