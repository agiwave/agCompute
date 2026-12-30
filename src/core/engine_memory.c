/**
 * @file engine_memory.c
 * @brief Memory management API
 */
#include "engine_internal.h"

#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define ACE_STG_THREAD_LOCAL __declspec(thread)
#else
#define ACE_STG_THREAD_LOCAL __thread
#endif
#define ACE_STG_MAX_KEEP (64u * 1024u * 1024u)

static ACE_STG_THREAD_LOCAL unsigned char* g_host_staging = NULL;
static ACE_STG_THREAD_LOCAL size_t g_host_staging_cap = 0;

/* OPT-M09：内部设备缓冲复用池。
 * CUDA/Vulkan 的原生显存分配+释放约 0.5~0.6 ms/次，而推理/测试中大量
 * 临时缓冲反复按相同尺寸分配释放。核心层按 (device, size) 缓存常规
 * ace_buffer_alloc 的原生缓冲，best-fit 复用并在设备释放 / ace_cleanup
 * 时统一归还后端。上限与 ace_host_staging 一致（每设备 64 MB / 128 项），
 * 避免无界占用显存；Managed/Async/Wrap 路径不进入本池，语义不变。 */
#define ACE_BUF_POOL_MAX_ENTRIES     128
#define ACE_BUF_POOL_MAX_ENTRY_BYTES (16u * 1024u * 1024u)
#define ACE_BUF_POOL_MAX_DEV_BYTES   (64u * 1024u * 1024u)

typedef struct {
    ace_device_t dev;
    void* ptr;
    size_t size;
} ace_buf_pool_entry_t;

static ace_buf_pool_entry_t g_buf_pool[ACE_BUF_POOL_MAX_ENTRIES];
static int g_buf_pool_count = 0;

/* 仅用于 A/B 回归诊断的内部开关：ACE_BUFFER_POOL=0 关闭复用池。 */
static int ace_buf_pool_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("ACE_BUFFER_POOL");
        cached = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return cached;
}

static void* ace_buf_pool_take(ace_device_t dev, size_t size) {
    if (!ace_buf_pool_enabled()) return NULL;
    int best = -1;
    engine_lock();
    for (int i = 0; i < g_buf_pool_count; i++) {
        if (g_buf_pool[i].dev == dev && g_buf_pool[i].size >= size &&
            (best < 0 || g_buf_pool[i].size < g_buf_pool[best].size)) {
            best = i;
        }
    }
    void* ptr = NULL;
    if (best >= 0) {
        ptr = g_buf_pool[best].ptr;
        if (best != g_buf_pool_count - 1)
            g_buf_pool[best] = g_buf_pool[g_buf_pool_count - 1];
        g_buf_pool_count--;
    }
    engine_unlock();
    return ptr;
}

static int ace_buf_pool_put(ace_device_t dev, void* ptr, size_t size) {
    if (!ace_buf_pool_enabled()) return 0;
    if (!ptr || size == 0 || size > ACE_BUF_POOL_MAX_ENTRY_BYTES) return 0;
    engine_lock();
    size_t used = 0;
    for (int i = 0; i < g_buf_pool_count; i++) {
        if (g_buf_pool[i].dev == dev) used += g_buf_pool[i].size;
    }
    int ok = (g_buf_pool_count < ACE_BUF_POOL_MAX_ENTRIES &&
              used <= ACE_BUF_POOL_MAX_DEV_BYTES - size);
    if (ok) {
        g_buf_pool[g_buf_pool_count].dev = dev;
        g_buf_pool[g_buf_pool_count].ptr = ptr;
        g_buf_pool[g_buf_pool_count].size = size;
        g_buf_pool_count++;
    }
    engine_unlock();
    return ok;
}

void ace_buffer_pool_flush(ace_device_t dev) {
    if (!dev) return;
    for (;;) {
        engine_lock();
        int idx = -1;
        for (int i = 0; i < g_buf_pool_count; i++) {
            if (g_buf_pool[i].dev == dev) { idx = i; break; }
        }
        ace_buf_pool_entry_t e = {0};
        if (idx >= 0) {
            e = g_buf_pool[idx];
            if (idx != g_buf_pool_count - 1)
                g_buf_pool[idx] = g_buf_pool[g_buf_pool_count - 1];
            g_buf_pool_count--;
        }
        engine_unlock();
        if (idx < 0) break;
        if (e.dev->backend && e.dev->backend->ops.mem_free)
            e.dev->backend->ops.mem_free(e.dev->handle, e.ptr);
    }
}

void ace_buffer_pool_flush_all(void) {
    ace_buf_pool_entry_t entries[ACE_BUF_POOL_MAX_ENTRIES];
    engine_lock();
    int n = g_buf_pool_count;
    if (n > 0) memcpy(entries, g_buf_pool, (size_t)n * sizeof(entries[0]));
    g_buf_pool_count = 0;
    engine_unlock();
    for (int i = 0; i < n; i++) {
        if (entries[i].dev->backend && entries[i].dev->backend->ops.mem_free)
            entries[i].dev->backend->ops.mem_free(entries[i].dev->handle, entries[i].ptr);
    }
}

unsigned char* ace_host_staging(size_t bytes) {
    if (bytes == 0) bytes = 1;
    if (bytes > ACE_STG_MAX_KEEP) {
        /* 超大拷贝不常驻，直接一次性分配 */
        return (unsigned char*)malloc(bytes);
    }
    if (bytes > g_host_staging_cap) {
        unsigned char* nb = (unsigned char*)realloc(g_host_staging, bytes);
        if (!nb) return NULL;
        g_host_staging = nb;
        g_host_staging_cap = bytes;
    }
    return g_host_staging;
}

void ace_host_staging_release(void) {
    free(g_host_staging);
    g_host_staging = NULL;
    g_host_staging_cap = 0;
}

ace_error_t ace_buffer_alloc(ace_device_t dev, size_t size, ace_buffer_t* buf) {
    if (!dev || !buf) return ACE_ERROR_INVALID;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;

    b->dev = dev;
    b->size = size;
    b->owned = 1;
    b->pool_eligible = 1;

    if (dev->backend && dev->backend->ops.mem_alloc) {
        /* 优先从内部复用池取同设备、尺寸 >= 请求的缓冲（best-fit） */
        b->ptr = ace_buf_pool_take(dev, size);
        if (!b->ptr) {
            ace_error_t err = dev->backend->ops.mem_alloc(dev->handle, size, &b->ptr);
            if (err != ACE_OK) {
                free(b);
                return err;
            }
        }
    }

    *buf = b;
    return ACE_OK;
}

void ace_buffer_free(ace_buffer_t buf) {
    if (!buf) return;
    /* 仅释放自己分配的设备内存；包装的外部原生缓冲区只释放包装对象。
     * 常规分配优先归还内部复用池（OPT-M09），池满/超限时直接归还后端。 */
    if (buf->owned && buf->dev && buf->dev->backend && buf->dev->backend->ops.mem_free) {
        if (!(buf->pool_eligible &&
              ace_buf_pool_put(buf->dev, buf->ptr, buf->size))) {
            buf->dev->backend->ops.mem_free(buf->dev->handle, buf->ptr);
        }
    }
    free(buf);
}

ace_error_t ace_buffer_offset(ace_buffer_t buf, size_t byte_offset, size_t size,
                              ace_buffer_t* out) {
    if (!buf || !out) return ACE_ERROR_INVALID;
    if (byte_offset > buf->size) return ACE_ERROR_INVALID;
    if (size > buf->size - byte_offset) return ACE_ERROR_INVALID;

    ace_buffer_t v = (ace_buffer_t)calloc(1, sizeof(*v));
    if (!v) return ACE_ERROR_MEM;
    v->dev = buf->dev;
    /* 关键：ptr 保持指向底层对象（GPU 后端的 ptr 是结构指针，对其做字节算术
     * 会破坏结构；CPU 后端 ptr 是数据指针，偏移由 kernel_launch_ex 的 offs 数组
     * 表达，核心层据此选择 ptr 算术或 descriptor offset）。视图的有效数据区是
     * [byte_offset, byte_offset+size)，由 offset 字段记录。 */
    v->ptr = buf->ptr;
    /* 二次取视图必须累加父视图偏移：v->offset 始终是相对底层 buffer 起点的
     * 绝对字节位置，保证嵌套视图与其它缓冲视图语义完全一致。 */
    v->offset = buf->offset + byte_offset;
    v->size = size;
    v->owned = 0;          /* 视图不拥有底层内存：free 只释放包装对象 */
    v->pool_eligible = 0;  /* 视图不进复用池 */
    *out = v;
    return ACE_OK;
}

ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_write) return ACE_ERROR_BACKEND;
    /* 视图（offset!=0）与普通 buffer 走同一后端接口：偏移作为参数传入，
     * 由后端在自己的地址空间内施加，调用方不对 ptr 做算术。 */
    return buf->dev->backend->ops.mem_write(buf->dev->handle, buf->ptr, data,
                                            buf->offset, size);
}

ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_read) return ACE_ERROR_BACKEND;
    return buf->dev->backend->ops.mem_read(buf->dev->handle, data, buf->ptr,
                                           buf->offset, size);
}

ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (size > dst->size || size > src->size) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;

    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    /* Fast path: same device and backend supports direct device copy.
     * 视图的起始偏移经 mem_copy 的区间参数传入（mem_copy 原生支持偏移）。 */
    if (dst->dev == src->dev && dst->dev->backend->ops.mem_copy) {
        return dst->dev->backend->ops.mem_copy(dst->dev->handle, dst->ptr, src->ptr,
                                               dst->offset, src->offset, size);
    }

    /* Cross-device (or backend without mem_copy): stage through host memory. */
    if (!src->dev->backend->ops.mem_read || !dst->dev->backend->ops.mem_write) {
        return ACE_ERROR_BACKEND;
    }

    unsigned char* tmp = ace_host_staging(size);
    if (!tmp) return ACE_ERROR_MEM;

    ace_error_t err = src->dev->backend->ops.mem_read(src->dev->handle, tmp, src->ptr,
                                                      src->offset, size);
    if (err == ACE_OK) {
        err = dst->dev->backend->ops.mem_write(dst->dev->handle, dst->ptr, tmp,
                                               dst->offset, size);
    }
    if (size > ACE_STG_MAX_KEEP) free(tmp);
    return err;
}

ace_error_t ace_buffer_memset(ace_buffer_t buf, size_t offset, int value, size_t size) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (offset > buf->size || size > buf->size - offset) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!buf->dev->backend) return ACE_ERROR_BACKEND;
    if (buf->dev->backend->ops.mem_memset) {
        /* offset 是视图数据区内的相对偏移：叠加视图起始偏移后传给后端 */
        return buf->dev->backend->ops.mem_memset(buf->dev->handle, buf->ptr,
                                                 buf->offset + offset, value, size);
    }
    /* 无原生 memset：经主机暂存按字节填充后写入目标视图区间，语义等价 */
    unsigned char* tmp = ace_host_staging(size);
    if (!tmp) return ACE_ERROR_MEM;
    memset(tmp, value & 0xFF, size);
    ace_error_t err = ACE_ERROR_BACKEND;
    if (buf->dev->backend->ops.mem_write) {
        err = buf->dev->backend->ops.mem_write(buf->dev->handle, buf->ptr, tmp,
                                               buf->offset + offset, size);
    }
    if (size > ACE_STG_MAX_KEEP) free(tmp);
    return err;
}

ace_error_t ace_buffer_copy_2d(ace_buffer_t dst, size_t dst_offset, size_t dst_pitch,
                               ace_buffer_t src, size_t src_offset, size_t src_pitch,
                               size_t width, size_t height) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(dst->size, dst_offset, dst_pitch, width, height)) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(src->size, src_offset, src_pitch, width, height)) return ACE_ERROR_INVALID;
    if (width == 0 || height == 0) return ACE_OK;
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    if (dst->dev == src->dev) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        if (ops->mem_copy_2d) {
            return ops->mem_copy_2d(dst->dev->handle, dst->ptr, dst->offset + dst_offset, dst_pitch,
                                    src->ptr, src->offset + src_offset, src_pitch, width, height);
        }
        if (!ops->mem_copy) return ACE_ERROR_NOT_SUPPORTED;
        for (size_t r = 0; r < height; r++) {
            ace_error_t err = ops->mem_copy(dst->dev->handle, dst->ptr, src->ptr,
                                            dst->offset + dst_offset + r * dst_pitch,
                                            src->offset + src_offset + r * src_pitch, width);
            if (err != ACE_OK) return err;
        }
        return ACE_OK;
    }

    /* 跨设备：同后端且支持 peer 拷贝时，用临时流逐行提交并同步。 */
    if (dst->dev->backend == src->dev->backend &&
        dst->dev->backend->ops.mem_ext && dst->dev->backend->ops.mem_ext->copy_peer_async &&
        dst->dev->backend->ops.streams && dst->dev->backend->ops.streams->create) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        void* stream = NULL;
        ace_error_t err = ops->streams->create(dst->dev->handle, &stream);
        if (err != ACE_OK) return err;
        for (size_t r = 0; r < height && err == ACE_OK; r++) {
            err = ops->mem_ext->copy_peer_async(dst->dev->handle, dst->ptr,
                                                dst->offset + dst_offset + r * dst_pitch,
                                                src->dev->handle, src->ptr,
                                                src->offset + src_offset + r * src_pitch, width, stream);
        }
        if (err == ACE_OK && ops->streams->sync) err = ops->streams->sync(stream);
        if (ops->streams->destroy) ops->streams->destroy(stream);
        return err;
    }
    /* 无 P2P（或跨后端）：经主机暂存逐行拷贝（支持任意偏移） */
    for (size_t r = 0; r < height; r++) {
        ace_error_t err = ace_copy_range_staged(dst, dst_offset + r * dst_pitch,
                                                src, src_offset + r * src_pitch, width);
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
}

ace_error_t ace_device_sync(ace_device_t dev) {
    if (!dev) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.finish) return ACE_ERROR_BACKEND;
    return dev->backend->ops.finish(dev->handle);
}
