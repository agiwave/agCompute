/**
 * @file engine_runtime.c
 * @brief Runtime extension API (ace_runtime.h) - stream/event/graph/
 *        async memory/P2P/native kernel pass-through dispatch.
 *
 * 自适应契约：可移植能力（视图异步内核/读写、managed/流序分配等价回退、
 * prefetch/graph_upload 提示、基础流序查询与回调）在核心层内部消化后端差异，
 * 永不向调用方返回 ACE_ERROR_NOT_SUPPORTED；仅语义上不可模拟的原生互操作
 * （IPC 句柄、原生二进制模块、原生句柄、P2P）保留该错误码，调用方可用
 * ace_runtime_caps 在初始化期一次性查询，无需逐次试错。
 */
#include "engine_internal.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define MAX_INVOKE_ARGS 32

/* ============================================================================
 * Opaque core wrappers
 * ============================================================================ */

struct ace_stream_ {
    ace_device_t dev;
    void* handle;   /* backend-native stream */
    int owned;      /* 0 = wrapped native stream, do not destroy */
};

struct ace_event_ {
    ace_device_t dev;
    void* handle;
};

struct ace_graph_ {
    ace_device_t dev;
    void* handle;
};

/* 图实例包装：记录所属设备与后端句柄，使 ace_graph_exec_destroy 能真正释放后端资源 */
typedef struct ace_graph_exec_* ace_graph_exec_t;
struct ace_graph_exec_ {
    ace_device_t dev;
    void* handle;
};

struct ace_module_ {
    ace_device_t dev;
    void* handle;   /* backend-native module */
};

/* Native kernel registry (defined here, declared in engine_internal.h) */
native_kernel_t g_native_kernels[MAX_NATIVE_KERNELS];
int g_native_kernel_count = 0;

/* ============================================================================
 * Stream
 * ============================================================================ */

ace_error_t ace_stream_create_with_priority(ace_device_t dev, int priority,
                                            ace_stream_t* stream) {
    if (!dev || !stream) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.streams || !dev->backend->ops.streams->create)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_stream_t s = (ace_stream_t)calloc(1, sizeof(*s));
    if (!s) return ACE_ERROR_MEM;

    ace_error_t err;
    const ace_stream_ops_t* ops = dev->backend->ops.streams;
    if (ops->create_with_priority)
        err = ops->create_with_priority(dev->handle, priority, &s->handle);
    else
        err = ops->create(dev->handle, &s->handle);
    if (err != ACE_OK) {
        free(s);
        return err;
    }
    s->dev = dev;
    s->owned = 1;
    *stream = s;
    return ACE_OK;
}

ace_error_t ace_stream_create(ace_device_t dev, ace_stream_t* stream) {
    return ace_stream_create_with_priority(dev, 0, stream);
}

ace_error_t ace_stream_wait_value32(ace_stream_t stream, const void* addr,
                                    uint32_t value, unsigned int flags) {
    if (!stream || !addr) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->wait_value32)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->wait_value32(stream->handle, addr, value, flags);
}

ace_error_t ace_stream_wrap_native(ace_device_t dev, void* native_stream,
                                   ace_stream_t* stream) {
    /* native_stream == NULL 表示宿主默认流，同样允许包装 */
    if (!dev || !stream) return ACE_ERROR_INVALID;
    ace_stream_t s = (ace_stream_t)calloc(1, sizeof(*s));
    if (!s) return ACE_ERROR_MEM;
    s->dev = dev;
    s->handle = native_stream;
    s->owned = 0;
    *stream = s;
    return ACE_OK;
}

void ace_stream_destroy(ace_stream_t stream) {
    if (!stream) return;
    if (stream->owned && stream->dev && stream->dev->backend &&
        stream->dev->backend->ops.streams &&
        stream->dev->backend->ops.streams->destroy) {
        stream->dev->backend->ops.streams->destroy(stream->handle);
    }
    free(stream);
}

ace_error_t ace_stream_sync(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.streams ||
        !stream->dev->backend->ops.streams->sync)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.streams->sync(stream->handle);
}

ace_error_t ace_stream_wait_event(ace_stream_t stream, ace_event_t event, unsigned int flags) {
    if (!stream || !event) return ACE_ERROR_INVALID;
    const ace_stream_ops_t* ops = stream->dev && stream->dev->backend
                                      ? stream->dev->backend->ops.streams : NULL;
    if (ops && ops->wait_event)
        return ops->wait_event(stream->handle, event->handle, flags);
    /* 无异步事件等待：阻塞等待事件完成，流序语义等价（调用方无需分支）。 */
    return ace_event_sync(event);
}

ace_error_t ace_stream_query(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    const ace_stream_ops_t* ops = stream->dev && stream->dev->backend
                                      ? stream->dev->backend->ops.streams : NULL;
    if (ops && ops->query)
        return ops->query(stream->handle);
    /* 无非阻塞查询：等待流完成后回报已完成，语义等价（仅失去非阻塞性）。 */
    return ace_stream_sync(stream);
}

ace_error_t ace_stream_is_capturing(ace_stream_t stream, int* capturing) {
    if (!stream || !capturing) return ACE_ERROR_INVALID;
    const ace_stream_ops_t* ops = stream->dev && stream->dev->backend
                                      ? stream->dev->backend->ops.streams : NULL;
    if (ops && ops->is_capturing)
        return ops->is_capturing(stream->handle, capturing);
    /* 无图捕获能力的后端恒不处于捕获状态。 */
    *capturing = 0;
    return ACE_OK;
}

ace_error_t ace_stream_launch_host_func(ace_stream_t stream, void (*fn)(void*), void* user_data) {
    if (!stream || !fn) return ACE_ERROR_INVALID;
    const ace_stream_ops_t* ops = stream->dev && stream->dev->backend
                                      ? stream->dev->backend->ops.streams : NULL;
    if (ops && ops->launch_host_func)
        return ops->launch_host_func(stream->handle, fn, user_data);
    /* 无流序宿主回调：先等待此前的流上工作，再于宿主执行 fn，语义等价。 */
    ace_error_t err = ace_stream_sync(stream);
    if (err != ACE_OK) return err;
    fn(user_data);
    return ACE_OK;
}

/* ============================================================================
 * Async kernel invoke (JIT path on a stream)
 * ============================================================================ */

ace_error_t ace_kernel_invoke_async(ace_device_t dev, ace_kernel_t kernel,
                                    ace_dtype_t dtype, size_t n,
                                    void** args, const size_t* sizes, int nargs,
                                    ace_stream_t stream) {
    if (!dev || !kernel || !stream) return ACE_ERROR_INVALID;
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    if (!dev->backend) return ACE_ERROR_BACKEND;
    if (dtype < ACE_DTYPE_FLOAT32 || dtype > ACE_DTYPE_BOOL)
        return ACE_ERROR_INVALID;
    if (!dev->backend->ops.kernel_launch_async && !dev->backend->ops.kernel_launch)
        return ACE_ERROR_NOT_SUPPORTED;

    /* 优先使用后端原生异步启动；没有异步入口的后端（例如 CPU）退化为
     * 同步启动（语义等价，调用方 sync 仍会成功），使上层代码无需区分设备。
     * 参数编组与 ace_kernel_invoke 一致：指针参数（sizes[i] == ACE_ARG_BUFFER）解包
     * ace_buffer_t 为后端缓冲对象；内核必须在流所属的设备与后端上执行，
     * 不能因参数缓冲区所属设备不同而改到另一后端配当前流句柄启动。 */
    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;

    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    void* processed_args[MAX_INVOKE_ARGS];
    size_t arg_sizes[MAX_INVOKE_ARGS];
    size_t offs[MAX_INVOKE_ARGS];
    int has_offs = 0;

    for (int i = 0; i < nargs; i++) {
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed_args[i] = buf ? buf->ptr : NULL;
            arg_sizes[i] = 0;
            offs[i] = buf ? buf->offset : 0;
            if (offs[i]) has_offs = 1;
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
    kernel_def.dtype2 = (int)dtype; /* ace_kernel_invoke_async 为单类型 1D 入口 */
    kernel_def.cpu_launch = tmpl->cpu_launch;
    /* 与同步 ace_kernel_invoke 保持一致：传递编译配置。
     * 缺少此初始化会让后端读到栈上野指针 config，在 NVRTC 编译时崩溃。 */
    kernel_def.config = tmpl->has_config ? &tmpl->config : NULL;

    ace_launch_config_t cfg = ace_launch_1d(n, 256);
    ace_profile_ctx_t pc;
    ace_profile_begin(dev, kernel, NULL, dtype, &cfg, stream, &pc);
    ace_error_t err;
    if (has_offs) {
        /* 视图参数走带偏移启动入口（五端均实现 kernel_launch_ex）：先排空 stream
         * 再同步启动，视图数据区与流序均正确，避免视图像素错位或 NOT_SUPPORTED。 */
        if (!dev->backend->ops.kernel_launch_ex) {
            ace_profile_end(&pc, ACE_ERROR_NOT_SUPPORTED);
            return ACE_ERROR_NOT_SUPPORTED;
        }
        err = ace_stream_sync(stream);
        if (err == ACE_OK) {
            err = dev->backend->ops.kernel_launch_ex(dev->handle, &kernel_def, &cfg,
                                                     processed_args, arg_sizes, nargs, offs);
        }
    } else if (dev->backend->ops.kernel_launch_async) {
        err = dev->backend->ops.kernel_launch_async(dev->handle, &kernel_def, &cfg,
                                                    processed_args, arg_sizes, nargs,
                                                    stream->handle);
    } else if (dev->backend->ops.kernel_launch) {
        err = dev->backend->ops.kernel_launch(dev->handle, &kernel_def, &cfg,
                                              processed_args, arg_sizes, nargs);
    } else {
        err = ACE_ERROR_NOT_SUPPORTED;
    }
    ace_profile_end(&pc, err);
    return err;
}

ace_error_t ace_kernel_launch_async(ace_device_t dev, ace_kernel_t kernel,
                                    ace_dtype_t dtype, ace_launch_config_t* config,
                                    void** args, const size_t* sizes, int nargs,
                                    ace_stream_t stream) {
    if (!dev || !kernel || !stream) return ACE_ERROR_INVALID;
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    if (!dev->backend || (!dev->backend->ops.kernel_launch_async &&
                          !dev->backend->ops.kernel_launch))
        return ACE_ERROR_NOT_SUPPORTED;
    if (dtype < ACE_DTYPE_FLOAT32 || dtype > ACE_DTYPE_BOOL)
        return ACE_ERROR_INVALID;

    kernel_template_t* tmpl = engine_get_template(kernel);
    if (!tmpl) return ACE_ERROR_INVALID;

    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    void* processed_args[MAX_INVOKE_ARGS];
    size_t arg_sizes[MAX_INVOKE_ARGS];
    size_t offs[MAX_INVOKE_ARGS];
    int has_offs = 0;

    for (int i = 0; i < nargs; i++) {
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            processed_args[i] = buf ? buf->ptr : NULL;
            arg_sizes[i] = 0;
            offs[i] = buf ? buf->offset : 0;
            if (offs[i]) has_offs = 1;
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
    ace_launch_config_t* cfg = config ? config : &default_cfg;
    ace_profile_ctx_t pc;
    ace_profile_begin(dev, kernel, NULL, dtype, cfg, stream, &pc);
    ace_error_t err;
    if (has_offs) {
        /* 同 ace_kernel_invoke_async：视图参数走 kernel_launch_ex 偏移通道 */
        if (!dev->backend->ops.kernel_launch_ex) {
            ace_profile_end(&pc, ACE_ERROR_NOT_SUPPORTED);
            return ACE_ERROR_NOT_SUPPORTED;
        }
        err = ace_stream_sync(stream);
        if (err == ACE_OK) {
            err = dev->backend->ops.kernel_launch_ex(dev->handle, &kernel_def,
                                                     cfg, processed_args, arg_sizes,
                                                     nargs, offs);
        }
    } else if (dev->backend->ops.kernel_launch_async) {
        err = dev->backend->ops.kernel_launch_async(dev->handle, &kernel_def,
                                                    cfg, processed_args, arg_sizes,
                                                    nargs, stream->handle);
    } else if (dev->backend->ops.kernel_launch) {
        /* 后端无异步入口（例如 CPU 后端）：退化为同步启动，语义等价 */
        err = dev->backend->ops.kernel_launch(dev->handle, &kernel_def,
                                              cfg, processed_args, arg_sizes, nargs);
    } else {
        err = ACE_ERROR_NOT_SUPPORTED;
    }
    ace_profile_end(&pc, err);
    return err;
}

ace_error_t ace_buffer_wrap_native(ace_device_t dev, void* native_ptr,
                                   size_t size, ace_buffer_t* buf) {
    if (!dev || !native_ptr || !buf) return ACE_ERROR_INVALID;
    if (!dev->backend) return ACE_ERROR_BACKEND;

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;
    b->dev = dev;
    b->size = size;
    b->owned = 0;   /* 包装外部原生内存：释放时只释放包装对象 */

    if (dev->backend->ops.mem_ext && dev->backend->ops.mem_ext->wrap_native) {
        ace_error_t err = dev->backend->ops.mem_ext->wrap_native(dev->handle, native_ptr,
                                                                 size, &b->ptr);
        if (err != ACE_OK) {
            free(b);
            return err;
        }
    } else {
        /* 后端没有原生缓冲对象包装能力：无法安全地把裸指针当作后端缓冲对象使用
         * （内核参数路径期望的是后端对象），明确返回 NOT_SUPPORTED。 */
        free(b);
        return ACE_ERROR_NOT_SUPPORTED;
    }
    *buf = b;
    return ACE_OK;
}

/* ============================================================================
 * 统一启动网关（宿主引擎完整接管计算后端）
 *
 * 宿主在链接期用 --wrap=<launch_entry> 把所有原生 GPU 内核启动重定向到
 * ace_gateway_launch。网关统一持有 ACE 设备/流上下文并统计所有启动：
 *   - 登记过的热算子 -> ace_kernel_launch_async（ACE JIT 内核）
 *   - 其余已调优 AOT 内核 -> native() 回调转发（性能零回退）
 * 两条路径共享同一 ACE 设备与宿主原生流，无额外流同步或内存拷贝。
 * ============================================================================ */

#define ACE_GATEWAY_HOT_INIT_CAP 64
#define ACE_GATEWAY_HOT_MAX_CAP  (1 << 20)
#define ACE_GATEWAY_BUF_SLOTS 8192
#define ACE_GATEWAY_STR_SLOTS 128

typedef struct {
    const void* native_func;
    ace_kernel_t kernel;
    ace_dtype_t dtype;
    ace_gateway_filter_fn filter;
    size_t arg_sizes[MAX_INVOKE_ARGS];
    int nargs;
} gw_hot_t;

typedef struct {
    void* native_ptr;   /* NULL = 空槽 */
    ace_buffer_t buf;
} gw_buf_slot_t;

typedef struct {
    void* native_stream;
    ace_stream_t stream;
} gw_stream_slot_t;

static ace_device_t g_gw_dev = NULL;
/* 热算子映射表按需倍增扩容：单个进程登记的内核数随应用规模增长，
 * 固定上限会让超出部分静默回退原生路径，因此不设硬编码容量上限。 */
static gw_hot_t* g_gw_hot = NULL;
static int g_gw_hot_count = 0;
static int g_gw_hot_cap = 0;
static gw_buf_slot_t g_gw_bufs[ACE_GATEWAY_BUF_SLOTS];
static gw_stream_slot_t g_gw_streams[ACE_GATEWAY_STR_SLOTS];
static unsigned long long g_gw_launches = 0;
static unsigned long long g_gw_ace_kernels = 0;
static unsigned long long g_gw_native_kernels = 0;

#define GW_LOCK()   do { engine_ensure_mutex(); ACE_MUTEX_LOCK(g_engine.mutex); } while (0)
#define GW_UNLOCK() ACE_MUTEX_UNLOCK(g_engine.mutex)

/* 调试开关缓存：避免每次网关启动重复调用 getenv（热路径 CRT 开销） */
static int gw_debug_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("ACE_GATEWAY_DEBUG");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

#if defined(__GNUC__) || defined(__clang__)
#define GW_LOAD_PTR(p)    __atomic_load_n(&(p), __ATOMIC_ACQUIRE)
#define GW_STORE_PTR(p,v) __atomic_store_n(&(p), (v), __ATOMIC_RELEASE)
#define GW_INC(c)         __atomic_fetch_add(&(c), 1, __ATOMIC_RELAXED)
#define GW_LOAD64(c)      __atomic_load_n(&(c), __ATOMIC_RELAXED)
#else
#define GW_LOAD_PTR(p)    (p)
#define GW_STORE_PTR(p,v) ((p) = (v))
#define GW_INC(c)         do { GW_LOCK(); (c)++; GW_UNLOCK(); } while (0)
#define GW_LOAD64(c)      (c)
#endif

static unsigned gw_hash_ptr(const void* p) {
    unsigned long long x = (unsigned long long)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (unsigned)x;
}

/* 根据环境变量 / 编译期后端宏 / 已加载后端自动选择网关 ACE 设备 */
static ace_device_t gw_bind_device(void) {
    const char* names[] = { "ACE_GATEWAY_DEVICE", "ACE_BACKEND_DIR" };
    ace_device_type_t env_type = ACE_DEVICE_ALL;
    for (int k = 0; k < 2; k++) {
        const char* s = getenv(names[k]);
        if (!s) continue;
        if (strstr(s, "hip") || strstr(s, "HIP")) { env_type = ACE_DEVICE_HIP; break; }
        if (strstr(s, "cuda") || strstr(s, "CUDA")) { env_type = ACE_DEVICE_CUDA; break; }
        if (strstr(s, "opencl") || strstr(s, "OPENCL") || strstr(s, "OpenCL")) {
            env_type = ACE_DEVICE_OPENCL; break;
        }
        if (strstr(s, "vulkan") || strstr(s, "VULKAN") || strstr(s, "Vulkan")) {
            env_type = ACE_DEVICE_VULKAN; break;
        }
        if (strstr(s, "metal") || strstr(s, "METAL")) { env_type = ACE_DEVICE_METAL; break; }
        if (strstr(s, "cpu") || strstr(s, "CPU")) { env_type = ACE_DEVICE_CPU; break; }
    }

    ace_device_type_t order[8];
    int n = 0;
    if (env_type != ACE_DEVICE_ALL) order[n++] = env_type;
#ifdef ACE_GATEWAY_DEVICE_HIP
    order[n++] = ACE_DEVICE_HIP;
#endif
#ifdef ACE_GATEWAY_DEVICE_CUDA
    order[n++] = ACE_DEVICE_CUDA;
#endif
    order[n++] = ACE_DEVICE_HIP;
    order[n++] = ACE_DEVICE_CUDA;
    order[n++] = ACE_DEVICE_OPENCL;
    order[n++] = ACE_DEVICE_VULKAN;
    order[n++] = ACE_DEVICE_METAL;
    order[n++] = ACE_DEVICE_CPU;

    for (int i = 0; i < n; i++) {
        int count = 0;
        if (ace_device_count(order[i], &count) != ACE_OK || count <= 0) continue;
        ace_device_t d = NULL;
        if (ace_device_get(order[i], 0, &d) == ACE_OK && d) return d;
    }
    return NULL;
}

ace_device_t ace_gateway_device(void) {
    ace_device_t dev = GW_LOAD_PTR(g_gw_dev);
    if (dev) return dev;

    /* 设备获取会内部加锁，必须在 GW_LOCK 之外调用以避免自死锁 */
    ace_device_t bound = gw_bind_device();
    GW_LOCK();
    if (!GW_LOAD_PTR(g_gw_dev)) {
        GW_STORE_PTR(g_gw_dev, bound);
    } else {
        /* 另一线程已完成绑定，丢弃本次重复获取的设备对象 */
        if (bound) ace_device_release(bound);
    }
    dev = GW_LOAD_PTR(g_gw_dev);
    GW_UNLOCK();
    return dev;
}

ace_error_t ace_gateway_register_kernel(const void* native_func,
                                        ace_kernel_t kernel,
                                        ace_dtype_t dtype,
                                        const size_t* arg_sizes, int nargs,
                                        ace_gateway_filter_fn filter) {
    if (!native_func || !kernel) return ACE_ERROR_INVALID;
    if (nargs < 0 || nargs > MAX_INVOKE_ARGS) return ACE_ERROR_INVALID;
    if (nargs > 0 && !arg_sizes) return ACE_ERROR_INVALID;

    GW_LOCK();
    int idx = -1;
    for (int i = 0; i < g_gw_hot_count; i++) {
        if (g_gw_hot[i].native_func == native_func) { idx = i; break; }
    }
    if (idx < 0) {
        if (g_gw_hot_count >= g_gw_hot_cap) {
            if (g_gw_hot_cap >= ACE_GATEWAY_HOT_MAX_CAP) {
                GW_UNLOCK();
                return ACE_ERROR_MEM;
            }
            int new_cap = g_gw_hot_cap ? g_gw_hot_cap * 2 : ACE_GATEWAY_HOT_INIT_CAP;
            gw_hot_t* grown = (gw_hot_t*)realloc(g_gw_hot, (size_t)new_cap * sizeof(gw_hot_t));
            if (!grown) {
                GW_UNLOCK();
                return ACE_ERROR_MEM;
            }
            g_gw_hot = grown;
            g_gw_hot_cap = new_cap;
        }
        idx = g_gw_hot_count++;
    }
    gw_hot_t* h = &g_gw_hot[idx];
    h->native_func = native_func;
    h->kernel = kernel;
    h->dtype = dtype;
    h->filter = filter;
    h->nargs = nargs;
    for (int i = 0; i < nargs; i++) h->arg_sizes[i] = arg_sizes[i];
    GW_UNLOCK();
    return ACE_OK;
}

/* 宿主原始设备指针 -> 零拷贝 ace_buffer_t（owned=0，缓存复用，不释放宿主内存）。
 * 缓存表开放寻址 8 探针已满时返回临时包装并置 *ephemeral=1，
 * 由调用方在启动后释放包装对象（不释放宿主内存），避免泄漏与无界增长。 */
static ace_buffer_t gw_buffer_for(ace_device_t dev, void* raw_ptr, int* ephemeral) {
    if (ephemeral) *ephemeral = 0;
    if (!raw_ptr) return NULL;
    unsigned base = gw_hash_ptr(raw_ptr) & (ACE_GATEWAY_BUF_SLOTS - 1);
    for (unsigned p = 0; p < 8; p++) {
        gw_buf_slot_t* s = &g_gw_bufs[(base + p) & (ACE_GATEWAY_BUF_SLOTS - 1)];
        /* 缓存键包含设备：同一宿主/映射裸地址在不同后端下对应不同的后端缓冲对象，
         * 绝不能跨设备复用，否则解包出其它后端的包装结构或把缓冲归属到错误设备。 */
        if (s->native_ptr == raw_ptr && s->buf && s->buf->dev == dev) return s->buf;
        if (s->native_ptr == NULL) {
            ace_buffer_t b = NULL;
            if (ace_buffer_wrap_native(dev, raw_ptr, 0, &b) != ACE_OK) return NULL;
            s->native_ptr = raw_ptr;
            s->buf = b;
            return b;
        }
    }
    ace_buffer_t b = NULL;
    if (ace_buffer_wrap_native(dev, raw_ptr, 0, &b) != ACE_OK) return NULL;
    if (ephemeral) *ephemeral = 1;
    return b;
}

/* 宿主原生流 -> 零拷贝 ace_stream_t（owned=0，缓存复用，默认流用 NULL 键）。
 * 溢出策略同 gw_buffer_for。 */
static ace_stream_t gw_stream_for(ace_device_t dev, void* native_stream, int* ephemeral) {
    if (ephemeral) *ephemeral = 0;
    unsigned base = gw_hash_ptr(native_stream) & (ACE_GATEWAY_STR_SLOTS - 1);
    for (unsigned p = 0; p < 8; p++) {
        gw_stream_slot_t* s = &g_gw_streams[(base + p) & (ACE_GATEWAY_STR_SLOTS - 1)];
        /* 默认流在两后端下 native_stream 同为 NULL，必须同时匹配所属设备 */
        if (s->native_stream == native_stream && s->stream && s->stream->dev == dev) return s->stream;
        if (s->stream == NULL) {
            ace_stream_t st = NULL;
            if (ace_stream_wrap_native(dev, native_stream, &st) != ACE_OK) return NULL;
            s->native_stream = native_stream;
            s->stream = st;
            return st;
        }
    }
    ace_stream_t st = NULL;
    if (ace_stream_wrap_native(dev, native_stream, &st) != ACE_OK) return NULL;
    if (ephemeral) *ephemeral = 1;
    return st;
}

/* 热算子启动核心：found/filter 判定、指针参数包装并提交到 ACE 流。
 * stream_is_ace 为真时直接使用 ae_stream，否则按原生流查找/包装。 */
static ace_error_t gw_launch_hot(const void* func,
                                 const size_t grid[3], const size_t block[3],
                                 void** args, size_t shared_mem,
                                 ace_stream_t ae_stream, int stream_is_ace,
                                 void* native_stream, ace_gateway_native_fn native) {
    /* 查找热算子映射（复制到栈上，避免长持锁） */
    gw_hot_t hot;
    int found = 0;
    if (func) {
        GW_LOCK();
        for (int i = 0; i < g_gw_hot_count; i++) {
            if (g_gw_hot[i].native_func == func) {
                hot = g_gw_hot[i];
                found = 1;
                break;
            }
        }
        GW_UNLOCK();
    }

    void* filter_stream = stream_is_ace ? (void*)ae_stream->handle : native_stream;
    if (found && (!hot.filter || hot.filter(func, grid, block, args, shared_mem, filter_stream))) {
        ace_device_t dev = stream_is_ace ? ae_stream->dev : ace_gateway_device();
        if (dev && dev->backend &&
            (dev->backend->ops.kernel_launch_async || dev->backend->ops.kernel_launch) &&
            hot.nargs <= MAX_INVOKE_ARGS) {
            ace_stream_t st = ae_stream;
            int st_ephemeral = 0;
            if (!stream_is_ace) {
                GW_LOCK();
                st = gw_stream_for(dev, native_stream, &st_ephemeral);
                GW_UNLOCK();
            }
            void* processed[MAX_INVOKE_ARGS];
            size_t sizes[MAX_INVOKE_ARGS];
            ace_buffer_t eph_bufs[MAX_INVOKE_ARGS];
            int n_eph_bufs = 0;
            int ok = (st != NULL);
            for (int i = 0; ok && i < hot.nargs; i++) {
                if (hot.arg_sizes[i] > 0) {
                    processed[i] = args[i];
                    sizes[i] = hot.arg_sizes[i];
                } else {
                    /* 指针参数以 &ptr 传入 */
                    void* raw = args[i] ? *(void**)args[i] : NULL;
                    int eph = 0;
                    GW_LOCK();
                    ace_buffer_t wrapped = gw_buffer_for(dev, raw, &eph);
                    GW_UNLOCK();
                    processed[i] = wrapped;
                    sizes[i] = 0;
                    if (raw && !wrapped) ok = 0;
                    else if (eph && wrapped) eph_bufs[n_eph_bufs++] = wrapped;
                }
            }

            ace_error_t e = ACE_ERROR_NOT_SUPPORTED;
            if (ok) {
                ace_launch_config_t cfg;
                cfg.grid[0]   = grid[0];   cfg.grid[1]   = grid[1];   cfg.grid[2]   = grid[2];
                cfg.block[0]  = block[0];  cfg.block[1]  = block[1];  cfg.block[2]  = block[2];
                cfg.shared_mem = shared_mem;
                cfg.dtype2    = ACE_DTYPE_AUTO;
                e = ace_kernel_launch_async(dev, hot.kernel, hot.dtype,
                                            &cfg, processed, sizes, hot.nargs, st);
                if (e == ACE_OK) {
                    GW_INC(g_gw_ace_kernels);
                } else if (gw_debug_enabled()) {
                    fprintf(stderr, "[ACE gateway] ACE kernel launch failed: %s\n",
                            ace_error_string(e));
                }
            } else if (gw_debug_enabled()) {
                fprintf(stderr, "[ACE gateway] hot-kernel marshalling failed\n");
            }
            /* 释放溢出路径的临时包装（仅释放包装对象，不触碰宿主原生内存/流） */
            for (int k = 0; k < n_eph_bufs; k++) ace_buffer_free(eph_bufs[k]);
            if (st_ephemeral && st) ace_stream_destroy(st);
            if (e == ACE_OK) return ACE_OK;
        } else if (gw_debug_enabled()) {
            fprintf(stderr, "[ACE gateway] async launch unavailable for hot kernel\n");
        }
        /* 热算子 ACE 路径不可用（编译失败/设备未就绪）时安全回退原生内核 */
    }

    char native_name[48];
    snprintf(native_name, sizeof(native_name), "native:%p", func ? func : (const void*)0);
    ace_profile_ctx_t pc;
    ace_profile_begin(stream_is_ace ? ae_stream->dev : ace_gateway_device(),
                      NULL, native_name, ACE_DTYPE_AUTO, NULL,
                      stream_is_ace ? ae_stream : NULL, &pc);
    ace_error_t err = native ? native(func, grid, block, args, shared_mem, filter_stream)
                             : ACE_ERROR_NOT_SUPPORTED;
    ace_profile_end(&pc, err);
    if (err == ACE_OK) GW_INC(g_gw_native_kernels);
    return err;
}

ace_error_t ace_gateway_launch(const void* func,
                               const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void* native_stream,
                               ace_gateway_native_fn native) {
    GW_INC(g_gw_launches);
    return gw_launch_hot(func, grid, block, args, shared_mem, NULL, 0, native_stream, native);
}

ace_error_t ace_gateway_launch_on_stream(const void* func,
                                         const size_t grid[3], const size_t block[3],
                                         void** args, size_t shared_mem,
                                         ace_stream_t stream,
                                         ace_gateway_native_fn native) {
    if (!stream || !stream->dev) return ACE_ERROR_INVALID;
    GW_INC(g_gw_launches);
    return gw_launch_hot(func, grid, block, args, shared_mem, stream, 1, NULL, native);
}

void ace_gateway_stats(unsigned long long* launches,
                       unsigned long long* ace_kernels,
                       unsigned long long* native_kernels) {
    if (launches)       *launches       = GW_LOAD64(g_gw_launches);
    if (ace_kernels)    *ace_kernels    = GW_LOAD64(g_gw_ace_kernels);
    if (native_kernels) *native_kernels = GW_LOAD64(g_gw_native_kernels);
}

/* ============================================================================
 * Event
 * ============================================================================ */

ace_error_t ace_event_create(ace_device_t dev, int flags, ace_event_t* event) {
    if (!dev || !event) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.events || !dev->backend->ops.events->create)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_event_t e = (ace_event_t)calloc(1, sizeof(*e));
    if (!e) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.events->create(dev->handle, flags, &e->handle);
    if (err != ACE_OK) {
        free(e);
        return err;
    }
    e->dev = dev;
    *event = e;
    return ACE_OK;
}

void ace_event_destroy(ace_event_t event) {
    if (!event) return;
    if (event->dev && event->dev->backend && event->dev->backend->ops.events &&
        event->dev->backend->ops.events->destroy) {
        event->dev->backend->ops.events->destroy(event->handle);
    }
    free(event);
}

ace_error_t ace_event_record(ace_stream_t stream, ace_event_t event) {
    if (!stream || !event) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.events ||
        !stream->dev->backend->ops.events->record)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.events->record(stream->handle, event->handle);
}

ace_error_t ace_event_sync(ace_event_t event) {
    if (!event) return ACE_ERROR_INVALID;
    if (!event->dev || !event->dev->backend || !event->dev->backend->ops.events ||
        !event->dev->backend->ops.events->sync)
        return ACE_ERROR_NOT_SUPPORTED;
    return event->dev->backend->ops.events->sync(event->handle);
}

ace_error_t ace_event_query(ace_event_t event) {
    if (!event) return ACE_ERROR_INVALID;
    if (event->dev && event->dev->backend && event->dev->backend->ops.events &&
        event->dev->backend->ops.events->query)
        return event->dev->backend->ops.events->query(event->handle);
    /* 无非阻塞查询：等待事件完成后回报已完成，语义等价 */
    return ace_event_sync(event);
}

/* ============================================================================
 * Graph
 * ============================================================================ */

ace_error_t ace_graph_begin_capture(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->begin_capture)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.graphs->begin_capture(stream->handle);
}

ace_error_t ace_graph_end_capture(ace_stream_t stream, ace_graph_t* graph) {
    if (!stream || !graph) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->end_capture)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_graph_t g = (ace_graph_t)calloc(1, sizeof(*g));
    if (!g) return ACE_ERROR_MEM;

    ace_error_t err = stream->dev->backend->ops.graphs->end_capture(stream->handle, &g->handle);
    if (err != ACE_OK) {
        free(g);
        return err;
    }
    g->dev = stream->dev;
    *graph = g;
    return ACE_OK;
}

ace_error_t ace_graph_cancel_capture(ace_stream_t stream) {
    if (!stream) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->cancel_capture)
        return ACE_ERROR_NOT_SUPPORTED;
    return stream->dev->backend->ops.graphs->cancel_capture(stream->handle);
}

ace_error_t ace_graph_instantiate(ace_graph_t graph, void** exec) {
    if (!graph || !exec) return ACE_ERROR_INVALID;
    if (!graph->dev || !graph->dev->backend || !graph->dev->backend->ops.graphs ||
        !graph->dev->backend->ops.graphs->instantiate)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_graph_exec_t gx = (ace_graph_exec_t)calloc(1, sizeof(*gx));
    if (!gx) return ACE_ERROR_MEM;
    ace_error_t err = graph->dev->backend->ops.graphs->instantiate(graph->handle, &gx->handle);
    if (err != ACE_OK) {
        free(gx);
        return err;
    }
    gx->dev = graph->dev;
    *exec = gx;
    return ACE_OK;
}

ace_error_t ace_graph_launch(ace_stream_t stream, void* exec) {
    if (!stream || !exec) return ACE_ERROR_INVALID;
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->launch)
        return ACE_ERROR_NOT_SUPPORTED;
    ace_graph_exec_t gx = (ace_graph_exec_t)exec;
    if (gx->dev != stream->dev) return ACE_ERROR_INVALID;
    return stream->dev->backend->ops.graphs->launch(stream->handle, gx->handle);
}

ace_error_t ace_graph_upload(ace_stream_t stream, void* exec) {
    if (!stream || !exec) return ACE_ERROR_INVALID;
    ace_graph_exec_t gx = (ace_graph_exec_t)exec;
    if (gx->dev != stream->dev) return ACE_ERROR_INVALID;
    /* 预上传是性能提示：无原生上传的后端直接 no-op，不改变图重放语义 */
    if (!stream->dev || !stream->dev->backend || !stream->dev->backend->ops.graphs ||
        !stream->dev->backend->ops.graphs->upload)
        return ACE_OK;
    return stream->dev->backend->ops.graphs->upload(stream->handle, gx->handle);
}

void ace_graph_exec_destroy(void* exec) {
    if (!exec) return;
    ace_graph_exec_t gx = (ace_graph_exec_t)exec;
    if (gx->dev && gx->dev->backend && gx->dev->backend->ops.graphs &&
        gx->dev->backend->ops.graphs->exec_destroy) {
        gx->dev->backend->ops.graphs->exec_destroy(gx->handle);
    }
    free(gx);
}

void ace_graph_destroy(ace_graph_t graph) {
    if (!graph) return;
    if (graph->dev && graph->dev->backend && graph->dev->backend->ops.graphs &&
        graph->dev->backend->ops.graphs->graph_destroy) {
        graph->dev->backend->ops.graphs->graph_destroy(graph->handle);
    }
    free(graph);
}

/* ============================================================================
 * Async / cross-device memory
 * ============================================================================ */

ace_error_t ace_buffer_write_async(ace_buffer_t buf, const void* data,
                                   size_t size, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend) return ACE_ERROR_BACKEND;
    const ace_backend_ops_t* ops = &buf->dev->backend->ops;
    if (buf->offset == 0 && ops->mem_ext && ops->mem_ext->write_async)
        return ops->mem_ext->write_async(buf->dev->handle, buf->ptr,
                                         data, size, stream->handle);
    /* mem_ext->write_async 无偏移通道：排空 stream 后走带偏移的同步写入。
     * 流序与视图数据区语义均正确，调用方无需因视图而改用同步接口。 */
    ace_error_t err = ace_stream_sync(stream);
    if (err != ACE_OK) return err;
    if (!ops->mem_write) return ACE_ERROR_BACKEND;
    return ops->mem_write(buf->dev->handle, buf->ptr, data, buf->offset, size);
}

ace_error_t ace_buffer_read_async(ace_buffer_t buf, void* data,
                                  size_t size, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!data && size > 0) return ACE_ERROR_INVALID;
    if (size > buf->size) return ACE_ERROR_INVALID;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend) return ACE_ERROR_BACKEND;
    const ace_backend_ops_t* ops = &buf->dev->backend->ops;
    if (buf->offset == 0 && ops->mem_ext && ops->mem_ext->read_async)
        return ops->mem_ext->read_async(buf->dev->handle, data,
                                        buf->ptr, size, stream->handle);
    /* 同 write_async：排空 stream 后走带偏移的同步读取。 */
    ace_error_t err = ace_stream_sync(stream);
    if (err != ACE_OK) return err;
    if (!ops->mem_read) return ACE_ERROR_BACKEND;
    return ops->mem_read(buf->dev->handle, data, buf->ptr, buf->offset, size);
}

/* 流上区间拷贝核心：同设备直拷、跨设备 peer 优先、最后主机暂存 */
/* 经主机暂存拷贝任意区间（支持非零偏移与视图）。无 P2P 的跨设备拷贝或后端缺少
 * 区间拷贝接口时的通用回退。mem_read/mem_write 原生携带区间偏移（视图偏移
 * 叠加在此），不再需要"临时设备缓冲 + mem_copy"的中转把子区间物化到头部。 */
ace_error_t ace_copy_range_staged(ace_buffer_t dst, size_t dst_offset,
                                  ace_buffer_t src, size_t src_offset,
                                  size_t size) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;
    const ace_backend_ops_t* sops = &src->dev->backend->ops;
    const ace_backend_ops_t* dops = &dst->dev->backend->ops;
    if (!sops->mem_read || !dops->mem_write) return ACE_ERROR_BACKEND;

    unsigned char* tmp = ace_host_staging(size);
    if (!tmp) return ACE_ERROR_MEM;

    ace_error_t err = sops->mem_read(src->dev->handle, tmp, src->ptr,
                                     src->offset + src_offset, size);
    if (err == ACE_OK) {
        err = dops->mem_write(dst->dev->handle, dst->ptr, tmp,
                              dst->offset + dst_offset, size);
    }
    if (size > 64u * 1024u * 1024u) free(tmp);
    return err;
}

static ace_error_t ace_copy_async_range(ace_buffer_t dst, size_t dst_offset,
                                        ace_buffer_t src, size_t src_offset,
                                        size_t size, ace_stream_t stream) {
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    if (dst->dev == src->dev) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        if (ops->mem_ext && ops->mem_ext->copy_async) {
            return ops->mem_ext->copy_async(dst->dev->handle, dst->ptr, src->ptr,
                                            dst->offset + dst_offset,
                                            src->offset + src_offset, size, stream->handle);
        }
        /* 无异步拷贝：先排空流，再同步区间拷贝（支持视图偏移） */
        ace_error_t err = ace_stream_sync(stream);
        if (err != ACE_OK) return err;
        if (ops->mem_copy) {
            return ops->mem_copy(dst->dev->handle, dst->ptr, src->ptr,
                                 dst->offset + dst_offset,
                                 src->offset + src_offset, size);
        }
        return ace_copy_range_staged(dst, dst_offset, src, src_offset, size);
    }

    /* 跨设备同后端：优先 P2P 拷贝（drain 到目标设备的流） */
    if (dst->dev->backend == src->dev->backend &&
        dst->dev->backend->ops.mem_ext && dst->dev->backend->ops.mem_ext->copy_peer_async) {
        return dst->dev->backend->ops.mem_ext->copy_peer_async(
            dst->dev->handle, dst->ptr, dst->offset + dst_offset,
            src->dev->handle, src->ptr, src->offset + src_offset, size, stream->handle);
    }

    /* 最后回退：经主机暂存（同步路径，支持任意偏移） */
    return ace_copy_range_staged(dst, dst_offset, src, src_offset, size);
}

ace_error_t ace_buffer_copy_async(ace_buffer_t dst, size_t dst_offset,
                                  ace_buffer_t src, size_t src_offset,
                                  size_t size, ace_stream_t stream) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (dst_offset > dst->size || size > dst->size - dst_offset) return ACE_ERROR_INVALID;
    if (src_offset > src->size || size > src->size - src_offset) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!stream || stream->dev != dst->dev) return ACE_ERROR_INVALID;
    return ace_copy_async_range(dst, dst_offset, src, src_offset, size, stream);
}

ace_error_t ace_buffer_memset_async(ace_buffer_t buf, size_t offset, int value,
                                    size_t size, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (offset > buf->size || size > buf->size - offset) return ACE_ERROR_INVALID;
    if (size == 0) return ACE_OK;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->dev->backend) return ACE_ERROR_BACKEND;

    const ace_backend_ops_t* ops = &buf->dev->backend->ops;
    if (ops->mem_ext && ops->mem_ext->memset_async) {
        return ops->mem_ext->memset_async(buf->dev->handle, buf->ptr, buf->offset + offset,
                                          value, size, stream->handle);
    }
    /* 无异步填充：排空流后同步填充，保持流序与视图语义 */
    ace_error_t err = ace_stream_sync(stream);
    if (err != ACE_OK) return err;
    if (ops->mem_memset) {
        return ops->mem_memset(buf->dev->handle, buf->ptr, buf->offset + offset,
                               value, size);
    }
    /* 后端无 memset：经主机暂存按字节填充后写入目标视图区间 */
    unsigned char* tmp = ace_host_staging(size);
    if (!tmp) return ACE_ERROR_MEM;
    memset(tmp, value & 0xFF, size);
    if (!ops->mem_write) return ACE_ERROR_BACKEND;
    err = ops->mem_write(buf->dev->handle, buf->ptr, tmp, buf->offset + offset, size);
    if (size > 64u * 1024u * 1024u) free(tmp);
    return err;
}

ace_error_t ace_buffer_copy_2d_async(ace_buffer_t dst, size_t dst_offset,
                                     size_t dst_pitch, ace_buffer_t src,
                                     size_t src_offset, size_t src_pitch,
                                     size_t width, size_t height,
                                     ace_stream_t stream) {
    if (!dst || !src || !dst->dev || !src->dev) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(dst->size, dst_offset, dst_pitch, width, height)) return ACE_ERROR_INVALID;
    if (!ace_2d_bounds_ok(src->size, src_offset, src_pitch, width, height)) return ACE_ERROR_INVALID;
    if (width == 0 || height == 0) return ACE_OK;
    if (!stream || stream->dev != dst->dev) return ACE_ERROR_INVALID;
    if (!dst->dev->backend || !src->dev->backend) return ACE_ERROR_BACKEND;

    if (dst->dev == src->dev) {
        const ace_backend_ops_t* ops = &dst->dev->backend->ops;
        if (ops->mem_ext && ops->mem_ext->copy_2d_async) {
            return ops->mem_ext->copy_2d_async(dst->dev->handle, dst->ptr,
                                               dst->offset + dst_offset,
                                               dst_pitch, src->ptr,
                                               src->offset + src_offset, src_pitch,
                                               width, height, stream->handle);
        }
    }
    /* 逐行回退：同设备走 copy_async，跨设备走 peer 拷贝（均已视图感知） */
    for (size_t r = 0; r < height; r++) {
        ace_error_t err = ace_copy_async_range(dst, dst_offset + r * dst_pitch,
                                               src, src_offset + r * src_pitch,
                                               width, stream);
        if (err != ACE_OK) return err;
    }
    return ACE_OK;
}

ace_error_t ace_device_can_access_peer(ace_device_t dev, ace_device_t peer,
                                       int* supported) {
    if (!dev || !peer || !supported) return ACE_ERROR_INVALID;
    *supported = 0;
    if (!dev->backend || dev->backend != peer->backend) return ACE_ERROR_NOT_SUPPORTED;
    if (!dev->backend->ops.mem_ext || !dev->backend->ops.mem_ext->can_access_peer)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->can_access_peer(dev->handle, peer->handle, supported);
}

ace_error_t ace_device_enable_peer(ace_device_t dev, ace_device_t peer) {
    if (!dev || !peer) return ACE_ERROR_INVALID;
    if (!dev->backend || dev->backend != peer->backend) return ACE_ERROR_NOT_SUPPORTED;
    if (!dev->backend->ops.mem_ext || !dev->backend->ops.mem_ext->enable_peer)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->enable_peer(dev->handle, peer->handle);
}

ace_error_t ace_buffer_export_mem_handle(ace_buffer_t buf, void** handle_out) {
    if (!buf || !buf->dev || !handle_out) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->export_mem_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->export_mem_handle(buf->dev->handle,
                                                         buf->ptr, handle_out);
}

ace_error_t ace_buffer_release_mem_handle(ace_device_t dev, void* handle) {
    if (!dev || !handle) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->release_mem_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    dev->backend->ops.mem_ext->release_mem_handle(dev->handle, handle);
    return ACE_OK;
}

ace_error_t ace_buffer_import_mem_handle(ace_device_t dev, const void* handle,
                                         void** ptr_out, size_t* size_out) {
    if (!dev || !handle || !ptr_out) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->import_mem_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->import_mem_handle(dev->handle, handle,
                                                    ptr_out, size_out);
}

ace_error_t ace_buffer_release_mapped_ptr(ace_device_t dev, void* ptr) {
    if (!dev || !ptr) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->release_mapped_ptr)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->release_mapped_ptr(dev->handle, ptr);
}

ace_error_t ace_buffer_alloc_managed(ace_device_t dev, size_t size, ace_buffer_t* buf) {
    if (!dev || !buf) return ACE_ERROR_INVALID;
    /* 无统一内存后端的设备（CPU/OpenCL/Vulkan 等）自动退化为常规设备分配：
     * 缓冲区语义等价（可读写、可参与内核），仅失去自动主机迁移优化。 */
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->alloc_managed)
        return ace_buffer_alloc(dev, size, buf);

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.mem_ext->alloc_managed(dev->handle, size, &b->ptr);
    if (err != ACE_OK) {
        free(b);
        return err;
    }
    b->dev = dev;
    b->size = size;
    b->owned = 1;
    *buf = b;
    return ACE_OK;
}

ace_error_t ace_buffer_alloc_async(ace_device_t dev, size_t size, ace_buffer_t* buf,
                                   ace_stream_t stream) {
    if (!dev || !buf || !stream) return ACE_ERROR_INVALID;
    if (stream->dev != dev) return ACE_ERROR_INVALID;
    /* 无流序分配的后端退化为常规设备分配（常规路径已带缓冲复用池），
     * 语义等价，调用方无需区分流序能力。 */
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->alloc_async)
        return ace_buffer_alloc(dev, size, buf);

    ace_buffer_t b = (ace_buffer_t)calloc(1, sizeof(*b));
    if (!b) return ACE_ERROR_MEM;
    b->dev = dev;
    b->size = size;
    b->owned = 1;

    ace_error_t err = dev->backend->ops.mem_ext->alloc_async(dev->handle, size, &b->ptr,
                                                             stream->handle);
    if (err != ACE_OK) {
        free(b);
        return err;
    }
    *buf = b;
    return ACE_OK;
}

ace_error_t ace_buffer_free_async(ace_buffer_t buf, ace_stream_t stream) {
    if (!buf || !buf->dev) return ACE_ERROR_INVALID;
    if (!stream || stream->dev != buf->dev) return ACE_ERROR_INVALID;
    if (!buf->owned) { free(buf); return ACE_OK; }
    if (buf->dev->backend && buf->dev->backend->ops.mem_ext &&
        buf->dev->backend->ops.mem_ext->free_async) {
        buf->dev->backend->ops.mem_ext->free_async(buf->dev->handle, buf->ptr, stream->handle);
        free(buf);
        return ACE_OK;
    }
    /* 无流序释放：先排空 stream 再归还常规分配，流序与所有权语义一致 */
    ace_error_t err = ace_stream_sync(stream);
    if (err != ACE_OK) return err;
    ace_buffer_free(buf);
    return ACE_OK;
}

ace_error_t ace_host_alloc(ace_device_t dev, size_t size, unsigned int flags,
                           void** host_ptr, void** dev_ptr) {
    if (dev_ptr) *dev_ptr = NULL;
    if (!dev || !host_ptr) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_alloc)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->host_alloc(dev->handle, size, flags, host_ptr, dev_ptr);
}

void ace_host_free(ace_device_t dev, void* host_ptr) {
    if (!dev || !host_ptr) return;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_free)
        return;
    dev->backend->ops.mem_ext->host_free(dev->handle, host_ptr);
}

ace_error_t ace_host_register(ace_device_t dev, void* host_ptr, size_t size,
                              unsigned int flags, void** dev_ptr) {
    if (dev_ptr) *dev_ptr = NULL;
    if (!dev || !host_ptr || size == 0) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_register)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->host_register(dev->handle, host_ptr, size, flags, dev_ptr);
}

ace_error_t ace_host_unregister(ace_device_t dev, void* host_ptr) {
    if (!dev || !host_ptr) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->host_unregister)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->host_unregister(dev->handle, host_ptr);
}

ace_error_t ace_buffer_prefetch(ace_buffer_t buf, ace_device_t target) {
    if (!buf || !buf->dev || !target) return ACE_ERROR_INVALID;
    /* 预取是性能提示：即使后端无原生预取、或当前缓冲并非可迁移的统一内存，
     * 也不向调用方报错（例如 cuMemPrefetchAsync 对常规显存返回 INVALID_VALUE）。 */
    if (buf->dev->backend && buf->dev->backend->ops.mem_ext &&
        buf->dev->backend->ops.mem_ext->prefetch)
        (void)buf->dev->backend->ops.mem_ext->prefetch(buf->dev->handle, buf->ptr,
                                                       target->handle);
    return ACE_OK;
}

/* 一次性运行时原生能力查询：只标记不可跨后端模拟的互操作能力。
 * 可移植能力（视图异步内核/读写、managed/流序分配等价回退、提示型 API、
 * 基础流/事件/图查询与回调、memset）由核心层自适应保证，无需查询。 */
uint64_t ace_runtime_caps(ace_device_t dev) {
    if (!dev || !dev->backend) return 0;
    return dev->backend->ops.runtime_caps;
}

/* ============================================================================
 * Native kernel pass-through
 * ============================================================================ */

ace_error_t ace_native_module_load(ace_device_t dev,
                                   const ace_native_module_desc_t* desc,
                                   ace_module_t* module) {
    if (!dev || !desc || !module || !desc->image) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.native ||
        !dev->backend->ops.native->module_load)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_module_t m = (ace_module_t)calloc(1, sizeof(*m));
    if (!m) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.native->module_load(dev->handle, desc->image,
                                                        desc->image_size,
                                                        desc->fmt, &m->handle);
    if (err != ACE_OK) {
        free(m);
        return err;
    }
    m->dev = dev;
    *module = m;
    return ACE_OK;
}

ace_error_t ace_native_module_load_file(ace_device_t dev, const char* path,
                                        ace_device_type_t device_type,
                                        ace_module_t* module) {
    (void)device_type;
    if (!dev || !path || !module) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.native ||
        !dev->backend->ops.native->module_load_file)
        return ACE_ERROR_NOT_SUPPORTED;

    ace_module_t m = (ace_module_t)calloc(1, sizeof(*m));
    if (!m) return ACE_ERROR_MEM;

    ace_error_t err = dev->backend->ops.native->module_load_file(dev->handle, path, &m->handle);
    if (err != ACE_OK) {
        free(m);
        return err;
    }
    m->dev = dev;
    *module = m;
    return ACE_OK;
}

void ace_native_module_destroy(ace_module_t module) {
    if (!module) return;
    /* Native kernels referencing this module remain in the registry but
     * become invalid after module destruction - caller must not launch them. */
    if (module->dev && module->dev->backend && module->dev->backend->ops.native &&
        module->dev->backend->ops.native->module_destroy) {
        module->dev->backend->ops.native->module_destroy(module->handle);
    }
    free(module);
}

ace_error_t ace_native_get_kernel(ace_module_t module, const char* name,
                                  ace_kernel_t* kernel) {
    if (!module || !name || !kernel) return ACE_ERROR_INVALID;
    if (!module->dev || !module->dev->backend || !module->dev->backend->ops.native ||
        !module->dev->backend->ops.native->get_kernel)
        return ACE_ERROR_NOT_SUPPORTED;

    void* func = NULL;
    ace_error_t err = module->dev->backend->ops.native->get_kernel(module->handle, name, &func);
    if (err != ACE_OK) return err;

    if (g_native_kernel_count >= MAX_NATIVE_KERNELS) return ACE_ERROR_MEM;

    native_kernel_t* nk = &g_native_kernels[g_native_kernel_count];
    nk->name = strdup(name);
    nk->module = module->handle;
    nk->func = func;
    nk->dev = module->dev;
    g_native_kernel_count++;

    *kernel = (ace_kernel_t)(intptr_t)(-(g_native_kernel_count));  /* negative = native */
    return ACE_OK;
}

ace_error_t ace_native_kernel_launch(ace_kernel_t kernel,
                                     ace_launch_config_t* cfg,
                                     void** args, const size_t* sizes, int nargs,
                                     ace_stream_t stream) {
    if (!kernel) return ACE_ERROR_INVALID;
    intptr_t kid = (intptr_t)kernel;
    if (kid >= 0) return ACE_ERROR_INVALID;  /* not a native kernel handle */

    int idx = (int)(-kid) - 1;
    if (idx < 0 || idx >= g_native_kernel_count) return ACE_ERROR_INVALID;

    native_kernel_t* nk = &g_native_kernels[idx];
    if (!nk->dev || !nk->dev->backend || !nk->dev->backend->ops.native ||
        !nk->dev->backend->ops.native->launch)
        return ACE_ERROR_NOT_SUPPORTED;

    void* stream_handle = NULL;
    if (stream) {
        if (stream->dev != nk->dev) return ACE_ERROR_INVALID;
        stream_handle = stream->handle;
    }

    /* Unwrap ace_buffer_t args to backend buffer objects, mirroring
     * ace_kernel_invoke's marshalling: for pointer args (sizes[i] == ACE_ARG_BUFFER),
     * replace the ace_buffer_t wrapper with its ->ptr field (which holds
     * the backend buffer object the backend knows how to dereference). */
    if (nargs < 0 || nargs > 32) return ACE_ERROR_INVALID;
    if (nargs > 0 && (!args || !sizes)) return ACE_ERROR_INVALID;

    void* processed_args[32];
    size_t processed_sizes[32];
    for (int i = 0; i < nargs; i++) {
        processed_sizes[i] = sizes[i];
        if (sizes[i] == ACE_ARG_BUFFER) {
            struct ace_buffer_* buf = (struct ace_buffer_*)args[i];
            /* 原生启动路径无偏移通道：视图参数统一 NOT_SUPPORTED，不静默回退 */
            if (buf && buf->offset != 0) return ACE_ERROR_NOT_SUPPORTED;
            processed_args[i] = buf ? buf->ptr : NULL;
        } else {
            processed_args[i] = args[i];
        }
    }

    return nk->dev->backend->ops.native->launch(nk->dev->handle, nk->func, cfg,
                                            processed_args, processed_sizes, nargs, stream_handle);
}

/* ============================================================================
 * Backend native access
 * ============================================================================ */

ace_error_t ace_backend_native_info(ace_device_t dev,
                                    ace_device_type_t* type,
                                    const char** backend_name,
                                    void** native_handle) {
    if (!dev) return ACE_ERROR_INVALID;
    if (!dev->backend) return ACE_ERROR_BACKEND;
    if (type) *type = dev->backend->ops.device_type;
    if (backend_name) *backend_name = dev->backend->ops.backend_name;
    if (native_handle) {
        if (!dev->backend->ops.mem_ext || !dev->backend->ops.mem_ext->device_native_handle)
            return ACE_ERROR_NOT_SUPPORTED;
        return dev->backend->ops.mem_ext->device_native_handle(dev->handle, native_handle);
    }
    return ACE_OK;
}

ace_error_t ace_device_native_handle(ace_device_t dev, void** native_handle) {
    if (!dev || !native_handle) return ACE_ERROR_INVALID;
    if (!dev->backend || !dev->backend->ops.mem_ext ||
        !dev->backend->ops.mem_ext->device_native_handle)
        return ACE_ERROR_NOT_SUPPORTED;
    return dev->backend->ops.mem_ext->device_native_handle(dev->handle, native_handle);
}

ace_error_t ace_buffer_native_ptr(ace_buffer_t buf, void** native_ptr) {
    if (!buf || !buf->dev || !native_ptr) return ACE_ERROR_INVALID;
    if (!buf->dev->backend || !buf->dev->backend->ops.mem_ext ||
        !buf->dev->backend->ops.mem_ext->buffer_native_ptr)
        return ACE_ERROR_NOT_SUPPORTED;
    return buf->dev->backend->ops.mem_ext->buffer_native_ptr(buf->ptr, native_ptr);
}
