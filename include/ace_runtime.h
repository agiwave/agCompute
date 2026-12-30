/**
 * @file ace_runtime.h
 * @brief AgCompute 运行时扩展 API v0.2
 *
 * 在 ace.h 基础内核模型之上，提供生产级运行时能力：
 *
 *   1. 异步执行：stream / event / graph（透传后端原生机制）
 *   2. 异步与跨设备内存：async 拷贝、跨设备分块/P2P、统一内存
 *   3. 预编译内核直通：加载 nvcc/hipcc/xcrun 等工具链产出的二进制，
 *      绕过 JIT，作为性能无损的生产路径（JIT 路径保留给通用/长尾设备）
 *   4. 后端原生扩展入口：后端未覆盖的能力可直接触达原生句柄
 *
 * 设计原则（自适应契约）：
 *   - 所有可移植能力由核心层内部消化后端差异，调用方无需判断支持与否：
 *     视图异步内核启动/读写（自动排空流后走带偏移路径）、managed/流序分配
 *     （自动退化为常规设备分配）、预取/图上传提示（no-op）、基础流/事件查询
 *     与宿主回调、memset 均保证返回 ACE_OK（或具体执行错误），不返回
 *     ACE_ERROR_NOT_SUPPORTED。
 *   - 仅语义上不可模拟的原生互操作（IPC 句柄、预编译原生模块、原生句柄、
 *     页锁定 MAPPED host、跨后端 P2P）保留 ACE_ERROR_NOT_SUPPORTED；调用方
 *     可在初始化期用 ace_runtime_caps(dev) 一次性查询，无需逐次试错。
 *   - 不透明句柄（ace_stream_t / ace_event_t / ace_graph_t / ace_module_t）
 *     由核心层分配，内部携带后端句柄，跨后端行为一致。
 *   - 与现有 ace_kernel_t 体系兼容：预编译模块经 ace_native_kernel_launch 启动，
 *     参数模型（buffer + 标量）与 ace_kernel_invoke 相同。
 */
#ifndef ACE_RUNTIME_H
#define ACE_RUNTIME_H

#include "ace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 扩展错误码
 * ============================================================================ */

#ifndef ACE_ERROR_NOT_SUPPORTED
#define ACE_ERROR_NOT_SUPPORTED -10  /* 后端未实现该扩展能力 */
#endif
#ifndef ACE_ERROR_NO_PEER
#define ACE_ERROR_NO_PEER       -11  /* 设备间不支持 P2P 访问 */
#endif

/* 一次性运行时能力查询（初始化期调用，不进入内核 JIT 宏）：
 * 只标记不可跨后端模拟的原生互操作能力；位定义一旦发布不得复用。
 * 未置位时相应 API 必然返回 ACE_ERROR_NOT_SUPPORTED，调用方走可移植路径即可；
 * 置位仅表示该能力族存在，个别入口仍可能受设备/驱动条件限制而返回错误。 */
#define ACE_RUNTIME_CAP_IPC_HANDLE         (1ull << 0) /* 跨进程共享句柄导出/导入 */
#define ACE_RUNTIME_CAP_NATIVE_MODULE      (1ull << 1) /* 预编译二进制内核直通 */
#define ACE_RUNTIME_CAP_NATIVE_HANDLE      (1ull << 2) /* 原生设备/缓冲句柄触达 */
#define ACE_RUNTIME_CAP_PINNED_HOST        (1ull << 3) /* 页锁定且设备可见的主机内存 */
#define ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT  (1ull << 4) /* 设备侧流序等待内存值 */
#define ACE_RUNTIME_CAP_P2P                (1ull << 5) /* 同后端设备间 P2P 访问 */
#define ACE_RUNTIME_CAP_GRAPH_CAPTURE      (1ull << 6) /* 原生图捕获与重放 */

ACE_API uint64_t ace_runtime_caps(ace_device_t dev);

/* ============================================================================
 * Stream - 异步执行队列
 * ============================================================================ */

typedef struct ace_stream_* ace_stream_t;
typedef struct ace_event_* ace_event_t;

/* 创建设备上的异步流 */
ACE_API ace_error_t ace_stream_create(ace_device_t dev, ace_stream_t* stream);

/* 创建带优先级的异步流：priority 数值越小优先级越高；后端不支持优先级时回退为普通流。
 * 具体取值范围由后端决定，超出范围时后端应裁剪到合法区间。 */
ACE_API ace_error_t ace_stream_create_with_priority(ace_device_t dev, int priority,
                                                    ace_stream_t* stream);

/* 流序等待内存值（addr 为设备可见的映射主机地址或设备地址）：
 * ACE_STREAM_WAIT_VALUE_GEQ 表示等待 *addr >= value；不占用计算单元自旋，
 * 期间同一上下文的其它流仍可正常提交工作。无设备侧等待能力的后端返回
 * ACE_ERROR_NOT_SUPPORTED；可用 ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT 查询。 */
#define ACE_STREAM_WAIT_VALUE_GEQ 0x1u
ACE_API ace_error_t ace_stream_wait_value32(ace_stream_t stream, const void* addr,
                                            uint32_t value, unsigned int flags);

/* 销毁流（流上未完成任务行为由后端决定，建议先同步） */
ACE_API void ace_stream_destroy(ace_stream_t stream);

/* 等待流上所有已入队任务完成 */
ACE_API ace_error_t ace_stream_sync(ace_stream_t stream);

/* 在流上异步等待事件完成（不阻塞宿主；图捕获期间作为依赖边记录） */
ACE_API ace_error_t ace_stream_wait_event(ace_stream_t stream, ace_event_t event, unsigned int flags);

/* 非阻塞查询流是否已完成：完成返回 ACE_OK，未完成返回 ACE_ERROR_NOT_READY */
ACE_API ace_error_t ace_stream_query(ace_stream_t stream);

/* 查询流是否处于图捕获状态：*capturing 写入 1（捕获中）或 0（未捕获） */
ACE_API ace_error_t ace_stream_is_capturing(ace_stream_t stream, int* capturing);

/* 在流上此前工作完成后调用 fn(user_data)；捕获期间记录为图节点 */
ACE_API ace_error_t ace_stream_launch_host_func(ace_stream_t stream, void (*fn)(void*), void* user_data);

/* 在流上执行内核（异步；与 ace_kernel_invoke 相同的参数模型）。
 * 视图参数自动走带偏移启动，无异步入口的后端退化为同步启动，调用方无需分支。 */
ACE_API ace_error_t ace_kernel_invoke_async(ace_device_t dev, ace_kernel_t kernel,
                                            ace_dtype_t dtype, size_t n,
                                            void** args, const size_t* sizes, int nargs,
                                            ace_stream_t stream);

/* 与 ace_kernel_launch 相同的参数模型，但在指定流上异步执行；支持自定义
 * 3D grid/block 与共享内存配置。stream->dev 须与 dev 一致（或由首个 buffer 决定）。 */
ACE_API ace_error_t ace_kernel_launch_async(ace_device_t dev, ace_kernel_t kernel,
                                            ace_dtype_t dtype, ace_launch_config_t* config,
                                            void** args, const size_t* sizes, int nargs,
                                            ace_stream_t stream);

/* 包装外部运行时创建的原生流（hipStream_t / CUstream），零拷贝、不拥有句柄：
 * ace_stream_destroy 不会销毁底层原生流，生命周期仍由调用方管理。 */
ACE_API ace_error_t ace_stream_wrap_native(ace_device_t dev, void* native_stream,
                                           ace_stream_t* stream);

/* 包装外部运行时分配的原生设备指针（hipDevicePtr / CUdeviceptr），零拷贝、
 * 不拥有内存：ace_buffer_free 不会释放底层设备内存。 */
ACE_API ace_error_t ace_buffer_wrap_native(ace_device_t dev, void* native_ptr,
                                           size_t size, ace_buffer_t* buf);

/* ============================================================================
 * 统一启动网关（供宿主引擎完整接管计算后端）
 * ============================================================================
 * 宿主引擎在链接期把其原生内核启动入口（如 hipLaunchKernel / cudaLaunchKernel）
 * 重定向到 ACE 网关；网关统一持有 ACE 设备与流上下文、统计所有计算启动，
 * 并把尚未迁移到 ACE_KERNEL 的已编译内核经回调转发到原生实现（性能零回退）。
 * 已迁移算子直接走 ace_kernel_launch_async，两条路径共享 ACE 的设备/流管理。 */
typedef ace_error_t (*ace_gateway_native_fn)(const void* func,
                                             const size_t grid[3], const size_t block[3],
                                             void** args, size_t shared_mem, void* stream);

ACE_API ace_error_t ace_gateway_launch(const void* func,
                                       const size_t grid[3], const size_t block[3],
                                       void** args, size_t shared_mem, void* native_stream,
                                       ace_gateway_native_fn native);
/* 与 ace_gateway_launch 相同，但在调用方已持有的 ACE 流上执行（不再包装原生流）。
 * 供只依赖 ACE 运行时的宿主引擎使用；stream 须非空且已绑定设备。 */
ACE_API ace_error_t ace_gateway_launch_on_stream(const void* func,
                                                 const size_t grid[3], const size_t block[3],
                                                 void** args, size_t shared_mem,
                                                 ace_stream_t stream,
                                                 ace_gateway_native_fn native);
/* 热算子路由兼容性判定回调：返回非 0 表示可用 ACE_KERNEL 执行，
 * 返回 0 表示该次启动参数不满足 ABI/形状约束，交回原生内核。 */
typedef int (*ace_gateway_filter_fn)(const void* func,
                                     const size_t grid[3], const size_t block[3],
                                     void** args, size_t shared_mem, void* native_stream);

/* 把一个已迁移到 ACE_KERNEL 的热算子登记到网关。
 * native_func : 宿主原生启动入口收到的 func（与 <<<...>>> 一致）
 * kernel      : 对应的 ACE_KERNEL 句柄
 * arg_sizes   : 与宿主内核参数一一对应；>0 表示该参数的字节数（值传递），
 *               ACE_ARG_BUFFER(0) 表示该参数为设备指针（args[i] 为指向指针的指针）
 * filter      : 可选的形状/ABI 兼容判定，NULL 表示始终路由
 * 重复登记同一个 native_func 会更新映射。 */
ACE_API ace_error_t ace_gateway_register_kernel(const void* native_func,
                                                ace_kernel_t kernel,
                                                ace_dtype_t dtype,
                                                const size_t* arg_sizes, int nargs,
                                                ace_gateway_filter_fn filter);
/* 网关当前绑定的 ACE 设备（未初始化时按默认 GPU 后端自动绑定） */
ACE_API ace_device_t ace_gateway_device(void);
/* 累计经网关的启动次数（launches = ace_kernels + native_kernels） */
ACE_API void ace_gateway_stats(unsigned long long* launches,
                               unsigned long long* ace_kernels,
                               unsigned long long* native_kernels);

/* ============================================================================
 * 内核剖析回调（可选；默认关闭）
 * ============================================================================
 * 面向需要深度调优单个内核的调用方：注册后在每次内核启动时收到一条记录，
 * 包含内核名、设备、dtype、grid/block 与宿主侧启动耗时。
 *
 * 语义约定（跨后端一致）：
 *   - host_us 在启动时即时回报，回调不会为取设备侧耗时而阻塞启动流。
 *   - 不提供设备侧执行耗时：事件只表达完成点、不携带设备时间戳，
 *     五端统一如此，不提供只在部分后端成立的耗时字段。
 *   - 进程级单一回调槽；再次调用替换旧回调，cb = NULL 关闭剖析。
 *     关闭时启动热路径只有一次指针判空。
 *   - 覆盖 ace_kernel_invoke / ace_kernel_launch / ace_kernel_invoke_async /
 *     ace_kernel_launch_async 以及网关（含回退到原生内核的启动）。
 * ============================================================================ */
#define ACE_PROFILE_HOST   0x1u   /* 回报宿主侧启动耗时（微秒） */

typedef struct ace_kernel_profile_record_s {
    char kernel_name[64];          /* 内核名（值拷贝；原生回退为 "native:0x..."） */
    ace_device_t device;
    ace_dtype_t dtype;
    size_t grid[3];
    size_t block[3];
    double host_us;                /* 本次启动 API 的宿主侧耗时（微秒） */
    unsigned long long seq;        /* 单调序号 */
    int status;                    /* ACE_OK 或启动错误码 */
} ace_kernel_profile_record_t;

typedef void (*ace_kernel_profile_cb)(const ace_kernel_profile_record_t* record,
                                      void* user_data);

ACE_API void ace_kernel_profile_set(ace_kernel_profile_cb cb, unsigned int flags,
                                    void* user_data);

/* ============================================================================
 * Event - 流间同步点
 * ============================================================================ */

/* 创建事件（flags 保留为 0） */
ACE_API ace_error_t ace_event_create(ace_device_t dev, int flags, ace_event_t* event);

/* 销毁事件 */
ACE_API void ace_event_destroy(ace_event_t event);

/* 在流上记录事件 */
ACE_API ace_error_t ace_event_record(ace_stream_t stream, ace_event_t event);

/* 阻塞等待事件完成 */
ACE_API ace_error_t ace_event_sync(ace_event_t event);

/* 非阻塞查询事件是否完成：完成返回 ACE_OK，未完成返回 ACE_ERROR_NOT_READY */
ACE_API ace_error_t ace_event_query(ace_event_t event);

/* ============================================================================
 * Graph - 内核序列捕获与重放（decode 阶段性能关键）
 * ============================================================================ */

typedef struct ace_graph_* ace_graph_t;

/* 在流上开始捕获（捕获期间该流上的 launch/copy 入队为图节点而非执行）。
 * 仅 CUDA/HIP 提供；可用 ACE_RUNTIME_CAP_GRAPH_CAPTURE 一次性查询。 */
ACE_API ace_error_t ace_graph_begin_capture(ace_stream_t stream);

/* 结束捕获，生成可实例化的图 */
ACE_API ace_error_t ace_graph_end_capture(ace_stream_t stream, ace_graph_t* graph);

/* 取消捕获（出错路径） */
ACE_API ace_error_t ace_graph_cancel_capture(ace_stream_t stream);

/* 实例化图（生成可重放的执行体） */
ACE_API ace_error_t ace_graph_instantiate(ace_graph_t graph, void** exec);

/* 在流上重放已实例化的图 */
ACE_API ace_error_t ace_graph_launch(ace_stream_t stream, void* exec);

/* 预上传图到设备（性能提示；exec 由 ace_graph_instantiate 生成）。
 * 无原生上传的后端自动 no-op 返回 ACE_OK。 */
ACE_API ace_error_t ace_graph_upload(ace_stream_t stream, void* exec);

/* 销毁实例 */
ACE_API void ace_graph_exec_destroy(void* exec);

/* 销毁图对象 */
ACE_API void ace_graph_destroy(ace_graph_t graph);

/* ============================================================================
 * 异步与跨设备内存
 * ============================================================================ */

/* 主机到设备异步拷贝（在指定流上执行） */
ACE_API ace_error_t ace_buffer_write_async(ace_buffer_t buf, const void* data,
                                           size_t size, ace_stream_t stream);

/* 设备到主机异步拷贝（在指定流上执行） */
ACE_API ace_error_t ace_buffer_read_async(ace_buffer_t buf, void* data,
                                          size_t size, ace_stream_t stream);

/* 设备内异步拷贝（dst/src 为两个 ace_buffer_t，可带偏移）。
 * 同设备走后端直接拷贝；跨设备在后端支持 P2P 时走 peer 拷贝，否则经主机暂存。 */
ACE_API ace_error_t ace_buffer_copy_async(ace_buffer_t dst, size_t dst_offset,
                                          ace_buffer_t src, size_t src_offset,
                                          size_t size, ace_stream_t stream);

/* 缓冲区异步按字节填充（语义同 ace_buffer_memset） */
ACE_API ace_error_t ace_buffer_memset_async(ace_buffer_t buf, size_t offset, int value,
                                            size_t size, ace_stream_t stream);

/* 2D 异步拷贝（语义同 ace_buffer_copy_2d）；同设备优先使用后端的 2D 拷贝 */
ACE_API ace_error_t ace_buffer_copy_2d_async(ace_buffer_t dst, size_t dst_offset,
                                             size_t dst_pitch, ace_buffer_t src,
                                             size_t src_offset, size_t src_pitch,
                                             size_t width, size_t height,
                                             ace_stream_t stream);

/* 查询两设备间是否支持 P2P 直接访问 */
ACE_API ace_error_t ace_device_can_access_peer(ace_device_t dev, ace_device_t peer,
                                               int* supported);

/* 启用对 peer 设备的 P2P 访问（单向） */
ACE_API ace_error_t ace_device_enable_peer(ace_device_t dev, ace_device_t peer);

/* 导出 buffer 的跨进程共享内存句柄。handle_out 为 ACE 分配的进程内不透明
 * 句柄对象，使用完毕调用 ace_buffer_release_mem_handle 释放（不释放底层 buffer）。
 * 不支持的后端返回 ACE_ERROR_NOT_SUPPORTED（查 ACE_RUNTIME_CAP_IPC_HANDLE）。 */
ACE_API ace_error_t ace_buffer_export_mem_handle(ace_buffer_t buf, void** handle_out);

/* 释放 ace_buffer_export_mem_handle 返回的句柄对象（不释放底层 buffer）。
 * dev 须为导出该句柄的设备。不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_buffer_release_mem_handle(ace_device_t dev, void* handle);

/* 导入句柄，得到本进程可用的设备指针（裸设备指针，非 ace_buffer_t；
 * 后端支持 ace_buffer_wrap_native 时可包装为 buffer 参与内核调用）。
 * size_out 可为 NULL（后端不携带大小时写 0）。
 * 使用完毕调用 ace_buffer_release_mapped_ptr(dev, ptr) 解除映射。
 * 不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_buffer_import_mem_handle(ace_device_t dev, const void* handle,
                                                 void** ptr_out, size_t* size_out);

/* 释放 ace_buffer_import_mem_handle 得到的设备指针映射（ptr 为 import 的输出，
 * dev 须与 import 时一致）。不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_buffer_release_mapped_ptr(ace_device_t dev, void* ptr);

/* 统一内存分配（CPU/GPU 共享指针）；无统一内存的后端自动退化为常规设备分配，
 * 语义等价，调用方无需区分。 */
ACE_API ace_error_t ace_buffer_alloc_managed(ace_device_t dev, size_t size,
                                             ace_buffer_t* buf);

/* 流序异步设备内存分配/释放：与指定 stream 上的工作保持顺序，不阻塞宿主线程，
 * 图已启动或图捕获期间也可安全调用。分配出的 buffer 应使用 ace_buffer_free_async 释放。
 * 无流序分配的后端自动退化为常规同步分配/释放（先排空 stream）。 */
ACE_API ace_error_t ace_buffer_alloc_async(ace_device_t dev, size_t size,
                                           ace_buffer_t* buf, ace_stream_t stream);
ACE_API ace_error_t ace_buffer_free_async(ace_buffer_t buf, ace_stream_t stream);

/* 页锁定主机内存（host-pinned），用于高效异步传输与主机-设备共享。
 * flags 可取 ACE_HOST_ALLOC_PORTABLE / ACE_HOST_ALLOC_MAPPED 组合；请求
 * MAPPED 时内存对设备可见且保持一致（可安全用于主机-设备自旋通信）。
 * dev_ptr 可为 NULL；非 NULL 时仅当请求 MAPPED 写入设备侧可访问别名，
 * 否则写入 NULL。不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
#define ACE_HOST_ALLOC_PORTABLE 0x1u
#define ACE_HOST_ALLOC_MAPPED   0x2u
ACE_API ace_error_t ace_host_alloc(ace_device_t dev, size_t size, unsigned int flags,
                                   void** host_ptr, void** dev_ptr);
ACE_API void ace_host_free(ace_device_t dev, void* host_ptr);

/* 将已存在的主机内存注册为设备可访问（零拷贝）。flags 与 dev_ptr 语义同
 * ace_host_alloc；不再需要时成对调用 ace_host_unregister。
 * 不支持的后端返回 ACE_ERROR_NOT_SUPPORTED。 */
ACE_API ace_error_t ace_host_register(ace_device_t dev, void* host_ptr, size_t size,
                                      unsigned int flags, void** dev_ptr);
ACE_API ace_error_t ace_host_unregister(ace_device_t dev, void* host_ptr);

/* 提示运行时将 buffer 数据预取到指定设备（UVM 场景） */
ACE_API ace_error_t ace_buffer_prefetch(ace_buffer_t buf, ace_device_t target);

/* ============================================================================
 * 预编译内核直通（性能无损路径）
 * ============================================================================ */

/* 预编译模块描述：
 *   image    - 工具链产出的二进制镜像（CUDA fatbin / HIP hsaco / Metal lib 等）
 *   image_size
 *   fmt      - 镜像格式提示："fatbin" | "hsaco" | "metallib" | "auto"
 *              "auto" 时后端按魔数/扩展名自行判断
 *   device_type - 镜像对应的设备类型（ACE_DEVICE_CUDA 等）
 */
typedef struct {
    const void* image;
    size_t image_size;
    const char* fmt;
    ace_device_type_t device_type;
} ace_native_module_desc_t;

/* 预编译内核入口描述 */
typedef struct {
    const char* name;   /* 镜像内的内核符号名 */
} ace_native_kernel_desc_t;

typedef struct ace_module_* ace_module_t;

/* 从内存镜像加载预编译模块（绑定到设备） */
ACE_API ace_error_t ace_native_module_load(ace_device_t dev,
                                           const ace_native_module_desc_t* desc,
                                           ace_module_t* module);

/* 从文件加载预编译模块 */
ACE_API ace_error_t ace_native_module_load_file(ace_device_t dev, const char* path,
                                                ace_device_type_t device_type,
                                                ace_module_t* module);

/* 销毁模块 */
ACE_API void ace_native_module_destroy(ace_module_t module);

/* 查询模块中的内核（按符号名）；返回的原生内核句柄仅用于
 * ace_native_kernel_launch，传给 ace_kernel_invoke/launch 返回 ACE_ERROR_INVALID。 */
ACE_API ace_error_t ace_native_get_kernel(ace_module_t module, const char* name,
                                          ace_kernel_t* kernel);

/* 在指定流上启动预编译内核（异步）；stream 可为 NULL（默认流）。
 * sizes 为每参数大小数组（字节数，ACE_ARG_BUFFER(0) 表示 buffer），与 ace_kernel_invoke 相同。 */
ACE_API ace_error_t ace_native_kernel_launch(ace_kernel_t kernel,
                                             ace_launch_config_t* cfg,
                                             void** args, const size_t* sizes, int nargs,
                                             ace_stream_t stream);

/* ============================================================================
 * 后端原生扩展入口
 * ============================================================================ */

/* 返回后端类型与版本信息（用于能力探测与日志） */
ACE_API ace_error_t ace_backend_native_info(ace_device_t dev,
                                            ace_device_type_t* type,
                                            const char** backend_name,
                                            void** native_handle);

/* 触达后端原生句柄：
 *   CUDA  - native_handle 为 CUdevice
 *   HIP   - 为 hipDevice_t
 *   其他后端暂未定义，返回 NOT_SUPPORTED
 * 供特化代码（PDL、green context、厂商专有 API）直接调用驱动。
 */
ACE_API ace_error_t ace_device_native_handle(ace_device_t dev, void** native_handle);

/* 触达 buffer 的原生设备指针（CUdeviceptr / hipDevicePtrmem_t 等） */
ACE_API ace_error_t ace_buffer_native_ptr(ace_buffer_t buf, void** native_ptr);

#ifdef __cplusplus
}
#endif

#endif /* ACE_RUNTIME_H */
