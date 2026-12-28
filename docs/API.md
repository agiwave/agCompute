# AgCompute API 参考

## 概述

AgCompute 是一个跨平台 GPU 计算框架，采用表驱动架构设计，让用户轻松编写跨 GPU 内核。

### 核心设计理念

**不提供预置内核**，只提供让用户方便编写自己内核的工具。

### 架构特点

- **表驱动设计**: 所有后端采用统一的数据类型表和内核操作表
- **高内聚**: 每个操作的完整实现在一个 inject 函数内
- **低耦合**: 类型和操作完全隔离
- **易扩展**: 添加新类型只需在类型表中添加条目

## 快速开始

### 1. 定义内核

```c
#include "ace.h"

ACE_KERNEL(vec_add,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);
```

### 2. 选择设备

```c
ace_device_t dev;
ace_device_get(ACE_DEVICE_CUDA, 0, &dev);  // 或 OPENCL/VULKAN
```

### 3. 执行内核

#### 方式一：使用 ACE_INVOKE 宏（推荐）

```c
const int N = 1000;
float a[N], b[N], c[N];

ace_buffer_t ba, bb, bc;
ace_buffer_alloc(dev, N * sizeof(float), &ba);
ace_buffer_alloc(dev, N * sizeof(float), &bb);
ace_buffer_alloc(dev, N * sizeof(float), &bc);

ace_buffer_write(ba, a, N * sizeof(float));
ace_buffer_write(bb, b, N * sizeof(float));

/* 使用 ACE_INVOKE 宏 - 自动处理参数类型 */
int n = N;  /* 注意：标量参数必须是变量，不能是字面量 */
ACE_INVOKE(dev, vec_add, ACE_DTYPE_FLOAT32, N, n, ba, bb, bc);
ace_device_sync(dev);

ace_buffer_read(bc, c, N * sizeof(float));
ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
ace_device_release(dev);
```

#### 方式二：使用原始 API

```c
int n = N;
void* args[] = {&n, ba, bb, bc};
size_t sizes[] = {sizeof(int), 0, 0, 0};  /* 0 表示 buffer */

ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32, N, args, sizes, 4);
ace_device_sync(dev);
```

> **重要提示**：`ACE_INVOKE` 宏的标量参数必须是**左值（变量）**，不能是字面量或表达式。
> - ✅ 正确：`int n = 100; ACE_INVOKE(..., n, ...);`
> - ❌ 错误：`ACE_INVOKE(..., 100, ...);`
> - ❌ 错误：`ACE_INVOKE(..., N + 1, ...);`
> 
> 如需传递字面量或表达式，请先赋值给局部变量。

---

## 命名规范

所有对外输出符号统一遵守 `ace_<模块>_<动作>[_<类型后缀>]`（全小写下划线，模块前缀必填）：

| 前缀 | 用途 |
|------|------|
| `ace_device_*` | 设备管理（count / get / props / release / sync） |
| `ace_buffer_*` | 缓冲区管理（alloc / free / write / read / copy / ...） |
| `ace_kernel_*` | 内核注册与执行（register / register_cpu / invoke / launch） |
| `ace_dtype_*` | 数据类型辅助（size / name） |
| `ace_quant_*` | 量化/打包布局辅助（layout_valid / block_count / byte_size） |
| `ace_launch_*` | 调度配置辅助（1d / 2d / 3d） |
| `ace_error_*` | 错误辅助（string） |
| `ace_stream_*` / `ace_event_*` / `ace_graph_*` / `ace_native_*` / `ace_backend_*` | 运行时能力（见 `ace_runtime.h`） |
| `ace_cpu_*` | CPU 后端内部原语（由 `ace_core` 导出，供头文件薄转发，用户不直接调用） |

- 主机侧 16 位浮点转换：`ace_float_to_float16` / `ace_float16_to_float` / `ace_float_to_bfloat16` / `ace_bfloat16_to_float`（与 `ace_float16_t` / `ace_bfloat16_t` 类型名一致）；内核内原语为 `k_*` 形式（五端统一）。
- 类型 `ace_<名称>_t`，回调类型 `ace_<名称>_fn`，宏/枚举常量 `ACE_<模块>_<名称>`。

---

## 核心 API

### 设备管理

```c
/* 获取设备数量（type=ACE_DEVICE_ALL 遍历所有后端） */
ace_error_t ace_device_count(ace_device_type_t type, int* count);

/* 获取设备 */
ace_error_t ace_device_get(ace_device_type_t type, int idx, ace_device_t* dev);

/* 释放设备 */
void ace_device_release(ace_device_t dev);

/* 获取设备属性（通用元信息：arch/integrated/计算能力/共享内存/L2/位宽/时钟/PCI） */
ace_error_t ace_device_props(ace_device_t dev, ace_device_props_t* props);

/* 查询设备可用/总内存（字节）；后端不支持返回 ACE_ERROR_NOT_SUPPORTED */
ace_error_t ace_device_memory_info(ace_device_t dev, size_t* free_bytes, size_t* total_bytes);
```

**设备类型：**
```c
typedef enum {
    ACE_DEVICE_CPU    = 0,   /* 统一内核静态执行 */
    ACE_DEVICE_CUDA   = 1,
    ACE_DEVICE_OPENCL = 2,
    ACE_DEVICE_VULKAN = 3,
    ACE_DEVICE_METAL  = 4,   /* 未实现 */
    ACE_DEVICE_HIP    = 5,
    ACE_DEVICE_ALL    = 6,   /* 遍历所有可用设备 */
    ACE_DEVICE_COUNT  = 7,
} ace_device_type_t;
```

**说明：**
- 越界或枚举哨兵（`ACE_DEVICE_COUNT` 等）不是有效设备类型，`ace_device_count` / `ace_device_get` 返回 `ACE_ERROR_INVALID`；`count` 在错误路径下写 `0`。
- 有效类型但当前进程未加载对应后端（如未实现/未加载的 Metal）时，`ace_device_count` 返回 `ACE_OK` 且 `count = 0`。

**示例：**
```c
/* 遍历所有设备 */
int count;
ace_device_count(ACE_DEVICE_ALL, &count);
for (int i = 0; i < count; i++) {
    ace_device_t dev;
    ace_device_get(ACE_DEVICE_ALL, i, &dev);
    
    ace_device_props_t props;
    ace_device_props(dev, &props);
    printf("Device: %s\n", props.name);
    
    ace_device_release(dev);
}
```

---

### 内存管理

```c
/* 分配设备内存 */
ace_error_t ace_buffer_alloc(ace_device_t dev, size_t size, ace_buffer_t* buf);

/* 释放设备内存 */
void ace_buffer_free(ace_buffer_t buf);

/* 写入数据到设备（异步） */
ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size);

/* 从设备读取数据（自动同步） */
ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size);

/* 拷贝缓冲区数据（同设备后端直拷，跨设备经主机暂存） */
ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);

/* 按字节填充缓冲区间 [offset, offset+size) 为 value 的低 8 位 */
ace_error_t ace_buffer_memset(ace_buffer_t buf, size_t offset, int value, size_t size);

/* 2D 设备内拷贝：按行跨度 pitch 拷贝 width 字节 x height 行 */
ace_error_t ace_buffer_copy_2d(ace_buffer_t dst, size_t dst_offset, size_t dst_pitch,
                               ace_buffer_t src, size_t src_offset, size_t src_pitch,
                               size_t width, size_t height);
```

读写与拷贝都会检查 `size <= buffer.size`，越界返回 `ACE_ERROR_INVALID`。
异步版本（`ace_buffer_memset_async` / `ace_buffer_copy_2d_async`）、`ace_buffer_copy_async`
（跨设备优先 P2P）、`ace_host_register` / `ace_host_unregister` 与 `ace_graph_upload`
见 `ace_runtime.h`。

**示例：**
```c
ace_buffer_t buf;
ace_buffer_alloc(dev, 1024 * sizeof(float), &buf);

float data[1024];
// ... 初始化数据 ...

ace_buffer_write(buf, data, sizeof(data));  // 异步写入
// ... 执行内核 ...
ace_buffer_read(buf, data, sizeof(data));   // 读取（自动同步）

ace_buffer_free(buf);
```

---

### 内核管理

```c
/* 注册内核（通常使用 ACE_KERNEL 宏） */
ace_kernel_t ace_kernel_register(const char* name, const char* src);

/* 执行内核 */
ace_error_t ace_kernel_invoke(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, size_t n,
    void** args, const size_t* sizes, int nargs);

/* 执行内核（自定义 3D 调度） */
ace_error_t ace_kernel_launch(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype,
    ace_launch_config_t* config, void** args, int* types, int nargs);
```

**参数大小（`sizes` 数组）：**
- 正数：标量参数的字节数，如 `sizeof(int)`、`sizeof(float)`
- `ACE_ARG_BUFFER` (0)：缓冲区 (`ace_buffer_t`)

**示例：**
```c
// 2 个标量 + 2 个缓冲区
int n = N;
float alpha = 2.0f;
void* args[] = {&n, &alpha, buf_a, buf_c};
size_t sizes[] = {sizeof(int), sizeof(float), ACE_ARG_BUFFER, ACE_ARG_BUFFER};

ace_kernel_invoke(dev, kernel, ACE_DTYPE_FLOAT32, N, args, sizes, 4);
```

---

### 同步

```c
/* 等待设备上所有操作完成 */
ace_error_t ace_device_sync(ace_device_t dev);
```

**注意**: `ace_buffer_read` 会自动同步，通常不需要显式调用 `ace_device_sync`。

---

### 跨后端运行时契约

运行时扩展 API（`ace_runtime.h`）在后端间遵循统一约定，上层代码不需要按设备分支：

- **设备属性**（`ace_device_props`）：`name` / `vendor` / `arch` / `total_memory` /
  `max_threads` / `compute_units` / `max_shared_memory` 在所有后端均有效；
  `warp_size` 给出确定的 wave 宽度（无跨线程 shuffle 的后端或退化路径为 `1`，不会为 `0`）。
  未知的可选字段为 `0` / 空串。
- **设备能力编译宏**（`ACE_DEVICE_MAX_SHARED_MEMORY` / `ACE_DEVICE_MAX_THREADS` /
  `ACE_DEVICE_COMPUTE_UNITS` / `ACE_DEVICE_WARP_SIZE`）：GPU 后端按设备实际值注入，
  与 `ace_device_props` 一致；CPU 为静态编译，`ACE_DEVICE_COMPUTE_UNITS` 是保守下界（`1`）。
- **流与事件**：`ace_stream_*` 与 `ace_event_*`（`create` / `record` / `sync` / `query`）
  在所有后端可用。事件的完成点是「`record` 之前入队的流工作已完成」，
  因此 `ace_event_sync` 是真正的 GPU 完成等待，`ace_event_query` 未完成返回
  `ACE_ERROR_NOT_READY`。事件只表达完成点、不携带设备侧时间戳，五端统一不提供
  设备侧耗时测量。`ace_stream_wait_event` 要求「不阻塞宿主」，Vulkan 在
  `vkQueueSubmit` 上挂等待边实现，五端均可用。
  图捕获（`ace_graph_*`）仅在 CUDA/HIP 提供，其余后端返回 `ACE_ERROR_NOT_SUPPORTED`。
- **异步内核调用**：`ace_kernel_invoke_async` / `ace_kernel_launch_async` 在所有后端可用；
  没有原生异步入口的后端（如 CPU）退化为同步启动，随后 `ace_stream_sync` 仍成功。
- **缓冲区包装**：`ace_buffer_wrap_native` 生成的包装对象不拥有原生内存，
  `ace_buffer_free` 只释放包装对象本身；后端不支持原生包装时返回
  `ACE_ERROR_NOT_SUPPORTED`，不会产生损坏的缓冲区。
- **同步启动的等待范围**：`ace_kernel_launch`（同步）只等待本次启动所在的
  默认流（CUDA `CU_STREAM_LEGACY` / HIP 默认流 / OpenCL 默认队列），不再调用
  设备级全上下文同步，避免无谓等待同设备上的其它异步流；CUDA/HIP/OpenCL 语义一致。

### 内核剖析回调（深度调优）

`ace_runtime.h` 提供可选的内核启动开销回调机制，用于定位宿主侧瓶颈：

```c
static void on_kernel(const ace_kernel_profile_record_t* r, void* ud) {
    printf("%s host=%.2fus status=%d\n", r->kernel_name, r->host_us, r->status);
}
ace_kernel_profile_set(on_kernel, ACE_PROFILE_HOST, NULL);
/* ... 启动内核（同步/异步/网关路径均覆盖） ... */
ace_kernel_profile_set(NULL, 0, NULL);  /* 关闭 */
```

- `ACE_PROFILE_HOST`：在启动 API 返回时即时回报宿主侧耗时（`host_us`），
  **绝不为了计时而阻塞启动流**。
- 不提供设备侧执行耗时：事件只表达完成点、不携带设备时间戳，五端统一如此，
  因此没有只在部分后端成立的耗时字段。需要测量设备侧耗时时用外部计时器
  包住 `ace_stream_sync`。
- 默认关闭；关闭时启动热路径只有一次回调指针判空。进程级单一回调槽，
  重复设置替换旧回调。记录中同时包含 `kernel_name` / `device` / `dtype` /
  `grid[3]` / `block[3]` / `seq` / `status`，供自动调优与火焰图使用。

---

## 宏

### ACE_KERNEL

定义泛型内核。

```c
ACE_KERNEL(name, code)
```

**类型占位符：**
- `ACE_T` - 内核元素类型，由启动时的 `dtype` 决定（如 `ACE_DTYPE_FLOAT32` → `float`）。
- 仅 `ACE_T` / `ACE_T2` 由框架注入；`T` / `T2` 不再是占位符，内核源码可自由用作局部变量或参数名。
- 其余保留标识符：`GID*` / `LID*` / `BID*` / `BSIZE*` / `GRID_*` / `NBLOCKS`、
  `K_ZERO` / `K_ONE` / `K_NEG_ONE`、`k_*` 内核原语、`atomic_*`、`BARRIER`、`ACE_SHARED`。

**内核内建变量与辅助函数：**
- `GID` / `GID_X` / `GID_Y` / `GID_Z` - 全局线程 ID（1D/2D/3D 一致）
- `LID` / `LID_X` / `LID_Y` / `LID_Z` - 局部线程 ID
- `BID` / `BID_X` / `BID_Y` / `BID_Z` - 工作组 ID
- `BSIZE` / `BSIZE_X` / `BSIZE_Y` / `BSIZE_Z` - 工作组大小
- `GRID_X` / `GRID_Y` / `GRID_Z` / `NBLOCKS` - 网格大小
- `k_to_float(x)` / `k_from_float(x)` - FP32 与内核数据类型转换
- `kexp` / `klog` / `kpow` / `ksqrt` / `krsqrt` / `ktanh` / `kabs` / `kmax` / `kmin` - 通用数学函数
- `ACE_SHARED(type, name, count)` - 工作组共享内存数组
- `BARRIER()` - 工作组屏障同步（GPU/OpenCL 原生 barrier；CPU 支持块级 OpenMP barrier，要求 `ACE_CPU_ENABLE_OPENMP`）

共享内存示例：
```c
ACE_KERNEL(reduce_sum,
    void reduce_sum(int n, ACE_T* out) {
        ACE_SHARED(float, smem, 64);
        smem[LID] = (GID < n) ? (float)GID : 0.0f;
        BARRIER();
        for (int s = 32; s > 0; s >>= 1) {
            if (LID < s) smem[LID] += smem[LID + s];
            BARRIER();
        }
        if (LID == 0) out[BID] = k_from_float(smem[0]);
    }
)
```

说明：
- `ACE_SHARED` 声明必须在工作组内所有线程中按相同顺序执行；共享数组总大小受设备共享内存限制。
- CPU 后端的块级模式由框架自动检测（内核源码出现 `ACE_SHARED(` 或 `BARRIER(` 时启用），每个 block 用 OpenMP 线程组执行；块大小请不超过线程数上限。
- `ACE_SHARED` / `BARRIER()` 已覆盖 CUDA / HIP / OpenCL / Vulkan / CPU 五端；OpenCL 动态 `cfg.shared_mem` 与 Vulkan 共享内存同样可用。

**示例：**
```c
ACE_KERNEL(vec_add,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);
```

### ACE_LOOP_UNROLL

可移植的循环展开注解，放在 `for` / `while` 语句之前。

```c
ACE_LOOP_UNROLL
for (int k = 0; k < 8; ++k) { ... }

ACE_LOOP_UNROLL_N(4)
for (int k = 0; k < n; ++k) { ... }
```

- `ACE_LOOP_UNROLL` 请求完整展开紧随其后的循环；`ACE_LOOP_UNROLL_N(n)` 请求按 `n` 展开（`1` 表示不展开），`n` 必须是编译期非负整数常量。
- 只是优化提示，不改变循环语义或结果；后端可以忽略或采用近似策略。
- 五端支持：CPU（Clang/GCC pragma）、CUDA/HIP（unroll pragma）、OpenCL（Clang 编译器展开，其余编译器忽略）、Vulkan（GLSL 无对应指令，翻译时移除，交由着色器编译器优化）。
- 因为 `ACE_KERNEL` 的源码会经过宏字符串化，不能直接在内核源码里写 `#pragma`；需要控制展开时统一使用上述宏，避免编译器专用语法。

### ACE_KERNEL_MIXED

定义同时使用 `ACE_T`（主类型，由 `ace_kernel_launch` 的 `dtype` 指定）与 `ACE_T2`（第二类型，由 `ace_launch_config_t.dtype2` 指定）的双类型内核。

```c
ACE_KERNEL_MIXED(name, code)
```

- `ACE_T` 的转换辅助：`k_to_float(x)` / `k_from_float(x)`；`ACE_T2` 的转换辅助：`k_to_float2(x)` / `k_from_float2(x)`。
- `cfg.dtype2` 设为 `ACE_DTYPE_AUTO`（默认）时 `ACE_T2` 跟随主 `dtype`；设为具体类型时 `ACE_T2` 独立实例化。
- 仅 `ACE_KERNEL_MIXED` 承担 `(dtype, dtype2)` 组合实例化成本；普通 `ACE_KERNEL` 保持 `using ACE_T2 = ACE_T;` 单类型零开销。
- `dtype2` 纳入后端缓存键，不同 `(dtype, dtype2)` 组合互不串编译结果。
- `cfg.dtype2` 仅通过 `ace_kernel_launch` / `ace_kernel_launch_async` 生效；`ace_kernel_invoke` / `ace_kernel_invoke_async` 为单类型 1D 入口，`ACE_T2` 恒跟随 `dtype`。
- 五端（CPU/CUDA/HIP/OpenCL/Vulkan）语义一致。

示例（F16 输入 + F32 权重/输出）：
```c
ACE_KERNEL_MIXED(mix_widen_mul,
    void mix_widen_mul(ACE_T* X, ACE_T2* W, ACE_T2* Y, int n) {
        if (GID < n) {
            float x = k_to_float(X[GID]);
            float w = k_to_float2(W[GID]);
            Y[GID] = k_from_float2(x * w + 1.0f);
        }
    }
);
ace_launch_config_t cfg = ace_launch_1d(n, 64);
cfg.dtype2 = ACE_DTYPE_FLOAT32;
ace_kernel_launch(dev, _ace_get_mix_widen_mul(), ACE_DTYPE_FLOAT16,
                  &cfg, args, sizes, 4);
```

### ACE_DEVICE_LIB

注册一份**全局设备函数库**：一段纯 C 风格设备 helper 函数源码，供所有后续 `ACE_KERNEL` 共享调用，实现跨内核的设备侧公共子程序复用。

```c
ACE_DEVICE_LIB(name, code)
```

**约定：**
- `code` 内为不带存储类/限定符（无 `static`、`inline`、`__device__`）的普通函数定义；
- 保持 dtype 无关（不依赖 `ACE_T`/`ACE_T2`/`GID`/`k_*`），内核通过 `k_to_float` / `k_from_float` 接入；
- 所有库函数名在程序内唯一，且使用五端通用内建（如 `exp` 而非 `expf`，OpenCL C 无 `expf`）。

**生效方式：**
- GPU 后端翻译任意内核时，自动把所有已注册 helper 注入生成代码（CUDA/HIP 为 `__device__ inline`，OpenCL 为 `inline`，Vulkan 为普通函数）；
- CPU 后端在编译期以匿名命名空间展开为内部链接函数，内核成员函数可直接无名调用；
- 设备库版本纳入后端缓存键，注册新库不会命中旧编译缓存。

**示例：**
```c
ACE_DEVICE_LIB(q4_shared,
    float ace_lib_silu(float x) { return x / (1.0f + exp(-x)); }
    float ace_lib_dequant_q8(int q, float scale) { return (float)q * scale; }
);

ACE_KERNEL(lib_act,
    void lib_act(int n, ACE_T* a, ACE_T* o, float scale) {
        if (GID < n) o[GID] = k_from_float(ace_lib_silu(k_to_float(a[GID])) * scale);
    }
);
```

### ACE_CHECK

错误检查（用于返回 ace_error_t 的函数）。

```c
ACE_CHECK(ace_buffer_alloc(dev, size, &buf));
```

### ACE_CHECK_VOID

错误检查（用于 void 函数）。

```c
ACE_CHECK_VOID(some_void_function());
```

### ACE_INVOKE

简化的内核调用宏（C 语言）。

```c
ACE_INVOKE(dev, kernel_name, dtype, n, arg1, arg2, ...);
```

**参数说明：**
- `dev` - 设备句柄
- `kernel_name` - 内核名称（与 `ACE_KERNEL` 定义的名称一致）
- `dtype` - 数据类型（`ace_dtype_t`）
- `n` - 全局线程数量
- `arg1, arg2, ...` - 内核参数（C 版最多 16 个；C++ 版最多 32 个）

**参数类型自动识别：**
- `ace_buffer_t` 类型 → 自动识别为缓冲区（传递指针）
- 其他类型 → 自动识别为标量值（传递地址）

**⚠️ 重要使用限制：**

标量参数必须是**左值（变量）**，不能是字面量或表达式。

| 用法 | 示例 | 状态 |
|------|------|------|
| 变量 | `int n = 100; ACE_INVOKE(..., n, ...);` | ✅ 正确 |
| 字面量 | `ACE_INVOKE(..., 100, ...);` | ❌ 编译错误 |
| 表达式 | `ACE_INVOKE(..., N + 1, ...);` | ❌ 编译错误 |
| 取地址 | `ACE_INVOKE(..., &n, ...);` | ❌ 错误（应传 `n`） |

**正确用法示例：**

```c
/* 定义内核 */
ACE_KERNEL(vec_scale,
    void vec_scale(int n, ACE_T alpha, ACE_T* a, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = alpha * a[i];
    }
);

/* 执行内核 */
const int N = 1024;
float alpha = 2.0f;
ace_buffer_t buf_a, buf_c;

/* 正确：使用变量 */
int n = N;
ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, n, alpha, buf_a, buf_c);

/* 错误：字面量会导致编译错误 */
// ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, N, 2.0f, buf_a, buf_c);  // ❌

/* 解决方法：先赋值给变量 */
int n_val = N;
float alpha_val = 2.0f;
ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, n_val, alpha_val, buf_a, buf_c);  // ✅
```

**技术说明：**

`ACE_INVOKE` 宏使用 C11 `_Generic` 实现类型自动识别：
- 内部维护参数指针数组和大小数组
- 自动区分 buffer（传递指针）和标量（传递地址）
- 支持 1-16 个参数（C++ 编译下为 1-32 个，参数按值收集，可传字面量与表达式）

如需传递更多参数或需要更灵活的控制，请使用原始 `ace_kernel_invoke` API。

---

## 数据类型

```c
typedef enum {
    ACE_DTYPE_FLOAT32 = 0,   /* 单精度浮点 */
    ACE_DTYPE_FLOAT64 = 1,   /* 双精度浮点 */
    ACE_DTYPE_INT32   = 2,   /* 32 位整数 */
    ACE_DTYPE_INT64   = 3,   /* 64 位整数 */
    ACE_DTYPE_FLOAT16 = 4,   /* 半精度浮点 (AI 推理) */
    ACE_DTYPE_BFLOAT16 = 5,  /* Brain 浮点 (AI 训练) */
    ACE_DTYPE_INT8    = 6,   /* 8 位整数 (量化) */
    ACE_DTYPE_UINT8   = 7,   /* 8 位无符号整数 */
    ACE_DTYPE_INT16   = 8,   /* 16 位整数 */
    ACE_DTYPE_BOOL    = 9,   /* 布尔值 */
    ACE_DTYPE_AUTO    = -1,  /* 仅用于 cfg.dtype2：第二类型跟随主 dtype */
} ace_dtype_t;
```

主机侧辅助：`ace_dtype_size(dtype)` 返回元素字节数，`ace_dtype_name(dtype)` 返回类型名；
非法或未知 dtype 分别返回 `0` / `"unknown"`，不静默当作 `float32`。主 dtype 传
`ACE_DTYPE_AUTO` 或越界值时，内核启动接口返回 `ACE_ERROR_INVALID`。

### 类型转换辅助函数

```c
/* FP16 转换 */
uint16_t ace_float_to_float16(float f);
float ace_float16_to_float(uint16_t h);

/* BF16 转换 */
uint16_t ace_float_to_bfloat16(float f);
float ace_bfloat16_to_float(uint16_t h);
```

**示例：**
```c
// FLOAT16 标量参数
uint16_t alpha = ace_float_to_float16(2.0f);
ace_kernel_invoke(dev, kernel, ACE_DTYPE_FLOAT16, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (size_t[]){sizeof(int), sizeof(uint16_t), 0, 0}, 4);
```

### 量化/打包布局（主机侧元数据）

量化格式是**块布局**，不是标量类型，因此不加入 `ace_dtype_t`。
`ace_dtype_t` 决定 `ACE_KERNEL` 中标量模板 `ACE_T` 的类型；量化权重在内核里仍写成显式指针类型（如 `unsigned char*` / `unsigned int*`），由用户内核或 `ACE_DEVICE_LIB` 解码。

主机侧可用下面的格式无关结构描述块布局，只用于逻辑元素数与存储字节数换算：

```c
typedef struct {
    uint32_t block_elems;  /* 每块逻辑元素数量，> 0 */
    uint32_t block_bytes;  /* 每块存储字节数（含缩放等元数据），> 0 */
    uint32_t pack_elems;   /* 每个最小打包单元包含的元素数量，> 0 */
    uint32_t pack_bytes;   /* 每个最小打包单元占用的字节数，> 0 */
} ace_quant_layout_t;

int    ace_quant_layout_valid(const ace_quant_layout_t* layout);
size_t ace_quant_block_count(const ace_quant_layout_t* layout, size_t n_elems);
size_t ace_quant_byte_size(const ace_quant_layout_t* layout, size_t n_elems);
```

- `ace_quant_layout_valid`：检查字段非零、`pack_elems <= block_elems` 且 `block_elems` 能被 `pack_elems` 整除。
- `ace_quant_block_count` / `ace_quant_byte_size`：按块向上取整；无效布局返回 0。
- `pack_elems` / `pack_bytes` 描述最小打包粒度，例如 Q4_0 为 2 元素/1 字节，Q8_PACKED 为 4 元素/4 字节（uint32）。

示例：

```c
const ace_quant_layout_t q4_0 = {32, 18, 2, 1};  /* 32 元素/块，18 字节/块 */
size_t row_bytes = ace_quant_byte_size(&q4_0, K);  /* 每行权重字节数 */
```

> 常见格式（Q4_0 / Q4_K / Q5_K / Q6_K 等）的具体布局由使用方定义，引擎不内置格式常量，也不把它们放入 `ace_dtype_t`。

---

## 内核原语（k_*，五端统一）

`ACE_KERNEL` 源码内可直接调用以下原语，无需关心后端差异：

| 类别 | 原语 | 说明 |
|------|------|------|
| 数学 | `kexp` `ksqrt` `krsqrt` `ktanh` `klog` `kpow` `kabs` `kmax` `kmin` `k_fma(a,b,c)` | 浮点数学函数与融合乘加 |
| 转换 | `k_to_float(x)` `k_from_float(x)` | `ACE_T` 与 `float` 互转 |
| 混合精度 | `k_f16_to_f32` `k_f32_to_f16` `k_bf16_to_f32` `k_f32_to_bf16` | 以 `unsigned short` 位模式传递 FP16/BF16，便于单内核混用多种精度；`k_f16_to_f32` 对 NaN 置 quiet 位并保留载荷，五端一致 |
| 访存/同步 | `k_ldg(p, i)` `k_syncwarp()` `k_threadfence()` `k_threadfence_system()` `ACE_SHARED(type, name, count)` `BARRIER()` | 只读访存、warp 同步、全局写可见性屏障（设备内 / 含宿主）、块内共享内存与屏障（CPU 自动切块级调度）；OpenCL/Vulkan 无独立 host-scope 屏障，两级均映射为全局内存屏障 |
| Warp/子组 | `k_wave_size()` `k_lane_id()` `k_wave_active_mask()` `k_shuffle(v, lane)` `k_shuffle_up/down(v, d)` `k_shuffle_xor(v, m)` `k_ballot(pred)` `k_warp_reduce_sum/max/min(v)` | `k_lane_id()` 返回当前线程在 32-lane 子组内的编号 `[0,32)`（由设备提供，用户无需手写后端内建）；无子组能力的后端（`k_wave_size()==1`，如 CPU、OpenCL 退化路径）恒为 0，其余 shuffle 原语退化为单 lane 语义 |
| 原子 | `atomic_add/max/min/cas/xchg/inc/dec/or/and/xor` | 支持 int / long long / float / double；CPU 真并发语义 |
| 块级归约 | `k_reduce_sum(v, work)` `k_reduce_max` `k_reduce_min` | 需 `ACE_SHARED(float, work, BSIZE)`；CUDA/HIP/OpenCL 走 shuffle 快速路径，结果写入 `work[0]` |
| 块级扫描 | `k_prefix_scan(v, work)` | inclusive scan，结果写入 `work[LID]`；支持任意 block size |
| 4×int8 点积 | `k_dot4_i8(a, b, c)` | 低字节在前 4 个 signed char 点积累加 `c`；CUDA `__dp4a`（sm_61+）、HIP `sdot4`（部分架构）、其余标量展开 |
| 128-bit 向量访存 | `k_vload4f(p,i,a,b,c,d)` `k_vstore4f` `k_vload4u` `k_vstore4u` | 一次读/写 4 个 float 或 uint（16 字节）；CUDA/HIP 走 `float4/uint4`（对齐时），OpenCL 走 `vload4/vstore4`，其余标量展开并支持未对齐回退 |
| 16×int8 向量点积 | `k_vdot4_i8(a0..a3, b0..b3)` | 对 4 个 uint（16 个 signed char）求点积；基于 `k_dot4_i8` 展开 |
| 打包 half2/bf16x2 解包 | `k_f16x2_to_f32(w, lo, hi)` `k_bf16x2_to_f32` | 一次解包 1 个 uint 中的 2 个 FP16/BF16 位模式为 float |
| 打包 FP16 矩阵 tile | `k_mma_f16_16x32x16(d, a, lda, b, ldb)` | `D[16x32] += A[16x16] * B[32x16]^T`，A/B 为行主序 half2，`d` 为每 lane 16 个 FP32 累加器（4 个 m16n8 C 片段，布局同 `mma.sync.m16n8k16`）；一个 32-lane warp 协同调用，lane 号由设备侧 `k_lane_id()` 提供；CUDA sm_80+ 走 `mma.sync.m16n8k16`，其余后端走 `k_f16x2_dot` 可移植路径（不同硬件加速路径的舍入细节可能不同） |
| 设备侧时钟 | `k_clock_ns()` | 单调时钟（ns），供内核内 profiling；CUDA `%globaltimer`、HIP `wall_clock64()` 按架构 TSC 频率换算、CPU `clock_gettime(CLOCK_MONOTONIC)`；OpenCL/Vulkan 无可靠设备时钟能力时降级返回 0 |

CPU 侧复杂原语（混合精度转换、`k_dot4_i8`、`k_fma`、`ace_cpu_clock_ns`、`ace_cpu_mma_f16_16x32x16`、原子操作、块级归约/扫描 `ace_cpu_block_reduce/scan`、共享内存分配 `ace_cpu_shared_begin/alloc`）由 `ace_core` 通过 `ACE_API` 内置实现（见 `src/core/engine_primitives.c` 与 `src/core/engine_cpu.c`），`ace.h` 仅保留声明与一行薄转发，不暴露 `<intrin.h>`、`__atomic` / `Interlocked`、屏障循环与 `thread_local` 共享内存分配等编译器/运行时相关细节。块级归约/扫描的元素运算通过 `combine` 回调复用 `X` 自带运算符，与 GPU 后端 JIT 注入前缀语义一致。

一份 `ACE_KERNEL` 源码可包含多个函数：辅助函数会被 CUDA/HIP 编译为 `__device__ inline`、OpenCL 编译为 `inline`，与 `kernel_name` 同名的入口函数作为 kernel（当前 CUDA/HIP/OpenCL 支持，Vulkan 待补）。

> 编译配置（`max_threads` / `max_regs` / `opt_level` 等 JIT 旋钮）目前为内部能力，不通过 `ace.h` 暴露。

---

## 错误码

```c
#define ACE_OK              0   /* 成功 */
#define ACE_ERROR          -1   /* 一般错误 */
#define ACE_ERROR_MEM      -2   /* 内存错误 */
#define ACE_ERROR_DEVICE   -3   /* 设备错误 */
#define ACE_ERROR_COMPILE  -4   /* 编译错误 */
#define ACE_ERROR_LAUNCH   -5   /* 启动错误 */
#define ACE_ERROR_IO       -6   /* I/O 错误 */
#define ACE_ERROR_BACKEND  -7   /* 后端错误 */
#define ACE_ERROR_NOT_FOUND -8  /* 未找到 */
#define ACE_ERROR_INVALID   -9  /* 无效参数 */
#define ACE_ERROR_NOT_SUPPORTED -10 /* 后端未实现该能力（可选扩展 API 的统一回退信号） */
#define ACE_ERROR_NO_PEER   -11 /* 设备间不支持 P2P 访问 */
#define ACE_ERROR_NOT_READY -12 /* 流/事件查询时尚未完成（非错误） */
```

**错误处理：**
```c
const char* ace_error_string(ace_error_t err);  /* 获取错误描述 */
```

---

## 3D 调度配置

```c
typedef struct ace_launch_config_ {
    size_t grid[3];     /* 工作组数量 */
    size_t block[3];    /* 每个工作组的线程数 */
    size_t shared_mem;  /* 动态共享内存大小 */
    ace_dtype_t dtype2; /* 第二类型（ACE_KERNEL_MIXED 用；ACE_DTYPE_AUTO 表示跟随 dtype） */
} ace_launch_config_t;

/* 辅助函数 */
ace_launch_config_t ace_launch_1d(size_t n, size_t block);
ace_launch_config_t ace_launch_2d(size_t nx, size_t ny, size_t bx, size_t by);
ace_launch_config_t ace_launch_3d(size_t nx, size_t ny, size_t nz,
                                   size_t bx, size_t by, size_t bz);

/* 简化宏 */
#define ACE_1D(n) ace_launch_1d(n, 256)
#define ACE_1D_BLOCK(n, b) ace_launch_1d(n, b)
```

---

## 测试框架

位于 `tests/lib/ace_test.h` 和 `tests/lib/ace_test.c`。

```c
#define ACE_TEST_PASS 0
#define ACE_TEST_FAIL 1
#define ACE_TEST_SKIP 2

typedef int (*ace_test_fn_t)(ace_device_t dev, void* user_data);

typedef struct {
    const char* name;
    ace_test_fn_t run;
    void* user_data;
} ace_test_case_t;

/* 每个用例在所有可用设备上运行 */
int ace_test_run_devices(const char* suite, ace_test_case_t* cases, size_t count);
/* 不依赖设备的全局用例 */
int ace_test_run_once(const char* suite, ace_test_case_t* cases, size_t count);
```

断言宏：`ACE_TEST_CHECK`、`ACE_TEST_CHECK_MSG`、`ACE_TEST_NEAR`，失败时输出文件名、行号和期望值。

**示例：**
```c
#include "ace.h"
#include "ace_test.h"

static int test_vec_add(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int N = 1024;
    float a[N], b[N];
    // ... 初始化数据、分配缓冲区、执行内核 ...
    for (int i = 0; i < N; i++) {
        ACE_TEST_NEAR(out[i], a[i] + b[i], 1e-5f);
    }
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"vec_add", test_vec_add, NULL},
    };
    return ace_test_run_devices("Vector Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
```

---

## 后端架构

### 表驱动设计

```
┌─────────────────────────────────────────────────────┐
│                    用户应用层                        │
│              ACE_KERNEL, ace_kernel_invoke          │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                    核心引擎层                        │
│        设备管理、内存管理、内核调度、参数传递        │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                   后端实现层                         │
│  ┌──────────┬──────────┬──────────┬─────────────┐  │
│  │   CUDA   │  OpenCL  │  Vulkan  │    CPU      │  │
│  │ device-> │ device-> │ device-> │ (placeholder)│  │
│  │ dtype_   │ dtype_   │ dtype_   │             │  │
│  │ table    │ table    │ table    │             │  │
│  │ ops_     │ ops_     │ ops_     │             │  │
│  │ table    │ table    │ table    │             │  │
│  │ (global) │ (global) │ (global) │             │  │
│  └──────────┴──────────┴──────────┴─────────────┘  │
└─────────────────────────────────────────────────────┘
```

每个后端包含：
- **数据类型表** (`*_dtype_table.h/c`): **设备级别**，根据设备能力动态初始化
- **内核操作表** (`*_kernel_ops_table.h/c`): **全局唯一**，操作注入逻辑通用

详见 [BACKEND_STATUS.md](BACKEND_STATUS.md)。

---

## 支持的后端

| 后端 | 状态 | 编译方式 |
|------|------|----------|
| CUDA | ✅ | NVRTC |
| HIP | ✅ | hipRTC |
| OpenCL | ✅ | 运行时 |
| Vulkan | ✅ | shaderc |
| CPU | ✅ | 静态模板 |
| Metal | ❌ | - |

> 使用 `ACE_DEVICE_ALL` 可遍历所有可用设备。
