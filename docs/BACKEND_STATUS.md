# AgCompute 后端状态

## 后端实现状态

| 后端 | 状态 | 说明 |
|------|------|------|
| CUDA | ✅ 完整 | NVRTC 运行时编译，表驱动架构 |
| HIP | ✅ 完整 | hipRTC 运行时编译，表驱动架构，支持 AMD gfx906 等架构 |
| OpenCL | ✅ 完整 | 运行时编译，表驱动架构 |
| Vulkan | ✅ 完整 | SPIR-V 编译（需 shaderc），表驱动架构 |
| CPU | ✅ 完整 | 宏展开为源码字符串 + C++ 类模板，统一内核直接执行 |
| Metal | ❌ 未实现 | 未实现 |

## 数据类型支持矩阵

| 数据类型 | 大小 | CUDA | HIP | OpenCL | Vulkan | CPU | 说明 |
|----------|------|------|-----|--------|--------|-----|------|
| **FLOAT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 单精度浮点 - 完全支持 |
| **FLOAT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 双精度浮点 - 完全支持 |
| **INT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 32 位整数 - 完全支持 |
| **INT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 64 位整数 - 完全支持 |
| **FLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 半精度浮点 - AI 推理常用 |
| **BFLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | Brain 浮点 - AI 训练常用 |
| **INT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8 位整数 - 量化常用 |
| **UINT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8 位无符号整数 |
| **INT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 16 位整数 |
| **BOOL** | 1B | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ✅ | 布尔值 - 有限支持 |

## 可移植原语支持

| 原语 | CUDA | HIP | OpenCL | Vulkan | CPU |
|------|------|-----|--------|--------|-----|
| `k_wave_size` / `k_shuffle*` / `k_ballot` | warp 原生 | wavefront 原生 | 有 subgroups 时原生，默认回退单 lane | 单 lane | 单 lane |
| `k_reduce_sum/max/min`、`k_prefix_scan` | shuffle 快速路径（`wave>=32` 且整除） | 同 CUDA | 原生子组快速路径；回退树形 | 树形 | 树形 |
| `k_dot4_i8(a,b,c)` | `__dp4a`（sm_61+），更早架构标量 | 选中 gfx 架构 `sdot4`，其余标量 | 标量展开 | GLSL 标量展开 | 标量（`ace_core` API） |
| `k_f16_to_f32` / `k_f32_to_f16` / `k_bf16_to_f32` / `k_f32_to_bf16` | `__device__ inline` 位转换 | 同 CUDA | `ushort`/`as_float`/`as_uint` | GLSL 位操作 | `ace_core` API（RNE） |
| `k_fma` / `k_ldg` / `k_syncwarp` | `fmaf` / `__ldg` / `__syncwarp` | 同 CUDA | `fma` / 直接读 / `barrier` | GLSL 内建 / 直接读 / `barrier` | `ace_core` API / 直读 / 空 |
| `k_threadfence` / `k_threadfence_system` | `__threadfence` / `__threadfence_system` | 同 CUDA | `mem_fence(CLK_GLOBAL_MEM_FENCE)`（两级同一） | `memoryBarrier()`（两级同一） | `ace_core` API（顺序一致屏障，两级同一） |
| `k_warp_reduce_sum/max/min` | shuffle 快速路径 | 同 CUDA | 原生子组或恒等回退 | GLSL 子组 | 恒等（单 lane） |
| `atomic_add/max/min/cas/xchg/...` | CUDA 原子内建 | HIP 原子内建 | OpenCL 原子内建 | GLSL 原子 | `ace_core` API（`__atomic`/`Interlocked`） |
| 多函数源码（helper + 入口） | 支持（`__device__ inline`） | 支持 | 支持（`inline`，指针加 `__global`） | 支持（翻译为 GLSL 函数；带指针 helper 按调用点特化） | 天然支持（成员函数） |
| 内部编译配置 `max_threads` | `__launch_bounds__` | `__launch_bounds__` | 忽略 | 忽略 | 忽略 |
| 内部编译配置 `max_regs` | NVRTC `--maxrregcount` | 忽略 | 忽略 | 忽略 | 忽略 |
| 内部编译配置 `opt_level` | NVRTC 无 `-O` 旋钮 | `-O3`（默认 `-O2`） | 忽略 | 忽略 | 忽略 |
| 动态共享内存 >48KB | 启动前 `cuFuncSetAttribute` 自动设置 | 启动前 `hipFuncSetAttribute` 自动设置 | 由 launch 配置决定 | shared 数组静态大小 | `calloc` |

> 原内置 GEMM/GEMV 内核已移出框架，作为性能测试用例存在：
> `tests/bench_gemm.c`（tiled GEMM / INT8 GEMM / MoE 分组 GEMM）与
> `tests/bench_gemv_quant.c`（Q8_PACKED / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K）。
> 运行：`bench_gemm CUDA`、`bench_gemv_quant CUDA`（可传 `CPU`/`OPENCL`/`HIP` 过滤设备）。
>
> Qwen4-35B-A3B 风格内核套件与端到端推理基准：`tests/test_qwen4_kernels.c`（正确性）
> 与 `tests/bench_qwen4.c`（单解码层推理，逐 token 与主机参考比对）。
> 运行：`test_qwen4_kernels`、`bench_qwen4 CPU` / `bench_qwen4 OPENCL`。
>
> `test_qwen4_kernels` 还包含从 Qwen4 分支调优思路迁移的可移植内核：
> `q4_gemv_q8_4rows`（每 block 4 行共享激活、16 元素向量读权重）与
> `q4_moe_gate_up_i8`（int8 dp4a 融合 gate/up + SwiGLU）。
> 注意：Vulkan 部分驱动（如 Intel ARL）的 warp 级 shuffle 归约与
> `gl_SubgroupSize` 行为不完全一致；跨端内核应优先用 `k_reduce_sum`，
> 或在单 block 单 wave 场景使用 `k_warp_reduce_*`。

## 后端架构

### 表驱动设计

所有后端采用统一的表驱动架构：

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
│  ┌──────────┬──────────┬──────────┬──────────┬────────────┐  │
│  │   CUDA   │    HIP   │  OpenCL  │  Vulkan  │    CPU     │  │
│  │ device-> │ device-> │ device-> │ device-> │ templates  │  │
│  │ dtype_   │ dtype_   │ dtype_   │ dtype_   │ + dispatch │  │
│  │ table    │ table    │ table    │ table    │  loop      │  │
│  │ ops_     │ ops_     │ ops_     │ ops_     │            │  │
│  │ table    │ table    │ table    │ table    │            │  │
│  │ (global) │ (global) │ (global) │ (global) │            │  │
│  └──────────┴──────────┴──────────┴──────────┴────────────┘  │
└─────────────────────────────────────────────────────┘
```

每个后端包含：
- **数据类型表** (`*_dtype_table.h/c`): **设备级别**，根据设备能力动态初始化
  - 类型名称、扩展、转换函数、宏定义
  - 根据设备能力自动判断是否需要模拟实现
  - 每个设备有独立的类型表实例
- **内核操作表** (`*_kernel_ops_table.h/c`): **全局唯一**，操作注入逻辑通用
  - 每个操作一个 inject 函数，高内聚实现
  - 根据类型信息参数自动生成原生或模拟实现

### 架构优势

1. **高内聚**: 每个操作的完整实现在一个 inject 函数内
2. **低耦合**: 类型和操作完全隔离
3. **易扩展**: 添加新类型只需在类型表中添加条目
4. **易维护**: 所有类型/操作相关逻辑集中在表中
5. **多设备支持**: 每个设备独立管理自己的类型表，适应不同硬件能力

## 后端状态详情

### CUDA ✅
- **编译方式**: NVRTC 运行时编译
- **依赖**: NVIDIA CUDA Toolkit
- **表驱动实现**:
  - `cuda_dtype_table.h/c`: 数据类型表（设备级别，根据计算能力初始化）
  - `cuda_kernel_ops_table.h/c`: 内核操作表（全局唯一）
- **特性**:
  - 完整的内核编译和执行支持
  - FLOAT16/BFLOAT16 根据计算能力选择原生或模拟实现
  - 自动启用 `-use_fast_math` 优化性能
- **最低要求**: CUDA Compute Capability 6.0+ (推荐 FP16 支持)

### HIP ✅
- **编译方式**: hipRTC 运行时编译
- **依赖**: AMD ROCm/HIP（默认 `/opt/rocm`，可用 `-DHIP_ROOT_DIR` 指定）
- **表驱动实现**:
  - `hip_dtype_table.h/c`: 数据类型表
  - `hip_kernel_ops_table.h/c`: 内核操作表
- **特性**:
  - 使用 `hipGetDeviceProperties` 获取设备架构（如 `gfx906`），自动传给 hipRTC 的 `--offload-arch`
  - FLOAT16 使用 `__half`，BFLOAT16 使用 `__hip_bfloat16`
  - 支持标量参数、内存读写和同步，与 CUDA 后端行为一致
- **已验证**: AMD Radeon gfx906 上全部核心测试通过

### OpenCL ✅
- **编译方式**: 运行时编译
- **依赖**: OpenCL SDK
- **表驱动实现**:
  - `opencl_dtype_table.h/c`: 数据类型表（设备级别，根据扩展支持初始化）
  - `opencl_kernel_ops_table.h/c`: 内核操作表（全局唯一）
- **特性**:
  - 跨平台 GPU/CPU 支持
  - FLOAT16 通过 `cl_khr_fp16` 扩展检测
  - BFLOAT16 使用 `ushort` 存储 + 转换函数
  - 自动为指针参数添加 `__global` 限定符
  - 设备属性完整填充：`vendor`/`arch="opencl"`/`warp_size`/`clock_rate_khz`/`l2_cache_size`/`integrated`；
    子组宽度优先取 `CL_DEVICE_SUB_GROUP_SIZES_INTEL`，默认 fallback 路径 `warp_size=1`，
    `ACE_OCL_SUBGROUPS=1` 启用 native subgroup 时与 `ACE_DEVICE_WARP_SIZE` 一致
  - 流扩展：`wait_event` / `query` / `is_capturing` / `launch_host_func`；事件支持
    `query` 与 `elapsed_time`（流以 `CL_QUEUE_PROFILING_ENABLE` 创建，事件记录入队带 profiling 的排队命令）
  - 内存扩展：`wrap_native`（包装外部 `cl_mem`，`owned=0`）；图捕获无原生 API，返回 `ACE_ERROR_NOT_SUPPORTED`
- **注意**: 某些设备可能不支持 `cl_khr_fp16` 扩展；部分驱动的 `cl_khr_subgroups` 内建不可用，默认走 workgroup fallback

### Vulkan ✅
- **编译方式**: SPIR-V 编译（shaderc）
- **依赖**: Vulkan SDK + shaderc
- **表驱动实现**:
  - `vulkan_dtype_table.h/c`: 数据类型表（设备级别，根据特性检测初始化）
  - `vulkan_kernel_ops_table.h/c`: 内核操作表（全局唯一）
- **特性**:
  - 支持所有 Vulkan 设备
  - 设备能力检测（shaderFloat16/shaderInt64 等）
  - 根据设备能力自动选择原生或模拟实现
  - 正确的 push constants 对齐处理
  - 设备属性完整填充：`vendor` 按 `vendorID` 映射为厂商名（未收录厂商回退 `"Vulkan"`）、
    `arch="vulkan_<major>_<minor>"`（Vulkan 无厂商架构名，用驱动报告的 API 版本表达实现代次）
  - 流扩展：`sync` / `query`（非阻塞 fence 查询）/ `wait_event`
  - 事件以「提交一个空批次」实现：批次排在已入队的流工作之后，因此完成即代表
    `record` 之前的流工作已完成。事件自带 fence 作为宿主侧观测点，
    `sync` 等 fence、`query` 查 fence 状态；`wait_event` 在下次 `vkQueueSubmit`
    上挂 `pWaitSemaphores`（timeline 事件另带 `VkTimelineSemaphoreSubmitInfo` 目标值），
    由队列在 GPU 侧等待，宿主不阻塞
  - **注意**: `pWaitDstStageMask` 在 Vulkan 规范中可选，但 Intel ANV 与 Mesa
    在它为 `NULL` 时会在 `vkQueueSubmit` 内部崩溃，因此显式给 `TOP_OF_PIPE`
  - **能力降级**（显式 `ACE_ERROR_NOT_SUPPORTED`，不伪造语义）：
    - `ace_event_elapsed_time`：事件只表达完成点、不携带设备侧时间戳，
      无真实设备耗时可报
- **扩展要求**:
  - FLOAT16: `GL_EXT_shader_explicit_arithmetic_types_float16`
  - INT64: `GL_EXT_shader_explicit_arithmetic_types_int64`

### CPU ✅
- **状态**: 完整实现，无需运行时动态编译
- **设备数量**: 1（本机 CPU）
- **实现方式**: `ACE_KERNEL` 宏同时展开内核源码字符串和 C++ 类模板，CPU 后端按数据类型实例化并执行
- **分发实现**: 用户文件中的 `ACE_KERNEL` 只生成单线程执行回调 `_ace_cpu_thread_*`；回调通过核心桥接 `src/core/engine_cpu.c` 转发到 CPU 后端的 `src/cpu/cpu_dispatch.c`。grid/block 循环、线程数和 OpenMP 并行调度全部位于 CPU 后端，不在 `ace.h` 中。
- **并行性**: 后端通过 CMake 自动检测 OpenMP（`ACE_CPU_ENABLE_OPENMP` 默认 ON），逻辑线程数 >= 4096 时并行执行，否则串行执行；线程数由标准 `OMP_NUM_THREADS` 控制。`GID/LID/BSIZE` 为线程局部变量，OpenMP 并行安全。
- **共享内存/屏障**: 支持 `ACE_SHARED(type, name, count)` 与 `BARRIER()`；检测到内核使用这两个原语时自动切换为块级调度（每个 block 用 OpenMP 线程组执行，默认 256KB 块共享缓冲区，可由 `cfg.shared_mem` 调整）。该模式要求编译时启用 OpenMP。
- **限制**: 块级模式每个 block 创建 `BSIZE` 个线程，应使用合理块大小；未启用 OpenMP 时共享内存内核返回 `ACE_ERROR_BACKEND`；`GID` 按 `x + nx*(y + ny*z)` 线性化，与 GPU 后端的 1D `GID` 约定在 1D 启动下一致
- **使用方式**: 与其他后端完全一致；定义 `ACE_KERNEL` 的源文件需按 C++ 编译
- **支持**: 全部数据类型、标量参数、内存读写和同步；`test_kernel`、`test_dtype`、`test_memory` 均把 CPU 作为真实设备逐一运行
- **运行时扩展**: 流（`create`/`destroy`/`sync`/`query`/`wait_event`/`is_capturing`/`launch_host_func`）、
  事件（`record`/`sync`/`query`/`elapsed_time`，主机单调时钟计时）、异步内存与主机内存注册；
  无原生 `kernel_launch_async` 时核心层退化为同步启动，`ace_kernel_invoke_async` 同样可用；
  图捕获（`ace_graph_*`）返回 `ACE_ERROR_NOT_SUPPORTED`

## 测试状态

当前环境（CPU + NVIDIA CUDA + OpenCL）运行测试：
核心 CTest 全部通过，按设备统计如下：
- `API_Test`：7/7 通过
- `Memory_Test`：27/27 通过
- `Kernel_Test`：30/30 通过
- `Data_Type_Test`：27/27 通过
- `LLM_Kernel_Test`：9/9 通过
- `Portability_Test`：69/69 通过
- `Qwen4_Kernel_Test`：9/9 通过
- `Mixed_Dtype_Test`：3/3 通过
- `Device_Lib_Test`：9/9 通过
- `Runtime_Test`：15/15 通过（设备属性/能力宏/事件/异步调用/原生包装 × CPU/CUDA/OpenCL）
- `Profile_Test`：9/9 通过（内核剖析回调：宿主侧即时计时、设备侧异步计时、关闭零回调 × CPU/CUDA/OpenCL）
- `Gateway_Test`：PASS
- `MultiDevice_Test`：2/2 通过（CPU/CUDA/OpenCL 跨设备拷贝与带偏移/2D 拷贝）

### 性能对齐

逐段性能分析与实测对比见 `docs/PERFORMANCE.md`；`bench_backends` 提供
CPU/CUDA/OpenCL 的启动、事件、带宽、算力、冷编译、网关与跨设备拷贝对比矩阵。
当前优化包括 CUDA/HIP 流级同步、OpenCL 默认队列去 profiling 与标量参数缓存、
主机暂存缓冲复用、网关/CPU 热路径去 `getenv` 与重复扫描、Vulkan 调试输出门控，
以及可选内核剖析回调 `ace_kernel_profile_set`。

> Vulkan 后端已在当前环境构建并验证：9/9 测试通过（使用本地安装的 `libvulkan-dev` + `libshaderc-dev`；官方 apt 包同样适用）。

### 后端测试覆盖
- CPU: ✅ 通过（单线程静态模板执行）
- CUDA: ✅ 通过（使用系统 `/usr/local/cuda-13.1`）
- HIP: ✅ 通过
- OpenCL: ✅ 通过

### 数据类型测试 (`test_dtype`)
- **覆盖范围**: FLOAT32/FLOAT64/INT32/INT64/FLOAT16/BFLOAT16/INT8/UINT8/INT16
  × ADD/SUB/MUL/DIV/SQUARE/ABS/SCALE/MAX/MIN/EQ/NE/LT/LE/GT/GE
- **验证内容**: 通用 double 期望值、dtype 归一化、输出 guard 越界检查、重复编译缓存
- **测试结果**: CPU/CUDA/OpenCL/HIP 四个后端设备下 36 passed, 0 failed, 0 skipped

### 功能测试 (`test_kernel`)
- 二元算术：ADD/SUB/MUL/DIV
- 标量参数：SCALE/FILL
- 内存搬运：COPY
- 激活与数学函数：ReLU/Sigmoid/ABS/SQUARE/sqrt/exp/sin/cos/log/pow
- 边界 guard、1D launch 配置、重复调用缓存命中、大尺寸并行分发

## 性能基准

运行基准测试：
```bash
cd build && ./bin/benchmark
```

测试项目：
- 向量加法带宽
- 向量乘法带宽

输出每个设备的有效带宽（GB/s）并校验结果；基准测试不纳入 CTest。

## 使用示例

### FLOAT16 使用示例
```c
#include "ace.h"

// 定义内核（使用泛型 T）
ACE_KERNEL(vec_add_fp16,
    void vec_add(int n, T* a, T* b, T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

// 执行 FLOAT16 内核
void* args[] = {&n, buf_a, buf_b, buf_c};
int types[] = {ACE_VAL, ACE_BUF, ACE_BUF, ACE_BUF};
ace_kernel_invoke(dev, _ace_get_vec_add_fp16(),
                  ACE_DTYPE_FLOAT16, N, args, types, 4);
```

### 标量参数示例（SCALE 操作）
```c
ACE_KERNEL(vec_scale,
    void vec_scale(int n, T alpha, T* a, T* c) {
        int i = GID;
        if (i < n) c[i] = alpha * a[i];
    }
);

// FLOAT32
float alpha = 2.0f;
ace_kernel_invoke(dev, _ace_get_vec_scale(), ACE_DTYPE_FLOAT32, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (int[]){sizeof(int), sizeof(float), 0, 0}, 4);

// FLOAT16
uint16_t alpha = ace_float_to_float16(2.0f);
ace_kernel_invoke(dev, _ace_get_vec_scale(), ACE_DTYPE_FLOAT16, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (int[]){sizeof(int), sizeof(uint16_t), 0, 0}, 4);
```

## 更新日志

### v1.2.6 (最新)
- ✅ 全局设备函数库 `ACE_DEVICE_LIB`：跨 `ACE_KERNEL` 共享设备侧公共 helper，五端注入 + 缓存键纳入库版本；`Device_Lib_Test` 通过

### v1.2.5
- ✅ 双类型内核 `ACE_KERNEL_MIXED` + `dtype2` 缓存键：`T`（dtype）与 `T2`（cfg->dtype2，`ACE_DTYPE_AUTO` 跟随主类型）可在单内核混用，`k_to_float2/k_from_float2` 转换辅助；五端注入 `T2` 与仿真类型定义，CPU 侧模板分派；普通 `ACE_KERNEL` 零组合开销
- ✅ 新增 `Mixed_Dtype_Test`（5 组 `(T, T2)` × 2 内核，CPU/OpenCL 通过），修正 Vulkan `VK_MIXED_PREFIX` 占位符缺失与参数错位

### v1.2.4
- ✅ 128-bit 向量访存与打包点积原语（`k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`、`k_vdot4_i8`、`k_f16x2_to_f32/k_bf16x2_to_f32`），五端统一
- ✅ CPU 块级集合原语 API 化：`k_reduce_sum/max/min`、`k_prefix_scan`、`_ace_shared_alloc` 收敛到 `ace_core`，`ace.h` 仅薄转发；归约/扫描屏障次数降为固定 2 次
- ✅ Qwen4 风格向量内核与标量与向量 Q8 GEMV 微基准（`bench_vec_gemv`）

### v1.2.1
- ✅ 新增 `ACE_SHARED` 共享内存与可移植 `BARRIER()`：CUDA/HIP/OpenCL/CPU 全部支持
- ✅ CPU 检测到共享内存/屏障内核时自动切换块级 OpenMP 调度（调度细节留在 CPU 后端）
- ✅ GPU 后端参数上限从 16 提升到 32，并检查 OpenCL `clSetKernelArg` 错误
- ✅ 内核代码生成调试输出默认关闭，设置 `ACE_DEBUG_KERNEL=1` 后开启
- ✅ `Kernel_Test` 新增共享内存块归约测试

### v1.2.0
- ✅ 统一 1D/2D/3D 索引语义：`GID_X/Y/Z`、`LID_X/Y/Z`、`BID_X/Y/Z`、`BSIZE`、`NBLOCKS`、`GRID_X/Y/Z`
- ✅ 新增 LLM 类型转换与数学辅助函数：`k_to_float`、`k_from_float`、`kexp`、`krsqrt` 等
- ✅ 新增 `ace_buffer_copy`（同设备后端直拷、跨设备自动经主机暂存）和缓冲区越界检查
- ✅ 修复 CUDA 多设备上下文切换下内存读/写/释放的上下文选择
- ✅ 新增 LLM 内核测试（RMSNorm/SwiGLU/softmax/行向量线性层）和多设备测试
- ✅ 新增 `docs/LLM_GUIDE.md` 与 `docs/ROADMAP.md`

### v1.1.0
- ✅ 重构：将数据类型表从全局改为设备级别
  - CUDA: 根据计算能力动态初始化
  - OpenCL: 根据设备扩展支持动态初始化
  - Vulkan: 根据设备特性动态初始化
- ✅ 测试：实现整数类型的 DIV 和 SCALE 操作测试
- ✅ 修复：UINT8 减法测试的无符号溢出回绕验证

### v1.0.0
- ✅ 完成三后端表驱动架构重构
- ✅ 修复 Vulkan 后端 FLOAT16/BF16/INT64/FLOAT64 支持
- ✅ 修复 Vulkan push constants 对齐问题
- ✅ 修复 OpenCL `__global` 限定符位置
- ✅ 修复 OpenCL 标量参数传递
- ✅ 测试体系重构：4 个核心测试 + 3 个示例测试，全部通过
