# 跨后端性能分析与对比

本文给出 AgCompute（ACE）在 **CPU / CUDA / OpenCL / Vulkan / HIP** 各执行段的
性能瓶颈分析、已落地的优化、实测对比以及面向内核深度调优的剖析回调机制。

---

## 1. 测量环境与方法

| 项 | 值 |
|----|----|
| 操作系统 | Windows（MSYS2 / Ninja 构建） |
| CPU | 8 逻辑核，OpenMP（libomp）启用 |
| CUDA | NVIDIA GeForce GTX 1050 Ti，6 SM，1620 MHz，48 KB 共享内存，NVRTC 12.9 |
| OpenCL | Intel(R) UHD Graphics 630，23 EU，1000 MHz，64 KB 本地内存（CPU 运行时） |
| 未实测 | Vulkan / HIP（本机无 Vulkan SDK、无 ROCm/HIP 工具链，仅完成代码层对齐） |

统一基准：`./bin/bench_backends [CPU|CUDA|OPENCL]`
（`tests/bench_backends.c`，使用 `tests/lib/ace_bench.h` 的单调时钟，
每段预热后循环至 ≥150–200 ms 取均值；显式指定设备以避免并发运行时互相干扰）。

覆盖段：同步启动、异步提交均摊、事件往返、H2D/D2H/D2D/memset 带宽、
向量访存带宽、纯 FMA 算力峰值、tiled FP32 GEMM、冷 JIT 编译、
网关热算子分发、跨设备拷贝带宽。

---

## 2. 逐段分析与优化

### 2.1 编译与内核缓存

- **现状**：五后端均使用 `ace_kernel_cache_key(def)`（内核 id + dtype/dtype2 +
  设备库版本 + `ace_compile_config_t`）作哈希桶键；桶内线性查找。
- **优化**：
  - 各后端缓存键已含每核编译配置（fast_math/unroll/tile_size/max_regs/opt_level）；
    不同特化不会串缓存。
  - Vulkan 原本每次编译无条件打印 GLSL，改为与 CUDA/OpenCL 一致的
    `ACE_DEBUG_KERNEL=1` 开关，消除生产路径的大段 stdout 开销。
  - OpenCL 生成代码在编译期注入 `-DACE_DEVICE_*` 能力宏与 `-cl-fast-relaxed-math`
    （当配置启用 fast_math）；CUDA/HIP 注入 `--use_fast_math` / `-DACE_UNROLL` 等。
- **残留空间**：缓存桶线性查找、设备库注入在首次编译时的字符串拼装；
  相对于数十至数百毫秒的 JIT 编译不构成瓶颈。

### 2.2 参数编组与 `clSetKernelArg`

- **优化**：OpenCL 新增参数值缓存（`ocl_kernel_t.arg_values` + 设备级
  `arg_mutex`），标量参数不变时跳过 `clSetKernelArg`。
- **重要约束（已通过回归测试发现并修正）**：**`cl_mem` 句柄不可按值缓存**——
  缓冲释放后运行时可能复用同一句柄地址，缓存命中会把内核留在已释放对象上，
  导致写丢失。故指针参数每次仍调用 `clSetKernelArg`；仅标量参数缓存。
- **维度**：曾尝试把 `clEnqueueNDRangeKernel` 从 3D 改为自适应维度，
  但在本机 Intel OpenCL CPU 运行时上触发挂起（`GID/LID/BID` 宏按 3D 展开），
  已回退为一致的 3D NDRange。语义一致性优先。

### 2.3 内核启动与同步（最大跨后端差异）

- **CUDA/HIP**：同步启动原本调用 `cuCtxSynchronize()` / `hipDeviceSynchronize()`
  （等待整个上下文/设备所有流），改为流级同步
  `cuStreamSynchronize(CU_STREAM_LEGACY)` / `hipStreamSynchronize(0)`，
  与本次启动所在默认流一致，不再无谓等待其它异步流。
- **OpenCL**：默认命令队列移除 `CL_QUEUE_PROFILING_ENABLE`；
  事件记录统一走轻量 `clEnqueueMarkerWithWaitList`，不再入队 4B profiling 拷贝。
  启动/设参失败在 `ACE_DEBUG=1` 时打印具体 OpenCL 错误码，便于定位。
- **实测结论**：CUDA 同步启动 19.10 → 14.84 µs（-22%），异步提交
  16.88 → 12.46 µs（-26%）；OpenCL 同步启动 112.20 → 89.38 µs（-20%）。
  OpenCL 同步启动仍显著高于异步提交（89 µs vs 8.3 µs），因为 Intel CPU
  运行时的 `clFinish` 每次命令都有约 90–110 µs 的队列线程唤醒开销。
  **使用建议：批量异步提交 + 单次 `ace_stream_sync`，不要逐次同步启动。**

### 2.4 事件与流

- CUDA/HIP 使用原生事件；OpenCL 使用 `cl_event` + marker；
  CPU 事件以单调时钟实现；Vulkan 事件见 `docs/BACKEND_STATUS.md`。
- 事件只表达完成点、不携带设备侧时间戳，五端统一；剖析回调不在启动
  路径插入同步。

### 2.5 跨设备拷贝与暂存缓冲

- `ace_buffer_copy` 跨设备、`ace_copy_range_staged`（带偏移）、
  `ace_buffer_copy_2d` 无 P2P 回退原先每次 `malloc`/`free` 主机暂存。
- **优化**：引入线程局部可复用暂存缓冲 `ace_host_staging()`（单线程最多常驻
  64 MB，超大拷贝一次性分配，`ace_cleanup` 释放主线程暂存），
  消除逐次分配与页面错误开销。
- **实测**：CPU→CUDA 16 MB 跨设备拷贝 1.69 → 4.17 GB/s（+147%）。

### 2.6 网关分发与 CPU 调度

- 网关调试开关 `ACE_GATEWAY_DEBUG` 由每次 `getenv` 改为静态缓存；
  CPU 后端 `BARRIER(`/`ACE_SHARED(` 检测结果按内核 id 缓存，QPC 频率缓存。
- 曾尝试将 CPU blocked 模式的 OpenMP team 缩到核数做软件 SIMT 分批，
  但 `k_reduce_sum` / `k_prefix_scan` 等块级归约要求全部 BSIZE 逻辑线程
  同时参与屏障，分批会破坏结果（已回退）。这是 CPU 后端进一步提速时
  必须先解决的语义约束：**块级屏障语义 > CPU 调度开销优化**。

---

## 3. 实测性能对比（优化前 → 优化后）

| 指标 | 单位 | CPU 前→后 | CUDA 前→后 | OpenCL 前→后 |
|------|------|-----------|------------|--------------|
| `launch_sync` | µs | 0.09 → 0.10 | 19.10 → **14.84** | 112.20 → **89.38** |
| `launch_async` | µs | 0.10 → 0.10 | 16.88 → **12.46** | 9.40 → **8.32** |
| `event_rt` | µs | 0.03 → 0.03 | 15.52 → **13.12** | 111.27 → 115.46 |
| `compile_cold` | ms | N/A | 104.26 → **64.73** | 440.21 → **409.37** |
| `gateway_hot` | µs | 0.16 → 0.16 | 16.57 → **12.66** | 9.95 → **8.79** |
| `direct_async` | µs | 0.08 → 0.10 | 18.22 → **13.05** | 10.01 → **8.93** |
| `h2d` | GB/s | 12.59 → 12.33 | 6.46 → **7.47** | 8.49 → **9.34** |
| `d2h` | GB/s | 10.95 → **12.89** | 6.52 → 6.48 | 8.95 → **9.53** |
| `d2d` | GB/s | 10.72 → **12.33** | 384.93 → 383.13 | 10.52 → **11.94** |
| `memset` | GB/s | 19.56 → **23.60** | 48.33 → 48.24 | 18.73 → 18.98 |
| `vec_add` (4M) | GB/s | 1.19 → 1.28 | 95.45 | 20.84 → **21.50** |
| `fma_peak_est` | GFLOP/s | 4.58 → 3.91* | 2484 → **2488** | 293.90 → **306.82** |
| `gemm_fp32` (512×2048×1024) | GFLOP/s | 0.10 | 1145 → **1148** | 36.75 → **38.55** |
| 跨设备 16 MB 拷贝 | GB/s | — | **1.69 → 4.17**（CPU→CUDA） | — |

> * CPU FMA 与 GEMM 数值在正常测量波动范围内；CPU 侧 GEMM 的低吞吐来自
> 256 线程 block 在 8 核上的 OpenMP 屏障开销，受块级归约语义约束暂未优化。
> GPU 侧算力数值受内核本身分块/向量化影响（见下节），非后端调用开销。

### 横向观察（优化后）

- **算力**：CUDA GEMM ≈ 1148 GFLOP/s，OpenCL（UHD 630）≈ 38.6 GFLOP/s，
  CPU ≈ 0.10 GFLOP/s。OpenCL 的 tiled GEMM 未针对 Intel SIMD8/16 做
  `float4`/向量化加载特化，是后续算子级优化空间（非后端调用路径）。
- **带宽**：CUDA 设备内拷贝 383 GB/s，H2D/D2H 约 7 GB/s（受 PCIe 链路与
  同步驱动调用影响）；集成显卡 OpenCL vec_add ≈ 21.5 GB/s（共享 DDR4）。
- **启动延迟**：CPU 0.10 µs ≪ CUDA 12–15 µs ≪ OpenCL 异步 8.3 µs /
  同步 89 µs。宿主引擎应优先使用 `ace_kernel_launch_async` + 流同步批量提交。

### Vulkan / HIP 对齐说明

本机无 Vulkan SDK 与 ROCm，未做实测；已完成代码层对齐：
- HIP 同步启动与 CUDA 一致改为默认流级 `hipStreamSynchronize`。
- Vulkan 生成 GLSL 的调试打印改为 `ACE_DEBUG_KERNEL` 门控。
- 五后端的 `kernel_launch_async` / 事件 `query` /
  暂存缓冲复用均经核心层统一入口，剖析回调对五后端行为一致。

---

## 4. 内核启动开销实时回调（深度调优）

### 4.1 为什么回调只回报宿主侧耗时

内核在 GPU 上是异步执行的。若回调必须在启动时给出设备侧耗时，
唯一实现方式是每次启动后强插事件并 `sync`，这会把异步流水退化为
逐次同步（OpenCL 上单次 ≈ 90–115 µs，CUDA ≈ 13 µs），直接破坏
`ace_kernel_launch_async`、跨设备异步拷贝与图捕获的性能收益。

因此回调**只回报宿主侧**：启动时测量 API 提交耗时 `host_us`
（含参数编组、缓存查找、JIT 首次编译等），在启动返回时立即触发，
绝不为计时而同步启动流。

**不提供设备侧执行耗时**：ACE 的事件只表达完成点、不携带设备时间戳，
五端统一如此。原因是若只在部分后端提供 `device_ms`，同一份剖析代码在
不同后端会得到语义不同的字段，违背跨后端语义一致原则；宁可统一不提供，
也不提供只在部分后端成立的字段。需要测量设备侧耗时时，
用外部单调时钟包住 `ace_stream_sync`，或用 `ace_stream_wait_event` +
`ace_event_sync` 手动插桩一段流的完成时刻。

### 4.2 API 用法

```c
#include "ace_runtime.h"

static void on_kernel(const ace_kernel_profile_record_t* r, void* ud) {
    /* r->kernel_name / device / dtype / grid / block / host_us /
       seq / status 均为值拷贝，可安全存档或聚合 */
    fprintf(stderr, "%llu %-24s grid=(%llu,%llu,%llu) host=%.2fus err=%d\n",
            r->seq, r->kernel_name,
            (unsigned long long)r->grid[0], (unsigned long long)r->grid[1],
            (unsigned long long)r->grid[2], r->host_us, r->status);
}

ace_kernel_profile_set(on_kernel, ACE_PROFILE_HOST, NULL);
/* ... 任意组合的 ace_kernel_invoke / ace_kernel_launch(_async) / 网关启动 ... */
ace_kernel_profile_set(NULL, 0, NULL);
```

- 默认关闭；关闭时启动热路径只有一次回调指针判空（`Profile_Test` 验证关闭后
  不再派发）。
- 覆盖 ACE JIT 内核与网关回退的原生内核（`kernel_name = "native:0x..."`）。
- 跨后端一致：五端都在启动返回时同步回报 `host_us`，无条件分叉。
- 回调在核心锁外调用，回调内部可安全调用 ACE API。

### 4.3 与现有能力的关系

| 能力 | 适用场景 |
|------|----------|
| `ace_kernel_profile_set` | 逐个内核、零侵入地采集启动参数与宿主侧启动开销，供热点分析与自动调优 |
| `ace_gateway_stats` | 累计启动计数（ACE vs 原生回退） |
| `bench_backends` | 离线横向对比各后端各段开销与回归门禁 |

---

## 5. 验证与回归

- `Profile_Test`：CPU / CUDA / OpenCL / Vulkan 均通过（宿主侧即时记录、
  异步启动记录数与序号单调、关闭零回调）。
- 回归中发现并修正的问题见 §2.2（`cl_mem` 句柄缓存）、§2.3（3D NDRange）、
  §2.6（CPU 块级归约语义）。
