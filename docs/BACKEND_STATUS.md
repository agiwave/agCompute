# AgCompute Backend Status

## Backend Implementation Status

| Backend | Status | Notes |
|---------|--------|-------|
| CUDA | Complete | NVRTC runtime compilation, table-driven architecture |
| HIP | Complete | hipRTC runtime compilation, table-driven architecture, supports AMD gfx906 and other architectures |
| OpenCL | Complete | Runtime compilation, table-driven architecture |
| Vulkan | Complete | SPIR-V compilation (requires shaderc), table-driven architecture |
| CPU | Complete | Macro expansion to source string + C++ class templates, unified kernels execute directly |
| Metal | Not implemented | Not implemented |

## Data Type Support Matrix

| Data type | Size | CUDA | HIP | OpenCL | Vulkan | CPU | Notes |
|-----------|------|------|-----|--------|--------|-----|-------|
| **FLOAT32** | 4B | Yes | Yes | Yes | Yes | Yes | Single-precision float - fully supported |
| **FLOAT64** | 8B | Yes | Yes | Yes | Yes | Yes | Double-precision float - fully supported |
| **INT32** | 4B | Yes | Yes | Yes | Yes | Yes | 32-bit integer - fully supported |
| **INT64** | 8B | Yes | Yes | Yes | Yes | Yes | 64-bit integer - fully supported |
| **FLOAT16** | 2B | Yes | Yes | Yes | Yes | Yes | Half-precision float - common in AI inference |
| **BFLOAT16** | 2B | Yes | Yes | Yes | Yes | Yes | Brain float - common in AI training |
| **INT8** | 1B | Yes | Yes | Yes | Yes | Yes | 8-bit integer - common in quantization |
| **UINT8** | 1B | Yes | Yes | Yes | Yes | Yes | 8-bit unsigned integer |
| **INT16** | 2B | Yes | Yes | Yes | Yes | Yes | 16-bit integer |
| **BOOL** | 1B | Limited | Limited | Limited | Limited | Yes | Boolean - limited support |

## Portable Primitive Support

| Primitive | CUDA | HIP | OpenCL | Vulkan | CPU |
|-----------|------|-----|--------|--------|-----|
| `k_wave_size` / `k_shuffle*` / `k_ballot` | Native warp | Native wavefront | Native with subgroups, otherwise single-lane fallback | Native subgroup (measured 32/64/8) | Single lane |
| `k_reduce_sum/max/min`, `k_prefix_scan` | Shuffle fast path (`wave>=32` and divisible) | Same as CUDA | Native subgroup fast path; tree fallback | Tree | Tree |
| `k_dot4_i8(a,b,c)` | `__dp4a` (sm_61+), scalar on older architectures | `sdot4` on selected gfx architectures, scalar otherwise | Scalar expansion | GLSL scalar expansion | Scalar (`ace_core` API) |
| `k_f16_to_f32` / `k_f32_to_f16` / `k_bf16_to_f32` / `k_f32_to_bf16` | `__device__ inline` bit conversion | Same as CUDA | `ushort`/`as_float`/`as_uint` | GLSL bit operations | `ace_core` API (RNE) |
| `k_f32_to_u32_bits` / `k_u32_to_f32_bits` | `__float_as_uint` / `__uint_as_float` | Same as CUDA | `as_uint` / `as_float` | `floatBitsToUint` / `uintBitsToFloat` | Header inline (`std::bit_cast`) |
| `k_fma` / `k_ldg` / `k_syncwarp` | `fmaf` / `__ldg` / `__syncwarp` | Same as CUDA | `fma` / direct load / `barrier` | GLSL built-ins / direct load / `barrier` | `ace_core` API / direct load / no-op |
| `k_threadfence` / `k_threadfence_system` | `__threadfence` / `__threadfence_system` | Same as CUDA | `mem_fence(CLK_GLOBAL_MEM_FENCE)` (both levels identical) | `memoryBarrier()` (both levels identical) | `ace_core` API (sequentially consistent barrier, both levels identical) |
| `ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT` (OPT-M08) | `cp.async.cg/ca.shared.global` + `commit_group`/`wait_group 0` on sm_80+; scalar + `__syncthreads()` on sm_50~75 | Scalar + `__syncthreads()` | `async_work_group_copy` + `wait_group_events` | Work-group-distributed scalar copy + `barrier()` | Work-group-distributed scalar copy + `ace_cpu_barrier()` |
| `k_warp_reduce_sum/max/min` | Shuffle fast path | Same as CUDA | Native subgroup or identity fallback | GLSL subgroup | Identity (single lane) |
| `atomic_add/max/min/cas/xchg/...` | CUDA atomic built-ins | HIP atomic built-ins | OpenCL atomic built-ins | GLSL atomics | `ace_core` API (`__atomic`/`Interlocked`) |
| Multi-function source (helper + entry) | Supported (`__device__ inline`) | Supported | Supported (`inline`, pointers get `__global`) | Supported (translated to GLSL functions; pointer helpers specialized per call site) | Naturally supported (member functions) |
| Internal compile config `max_threads` | `__launch_bounds__` | `__launch_bounds__` | Ignored | Ignored | Ignored |
| Internal compile config `max_regs` | NVRTC `--maxrregcount` | Ignored | Ignored | Ignored | Ignored |
| Internal compile config `opt_level` | NVRTC has no `-O` knob | `-O3` (default `-O2`) | Ignored | Ignored | Ignored |
| Dynamic shared memory > 48KB | `cuFuncSetAttribute` set automatically before launch | `hipFuncSetAttribute` set automatically before launch | Determined by launch config | Static size of the shared array | `calloc` |

> `k_f32_to_u32_bits` / `k_u32_to_f32_bits` perform pure bit reinterpretation with no NaN canonicalization
> or flush-to-zero: NaN payloads, signaling NaNs, ±0 and subnormals keep their exact bit patterns across all
> five backends. On CPU they are header-inline via `std::bit_cast` to avoid an `ace_core` link dependency.
>
> The former built-in GEMM/GEMV kernels have been moved out of the framework and now exist as performance test cases:
> `tests/bench_gemm.c` (tiled GEMM / INT8 GEMM / MoE grouped GEMM) and
> `tests/bench_gemv_quant.c` (Q8_PACKED / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K).
> Run: `bench_gemm CUDA`, `bench_gemv_quant CUDA` (pass `CPU`/`OPENCL`/`HIP` to filter devices).
>
> Qwen4-35B-A3B-style kernel suite and end-to-end inference benchmark: `tests/test_qwen4_kernels.c` (correctness)
> and `tests/bench_qwen4.c` (single decoder-layer inference, compared token by token against the host reference).
> Run: `test_qwen4_kernels`, `bench_qwen4 CPU` / `bench_qwen4 OPENCL`.
>
> `test_qwen4_kernels` also includes portable kernels ported from Qwen4 branch tuning ideas:
> `q4_gemv_q8_4rows` (4 rows per block share activations, 16-element vectorized weight loads) and
> `q4_moe_gate_up_i8` (int8 dp4a fused gate/up + SwiGLU).
> Note: on some Vulkan drivers (such as Intel ARL), warp-level shuffle reductions do not fully match
> `gl_SubgroupSize` behavior. Cross-backend kernels should prefer `k_reduce_sum`, or use
> `k_warp_reduce_*` only in single-block, single-wave scenarios.

## Backend Architecture

### Table-Driven Design

All backends use the same table-driven architecture:

```
+-----------------------------------------------------+
|                  User application layer              |
|              ACE_KERNEL, ace_kernel_invoke           |
+-----------------------------------------------------+
                          |
+-----------------------------------------------------+
|                   Core engine layer                  |
|   Device management, memory management, kernel       |
|   scheduling, argument passing                       |
+-----------------------------------------------------+
                          |
+-----------------------------------------------------+
|                  Backend layer                       |
|  +--------+--------+--------+--------+------------+  |
|  |  CUDA  |  HIP   | OpenCL | Vulkan |    CPU     |  |
|  | dev->  | dev->  | dev->  | dev->  | templates  |  |
|  | dtype_ | dtype_ | dtype_ | dtype_ | + dispatch |  |
|  | table  | table  | table  | table  | loop       |  |
|  | ops_   | ops_   | ops_   | ops_   |            |  |
|  | table  | table  | table  | table  |            |  |
|  |(global)|(global)|(global)|(global)|            |  |
|  +--------+--------+--------+--------+------------+  |
+-----------------------------------------------------+
```

Each backend contains:
- **Data type table** (`*_dtype_table.h/c`): **device-scoped**, initialized dynamically from device capabilities
  - Type names, extensions, conversion functions, macro definitions
  - Automatically decides whether emulated implementations are needed based on device capabilities
  - Each device has its own type table instance
- **Kernel ops table** (`*_kernel_ops_table.h/c`): **globally unique**, generic op injection logic
  - One inject function per operation, implemented as a cohesive unit
  - Automatically generates native or emulated implementations from type information
- **Device capability reporting (OPT-T04)**: every backend fills `ace_device_props_t.capabilities`
  with the `ACE_DEVICE_CAP_*` bitmask (`MMA_F16`/`DP4A`/`FP8`/`XMX`/`VNNI`/`NATIVE_F16`); GPU backends
  additionally inject `ACE_DEVICE_CAPS` / `ACE_HAS_*` / `ACE_DEVICE_ARCH_TIER` / `ACE_WAVE_SIZE`
  into JIT-compiled kernel source from the same device facts (`ace_device_guards_prelude` in
  `src/ace_backend_api.h`), so kernel authors select paths by capability bit, never by vendor ISA name
- **Portable perf primitives (OPT-O03/M04/M05)**: `ace_device_suggest_grid()` (device-derived
  persistent grid), `k_nt_load`/`k_prefetch` (non-temporal load / L2 prefetch with documented
  degradation), `k_swizzle_xor`/`k_lds_pad` (bank-conflict layout helpers) — one source, five backends

### Architectural Advantages

1. **High cohesion**: each operation's full implementation lives in one inject function
2. **Low coupling**: types and operations are fully isolated
3. **Easy to extend**: adding a new type only requires a new entry in the type table
4. **Easy to maintain**: all type/op logic is centralized in the tables
5. **Multi-device support**: each device manages its own type table, adapting to different hardware capabilities

## Backend Status Details

### CUDA
- **Compilation**: NVRTC runtime compilation
- **Dependency**: NVIDIA CUDA Toolkit
- **Table-driven implementation**:
  - `cuda_dtype_table.h/c`: data type table (device-scoped, initialized from compute capability)
  - `cuda_kernel_ops_table.h/c`: kernel ops table (globally unique)
- **Features**:
  - Full kernel compilation and execution support
  - FLOAT16/BFLOAT16 choose native or emulated implementations based on compute capability
  - Automatically enables `-use_fast_math` for performance
- **Minimum requirement**: CUDA Compute Capability 6.0+ (FP16 support recommended)

### HIP
- **Compilation**: hipRTC runtime compilation
- **Dependency**: AMD ROCm/HIP (default `/opt/rocm`, override with `-DHIP_ROOT_DIR`)
- **Table-driven implementation**:
  - `hip_dtype_table.h/c`: data type table
  - `hip_kernel_ops_table.h/c`: kernel ops table
- **Features**:
  - Uses `hipGetDeviceProperties` to obtain the device architecture (e.g. `gfx906`) and passes it to hipRTC `--offload-arch`
  - FLOAT16 uses `__half`, BFLOAT16 uses `__hip_bfloat16`
  - Supports scalar arguments, memory read/write, and synchronization with behavior identical to the CUDA backend
- **Verified**: all core tests pass on AMD Radeon gfx906

### OpenCL
- **Compilation**: runtime compilation
- **Dependency**: OpenCL SDK
- **Table-driven implementation**:
  - `opencl_dtype_table.h/c`: data type table (device-scoped, initialized from extension support)
  - `opencl_kernel_ops_table.h/c`: kernel ops table (globally unique)
- **Features**:
  - Cross-platform GPU/CPU support
  - FLOAT16 detected via the `cl_khr_fp16` extension
  - BFLOAT16 stored as `ushort` plus conversion functions
  - Automatically adds the `__global` qualifier to pointer arguments
  - Full device properties: `vendor`/`arch="opencl"`/`warp_size`/`clock_rate_khz`/`l2_cache_size`/`integrated`;
    subgroup width prefers `CL_DEVICE_SUB_GROUP_SIZES_INTEL`; the default fallback path has `warp_size=1`,
    and when native subgroups are enabled with `ACE_OCL_SUBGROUPS=1` it matches `ACE_DEVICE_WARP_SIZE`
  - Stream extensions: `wait_event` / `query` / `is_capturing` / `launch_host_func`;
    events support `query` (command recording enqueues a lightweight marker; queue profiling stays off)
  - Memory extensions: `wrap_native` (wraps an external `cl_mem`, `owned=0`); graph capture has no native API and returns `ACE_ERROR_NOT_SUPPORTED`
- **Notes**: some devices may lack `cl_khr_fp16`; `cl_khr_subgroups` built-ins are unusable on some drivers, so the workgroup fallback is used by default

### Vulkan
- **Compilation**: SPIR-V compilation (shaderc)
- **Dependency**: Vulkan SDK + shaderc
- **Table-driven implementation**:
  - `vulkan_dtype_table.h/c`: data type table (device-scoped, initialized from feature detection)
  - `vulkan_kernel_ops_table.h/c`: kernel ops table (globally unique)
- **Features**:
  - Supports all Vulkan devices
  - Device capability detection (shaderFloat16/shaderInt64, etc.)
  - Automatically selects native or emulated implementations based on device capabilities
  - Correct push constant alignment handling
  - Full device properties: `vendor` mapped from `vendorID` to a vendor name (unknown vendors fall back to `"Vulkan"`),
    `arch="vulkan_<major>_<minor>"` (Vulkan has no vendor architecture name; the driver-reported API version expresses the implementation generation)
  - Stream extensions: `sync` / `query` (non-blocking fence query) / `wait_event`
  - Events are implemented as "submit an empty batch": the batch is ordered after already-enqueued stream work, so its completion implies that all stream work before `record` has completed. The event carries its own fence as the host-side observation point: `sync` waits on the fence and `query` checks its status; `wait_event` attaches `pWaitSemaphores` to the next `vkQueueSubmit` (timeline events also carry a `VkTimelineSemaphoreSubmitInfo` target value), so the queue waits on the GPU side without blocking the host
  - **Note**: `pWaitDstStageMask` is optional in the Vulkan spec, but Intel ANV and Mesa crash inside `vkQueueSubmit` when it is `NULL`, so it is explicitly set to `TOP_OF_PIPE`
  - Software FP16/BF16 conversion (`f16_to_f32` / `f32_to_f16` / `bf16_to_f32` / `f32_to_bf16`) is bit-exact with the host helpers in `src/core/engine_primitives.c` (round-to-nearest-even, subnormals, underflow, Inf/NaN)
  - Native handle reach: `ace_device_native_handle` returns `VkDevice`, `ace_buffer_native_ptr` returns `VkBuffer`; `ace_buffer_wrap_native` returns `ACE_ERROR_NOT_SUPPORTED` (Vulkan buffers are opaque handles, not host-mappable pointers)
- **Extension requirements**:
  - FLOAT16: `GL_EXT_shader_explicit_arithmetic_types_float16`
  - INT64: `GL_EXT_shader_explicit_arithmetic_types_int64`

### CPU
- **Status**: complete implementation, no runtime dynamic compilation required
- **Device count**: 1 (the local CPU)
- **Implementation**: the `ACE_KERNEL` macro expands both a kernel source string and a C++ class template; the CPU backend instantiates and executes per data type
- **Dispatch**: `ACE_KERNEL` in user files only generates a single-threaded execution callback `_ace_cpu_thread_*`; the callback is forwarded through the core bridge `src/core/engine_cpu.c` to the CPU backend's `src/cpu/cpu_dispatch.c`. The grid/block loops, thread count, and OpenMP scheduling all live in the CPU backend, not in `ace.h`.
- **Parallelism**: the backend auto-detects OpenMP via CMake (`ACE_CPU_ENABLE_OPENMP` defaults to ON); it runs in parallel when the logical thread count is >= 4096, otherwise serially; the thread count is controlled by standard `OMP_NUM_THREADS`. `GID/LID/BSIZE` are thread-local, so OpenMP parallelism is safe.
- **Shared memory/barriers**: supports `ACE_SHARED(type, name, count)` and `BARRIER()`; when a kernel uses these primitives, scheduling switches to block-level mode (each block runs on an OpenMP thread group, default 256KB block shared buffer, tunable via `cfg.shared_mem`). This mode requires OpenMP to be enabled at build time.
- **Limitations**: block-level mode spawns `BSIZE` threads per block, so use reasonable block sizes; without OpenMP, shared-memory kernels return `ACE_ERROR_BACKEND`; `GID` is linearized as `x + nx*(y + ny*z)`, consistent with the 1D `GID` convention of GPU backends under 1D launches
- **Usage**: identical to other backends; source files that define `ACE_KERNEL` must be compiled as C++
- **Support**: all data types, scalar arguments, memory read/write, and synchronization; `test_kernel`, `test_dtype`, and `test_memory` all run the CPU as a real device
- **Runtime extensions**: streams (`create`/`destroy`/`sync`/`query`/`wait_event`/`is_capturing`/`launch_host_func`),
  events (`record`/`sync`/`query`), async memory and host memory registration;
  without a native `kernel_launch_async`, the core layer degrades to a synchronous launch, so `ace_kernel_invoke_async` still works;
  graph capture (`ace_graph_*`) returns `ACE_ERROR_NOT_SUPPORTED`
- **ISA-tiered dispatch (OPT-T09)**: `src/core/engine_cpu_isa.c` probes CPU ISA capabilities
  (SSE2/AVX/AVX2/AVX512F/VNNI/NEON) once at runtime (`ace_cpu_isa_caps()`), dispatches primitive
  implementations through a function table (`ace_cpu_isa_fns()`), and reports the cross-backend
  `ACE_DEVICE_CAP_VNNI` capability bit from the same source. `ACE_FORCE_CPU_ISA`
  (`base`/`avx`/`avx2`/`avx512`/`vnni`/`all`) deterministically downgrades (never fabricates)
  for regression testing; covered by `Cpu_Isa_Test` / `Cpu_Isa_Force_Base_Test`.

## Test Status

Linux 8-device baseline (CPU + NVIDIA CUDA + OpenCL + HIP gfx906 + Vulkan x4):
all core CTest cases pass (22/22). Windows 5-device local validation (CPU + CUDA GTX 960M +
OpenCL NVIDIA ICD + Vulkan GTX 960M/Intel HD 530): all core CTest cases pass (25/25). Per-device summary:
- `API_Test`: 7/7 passed
- `Memory_Test`: 72/72 passed
- `Kernel_Test`: 88/88 passed
- `Data_Type_Test`: 72/72 passed
- `LLM_Kernel_Test`: 24/24 passed
- `Portability_Test`: 223/223 passed (1 skipped: Intel ANV `subgroup_shuffle_down` boundary)
- `Qwen4_Kernel_Test`: 24/24 passed
- `Mixed_Dtype_Test`: 8/8 passed
- `Device_Lib_Test`: 24/24 passed
- `Runtime_Test`: Windows 5-device 28/28 passed (2 skipped where a backend lacks an extension); Linux 8-device baseline 44/44 passed (4 skipped) — device properties/capability macros/events/async invocation/stream host callback (`OPT-P05`)/native wrapping x all backends
- `Arch_Guards_Test`: 8/8 passed (JIT-injected `ACE_DEVICE_ARCH_TIER`/`ACE_WAVE_SIZE`/`ACE_DEVICE_CAPS`/`ACE_HAS_*` vs host `ace_device_props` parity x CPU/CUDA/OpenCL/HIP/Vulkan)
- `Perf_Primitives_Test`: 24/24 passed (`ace_device_suggest_grid` persistent coverage, `k_nt_load`/`k_prefetch`, `k_swizzle_xor`/`k_lds_pad` x all backends)
- `Launch_Geometry_Test`: PASS (internal `ace_device_auto_launch_1d` correctness and auto block range on software-SIMT devices; explicit `ace_launch_config_t` still wins)
- `Async_Copy_Test`: PASS (OPT-M08 `ACE_ASYNC_COPY*` multi-segment copy, unaligned source offsets, FLOAT32/FLOAT16/BFLOAT16 x CPU/CUDA/OpenCL/Vulkan x2; CUDA sm_80+ `cp.async` and HIP code-level aligned only)
- `Pipeline_Test`: PASS (OPT-B02 portable 4-tile double-buffered global→shared pipeline built on OPT-M08 + OPT-M05, FLOAT32/FLOAT16/BFLOAT16 x 5 devices)
- `Buffer_Pool_Test`: PASS (OPT-M09 core-internal best-fit device buffer reuse pool: repeated alloc/free, best-fit reuse, multi-buffer liveness, out-of-order frees and content isolation x 5 devices)
- `Cpu_Isa_Test` / `Cpu_Isa_Force_Base_Test`: 3/3 passed each (ISA caps sanity, `ace_cpu_dot4_i8` parity vs portable reference, `ACE_FORCE_CPU_ISA=base` downgrade)
- `Profile_Test`: 24/24 passed (kernel profiling callback: immediate host-side timing, device-side async timing, zero callbacks when disabled x all backends)
- `Gateway_Test`: PASS
- `MultiDevice_Test`: 2/2 passed (cross-device copies, offset copies, and 2D copies)
- `Native_Interop_Test`: PASS

### Performance Alignment

For per-stage performance analysis and measured comparisons, see `docs/PERFORMANCE.md`; `bench_backends` provides a
cross-backend comparison matrix covering launch, events, bandwidth, compute, cold compile, gateway, and cross-device copy.
`bench_launch_floor` (OPT-O06) additionally measures the launch floor three ways (N×sync / batched async+single sync /
graph replay) on all local devices — see `docs/PERFORMANCE.md` §3.1 for the Linux baseline.
Current optimizations include CUDA/HIP stream-level synchronization, disabling profiling on the OpenCL default queue and caching scalar arguments,
reusing host staging buffers, removing `getenv` and repeated scans from the gateway/CPU hot paths, gating Vulkan debug output,
device capability bitmask discovery (OPT-T04), JIT-injected arch guard macros (OPT-C04), CPU ISA-tiered dispatch (OPT-T09),
internal launch-geometry auto-tuning (OPT-O10 / partial OPT-B16), portable async global→shared copy (OPT-M08),
internal device buffer reuse pool (OPT-M09), Vulkan descriptor cache + stream batching (OPT-O11),
lightweight CPU block barrier (OPT-B18), and the optional kernel profiling callback `ace_kernel_profile_set`.

> The Vulkan backend has been built and verified with LunarG Vulkan SDK 1.4.370.0 (Windows, Intel HD Graphics 530 + NVIDIA GeForce GTX 960M) and with `libvulkan-dev` + `libshaderc-dev` (Linux, verified on Intel ARL / AMD RADV VEGA20 / NVIDIA A3000 / llvmpipe); non-conformant Mesa Dozen D3D12 bridge ICDs (`conformanceVersion=0`, `VK_DRIVER_ID_MESA_DOZEN`) are filtered internally in `src/vulkan/vulkan_device.c`. Full `ctest` passes 22/22 (Linux, 2026-12-30) and 25/25 (Windows, 2026-12-30).

### Backend Test Coverage
- CPU: pass (single-threaded static template execution)
- CUDA: pass (system `/usr/local/cuda-13.1`)
- HIP: pass
- OpenCL: pass
- Vulkan: pass (SDK + shaderc; `test_portability` skips the driver-divergent `subgroup_shuffle_down` boundary case on Intel ANV, documented above)

### Data Type Tests (`test_dtype`)
- **Coverage**: FLOAT32/FLOAT64/INT32/INT64/FLOAT16/BFLOAT16/INT8/UINT8/INT16
  x ADD/SUB/MUL/DIV/SQUARE/ABS/SCALE/MAX/MIN/EQ/NE/LT/LE/GT/GE
- **Checks**: generic double expected values, dtype normalization, output guard bounds checks, repeated compilation cache
- **Result**: 36 passed, 0 failed, 0 skipped on CPU/CUDA/OpenCL/HIP

### Functional Tests (`test_kernel`)
- Binary arithmetic: ADD/SUB/MUL/DIV
- Scalar arguments: SCALE/FILL
- Memory transfer: COPY
- Activations and math functions: ReLU/Sigmoid/ABS/SQUARE/sqrt/exp/sin/cos/log/pow
- Boundary guards, 1D launch configuration, repeated-call cache hits, large-size parallel dispatch

## Performance Benchmarks

Run the benchmarks:
```bash
cd build && ./bin/benchmark
```

Test items:
- Vector addition bandwidth
- Vector multiplication bandwidth

Reports effective bandwidth (GB/s) per device and validates results; benchmarks are not part of CTest.

## Usage Examples

### FLOAT16 Example
```c
#include "ace.h"

/* Define a kernel (using generic ACE_T) */
ACE_KERNEL(vec_add_fp16,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

/* Execute the FLOAT16 kernel */
void* args[] = {&n, buf_a, buf_b, buf_c};
size_t sizes[] = {sizeof(int), ACE_ARG_BUFFER, ACE_ARG_BUFFER, ACE_ARG_BUFFER};
ace_kernel_invoke(dev, _ace_get_vec_add_fp16(),
                  ACE_DTYPE_FLOAT16, N, args, sizes, 4);
```

### Scalar Argument Example (SCALE operation)
```c
ACE_KERNEL(vec_scale,
    void vec_scale(int n, ACE_T alpha, ACE_T* a, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = alpha * a[i];
    }
);

/* FLOAT32 */
float alpha = 2.0f;
ace_kernel_invoke(dev, _ace_get_vec_scale(), ACE_DTYPE_FLOAT32, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (size_t[]){sizeof(int), sizeof(float), 0, 0}, 4);

/* FLOAT16 */
uint16_t alpha = ace_float_to_float16(2.0f);
ace_kernel_invoke(dev, _ace_get_vec_scale(), ACE_DTYPE_FLOAT16, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (size_t[]){sizeof(int), sizeof(uint16_t), 0, 0}, 4);
```

## Changelog

### v1.2.6 (latest)
- Global device function library `ACE_DEVICE_LIB`: share device-side helpers across `ACE_KERNEL` blocks, injected on all five backends and included in the cache key as a library version; `Device_Lib_Test` passes

### v1.2.5
- Dual-type kernels `ACE_KERNEL_MIXED` + `dtype2` cache key: `ACE_T` (dtype) and `ACE_T2` (cfg->dtype2, `ACE_DTYPE_AUTO` follows the primary type) can be mixed in one kernel, with `k_to_float2/k_from_float2` conversion helpers; all five backends inject `ACE_T2` and emulated type definitions, CPU dispatches via templates; regular `ACE_KERNEL` has zero combination overhead
- Added `Mixed_Dtype_Test` (5 `(ACE_T, ACE_T2)` pairs x 2 kernels, passes on CPU/OpenCL); fixed the missing `VK_MIXED_PREFIX` placeholder and argument misalignment in Vulkan

### v1.2.4
- 128-bit vector memory access and packed dot-product primitives (`k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`, `k_vdot4_i8`, `k_f16x2_to_f32/k_bf16x2_to_f32`), unified across all five backends
- CPU block-level collective primitives moved to the API: `k_reduce_sum/max/min`, `k_prefix_scan`, `_ace_shared_alloc` consolidated into `ace_core`, with `ace.h` only thin-forwarding; reduction/scan barrier count reduced to a fixed 2
- Qwen4-style vector kernels and scalar/vector Q8 GEMV microbenchmarks (`bench_vec_gemv`)

### v1.2.1
- Added `ACE_SHARED` shared memory and portable `BARRIER()`: supported on CUDA/HIP/OpenCL/CPU
- CPU automatically switches to block-level OpenMP scheduling for kernels using shared memory/barriers (scheduling details stay in the CPU backend)
- GPU backend argument limit raised from 16 to 32, and OpenCL `clSetKernelArg` errors are checked
- Kernel codegen debug output is off by default; set `ACE_DEBUG_KERNEL=1` to enable
- Added a shared-memory block reduction test to `Kernel_Test`

### v1.2.0
- Unified 1D/2D/3D index semantics: `GID_X/Y/Z`, `LID_X/Y/Z`, `BID_X/Y/Z`, `BSIZE`, `NBLOCKS`, `GRID_X/Y/Z`
- Added LLM type conversion and math helpers: `k_to_float`, `k_from_float`, `kexp`, `krsqrt`, etc.
- Added `ace_buffer_copy` (direct copy on the same backend, automatic host staging across devices) and buffer bounds checks
- Fixed context selection for memory read/write/free under multi-device context switching in CUDA
- Added LLM kernel tests (RMSNorm/SwiGLU/softmax/row-vector linear layer) and multi-device tests
- Added `docs/LLM_GUIDE.md` and `docs/ROADMAP.md`

### v1.1.0
- Refactor: data type tables changed from global to device-scoped
  - CUDA: initialized dynamically from compute capability
  - OpenCL: initialized dynamically from device extension support
  - Vulkan: initialized dynamically from device features
- Tests: implemented DIV and SCALE operation tests for integer types
- Fix: verified unsigned wraparound for UINT8 subtraction tests

### v1.0.0
- Completed the table-driven architecture refactor for the three backends
- Fixed FLOAT16/BF16/INT64/FLOAT64 support in the Vulkan backend
- Fixed Vulkan push constant alignment
- Fixed the OpenCL `__global` qualifier position
- Fixed OpenCL scalar argument passing
- Refactored the test suite: 4 core tests + 3 example tests, all passing
