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

## Cross-Backend View Semantics

`ace_buffer_offset` creates a non-owning view of `[byte_offset, byte_offset + size)` in a
buffer (nested views accumulate offsets). Offsets are applied internally per backend:
Vulkan uses `VkDescriptorBufferInfo.offset`, OpenCL uses `clCreateSubBuffer(REGION)` when
the offset is aligned to `CL_DEVICE_MEM_BASE_ADDR_ALIGN` and falls back to a temporary
staging buffer (copy-in / launch / copy-out) for arbitrary byte offsets, CPU uses
data-pointer arithmetic, CUDA/HIP advance the device base pointer in `kernel_launch_ex`.
`ace_buffer_read/write/copy/memset/copy_2d`, their async range variants, and both synchronous
and async kernel launches honor views consistently: when the backend lacks an offset-capable
async entry, the core drains the stream and takes the equivalent offset-aware path internally.
Only `ace_native_kernel_launch` (raw precompiled kernels, no argument offset channel) rejects
view arguments with `ACE_ERROR_NOT_SUPPORTED` instead of silently reading the underlying buffer
start. Covered by `buffer_offset_view` and `buffer_offset_nested_view` in `Portability_Test`,
and `adaptive_view_async` in `Runtime_Test`.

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
| `k_dot4_i8(a,b,c)` / `k_vdot4_i8(...)` | `__dp4a` (sm_61+), scalar on older architectures | `sdot4` on selected gfx architectures, scalar otherwise | Scalar expansion | GLSL scalar expansion | Header-inline bit-exact dot4 (`ace_detail_dot4_i8`, no cross-DLL call) |
| `k_f16_to_f32` / `k_f32_to_f16` / `k_bf16_to_f32` / `k_f32_to_bf16` | `__device__ inline` bit conversion | Same as CUDA | `ushort`/`as_float`/`as_uint` | GLSL bit operations | Header-inline bit conversion (`ace_detail_*`, shared with exported API) |
| `k_f32_to_u32_bits` / `k_u32_to_f32_bits` | `__float_as_uint` / `__uint_as_float` | Same as CUDA | `as_uint` / `as_float` | `floatBitsToUint` / `uintBitsToFloat` | Header inline (`std::bit_cast`) |
| `k_fma` / `k_ldg` / `k_syncwarp` | `fmaf` / `__ldg` / `__syncwarp` | Same as CUDA | `fma` / direct load / `barrier` | GLSL built-ins / direct load / `barrier` | Header-inline FMA3 dispatch on supported x86 (`ACE_CPU_ISA_FMA`), double-intermediate single-rounding fallback / direct load / no-op; GCC and Clang x86-64 also emit AVX2+FMA kernel variants (OPT-B17) |
| `k_threadfence` / `k_threadfence_system` | `__threadfence` / `__threadfence_system` | Same as CUDA | `mem_fence(CLK_GLOBAL_MEM_FENCE)` (both levels identical) | `memoryBarrier()` (both levels identical) | `ace_core` API (sequentially consistent barrier, both levels identical) |
| `ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT` (OPT-M08) | `cp.async.cg/ca.shared.global` + `commit_group`/`wait_group 0` on sm_80+; scalar + `__syncthreads()` on sm_50~75 | Scalar + `__syncthreads()` | `async_work_group_copy` + `wait_group_events` | Work-group-distributed scalar copy + `barrier()` | Work-group-distributed scalar copy + `ace_cpu_barrier()` |
| `k_warp_reduce_sum/max/min` | Shuffle fast path | Same as CUDA | Native subgroup or identity fallback | GLSL subgroup | Identity (single lane) |
| `atomic_add/max/min/cas/xchg/...` | CUDA atomic built-ins | HIP atomic built-ins | OpenCL atomic built-ins | GLSL atomics | `ace_core` API (`__atomic`/`Interlocked`) |
| Multi-function source (helper + entry) | Supported (`__device__ inline`) | Supported | Supported (`inline`, pointers get `__global`) | Supported (translated to GLSL functions; pointer helpers specialized per call site) | Naturally supported (member functions) |
| Internal compile config `max_threads` | `__launch_bounds__`; when unset, auto-filled from the actual launch block threads (same as HIP) | `__launch_bounds__`; when unset, auto-filled to at least 2 wave/SIMD (8 wave/CU, capped by device max_threads) or launch block threads | Ignored | Ignored | Ignored |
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
  persistent grid, raised by the internal OPT-A09 calibrated effective-parallelism bound when
  available — fixes Vulkan placeholder `compute_units=1`), `k_nt_load`/`k_prefetch` (non-temporal
  load / L2 prefetch with documented degradation), `k_swizzle_xor`/`k_lds_pad` (bank-conflict
  layout helpers), `ACE_VEC_WIDTH`/`ACE_VEC_LOAD`/`ACE_VEC_STORE` (device-agnostic vector-width
  DSL tuned per device by OPT-O12 behind bit-exact gates) — one source, five backends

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
  - Optional JIT resource reporting (`ACE_JIT_REPORT=1`): prints per-kernel register count, local memory (spills) and static shared memory via `cuFuncGetAttribute` at compile time; off by default, no API change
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
  - Full device properties: `vendor`/`arch`/`warp_size`/`clock_rate_khz`/`l2_cache_size`/`integrated`;
    vendor extensions are queried when present (NVIDIA `cl_nv_device_attribute_query`: compute
    capability → `arch="sm_<MM>"`, `compute_major/minor`, warp width; AMD
    `cl_amd_device_attribute_query`: GFXIP family → `arch="gfx<major><minor>"`, wavefront width,
    per-CU local memory), otherwise `arch` falls back to `"opencl"`/`"cpu"` and unavailable fields
    stay `0` (unknown; standard OpenCL has no per-CU resident-thread query, so
    `max_threads_per_cu` remains 0 and the JIT prelude degrades to `max_threads`); subgroup width
    prefers `CL_DEVICE_SUB_GROUP_SIZES_INTEL` / the probed vendor width; the default fallback path
    has `warp_size=1`, and when native subgroups pass the first-use correctness self-probe (OPT-A09)
    the detected width matches `ACE_DEVICE_WARP_SIZE` (`ACE_OCL_SUBGROUPS=0/1` overrides for debugging)
  - Stream extensions: `wait_event` / `query` / `is_capturing` / `launch_host_func`;
    events support `query` (command recording enqueues a lightweight marker; queue profiling stays off).
    `launch_host_func` uses a marker + `clSetEventCallback` trigger with ordered serial dispatch;
    `ace_stream_sync` / `ace_stream_destroy` drain in-flight callbacks before returning, matching
    `cuLaunchHostFunc` stream-order semantics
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
  - **Note**: `vk_shutdown` destroys the device and all associated objects but intentionally skips `vkDestroyInstance`; on NVIDIA 595.x with OpenCL/CUDA ICDs co-loaded in the same process, explicit instance teardown unloads the shared `libnvidia-glcore` and crashes in `dlclose`. The instance is reclaimed at process exit
  - Software FP16/BF16 conversion (`f16_to_f32` / `f32_to_f16` / `bf16_to_f32` / `f32_to_bf16`) is bit-exact with the header-inline host helpers (`ace_detail_*` in `include/ace.h`) (round-to-nearest-even, subnormals, underflow, Inf/NaN)
  - **Memory allocation (internal)**: prefers `DEVICE_LOCAL` memory — `DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` (ideally `HOST_CACHED`) when available, so integrated GPUs keep the direct mapped path; otherwise unmapped device-local memory on discrete GPUs with transparent host transfers through a reusable per-device staging buffer + `vkCmdCopyBuffer` (`vkCmdFillBuffer` for aligned memsets). CPU reads of write-combined mapped memory are routed through the cached staging path. The same-device D2D copy path uses `vkCmdCopyBuffer` directly.
- **Extension requirements**:
  - FLOAT16: `GL_EXT_shader_explicit_arithmetic_types_float16`
  - INT64: `GL_EXT_shader_explicit_arithmetic_types_int64`

### CPU
- **Status**: complete implementation, no runtime dynamic compilation required
- **Device count**: 1 (the local CPU)
- **Implementation**: the `ACE_KERNEL` macro expands both a kernel source string and a C++ class template; the CPU backend instantiates and executes per data type
- **Dispatch**: `ACE_KERNEL` in user files generates both a single-threaded execution callback `_ace_cpu_thread_*` and a contiguous-range entry `_ace_cpu_range_*` (`ace_cpu_thread_range_fn_t`); both are forwarded through the core bridge `src/core/engine_cpu.c` to the CPU backend's `src/cpu/cpu_dispatch.c`. The grid/block loops, thread count, and OpenMP scheduling all live in the CPU backend, not in `ace.h`.
- **Parallelism**: the backend auto-detects OpenMP via CMake (`ACE_CPU_ENABLE_OPENMP` defaults to ON); it runs in parallel when the logical thread count is >= 4096, otherwise serially; the thread count is controlled by standard `OMP_NUM_THREADS`. `GID/LID/BSIZE` are thread-local, so OpenMP parallelism is safe. On 1D grids each worker thread receives a contiguous range and calls the generated range entry, which derives `(bid, lid)` once and advances coordinates incrementally inside the loop, invoking the kernel member directly.
- **Shared memory/barriers**: supports `ACE_SHARED(type, name, count)` and `BARRIER()`; when a kernel uses these primitives, scheduling switches to block-level mode (each block runs on an OpenMP thread group, default 256KB block shared buffer, tunable via `cfg.shared_mem`). The block barrier is a cache-line-separated generation barrier with x86 `pause` spinning and an adaptive yield policy for oversubscribed teams. This mode requires OpenMP to be enabled at build time. `ACE_SHARED_ELEMS` derives tile counts from the 256 KB budget; if a fixed-size kernel overflows the block buffer, `ace_cpu_shared_alloc` returns a scratch sentinel and the dispatcher reports `ACE_ERROR_MEM` instead of crashing.
- **Limitations**: block-level mode spawns `BSIZE` threads per block, so use reasonable block sizes; without OpenMP, shared-memory kernels return `ACE_ERROR_BACKEND`; `GID` is linearized as `x + nx*(y + ny*z)`, consistent with the 1D `GID` convention of GPU backends under 1D launches
- **Usage**: identical to other backends; source files that define `ACE_KERNEL` must be compiled as C++
- **Support**: all data types, scalar arguments, memory read/write, and synchronization; `test_kernel`, `test_dtype`, and `test_memory` all run the CPU as a real device
- **Runtime extensions**: streams (`create`/`destroy`/`sync`/`query`/`wait_event`/`is_capturing`/`launch_host_func`),
  events (`record`/`sync`/`query`), async memory and host memory registration;
  without a native `kernel_launch_async`, the core layer degrades to a synchronous launch, so `ace_kernel_invoke_async` still works;
  graph capture (`ace_graph_*`) returns `ACE_ERROR_NOT_SUPPORTED`
- **ISA-tiered dispatch (OPT-T09)**: `src/core/engine_cpu_isa.c` probes CPU ISA capabilities
  (SSE2/AVX/FMA/AVX2/AVX512F/VNNI/NEON) once at runtime (`ace_cpu_isa_caps()`), keeps a primitive
  dispatch table (`ace_cpu_isa_fns()`) and reports the cross-backend `ACE_DEVICE_CAP_VNNI`
  capability bit from the same source. `ACE_FORCE_CPU_ISA`
  (`base`/`avx`/`avx2`/`avx512`/`vnni`/`all`) deterministically downgrades (never fabricates)
  for regression testing; covered by `Cpu_Isa_Test` / `Cpu_Isa_Force_Base_Test`. Kernel hot-path
  `k_dot4_i8` / `k_vdot4_i8` use header-inline `ace_detail_dot4_i8` instead of cross-DLL dispatch;
  the single-call AVX2 `dot4_i8` variant was removed after A/B measured a 1.39× regression.
- **Kernel ISA multiversioning (OPT-B17)**: on GCC and Clang x86-64, `include/ace.h` emits a
  baseline and an AVX2+FMA (`target("avx2,fma")`, `fp-contract=off`) variant of every `ACE_KERNEL`
  / `ACE_KERNEL_MIXED`; `ace::cpu::use_avx2_tier()` selects once from `ace_cpu_isa_caps()`.
  Kernel coordinates are instance members of a per-thread stack object, so the 1D range loop has
  no per-element `thread_local` writes and auto-vectorizes. `ACE_DEVICE_LIB` helpers needing
  coordinates receive them as explicit parameters. Other compilers/architectures (MSVC) generate
  only the baseline variant. Bit-equivalence across `base`/`avx2`/`default` is gated by
  `CPU_ISA_Tiers_Test`.

## Adaptive Shared Memory Across Backends

Capacity-dependent kernels use `ACE_SHARED_ELEMS(bytes_per_item, max_items)` instead of a fixed
element count. The formula and macros live in `include/ace.h` (host + CPU) and are stringified by
`src/core/ace_shared_policy.h` into a single JIT prefix injected by all four GPU backends
(`src/{cuda,hip,opencl,vulkan}/*_type_utils.c`), so there is no second formula to drift.

| Backend | `ACE_DEVICE_MAX_SHARED_MEMORY` | `ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU` | JIT prefix injection |
|---|---|---|---|
| CPU | static 262144 B (256 KB) | same as `ACE_DEVICE_MAX_SHARED_MEMORY` | header macros directly; runtime overflow check in `cpu_dispatch.c` |
| CUDA | `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK` | `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR` | NVRTC source prefix (`cuda_type_utils.c`) |
| HIP | `hipDeviceProp_t::sharedMemPerBlock` | `hipDeviceProp_t::sharedMemPerMultiprocessor` | hipRTC source prefix (`hip_type_utils.c`) |
| OpenCL | `CL_DEVICE_LOCAL_MEM_SIZE` | same as max per work group | `clBuildProgram` source prefix (`opencl_type_utils.c`) |
| Vulkan | `limits.maxComputeSharedMemorySize` | same as max per work group | GLSL source prefix (`vulkan_type_utils.c`) |

Default `ACE_SHARED_POLICY_BLOCKS_PER_CU = 2` reserves capacity for two resident blocks per CU
when the device reports a per-CU total larger than the per-block limit, and
`ACE_SHARED_POLICY_RESERVE = 256` bytes are withheld from the raw budget for static array
alignment and backend/driver implicit shared-memory overhead (NVIDIA OpenCL `ptxas` adds
16 bytes to static `__local` usage). Kernels always clamp and never emit a JIT `#error`.
`ace_shared_plan_1d` (`src/core/engine_shared.c`) returns the identical
`tile_elems` on the host and rejects only the impossible `bytes_per_item > budget` case with
`ACE_ERROR_NOT_SUPPORTED`. Verified on CPU/CUDA/OpenCL/Vulkan (4 devices)/HIP by
`Portability_Test`: `shared_adaptive`, `shared_adaptive_cap`, `shared_adaptive_limits`.

### Dynamic shared memory (`ACE_SHARED_DYN`, OPT-O01)

`ACE_SHARED_DYN(type, name, count)` is a device-agnostic declaration whose size is supplied by
`ace_launch_config_t.shared_mem` (bytes), not by a compile-time constant in the kernel source:

| Backend | Lowering | >48 KB opt-in / carveout |
|---|---|---|
| CUDA | `extern __shared__ __align__(16) type name[]` | `cuFuncSetAttribute(..., CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` when `shared_mem > 48 KB`; optional `shared_carveout` via `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT` |
| HIP | same | `hipFuncSetAttribute(..., hipFuncAttributeMaxDynamicSharedMemorySize)`; carveout via `hipFuncAttributePreferredSharedMemoryCarveout` |
| OpenCL | `__local type name[(ACE_DYN_SHARED_BYTES)/sizeof(type)]`, byte count injected into `clBuildProgram` options | determined by launch config / device local memory limit |
| Vulkan | `shared type name[ACE_DYN_SHARED_ELEMS]` hoisted to global scope by `hoist_shared_decls()`; element count injected as a shaderc macro | compile-time sized by `shared_mem/4`; no runtime opt-in |
| CPU | `ace_cpu_shared_alloc()` from the block shared buffer sized by `cfg.shared_mem` | no opt-in needed |

`kernel_def.shared_mem` participates in `ace_kernel_cache_key` and in every backend's persistent
compile-cache key (`ACE_DYN_SHARED_BYTES` / `ACE_DYN_SHARED_ELEMS`), so switching sizes between
launches never aliases a stale compiled specialization. `tests/test_dynamic_smem.c`
(`Dynamic_Smem_Test`) verifies 8/16/8-again/64 KB round-trips plus 64 KB with `shared_carveout=100`:
32 passed, 0 failed, 8 skipped (skips are devices whose opt-in/per-CU limit is below 64 KB).

## Adaptive Runtime Contract

Portable runtime APIs never return `ACE_ERROR_NOT_SUPPORTED`: the core layer (`src/core/engine_runtime.c`,
`src/core/engine_memory.c`) absorbs backend differences internally — offset-aware async views
(drain stream then take `kernel_launch_ex` / synchronous offset path), managed and stream-ordered
allocation fallbacks, host-staging memset/copy, blocking equivalents for stream/event queries and
wait-event, `is_capturing = 0`, host callback after draining the stream, and no-op `prefetch` /
`graph_upload` hints. Consequently callers need neither per-backend branches nor per-call
capability trial-and-error.

Only unemulable native interop retains `ACE_ERROR_NOT_SUPPORTED`, queryable once at initialization
with `ace_runtime_caps(dev)` (an unset bit guarantees `NOT_SUPPORTED`; a set bit indicates the
capability family exists, though individual entry points may still be limited by device/driver
conditions):

| Capability bit | CUDA | HIP | OpenCL | Vulkan | CPU | Guarded APIs |
|---|---|---|---|---|---|---|
| `ACE_RUNTIME_CAP_IPC_HANDLE` | Yes | — | — | — | — | `buffer_export/release/import_mem_handle`, `release_mapped_ptr` |
| `ACE_RUNTIME_CAP_NATIVE_MODULE` | Yes | Yes | — | Yes | — | `native_module_*`, `native_get_kernel`, `native_kernel_launch` |
| `ACE_RUNTIME_CAP_NATIVE_HANDLE` | Yes | Yes | Yes | Yes | Yes | `device_native_handle`, `buffer_native_ptr`, `backend_native_info` (`native_handle`) |
| `ACE_RUNTIME_CAP_PINNED_HOST` | Yes | Yes | — | — | Yes | `host_alloc` / `host_register` / `host_unregister` / `host_free` |
| `ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT` | Yes | Yes | — | — | Yes (software wait) | `stream_wait_value32` |
| `ACE_RUNTIME_CAP_P2P` | Yes | Yes | — | — | — | `device_can_access_peer`, `device_enable_peer` |
| `ACE_RUNTIME_CAP_GRAPH_CAPTURE` | Yes | Yes | — | — | — | `graph_begin/end/cancel_capture`, `graph_instantiate`, `graph_launch` |

Verified by `Runtime_Test` (`adaptive_view_async`, `adaptive_alloc_and_hints`,
`runtime_caps_contract`) on CPU/CUDA/OpenCL/Vulkan (4 devices)/HIP. `ace_stream_query`
is non-blocking on backends with a native query (HIP/CUDA/Vulkan) and may return
`ACE_ERROR_NOT_READY` while asynchronous work such as `hipFreeAsync` is still pending.

## Test Status and Verification

Supported architectures/runtimes, verified devices, test-suite coverage and historical
baselines are maintained in [`DEVICES.md`](DEVICES.md). Performance measurements and
internal tuning mechanisms and per-technique status are in
[`PERFORMANCE.md`](PERFORMANCE.md).

Current host (2026-12-30, CPU + CUDA GTX 1050 Ti + OpenCL UHD 630 + Vulkan ×2): full `ctest`
**26/26 passed** (including `AB_Harness_Test`). Linux 8-device baseline (M3): **22/22 passed**.

### Performance Alignment

All performance mechanisms are framework-internal and device-agnostic for callers: device
capability bitmask discovery (OPT-T04), JIT-injected arch guard macros (OPT-C04), CPU ISA-tiered
dispatch (OPT-T09), internal launch-geometry auto-tuning (OPT-O10 / partial OPT-B16), portable
async global→shared copy (OPT-M08), internal device buffer reuse pool (OPT-M09), Vulkan descriptor
cache + stream batching (OPT-O11), lightweight adaptive CPU block barrier (OPT-B18), CPU 1D fast
indexing (§2.8.5 of `PERFORMANCE.md`), optional JIT resource reporting (`ACE_JIT_REPORT=1`, CUDA),
and the optional profiling callback `ace_kernel_profile_set`. Reproducible A/B comparisons with
restart-per-arm, median of N and a bit-exact output-equality gate live in `tests/lib/ace_ab.h`
(`AB_Harness_Test`, test-only). `bench_backends`, `bench_launch_floor`, `bench_launch_geometry`
and `bench_buffer_pool` are the manual benchmarks (not part of CTest).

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
