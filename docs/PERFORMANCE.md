# Cross-Backend Performance Analysis and Comparison

This document presents AgCompute (ACE)'s performance bottleneck analysis, implemented optimizations, measured comparisons, and the profiling callback mechanism for deep kernel tuning across **CPU / CUDA / OpenCL / Vulkan / HIP**.

---

## 1. Measurement Environment and Method

Device inventory, capabilities and per-host verification results are maintained in
[`DEVICES.md`](DEVICES.md) (single source). This document refers to those environments by ID:

| ID | Environment | Used for |
|---|---|---|
| M1 | Current Windows host: Core i5-8300H (4C/8T), CPU + CUDA GTX 1050 Ti (sm_61, NVRTC 12.9) + OpenCL Intel UHD 630 + Vulkan ×2 | §2–§3 baseline, §3.5–§3.9 latest results |
| M2 | Windows host: GTX 960M (NVRTC 11.8) + OpenCL NVIDIA ICD + Vulkan GTX 960M / Intel HD 530 | §3.2–§3.4 internal-mechanism A/B |
| M3 | Linux host: Ultra 7 265K + RTX A3000 (CUDA 13.1) + OpenCL + HIP gfx906 + Vulkan ×4 | §3.1 launch-floor baseline |

Unified benchmark: `./bin/bench_backends [CPU|CUDA|OPENCL]`
(`tests/bench_backends.c`, using the monotonic clock in `tests/lib/ace_bench.h`;
after warm-up each phase loops for ≥150–200 ms and takes the mean; the device is specified explicitly to avoid interference between concurrent runtimes).

Covered phases: synchronous launch, amortized async submission, event round-trip, H2D/D2H/D2D/memset bandwidth,
vector memory-access bandwidth, pure FMA compute peak, tiled FP32 GEMM, cold JIT compilation,
gateway hot-kernel dispatch, cross-device copy bandwidth.

> All optimizations in this document are **framework-internal**: callers and `ACE_KERNEL` sources
> stay device-agnostic; no vendor/backend branching is added to user code.

---

## 2. Phase-by-Phase Analysis and Optimization

### 2.1 Compilation and Kernel Cache

- **Current state**: all five backends use `ace_kernel_cache_key(def)` (kernel id + dtype/dtype2 + device library version + `ace_compile_config_t`) as the hash bucket key, with linear search inside buckets.
- **Optimizations**:
  - Each backend's cache key already includes per-kernel compile config (fast_math/unroll/tile_size/max_regs/opt_level); different specializations never share cache entries.
  - Vulkan originally printed GLSL unconditionally on every compilation; now it uses the same `ACE_DEBUG_KERNEL=1` switch as CUDA/OpenCL, eliminating large stdout overhead on the production path.
  - OpenCL generated code injects `-DACE_DEVICE_*` capability macros and `-cl-fast-relaxed-math` (when fast_math is enabled) at compile time; CUDA/HIP inject `--use_fast_math` / `-DACE_UNROLL`, etc.
- **Remaining headroom**: linear bucket search and device-library string assembly on first compile; negligible compared to tens to hundreds of milliseconds of JIT compilation.

### 2.2 Argument Marshalling and `clSetKernelArg`

- **Optimization**: OpenCL added an argument-value cache (`ocl_kernel_t.arg_values` + device-level `arg_mutex`), skipping `clSetKernelArg` when scalar arguments are unchanged.
- **Important constraint (found and fixed via regression tests)**: **`cl_mem` handles must not be cached by value** — after a buffer is freed, the runtime may reuse the same handle address, and a cache hit would leave the kernel bound to a freed object, causing lost writes. Therefore pointer arguments still call `clSetKernelArg` every time; only scalar arguments are cached.
- **Dimensionality**: tried changing `clEnqueueNDRangeKernel` from 3D to adaptive dimensions, but it triggered hangs on the local Intel OpenCL CPU runtime (`GID/LID/BID` macros expand in 3D), so it was reverted to a consistent 3D NDRange. Semantic consistency comes first.

### 2.3 Kernel Launch and Synchronization (Largest Cross-Backend Difference)

- **CUDA/HIP**: synchronous launch originally called `cuCtxSynchronize()` / `hipDeviceSynchronize()` (waiting for all streams in the context/device); changed to stream-level synchronization `cuStreamSynchronize(CU_STREAM_LEGACY)` / `hipStreamSynchronize(0)`, matching the default stream of this launch and no longer waiting unnecessarily for other async streams.
- **OpenCL**: removed `CL_QUEUE_PROFILING_ENABLE` from the default command queue; event recording uniformly uses lightweight `clEnqueueMarkerWithWaitList` instead of enqueuing a 4B profiling copy. Launch/argument-setting failures print specific OpenCL error codes when `ACE_DEBUG=1`, aiding diagnosis.
- **Measured results**: CUDA synchronous launch 19.10 → 14.84 µs (-22%), async submission 16.88 → 12.46 µs (-26%); OpenCL synchronous launch 112.20 → 89.38 µs (-20%). OpenCL synchronous launch is still much higher than async submission (89 µs vs 8.3 µs) because the Intel CPU runtime's `clFinish` incurs about 90–110 µs of queue-thread wake-up overhead per command. **Recommendation: batch async submissions + a single `ace_stream_sync`; avoid per-launch synchronous submission.**

### 2.4 Events and Streams

- CUDA/HIP use native events; OpenCL uses `cl_event` + marker; CPU events use a monotonic clock; Vulkan events are described in `docs/BACKEND_STATUS.md`.
- Events express completion points only and carry no device-side timestamp, uniformly across the five backends; the profiling callback does not insert synchronization into the launch path.

### 2.5 Cross-Device Copy and Staging Buffer

- `ace_buffer_copy` cross-device, `ace_copy_range_staged` (with offsets), and `ace_buffer_copy_2d` non-P2P fallback previously called `malloc`/`free` host staging every time.
- **Optimization**: introduced a thread-local reusable staging buffer `ace_host_staging()` (up to 64 MB resident per thread; oversized copies allocate once; `ace_cleanup` releases the main thread's staging buffer), eliminating per-call allocation and page-fault overhead.
- **Measured**: CPU→CUDA 16 MB cross-device copy 1.69 → 4.17 GB/s (+147%).

### 2.6 Gateway Dispatch and CPU Scheduling

- The gateway debug switch `ACE_GATEWAY_DEBUG` changed from `getenv` per call to a static cache; CPU backend `BARRIER(`/`ACE_SHARED(` detection results are cached per kernel id; QPC frequency is cached.
- Tried shrinking the CPU blocked-mode OpenMP team to the core count for software SIMT batching, but block-level reductions such as `k_reduce_sum` / `k_prefix_scan` require all BSIZE logical threads to participate in the barrier simultaneously; batching breaks results (reverted). This is a semantic constraint that must be solved before further CPU backend speedups: **block-level barrier semantics > CPU scheduling overhead optimization**.

---

## 3. Measured Performance Comparison (Before → After Optimization)

Historical baseline measured on M1 (`bench_backends`, 2026-12-29):

| Metric | Unit | CPU Before→After | CUDA Before→After | OpenCL Before→After |
|--------|------|------------------|-------------------|---------------------|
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
| Cross-device 16 MB copy | GB/s | — | **1.69 → 4.17** (CPU→CUDA) | — |

> * CPU FMA and GEMM numbers are within normal measurement variation; the low CPU GEMM throughput comes from OpenMP barrier overhead of 256-thread blocks on 8 cores, currently left unoptimized due to block-level reduction semantics constraints. GPU compute numbers are affected by the kernel's own tiling/vectorization (see below), not backend call overhead.

### Cross-Backend Observations (After Optimization)

- **Compute**: CUDA GEMM ≈ 1148 GFLOP/s, OpenCL (UHD 630) ≈ 38.6 GFLOP/s, CPU ≈ 0.10 GFLOP/s. OpenCL's tiled GEMM is not specialized for Intel SIMD8/16 with `float4`/vectorized loads, which is future operator-level optimization headroom (not the backend call path).
- **Bandwidth**: CUDA device-local copy 383 GB/s, H2D/D2H about 7 GB/s (affected by PCIe link and synchronous driver calls); integrated-GPU OpenCL vec_add ≈ 21.5 GB/s (shared DDR4).
- **Launch latency**: CPU 0.10 µs ≪ CUDA 12–15 µs ≪ OpenCL async 8.3 µs / sync 89 µs. Host engines should prefer `ace_kernel_launch_async` + stream synchronization for batch submission.

### Vulkan / HIP Alignment Notes

No Vulkan SDK or ROCm on this machine, so no measurements; code-level alignment completed:
- HIP synchronous launch, like CUDA, changed to default-stream `hipStreamSynchronize`.
- Vulkan GLSL debug printing is gated by `ACE_DEBUG_KERNEL`.
- All five backends' `kernel_launch_async` / event `query` / staging buffer reuse go through unified core-layer entry points; the profiling callback behaves identically on all five backends.

### 3.1 Linux Re-baseline and Launch Floor (OPT-O06, `bench_launch_floor`)

New environment (2026-12-30): Linux, Intel Core Ultra 7 265K (20 threads, AVX2), NVIDIA RTX A3000 Laptop GPU
(CUDA 13.1 / OpenCL / Vulkan), AMD gfx906 (HIP/ROCm 9.0), plus Vulkan on Intel ARL iGPU and llvmpipe.
`tests/bench_launch_floor.c` measures the launch floor three ways on all 8 local devices:
N×`ace_kernel_launch` (sync), batch-32 `ace_kernel_launch_async` + single `ace_stream_sync`, and
graph capture/instantiate/replay of 32 noop kernels. Measured µs/call:

| Path | CPU | CUDA | OpenCL | HIP | Vulkan (ARL / VEGA20 / A3000 / llvmpipe) |
|---|---:|---:|---:|---:|---:|
| launch_sync | 0.03 | 5.75 | 6.04 | 8.79 | 170 / 26 / 34 / 22 |
| launch_async (batch 32) | 0.03 | **1.61** | **1.69** | 2.27 | 164 / 26 / 36 / 22 |
| graph_replay (32 nodes) | N/A | 25.6 | N/A | 45.1 | N/A (no graph API) |

Observations:
- **Batched async submission meets the ≤2 µs/call acceptance on CUDA (1.61) and OpenCL (1.69)**; HIP is close (2.27). The decode path should use `ace_kernel_launch_async` + a single `ace_stream_sync` instead of per-launch synchronous submission.
- **Small-graph replay is slower than batched submission** (25.6 / 45.1 µs/call): graph instantiate/upload cost is not amortized over only 32 noop nodes. Graph payoff requires decode-window-scale capture (hundreds of nodes) — tracked as future work under OPT-O06/OPT-P02.
- Vulkan launch floor is driver-dominated (22–170 µs/call across four devices in the Linux baseline) and its async path showed no batching benefit before OPT-O11; Vulkan graph capture is not implemented (returns `ACE_ERROR_NOT_SUPPORTED`).
- **Windows local re-measurement after OPT-O11** (§3.3): internal Vulkan descriptor caching + stream batching cut `launch_async` from ~201–204 µs/call to **5.02** (GTX 960M) and **13.23 µs/call** (Intel HD 530), now the lowest GPU async floor on this machine; CUDA 33.77, OpenCL 9.47, CPU 0.60 µs/call.
- CPU launch floor is 0.03 µs/call on both paths (static template execution, no JIT).

### 3.2 Internal Launch Geometry and Portable Async Copy (OPT-O10 / OPT-B16 / OPT-M08)

Both mechanisms are **fully internal**: `ace_kernel_invoke` and user `ACE_KERNEL` sources contain no
device/vendor/ISA branching; explicit `ace_launch_config_t` passed to `ace_kernel_launch` always takes
precedence.

**Internal launch geometry (OPT-O10 / partial OPT-B16, commits `8776862`, `12cd194`)** —
`ace_device_auto_launch_1d()` in `src/core/engine_device.c` caches `ace_kernel_needs_block()`
(detects `BARRIER(` / `ACE_SHARED(`) per kernel template. Hardware-subgroup GPUs keep `block=256`;
software-SIMT devices with block-level kernels converge to a power-of-two `[4,64]` team at ~half
hardware concurrency, avoiding the 256-thread block barrier storm on 8-core CPUs. Latest
`bench_launch_geometry` A/B (auto vs explicit `block=256`):

With the lightweight CPU block barrier (OPT-B18, §3.4), the latest `bench_launch_geometry` A/B is:

| Device | auto (ms/launch) | fixed 256 (ms/launch) | Speedup |
|---|---:|---:|---:|
| CPU | **4.6–5.1** | 43–47 | **~9×** |
| CUDA (GTX 960M) | **0.048** | 0.047 | ~1.0× |
| OpenCL (NVIDIA ICD) | fluctuates | fluctuates | 0.80–1.13× |
| Vulkan (GTX 960M) | **0.288** | 0.321 | 1.11× |

(Before OPT-B18 the same CPU A/B was 312.858 vs 840.519 ms/launch, 2.69×; before OPT-O10 the
original fixed-256 baseline was 630.747 ms/launch. `test_launch_geometry` verifies numerical
correctness of block-level kernels and the expected auto block range on software-SIMT devices,
while non-block kernels keep `block=256`.)

**Portable async global→shared copy (OPT-M08, commit `1f1de65`)** — `ACE_ASYNC_COPY_BEGIN/COPY/
COMMIT/WAIT` in `include/ace.h` uses array base + element offsets (no C pointer arithmetic, so the
same source compiles on GLSL and all other backends). The whole work-group cooperatively copies
`src[src_off..src_off+count)` → `dst[dst_off..dst_off+count)`; `WAIT` guarantees work-group visibility.
Internal mapping: CUDA sm_80+ `cp.async.cg/ca.shared.global` + `commit_group`/`wait_group 0`;
CUDA sm_50~75 / HIP / CPU / Vulkan documented work-group-distributed scalar copy + barrier;
OpenCL `async_work_group_copy` + `wait_group_events`. `test_async_copy` covers FLOAT32/FLOAT16/BFLOAT16
× {64,65,129,193} × unaligned source offsets, passing on CPU / CUDA / OpenCL / Vulkan ×2 (5 devices);
the CUDA sm_80+ `cp.async` path and HIP path are code-level aligned only on this machine.
`tests/test_pipeline.c` (OPT-B02) further exercises M08 in a portable 4-tile double-buffered
global→shared pipeline (prefetch next tile while computing current tile), passing on all 5 devices;
instruction-level `cp.async` overlap on sm_80+ hardware remains unmeasured locally.

### 3.3 Internal Buffer Pool and Vulkan Stream Batching (OPT-M09 / OPT-O11)

Both optimizations are **framework-internal** and require no caller changes:

**Internal device buffer reuse pool (OPT-M09, commit `29b6e70`)** — `src/core/engine_memory.c`
best-fit reuses native buffers from regular `ace_buffer_alloc/free` (128 entries, ≤16 MB each,
≤64 MB/device, `ACE_BUFFER_POOL=0` for A/B diagnostics). Managed / Async / Wrap allocations keep
their original semantics; the pool is flushed on `ace_device_release()` and `ace_cleanup()`.
`bench_buffer_pool` repeated alloc/free A/B (µs per alloc+free, on vs off):

| Device | pool on | pool off | Reduction |
|---|---:|---:|---:|
| CPU | 0.128 / 0.106 / 0.107 | 0.205 / 1.054 / 31.503 | up to ~294× |
| CUDA (GTX 960M) | 0.193 / 0.121 / 0.202 | 504.665 / 543.897 / 543.722 | ~2600–4400× |
| OpenCL (NVIDIA ICD) | 0.115 / 0.116 / 0.117 | 2.239 / 2.186 / 2.392 | ~19× |
| Vulkan (GTX 960M) | 0.114 / 0.113 / 0.114 | 467.331 / 489.545 / 602.654 | ~4100–5300× |

`test_buffer_pool` verifies best-fit reuse, multi-buffer liveness, out-of-order frees and content
isolation on all 5 local devices.

**Vulkan descriptor caching + stream batching (OPT-O11, commit `8efd5ee`)** —
`vk_cached_kernel_t` caches the last bound `VkBuffer` handles so `vkUpdateDescriptorSets` only runs
when bindings actually change; `vk_stream_flush()`/`vk_stream_sync()` accumulate up to 32 dispatches
into one command buffer and one `vkQueueSubmit`, flushing and waiting before any descriptor mutation
or pipeline rebuild so in-flight batches never race with descriptor updates. `bench_launch_floor`
Windows before/after (batch-32 async + single `ace_stream_sync`, µs/call):

| Device | before OPT-O11 | after OPT-O11 | Speedup |
|---|---:|---:|---:|
| Vulkan (GTX 960M) | 201.44 | **5.02** | **40×** |
| Vulkan (Intel HD 530) | 204.00 | **13.23** | **15×** |

### 3.4 Lightweight CPU Block Barrier (OPT-B18)

`BARRIER()` and the inter-block synchronization in `src/cpu/cpu_dispatch.c` previously used
`#pragma omp barrier`. Profiling on this Windows MinGW/libgomp build showed the OpenMP barrier
itself costs **79.9 / 153.6 / 312.0 µs** for 2 / 4 / 8 threads, dominating CPU block-level launches.
OPT-B18 (commits `5b22971`, `da935db`, fully internal to the CPU backend) replaces it with a
cache-line-separated, `seq_cst` generation barrier plus adaptive spin (4096 pure spins before
`SwitchToThread()`/`sched_yield()`), with a thread-private barrier context so concurrent launches
cannot interfere and oversubscription remains safe:

| Threads | `#pragma omp barrier` | Adaptive generation barrier | Speedup |
|---|---:|---:|---:|
| 2 | 79.9 µs | 0.10–0.20 µs | ~400–800× |
| 4 | 153.6 µs | 0.28–0.34 µs | ~450–550× |
| 8 | 312.0 µs | 0.78–0.79 µs | ~400× |

End-to-end CPU block-level kernel (2048 elements, `block=4`, 512 blocks × 3 barriers):
**327 → 1.5–1.7 ms/launch (~200×)**. Full `ctest` wall time dropped from 153.7 s to 108.9 s,
with `Qwen4_Kernel_Test` from 69.7 s to 28.7 s. Callers and `ACE_KERNEL` sources are unchanged.

---

### 3.5 CPU 1D Fast Indexing and Adaptive Block Barrier (OPT-B16 / OPT-B18 continuation, M1)

Both changes are **fully internal to the CPU backend**; callers and `ACE_KERNEL` sources are unchanged.

- **1D fast indexing** (`src/cpu/cpu_dispatch.c`): the 1D grid path (`ny=nz=by=bz=1`) derives
  `(bid, lid)` once per worker thread and advances them incrementally, eliminating per-element
  integer divisions/modulo; the blocked 1D path also fills thread info without per-block division.
  `bench_backends CPU` `vec_add` (4M floats): **1.36 → 2.10 GB/s (+54%)**.
- **Adaptive block barrier spin** (`cpu_block_barrier_wait`): adds an x86 `pause` hint while spinning;
  when the block team is oversubscribed (`team_size > omp_get_max_threads()`, e.g. explicit
  `block=256` on 8 threads) it switches to a short spin then yields instead of burning full spin
  budget. Barrier micro-benchmark (2000 barriers per launch, M1): 2/4 threads unchanged
  (0.11 / 0.20 µs), 8 threads **5.8 → 3.9 µs**, 16 threads **73.2 → 14.7 µs (~5×)**.
  Full `ctest` wall time dropped **144.5 → 121.9 s** (25/25 passing).
- **Benchmark correction** (`tests/bench_launch_geometry.c`): output buffer was sized for 256 blocks
  while the auto geometry launches 512 blocks (n=2048, block=4), and the fixed `block=256` warm-up
  polluted the libomp thread pool before measuring the auto path. With per-path warm-up and a
  1024-float buffer, M1 A/B is auto **0.35–0.39 ms/launch** vs fixed `block=256` **10.1–12.1 ms/launch
  (~29–31×)**; GPU devices keep `block=256` (auto vs fixed within noise).
- **Negative result (reverted)**: splitting the block team into multiple concurrent block groups
  (`teams = max_threads / bsize`) helped a compute-heavy block kernel only ~1.18× on this
  4-core/8-thread host, but degraded barrier-heavy kernels ~2× because 8 spinning threads contend on
  4 physical cores. Single-team block scheduling was kept; concurrency would need physical-core
  awareness to be worthwhile.

### 3.6 CPU Range-Execution Callback (OPT-B16 continuation, M1)

Internal to the CPU backend; kernel sources, `ACE_KERNEL` usage and caller code are unchanged.

- **What changed**: `ACE_KERNEL` on CPU now also generates a *range* entry
  (`_ace_cpu_range_<name>`, declared via `ace_cpu_thread_range_fn_t` / `ace_cpu_dispatch_range`).
  For a 1D grid, `src/cpu/cpu_dispatch.c` gives each OpenMP thread one contiguous index range,
  computes `(bid, lid)` once by division, and calls the range function, which writes the constant
  coordinate fields once and inside its loop updates `GID/GID_X/LID/LID_X/BID/BID_X` and the
  kernel object fields incrementally, invoking the member function directly (no per-element
  indirect `thread_fn` call, no per-element `ace_cpu_thread_info_t` refill).
- **Results (M1, `bench_backends CPU` / `bench_launch_geometry CPU`)**:
  `vec_add` 2.10 → **6.77–7.10 GB/s** (~3.3×, 7.1–7.4 ms/launch);
  `gemm_fp32` 0.18 → **0.40–0.48 GFLOPS** (~2.2–2.7×);
  `fma_peak_est` 3.39–3.44 GFLOPS (unchanged, compute bound);
  launch geometry auto **0.435 ms/launch** vs fixed `block=256` **14.3 ms/launch** (~33×).
- **Verification**: full `ctest` **25/25** passing on 5 devices (CPU / CUDA GTX 1050 Ti /
  OpenCL UHD 630 / Vulkan ×2), wall time 126.0 s.
- **Argument preload** (`include/ace.h`): the range entry loads kernel arguments once into a
  local tuple before the loop (`cpu_load_member_args` / `cpu_call_member_loaded`, reference
  parameters keep reference semantics) instead of re-reading the `args` array per element; the
  compiler can then keep argument values loop-invariant and treat output stores as non-aliasing.
  M1 host measurements are noisy: `vec_add` 6.7–8.7 GB/s and `fma_peak_est` 3.7–4.2 GFLOPS
  (before: 6.8–7.1 GB/s / 3.4 GFLOPS), no regression; `ctest` 25/25.
- **Not changed**: 2D/3D grids and block-level (`ACE_SHARED` / `BARRIER`) kernels still use the
  existing thread callback path; range fast path applies only when `is_1d` and a range entry exists.

### 3.7 CUDA Auto Launch Bounds (OPT-O02 continuation, M1)

Internal to the CUDA backend; no API or kernel-source change. When the caller has not set
`ace_compile_config_t.max_threads`, `cuda_kernel_launch_async` now fills it from the actual launch
block size so NVRTC emits `__launch_bounds__(block_threads)` (the HIP backend already did this).
The compile cache key includes this derived config, so different block sizes keep distinct
variants. M1 `bench_backends CUDA` (GTX 1050 Ti, sm_61): `gemm_fp32` **1145.7 → 1204–1229 GFLOPS
(+5–7%)**, `vec_add` 95.6–96.1 GB/s and `fma_peak_est` ~2.47–2.48 TFLOPS unchanged. Full `ctest`
**25/25** passing; wall time 123.6 → 149.0 s because `Qwen4_Kernel_Test` launches the same kernels
with several distinct block sizes (32/64/128/256), each compiling one variant — a one-time cold
cost per kernel geometry, not a steady-state regression.

### 3.8 Inline CPU FP16/BF16 Bit Conversion (OPT-T10 continuation, M1)

The FP16/BF16 bit-conversion algorithms now live once in `include/ace.h` as `static inline`
`ace_detail_*` helpers; the exported `ace_float16_to_float` / `ace_float_to_float16` /
`ace_bfloat16_to_float` / `ace_float_to_bfloat16` functions and the `ace::fp16` / `ace::bf16`
operators used by CPU kernels both call them. Previously every element of an FP16/BF16 CPU kernel
crossed the shared-library boundary (`ace_core`) for each conversion. Bit semantics are unchanged
(same code, RNE rounding, subnormals, NaN quieting). M1 full `ctest`: **25/25**, wall time
149.0 → **117.5 s**; `Qwen4_Kernel_Test` 48.5 → **29.2 s**, `Data_Type_Test` 6.9 → 5.8 s,
`Mixed_Dtype_Test` 6.9 → 6.0 s.

The same simplification was then applied to CPU `k_fma` (`std::fma`) and all `k_f16_to_f32` /
`k_f32_to_f16` / `k_bf16_to_f32` / `k_f32_to_bf16` / packed half/bf16 helpers; the now-unused
`ace_cpu_fma` and `ace_cpu_f16_to_f32` / `ace_cpu_f32_to_f16` / `ace_cpu_bf16_to_f32` /
`ace_cpu_f32_to_bf16` exported symbols were removed (public host-side `ace_float*_to_*` API is
kept and delegates to the same inline helpers). M1 `bench_backends CPU` `fma_peak_est`
3.89 → **5.32 GFLOPS**, `vec_add` 7.50 → **8.13 GB/s**; full `ctest` **25/25**. Native
FP16/BF16 arithmetic and explicit SIMD loop vectorization remain future work.

### 3.9 Vulkan Device-Local Memory with Transparent Staging (OPT-M13, M1)

Internal to the Vulkan backend; no API or kernel-source change. `vk_mem_alloc` now selects
`DEVICE_LOCAL` memory instead of unconditionally mapping host-visible memory:
`DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT` (preferring `HOST_CACHED`) is used when available
(integrated GPUs keep the direct mapped path); otherwise discrete GPUs get unmapped device-local
memory, and host transfers go through a reusable per-device staging buffer + `vkCmdCopyBuffer`
(`vkCmdFillBuffer` for 4-byte-aligned memsets). CPU reads of write-combined mapped memory are
also routed through the cached staging path, and same-device D2D copies use `vkCmdCopyBuffer`
directly. The device-level staging buffer and one-shot command buffer are guarded by atomic busy
flags (one-shot fallback when busy) and released with the device; `vk_copy_async` now delegates to
the same `vk_mem_copy` path instead of maintaining a duplicated transient command pool.

M1 `bench_backends VULKAN` (GTX 1050 Ti, discrete):

| Metric | Before | After |
|---|---:|---:|
| `vec_add` (4M) | 11.67 GB/s | **80.82 GB/s** (6.9×) |
| `gemm_fp32` | 77.80 GFLOPS | **870.73 GFLOPS** (11.2×) |
| `fma_peak_est` | 2249.57 GFLOPS | 2326.22 GFLOPS |
| `d2d` (64 MB) | 0.05 GB/s | **41.00 GB/s** |
| `h2d / d2h` (64 MB) | 6.20 / 0.04 GB/s | 6.62 / 3.75 GB/s |
| `memset` (64 MB) | 7.06 GB/s | 7.40 GB/s |

Intel UHD 630 (integrated, already on mapped device-local memory): `vec_add` 16.46 → 17.20 GB/s,
`gemm_fp32` 46.31 → 51.25 GFLOPS, `h2d/d2h` 9.72/9.24 GB/s, no regression. Full `ctest`
**25/25** passing on 5 devices (CPU / CUDA / OpenCL / Vulkan ×2), wall time ~125 s (Vulkan
small transfers in tests now pay per-call staging submit/wait overhead; benchmark kernels and
D2D/host bandwidth on discrete Vulkan improved substantially).

### 3.10 Optional JIT Resource Reporting (OPT-C10, CUDA)

`ACE_JIT_REPORT=1` enables a compile-time resource report in the CUDA backend (env-gated, off by
default, no public API or caller change): each newly compiled NVRTC kernel is queried with
`cuFuncGetAttribute` for per-thread registers, local memory (including spills), and static shared
memory, e.g. `[CUDA] JIT 'bb_gemm_tile' regs=64 local_bytes=0 shared_bytes=8192`. CI can run
`ACE_JIT_REPORT=1 ./bin/bench_backends CUDA` to gate register/spill regressions. HIP/OpenCL/Vulkan
do not expose equivalent register/spill counters, so this hook is CUDA-only (no silent divergence
in public semantics). Full `ctest` **25/25** passing.

### 3.11 Reproducible A/B Harness (OPT-A06)

`tests/lib/ace_ab.h` (test-only; no public API change) provides three guarantees that ad-hoc
`bench_*.c` comparisons lack:

- **Restart-per-arm**: every arm runs in a fresh child process (`--ace-ab-child <arm>`).
  Framework-internal switches (`ACE_BUFFER_POOL`, `ACE_FORCE_CPU_ISA`, `ACE_OCL_SUBGROUPS`, ...)
  are read once at first init, and JIT/back-end caches live for the process lifetime; comparing
  arms inside one process leaks state and invalidates the result.
- **Median of N**: warm-up iterations followed by N measured trials, reporting the median trial
  time (robust against host noise and turbo transients).
- **Output-equality gate**: FNV-1a 64-bit digest over the computed outputs; a speedup is accepted
  only when all arms are bit-identical, otherwise the gate fails and the comparison is rejected.

`AB_Harness_Test` (`tests/test_ab_harness.c`) checks the harness primitives (including an
intentional mismatch that the gate must reject) and runs two real A/B pairs on the same
`ACE_KERNEL(ab_vec_add)` source with internal switches only — callers never branch on devices
or backends:

| Pair | Arm A | Arm B | Median A / B | Speedup | Gate |
|---|---|---|---:|---:|---|
| `buffer_pool` | `ACE_BUFFER_POOL=0` | `ACE_BUFFER_POOL=1` | 1.1807 / 1.1362 ms | 1.039× | PASS (bit-identical) |
| `cpu_isa` | `ACE_FORCE_CPU_ISA=base` | `ACE_FORCE_CPU_ISA=all` | 0.5766 / 0.8002 ms | 0.721× | PASS (bit-identical) |

**Negative result logged (and resolved in §3.12)**: on M1 (i5-8300H, 65536 consecutive
single-value `ace_cpu_dot4_i8` calls), the AVX2 single-call dispatch was ~1.39× slower than the
portable scalar path (0.8002 vs 0.5766 ms) while remaining bit-identical: its four-lane SIMD
expansion does not amortize over one scalar call. The A/B harness also showed that the real kernel
hot path (`k_dot4_i8` / `k_vdot4_i8`) paid 4 cross-DLL calls per packed dot product. §3.12 fixes
both. The `buffer_pool` 1.039× result is within run-to-run noise; it is reported as inconclusive,
not as a proven gain.

### 3.12 Inline CPU Dot4 / Packed Dot4 Primitives (OPT-T10 continuation)

`ace_detail_dot4_i8` (`include/ace.h`, `static inline`, C/C++ common) now provides the single
bit-exact definition of the unsigned-wrap int8×4 dot product (identical to GPU `dp4a` wrap
semantics). `k_dot4_i8` and `k_vdot4_i8` in both `ace::cpu` and the `ACE_KERNEL` class macro call
it directly; `engine_cpu_isa.c:dot4_i8_portable` forwards to the same helper, and the slower
single-call AVX2 `dot4_i8` dispatch is removed. The exported `ace_cpu_dot4_i8` remains as the ISA
dispatch/parity verification entry point (OPT-T09), no longer on the kernel hot path. No public
API was added, and caller kernel source is unchanged.

Microbenchmark (2,000,000 packed `k_vdot4_i8` calls, volatile inputs, clang 17 `-O3`, M1):

| Path | Time | Speedup | Bit-exact |
|---|---:|---:|---|
| Before, `ACE_FORCE_CPU_ISA=all` (4× DLL + AVX2 single-call) | 76.171 ms | 1.00× | reference |
| Before, `ACE_FORCE_CPU_ISA=base` (4× DLL, scalar) | 51.713 ms | 1.47× | identical |
| After, inline `ace_detail_dot4_i8` | 19.125 ms | **3.98×** | identical |

Single-value `ace_cpu_dot4_i8` (DLL) vs inline `ace_detail_dot4_i8` (4,000,000 calls):
40.932 → 8.054 ms (5.08×, `ISA=all`) and 21.609 → 8.072 ms (2.68×, `ISA=base`), bit-identical.

### 3.13 Runtime FMA3 Dispatch for CPU `k_fma` (OPT-T10 continuation)

With default x86-64 compiler flags, `std::fma` lowers to a libm `fmaf` call (verified in generated
assembly), so every `k_fma` in a CPU kernel paid a CRT call. `include/ace.h:ace_detail_fma` now
queries the existing runtime ISA capability bit `ACE_CPU_ISA_FMA` once per translation unit
(benign static cache, no magic-static guard / no libc++ dependency) and calls a
`__attribute__((target("fma")))` inline helper that emits `vfmadd213ss` on FMA3 hardware; other
architectures and `ACE_FORCE_CPU_ISA=base` fall back to `std::fma`. Both paths are IEEE-754
single-rounding and bit-exact on finite/subnormal/Inf inputs (NaN payload canonicalization differs
between hardware and libm, so NaN inputs are excluded from the parity check). No API change.

Microbenchmark (10,000,000 dependent FMAs, clang 17 `-O3`, M1): `std::fma` 31.429 ms → FMA3
dispatch 20.617 ms (**1.52×**), bit-identical. `AB_Harness_Test` gates bit-exactness of `k_fma`
across `ACE_FORCE_CPU_ISA=base` vs `all` child processes, plus 100,000 random + edge samples in
`Harness_Unit`.

---

## 4. Real-Time Kernel Launch Overhead Callback (Deep Tuning)

### 4.1 Why the Callback Reports Only Host-Side Time

Kernels execute asynchronously on the GPU. If the callback had to report device-side time at launch, the only implementation would be inserting an event and `sync` after every launch, degrading async pipelines to per-launch synchronization (≈ 90–115 µs per call on OpenCL, ≈ 13 µs on CUDA), directly destroying the performance benefits of `ace_kernel_launch_async`, async cross-device copy, and graph capture.

Therefore the callback **reports only host-side time**: `host_us` measures API submission cost at launch (including argument marshalling, cache lookup, first-time JIT compilation, etc.), fired immediately when launch returns, and never synchronizes the stream for timing.

**No device-side execution time is provided**: ACE events express completion points only and carry no device timestamps, uniformly across the five backends. The reason is that providing `device_ms` on only some backends would give the same profiling code semantically different fields on different backends, violating cross-backend semantic consistency; better to omit it uniformly than provide a field valid on only some backends. To measure device-side time, wrap `ace_stream_sync` with an external monotonic clock, or manually instrument a stream's completion with `ace_stream_wait_event` + `ace_event_sync`.

### 4.2 API Usage

```c
#include "ace_runtime.h"

static void on_kernel(const ace_kernel_profile_record_t* r, void* ud) {
    /* r->kernel_name / device / dtype / grid / block / host_us /
       seq / status are all copied by value and safe to archive or aggregate */
    fprintf(stderr, "%llu %-24s grid=(%llu,%llu,%llu) host=%.2fus err=%d\n",
            r->seq, r->kernel_name,
            (unsigned long long)r->grid[0], (unsigned long long)r->grid[1],
            (unsigned long long)r->grid[2], r->host_us, r->status);
}

ace_kernel_profile_set(on_kernel, ACE_PROFILE_HOST, NULL);
/* ... any combination of ace_kernel_invoke / ace_kernel_launch(_async) / gateway launches ... */
ace_kernel_profile_set(NULL, 0, NULL);
```

- Off by default; when disabled the launch hot path only checks the callback pointer once (`Profile_Test` verifies no dispatch after disabling).
- Covers ACE JIT kernels and gateway-fallback native kernels (`kernel_name = "native:0x..."`).
- Consistent across backends: all five report `host_us` synchronously when launch returns, with no conditional branching.
- The callback is invoked outside the core lock; it may safely call ACE APIs internally.

### 4.3 Relationship to Existing Capabilities

| Capability | Use Case |
|------------|----------|
| `ace_kernel_profile_set` | Non-invasively collect launch parameters and host-side launch overhead per kernel for hot-spot analysis and auto-tuning |
| `ace_gateway_stats` | Cumulative launch counts (ACE vs native fallback) |
| `bench_backends` | Offline cross-backend phase-by-phase comparison and regression gating |

---

## 5. Verification and Regression

- `Profile_Test`: passing on CPU / CUDA / OpenCL / Vulkan (immediate host-side records, async launch record count and monotonically increasing sequence, zero callbacks when disabled).
- Issues found and fixed during regression are described in §2.2 (`cl_mem` handle caching), §2.3 (3D NDRange), and §2.6 (CPU block-level reduction semantics).
- Linux re-baseline (M3, 2026-12-30): full `ctest` 22/22 passing on CPU / CUDA / OpenCL / HIP / Vulkan (8 devices), including `Arch_Guards_Test` (8/8), `Perf_Primitives_Test` (24/24), `Cpu_Isa_Test` and `Cpu_Isa_Force_Base_Test` (3/3 each). `bench_launch_floor` results in §3.1.
- Windows re-baseline (M2, 2026-12-30): full `ctest` **25/25** passing on CPU / CUDA / OpenCL / Vulkan ×2 (5 devices), adding `Launch_Geometry_Test`, `Async_Copy_Test`, `Pipeline_Test` and `Buffer_Pool_Test`; results in §3.2 and §3.3. HIP/ROCm and Metal are not testable on that machine.
- Current host re-validation (M1, 2026-12-29, commits `0a2db50`, `b2d1670`, `81f2dac`): CUDA 12 graph-instantiate compatibility restored; full `ctest` **25/25** on 5 devices (CPU / CUDA GTX 1050 Ti / OpenCL UHD 630 / Vulkan ×2), wall time 121.9 s; CPU improvements in §3.5. Device list and capabilities: [`DEVICES.md`](DEVICES.md).
- CPU range-execution callback (M1, 2026-12-29, §3.6): full `ctest` **25/25** on the same 5 devices, wall time 126.0 s; `bench_backends CPU` vec_add 6.77 GB/s, gemm_fp32 0.48 GFLOPS; `bench_launch_geometry CPU` auto 0.435 ms/launch vs fixed-256 14.3 ms/launch (33×).
- Vulkan device-local memory (M1, 2026-12-29, §3.9): full `ctest` **25/25** on 5 devices, wall time ~129 s; `bench_backends VULKAN` GTX 1050 Ti vec_add 80.82 GB/s, gemm_fp32 870.7 GFLOPS, d2d 41.0 GB/s; UHD 630 unchanged.
- CUDA JIT resource reporting + reproducible A/B harness (M1, 2026-12-29, §3.10–§3.11): full `ctest` **26/26** on 5 devices, wall time 133.20 s; `AB_Harness_Test` 3.86 s (4 restarted arms, all output-equality gates PASS).
- Inline CPU dot4 / packed dot4 (M1, 2026-12-29, §3.12): full `ctest` **26/26** on 5 devices, wall time 130.09 s; `Cpu_Isa_Test`, `Cpu_Isa_Force_Base_Test`, `Portability_Test`, `Qwen4_Kernel_Test` and `AB_Harness_Test` all PASS; 2M packed calls 76.171→19.125 ms (3.98×, bit-identical).
- Runtime FMA3 dispatch (M1, 2026-12-29, §3.13): full `ctest` **26/26**, wall time 140.57 s; `vfmadd213ss` verified in generated binary, `AB_Harness_Test` and `Cpu_Isa_Test` parity PASS.
