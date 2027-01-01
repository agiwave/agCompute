# AgCompute Performance Guide

**Single performance document for AgCompute (ACE)** — baseline measurements, implemented
framework-internal mechanisms, per-device large-gain headroom, the per-technique traceability
tracker, industry research, and the reference analysis of the `D:/bing/strata` project.

This file replaces the former four-document split (`PERFORMANCE.md` baselines,
`PERFORMANCE_RESEARCH.md` Volume I, `PERFORMANCE_MECHANISMS_RESEARCH.md` Volume II,
`PERFORMANCE_OPPORTUNITIES.md` Volume III). Everything about performance now lives here, so a
deep optimization pass needs only one document. Device inventory and capabilities stay in
[`DEVICES.md`](DEVICES.md), per-backend feature status in
[`BACKEND_STATUS.md`](BACKEND_STATUS.md), and the kernel-layer case study in
[`QWEN4_BACKEND_ANALYSIS.md`](QWEN4_BACKEND_ANALYSIS.md).

## Document map

| Part | Sections | What it answers |
|---|---|---|
| Baseline | §1–§2 | What was measured, on which machines, and what has already been optimized (with before→after numbers) |
| Headroom | §3–§4 | Where the large gains still are, per device, and the framework-internal mechanisms to capture them |
| Tracker | §5–§6 | Status of every researched technique (`OPT-*`), gaps `G1`–`G15`, priority queue, update protocol and change log |
| Research | §7 | Industry performance model, 2024–2026 survey, hardware and back-end guides, the `Strata-gfx906` case study |
| Reference project | §8 | Deep analysis of `D:/bing/strata`: per-device optimization experience, what is transferable, concrete proposals mapped to `OPT-*` |
| Close | §9–§10 | Risks/open questions and all references |

Reading rules:

- Every optimization in this document is **framework-internal**: callers and `ACE_KERNEL` sources
  stay device-agnostic; no vendor/backend branching is added to user code. Device differences are
  identified and exploited inside the framework.
- `OPT-*` IDs are stable and never renumbered. §5.3 is the **single source of truth** for
  implementation status; §3–§4 and §8 describe *what to do next*, §5–§6 describe *where we are*.
- Evidence discipline: every quantitative claim states its source and measurement conditions.
  Industry and Strata numbers are order-of-magnitude references, not agCompute measurements; local
  agCompute numbers come from the benchmarks named in §1. HIP/ROCm, CUDA `sm_80+`, Vulkan
  cooperative matrix, SYCL and Metal claims are not locally verifiable on the current host and are
  marked as such.

---

## 1. Measurement Environment and Method

Device inventory, capabilities and per-host verification results are maintained in
[`DEVICES.md`](DEVICES.md) (single source). This document refers to those environments by ID:

| ID | Environment | Used for |
|---|---|---|
| M1 | Current Windows host: Core i5-8300H (4C/8T), CPU + CUDA GTX 1050 Ti (sm_61, NVRTC 12.9) + OpenCL Intel UHD 630 + Vulkan ×2 | §2 baseline, §2.8 latest results |
| M2 | Windows host: Core i7-6700HQ (4C/8T) + CUDA GTX 960M (NVRTC 11.8) + OpenCL NVIDIA ICD + Vulkan GTX 960M / Intel HD 530 | §2.1–§2.3 internal-mechanism A/B, §2.8.14 CPU ISA tiers |
| M3 | Linux host: Ultra 7 265K + RTX A3000 (CUDA 13.1) + OpenCL + HIP gfx906 + Vulkan ×4 | §2.8.1 launch-floor baseline |

Unified benchmark: `./bin/bench_backends [CPU|CUDA|OPENCL]`
(`tests/bench_backends.c`, using the monotonic clock in `tests/lib/ace_bench.h`;
after warm-up each phase loops for ≥150–200 ms and takes the mean; the device is specified
explicitly to avoid interference between concurrent runtimes).

Covered phases: synchronous launch, amortized async submission, event round-trip, H2D/D2H/D2D/memset
bandwidth, vector memory-access bandwidth, pure FMA compute peak, tiled FP32 GEMM, cold JIT
compilation, gateway hot-kernel dispatch, cross-device copy bandwidth.

---

## 2. Baseline Measurements and Implemented Optimizations

### 2.1 Compilation and Kernel Cache

- **Current state**: all five backends use `ace_kernel_cache_key(def)` (kernel id + dtype/dtype2 +
  device library version + `ace_compile_config_t`) as the hash bucket key, with linear search
  inside buckets.
- **Optimizations**:
  - Each backend's cache key already includes per-kernel compile config
    (fast_math/unroll/tile_size/max_regs/opt_level); different specializations never share cache
    entries.
  - Vulkan originally printed GLSL unconditionally on every compilation; now it uses the same
    `ACE_DEBUG_KERNEL=1` switch as CUDA/OpenCL, eliminating large stdout overhead on the production
    path.
  - OpenCL generated code injects `-DACE_DEVICE_*` capability macros and `-cl-fast-relaxed-math`
    (when fast_math is enabled) at compile time; CUDA/HIP inject `--use_fast_math` /
    `-DACE_UNROLL`, etc.
- **Remaining headroom**: linear bucket search and device-library string assembly on first compile;
  negligible compared to tens to hundreds of milliseconds of JIT compilation. The cache is
  in-process only — see OPT-C11 (§5.3) for the persistent cross-process cache.

### 2.2 Argument Marshalling and `clSetKernelArg`

- **Optimization**: OpenCL added an argument-value cache (`ocl_kernel_t.arg_values` + device-level
  `arg_mutex`), skipping `clSetKernelArg` when scalar arguments are unchanged.
- **Important constraint (found and fixed via regression tests)**: **`cl_mem` handles must not be
  cached by value** — after a buffer is freed, the runtime may reuse the same handle address, and a
  cache hit would leave the kernel bound to a freed object, causing lost writes. Therefore pointer
  arguments still call `clSetKernelArg` every time; only scalar arguments are cached.
- **Dimensionality**: tried changing `clEnqueueNDRangeKernel` from 3D to adaptive dimensions, but
  it triggered hangs on the local Intel OpenCL CPU runtime (`GID/LID/BID` macros expand in 3D), so
  it was reverted to a consistent 3D NDRange. Semantic consistency comes first.

### 2.3 Kernel Launch and Synchronization (Largest Cross-Backend Difference)

- **CUDA/HIP**: synchronous launch originally called `cuCtxSynchronize()` /
  `hipDeviceSynchronize()` (waiting for all streams in the context/device); changed to stream-level
  synchronization `cuStreamSynchronize(CU_STREAM_LEGACY)` / `hipStreamSynchronize(0)`, matching the
  default stream of this launch and no longer waiting unnecessarily for other async streams.
- **OpenCL**: removed `CL_QUEUE_PROFILING_ENABLE` from the default command queue; event recording
  uniformly uses lightweight `clEnqueueMarkerWithWaitList` instead of enqueuing a 4B profiling
  copy. Launch/argument-setting failures print specific OpenCL error codes when `ACE_DEBUG=1`,
  aiding diagnosis.
- **Measured results**: CUDA synchronous launch 19.10 → 14.84 µs (-22%), async submission
  16.88 → 12.46 µs (-26%); OpenCL synchronous launch 112.20 → 89.38 µs (-20%). OpenCL synchronous
  launch is still much higher than async submission (89 µs vs 8.3 µs) because the Intel CPU
  runtime's `clFinish` incurs about 90–110 µs of queue-thread wake-up overhead per command.
  **Recommendation: batch async submissions + a single `ace_stream_sync`; avoid per-launch
  synchronous submission.**

### 2.4 Events and Streams

- CUDA/HIP use native events; OpenCL uses `cl_event` + marker; CPU events use a monotonic clock;
  Vulkan events are described in `docs/BACKEND_STATUS.md`.
- Events express completion points only and carry no device-side timestamp, uniformly across the
  five backends; the profiling callback does not insert synchronization into the launch path.

### 2.5 Cross-Device Copy and Staging Buffer

- `ace_buffer_copy` cross-device, `ace_copy_range_staged` (with offsets), and `ace_buffer_copy_2d`
  non-P2P fallback previously called `malloc`/`free` host staging every time.
- **Optimization**: introduced a thread-local reusable staging buffer `ace_host_staging()` (up to
  64 MB resident per thread; oversized copies allocate once; `ace_cleanup` releases the main
  thread's staging buffer), eliminating per-call allocation and page-fault overhead.
- **Measured**: CPU→CUDA 16 MB cross-device copy 1.69 → 4.17 GB/s (+147%).

### 2.6 Gateway Dispatch and CPU Scheduling

- The gateway debug switch `ACE_GATEWAY_DEBUG` changed from `getenv` per call to a static cache;
  CPU backend `BARRIER(`/`ACE_SHARED(` detection results are cached per kernel id; QPC frequency
  is cached.
- Tried shrinking the CPU blocked-mode OpenMP team to the core count for software SIMT batching,
  but block-level reductions such as `k_reduce_sum` / `k_prefix_scan` require all BSIZE logical
  threads to participate in the barrier simultaneously; batching breaks results (reverted). This is
  a semantic constraint that must be solved before further CPU backend speedups: **block-level
  barrier semantics > CPU scheduling overhead optimization**.

### 2.7 Measured Performance Comparison (Before → After Optimization)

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

> * CPU FMA and GEMM numbers are within normal measurement variation; the low CPU GEMM throughput
> comes from OpenMP barrier overhead of 256-thread blocks on 8 cores, currently left unoptimized
> due to block-level reduction semantics constraints. GPU compute numbers are affected by the
> kernel's own tiling/vectorization (see below), not backend call overhead. Later CPU improvements
> (§2.8.5–§2.8.6, §2.8.8, §2.8.12–§2.8.13) bring `vec_add` to 6.8–8.7 GB/s and `fma_peak_est`
> to 5.32 GFLOPS; OPT-B17 (§2.8.14) then removes per-element state writes and generates an
> AVX2+FMA tier, bringing M2 `vec_add` to 17.8–18.9 GB/s and `fma_peak_est` to 324–366 GFLOPS.
> The remaining CPU gap (GEMM, AVX-512/VNNI/AMX, topology) is analysed in §3.3.

#### Cross-Backend Observations (After Optimization)

- **Compute**: CUDA GEMM ≈ 1148 GFLOP/s, OpenCL (UHD 630) ≈ 38.6 GFLOP/s, CPU ≈ 0.10 GFLOP/s.
  OpenCL's tiled GEMM is not specialized for Intel SIMD8/16 with `float4`/vectorized loads, which
  is future operator-level optimization headroom (not the backend call path).
- **Bandwidth**: CUDA device-local copy 383 GB/s, H2D/D2H about 7 GB/s (affected by PCIe link and
  synchronous driver calls); integrated-GPU OpenCL vec_add ≈ 21.5 GB/s (shared DDR4).
- **Launch latency**: CPU 0.10 µs ≪ CUDA 12–15 µs ≪ OpenCL async 8.3 µs / sync 89 µs. Host
  engines should prefer `ace_kernel_launch_async` + stream synchronization for batch submission.

#### Vulkan / HIP Alignment Notes

No Vulkan SDK or ROCm on the M1 machine, so no measurements; code-level alignment completed:
- HIP synchronous launch, like CUDA, changed to default-stream `hipStreamSynchronize`.
- Vulkan GLSL debug printing is gated by `ACE_DEBUG_KERNEL`.
- All five backends' `kernel_launch_async` / event `query` / staging buffer reuse go through
  unified core-layer entry points; the profiling callback behaves identically on all five backends.

### 2.8 Detailed Optimization Records

Each record lists what changed, the measured effect and the verification scope. All are
framework-internal: callers and `ACE_KERNEL` sources are unchanged.

#### 2.8.1 Linux Re-baseline and Launch Floor (OPT-O06, `bench_launch_floor`)

New environment (2026-12-30): Linux, Intel Core Ultra 7 265K (20 threads, AVX2), NVIDIA RTX A3000
Laptop GPU (CUDA 13.1 / OpenCL / Vulkan), AMD gfx906 (HIP/ROCm 9.0), plus Vulkan on Intel ARL iGPU
and llvmpipe. `tests/bench_launch_floor.c` measures the launch floor three ways on all 8 local
devices: N×`ace_kernel_launch` (sync), batch-32 `ace_kernel_launch_async` + single
`ace_stream_sync`, and graph capture/instantiate/replay of 32 noop kernels. Measured µs/call:

| Path | CPU | CUDA | OpenCL | HIP | Vulkan (ARL / VEGA20 / A3000 / llvmpipe) |
|---|---:|---:|---:|---:|---:|
| launch_sync | 0.03 | 5.75 | 6.04 | 8.79 | 170 / 26 / 34 / 22 |
| launch_async (batch 32) | 0.03 | **1.61** | **1.69** | 2.27 | 164 / 26 / 36 / 22 |
| graph_replay (32 nodes) | N/A | 25.6 | N/A | 45.1 | N/A (no graph API) |

Observations:
- **Batched async submission meets the ≤2 µs/call acceptance on CUDA (1.61) and OpenCL (1.69)**;
  HIP is close (2.27). The decode path should use `ace_kernel_launch_async` + a single
  `ace_stream_sync` instead of per-launch synchronous submission.
- **Small-graph replay is slower than batched submission** (25.6 / 45.1 µs/call): graph
  instantiate/upload cost is not amortized over only 32 noop nodes. Graph payoff requires
  decode-window-scale capture (hundreds of nodes) — tracked as future work under OPT-O06/OPT-P02
  and OPT-O13.
- Vulkan launch floor is driver-dominated (22–170 µs/call across four devices in the Linux
  baseline) and its async path showed no batching benefit before OPT-O11; Vulkan graph capture is
  not implemented (returns `ACE_ERROR_NOT_SUPPORTED`).
- **Windows local re-measurement after OPT-O11** (§2.8.3): internal Vulkan descriptor caching +
  stream batching cut `launch_async` from ~201–204 µs/call to **5.02** (GTX 960M) and
  **13.23 µs/call** (Intel HD 530), now the lowest GPU async floor on this machine; CUDA 33.77,
  OpenCL 9.47, CPU 0.60 µs/call.
- CPU launch floor is 0.03 µs/call on both paths (static template execution, no JIT).

#### 2.8.2 Internal Launch Geometry and Portable Async Copy (OPT-O10 / OPT-B16 / OPT-M08)

Both mechanisms are **fully internal**: `ace_kernel_invoke` and user `ACE_KERNEL` sources contain
no device/vendor/ISA branching; explicit `ace_launch_config_t` passed to `ace_kernel_launch`
always takes precedence.

**Internal launch geometry (OPT-O10 / partial OPT-B16, commits `8776862`, `12cd194`)** —
`ace_device_auto_launch_1d()` in `src/core/engine_device.c` caches `ace_kernel_needs_block()`
(detects `BARRIER(` / `ACE_SHARED(`) per kernel template. Hardware-subgroup GPUs keep `block=256`;
software-SIMT devices with block-level kernels converge to a power-of-two `[4,64]` team at ~half
hardware concurrency, avoiding the 256-thread block barrier storm on 8-core CPUs. Latest
`bench_launch_geometry` A/B (auto vs explicit `block=256`):

With the lightweight CPU block barrier (OPT-B18, §2.8.4), the latest `bench_launch_geometry` A/B is:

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
`src[src_off..src_off+count)` → `dst[dst_off..dst_off+count)`; `WAIT` guarantees work-group
visibility. Internal mapping: CUDA sm_80+ `cp.async.cg/ca.shared.global` + `commit_group`/
`wait_group 0`; CUDA sm_50~75 / HIP / CPU / Vulkan documented work-group-distributed scalar copy +
barrier; OpenCL `async_work_group_copy` + `wait_group_events`. `test_async_copy` covers
FLOAT32/FLOAT16/BFLOAT16 × {64,65,129,193} × unaligned source offsets, passing on CPU / CUDA /
OpenCL / Vulkan ×2 (5 devices); the CUDA sm_80+ `cp.async` path and HIP path are code-level
aligned only on this machine. `tests/test_pipeline.c` (OPT-B02) further exercises M08 in a portable
4-tile double-buffered global→shared pipeline (prefetch next tile while computing current tile),
passing on all 5 devices; instruction-level `cp.async` overlap on sm_80+ hardware remains
unmeasured locally.

#### 2.8.3 Internal Buffer Pool and Vulkan Stream Batching (OPT-M09 / OPT-O11)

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

#### 2.8.4 Lightweight CPU Block Barrier (OPT-B18)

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

#### 2.8.5 CPU 1D Fast Indexing and Adaptive Block Barrier (OPT-B16 / OPT-B18 continuation, M1)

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
  awareness to be worthwhile (see OPT-B19 in §5.3).

#### 2.8.6 CPU Range-Execution Callback (OPT-B16 continuation, M1)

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

#### 2.8.7 CUDA Auto Launch Bounds (OPT-O02 continuation, M1)

Internal to the CUDA backend; no API or kernel-source change. When the caller has not set
`ace_compile_config_t.max_threads`, `cuda_kernel_launch_async` now fills it from the actual launch
block size so NVRTC emits `__launch_bounds__(block_threads)` (the HIP backend already did this).
The compile cache key includes this derived config, so different block sizes keep distinct
variants. M1 `bench_backends CUDA` (GTX 1050 Ti, sm_61): `gemm_fp32` **1145.7 → 1204–1229 GFLOPS
(+5–7%)**, `vec_add` 95.6–96.1 GB/s and `fma_peak_est` ~2.47–2.48 TFLOPS unchanged. Full `ctest`
**25/25** passing; wall time 123.6 → 149.0 s because `Qwen4_Kernel_Test` launches the same kernels
with several distinct block sizes (32/64/128/256), each compiling one variant — a one-time cold
cost per kernel geometry, not a steady-state regression.

#### 2.8.8 Inline CPU FP16/BF16 Bit Conversion (OPT-T10 continuation, M1)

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
FP16/BF16 arithmetic and explicit SIMD loop vectorization remain future work (OPT-T10/B17).

#### 2.8.9 Vulkan Device-Local Memory with Transparent Staging (OPT-M13, M1)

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

#### 2.8.10 Optional JIT Resource Reporting (OPT-C10, CUDA)

`ACE_JIT_REPORT=1` enables a compile-time resource report in the CUDA backend (env-gated, off by
default, no public API or caller change): each newly compiled NVRTC kernel is queried with
`cuFuncGetAttribute` for per-thread registers, local memory (including spills), and static shared
memory, e.g. `[CUDA] JIT 'bb_gemm_tile' regs=64 local_bytes=0 shared_bytes=8192`. CI can run
`ACE_JIT_REPORT=1 ./bin/bench_backends CUDA` to gate register/spill regressions. HIP/OpenCL/Vulkan
do not expose equivalent register/spill counters, so this hook is CUDA-only (no silent divergence
in public semantics). Full `ctest` **25/25** passing.

#### 2.8.11 Reproducible A/B Harness (OPT-A06)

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

**Negative result logged (and resolved in §2.8.12)**: on M1 (i5-8300H, 65536 consecutive
single-value `ace_cpu_dot4_i8` calls), the AVX2 single-call dispatch was ~1.39× slower than the
portable scalar path (0.8002 vs 0.5766 ms) while remaining bit-identical: its four-lane SIMD
expansion does not amortize over one scalar call. The A/B harness also showed that the real kernel
hot path (`k_dot4_i8` / `k_vdot4_i8`) paid 4 cross-DLL calls per packed dot product. §2.8.12 fixes
both. The `buffer_pool` 1.039× result is within run-to-run noise; it is reported as inconclusive,
not as a proven gain.

#### 2.8.12 Inline CPU Dot4 / Packed Dot4 Primitives (OPT-T10 continuation)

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

#### 2.8.13 Runtime FMA3 Dispatch for CPU `k_fma` (OPT-T10 continuation)

With default x86-64 compiler flags, `std::fma` lowers to a libm `fmaf` call (verified in generated
assembly), so every `k_fma` in a CPU kernel paid a CRT call. `include/ace.h:ace_detail_fma` now
queries the existing runtime ISA capability bit `ACE_CPU_ISA_FMA` once per translation unit
(benign static cache, no magic-static guard / no libc++ dependency) and calls a
`__attribute__((target("fma")))` inline helper that emits `vfmadd213ss` on FMA3 hardware; other
architectures and `ACE_FORCE_CPU_ISA=base` fall back to a double-intermediate single-rounding
expression `(float)((double)a * (double)b + (double)c)` (corrected in §2.8.14: MinGW/UCRT's
`std::fma` / `fmaf` is not correctly rounded on this host, ~23% bit mismatch vs hardware FMA).
Both paths are IEEE-754 single-rounding and bit-exact on finite/subnormal/Inf inputs (NaN payload
canonicalization differs between hardware and libm, so NaN inputs are excluded from the parity
check). No API change.

Microbenchmark (10,000,000 dependent FMAs, clang 17 `-O3`, M1): `std::fma` 31.429 ms → FMA3
dispatch 20.617 ms (**1.52×**), bit-identical. `AB_Harness_Test` gates bit-exactness of `k_fma`
across `ACE_FORCE_CPU_ISA=base` vs `all` child processes, plus 100,000 random + edge samples in
`Harness_Unit`.

#### 2.8.14 CPU Kernel ISA Multiversioning and Auto-Vectorization (OPT-B17, M2 + M1 clang)

**Root cause (confirmed by disassembly)**: `_ACE_CPU_RANGE_BODY` in `include/ace.h` wrote 12
`thread_local` coordinate mirrors (`ace::cpu::GID/GID_X/LID/LID_X/BID/BID_X` and the kernel
class's `inline static thread_local` twins) **for every element** before calling the inline
member function, and read `obj->GID` back to test `if (i < n)`. These side effects prevented
auto-vectorization; the inner loop was pure scalar `movss/addss` plus 12 stores per element.

**Framework-internal change (callers and `ACE_KERNEL` sources unchanged)**:
- Kernel-class thread coordinates are now **instance members** of a per-thread stack object
  constructed once at thread/range entry (`_ACE_CPU_THREAD_BODY`, `_ACE_CPU_RANGE_BODY`).
  The 1D contiguous-range loop updates only the six changing coordinates (`GID/GID_X/LID/LID_X/
  BID/BID_X`) and calls `ace::cpu_call_member_loaded`; the compiler reduces `i = GID` to an
  induction variable and auto-vectorizes the loop (base SSE2 `addps`, AVX2 `vaddps ymm`).
  `ace::cpu::*` thread_local mirrors stay in sync per element only on the element-per-thread
  entry path (blocked kernels / 3D-2D paths); `ACE_DEVICE_LIB` helpers needing coordinates
  take them as explicit parameters (portable across backends).
- GCC and Clang x86-64 generate **two compiled variants** per `ACE_KERNEL` /
  `ACE_KERNEL_MIXED` / float/dtype2 specialization: baseline and an AVX2+FMA specialization.
  GCC uses `#pragma GCC push_options` + `GCC target("avx2,fma")` + `GCC optimize("fp-contract=off")`;
  Clang uses `#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)`
  + `#pragma clang fp contract(off)` (restored to `on` after the region, matching Clang's C++
  default). `ace::cpu::use_avx2_tier()` caches `ace_cpu_isa_caps() & (AVX2|FMA) == both` once and
  selects the variant at dispatch; `ACE_FORCE_CPU_ISA=base` forces the baseline variant for A/B.
  Other compilers (MSVC) / architectures generate only the baseline variant (same semantics).
- `fp-contract=off` is required: MinGW GCC otherwise contracts ordinary `a*b+c` in AVX2 code
  into `vfmadd`, diverging numerically from the baseline; explicit `k_fma` still emits hardware
  `vfmadd` via the FMA-targeted `ace_detail_fma_hw` / `std::fma` in the AVX2 members.
- `ace_detail_fma` fallback (no FMA hardware / `ACE_FORCE_CPU_ISA=base`) now uses the
  double-intermediate single-rounding expression instead of `std::fma`: on M2 MinGW/UCRT,
  `fmaf` mismatches hardware FMA on 46,567/200,000 random inputs, breaking the ISA tier
  bit-equivalence contract; `(float)((double)a*(double)b+(double)c)` matches hardware FMA
  on all 200,000 samples and on the 100,000 random + edge samples in `Harness_Unit`.
  `test_ab_harness.c` uses the same double-intermediate oracle.

**Measured effect — Clang 17 llvm-mingw (M1, Core i5-8300H 4C/8T, Windows, Ninja, Release)**:
before this change the Clang build defined no AVX2 tier at all (`ACE_CPU_HAVE_AVX2_TIER` was
GCC-only), so every kernel ran the baseline `ace_detail_fma` runtime-branch path; after enabling
the Clang target/attribute region:

| Metric (M1, `bench_backends CPU`) | Before (Clang, baseline only) | After (Clang, AVX2+FMA) |
|---|---:|---:|
| `fma_peak_est` | 5.22 GFLOPS | **53.02 GFLOPS** (~10.2×) |
| `vec_add` (4M) | 17.83 GB/s | 17.06–17.83 GB/s (already SSE2-vectorized; memory-bound) |
| `gemm_fp32` | 0.47 GFLOPS | 0.43–0.47 GFLOPS (unchanged; block-barrier/team dominated) |

`CPU_ISA_Tiers_Test` on M1 (recorded run; medians are noisy on this shared host): `base`
12.32 ms / `avx2` 6.01 ms / `default` 6.01 ms, all digests identical (`GATE PASS`, informational
base/avx2 speedup 2.05×); `AB_Harness_Test` `cpu_isa` pair
1.27× bit-identical; full `ctest` **27/27 passing** (5 devices). Disassembly: AVX2 range kernel
emits `vfmadd213ss` for the scalar 8-chain `bb_fma` loop (Clang does not vectorize the outer
element loop around the 256-iteration inner loop; GCC does, which is why M2 reached ~324–366
GFLOPS — remaining gap is compiler loop-vectorization capability, not tier selection).

**Measured effect — GCC (M2 `bench_backends CPU`, before → after)**:

| Metric | Before (rebuilt baseline) | After, default (AVX2+FMA) | After, `ACE_FORCE_CPU_ISA=base` |
|---|---:|---:|---:|
| `vec_add` (4M) | 2.13–9.38 GB/s | **17.77–18.86 GB/s** (~2× vs 9.38) | 16.34–19.20 GB/s |
| `fma_peak_est` | 1.74–1.78 GFLOPS | **323.70–365.78 GFLOPS** (~180–200×) | 7.38 GFLOPS (double fallback) |
| `gemm_fp32` | 0.15–0.18 GFLOPS | 0.14–0.20 GFLOPS (unchanged; tile loop not 1D range) | 0.16 GFLOPS |
| `launch_sync` / `launch_async` | 0.51 / 0.50 µs | 0.14 / 0.13 µs | 0.13 / 0.12 µs |

Disassembly evidence: `_ace_cpu_range_bb_vec_add<float>` uses 4-wide `addps`;
`_ace_cpu_range_avx2_bb_vec_add<float>` uses `vmovups ymm` / `vaddps ymm`;
`_ace_cpu_range_avx2_bb_fma<float>` uses 9× `vfmadd132ps ymm`; no `__emutls_get_address`
call remains in the inner loop.

**Verification**: new `CPU_ISA_Tiers_Test` (`tests/test_cpu_isa_tiers.c`, registered in
`tests/CMakeLists.txt`) uses the OPT-A06 restart-per-arm + median-of-3 + FNV-1a bit-exact
gate over `base` / `avx2` / `default` arms, covering 1D elementwise add, `k_fma` chain,
`ACE_KERNEL_MIXED` (`dtype2`), `ACE_SHARED`+`BARRIER` block reduction, `ACE_DEVICE_LIB`
helper, and a `float64` instantiation. On M2: `base/avx2/default` digests identical
(`GATE PASS`), base/avx2 speedup 1.109× (informational). `AB_Harness_Test` now passes
both `Harness_Unit` (100k+edge FMA parity) and its `cpu_isa` A/B pair (2.002×, bit-identical).
Full local suite: 20/22 `test_*.exe` PASS; the 2 failures are pre-existing environment limits
on M2 (`test_portability` OpenCL NVIDIA ICD rejects `port_shared_adaptive` with
`0xc010 > 0xc000` bytes shared memory; `test_runtime` CUDA `alloc_async`).

**Known limitation discovered**: on MinGW/libgomp, a block kernel with an oversubscribed
64-thread team (8 logical CPUs) intermittently hangs at process exit after all work and
cleanup complete; `CPU_ISA_Tiers_Test` therefore uses an 8-thread block team to stay reliable.
AVX-512/VNNI/AMX tiers and explicit vector-width mapping remain separate work (OPT-C12/T13);
MSVC multiversioning is also not yet emitted.

#### 2.8.15 Negative Result: CUDA Pinned Staging for Blocking Host Transfers (OPT-M14 probe, M1)

Probed on M1 (Windows/WDDM, GTX 1050 Ti, CUDA 12.9): raw pinned `cuMemHostAlloc` +
`cuMemcpyHtoDAsync/DtoHAsync` reaches **12.19 / 11.26 GB/s** for 64 MiB, while the current
pageable `cuMemcpyHtoD/DtoH` path measures **7.54 / 7.26 GB/s**. An internal 4 MiB double-buffered
pinned staging pipeline (CPU `memcpy` into pinned + `cuMemcpy*Async` + per-buffer events, fallback
to the direct path) was implemented and measured end-to-end: **H2D 7.50 GB/s, D2H 7.16 GB/s —
no gain** (a chunk-size sweep 1–32 MiB peaked at ~8.5 GB/s). Root cause: the caller's source
buffer is pageable, so it must be copied into pinned memory first; CPU copy into pinned memory is
much slower than regular `memcpy` (~10–18 vs ~25 GB/s), and WDDM event/chunk overhead prevents
overlap from reaching the 12 GB/s DMA line. The experimental change was reverted; OPT-M14 stays
`NOT IMPLEMENTED` for a future approach that avoids the extra host copy (e.g. mapped zero-copy
for small/streamed transfers or pinned allocations exposed to callers).

### 2.9 Real-Time Kernel Launch Overhead Callback (Deep Tuning)

#### 2.9.1 Why the Callback Reports Only Host-Side Time

Kernels execute asynchronously on the GPU. If the callback had to report device-side time at
launch, the only implementation would be inserting an event and `sync` after every launch,
degrading async pipelines to per-launch synchronization (≈ 90–115 µs per call on OpenCL, ≈ 13 µs
on CUDA), directly destroying the performance benefits of `ace_kernel_launch_async`, async
cross-device copy, and graph capture.

Therefore the callback **reports only host-side time**: `host_us` measures API submission cost at
launch (including argument marshalling, cache lookup, first-time JIT compilation, etc.), fired
immediately when launch returns, and never synchronizes the stream for timing.

**No device-side execution time is provided**: ACE events express completion points only and carry
no device timestamps, uniformly across the five backends. The reason is that providing `device_ms`
on only some backends would give the same profiling code semantically different fields on different
backends, violating cross-backend semantic consistency; better to omit it uniformly than provide a
field valid on only some backends. To measure device-side time, wrap `ace_stream_sync` with an
external monotonic clock, or manually instrument a stream's completion with
`ace_stream_wait_event` + `ace_event_sync`.

#### 2.9.2 API Usage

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

- Off by default; when disabled the launch hot path only checks the callback pointer once
  (`Profile_Test` verifies no dispatch after disabling).
- Covers ACE JIT kernels and gateway-fallback native kernels (`kernel_name = "native:0x..."`).
- Consistent across backends: all five report `host_us` synchronously when launch returns, with no
  conditional branching.
- The callback is invoked outside the core lock; it may safely call ACE APIs internally.

#### 2.9.3 Relationship to Existing Capabilities

| Capability | Use Case |
|------------|----------|
| `ace_kernel_profile_set` | Non-invasively collect launch parameters and host-side launch overhead per kernel for hot-spot analysis and auto-tuning |
| `ace_gateway_stats` | Cumulative launch counts (ACE vs native fallback) |
| `bench_backends` | Offline cross-backend phase-by-phase comparison and regression gating |

### 2.10 Verification and Regression

- `Profile_Test`: passing on CPU / CUDA / OpenCL / Vulkan (immediate host-side records, async launch
  record count and monotonically increasing sequence, zero callbacks when disabled).
- Issues found and fixed during regression are described in §2.2 (`cl_mem` handle caching), §2.3
  (3D NDRange), and §2.6 (CPU block-level reduction semantics).
- Linux re-baseline (M3, 2026-12-30): full `ctest` 22/22 passing on CPU / CUDA / OpenCL / HIP /
  Vulkan (8 devices), including `Arch_Guards_Test` (8/8), `Perf_Primitives_Test` (24/24),
  `Cpu_Isa_Test` and `Cpu_Isa_Force_Base_Test` (3/3 each). `bench_launch_floor` results in §2.8.1.
- Windows re-baseline (M2, 2026-12-30): full `ctest` **25/25** passing on CPU / CUDA / OpenCL /
  Vulkan ×2 (5 devices), adding `Launch_Geometry_Test`, `Async_Copy_Test`, `Pipeline_Test` and
  `Buffer_Pool_Test`; results in §2.8.2 and §2.8.3. HIP/ROCm and Metal are not testable on that
  machine.
- Current host re-validation (M1, 2026-12-29, commits `0a2db50`, `b2d1670`, `81f2dac`): CUDA 12
  graph-instantiate compatibility restored; full `ctest` **25/25** on 5 devices (CPU / CUDA GTX
  1050 Ti / OpenCL UHD 630 / Vulkan ×2), wall time 121.9 s; CPU improvements in §2.8.5. Device list
  and capabilities: [`DEVICES.md`](DEVICES.md).
- CPU range-execution callback (M1, 2026-12-29, §2.8.6): full `ctest` **25/25** on the same 5
  devices, wall time 126.0 s; `bench_backends CPU` vec_add 6.77 GB/s, gemm_fp32 0.48 GFLOPS;
  `bench_launch_geometry CPU` auto 0.435 ms/launch vs fixed-256 14.3 ms/launch (33×).
- Vulkan device-local memory (M1, 2026-12-29, §2.8.9): full `ctest` **25/25** on 5 devices, wall
  time ~129 s; `bench_backends VULKAN` GTX 1050 Ti vec_add 80.82 GB/s, gemm_fp32 870.7 GFLOPS,
  d2d 41.0 GB/s; UHD 630 unchanged.
- CUDA JIT resource reporting + reproducible A/B harness (M1, 2026-12-29, §2.8.10–§2.8.11): full
  `ctest` **26/26** on 5 devices, wall time 133.20 s; `AB_Harness_Test` 3.86 s (4 restarted arms,
  all output-equality gates PASS).
- Inline CPU dot4 / packed dot4 (M1, 2026-12-29, §2.8.12): full `ctest` **26/26** on 5 devices,
  wall time 130.09 s; `Cpu_Isa_Test`, `Cpu_Isa_Force_Base_Test`, `Portability_Test`,
  `Qwen4_Kernel_Test` and `AB_Harness_Test` all PASS; 2M packed calls 76.171→19.125 ms (3.98×,
  bit-identical).
- Runtime FMA3 dispatch (M1, 2026-12-29, §2.8.13): full `ctest` **26/26**, wall time 140.57 s;
  `vfmadd213ss` verified in generated binary, `AB_Harness_Test` and `Cpu_Isa_Test` parity PASS.
- Clang AVX2+FMA multiversioning (M1, 2026-12-30, §2.8.14): full `ctest` **27/27** (5 devices,
  124.66 s); `bench_backends CPU` `fma_peak_est` 5.22→53.02 GFLOPS, `vec_add` 17.1–17.8 GB/s;
  `CPU_ISA_Tiers_Test` PASS bit-identical (base 12.32 ms vs avx2/default 6.01 ms); CUDA pinned
  staging probe (§2.8.15) measured no end-to-end gain and was reverted.
- Device self-calibration effective-parallelism probe + persisted cache (M3, 2027-01-01, §2.8.16):
  full `ctest` **41/41** on 8 devices, wall time 43.8–50.7 s; new `Device_Calibration_Test` (24/24),
  `Calibration_Persist_Write_Test`, `Calibration_Persist_Read_Test` and `Calibration_Disabled_Test`
  all PASS.

#### 2.8.15 Internal Launch/Compile Autotuner and Calibration Tool (OPT-O12 / OPT-A04)

Both mechanisms are **fully internal**: no public tuning API or user-visible vendor knob was added;
callers keep writing `ACE_KERNEL` and `ace_kernel_invoke` / `ace_kernel_launch(..., ACE_1D(n), ...)`.
Explicit launch geometry (`ace_launch_config_t` with a non-zero block) is never modified, and an
explicit template compile configuration (`ace_kernel_set_config()` / `has_config`) always takes
precedence over any tuned choice. Explicit-block and multi-dimensional launches can still opt into
*compile-configuration* selection by parameterizing the kernel with `ACE_TILE` / `ACE_UNROLL`.

**OPT-O12 online autotuner** (`src/core/engine_autotune.c` / `.h`, hooked into the two automatic-geometry
branches of `src/core/engine_kernel.c`):

- **Default-on and hotspot-triggered**: online tuning is enabled by default (`ACE_AUTOTUNE=0`
  disables it and leaves one cached flag check per auto launch). A per-key call counter tracks
  invocations and enters search only at `ACE_AUTOTUNE_HOT` (default 32; test/bench use 4) calls.
- **Cache key**: `(kernel name+source+lib_version hash, dtype, dtype2, device guard, shape bucket)`
  where the shape bucket is `floor(log2(n))` (`ace_autotune_shape_bucket`). A non-adopting result is
  cached as a negative entry so tuning runs at most once per key for the process lifetime.
- **Device profile and candidate space (current scope)**: an internal `ace_device_profile_t`
  (`ace_device_profile_get`, `src/core/engine_device.c`) normalizes cached `ace_device_props_t`,
  `ace_arch_tier_for`, capability bits, wave width, per-block/per-CU thread limits, resident waves and
  shared-memory budget; it is never exposed in the public API or kernel source. OpenCL queries
  optional NVIDIA/AMD device-attribute extensions when present to populate the same generic props
  (compute capability/`sm_*`, GFXIP family, wave width, per-CU local memory) while unavailable
  fields stay `0`/generic (standard OpenCL has no per-CU resident-thread query). Online search sweeps
  profile-derived block candidates (baseline from `ace_device_auto_launch_1d()` / OPT-O10 first,
  wave-aligned where the device reports one) plus compile-config variants restricted to fields the
  backend declares it consumes via `ace_backend_ops_t.compile_knobs` (CUDA: tile/unroll/fast-math/
  max_threads/max_regs/min_blocks/carveout; HIP: tile/unroll/fast-math/max_threads/opt_level/
  carveout; OpenCL and Vulkan: tile/unroll/fast-math). Candidate values are derived from the profile
  (wave-aligned tile factor, arch-tier unroll depth, resident-wave register budget, safe
  thread-limit launch bounds, occupancy target 2 and `min(threads_per_cu / block, 8)` minimum
  resident blocks); every non-default variant still passes the same bit-exact + ≥3% gain +
  confirmation gates. `ACE_TILE`/`ACE_UNROLL` variants are generated only when the kernel source
  actually references the corresponding macro (otherwise the macro cannot affect codegen and the
  compile/measurement would be pure overhead). Block candidates are additionally capped by the
  smallest literal element count found in `ACE_SHARED(type, name, count)` declarations (baseline
  remains first): a kernel declaring `ACE_SHARED(float, w, 512)` and indexing `w[LID]` is never
  probed at block=1024, which previously could trigger an out-of-bounds shared access and a sticky
  CUDA illegal-address error. Candidate arrays are sized 64 so the full search space fits. CPU skips
  compile variants because it executes precompiled `cpu_launch` functions and ignores
  `ace_compile_config_t`.
- **Persistent-grid candidates (OPT-O03/O12)**: when — and only when — the kernel source references
  `NBLOCKS` or `GRID_X` (the device-agnostic grid-stride pattern such as
  `for (i = GID; i < n; i += NBLOCKS * BSIZE)`), the 1D grid size becomes an additional search
  dimension for the baseline block: candidates are the saturation grid from
  `ace_device_suggest_grid()` (prop-derived occupancy raised to the OPT-A09 calibrated
  effective-parallelism bound) scaled ×1/×2/×4, strictly below the default full grid
  (`ceil(n/block)`). Ordinary `GID < n` kernels never get grid candidates because shrinking their
  grid would drop elements; grid-stride candidates must still pass the same bit-exact (full output
  comparison catches incomplete coverage) + ≥3% gain + confirmation gates. The adopted grid is
  stored in the 18th column of cached seed/persist rows (`grid`; 15/17-column legacy rows remain
  readable with defaults), returned by `ace_autotune_resolve()` and clamped to the full grid for
  smaller shapes in the same bucket. `bench_autotune` `grid_stride` workload (n=131072, M3):
  OpenCL grid 512→128 **1.15×**; CUDA grid 512→192 **1.14×** when the grid candidate wins (on a
  later run a noise-favoured block change won instead, showing the gates are timing-sensitive on
  ~10 µs kernels); Vulkan Intel ARL grid 512→16 measured **2.2×** in one run and ~1× in another;
  Vulkan llvmpipe 512→32 **1.0–3.7×** across runs; HIP/RADV/NVIDIA Vulkan mostly kept the full grid
  or gained slightly; CPU tuning of the ~20–30 µs workload was within noise. Vector-width rewrites
- **Device-derived vector-width candidates (OPT-C12)**: kernels referencing the device-agnostic
  `ACE_VEC_WIDTH` / `ACE_VEC_LOAD` / `ACE_VEC_STORE` DSL get `vector_width` ∈ {2, 4} compile
  variants (baseline 1 = scalar) on backends declaring `ACE_COMPILE_KNOB_VECTOR_WIDTH` (CUDA/HIP/
  OpenCL/Vulkan; CPU has no knob and is auto-vectorized by B17). The macro maps to native
  `float2`/`float4` (`vload2`/`vload4` on OpenCL) loads/stores when aligned and fully in bounds,
  with a scalar bounds-checked fallback elsewhere; GLSL/CPU use coalesced/scalar loops. The
  cached row is extended to 19 columns (`vector_width`, legacy 15/17/18 rows parse to 0), the
  config participates in `ace_kernel_cache_key`, and the same bit-exact + ≥3% gain + confirmation
  gates decide adoption. `bench_autotune` `vec_scale` (n=1M FP32, scalar config vs tuned path):
  CPU 1.157×, Vulkan NVIDIA 1.024×, CUDA/OpenCL/HIP 0.94–0.99× (kept scalar; no regression).
  from the §4.2 wish-list remain future extensions.
- **Stream/copy ordering in measurement sessions**: `ace_buffer_write()` performs host→device copies
  on the legacy/default stream, while tuning sessions launch kernels on a dedicated **non-blocking**
  internal stream (CUDA `CU_STREAM_NON_BLOCKING`; CUDA pageable HtoD returns before the DMA
  completes). Without a device-level sync after restoring private inputs, a trial or bit-exact
  snapshot could launch before the restore landed, or a late copy could overwrite the output after
  the kernel finished — reproduced as an intermittent CUDA bit-exact failure once grid candidates
  added slower/faster trial shapes. Both the auto-tune session (`at_restore_synced`) and the
  `ace_kernel_launch_pick` session (`at_pick_restore_synced`) now issue `ace_device_sync()` after
  restoring inputs whenever a dedicated stream is used; `Autotune_Unit_Test` repeated 12× passes
  consistently.
- **Cross-instance guard correctness**: `at_device_guard_hash()` and `ace_autotune_kernel_hash()`
  cache their hashes (called on every auto launch). The device cache is now keyed by the device
  pointer **and** a process-unique `instance_id` assigned in `ace_device_get()`, and the kernel
  template cache by template pointer **and** a registration `serial`: after `ace_device_release()`
  the allocator commonly hands the same address to the next device, which previously returned the
  old device's guard hash and could hit another device's tuned entries (observed as RADV/llvmpipe
  reusing an Intel-Vulkan grid choice in `bench_autotune`). `test_autotune` `device_guard_cache_reuse`
  covers this.
- **Parameterized kernels and fixed-geometry compile tuning** (`ACE_TILE` / `ACE_UNROLL`):
  both macros are now always defined for kernel source (prelude + CPU header, default `1`), so
  authors express tile/rows-per-block and unroll depth as device-agnostic compile-time constants
  without hard-coded per-device values or env knobs. `ace_autotune_kernel_tunables()` detects the
  referenced macros (identifier scan cached on the template; non-parameterized kernels pay one
  cached check and zero further cost). `ace_autotune_resolve_compile()` hooks into the explicit
  block branch and the 2D/3D auto-geometry branches of `engine_kernel_resolve_config()`: it keeps
  the caller's grid/block/shared_mem/dtype2 untouched and searches only backend-declared compile
  fields (`tile_size` from a wave-scaled power-of-two set 4…max(64, 2×wave), `unroll` by architecture
  tier, plus fast-math / max-threads / max-regs / opt-level), measuring on the exact launch
  geometry with the shared private-buffer session, bit-exact + ≥3% gain + confirmation gates and
  process-lifetime negative caching. Cache keys use a flagged `(shape bucket, block dims, grid
  dims, shared_mem)` digest so fixed-geometry entries never collide with auto-1D shape buckets and
  persist through the same version/device-guarded table; seed rows are honored only when their
  config is non-default. Auto-1D tuning also expands `ACE_TILE` candidates when the kernel
  references the macro.
- **Occupancy and shared-memory carveout candidates (OPT-O02/O01)**: `ace_compile_config_t` gained
  two append-only fields (default 0 = previous behavior, included in the backend cache key and the
  persisted table): `min_blocks_per_cu` (CUDA emits `__launch_bounds__(max_threads, min_blocks)`)
  and `shared_carveout` (CUDA `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT` / HIP
  `hipFuncAttributePreferredSharedMemoryCarveout`, applied once per compiled kernel). The tuner
  derives min-blocks candidates from the device profile's threads-per-CU and block size and adds a
  shared-preferred carveout candidate only for block-level kernels (kernels using barrier/shared
  memory); both remain behind the same bit-exact + ≥3% gain gates. Fixed-geometry compile tuning
  exposes the same candidates for parameterized kernels. Persisted tables from before this change
  still parse (15-field rows default the two new fields to 0; new rows write 17 fields).
- **Semantics & timing isolation**: candidates are measured in `ace_autotune_session` on private
  device-buffer copies (snapshot cap 16 MiB), launched on a dedicated internal stream with internal
  events bracketing the batch (monotonic host clock elapsed time, since backend events are completion
  fences without an elapsed-time query — see `include/ace_runtime.h`). Untimed warm-up per config keeps
  JIT compilation out of timed batches; timing uses min-of-3 batches. Session launches call backend
  `kernel_launch_async`/`kernel_launch` directly and **bypass `ace_profile_begin/end`**, so host-only
  `ace_kernel_profile_set` callbacks fire once per real invoke only (asserted by test). After every
  private-input restore that precedes a dedicated-stream launch, the session issues a device-level
  sync so default-stream host copies are ordered before non-blocking-stream kernels (§ above).
- **Adoption gates (both required, stricter than minimum spec)**: single-run output on identical initial
  inputs must be **bit-identical** to baseline AND speedup must be **≥3%** (`ACE_AUTOTUNE_MIN_GAIN_PCT`),
  then re-verified in a back-to-back confirmation round (winner re-measured vs re-timed baseline). The
  caller's own buffers are never touched by trials and still receive exactly one accumulation per real
  invoke (verified with an accumulating kernel).
- **Persistence & version-guarded seeds**: adopted entries optionally persist atomically (temp+rename)
  under `ACE_AUTOTUNE_DIR` (default `$XDG_CACHE_HOME/agcompute/autotune` or
  `~/.cache/agcompute/autotune`; `ACE_AUTOTUNE_PERSIST=0` disables persistence). Offline tables are
  loaded as seeds from `ACE_AUTOTUNE_TABLE` and/or the persistence directory: header magic
  `# ACE-AUTOTUNE-TABLE v1` and FNV device guard over `ACE_VERSION | backend | arch | device name | CU |
  warp | max_threads | max_threads_per_cu | max_shared_memory | caps | lib_version` must match, and
  each row independently requires matching `kernel_hash`, `bit_exact=1` and `gain_pct ≥ 3.0`. Any
  version/device/kernel mismatch silently falls back to the heuristic. `ACE_AUTOTUNE_DEBUG=1` prints
  internal decisions (debug knob only).

Supporting OPT-O10 cold-path fix: `ace_device_props()` now caches immutable hardware properties per
`ace_device_t` (`src/core/engine_device.c`; dynamic free memory is separate `ace_device_memory_info`).
On M3 CUDA, `ace_device_props` dropped from **443.89 µs → 0.34 µs/call** and `ace_device_auto_launch_1d`
from **484.41 µs → 0.09 µs/call**, removing a large pre-existing driver-query tax on auto launches.

**OPT-A04 calibration tool** (`tools/ace_tune_configs.c`, built as `bin/ace_tune_configs` via
`add_subdirectory(tools)`): a native `tune_rocblas` analogue sharing the exact same measurement session
and gates as O12. It sweeps shape × block × `unroll` / `max_regs` (compile knobs on backends that honor
them) over four portable built-in kernels (`at_vec_scale`, `at_vec_axpy`, `at_vec_loop`,
`at_block_sum`; list with `--list-kernels`) for `ACE_DTYPE_FLOAT32`.

```
./build/bin/ace_tune_configs --device cuda:0 --shapes 4096,16384,65536 --repeats 8 --out tuned.tbl
./build/bin/ace_tune_configs --device cuda:0 --verify tuned.tbl --repeats 8
ACE_AUTOTUNE=1 ACE_AUTOTUNE_TABLE=$PWD/tuned.tbl ./your_app
```

`--out` / `--emit-table` atomically writes only gated winners (an empty winner set still produces a
valid, verifiable header+guard table). `--verify` re-measures each row at its exact recorded `shape_n`
against the acceptance `--min-gain` and bit-exact gate: exit `0` on pass (or 0-row valid table), `1` on
verification failure, `2` on guard mismatch / invalid table.

**Candidate picker and 2D/3D auto geometry** (`include/ace.h`, `src/core/engine_kernel.c`,
`src/core/engine_autotune.c`):

- `ACE_1D(n)` / `ACE_2D(nx, ny)` / `ACE_3D(nx, ny, nz)` express only problem extent; the framework
  derives block/grid from generic device properties. 2D/3D auto paths preserve a multi-dimensional
  grid shape (block dimensions split across x/y/z within the device limit) instead of flattening to
  a 1D launch, and share the internal `ace_device_profile_t` with 1D: the total thread target is
  capped by the device's safe per-block limit and, on devices reporting a hardware wave, the x
  dimension is aligned to wave multiples within the grid extent (explicit `shared_mem` / `dtype2`
  are preserved). Explicit `ace_launch_2d/3d` and `ACE_1D_BLOCK` configs remain the advanced escape hatch.
- `ace_kernel_launch_pick(dev, candidates, num_candidates, args, sizes, nargs)` is the framework-level
  "equivalent candidate" auto-selection entry point, removing application-side if/threshold routing
  and manual parameter tuning. Candidate 0 is the baseline; every later candidate must be
  bit-identical to the baseline on restored private-buffer snapshots before its batch timing is
  considered, and must beat the current best by ≥3% to replace it. Trials launch directly through
  backend ops (bypassing `ace_profile_begin/end`), the caller's buffers are never modified by trials,
  and the final call launches the winner once normally. `ACE_AUTOTUNE=0` launches candidate 0 directly.
- Pick results cache in memory and persist atomically as `# ACE-PICK-TABLE v1` tables with a
  `# guard=<device-guard>` header under `ACE_AUTOTUNE_DIR` (honoring `ACE_AUTOTUNE_PERSIST=0` to
  skip both reads and writes). The cache key covers device guard, candidate signatures/configs and
  argument structure (scalar byte sizes and buffer lengths) but **not scalar values**, so changing
  `alpha` or buffer addresses does not retrigger tuning.
- Verification: `Pick_Online_Test` (bit-exact gate, winner selection, profile callback isolation,
  caller-buffer single application, scalar-value-invariant cache hit), `Pick_Disabled_Test`
  (`ACE_AUTOTUNE=0` direct first candidate), `Pick_Persist_Write_Test` / `Pick_Persist_Read_Test`
  (two-process persisted table readback), plus `Launch_Geometry_Test`'s 2D/3D auto-geometry case.

**M3 measured results** (Ultra 7 265K, RTX A3000 Laptop `sm_86` CUDA 13.1 / OpenCL / Vulkan, HIP gfx906,
2027-01-01):

- **Hot A/B** (`bench_autotune`: auto entry after tuning vs explicit heuristic block, min-of-5 batches):
  CUDA `reduction_4k` 11.44–11.47 µs (block 256) → 7.86–7.88 µs (block 32/64) = **1.45×** across 3 runs;
  HIP `reduction_4k` 15.5–16.8 µs (block 256) → 10.30 µs (block 64) = **1.50–1.63×** and `reduction_16k`
  up to **1.11×**; OpenCL `reduction_16k` 9.70–9.74 µs (block 32) → 8.69–8.74 µs (block 128) =
  **1.11–1.12×** across 3 runs. On CPU the barrier-heavy `reduction_4k` heuristic block=16 can hit OpenMP
  convoy stalls (~9.5 ms vs ~0.26 ms at block 4 when tuned; other runs keep block 16 with ratio ~1.0), so
  CPU speedup on that workload is scheduling-dependent. Shapes without ≥3% confirmed gain keep the
  heuristic (`speedup ≈ 1.00`).
- **Cold overhead**: with autotune enabled, a cold `ace_autotune_resolve` cache miss below the hotspot
  threshold costs **120–134 ns/call** on CPU/CUDA/OpenCL/HIP; end-to-end cold auto launch vs explicit
  heuristic launch differs by **~+0.5 µs/call** on those backends after the `ace_device_props` cache.
  With `ACE_AUTOTUNE=0` the added path is a single cached flag check.
- **Calibration / guard checks**: CUDA `at_block_sum/4096` emitted 1 gated entry (recorded **18.71%**
  gain, block 256→128) and `--verify` re-measured **18.14%** PASS (1/1, rc=0); CPU emitted 1 gated entry
  and verified **1/1** PASS (rc=0); passing the CPU table to `--device cuda:0 --verify` reported
  `GUARD MISMATCH` and returned **rc=2** (O12 falls back to heuristic).
- **Regression scope**: full `ctest` **38/38** passing on M3 (8 devices, 2027-01-01 profile increment;
  initial O12 landing was 34/34), including `Autotune_Unit_Test`, `Autotune_Online_Test`,
  `Autotune_Bench_Test`, `Calibration_Tool_Test`, `Launch_Geometry_Test` (2D wave alignment) and
  `Pick_*_Test`. `test_autotune` verifies internal profile normalization, wave-aligned block
  candidates, backend-declared `compile_knobs`, tunable-macro detection pruned to the referenced
  macro, and explicit-block compile tuning keeps the caller's block constant with zero profile
  pollution and bit-exact output (with `ACE_AUTOTUNE_DEBUG=1` the online test showed tuning engaging
  on CUDA/OpenCL/HIP and all four Vulkan devices, including a gated adoption on RADV VEGA20
  `tile=64`, +5.78% on the tiny test kernel); it ran on CPU, CUDA, OpenCL, Vulkan (4 enumerated
  devices) and HIP. Metal and Windows hosts were not available for this increment and were not
  tested.

#### 2.8.16 Internal Device Calibration: Parallelism, Bandwidth & Block/Vector Sweep (OPT-A09)

`src/core/engine_calibration.c` / `.h` implements the "the framework measures the device" part of
A09 with **no public API or user-visible knob**: `ace_device_calibration_get()` (internal) measures
both how many concurrent threads a device needs to saturate compute (correcting placeholder
properties that otherwise cause systematic under-subscription, e.g. Vulkan `compute_units=1` when no
vendor property extension is available) and, through a second device-independent streaming probe,
sustained bandwidth plus the fastest block size and `ACE_VEC_WIDTH` vector width. Callers and kernel
authors are unchanged.

- **Effective-parallelism probe**: one portable kernel (`ace_calib_parallel_probe`, a dependent
  `float` FMA chain with a runtime iteration count so compilers cannot unroll/close-form it) is
  JIT-compiled through the backend's normal path and launched directly through backend ops
  (`mem_alloc` / `streams` / `kernel_launch_async`). It bypasses `ace_profile_begin/end` (host
  profile callbacks never see it), never enters the autotuner, uses its own private device buffer
  and touches no caller buffers. Iterations auto-scale until a small batch takes ≥150 µs (well above
  launch/sync overhead), then concurrent threads `T = block × {1…4096}` (block = 64, hardware-wave
  aligned) are swept with min-of-batches timing. Time stays flat while all threads run concurrently
  and grows once the pipeline saturates; the largest `T` within 1.35× of the shortest time is
  `effective_threads`. M3 measurements: CUDA RTX A3000 `16384` (= 32 SM × 512), OpenCL same GPU
  `16384`, Vulkan NVIDIA `4096`, Vulkan RADV VEGA20 `8192`, Vulkan Intel ARL `2048`, Vulkan
  llvmpipe `1024`, HIP gfx906 `16384`. CPU skips both timing probes: its physical-core topology is
  already calibrated in props (commit `fb0ef43`) and the CPU backend has no JIT source path.
- **Streaming bandwidth + block/vector-width sweep** (`ace_calib_bw_probe`): a device-independent
  grid-stride stream kernel that reuses the `ACE_VEC_WIDTH` / `ACE_VEC_LOAD` / `ACE_VEC_STORE` DSL
  (§2.8.15, OPT-C12), so the very same source compiles to aligned `float2`/`float4` on CUDA/HIP,
  `vload2`/`vload4` on OpenCL and merged scalars on Vulkan. A 32 MiB input buffer plus a 512 KiB
  output buffer exceeds typical L2, and a single full pass per timed launch (with warm-up and
  min-of-batches timing) makes the measured time dominate launch/sync overhead. Block candidates
  `{64, 256, 512}` (wave/thread-limit clamped) are swept at vector width 1; the fastest block is
  then used to sweep vector widths `{2, 4}`, switching only on a ≥10% time advantage so noise cannot
  invent a preference. Output: `sustained_bw_mbps`, `preferred_block`, `preferred_vector_width`.
  The probe is optional: any failure leaves those dimensions 0 without invalidating
  `effective_threads`. M3 measurements (sustained MB/s / block / vw): CUDA RTX A3000
  566338 / 256 / 4, OpenCL same GPU 253514 / 256 / 4, Vulkan NVIDIA 561387 / 256 / 4, Vulkan RADV
  589015 / 512 / 2, Vulkan Intel ARL 124298 / 512 / 4, Vulkan llvmpipe 10641 / 256 / 4, HIP gfx906
  788356 / 512 / 4.
- **Consumers**: `ace_device_suggest_grid()` keeps the property-derived grid and raises it to at
  least `ceil(effective_threads / block)`. This removes the Vulkan placeholder-CU under-subscription
  (Intel ARL previously suggested 1 workgroup; calibrated grid is >1 for block=256), while devices
  with reliable `compute_units`/`max_threads_per_cu` (CUDA/HIP/OpenCL) keep their larger existing
  grid. `ace_device_suggest_grid()` is in turn the starting point of the O12 persistent-grid
  candidates for `NBLOCKS`/`GRID_X` kernels (§2.8.15). O12 block-candidate generation additionally
  tries `preferred_block` (wave/thread-limit clamped, baseline heuristic remains the first choice),
  and vector-width candidate order puts the calibrated `preferred_vector_width` first. All
  calibrated preferences remain **search hints only**: every non-default candidate still has to pass
  the bit-exact + ≥3% gain gate, so calibration can never override correctness or measured payoff.
- **Persistence & integrity**: results persist atomically (temp+rename) as `# ACE-CALIBRATION v2`
  files named `<backend>_<device-guard>.cal` under `ACE_CALIBRATION_DIR` or
  `$XDG_CACHE_HOME/agcompute/calibration` (Windows: `%LOCALAPPDATA%\agcompute\calibration`). v2 adds
  `sustained_bw_mbps`, `preferred_block`, `preferred_vector_width` as optional lines; legacy v1
  single-line files load with the optional dimensions left at 0. The device guard is the same
  version/backend/arch/device/CU/wave/thread-resource/caps/device-lib hash as O12 tables (driver
  version is not in generic props, same limitation as O12 tables); the payload lines carry an FNV
  checksum. Guard mismatch, checksum mismatch, corrupt or malformed files are silently ignored and
  re-probed. Probe failures/timeouts conservatively leave calibration unavailable, so behavior is
  identical to before. Internal debug/A-B knobs only: `ACE_CALIBRATION=0` (disable entirely, prop
  fallback), `ACE_CALIBRATION_PERSIST=0`, `ACE_CALIBRATION_DIR`, `ACE_CALIBRATION_DEBUG=1` (prints
  sweep samples/result).
- **Verification**: `Device_Calibration_Test` (24/24 over 8 devices: probe available/idempotent on
  non-CPU devices, calibrated fields in valid ranges, zero profile-callback leakage, `suggest_grid`
  ≥ calibrated lower bound and >1 on placeholder-CU Vulkan, CPU unavailable);
  `Calibration_Persist_Write_Test` / `Calibration_Persist_Read_Test` (two processes: cold v2 write,
  warm disk hit, legacy v1 compatibility injection, checksum-corrupted cache rejected and re-probed
  through a fresh device handle); `Calibration_Disabled_Test` (`ACE_CALIBRATION=0` restores the exact
  prop-derived grid and disables the probe). M3 cold probe (persistence off) adds ~1 s once for all
  7 non-CPU devices including the 32 MiB bandwidth sweep; warm persisted reads add <0.1 s per
  process. Full `ctest` **42/42** on CPU/CUDA/OpenCL/Vulkan ×4/HIP; Metal and Windows hosts were
  not available and were not tested.
- **Remaining A09 items**: occupancy/VGPR-aware candidate derivation and driver-version identity
  (shared with O12 tables).

---

## 3. Per-Device Large-Gain Optimization Headroom

> Goal unchanged: AgCompute (ACE) is a **cross-platform, multi-backend, device-agnostic
> high-performance computing support library**. Users write one `ACE_KERNEL` / call one API,
> **never distinguishing devices or writing vendor branches**; device differences (ISA, subgroups,
> CUs, matrix engines, topology, driver behaviour) are identified and exploited inside the framework.
>
> This part (formerly Volume III) answers, per device, "**what large performance headroom is left,
> why, and how does the framework internalize it**", anchored on the current code and measured
> baselines in §2. Magnitudes state their basis; claims for devices not verified locally come from
> public industry data and are marked as such.

### 3.1 Summary of Opportunities (ordered by magnitude × certainty)

| # | Opportunity | Main devices | Expected magnitude | Basis | Tracker |
|---|---|---|---|---|---|
| 1 | **CPU kernel SIMD/ISA code generation**: compile per-runtime-ISA variants, turn per-element scalar loops into vectorized loops, remove per-element state writes that block vectorization | CPU (x86 AVX2/AVX-512/VNNI/AMX, ARM NEON) | compute-bound kernels **5–50×**; bandwidth-bound kernels **2–5×** | Local `fma_peak_est` 5.32 GFLOPS vs AVX2 FMA theoretical ~150–290 GFLOPS; `vec_add` 8.13 GB/s vs dual-channel DDR4 ~35–40 GB/s; industry AVX2 quantized dot 15–37× scalar, VNNI 4.6×, AMX prefill ~2.8–3× over AVX-512 | OPT-T13, OPT-B17, OPT-T10, OPT-C12, OPT-B19 |
| 2 | **GPU matrix-engine full-form coverage with automatic fallback**: BF16/TF32/FP8/INT8 MMA, CUDA `ldmatrix`/WGMMA/TMA, HIP MFMA/WMMA, Vulkan cooperative matrix; users write parameterized tiles, the framework picks the instruction or scalar fallback | CUDA, HIP, Vulkan | prefill GEMM/Attention **1.8–4.5×**; up to **2–16×** over FP32 CUDA cores (generation-dependent) | Only one fixed FP16 tile `k_mma_f16_16x32x16` today; industry Vulkan coopmat prefill 1.8–2.9× over scalar, NV coopmat2 ~2× more; CDNA3 MFMA 4k→6.9k t/s; FA3 1.5–2× | OPT-T02, OPT-T05, OPT-T06, OPT-B01 |
| 3 | **Runtime device self-calibration + autotuning**: micro-probes on first use for real CU count, subgroup usability, physical cores/topology, bandwidth, best block/team; search launch/compile config per kernel×device×shape and cache | All (Vulkan CU misreport, OpenCL subgroups off by default, CPU logical≠physical cores, non-block kernels fixed at block=256) | removes **2–10× systematic losses** from wrong device info; autotuning typically **1.1–2×** | Vulkan `compute_units` is currently a limits division that is always 1; OpenCL subgroups need a manual env var; CPU `compute_units` reports 8 logical instead of 4 physical cores; industry: 8-thread sweet spot / SMT slowing barriers by 50%+ | OPT-A09, OPT-O12, OPT-B19 |
| 4 | **Internalized launch overhead**: auto batching / auto graph capture, PDL, persistent/megakernel primitives | CUDA, HIP, Vulkan, OpenCL | low-batch decode **+20–50%**; launch floor 12–15 µs → **1.6 µs** (batched async); megakernel **1.2–1.6×** over mature engines | Local Windows CUDA sync 14.8 µs vs Linux batched async 1.61 µs; vLLM default full graph +43–52% throughput; Hazy/Cohere megakernel 1.58–2.5×; PDL only +2–3% | OPT-O13, OPT-O06, OPT-P02, OPT-P01, OPT-O04 |
| 5 | **Pinned staging + async DMA for host transfers**: blocking `buffer_read/write` uses pinned staging and async copy internally, overlapping compute where possible | CUDA, OpenCL, Vulkan, HIP | H2D/D2H **1.5–2×** plus overlap | Local CUDA H2D 7.47 GB/s, Vulkan d2h 3.75 GB/s vs PCIe3 x16 ~12 GB/s; CUDA uses `cuMemcpyHtoD`, OpenCL `CL_TRUE` blocking, Vulkan submit+wait per copy | OPT-M14, OPT-M10 |
| 6 | **Persistent compiled-artifact cache**: NVRTC cubin/PTX, OpenCL program binary, Vulkan SPIR-V + `VkPipelineCache` on disk, hashed by source/config/device/driver | CUDA, HIP, OpenCL, Vulkan | cold-start compile **10–100×** lower (process-level) | Local `compile_cold` CUDA 64.7 ms, OpenCL 409 ms; Vulkan shaderc untested but same order; all caches are in-process lists today | OPT-C11 |
| 7 | **Memory-access and operator efficiency**: OpenCL/Vulkan vectorized tiled GEMM, CPU tiled/vectorized GEMM, vector-width polymorphism for bandwidth kernels | OpenCL, Vulkan, CPU | OpenCL GEMM **~8×** (38.6 vs 306.8 GFLOPS peak); Vulkan GTX 1050 Ti GEMM 37%→60%+; CPU GEMM **10–100×** | Local `gemm_fp32`: OpenCL 38.55 GFLOPS, CPU 0.48 GFLOPS; their `fma_peak_est` is 306.8 GFLOPS and 5.32 GFLOPS | OPT-B17, OPT-C12, OPT-T13 |
| 8 | **Multi-device P2P and heterogeneous overlap**: automatic P2P probe/enable, chunked staging, overlap of cross-device compute and transfer | Multi-GPU / GPU+CPU | cross-device bandwidth 4.17 GB/s → tens of GB/s with P2P; heterogeneous end-to-end **1.2–4×** | Local CPU↔CUDA 16 MB staged copy 4.17 GB/s; industry `cuda-hip` heterogeneous helper 102.79 tok/s vs `cuda-cpu` 52.28; KTransformers CPU/GPU async scheduling prefill 4.62–19.74× | OPT-S01, OPT-S02, OPT-S07, OPT-P04 |

> In one sentence: **the largest single opportunity is CPU code generation (an order of magnitude)
> and GPU matrix engines (prefill 2–4×); the largest systemic opportunity is "the framework measures
> the device, tunes the parameters, hides the overhead itself"** — exactly what the "users do not
> distinguish devices" project goal asks for.

### 3.2 Current Measured Baseline vs Theoretical Ceiling (Order-of-Magnitude Anchors)

Data from §2.7 (M1: Core i5-8300H 4C/8T + GTX 1050 Ti sm_61 + UHD 630; M2/M3 noted otherwise).
Theoretical ceilings are estimated from public architecture parameters, only to judge order of
magnitude, not as acceptance targets.

| Device | Metric | Current measured | Reference ceiling / industry reachable | Gap |
|---|---|---:|---:|---:|
| CPU i5-8300H | `fma_peak_est` | 5.32 GFLOPS | AVX2 FMA theoretical ~150–290 GFLOPS (4 cores) | **30–50×** |
| CPU i5-8300H | `vec_add` | 6.8–8.7 GB/s | Dual-channel DDR4 ~35–40 GB/s | **4–5×** |
| CPU i5-8300H | `gemm_fp32` | 0.48 GFLOPS | Vectorized tiled GEMM reaches tens to 100+ GFLOPS | **100×+** (operator level) |
| CUDA GTX 1050 Ti (sm_61) | `gemm_fp32` | 1.20 TFLOPS | FP32 peak ~2.1 TFLOPS | **1.5–1.8×** |
| CUDA sm_80+ (not verified locally) | FP16/FP8 matrix | Fixed FP16 16×32×16 primitive only | Tensor Core 2–16× over FP32 (generation-dependent) | **2–16×** (prefill) |
| CUDA (M1/M3) | Launch floor | sync 14.8 µs; batched async 1.61 µs | 1–2 µs/call | **3–9×** |
| CUDA GTX 1050 Ti | H2D / D2H | 7.47 / 6.48 GB/s | PCIe3 x16 ~12 GB/s (pinned async) | **1.5–2×** |
| OpenCL UHD 630 | `gemm_fp32` | 38.55 GFLOPS | `fma_peak_est` 306.8 GFLOPS | **~8×** |
| OpenCL UHD 630 | `vec_add` | 21.5 GB/s | Shared DDR4 ~40 GB/s | **~2×** |
| OpenCL UHD 630 | Launch | sync 89.4 µs; async 8.32 µs | Batched async ~1.7 µs (M3) | **10×** (sync tax) |
| OpenCL UHD 630 | Cold compile | 409 ms | Disk binary cache hit ≈ 0 | **10–100×** (startup) |
| Vulkan GTX 1050 Ti | `gemm_fp32` | 870.7 GFLOPS | `fma_peak_est` 2326 GFLOPS | **2–3×** |
| Vulkan GTX 1050 Ti | `vec_add` | 80.8 GB/s | Device bandwidth ~112 GB/s | **1.4×** |
| Vulkan GTX 1050 Ti | H2D / D2H | 6.62 / 3.75 GB/s | PCIe3 x16 ~12 GB/s | **1.5–3×** |
| Vulkan (M2) | Async launch | 5.02–13.23 µs | CPU 0.03 µs / CUDA batched 1.6 µs | **3–8×** |
| HIP gfx906 (M3) | Launch | sync 8.79 µs; batched async 2.27 µs | 1–2 µs/call | **2–4×** |

**How to read**:
- Launch/transfer/cold-compile gaps are at the **framework runtime layer** and can be recovered at
  once with internal mechanisms;
- CPU/OpenCL GEMM gaps are mainly **code generation and vectorization** — the framework must supply
  portable vectorization and matrix-engine fallback mechanisms;
- CUDA/HIP/Vulkan prefill gaps are mainly **matrix instruction forms** — parameterized MMA plus
  capability discovery;
- Decode hits the memory-bandwidth wall on every device (industry consensus), so "optimize prefill
  compute + cut launch/transfer overhead + raise bandwidth utilization" are the three main lines.

### 3.3 CPU (x86-64 AVX2/AVX-512/VNNI/AMX, ARM64 NEON)

**Current state (code facts; OPT-B17 landed in §2.8.14)**
- CPU kernels are expanded by `ACE_KERNEL` into C++ templates (`include/ace.h`); the 1D fast path
  `_ACE_CPU_RANGE_BODY` now constructs a per-thread kernel object on the stack and updates only
  its six changing coordinate members per element — no per-element `thread_local` writes — so
  GCC auto-vectorizes the loop. On x86-64 GCC it emits a baseline variant plus an AVX2+FMA
  variant (`GCC target("avx2,fma")` + `fp-contract=off`) selected once at runtime by
  `ace_cpu_isa_caps()` (`ace::cpu::use_avx2_tier()`).
- ISA targeting is done inside `include/ace.h` via pragma/attribute-targeted multiversioning on
  both GCC and Clang x86-64; MSVC, AVX-512/VNNI tiers and explicit vector-width mapping are not
  generated yet.
- CPU device properties report logical processors as `compute_units` (`src/cpu/cpu_backend.c:60`,
  i7-6700HQ / i5-8300H report 8, actual 4 physical cores), `warp_size=1`, no native FP16/BF16
  arithmetic, no VNNI/AMX GEMM path.

**Root causes (1–2 resolved for GCC/Clang x86-64 AVX2 by OPT-B17; remaining on MSVC/tiers)**
1. **Per-element state writes block auto-vectorization** — *resolved for 1D range kernels* by
   instance-member coordinates; blocked kernels still use the element-per-thread entry path that
   synchronizes `ace::cpu::*` thread_local mirrors, and GEMM's tile loop is not a 1D range loop.
2. **No ISA-specialized code generation** — *partially resolved*: baseline + AVX2+FMA variants now
   cover GCC and Clang x86-64; AVX-512/VNNI/AMX tiers, MSVC multiversioning and explicit
   vector-width mapping are still missing.
3. **SIMT per-logical-thread model**: one logical thread handles one element, wasting each core's
   8/16-wide SIMD; block-level kernels are also constrained by OpenMP team/barrier semantics (§2.6,
   §2.8.5).
4. **Topology-unaware**: thread count is set to logical cores; SMT siblings contending for physical
   cores slow barrier-heavy kernels (industry measurements show 50%+ drops).
5. **No matrix/low-precision instructions**: INT8/FP16/BF16 compute is all scalar/FP32 emulated;
   missing VNNI `vpdpbusd`, AMX tiles, NEON dotprod.

**Industry evidence (2025–2026)**
- AVX2 quantized dot vs scalar: Q4_K/Q5_K/Q6_K ~15–37×, Q8_0 ~18× (llama-go single-core
  microbenchmark); AVX-512 VNNI Q4×Q8 4.6× over FP32; AMX prefill ~2.8–3× over AVX-512
  (llama.cpp Q4_0 repack: 93.5→261.1 tok/s).
- Decode is bandwidth-bound: llama.cpp 16-thread tok/s × bytes per token all hug measured DRAM read
  bandwidth (193.5 GB/s); SIMD's gain is pushing kernels from instruction-bound to the bandwidth
  line (e.g. Q4_0 109→152 GB/s), not unlimited speedup.
- Thread topology: 12 vCPU EPYC sweet spot is 8 threads; opening all 12 drops prefill to 1/3 and
  generation to 0.5 tok/s (barrier spinning dragged down by slow threads); on Intel hybrid
  architectures spilling to E-cores/SMT siblings cuts generation throughput 50%+; llama.cpp added
  P-core affinity detection; NUMA pinning adds tens of percent.
- KTransformers (SOSP'25): AMX-specialized kernels + arithmetic-intensity-aware switching (≤4
  tokens/expert → AVX-512, >4 → AMX) + dynamic task queue + NUMA tensor parallelism, prefill
  4.62–19.74×, decode 1.25–4.09×; single Xeon 8452Y AMX expert kernel 21.3 TFLOPS (3.98× PyTorch/
  oneDNN 5.4 TFLOPS).

**Framework-internal mechanisms (invisible to users)**
- **ISA multi-version compilation + runtime selection** (OPT-T13/OPT-B17): **base + AVX2+FMA
  landed on GCC and Clang x86-64** (§2.8.14); next step is AVX-512(+VNNI/BF16) and MSVC
  equivalents, selected at first launch by `ace_cpu_isa_caps()`; `ACE_FORCE_CPU_ISA` stays a
  diagnostic/A-B switch only.
- **Vectorized loop code generation** (OPT-B17/OPT-C12): **per-element thread_local writes
  removed and auto-vectorization enabled** for 1D range kernels; remaining work is framework-
  injected `#pragma omp simd` / restrict hints, explicit vector-width mapping and multi-element
  ILP unrolling (AVX2=8×fp32, AVX-512=16) for 1D kernels without cross-element dependencies.
- **Portable vector-width polymorphism** (OPT-C12): users still write scalar element kernels; the
  backend maps inner independent elements to SIMD lanes (CPU) or vector memory ops (GPU `float4`/
  `uint4`) instead of requiring `k_vload4f`.
- **CPU matrix-engine fallback** (OPT-T13): `k_mma_*`/GEMM primitives lower to AVX2/AVX-512 FMA,
  VNNI `vpdpbusd`, AMX tiles, NEON `sdot`, or scalar reference; the same user kernel source is
  unchanged.
- **Topology-aware scheduling** (OPT-B19): probe physical cores/P-cores/E-cores/NUMA on first use;
  block team and thread count follow physical cores and barrier semantics; keep the existing yield
  policy on oversubscription.
- **Native FP16/BF16 arithmetic** (OPT-T10): inline bit conversions exist; next step is native
  instructions on ISAs with `_Float16`/`__bf16`/F16C, otherwise keep the exact emulation.

**Expected magnitude and acceptance**
- Compute-bound (FMA/GEMM/reduction): 5–30× after vectorization + ISA specialization (conservative
  5–10×, optimistic near roofline);
- Bandwidth-bound (vec_add/copy): 2–4× after removing per-element writes + vectorizing, approaching
  memory bandwidth;
- End-to-end CPU decode converges once near the bandwidth ceiling (industry rule); prefill/GEMM gain
  most;
- Acceptance: `bench_backends CPU` `vec_add`/`fma_peak_est`/`gemm_fp32`;
  `CPU_ISA_Tiers_Test` + `AB_Harness_Test` bit-exact gates across `ACE_FORCE_CPU_ISA` tiers;
  extend the tier suite to AVX-512/VNNI paths when such hardware is available.

### 3.4 CUDA (sm_50 baseline → sm_80/90/100/120)

**Current state (code facts)**
- The only matrix primitive is `k_mma_f16_16x32x16`: sm_80+ uses
  `mma.sync.aligned.m16n8k16` FP16, other paths fall back to scalar
  (`src/ace_gpu_primitives.h:315-340`). No BF16/TF32/FP8/INT8 MMA, `ldmatrix`, WGMMA/TMA,
  tcgen05/TMEM.
- Launch: sync path `cuStreamSynchronize`, batched async 1.61 µs/call on Linux; CUDA Graph API
  exists (`ace_graph_*`) but a 32-node graph replays at 25.6 µs/call, slower than batched submit,
  and is not yet used for decode-window capture.
- Host transfer: `cuda_mem_write/read` use `cuMemcpyHtoD/DtoH` directly (synchronous, pageable) and
  do not use `ace_host_alloc` pinned memory as internal staging (`src/cuda/cuda_memory.c:47-66`).
- Compile cache is in-process only (`src/cuda/cuda_kernel.c`), cold compile 64.7 ms/kernel.
- Auto launch only does `__launch_bounds__` and block selection; no tile/unroll/occupancy
  autotuning, no PDL, no dynamic smem carveout planning.

**Industry evidence (2025–2026)**
- CUDA Graph: on H100 a normal launch is ~2.1–2.37 µs, graph ~1.3 µs; after vLLM changed the
  default `CUDAGraphMode` to `FULL_AND_PIECEWISE`, Qwen3-Coder-30B-A3B-FP8 on one H100 went
  4.07→5.98 req/s (+47%, +52% with async scheduling), at ~+15% startup time; decode has ~27–330
  launches/token, low batch benefits most.
- Persistent/megakernel: Hazy Llama-1B single-kernel H100 bandwidth utilization 78%, ~2.5× vLLM;
  Cohere H100 decode megakernel 292 tok/s vs vLLM 185 (1.58×); Mirage MPK 1.0–1.7× over mature
  engines. Boundary: gains shrink or invert at high concurrency/long context.
- PDL: B200 single-request decode only +2–3%, disappears at concurrency ≥16; kernel gap 6→0.5 µs;
  PyTorch defaults it off because large kernels can get slower.
- Tensor Core: FA3 with TMA+WGMMA+warp specialization raised FP16 utilization from FA2's ~35% to
  ~75% (1.5–2×); Blackwell tcgen05 is 2–4× over WGMMA by type with 256 KB TMEM; low-batch decode
  is still HBM-bound (Tensor Core FLOPS utilization can be single-digit %), so **matrix engines
  pay off mainly in prefill/large batch**.
- CUDA 13.x: 32-byte aligned vector types; optional register spill to shared memory (~10× lower
  latency than spilling to L2); Tile IR/cuTile maturing.

**Framework-internal mechanisms**
- **Parameterized matrix engine + capability fallback** (OPT-T02): extend the fixed
  `k_mma_f16_16x32x16` to `k_mma_tile<M,N,K,AType,BType,CType>`; on CUDA pick the `mma.sync` form
  (FP16/BF16/TF32/INT8/FP8) by `ACE_DEVICE_ARCH_TIER`/capability bits, WGMMA/TMA on sm_90+,
  tcgen05/TMEM on sm_100+; other backends fall back to HIP MFMA/WMMA, Vulkan coopmat, CPU
  vectorized or scalar. User kernels only write tile parameters.
- **Auto batching and graph capture** (OPT-O13): merge submissions for consecutive small kernels
  (same idea as Vulkan stream batching); detect repeated launch sequences / stable addresses and
  auto-capture the decode-window graph and replay (requires an explicit mode or clearly documented
  semantic boundary so synchronous API contracts do not change). Keep the manual `ace_graph_*` path.
- **Pinned staging + async transfer** (OPT-M14): `ace_buffer_write/read` use pinned staging +
  `cuMemcpyAsync` + stream sync internally; async APIs overlap with compute streams; chunk
  transfers above a threshold to bound temporary memory.
- **Persistent compile cache** (OPT-C11): NVRTC artifacts (cubin/PTX) on disk keyed by source hash
  + compile config + architecture + driver version; second start loads directly with
  `cuModuleLoadData`.
- **Internal autotuning** (OPT-O12; core landed — §2.8.15): for each kernel×device×shape, measure block size,
  `max_threads`, unroll, tile candidates on first run or during calibration with internal event
  timing (never pollutes the public host-only profiling semantics), store in a device-level table
  and optionally persist.
- **PDL / dynamic smem / occupancy planning** (OPT-P01/O01/O02): auto-enabled by capability bits
  with no-op fallback when unavailable; PDL only for small grids with dependency constraints, so
  large kernels do not regress.

**Expected magnitude**
- Low-batch decode: auto batching/graph +20–50%; megakernel route another 1.2–1.6× (needs grid
  barrier/task-queue primitives, OPT-O04);
- Prefill/GEMM/Attention: full-form matrix engines 1.8–4.5× (over current scalar/FP32 paths),
  higher on Hopper/Blackwell;
- Host transfer: 1.5–2× + overlap; cold start: 10–100× (cache hit);
- On the current sm_61 host: FP32 GEMM already at ~57% peak, remaining 1.5–1.8× is mainly
  tiling/register blocking/vectorization; matrix-engine gains need sm_80+ validation.

### 3.5 HIP / AMD (gfx906 wave64, CDNA, RDNA)

**Current state (code facts)**
- HIP auto `__launch_bounds__(launch_threads)` avoids gfx906 VGPR spills
  (`src/hip/hip_kernel.c:180`); the `k_wave_size`/`k_lane_id` 32-lane subgroup contract is unified;
  batched async launch 2.27 µs (M3).
- No MFMA/WMMA/rocWMMA primitives; no version-guarded rocBLAS/hipBLASLt solution table; no kernarg
  optimization; HIP Graph exists (`ace_graph_*`) without decode-window auto-capture.

**Industry evidence**
- CDNA3 MFMA in MMQ + stream-K took prefill from 4k→6.9k t/s; but the WMMA interface lacks a
  defined data layout, making quantized block scales hard to use, so maintainers moved to
  self-written `mma.cuh` primitives.
- RDNA3/RDNA4 WMMA integration repeatedly regressed prefill (0.71×, pp8192 −40%), requiring
  capability gating and fallback; on RDNA4 Vulkan beat ROCm by 35–42% in 7B–14B/MoE decode,
  showing software memory-access efficiency can differ by 1.4×.
- On gfx906 `GDN_COMMIT_HI` relaxed the default 64 VGPR/72 spills to 138 VGPR/0 spills, end-to-end
  116.8→119.5 tok/s; the default rocBLAS solution can be 6× slower on specific shapes
  (version-guarded solution tables).
- Wave64 is the first correctness and performance fact; assuming 32 lanes is the most common
  CUDA→HIP migration bug.

**Framework-internal mechanisms**
- Reuse OPT-T02 parameterized matrix primitives; the HIP backend falls back to MFMA (CDNA), WMMA
  (RDNA3/4), `sdot4`/`k_dot4_i8`, or scalar by `ACE_DEVICE_ARCH_TIER`/capability bits; the framework
  generates/converts layouts as the instruction requires, users only write tile semantics.
- Reuse OPT-A09/O12: self-calibrate wave width, VGPR/occupancy candidates
  (`max_threads`/`max_regs`), launch floor; auto `__launch_bounds__` derivation already exists and
  stays the default.
- Reuse OPT-C11 persistent cache (hipRTC artifacts) and OPT-O13 auto graph/batching; OPT-A03/A04
  version-guarded solution tables plug into the gateway (validated when a ROCm toolchain is
  available).
- Multi-device P2P / chunked staging (OPT-S01/S02/S07).

**Expected magnitude**: prefill matrix engines 2–4× (CDNA3 reference 4k→6.9k t/s); decode is
HBM-bound, gains mainly from access efficiency/layout/solution tables (10–40%); launch/graph 2–4×.
No ROCm environment locally — all marked as code-aligned / pending validation.

### 3.6 OpenCL (Intel UHD 630 / NVIDIA ICD / Adreno etc.)

**Current state (code facts)**
- Subgroups are off by default: `ocl_use_subgroups()` requires env `ACE_OCL_SUBGROUPS=1`, otherwise
  `warp_size=1` and reductions use the workgroup-tree fallback (`src/opencl/opencl_device.c:23-31`,
  `src/opencl/opencl_type_utils.c:370-376`), because Intel UHD 630 advertises `cl_khr_subgroups`
  but built-ins misbehave.
- Without subgroups `ace_device_auto_launch_1d` shrinks block-level kernels to block=32 (measured
  GTX 960M OpenCL ~2.1× faster than 256).
- Host read/write use blocking `clEnqueueWriteBuffer/ReadBuffer(..., CL_TRUE, ...)`
  (`src/opencl/opencl_memory.c:57-65`); no pinned staging reuse; cold compile 409 ms; kernel cache
  in-process only.
- Sync launch 89.4 µs vs async 8.32 µs (Intel CPU runtime `clFinish` queue-thread wake-up);
  `gemm_fp32` 38.55 GFLOPS vs `fma_peak_est` 306.8 GFLOPS.

**Industry evidence**
- OpenCL subgroup size varies by hardware (Intel 8/16/32, NVIDIA 32, AMD 64) and must be queried at
  runtime; Intel subgroups on Windows once produced all-zero output (MNN disabled them at compile
  time), showing **runtime self-check is mandatory** rather than trusting the extension string.
- Vectorization/subgroups + two-stage register accumulation can significantly cut instruction
  issue (llama.cpp OpenCL quantized kernels cut Q4_K_M unpack instructions ~30%); Qualcomm's
  `cl_qcom_kernel_cooperative_matrix` on Adreno 850 gave prefill +42–48% (decode only +1.3–2%).
- Low-end GPU offload can be slower than CPU (Adreno 642L: CPU 4 threads 28.8/7.45 t/s beat every
  `-ngl` setting) — the framework needs capability/performance self-calibration, not "use the GPU
  if one exists".

**Framework-internal mechanisms**
- **Subgroup self-check probe** (OPT-A09): on first use compile and run a tiny kernel, compare
  `sub_group_reduce_*`/`sub_group_local_id` with the scalar reference; enable native subgroups and
  set `warp_size` on success, fall back to tree reduction on failure. Removes the env-var
  requirement entirely (keep the env var as a forced override).
- **Vectorized tiled GEMM/kernel code generation** (OPT-C12/B17): the OpenCL backend maps
  independent element loops to `float4`/`vload4` with local-memory tiling (bank-conflict padding),
  or generates them via the parameterized matrix primitive fallback; user kernel source unchanged.
- **Pinned staging + non-blocking copy** (OPT-M14): reuse `CL_MEM_ALLOC_HOST_PTR`/pinned host
  buffers + non-blocking enqueue; sync API waits once at the end.
- **Persistent program binary cache** (OPT-C11): `clCreateProgramWithBinary` on a disk-cache hit,
  eliminating the 409 ms cold compile.
- **Auto batching** (OPT-O13): async APIs merge submissions inside the framework, reducing
  `clFinish` calls; sync APIs keep semantics but can reduce queue wake-ups.
- **Device self-calibration** (OPT-A09): probe real bandwidth, best block, whether the device is
  worth using (low-end iGPU may lose to CPU), feeding scheduling advice.

**Expected magnitude**: GEMM operator 5–8× (up to 50–70% of `fma_peak_est`); reduction kernels
1.5–3× with subgroups; launch/batching on sync-heavy paths 5–10×; cold start 10–100×; H2D/D2H
1.5–2×.

### 3.7 Vulkan (Intel ANV / NVIDIA / RADV / llvmpipe)

**Current state (code facts)**
- `compute_units` is estimated as `maxComputeWorkGroupInvocations /
  maxComputeWorkGroupSize[0]` (`src/vulkan/vulkan_device.c:411-415`), which is 1 on almost every
  GPU; `DEVICES.md` records "1 (reported)". This makes `ace_device_suggest_grid()` give one block
  per CU and misleads any CU-based tuning.
- Device-local memory + transparent staging is implemented (OPT-M13, discrete GTX 1050 Ti
  `vec_add` 11.67→80.82 GB/s, GEMM 77.8→870.7 GFLOPS); but staging copies `vkQueueSubmit` +
  `vkQueueWaitIdle` synchronously every time (`src/vulkan/vulkan_memory.c:262-263`).
- Descriptor cache + 32-dispatch batching implemented (OPT-O11, async launch 201→5.02 µs); no
  cooperative matrix, no `VK_EXT_subgroup_size_control`, no graph capture, no disk pipeline cache.
- GLSL translation covers multi-function source splitting, but has no matrix/subgroup-matrix
  primitives; `k_mma_f16_16x32x16` takes the scalar fallback on Vulkan.

**Industry evidence**
- Vulkan cooperative matrix (coopmat1) is the cross-vendor matrix fast path: on RTX 6000 Ada,
  llama.cpp prompt 512 t/s, scalar → KHR_coopmat → NV_coopmat2: Phi-3-mini q4 3500→6300→11800,
  Llama-3.2-3B q4 4150→10750→16550 (1.8–4.0× over scalar), while token generation is nearly
  unchanged (124/125/125 t/s) — **gains concentrate in prefill**.
- coopmat1 supports only fp16/int8 families; BF16 needs `VK_KHR_shader_bfloat16`; coopmat2 is
  NVIDIA-only, partially implemented and off by default on RADV; driver compatibility must be
  validated (some drivers advertise support but crash or produce wrong results).
- llama.cpp Vulkan on RDNA4 beats ROCm by 35–42% in 7B–14B/MoE decode, but long-context prefill
  still trails CUDA by 2.6–3.4×; memory-access/submission efficiency and matrix engines are
  independent gains.
- Subgroup size control is critical for wave32/wave64 correctness and performance across vendors.

**Framework-internal mechanisms**
- **Self-calibration fixes CU** (OPT-A09): Vulkan has no direct CU query; the internal
  effective-parallelism timing probe now measures how many concurrent threads saturate compute and
  persists the result (`# ACE-CALIBRATION v1`, guard+checksum) per device/driver class (§2.8.16).
  `ace_device_suggest_grid()` raises its grid to the calibrated bound, so the Vulkan placeholder
  `compute_units=1` is no longer fed directly into performance decisions on Intel ARL/llvmpipe
  (measured 2048/1024 threads vs reported CU=1); devices with reliable metadata keep their
  prop-derived grid. Sustained-bandwidth probing and calibrated autotune candidates remain future.
- **Parameterized matrix primitives + cooperative matrix fallback** (OPT-T02/T06): probe
  `VK_KHR_cooperative_matrix`/`VK_NV_cooperative_matrix` (including subgroup size and precision
  families), generate the coopmat path when usable, otherwise fall back to the existing
  scalar/vector path; user kernel source unchanged.
- **Persistent SPIR-V + `VkPipelineCache`** (OPT-C11): cache by source/config/device/driver version,
  significantly lowering shaderc cold compile.
- **Async staging copies** (OPT-M14): put staging copies on a stream in batches instead of
  submit+wait per copy; merge small transfers; overlap with compute streams.
- **Subgroup size control + graph/batching** (OPT-T11/O13): pick subgroup size per device; Vulkan
  has no graph API, so keep strengthening internal batching (already 5–13 µs; can merge
  descriptor/push-constant updates further).
- **Driver-safety gate for capability probes**: coopmat and similar paths self-check at init (small
  matrix result check), auto-disable and log on driver anomalies so users never hit driver bugs.

**Expected magnitude**: prefill GEMM/Attention 1.8–4× (coopmat1→coopmat2); decode mainly through
staging/submission/access efficiency 10–30%; H2D/D2H 1.5–3×; cold start 10–100×; CU calibration
prevents systematic under-subscription of `suggest_grid`-style mechanisms on Vulkan.

### 3.8 Multi-Device and Heterogeneous

**Current state**: CPU/CUDA/HIP/OpenCL/Vulkan in one process, `ace_device_can_access_peer`/
`enable_peer`, cross-device copy, P2P async copy, streams/events/graphs exist; 16 MB cross-device
staged copy 4.17 GB/s. No device role/placement policy (engine layer), no automatic P2P
probe/enable, no unified chunked bounded staging, no cross-device overlap scheduling.

**Industry evidence**: Strata `cuda-hip` heterogeneous (RTX A3000 + MI50) decode 102.79 tok/s vs
`cuda-cpu` 52.28; KTransformers CPU/GPU async task scheduling + Expert Deferral raised CPU
utilization from <75% to near 100%, a further 1.45×; Intel A770 on PCIe 3.0 x4 only 1.7–1.8 GB/s,
putting cold experts in the CPU pool (9–11 tok/s) beat the pinned mirror (2.5 tok/s) — **cross-
device bandwidth and placement must be calibrated by the framework from measurements**.

**Framework-internal mechanisms**
- Automatically probe and enable same-backend P2P (fall back to host staging on failure), chunk
  staging by threshold (OPT-S07).
- Device self-calibration produces a bandwidth/capacity/compute profile for the framework's device
  selection/split advice (the engine layer can still override).
- Cross-device async copy overlapped with compute streams (`ace_buffer_*_async` + event
  dependencies; OPT-P04 portable dependency tokens).
- The unified multi-backend process model is ACE's structural advantage; keep it and do not
  introduce vendor-specific process protocols.

---

## 4. Cross-Device Common Mechanisms: Framework Self-Knowledge

This is the most important architectural conclusion of the headroom research: **internalizing device
differences requires a framework-internal "device profile + self-calibration + self-tuning"
subsystem**, not more per-backend hardcoded heuristics or user-set environment variables.

### 4.1 Device Self-Calibration (OPT-A09, P0)

On first use of a device (or cache invalidation) run a set of lightweight micro-probes; results are
cached by `(backend, device identity, driver version, framework version)`:

| Probe | Problem solved | Output |
|---|---|---|
| Subgroup correctness self-check (compile + run a tiny kernel vs scalar) | OpenCL subgroups need manual enabling; some drivers advertise support but produce wrong results | `subgroup_ok`, real `warp_size` |
| Effective parallelism / throughput microbenchmark | Vulkan `compute_units` is always 1; low-end iGPU may lose to CPU | `effective_cus`, relative compute/bandwidth profile |
| CPU topology probe (physical cores / P-core / E-core / NUMA / SMT) | `compute_units` reports logical cores; barriers dragged down by slow cores | `physical_cores`, `team_size` advice, affinity mask |
| Bandwidth probe (device-local / host↔device) | Decide bottleneck type, chunk size, whether offload pays | sustained bandwidth estimate |
| Block/vector-width sweep | Generalize the empirical rules (non-block fixed 256; OpenCL block=32 without subgroups) | per-device candidate configs |

All probes have conservative defaults and timeouts; a failed probe only degrades, never affects
correctness; env vars disable/force-override for A/B and troubleshooting (same style as
`ACE_FORCE_CPU_ISA`, `ACE_OCL_SUBGROUPS`, but no longer required).

**Status (2027-01-01)**: landed probes are the OpenCL subgroup correctness self-check, CPU physical
cores/topology, Vulkan vendor-extension CU/wave, the internal `ace_device_profile_t` normalization,
the effective-parallelism timing probe, and the streaming bandwidth + block/vector-width sweep probe
with a checksummed cross-process persisted calibration cache (`src/core/engine_calibration.c`,
§2.8.16). Calibrated results feed `ace_device_suggest_grid()` (and through it O12 persistent-grid
candidates), O12 block candidates and vector-width candidate ordering, always under the bit-exact +
≥3% gain gates. Remaining: occupancy/VGPR-aware candidate derivation and driver-version identity.

### 4.2 Autotuning (OPT-O12, P0)

- Inputs: kernel template (block-level? uses shared memory/async copy? register pressure report),
  device profile, problem size (1D length / 2D shape).
- Search space: block size, grid strategy (direct mapping vs `suggest_grid` persistent grid),
  `unroll`/`tile_size`/`max_threads`/`max_regs`/`opt_level`, vector width.
- Timing: internal event/clock device-side timing (does not change the host-only public
  `ace_kernel_profile_set` semantics; OPT-A05 can reuse its underlying event capability); results
  cached by `(kernel_id, dtype, device, shape bucket)`, optionally persisted.
- Default path: heuristic config from the device profile (zero extra overhead); enter online tuning
  only when the kernel is detected hot (call count / accumulated host time threshold), so small
  kernels are not slowed by tuning overhead.
- **Status: core IMPLEMENTED (OPT-O12, 2027-01-01, see §2.8.15).** Landed scope: default-on
  (`ACE_AUTOTUNE=0` disables) hotspot trigger, internal device profile driving block candidates +
  backend-declared compile-knob variants (`tile_size`/`unroll`/`fast_math`/`max_threads`/`max_regs`/
  `opt_level` where the backend consumes them) on auto-geometry 1D paths,
  `(kernel, dtype, dtype2, device guard, bucket)` cache, private-buffer snapshots with
  internal stream-event bracketing, bit-exact + ≥3% gain + confirmation gates, persistence and
  version-guarded seed tables; parameterized kernels using `ACE_TILE`/`ACE_UNROLL` also get
  compile-config-only tuning on explicit-block and 2D/3D launches (caller geometry preserved);
  plus profile-aware 2D/3D auto geometry and `ace_kernel_launch_pick` for equivalent
  candidate auto-selection (private-buffer bit-exact gate, ≥3% gain, scalar-value-invariant cache key,
  version-guarded atomic `# ACE-PICK-TABLE v1` persistence). The profile also derives occupancy
  candidates (`min_blocks_per_cu`) and a shared-memory carveout preference for block-level kernels
  (OPT-O02/O01), with `ACE_SHARED` literal capacity as a block-sweep safety bound, plus
  persistent-grid candidates for `NBLOCKS`/`GRID_X` kernels and device-derived `ACE_VEC_WIDTH`
  vector-width variants (OPT-C12) on backends declaring the vector knob. Remaining design item
  above not yet in online search: sustained-bandwidth/block-sweep probes feeding candidate generation.

### 4.3 Persistent Compiled-Artifact Cache (OPT-C11, P1)

- Key: `kernel source hash + dtype/dtype2 + device library version + compile config + backend +
  architecture/driver version`; value in the backend's native format (CUDA cubin/PTX, HIP code
  object, OpenCL binary, Vulkan SPIR-V + pipeline cache).
- Location: user cache directory (platform convention), size cap + LRU eviction; corrupt/mismatch
  automatically falls back to recompile.
- Gain: eliminates the 65 ms (CUDA) / 409 ms (OpenCL) / hundreds of ms (Vulkan) cold compile after a
  process restart; tests and short tasks benefit most.
- Implemented (`src/core/engine_cache.c` + per-backend hooks): `$XDG_CACHE_HOME/agcompute/kernels`
  (or `%LOCALAPPDATA%\agcompute\kernels`), namespace per artifact type, header with magic/format/
  full key/payload size+FNV hash, atomic temp+rename writes, 64 MB per-entry / 256 MB total /
  4096-entry LRU trim; `ACE_CACHE=0` disables and `ACE_CACHE_DIR` overrides (internal debugging
  knobs, no public API). Keys hash the final generated source (already containing device prelude,
  dtype and config macros), all compiler options, device name/architecture/driver version and
  `ACE_VERSION`; OpenCL binary load/build failure and invalid SPIR-V/PTX fall back to recompiling.
  Note: `VkPipelineCache` persistence remains a later refinement; skipping shaderc via cached
  SPIR-V captures the dominant cold-start cost.

### 4.4 Transparent Submission and Auto-Graph (OPT-O13, P0)

- For `*_async` APIs: merge submissions per stream inside the framework (done on Vulkan, to be
  completed on CUDA/HIP/OpenCL).
- For repeated synchronous call sequences: provide an "auto graph / auto batching" mode — detect
  the same sequence repeating on stable addresses and capture/replay; the semantic boundary must be
  explicit (only in an explicit mode or under a declared stable-buffer contract), with synchronous
  API semantics unchanged by default, so existing contracts are not broken.
- PDL as an optional small-grid, dependency-edge accelerator (OPT-P01); large kernels automatically
  skip it.

### 4.5 Pinned Staging and Async Transfer (OPT-M14, P1)

Unify `ace_host_staging` (existing thread-local reuse) + backend pinned allocation (public
`ace_host_alloc` already exists) + async copy:
CUDA `cuMemAllocHost`/`cuMemcpyAsync`; OpenCL `CL_MEM_ALLOC_HOST_PTR` + non-blocking enqueue;
Vulkan reuse the staging buffer and batch submits on a stream; HIP same as CUDA.
Sync APIs wait at the end, async APIs attach to a stream; chunk transfers above a threshold to
bound temporary memory.

### 4.6 Vector-Width Polymorphism and Matrix-Engine Fallback Chain (OPT-C12 / OPT-T02 / OPT-T13)

- **Vector-width polymorphism**: users write scalar element kernels; the backend maps independent
  elements to the device vector width (CPU SIMD lanes, GPU `float4/vec4`, OpenCL `float4`) and
  injects alignment/aliasing hints; no device-specific vector code required from users.
- **Matrix-engine fallback chain**: `k_mma_tile` / high-level matrix primitives → CUDA
  `mma.sync`/WGMMA/TMA/tcgen05 → HIP MFMA/WMMA → Vulkan coopmat → CPU AVX2/AVX-512/VNNI/AMX/NEON →
  scalar reference. Capability bits and self-checks decide the actual landing point; the numeric
  contract (OPT-Q05) keeps semantics consistent/predictable across landing points.

### 4.7 Priority Matrix (Suggested Implementation Order)

| Stage | Opportunity | Tracker | Devices | Expected magnitude | Confidence | Note |
|---|---|---|---|---|---|---|
| **P0-1** | Device self-calibration subsystem (subgroup self-check, effective CU, CPU topology, bandwidth) | OPT-A09 | All | removes 2–10× systematic losses | High | Prerequisite for other automatic mechanisms; **effective-parallelism + streaming bandwidth/block/vector sweep probes + checksummed v2 persisted cache landed (2027-01-01, §2.8.16)**, consumed by `suggest_grid`, O12 block/vector candidate order; occupancy/VGPR-aware derivation remains |
| **P0-2** | CPU SIMD/ISA multi-version code generation (remove per-element writes + vectorize + native FMA/AVX2/AVX-512) | OPT-B17, OPT-T13, OPT-C12 | CPU | compute 5–30×, bandwidth 2–4× | High | **AVX2+FMA tier landed (2026-12-30, §2.8.14, OPT-B17 `IMPLEMENTED`)**; remaining: AVX-512/VNNI/AMX (T13), explicit lane mapping (C12), GEMM tile loop |
| **P0-3** | Internal autotuning (launch/compile config, hotspot-triggered, cached) | OPT-O12 | All | 1.1–2× | High | **Core landed (2027-01-01, §2.8.15, IMPLEMENTED)**; online search uses the internal device profile for profile-derived block candidates plus backend-declared compile knobs, connected to O10; vector-width/persistent-grid dimensions and deeper A09 probes remain future |
| **P0-4** | Transparent submission batching / auto-graph mode | OPT-O13 | CUDA/HIP/Vulkan/OpenCL | decode +20–50% | Medium-high | Semantic boundary contract first |
| **P1-1** | Parameterized matrix primitives, full forms + fallback chain | OPT-T02, T05, T06, B01 | CUDA/HIP/Vulkan | prefill 1.8–4.5× | Medium (needs hardware) | Local sm_61 only validates fallback and FP32 path |
| **P1-2** | CPU matrix engines (VNNI/BF16/AMX/NEON) | OPT-T13 | CPU | GEMM prefill 2–10× | Medium | Same source as P0-2, incremental |
| **P1-3** | Pinned staging + async transfer | OPT-M14 | CUDA/OpenCL/Vulkan/HIP | 1.5–2× + overlap | High | Reuse existing `ace_host_alloc` Evaluated locally 2026-12-31 (negative on this host, not enabled): CUDA pageable H2D/D2H already saturate the ~6.6 GB/s link (6.47/6.45 GB/s); direct pinned 6.65/6.59 GB/s, pinned staging 5.11/5.20 GB/s (extra host memcpy), so no implementation can reach the 1.3× acceptance; Vulkan double-buffered 2×staging chunk pipeline measured H2D 5.48 vs 4.86 GB/s, D2H 4.65 vs 4.95 GB/s (no stable gain, per-call overhead) and was reverted; re-evaluate on hosts with faster links where pageable copies are the bottleneck |
| **P1-4** | Persistent compile cache | OPT-C11 | CUDA/HIP/OpenCL/Vulkan | cold start 10–100× | High | Low risk, independently doable |
| **P1-5** | CPU topology-aware team scheduling | OPT-B19 | CPU | barrier/multi-thread 1.2–2× | Medium-high | Shares topology probe with A09 |
| **P1-6** | Multi-device P2P / chunked staging / async overlap | OPT-S01/S02/S07 | Multi-device | bandwidth/heterogeneous 1.2–4× | Medium | Needs hardware validation |
| **P2** | Megakernel/persistent task-graph primitives, PDL, Vulkan subgroup size control, Metal | OPT-O04/P01/T11/B14 | Multi-GPU | 1.2–1.6× | Medium-low | Industry gains are conditional; do primitives first |

> Relation to the tracker: this table is the magnitude-sorted version of the §6.2 priority queue.
> New items are written into the matrix per §6.3; existing `OPT-*` IDs are unchanged.

### 4.8 Risks, Negative Results and Boundaries

1. **Decode is bandwidth-bound; SIMD/matrix engines do not change that**: CPU 16-thread tok/s ×
   bytes hugs DRAM read bandwidth; GPU coopmat barely changes token generation (RTX 4070 124/125/125
   t/s); PDL only +2–3% and vanishes at high concurrency. **Do not apply prefill multipliers to
   decode.**
2. **Megakernel/persistent is not a silver bullet**: public results are mostly 1.2–1.6×, and some
   shapes/long contexts get slower; needs grid barrier/task-queue primitives (OPT-O04) and careful
   synchronization; start with primitives and small verifiable cases.
3. **Graph capture is static**: shape/address changes require re-capture; vLLM full graph costs
   +15% startup and prefill still mostly uses piecewise. Auto-graph must handle address stability
   and fallback.
4. **Driver/instruction compatibility**: OpenCL subgroups (Intel Windows all-zero output), Vulkan
   coopmat (some drivers crash/misreport), HIP WMMA (prefill regressions 0.71×/−40%) all show
   **capability declaration ≠ usable**; runtime self-check + fallback + version guards are mandatory.
5. **CPU AMX/VNNI cost**: AMX needs weight repacking (otherwise layout mismatch); keeping two
   layouts for AMX and AVX-512 doubles memory; industry uses a single layout + arithmetic-
   intensity-aware switching (≤4 tokens/expert → AVX-512). The framework should supply layout
   descriptors and switching, not force repacking.
6. **Measurement noise and regression gates**: every new mechanism must go through
   `AB_Harness_Test` (restart-per-arm, median of N, bit-exact gate); the industry lesson is that
   "obviously better" simplifications (removing branches, online softmax, unroll hints) are often
   slower on real hardware.
7. **Semantic contracts**: auto batching/graph capture/numeric fallback must not silently change
   sync semantics or precision contracts; requires OPT-Q05's explicit exact/fast modes and
   documented fallback.
8. **Not locally verified**: HIP/ROCm, CUDA sm_80+, Vulkan coopmat, Apple Metal, SYCL have no local
   hardware/toolchain; their magnitudes come from public sources and are marked; code alignment
   must be followed by measurement on target hardware.

### 4.9 Validation and Acceptance Plan

| Opportunity | Minimum validation | Pass criteria |
|---|---|---|
| CPU SIMD/ISA codegen | `bench_backends CPU` (vec_add/fma_peak/gemm); `AB_Harness_Test` ISA arms; `Cpu_Isa_Test` extended | Bit-exact gate PASS; vec_add ≥ 2×, fma ≥ 5× (conservative thresholds); independent build/fallback tests per ISA tier |
| Device self-calibration | New `test_device_calibration`: subgroup self-check true/false injection, Vulkan effective CU>1, CPU physical<logical cores, probe timeout fallback | Results match known hardware on each backend; disable/force-override switches work |
| Autotuning | `bench_autotune`: fixed kernel scanning configs vs default; result-table hit rate | Hot kernels never slower than default, typically ≥1.1× faster; zero extra overhead for non-hot |
| Transparent submission/auto graph | `test_auto_graph`: sequence replay correctness, address-change fallback, sync semantics; extend `bench_launch_floor` | Bit-identical results; launch tax clearly lower in low-batch decode |
| Full-form matrix engines | `test_mma_matrix`: FP16/BF16/INT8/TF32 (capability-gated) + scalar reference; `bench_gemm` per form | Consistent within numeric tolerance; documented fallback on unsupported devices; prefill gain measured on sm_80+ hardware |
| Pinned staging/async transfer | `bench_backends` H2D/D2H; extend `test_async_copy`; `Memory_Test` | Bandwidth ≥1.3× (where pinned is supported); no small-transfer regression; data consistent |
| Persistent compile cache | Two-process cold-start comparison; corrupt/mismatch fallback test | Second-start `compile_cold` near 0; fallback correct |
| CPU topology scheduling | `bench_launch_geometry` on physical-core/SMT/NUMA scenarios; `AB_Harness_Test` | Barrier-heavy kernels no slower than today, clearly faster at physical-core team size |
| Multi-device P2P | `MultiDevice_Test` + cross-device bandwidth benchmark | P2P bandwidth clearly above staged when available; automatic fallback otherwise |

All tests go into `ctest`; performance uses manual `bench_*` + A/B gates; docs (`PERFORMANCE.md`,
`DEVICES.md`, `BACKEND_STATUS.md`) are updated as mechanisms land.

---

## 5. Mechanism Traceability Matrix

> This part (formerly Volume II) is the **single source of truth** for tracking every optimization
> technique discovered in the research against agCompute's actual implementation status. It is
> complemented by §3–§4 (per-device headroom and framework-internal mechanisms) and §7–§8
> (industry survey and the `D:/bing/strata` reference analysis).
>
> **Central thesis**: AgCompute should remain a **mechanism provider** — it does not define concrete
> LLM kernels, but provides the cross-device / cross-platform mechanisms needed to define and run
> them. `D:/bing/Strata-gfx906` and `D:/bing/strata` are treated as large, real-world catalogs of
> *requests to a kernel framework*: every hardware optimization there maps to a concrete capability
> requirement (compile-time specialization, occupancy control, memory/pipeline primitives, numeric
> contracts, runtime dispatch, calibration). Techniques that belong to the kernel or inference-
> engine layer are tracked explicitly as `OUT OF SCOPE` with their agCompute enabling mechanism
> noted, so nothing discovered in the research is left without a disposition.
>
> Audit baseline: **2026-12-29**, against the local `D:/bing/agCompute` tree and
> `D:/bing/Strata-gfx906`; refreshed **2026-12-30** with the `D:/bing/strata` main repository
> (v0.2.46, commit `60ae5d102`) and the four-document merge.

### 5.1 Status Taxonomy and Traceability Rules

#### Status codes

| Code | Meaning | Definition (what must be true to assign it) |
|---|---|---|
| `IMPLEMENTED` | Implemented | The public API, portable primitive, or backend mechanism exists in `include/` or `src/`, has a concrete code location, and is covered by tests or benchmarks on at least one backend. |
| `PARTIAL` | Partially implemented | A foundation exists (internal config, one backend, host-only helper, or example kernel), but the general/public/cross-backend mechanism is missing or unverified. |
| `NOT IMPLEMENTED` | Not implemented | No mechanism in agCompute; tracked as a concrete gap with a minimum public mechanism and acceptance criteria. |
| `DEFERRED` | Deferred | Recognized requirement, intentionally not scheduled in the current phase (blocked by a prerequisite, reserved backend, or unavailable toolchain). |
| `OUT OF SCOPE` | Out of scope (not in agCompute's remit) | Belongs to the kernel, model, serving, distributed-training, or toolchain layer. agCompute does not implement the technique; the row still records the **enabling mechanism** agCompute must supply. |
| `VALIDATION PENDING` | Validation pending | Code exists but lacks target-architecture or cross-backend measurement evidence; validation is the remaining work. |

`Priority` is `P0` (foundation for expressing Strata-class kernels), `P1` (compute and tuning),
`P2` (ecosystem and heterogeneous orchestration), or `-` (not scheduled / out of scope).
`Gap` links to the fifteen framework-level gaps `G1`–`G15` defined in §6.1.

#### Traceability ID scheme

`OPT-<group><NN>` where group is `C` (compile-time/codegen), `O` (occupancy/launch),
`M` (memory/layout/pipeline), `P` (overlap/graph/dependency), `T` (tensor cores/ISA),
`Q` (quantization/numeric contract), `S` (runtime/residency/multi-device),
`A` (calibration/profiling/A-B), `I` (industry/engine-layer), `B` (backend infrastructure).
IDs are stable: never renumber an existing item; append new items to the appropriate group.

#### What each row must contain

Every researched optimization technique has exactly one row with: **source evidence** (file, marker,
or measured effect), **agCompute counterpart** (concrete code location or explicit absence),
**status**, **priority / gap**, and **acceptance & verification scope**. Status changes require the
protocol in §6.3.

### 5.2 Progress Dashboard

#### Status distribution (baseline 2026-12-29; updated 2027-01-01 with OPT-O12 / OPT-A04 landings)

| Status | Count | Share |
|---|---:|---:|
| `IMPLEMENTED` | 53 | 43.4% |
| `PARTIAL` | 20 | 16.4% |
| `NOT IMPLEMENTED` | 22 | 18.0% |
| `DEFERRED` | 2 | 1.6% |
| `OUT OF SCOPE` | 24 | 19.7% |
| `VALIDATION PENDING` | 1 | 0.8% |
| **Total tracked techniques** | **122** | 100% (rounded shares sum to 99.9%) |

> `IMPLEMENTED` includes one scoped status cell `IMPLEMENTED (CUDA only; ...)` (counted as
> implemented for its stated scope).

> Update log (all counts are generated from the §5.3 matrix):
> - 2026-12-30 (Volume III): the matrix had 112 rows (previous total 113 double-counted); the
>   per-device headroom research added 8 `NOT IMPLEMENTED` items (C11, C12, O12, O13, M14, T13,
>   A09, B19) and promoted B17 `P1` → `P0` → 120 rows.
> - 2026-12-30 (Strata main repo analysis, §8): **A07** reclassified `OUT OF SCOPE` →
>   `NOT IMPLEMENTED` (redefined as framework-internal device default-configuration profiles, the
>   mechanism is in remit); **O14** added (`NOT IMPLEMENTED`, per-operation optimization-tier
>   contract & variant selection); **B20** added (`PARTIAL`, device/driver-keyed errata guard
>   registry) → 122 rows. No existing ID renumbered.
> - Feature landings: C04, T04, O03, M04, M05, T09, O10, M08, B02, M09, O11, B18, P05 promoted
>   `PARTIAL`/`NOT IMPLEMENTED` → `IMPLEMENTED` (commits `9c46f17`, `fd2cd48`, `c3cf6a6`, `bb6ddad`,
>   `8776862`, `1f1de65`, `66ae1f6`, `29b6e70`, `8efd5ee`, `5b22971`, `da935db`, `96bdec1`);
>   O06 benchmark landed (`8a7da70`); C10, A06, M13, T10 refinements landed (§2.8, §6.3 log).
>   `ctest` 25/25–26/26 on 5 devices (CPU / CUDA GTX 1050 Ti / OpenCL UHD 630 / Vulkan ×2);
>   Linux M3 baseline 22/22 on 8 devices. Device inventory: `docs/DEVICES.md`.
> - 2027-01-01 (full recount from §5.3 after OPT-O12 / OPT-A04 landings, §2.8.15): **O12** and **A04**
>   `NOT IMPLEMENTED` → `IMPLEMENTED`. This recount also reconciles earlier landings that updated
>   §5.3 rows without refreshing this dashboard (A09, B13, C10, M13, O06, B19 refinements etc.):
>   122 rows, IMPLEMENTED 52, PARTIAL 21, NOT IMPLEMENTED 22, VALIDATION PENDING 1,
>   actionable backlog 44 (P0 18 / P1 21 / P2 5).
> - 2027-01-01 (OPT-O02 implementation, §2.8.15): **O02** `PARTIAL` → `IMPLEMENTED`
>   (append-only `min_blocks_per_cu`/`shared_carveout` compile-config fields, CUDA
>   `__launch_bounds__(max, min)` and CUDA/HIP preferred shared-memory carveout attributes,
>   profile-derived occupancy candidates behind the existing bit-exact + ≥3% gates, `ACE_SHARED`
>   literal capacity as a block-sweep guard, 15/17-field table compatibility): 122 rows,
>   IMPLEMENTED 53, PARTIAL 20, NOT IMPLEMENTED 22, VALIDATION PENDING 1, actionable backlog 43
>   (P0 17 / P1 21 / P2 5).
> - 2027-01-01 (OPT-C12 implementation, §2.8.15): **C12** `NOT IMPLEMENTED` → `IMPLEMENTED`
>   (device-agnostic `ACE_VEC_WIDTH` / `ACE_VEC_LOAD` / `ACE_VEC_STORE` across all five JIT/CPU
>   backends, `vector_width` compile config and `ACE_COMPILE_KNOB_VECTOR_WIDTH`, O12 search and
>   19th persisted column, 64-candidate arrays): 122 rows, IMPLEMENTED 54, PARTIAL 20,
>   NOT IMPLEMENTED 21, VALIDATION PENDING 1, actionable backlog 42 (P0 17 / P1 20 / P2 5).
> - 2026-12-30 (OPT-B17 implementation, §2.8.14): **B17** `NOT IMPLEMENTED` → `IMPLEMENTED`
>   (baseline + AVX2+FMA multiversioning, auto-vectorized 1D range path, MinGW `fmaf` fallback
>   fix, `CPU_ISA_Tiers_Test` + `AB_Harness_Test` bit-exact gates) → 122 rows, IMPLEMENTED 49,
>   NOT IMPLEMENTED 27, actionable backlog 47 (P0 19 / P1 23 / P2 5).

#### Distribution by layer

| Group | Theme | Total | Implemented | Partial | Not impl. | Deferred | Out of scope | Validation pending |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C | Compile-time specialization & codegen | 12 | 6 | 2 | 2 | 0 | 2 | 0 |
| O | Occupancy, launch floor & persistent grid | 14 | 8 | 2 | 3 | 0 | 0 | 1 |
| M | Memory hierarchy, layout & async pipeline | 14 | 11 | 2 | 1 | 0 | 0 | 0 |
| P | Inter-kernel overlap, graph & dependency | 6 | 3 | 1 | 2 | 0 | 0 | 0 |
| T | Tensor cores, ISA tiers & compute | 13 | 4 | 2 | 5 | 1 | 1 | 0 |
| Q | Quantization & numeric contract | 8 | 2 | 1 | 3 | 0 | 2 | 0 |
| S | Runtime scheduling, residency & multi-device | 10 | 5 | 2 | 1 | 0 | 2 | 0 |
| A | Calibration, profiling & A/B methodology | 9 | 4 | 1 | 3 | 0 | 1 | 0 |
| I | Industry & engine-layer algorithms | 16 | 0 | 0 | 0 | 0 | 16 | 0 |
| B | Backend infrastructure & runtime knobs | 20 | 11 | 6 | 2 | 1 | 0 | 0 |
| **Total** | | **122** | **53** | **20** | **22** | **2** | **24** | **1** |

#### Actionable backlog by priority (excluding `OUT OF SCOPE` / `DEFERRED`)

| Priority | Open items (`NOT IMPLEMENTED` + `PARTIAL` + `VALIDATION PENDING`) |
|---|---:|
| P0 | 18 |
| P1 | 21 |
| P2 | 5 |
| **Total open** | **44** |

> Backlog recount 2026-12-30: 45 after Volume III; the Strata main repo analysis adds three P1
> items (A07 reclassified, O14 new, B20 new) → 48 (P0 20, P1 23, P2 5); OPT-B17 landing
> removes one P0 → 47 (P0 19, P1 23, P2 5). Recount 2027-01-01 directly from §5.3 after
> OPT-O12 and OPT-A04 landings (§2.8.15), reconciling previously uncounted landings
> (A09, B13, C10, M13, O06, B19): 44 open (P0 18, P1 21, P2 5).

### 5.3 Master Traceability Matrix

#### Group C — Compile-time Specialization and Code Generation

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-C01 | Compile-time boolean/integer specialization (`if constexpr`, `template <bool>`) | Strata: 2058 `if constexpr` / 99 files, 184 `template <bool` / 59 files; `qsa_decode_attn.cu:attn_chunk_body<KV_MODE,LANE_CELL,QUERY_SWIZZLE,REDUCE12>` | `src/ace_compile_config.h`: internal `tile_size`, `unroll`, `fast_math` fields are in `ace_kernel_cache_key`; no arbitrary typed constants, not public | PARTIAL | P0 / G1 | `ace_kernel_specialize` or typed `const_expr[]` in config; distinct compiled artifacts per key verified by `test_specialization` |
| OPT-C02 | Explicit loop-unroll factors | Strata: 7562 `#pragma unroll` / 156 files | `include/ace.h:393-405` `ACE_LOOP_UNROLL` / `ACE_LOOP_UNROLL_N(n)`; internal `ace_compile_config_t.unroll` | IMPLEMENTED | - | Source-level unroll control available on all five backends; covered by `test_kernel.c` |
| OPT-C03 | Compile config included in JIT cache key | Strata relies on template instantiation partitions | `src/ace_backend_api.h:ace_kernel_cache_key` includes `dtype/dtype2/device-lib version/compile config`; `ace_kernel_set_config/get_config` in internal header | PARTIAL | P0 / G1 | Internally correct; promote stable fields to `include/ace.h` and add specialization cache-isolation test |
| OPT-C04 | JIT-time architecture guards (`__CUDA_ARCH__`, `__HIPCC__`, `ACE_ARCH_AT_LEAST`) | Strata: 949 `__HIPCC__` / 84 files, 506 `__CUDA_ARCH__` / 47 files | `ace_device_guards_prelude()` in `src/ace_backend_api.h` injects `ACE_DEVICE_ARCH_TIER`/`ACE_DEVICE_CAPS`/`ACE_WAVE_SIZE` + `ACE_ARCH_IS`/`ACE_ARCH_AT_LEAST`/`ACE_HAS_*` on all five backends; defaults in `include/ace.h` | IMPLEMENTED | P0 / G2 | `test_arch_guards` (8/8: tier/wave/caps probes vs host `ace_device_props` parity on CPU/CUDA/OpenCL/HIP/Vulkan) |
| OPT-C05 | 0-ULP exact tensor-core emulation with fixed reduction order | Strata: `q8_tc_exact.cuh`, `dense_wmma_exact_hip.cuh`, `moe_wmma_kq_exact_hip.cuh`; main repo `pcie_fetch_overlap.hpp` keeps PCIe-fetch/VRAM-hit overlap bit-exact (0 ULP) | None; requires `ACE_MATH_EXACT` contract (Q05) and tile MMA (T02) | OUT OF SCOPE | - / G10 | Kernel-layer numerical technique; ACE must supply exact/fast mode + reduction-order contract, not the kernel |
| OPT-C06 | ISA-specific numeric bit-tricks (zero-I2F `0x4B400000`, IQ4 LUT + `bfn` ESIMD decode) | Strata: `strata_ampere_i8.cuh`, `strata_pascal_dp4a.cuh`, `b70_xmx_esimd.dp.cpp:iq4_lut` | `k_f16_to_f32`/`k_bf16_to_f32` RNE conversions exist; no target-ISA constant injection | OUT OF SCOPE | - / G2/G8 | Kernel-authoring detail; ACE supplies arch guards (C04) and capability flags (T04) |
| OPT-C07 | Conditional `__restrict__` for alias/load-hoisting control (`STRATA_PDL_RESTRICT`) | Strata: `include/strata/kernels/pdl.hpp` removes `__restrict__` on sm_70+ activations, keeps it on Pascal | Generated kernel signatures have no aliasing contract; only `ACE_ARG_BUFFER` size metadata | NOT IMPLEMENTED | P0 / G10 | Opt-in aliasing/restrict hint in config, included in cache key; parity test on exact mode |
| OPT-C08 | Auto `__launch_bounds__` derived from launch thread count with 2 wave/SIMD occupancy floor (gfx906 VGPR spill avoidance) | Strata: `verify_kernels.cu:486` `GDN_COMMIT_HI` 64 VGPR/72 spills → 138 VGPR/0 spills, 116.8→119.5 tok/s; main repo per-arch tables keep the relaxed bound for gfx906 | `src/hip/hip_kernel.c` auto-generates `__launch_bounds__` when `max_threads <= 0`, raising small-block bounds to at least `8 * warp_size` (2 wave/SIMD) so VGPR inflation cannot halve occupancy; CUDA uses `ace_compile_config_t.max_threads` | IMPLEMENTED | - / G3 | Documented and tested across wave32/wave64 devices; add `test_wave64` resource-usage check |
| OPT-C09 | Register cap / optimization-level knobs (`--maxrregcount`, HIP `-O3`) | Strata: `-O3` gfx906 build, explicit VGPR budget; main repo `STRATA_SYCL_SPIN_MAX`-style bounded knobs | `src/ace_compile_config.h`: `max_regs` (CUDA), `opt_level` (HIP `-O3`), both in cache key; internal header only | PARTIAL | P0 / G3 | Expose publicly and validate on HIP wave32/wave64; see O02 |
| OPT-C10 | Compiler codegen / ISA spill regression reporting | Strata: `tree_verify_kernels.cu` 0 stack spills, 0 odd-UR LDGSTS quality gate | `src/cuda/cuda_kernel.c`: opt-in `ACE_JIT_REPORT=1` queries `cuFuncGetAttribute` (`NUM_REGS`/`LOCAL_SIZE_BYTES`/`SHARED_SIZE_BYTES`) after NVRTC compile and caches regs/local spills in `cuda_kernel_t`; no equivalent counter on HIP/OpenCL/Vulkan | IMPLEMENTED | - / G3 | `ACE_JIT_REPORT=1 bench_backends CUDA` verified on sm_61 (`bb_gemm_tile` regs=64 local=0 shared=8192); `ctest` 25/25 |
| OPT-C11 | Persistent cross-process compiled-artifact cache (NVRTC cubin/PTX, hipRTC, OpenCL program binary, Vulkan SPIR-V + `VkPipelineCache`) | §4.3; industry: cold compile is 65 ms CUDA / 409 ms OpenCL locally, repeated per process; Strata main ships prebuilt engine packages + per-arch calibration tables precisely because per-process compile is a distribution cost | IMPLEMENTED for CUDA PTX, HIP code object, OpenCL program binary and Vulkan SPIR-V: shared core cache (`src/core/engine_cache.c`: 128-bit content key, integrity hash header, atomic temp+rename, 256 MB/4096-entry LRU, `ACE_CACHE=0`/`ACE_CACHE_DIR`/`ACE_DEBUG_CACHE` internal env only), keys cover final generated source + all compile options + device/arch/driver version + framework version; corrupt/mismatch or load failure falls back to recompile. `VkPipelineCache` binary not yet persisted (shader module from cached SPIR-V already skips shaderc) | IMPLEMENTED | P1 / G15 | Measured on local host (process cold → warm first invoke): CUDA 27.4→1.4 ms, HIP 167.6→15.6 ms, OpenCL 31.0→2.0 ms, Vulkan (NVIDIA) 64.2→1.6 ms; `tests/test_compile_cache.c` (`Compile_Cache_Test`) covers cold store / warm hit across processes / corrupt fallback / `ACE_CACHE=0` / distinct-kernel key isolation on all available JIT devices |
| OPT-C12 | Device-derived vector-width / ILP polymorphism for scalar kernel sources | §3.3/§3.7/§4.6; CPU 1D range kernels now auto-vectorize via OPT-B17 (`include/ace.h:_ACE_CPU_RANGE_BODY`), but still one logical element per logical thread; GPU/OpenCL vector loads require manual `k_vload4*`; Strata main hand-writes per-ISA lanes (`nvfp4_avx512.cpp` 512-bit `vpdpbusd`, `nvfp4_avx2.cpp`) — ACE should generate the lane mapping from scalar kernels instead of requiring per-ISA kernels | Device-agnostic `ACE_VEC_WIDTH` / `ACE_VEC_LOAD` / `ACE_VEC_STORE` DSL (`include/ace.h`, CUDA/HIP `ACE_GPU_VECTOR_PREFIX`, OpenCL `OCL_VECTOR_PREFIX`, Vulkan GLSL prefix): one portable source expresses per-thread vector lanes; GPU/OpenCL lower to native aligned `float2`/`float4` (`vload2`/`vload4`) with scalar bounds-checked fallback, CPU/CUDA/HIP also covered by B17 compiler auto-vectorization. `ace_compile_config_t.vector_width` + `ACE_COMPILE_KNOB_VECTOR_WIDTH` (CUDA/HIP/OpenCL/Vulkan) + `ace_kernel_cache_key` + O12 search ({2,4}, baseline 1) + 19th persisted table column; bit-exact + ≥3% gain gates. No automatic lane inference from arbitrary unannotated scalar sources or `__restrict__` hints (C07) | IMPLEMENTED | P1 / G14 | `Autotune_Unit_Test` (`vector_candidates`, `vector_candidate_bitexact`: 8 devices, all vector variants compile, launch and are bit-exact vs scalar), `Portability_Test` (`compile_config_api`, `config_variants` with `vector_width=4`), `bench_autotune` `vec_scale` A/B; parity verified on CPU/CUDA/OpenCL/Vulkan ×4/HIP (Metal/Windows untested) |

#### Group O — Occupancy, Launch Floor and Persistent Grid

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-O01 | Dynamic shared memory > 48 KB opt-in | Strata: `cudaFuncSetAttribute` 155 hits / 26 files | Device-agnostic `ACE_SHARED_DYN(type, name, count)` DSL (`include/ace.h`, CUDA/HIP `ACE_GPU_VECTOR_PREFIX`, OpenCL `OCL_VECTOR_PREFIX`, Vulkan GLSL prefix + `hoist_shared_decls` global hoisting, CPU `ace_cpu_shared_alloc`): one portable source, size carried by `ace_launch_config_t.shared_mem` (also `kernel_def.shared_mem`, included in `ace_kernel_cache_key` and per-backend persistent compile-cache keys, e.g. `ACE_DYN_SHARED_BYTES` / `ACE_DYN_SHARED_ELEMS`). CUDA/HIP lower to `extern __shared__` and auto-call `cu/hipFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES / hipFuncAttributeMaxDynamicSharedMemorySize)` when `shared_mem > 48 KB`; shared/L1 carveout preference via `ace_compile_config_t.shared_carveout` (`CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT` / `hipFuncAttributePreferredSharedMemoryCarveout`, applied once per compiled kernel, O12 candidate for block kernels behind bit-exact + ≥3% gates). OpenCL/Vulkan lower to launch-sized `__local` / `shared` arrays; CPU maps to the shared buffer. No caller-visible device/backend differences or public tuning API | IMPLEMENTED | P0 / G3 | `tests/test_dynamic_smem.c` (`Dynamic_Smem_Test`, C++ so CPU `ACE_KERNEL` entry exists) exercises 8 KB / 16 KB / 8 KB-again / 64 KB / 64 KB + carveout=100 round-trip: 32 passed, 0 failed, 8 skipped (skips are devices whose opt-in/per-CU shared limit < 64 KB). Verified on CPU, CUDA (RTX A3000, 64 KB opt-in + carveout), HIP (gfx906, 64 KB opt-in + carveout), OpenCL (NVIDIA CUDA platform) and Vulkan (Intel ARL / RADV VEGA20 / NVIDIA / llvmpipe); full `ctest` 42/42. Metal/Windows untested |
| OPT-O02 | Occupancy + register budget planning (`min_blocks_per_cu`, `shared_carveout`) | Strata: `__launch_bounds__` 683 hits / 85 files; `compute_safe_persistent_grid` in `rdna3_wddm_guard.hpp`; main repo `arch_defaults` per-card tables | `src/ace_compile_config.h`: append-only `min_blocks_per_cu` (CUDA emits second `__launch_bounds__` argument; profile-derived candidates 2 and `min(threads_per_cu/block, 8)`) and `shared_carveout` (CUDA/HIP function attribute, applied once per cached kernel; candidate 100 for block kernels), both default 0 = prior behavior, included in `ace_kernel_cache_key`, autotune candidates/table (17-field rows, backward-compatible 15-field parse); CUDA/HIP keep auto `max_threads` launch bounds; O12 gates select adoption | IMPLEMENTED | P0 / G3 | `Autotune_Unit_Test` (48 checks across CPU/CUDA/OpenCL/Vulkan ×4/HIP) verifies config roundtrip, candidate knobs restricted to `compile_knobs`, min-block/carveout values, bit-exact compile+run of every generated candidate including `ACE_SHARED(64)`-guarded block sweeps, and old 15-field table compatibility via table test; `bench_autotune` CUDA 1.463× / HIP 1.618× hot reduction, simple kernels correctly keep defaults when occupancy candidates are not faster |
| OPT-O03 | Persistent grid / grid-stride workgroups with device-derived sizing | Strata: `Q8P_PERSIST_GRID=640` in `native_mmvq.cu:3896`; `megakernel_gdn.cu` | `ace_device_suggest_grid()` in `src/core/engine_device.c`: `compute_units × ceil(max_threads_per_cu/block)`, conservative fallback 1 on unknown metadata, raised to the calibrated effective-parallelism bound (`OPT-A09`, §2.8.16) when available; declared in `include/ace.h` | IMPLEMENTED | P0 / G3 | `test_perf_primitives` `persistent_grid` (grid-stride coverage exactly-once, block=0 fallback parity) on all available backends; Vulkan placeholder `compute_units=1` under-subscription corrected internally by the A09 calibration probe; grid-stride kernels referencing `NBLOCKS`/`GRID_X` additionally get O12 persistent-grid candidates starting from `suggest_grid()` (18th `grid` column, clamped to the full grid; CUDA/OpenCL 1.14–1.15× on `bench_autotune grid_stride`) |
| OPT-O04 | Bounded device-side grid barrier / TDR-safe spin budget | Strata: `rdna3_spin_budget_ticks` 150 ms WDDM / 1500 ms Linux, `wall_clock64()` sampled every 256 iterations, `mapped_stall`; main repo SYCL `STRATA_SYCL_SPIN_MAX=2000000` bounded spins | `BARRIER()` is block-level only; `k_clock_ns()` exists (CPU `ace_cpu_clock_ns`, GPU clock64); no grid barrier or spin budget | NOT IMPLEMENTED | P0 / G4 | `k_grid_barrier()` + `k_spin_budget_ns()` with stall reporting; WDDM-safe budget test on HIP |
| OPT-O05 | Device wall-clock / timing primitive | Strata: `wall_clock64()` | `k_clock_ns()` in `include/ace.h` mapped on CPU/CUDA/HIP/OpenCL/Vulkan | IMPLEMENTED | - | Portable primitive with documented units; `test_kernel.c` |
| OPT-O06 | Launch-floor reduction via graph / batched async submission | Strata ACE A/B: 3.7 µs/call sync tax; agCompute `bench_backends`: CUDA 12.46 µs async vs CPU 0.10 µs | `tests/bench_launch_floor.c` exercises N×sync vs batch-32 async+single `ace_stream_sync` vs graph capture/replay on all 8 local devices; measured batch-mode floor: CUDA 1.61 / OpenCL 1.69 / HIP 2.27 µs/call (Ultra 7 265K + RTX A3000 + gfx906) | IMPLEMENTED | P0 ; 2026-12-31: Vulkan adaptive fence wait (`vk_wait_fence_fast`: bounded `vkGetFenceStatus` spin then blocking fallback) cuts sync launch on NVIDIA 34.5→21.8 µs (1.58×), RADV 37.0→31.9 µs, event round-trip NVIDIA 26.0→17.9 µs, launch_async 1.56→0.97 µs; small kernels avoid driver sleep/wake latency while long waits fall back to blocking | `bench_launch_floor` (commit `8a7da70`): CUDA/OpenCL meet the ≤2 µs/call batch-mode acceptance; small-graph (32 noop nodes) replay is slower than batched submit (instance/upload cost not amortized) — decode-window-scale (hundreds of nodes) graph validation is tracked under O13 |
| OPT-O07 | Kernel-argument value caching | Strata: `HIP_FORCE_DEV_KERNARG=1` | OpenCL scalar-arg value cache (pointer args excluded); no CUDA/HIP kernarg pooling knob | PARTIAL | P0 | Extend argument caching where safe; measure per-call host overhead before/after |
| OPT-O08 | Synchronous launch narrowed to default stream | Strata: sync launch tax analysis | CUDA/HIP sync path uses `cu/hipStreamSynchronize` on default stream only; `cuCtxSynchronize` removed | IMPLEMENTED | - | `bench_backends` launch_sync column; no cross-stream stalls |
| OPT-O09 | Codegen fragility guard against loop-shape rewrites | Strata: `native_mmvq.cu:3991` loop shape alone 10.1 µs/439 GB/s vs 45.8 µs/97 GB/s (4.5×) | No ISA/timing gate for JIT template refactors | VALIDATION PENDING | P1 / G3 | Add `bench_codegen_parity` with ISA/timing regression gate before merging JIT template changes |
| OPT-O10 | Internal launch-geometry auto-tuning in the invoke path (no caller device branching) | §7.5.2; CPU 8-core block barrier storm at `block=256` | `ace_device_auto_launch_1d()` in `src/core/engine_device.c` + `ace_kernel_needs_block()` cached per template: GPU keeps 256; software-SIMT block kernels converge to power-of-two `[4,64]` at ~half `compute_units`; explicit `ace_launch_config_t` always wins | IMPLEMENTED | P0 / G3 | `test_launch_geometry` + `bench_launch_geometry` A/B: CPU auto 4.6–5.1 vs fixed256 43–47 ms/launch (~9× with OPT-B18; 2.69× before B18), CUDA 0.048 vs 0.047, Vulkan 0.288 vs 0.321 (1.11×) |
| OPT-O11 | Backend-internal descriptor caching + stream batching to cut the launch floor | Windows Vulkan `bench_launch_floor`: ~201–204 µs/call async from per-launch command buffer submit + `vkUpdateDescriptorSets` | `vk_cached_kernel_t.last_buffers/desc_valid` + `vk_stream_flush`/`vk_stream_sync` in `src/vulkan/vulkan_kernel.c` & `vulkan_runtime_ext.c`: update descriptors only when `VkBuffer` bindings change, accumulate up to 32 dispatches per `vkQueueSubmit`; flush+wait before descriptor mutation or pipeline rebuild; caller API unchanged | IMPLEMENTED | P0 | `bench_launch_floor` Windows: Vulkan async 201.44→5.02 µs/call (GTX 960M, 40×), 204.00→13.23 µs/call (Intel HD 530, 15×); full `ctest` 25/25 |
| OPT-O12 | Internal per-kernel launch/compile-config autotuner (block, grid, unroll, tile, vector width; hotspot-triggered, cached per kernel×device×shape) | §4.2; industry: CUTLASS/Triton autotune, vLLM V1 autotune; local launch-geometry only picks block for block kernels, non-block fixed 256; Strata main `MMVQ_IL_TABLE`: offline calibrated table keyed by `(quant type, token count 2–4/5–8, row class)` with `--emit-table` / `mmvq_il_parity --bench` calibration, a non-zero entry requires ≥3% measured gain, otherwise plain-kernel fallback | `src/core/engine_autotune.c` / `.h` (`ace_autotune_resolve` hooked into auto-geometry branches of `engine_kernel.c`): 默认开启（`ACE_AUTOTUNE=0` 可关闭），hotspot-triggered (`ACE_AUTOTUNE_HOT`), internal `ace_device_profile_t` (`src/core/engine_device.c`) drives wave-aligned block candidates plus compile-config variants restricted to `ace_backend_ops_t.compile_knobs` (CUDA: tile/unroll/fast-math/max_threads/max_regs; HIP: tile/unroll/fast-math/max_threads/opt_level; OpenCL/Vulkan: tile/unroll/fast-math; CPU none), private-buffer session on dedicated internal stream with event bracketing and min-of-batches timing, bit-exact + ≥3% gain + back-to-back confirmation gates, negative-result caching, atomic persistence and version-guarded seed tables; also static `ace_device_props` per-device cache in `engine_device.c` (443.9→0.34 µs on CUDA); persistent-grid dimension (grid-stride kernels referencing `NBLOCKS`/`GRID_X`, candidate grid = calibrated-saturation `suggest_grid` ×1/×2/×4 below full grid, persisted as 18th column with 15/17-field legacy compatibility), device-derived `ACE_VEC_WIDTH` vector-width candidates ({2,4}, 19th column with 15/17/18-field legacy parsing, OPT-C12), 64-candidate arrays and measurement-session default-stream-copy sync are landed | IMPLEMENTED | P0 / G13 | Never alters host-only `ace_kernel_profile_set` (test asserts profile callbacks == real invokes); results keyed by kernel/dtype/dtype2/device guard/shape bucket and optionally persisted; seed entries require both bit-exact and ≥3% gain (stricter than minimum) and fall back on guard/hash mismatch; `bench_autotune` M3 hot reduction **1.45× CUDA**, **1.50–1.63× HIP**, **1.11× OpenCL**, cold resolve **120–134 ns** and cold auto-launch delta **~0.5 µs** (`ACE_AUTOTUNE=0` adds one cached flag check); `ACE_TILE`/`ACE_UNROLL` parameterized kernels get compile-config-only tuning on explicit-block and 2D/3D launches (geometry untouched, flagged geometry cache key, same gates/persistence); occupancy/carveout candidates (`min_blocks_per_cu`/`shared_carveout`) added for CUDA/HIP, `ACE_TILE`/`ACE_UNROLL` variants pruned to kernels that reference the macro, and block sweeps capped by `ACE_SHARED` literal capacity; `Autotune_Unit_Test` / `Autotune_Online_Test` cover profile normalization, backend-knob restriction, tunable-macro detection, shared-cap safety, explicit-block compile tuning, grid-stride candidate generation/bitexactness/persistence and cross-instance guard-cache reuse; full `ctest` 41/41 on M3 (§2.8.15) |
| OPT-O13 | Transparent submission batching / automatic graph capture of repeated launch sequences | §3.4/§4.4; vLLM `FULL_AND_PIECEWISE` +43–52% throughput; H100 launch 2.37 µs vs graph ~1.3 µs; decode 27–330 launches/token; Strata main `graph.hpp`: `CapturedGraph`/`GraphRegistry` captured per `(layer_type, n_tokens)`; three measured laws — wait must poll the driver per event (not memory spin), replay re-reads input buffers but **not** kernel parameters (per-step varying values must be device-buffer data), fixed addresses are the caller's obligation; each driver call 10–22 µs; full-graph startup ≈ +15% | Vulkan has internal 32-dispatch batching (O11); CUDA/HIP/OpenCL submit per call; `ace_graph_*` is manual only (P02), 32-node graph slower than batched submit (O06) | NOT IMPLEMENTED | P0 / G15 | Merge async submissions per stream on all backends; auto-graph mode with documented stable-address contract, device-buffer-only parameter rule, event-poll completion and fallback on address/shape/parameter change; synchronous API semantics unchanged by default; `test_auto_graph` bit-identical outputs and re-capture on changed scalar arg |
| OPT-O14 | Per-operation optimization-tier contract and variant selection (`portable` / `family` / `device` tiers; value-type capability query; no backend runtime headers) | Strata main `backends/provider.hpp`: `BackendKind`, `OptimizationTier{portable,family,device}`, `OperationKind`, `OperationSupport{kind,supported,max_tier,max_quality,supports_hybrid}`, `ProviderContract` (value type, no virtuals/heap), `BackendProfile{execution::DeviceCapabilities, policy_code, graph_threads, shared_per_block, emulated, max_tier, Nvfp4Capabilities}`; `execution/capabilities.hpp`: `DeviceLimits{processors, warps_per_processor, shared_per_processor, shared_per_block, l2_bytes, memory_bytes, graph_threads}` with **0 = unknown, never infinite**, `allocatable(free, reserve)` | `ACE_DEVICE_CAP_*` bitmask + `ace_device_props_t` (T04/S03) and per-kernel compile config, but no tier/support query and no variant registry; capability gaps are silent (`compute_units=1` treated as fact) | NOT IMPLEMENTED | P1 / G13 | Internal `ace_kernel_tier_t` (portable/family/device) + query of max supported tier per kernel/op and device; variant selection uses it with documented fallback; unknown values represented as 0 and never fed into sizing math; tests verify tier monotonicity, fallback and host/device parity |
#### Group M — Memory Hierarchy, Layout and Async Pipeline

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-M01 | Unified buffer argument & `sizes` contract (`ACE_ARG_BUFFER` = 0, positive = scalar bytes) | Strata has per-kernel custom signatures | `include/ace.h`, `include/ace_runtime.h`: `const size_t*` unified across all launch/invoke/gateway entries | IMPLEMENTED | - | `test_api.c`, `test_kernel.c`, `test_runtime.c` |
| OPT-M02 | 128-bit vector load/store primitives | Strata: `uint4`/`float4` aligned streams | `k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`, `k_vload4f_a`, `k_vdot4_i8` across five backends | IMPLEMENTED | - | `bench_vec_gemv.c`, `test_portability.c` |
| OPT-M03 | Read-only / non-coherent load path | Strata: `__ldg` 735 hits / 57 files | `k_ldg` maps to `__ldg` on CUDA/HIP, direct load elsewhere | IMPLEMENTED | - | `docs/BACKEND_STATUS.md` primitive matrix |
| OPT-M04 | Non-temporal streaming weight loads (`__ldcs`, `__builtin_nontemporal_load`) | Strata: `native_mmvq.cu` plane repack gives 10.1 µs / 439 GB/s | `k_nt_load`/`k_prefetch` in `src/ace_gpu_primitives.h` (CUDA `__ldcs` + PTX `prefetch.global.L2`; documented no-op/plain-load degradation elsewhere); CPU `ace::cpu` twins in `include/ace.h` | IMPLEMENTED | P1 / G2/G5 | `test_perf_primitives` `nt_load_probe` (value parity vs `k_ldg`, prefetch smoke) on all available backends |
| OPT-M05 | XOR swizzle / bank-conflict padding helpers | Strata: `qsa_decode_attn.cu:2265` 2-way→1-way LDS.128; `dense_fp4_tc.cu` `W_STRIDE=48` | `k_swizzle_xor`/`k_lds_pad` shared prelude (`src/ace_backend_api.h`) + `ace::cpu` twins; GLSL-compatible pure-int bit ops | IMPLEMENTED | P0 / G7 | `test_perf_primitives` `layout_parity` (XOR-fold bijection on [0,32), padding linear arithmetic) on all available backends |
| OPT-M06 | Layout descriptors (stride, alignment, swizzle, plane layout, block scale) | Strata: Q8P `qs`+`d` planes, FP4/FP8 block scales | `ace_quant_layout_t` (4 uint32 fields) covers logical↔byte counting only | PARTIAL | P0 / G7 | Extend to `ace_layout_t` metadata usable at host + compile-time specialization key |
| OPT-M07 | Lossless plane repack for quantized weights (Q8_PACKED) | Strata: `native_mmvq.cu:3863` bitwise identical repack; ACE A/B Q8_0 GEMV 1.1–1.6× gap after small-M LDS; main repo `STRATA_Q8_INPLACE=1` zero-VRAM in-place repack 5,433→5,923 slots, decode 121.2→128.3 tok/s | `include/ace_qwen4_kernels.h` contains Q8_PACKED GEMV kernels; `tests/bench_gemv_quant.c` | PARTIAL | P0 / G7 | Kernel examples exist; promote layout/repack into reusable mechanism and verify bitwise parity |
| OPT-M08 | Async global→shared copy + commit/wait, double buffering | Strata: `cp.async` 325 hits / 32 files; `dense_q6k_cpasync.cuh` `cp.async.cg` + commit/wait 0 | `ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT` in `include/ace.h` (array base + element offsets, no C pointer arithmetic): CUDA/HIP `src/ace_gpu_primitives.h` `cp.async.cg/ca` on sm_80+ with documented scalar fallback, OpenCL `async_work_group_copy`, Vulkan/CPU work-group distributed scalar copy + barrier; `test_async_copy` 12 cases (FLOAT32/16/BF16 × sizes × unaligned offsets) | IMPLEMENTED | P0 / G5 | `test_async_copy` PASS on CPU/CUDA/OpenCL/Vulkan ×2 (5 devices); CUDA sm_80+ `cp.async` path and HIP code-level aligned but not locally executed (local CUDA is sm_50, no ROCm); double-buffered pipeline kernel (`test_pipeline`) PASS on 5 devices |
| OPT-M09 | Internal device buffer reuse pool (no public API) | Strata: `gemm_mxfp8.cuh` single-slab VRAM bump allocator, 0 `cudaMalloc` during prefill; main repo `device.hpp` `DeviceArena` single `cudaMalloc` bump arena (no free) | `src/core/engine_memory.c` `ace_buf_pool_take/put`: best-fit reuse of regular `ace_buffer_alloc/free` native buffers (128 entries, ≤16 MB each, ≤64 MB/device, `ACE_BUFFER_POOL=0` A/B switch); Managed/Async/Wrap semantics unchanged; flushed on device release / `ace_cleanup` | IMPLEMENTED | P1 / G12 | `test_buffer_pool` + `bench_buffer_pool`: repeated alloc/free CUDA/Vulkan ~500–600 µs → ~0.1–0.2 µs; OpenCL ~2.2 → ~0.12 µs; CPU ~1.05/31.5 → ~0.11 µs; 5 devices PASS |
| OPT-M10 | Reusable pinned host staging buffer | Strata: `AMD_HIP_PERFORMANCE.md` reusable pinned staging for HIP expert uploads | Reusable host staging buffer in engine; CPU→CUDA 16 MB copy 1.69→4.17 GB/s | IMPLEMENTED | - | §2.5 and §2.7 H2D baseline |
| OPT-M11 | Managed allocation and prefetch hints | Strata: pinned + cgroup-aware host RAM mirror | `ace_buffer_alloc_managed`, `ace_buffer_prefetch` | IMPLEMENTED | - | `test_memory.c`, `test_multidevice.c` |
| OPT-M12 | Native memory handle export / import + ownership release | Strata: cross-process helper buffers | `ace_buffer_export_mem_handle`, `ace_buffer_release_mem_handle`, `ace_buffer_import_mem_handle`, `ace_buffer_release_mapped_ptr` | IMPLEMENTED (CUDA only; other backends return `NOT_SUPPORTED` per `ace_runtime_caps`) | - | `test_api.c` ownership assertions; `Runtime_Test` `runtime_caps_contract`; CUDA/HIP/OpenCL/Vulkan mapping |
| OPT-M13 | Device-local allocation with transparent staging (discrete GPU VRAM vs host-visible memory) | Strata/industry: discrete GPUs must keep buffers in VRAM; host-visible mapped memory caps bandwidth at PCIe speed | `src/vulkan/vulkan_memory.c`: allocator prefers `DEVICE_LOCAL` (with `HOST_VISIBLE`+`HOST_COHERENT`, ideally `HOST_CACHED` on integrated; otherwise unmapped device-local on discrete), host transfers via reusable per-device staging buffer + `vkCmdCopyBuffer` (`vkCmdFillBuffer` for aligned memsets), cached-staging readback for write-combined mappings, direct `vkCmdCopyBuffer` D2D; reusable pooled one-shot command buffer with atomic busy flag; `vk_copy_async` delegates to `vk_mem_copy`; backend-internal, no API change; 2026-12-31 refinement: staging memory selection prefers cached non-coherent host-visible (`HOST_VISIBLE|HOST_CACHED`) with `vkFlushMappedMemoryRanges`/`vkInvalidateMappedMemoryRanges` around copies when coherent+cached absent, and device/managed buffers only pick host-visible device-local heaps at least half the largest local heap (avoids allocating into a small BAR window); managed selection follows the same order | IMPLEMENTED | P0 / G3; 2026-12-31 local 4 Vulkan devices: Intel ARL `d2h` 0.18→8.31 GB/s (46×), `d2d` 6.31→21.23 GB/s; NVIDIA A3000 `d2d` 83→95 GB/s, `memset` 22.6→176.7 GB/s (buffers now in full 12 GB VRAM heap instead of 256 MB mapped window; `h2d` 5.68→4.59 from staged copy tradeoff), RADV/llvmpipe unchanged; `Memory_Test`/`Async_Copy_Test`/`Pipeline_Test`/`Native_Interop_Test` pass. | M1 `bench_backends VULKAN` GTX 1050 Ti: `vec_add` 11.67→80.82 GB/s (6.9×), `gemm_fp32` 77.8→870.7 GFLOPS (11.2×), `d2d` 0.05→41.0 GB/s, `d2h` 0.04→3.75 GB/s; Intel UHD 630 no regression (17.20 GB/s / 51.25 GFLOPS); `ctest` 25/25, wall 125.4 s |
| OPT-M14 | Internal pinned host staging + async DMA for blocking host transfers (CUDA/OpenCL/Vulkan/HIP) | §3.4/§3.6/§4.5; industry: pageable blocking copies cap H2D at ~6–8 GB/s and cannot overlap; pinned staging reaches ~12 GB/s PCIe3 x16; Strata main `dma_batch.hpp` (`cudaMemcpyBatchAsync`, `STRATA_DMA_BATCH=0/1/2`, Windows alias cache, >128 fallback): 16×2 MiB submit latency 0.0936→0.0162 ms (−82.7%) but total transfer only −1.3% and no stable model-level gain → default off (negative result: submission-latency gains ≠ end-to-end) | `cuda_mem_write/read` use synchronous `cuMemcpyHtoD/DtoH` (`src/cuda/cuda_memory.c`); OpenCL uses `CL_TRUE` blocking enqueue (`src/opencl/opencl_memory.c`); Vulkan staging copies submit+wait idle per copy (`src/vulkan/vulkan_memory.c:262`); public `ace_host_alloc` pinned API exists but internal transfers do not use it | NOT IMPLEMENTED | P1 / G12 | Pinned staging reuse (existing thread-local `ace_host_staging` + backend pinned alloc) with async copy on stream, sync at API end; chunk large transfers to bound temp memory; `bench_backends` H2D/D2H ≥1.3× where pinned is supported; small-transfer and correctness regression tests; batched-DMA submission is an optional sub-optimisation validated on end-to-end tok/s, not just submit latency |

#### Group P — Inter-Kernel Overlap, Graph Capture and Dependency

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-P01 | Programmatic Dependent Launch (PDL) `wait` / `trigger` + launch attribute | Strata: `pdl_`/`griddepcontrol` 318 hits / 24 files; `pdl.hpp` wait-before-trigger, kernel→kernel graph-edge legality; §3.4: B200 single-request decode only +2–3%, vanishes at concurrency ≥16 | None | NOT IMPLEMENTED | P0 / G6 | `ACE_PDL_WAIT()`/`ACE_PDL_TRIGGER()` + `ACE_LAUNCH_PDL` with documented aliasing constraints and graph-edge validation; no-op fallback elsewhere |
| OPT-P02 | Graph capture / instantiation / launch on CUDA & HIP | Strata: `cudaGraph` 359 hits / 22 files; main repo `graph.hpp` `CapturedGraph`/`GraphRegistry` keyed by `(layer_type, n_tokens)`, capture of 0 nodes is an error, replay re-reads input buffers but not kernel parameters | `ace_graph_begin_capture/end_capture/instantiate/launch/upload/destroy` on CUDA/HIP | IMPLEMENTED | - / P0 | `test_runtime.c`, `test_gateway.c`; benchmark decode-window capture (see O06/O13) |
| OPT-P03 | Per-kernel graph-capture compatibility metadata | Strata: PDL only between kernel nodes, never after memcpy/memset/host func/event | No kernel metadata for capture legality | NOT IMPLEMENTED | P1 / G6 | Kernel capability flags validated at graph edge construction; `test_graph_legality` |
| OPT-P04 | Device-side stream wait value (`ace_stream_wait_value32`) | Strata: atomic sequence counters / device doorbell; main repo SYCL stager uses page-locked sequence-number polling instead of queue events | CUDA and HIP only; CPU/OpenCL/Vulkan return `ACE_ERROR_NOT_SUPPORTED` | PARTIAL | P2 / G6 | Portable doorbell/dependency token abstraction across CUDA semaphore, HSA signal, Vulkan timeline semaphore, OpenCL marker, CPU atomic |
| OPT-P05 | Stream-host callback (`ace_stream_launch_host_func`) | Strata: async helper protocol | Implemented on all five backends; `src/vulkan/vulkan_runtime_ext.c:vk_stream_launch_host_func` flushes+waits prior stream work then invokes the callback on the host thread (stricter host-ordered semantics than CUDA/OpenCL async callbacks, no extra thread, caller API unchanged) | IMPLEMENTED | P1 | `test_runtime.c:stream_host_func` PASS on CPU/CUDA/OpenCL/Vulkan ×2 (5 devices): callback fires after preceding async kernel and buffer contents are correct |
| OPT-P06 | Stream priorities and event-based cross-stream sync | Strata: hot/cold/PLE stream roles | `ace_stream_create_with_priority`, `ace_event_*`, `ace_stream_wait_event` | IMPLEMENTED | - | `test_runtime.c`, `test_multidevice.c` |

#### Group T — Tensor Cores, ISA Tiers and Compute

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-T01 | Fixed FP16 16×32×16 MMA tile primitive | Strata: `wmma`/`WMMA` 1250+467 hits / 47 files; `mma.sync` 114 hits / 33 files | `k_mma_f16_16x32x16` (CUDA sm_80+ `mma.sync.m16n8k16`, portable fallback) | IMPLEMENTED | - / G8 | `test_portability.c`, `bench_gemm.c` |
| OPT-T02 | Parameterized tile-level MMA `(M,N,K,A,B,C,Scale)` | Strata: `q8_tc_exact.cuh`, `dense_fp4_tc.cu`, `dense_wmma_exact_hip.cuh`; §3.4/§3.5: FA3 TMA+WGMMA 1.5–2×; Vulkan coopmat prefill 1.8–4.0× over scalar, NV coopmat2 ~2× over coopmat1; decode unchanged; Strata main treats bit-changing matrix switches (`PF_GEMM`, `PF_FUSED`, `HIP_WMMA`) as opt-in or KL-gated | Single fixed FP16 tile only | NOT IMPLEMENTED | P1 / G8 | `k_mma_tile<M,N,K,A,B,C,Scale>()` or `ace_mma_query(dev,spec)` + documented fallback/rounding; tensor-core parity tests; bit-changing variants opt-in or gated per Q05 |
| OPT-T03 | Packed INT8 dot product (`__dp4a` / `sdot4` / scalar) | Strata: `dp4a` 861 hits / 39 files, `sdot4` 31 hits | `k_dot4_i8` mapped across five backends | IMPLEMENTED | - | `docs/BACKEND_STATUS.md`, `bench_gemm.c` |
| OPT-T04 | Matrix-instruction capability discovery (`ACE_HAS_MMA_*`, DP4A/FP8/FP4/WMMA/XMX/VNNI) | Strata: runtime `caps()` + compile guards; main repo `DeviceCapabilities`/`DeviceLimits` with 0 = unknown | `ACE_DEVICE_CAP_{MMA_F16,DP4A,FP8,XMX,VNNI,NATIVE_F16}` bitmask in `include/ace.h` + `ace_device_props_t.capabilities`; JIT injects `ACE_DEVICE_CAPS`/`ACE_HAS_*` from the same source (`ace_device_guards_prelude`); CPU reports VNNI via `ace_cpu_isa_caps()` | IMPLEMENTED | P1 / G8 | `test_arch_guards` probes 6–7 (`ACE_DEVICE_CAPS & ACE_DEVICE_CAP_ALL`, `ACE_HAS_NATIVE_F16`) vs host `props.capabilities` parity on CPU/CUDA/OpenCL/HIP/Vulkan |
| OPT-T05 | AMD CDNA MFMA / RDNA Wave32 WMMA exact paths | Strata: `dense_wmma_exact_hip.cuh`, `moe_wmma_kq_exact_hip.cuh`; §3.5: CDNA3 MFMA+stream-K prefill 4k→6.9k t/s; RDNA3/RDNA4 WMMA regressions (0.71×/−40%) require capability gating; main repo keeps `HIP_WMMA` bit-changing and opt-in per arch | None (HIP uses scalar `k_dot4_i8` / fixed FP16 tile) | NOT IMPLEMENTED | P1 / G8 | Requires T02 + T04; HIP-only validation (no ROCm toolchain on this machine → stays `NOT IMPLEMENTED` until validated) |
| OPT-T06 | Vulkan `VK_KHR_cooperative_matrix` / `VK_NV_cooperative_matrix` | Strata/industry: RDNA3 ~+5% TGS with `-fa 1`, Xe2 enabled; §3.7: RTX 6000 Ada Phi-3-mini q4 prefill 3500→6300→11800 t/s (scalar→KHR→NV); driver bugs require init-time self-check | None; Vulkan has subgroup built-ins only | NOT IMPLEMENTED | P2 / G8 | Capability-gated optional path with portable fallback and init-time correctness probe; Vulkan SDK unavailable locally |
| OPT-T07 | Intel XMX / pure-ESIMD `dpas<8,8,int32_t>` + CuTe TLA 2D copies | Strata: `b70_xmx_esimd.dp.cpp`, `qsa_prompt_attn_tla.dp.cpp`; 273 `xmx` hits | No SYCL backend in agCompute; SYCL-specific intrinsics cannot be exposed portably | OUT OF SCOPE | - / G8 | Out of scope for a portable API; equivalent capability reached via T04/T06/VNNI on supported backends |
| OPT-T08 | Apple `simdgroup_matrix` / Metal 4 Tensor API / Neural Accelerators | Strata: `mma.metal`, `MAC.md` (M5 TTFT 4.06×, TGS 1.19–1.27×) | `ACE_DEVICE_METAL` reserved, `ace_device_count` = 0; backend not implemented | DEFERRED | P2 / G8 | Implement Metal backend first (B14), then map MMA capability via T02/T04 |
| OPT-T09 | CPU ISA-tiered dispatch (base / AVX2 / AVX-512 VNNI / AMX / NEON) with override | Strata: `quant/isa.cpp`, `sk_tiers.hpp`, `STRATA_FORCE_ISA` | `src/core/engine_cpu_isa.c`: `ace_cpu_isa_caps()` (SSE2/AVX/AVX2/AVX512F/VNNI/NEON, `__builtin_cpu_supports` + MSVC CPUID/XGETBV), `ACE_FORCE_CPU_ISA` downgrade-only override, runtime function table (`ace_cpu_isa_fns`); CPU backend VNNI reporting uses the single source of truth. Single-call AVX2 `dot4_i8` removed after A/B measured 1.39× regression (kernel hot path now header-inline) | IMPLEMENTED | - / G9 | `test_cpu_isa` (caps-bit sanity + dot4 parity vs portable reference, 100k random + edge samples) registered twice in ctest: default and `ACE_FORCE_CPU_ISA=base`; `AB_Harness_Test` ISA arm pair validates bit-exact equivalence under override |
| OPT-T10 | CPU native FP16/BF16 compute and SIMD loop vectorization | Strata/industry: `_Float16`/`__bf16`, `#pragma omp simd`, high-ARI prefill on AMX; §3.3: 16-thread CPU decode rides DRAM bandwidth line, so native half helps compute-bound prefill more than decode; Strata main keeps many CPU kernels FP32-accumulating with hand-written AVX-512/AVX2 lanes | Host-side RNE conversions are header-inline `ace_detail_*` helpers shared by the exported API and all CPU `k_*` conversion helpers; CPU `k_fma` uses header-inline runtime FMA3 dispatch (`ACE_CPU_ISA_FMA`) with `std::fma` fallback; unused `ace_cpu_f16_to_f32` / `ace_cpu_f32_to_f16` / `ace_cpu_bf16_to_f32` / `ace_cpu_f32_to_bf16` / `ace_cpu_fma` exports removed (host `ace_float*_to_*` API kept); `k_dot4_i8` / `k_vdot4_i8` also header-inline via `ace_detail_dot4_i8` (single bit-exact definition shared with `dot4_i8_portable`, 3.98× on 2M packed calls); arithmetic still converts to FP32; no explicit SIMD loop vectorization | PARTIAL | P1 / G9 | Native half/bf16 arithmetic path or documented scalar fallback; SIMD parity test; M1 `ctest` 25/25, wall 149.0→117.5 s, `Qwen4_Kernel_Test` 48.5→29.2 s, `fma_peak_est` 3.89→5.32 GFLOPS, `vec_add` 7.50→8.13 GB/s; dot4 inline A/B in §2.8.12 |
| OPT-T11 | Explicit subgroup/wave width control (`VK_EXT_subgroup_size_control`, `cl_khr_subgroups`) | Strata/industry: wave32/wave64 split is correctness-critical; main repo SYCL runs a 32-lane sub-group contract and queries subgroup size at runtime; `STRATA_SYCL_SPIN_MAX` bounds spin | OpenCL `ACE_OCL_SUBGROUPS=1` opt-in (default `warp_size=1` fallback); Vulkan exposes `k_wave_size` but no size-control request | PARTIAL | P2 / G8 | Capability-gated subgroup-size selection; `test_wave64` parity on CPU/CUDA/HIP/OpenCL/Vulkan |
| OPT-T12 | Block-scaled arithmetic descriptors (NVFP4/MXFP8: UE8M0, E4M3, E2M1, per-16/32 scale) | Strata: `dense_fp4_tc.cu`, `gemm_mxfp8.cuh`, `nvfp4_decode_sm120.cu`; main repo `NVFP4.md`: 64-value E2M1 blocks + 4 UE4M3 sub-block scales + FP32 `weight_scale_2`; global scale cannot be folded into the up-projection (FP16 subnormal error 2–12%); w4a8 int8 MMQ sm_75+, w4a4 Blackwell | None; `ace_quant_layout_t` has no scale dtype/granularity fields | NOT IMPLEMENTED | P1 / G7/G8 | Host scale-layout descriptor + compile-time constants + documented fallback; scale multiply order and accumulation precision part of the numeric contract |
| OPT-T13 | CPU matrix engines (AVX-512 VNNI/BF16, AMX tiles, NEON dotprod) lowering for GEMM/GEMV primitives | §3.3; industry: AVX2 quant dot 15–37× scalar, AVX-512 VNNI Q4×Q8 4.6× FP32, AMX prefill 2.8–3× over AVX-512; KTransformers AMX expert 21.3 TFLOPS; Strata main `nvfp4_avx512.cpp` (512-bit lanes `vpdpbusd`, 1.76–3.66× over ggml-cpu) / `nvfp4_avx2.cpp` | `ace_cpu_isa_caps()` reports VNNI and `k_dot4_i8`/`k_fma` have inline fast paths only; no tiled VNNI/AMX/NEON GEMM lowering, no `k_mma_*` CPU lowering beyond scalar `ace_cpu_mma_f16_16x32x16` reference | NOT IMPLEMENTED | P1 / G14 | Same portable `k_mma_tile`/GEMM primitive lowers to AVX2 FMA / AVX-512 VNNI / AMX / NEON / scalar reference with bit-tolerance documented; parity + `bench_gemm` on CPU ISA tiers; AMX path gated by runtime probe and layout descriptor |

#### Group Q — Quantization and Numeric Contract

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-Q01 | Non-colliding type placeholders `ACE_T`/`ACE_T2` + `ACE_KERNEL_MIXED` + `dtype2` cache key | Researched API usability issue (`T`/`T2` collided with kernel source) | `include/ace.h`, `src/ace_backend_api.h`; all five backends inject `ACE_T2`; no legacy compatibility aliases | IMPLEMENTED | - | `test_mixed_dtype.c` (5 pairs × 2 kernels), `test_dtype.c` |
| OPT-Q02 | Host-side quantization layout helper (logical↔byte counting) | Strata GGUF block layouts | `ace_quant_layout_t`, `ace_quant_layout_valid`, `ace_quant_block_count`, `ace_quant_byte_size` | IMPLEMENTED | - | `test_api.c` |
| OPT-Q03 | Q8_0 / Q4_K / Q5_K / Q6_K quantized GEMV kernels | Strata: Q4_K/Q5_K experts 62.4 µs vs int8 70.4 µs on MI50; `ACE_INTEGRATION.md` | `tests/bench_gemv_quant.c` and `include/ace_qwen4_kernels.h` as ordinary `ACE_KERNEL` sources (not framework built-ins) | PARTIAL | P0 / G7 | Test kernels demonstrate expressiveness; needs layout descriptors (M06) + activation ABI (Q04) to be generally reusable |
| OPT-Q04 | Activation ABI choice (F32 vs int8/Q8_1 block-scaled) | Strata ACE A/B: F32 activation ABI costs 4× activation bytes; `native_quantize_q8_1` 10.7 µs | Fixed F32/FP16/BF16 scalar arguments in `ace_launch_config_t`; no activation ABI option | NOT IMPLEMENTED | P0 / G10 | `ace_launch_config_t` activation-ABI hint / scale descriptor in cache key; end-to-end byte-count and parity test |
| OPT-Q05 | Explicit exactness contract (`EXACT` vs `FAST`, tolerance, reduction order) | Strata: 0-ULP TC paths vs `rel_rms ~1.2e-7` fast paths, `MIN_T=4` quality gate; main repo `execution/numerical_contract.hpp`: `Quality{unchecked, bitwise, bounded_drift}`, `BoundedDrift{max_kld<=0.015, needle_recall==1.0}`, `Placement{unspecified, all_gpu, hybrid}`, `ReferenceProfile`, `stock(backend, resident)`; every optimization default is bit-identical or KL-gated | `ace_compile_config_t.fast_math` (internal) is the only math knob; no numeric contract or tolerance | NOT IMPLEMENTED | P0 / G10 | `math_mode` + `reduction_order` + quality tier (`unchecked`/`bitwise`/`bounded_drift`) in config and cache key; bounded-drift gate (KL/needle/top-1) wired into `ace_ab.h`; `test_layout_parity` bitwise check in exact mode; every bit-changing default requires explicit opt-in or gate |
| OPT-Q06 | Scale / block / nibble-order descriptors | Strata: Q8_0, Q4_K, Q5_K, IQ4, NVFP4 decode paths; main repo `NVFP4.md` block layout (64×E2M1 + 4×UE4M3 sub-block scale + FP32 weight_scale_2, scale order fixed) | No scale metadata beyond `ace_quant_layout_t` byte counts | NOT IMPLEMENTED | P1 / G7/G10 | Unified descriptor shared with M06/T12; serialization parity test |
| OPT-Q07 | Quality gate (4995-position top-1 / KL / perplexity vs Q8_0) | Strata `docs/QUANTS.md`, `bench/*_ab.py` | None in agCompute | OUT OF SCOPE | - | Model/evaluation-layer methodology; ACE supplies A/B harness (A05) and exactness contract (Q05) |
| OPT-Q08 | Specific quantized format catalog (GGUF K-quants, IQ, AWQ, GPTQ, NVFP4 decode kernels) | Strata `docs/QUANTS.md`; industry survey §7.3 | Framework deliberately has no built-in quantized kernels (v1.2.2 removal); users author via `ACE_KERNEL` | OUT OF SCOPE | - / G7/G8/G10 | Kernel-layer content; ACE supplies M06/Q02/Q04/Q05/T02/T12 so users can express them portably |

#### Group S — Runtime Scheduling, Residency and Multi-Device

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-S01 | Multi-backend devices in one process + P2P | Strata backends are mutually exclusive per build | CPU/CUDA/HIP/OpenCL/Vulkan coexist in one process; `ace_device_can_access_peer`, `ace_device_enable_peer` | IMPLEMENTED | - | `test_multidevice.c` |
| OPT-S02 | Streams, events, graphs, async buffer ops, native kernel gateway | Strata uses CUDA/HIP streams + POSIX helper process | Full `ace_runtime.h` surface including `ace_gateway_launch/launch_on_stream` | IMPLEMENTED | - | `test_runtime.c`, `test_gateway.c`, `test_native_interop.c` |
| OPT-S03 | Device capability props (`arch`, `compute_units`, `warp_size`, `max_shared*`, L2, bus width, PCI, integrated) | Strata `caps()`, per-device policy; main repo `DeviceLimits` with 0 = unknown and `allocatable(free, reserve)` | `include/ace.h:ace_device_props_t` + `-DACE_DEVICE_*` compile macros | IMPLEMENTED | - / G2/G3 | `test_api.c`, `docs/BACKEND_STATUS.md`; note: unknown fields must be represented as 0/unknown and never treated as facts in sizing (A09/O14) |
| OPT-S04 | Well-defined device-enumeration errors (`ACE_DEVICE_COUNT`/out-of-range) | Usability audit | `ace_device_count/get` return `ACE_ERROR_INVALID` on sentinel/out-of-range/negative `idx`; `ACE_DEVICE_METAL` reserved | IMPLEMENTED | - | `test_api.c` (sentinel, out-of-range and negative-index assertions); `src/core/engine_device.c:ace_device_get` |
| OPT-S05 | Device-role / placement policy (`hot`/`cold`/`PLE`, PD separation, EPLB, layer split Main/Helper/Off, pipeline windows) | Strata `DEVICE_POLICY.md`: `cuda-hip` 102.79 tok/s vs `cuda-cpu` 52.28; `MULTI_GPU.md`: layer split + pipeline windows 2×RTX 5090 16K prompt 11.2→8.7 s; vLLM/SGLang PD | No policy API (S01+S03 provide the substrate) | OUT OF SCOPE | - | Serving-engine scheduling policy; ACE provides multi-device primitives + S03 capability queries |
| OPT-S06 | Residency priority / eviction hints across VRAM/host/SSD | Strata: `MTLResidencySet` ~3/4 RAM, `mlock` SSD arena, KV host lazy/shrink; main repo `vram-elastic` 512 MiB segments, adaptive expert-cache tiers (`--adapt-every`/`--adapt-async`, `STRATA_RAM_ADAPT`), `STRATA_Q8_INPLACE` zero-VRAM repack | `ace_buffer_prefetch` exists; no residency priority or eviction hint | NOT IMPLEMENTED | P1 / G12 | `ace_buffer_set_residency(buf, priority)` with documented no-op fallback |
| OPT-S07 | Budget/cgroup-aware pinned staging arena | Strata `AMD_HIP_PERFORMANCE.md`: cgroup-v2-aware RAM mirror + reused pinned staging; `MULTI_GPU.md`: under WDDM only 8 GiB pinned, rest streams through a pinned staging ring, Linux pins whole arena (`STRATA_ARENA_PIN_GIB`) | Reusable staging buffer exists (M10); no cgroup/budget policy | PARTIAL | P1 / G12 | Budgeted pinned arena API; cgroup-v2 test on Linux |
| OPT-S08 | Cross-process helper protocol (POSIX shm, `submit_experts`/`wait_experts`, `SPLIT_SERVE`) | Strata `DEVICE_POLICY.md`, `SPLIT_SERVE.md` (not built, not measured) | None; agCompute's unified multi-backend process model structurally supersedes cross-vendor helpers | OUT OF SCOPE | - | Engine/process orchestration; ACE supplies P04/S01/M12 for engines that need helpers |
| OPT-S09 | Portable device doorbell / async transfer-compute dependency token | Strata: device atomic sequence counters | `ace_stream_wait_value32` on CUDA/HIP only (P04) | PARTIAL | P2 / G6 | Cross-backend token abstraction with documented fallback |
| OPT-S10 | Native stream / buffer wrap and handle interop | Strata helper integration | `ace_stream_wrap_native`, `ace_buffer_wrap_native`, `ace_buffer_native_ptr`, `ace_device_native_handle` | IMPLEMENTED | - | `test_native_interop.c` |

#### Group A — Calibration, Profiling and A/B Methodology

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-A01 | Zero-sync host profiling callback (`host_us`) | Strata phase timing methodology | `ace_kernel_profile_set` covering invoke/launch/invoke_async/launch_async/gateway; no implicit sync | IMPLEMENTED | - | `test_profile.c` (5 callback records including `ace_kernel_invoke_async`) |
| OPT-A02 | Native kernel gateway + launch statistics | Strata native cuBLAS/rocBLAS fallback | `ace_gateway_register_kernel`, `ace_gateway_launch[_on_stream]`, `ace_gateway_stats`, `ace_native_module_load*` | IMPLEMENTED | - | `test_gateway.c`, `test_native_interop.c` |
| OPT-A03 | Version-guarded BLAS solution table `(arch, lib_version, shape/stride/workspace)` | Strata `tuning/rocblas/`: default rocBLAS up to 6× slower than best solution; `getAlgoName()` V2 IDs; main repo per-arch hipBLASLt tables (`gfx1100-hipblaslt-100100.txt`, `gfx1151-hipblaslt-100401.txt`) selected automatically, ROCm 7.14.1 prefill 1.80–2.02× | Gateway has no shape/version keyed solution registry | NOT IMPLEMENTED | P1 / G11 | `ace_gateway_register_solution()` + guarded fallback on arch/lib mismatch |
| OPT-A04 | Calibration tool (`tune_rocblas` analogue) | Strata `tune_rocblas` built for gfx906 | `tools/ace_tune_configs.c` → `bin/ace_tune_configs` (built via top-level `add_subdirectory(tools)`), sharing O12 measurement session, bit-exact and ≥3% gain + confirmation gates; sweeps `--shapes` × block/unroll/`max_regs` on 4 built-in portable kernels for `--device <type>[:idx]`; emits atomic version/device/kernel-hash guarded `# ACE-AUTOTUNE-TABLE v1` solution tables via `--out` / `--emit-table` and reloads them in O12 through `ACE_AUTOTUNE_TABLE` or persist dir. Scope: built-in representative calibration kernels (FP32), not arbitrary user-supplied binary kernels | IMPLEMENTED | P1 / G11 | Shape-sweep calibration utility producing version-guarded solution tables with `--verify` (`--verify` exit 0 pass, 1 verify failure, 2 guard mismatch); M3: CUDA `at_block_sum/4096` recorded 18.71% gain and verified 18.14% (1/1 PASS), CPU table verified on CUDA rejected with guard mismatch and rc=2; `Calibration_Tool_Test` in CTest passes |
| OPT-A05 | Opt-in phase-level GPU timing via stream events | Strata `KERNEL_TIMING_BREAKDOWN.md`: 26 prefill phases + decode window breakdown | Host-only `ace_kernel_profile_set`; `ace_event_*` can be composed by users, no phase API | NOT IMPLEMENTED | P1 / G12 | `ace_phase_profile_set()` with opt-in stream events, never implicit in launch path |
| OPT-A06 | Reproducible A/B harness (restart-per-arm, median of N, output-equality gate) | Strata `bench/prefill_ab.py`, `decode_ab.py`, `run_ab.sh`; 70 tuning configs; positive & negative results logged; main repo `BENCHMARK_PROTOCOL.md`, interleaved pairs and 10-prompt byte-identical gates | `tests/lib/ace_ab.h` + `tests/test_ab_harness.c`: fresh child process per arm, median of N trials, FNV-1a 64-bit output-equality gate; `AB_Harness_Test` runs `ACE_BUFFER_POOL` and `ACE_FORCE_CPU_ISA` A/B pairs | IMPLEMENTED | - | `AB_Harness_Test` PASS (gate accepts bit-identical arms, rejects intentional mismatch); negative single-call AVX2 `dot4_i8` result logged in §2.8.11; next: tiered gate (bitwise / bounded-drift per Q05) |
| OPT-A07 | Device/architecture default configuration profiles (internal, user-override-wins, quality-gated) | Strata main `core/arch_defaults.cpp` + `arch_defaults.hpp`: per-arch tables for gfx1200/1201 (RDNA4), gfx1150/1151 (Strix Halo), gfx1103/780M, sm_86/70/60/120/121 of exact (bit-identical, with byte-identical verification notes and measured gains); bit-changing switches (`PF_GEMM`, `PF_FUSED`, `HIP_WMMA`, `HC_Q8`) only opt-in or KL-gated; user-set values never overridden; `STRATA_GFX*_DEFAULTS=0` / `STRATA_DEFAULTS=026` rollback; `nv_defaults.hpp` per-card tables; SM-count-conditional routing (RTX 5070 48 SM: `PF_FUSED` −4.7%) | Internal `ace_device_profile_t` now normalizes generic props/arch tier/capabilities/wave/thread/shared-memory limits for adaptive candidate and geometry selection, but no persisted per-arch default compile-config table yet | PARTIAL | P1 / G13 | Internal profile keyed by calibrated device identity (A09) + backend/driver/framework version; every entry carries a bit-exact or bounded-drift gate (Q05) with measured evidence; explicit caller `ace_compile_config_t`/`ace_launch_config_t` always wins; env rollback only for A/B; stale profile invalidates to the calibrated heuristic |
| OPT-A08 | Phase attribution & negative-result reporting practice | Strata negative results: online softmax −7.6%, `I8_BLK_UNROLL=2` slower, `GDN_PP=2` slower | §7.6.4 records them; §4.8 and §8.11 record main-repo negative results; no automated reporting in ACE | OUT OF SCOPE | - | Methodology inherited via A05/A06, not a runtime API |
| OPT-A09 | Runtime device self-calibration micro-probes (subgroup correctness, effective CU count, CPU topology/physical cores, sustained bandwidth, block-size sweep) | §4.1; Vulkan `compute_units` originally from limits → 1; OpenCL subgroups originally required env `ACE_OCL_SUBGROUPS=1` because driver built-ins misbehave; CPU originally reported logical cores; industry: P-core/SMT overflow can cut throughput 50%+; Strata main `arch_probe.hpp` + persisted profile cache with integrity check | Internal, no caller tuning API: OpenCL subgroup correctness self-probe on first device acquisition (compile + run a tiny kernel using the same subgroup built-ins as the native path, compare with scalar; failure or wrong results conservatively fall back to wave=1; probed width stored; `ACE_OCL_SUBGROUPS=0/1` debug override only); OpenCL vendor device-attribute extensions queried when present (NVIDIA compute capability/warp width, AMD GFXIP/wavefront/per-CU local memory); CPU `compute_units` = physical cores via affinity + sysfs (commit `fb0ef43`); Vulkan CU/tpc probed from vendor property extensions (`VK_AMD_shader_core_properties` / `VK_NV_shader_sm_builtins`, commit `fb0ef43`); normalized internally as `ace_device_profile_t` (arch tier, capabilities, wave, thread/shared-memory limits); **effective-parallelism timing probe** (`src/core/engine_calibration.c`, §2.8.16): portable dependent-FMA kernel launched through backend ops finds the thread count where throughput saturates (`effective_threads`), and a device-independent streaming bandwidth + block/vector-width sweep probe (reusing the OPT-C12 `ACE_VEC_WIDTH` DSL over a 32 MiB buffer, 1 full pass per timed launch; block `{64,256,512}` then vector width `{2,4}` with a ≥10% advantage gate) persisting `# ACE-CALIBRATION v2` `<backend>_<guard>.cal` (v1-compatible) with FNV checksum and the O12 device guard; `effective_threads` is consumed by `ace_device_suggest_grid()` as a grid lower bound and, through it, by O12 persistent-grid candidates for `NBLOCKS`/`GRID_X` kernels, while `preferred_block` / `preferred_vector_width` are consumed as O12 block candidates and vector-width candidate ordering (all still under bit-exact + ≥3% gain gates). M3: CUDA/OpenCL/HIP 16384, Vulkan NVIDIA 4096, RADV 8192, Intel ARL 2048, llvmpipe 1024; sustained MB/s / block / vw: CUDA 566338/256/4, OpenCL 253514/256/4, Vulkan NVIDIA 561387/256/4, RADV 589015/512/2, Intel ARL 124298/512/4, llvmpipe 10641/256/4, HIP 788356/512/4; CPU skips probes | PARTIAL | P0 / G13 | Remaining: occupancy/VGPR-aware candidate derivation and driver-version identity; all failures degrade to conservative defaults; `test_device_calibration` verifies self-probe consistency (`calibration_view`, `calibration_shuffle`, `calibration_parallelism`, calibrated field sanity, OpenCL env override, `persist_write`/`persist_read` cross-process v2 cache + v1 compatibility + checksum corruption fallback, `disabled` override) on available devices; `test_autotune` verifies profile normalization, device-adaptive candidates and grid-stride grid candidates derived from `suggest_grid` |
#### Group I — Industry and Engine-Layer Algorithms (Disposition Register)

Every widely cited LLM optimization from §7.3–§7.4 is registered here so that its relationship to
agCompute is explicit. `OUT OF SCOPE` does **not** mean unsupported forever: the `Enabling mechanism`
column names the exact ACE mechanism the engine needs, and the associated gap IDs (if any) are tracked
in groups C–A.

| ID | Technique | Evidence / Source | AgCompute Counterpart (enabling mechanism) | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-I01 | FlashAttention family (IO-aware tiling, online softmax, backward recompute) | FA1 2–4×; FA3 ~740 TFLOPS FP16 / 1.2 PFLOPS FP8 H100; FA4 ~1600 TFLOPS/s B200 | `ACE_SHARED`, `k_exp`/`k_rsqrt`, C01, M05, M08, Q05 (no built-in attention kernel) | OUT OF SCOPE | - | Kernel/engine-layer algorithm; tracked by its enabling gaps |
| OPT-I02 | FlashDecoding / split-KV decode attention | Decode is KV-bandwidth-bound | M05, M08, S02, A01 | OUT OF SCOPE | - | Kernel-layer algorithm |
| OPT-I03 | PagedAttention / block table (vLLM: 30%→80–95% memory util, 5–10× QPS) | §7.3.2 | `ace_buffer_*` + `ACE_ARG_BUFFER` + host index metadata (M06) | OUT OF SCOPE | - | Engine-layer KV memory manager |
| OPT-I04 | RadixAttention / prefix caching (SGLang up to 5× multi-turn) | §7.3.2 | M06, S02, S06 | OUT OF SCOPE | - | Engine-layer scheduler |
| OPT-I05 | GQA/MQA, MLA, linear attention / SSM (KV 4–13% of MHA) | §7.3.2, §7.4.2 | No model-layer primitives in ACE; C01/M06/Q05 for user kernels | OUT OF SCOPE | - | Model architecture |
| OPT-I06 | KV cache quantization and tiered KV (FP8/NVFP4 KV, HiCache, Dynamo) | NVFP4 KV ~50% less than FP8, <1% accuracy loss | Q02, Q04, Q06, S06 | OUT OF SCOPE | - | Engine-layer KV store; enabling gaps tracked in Q/S |
| OPT-I07 | Prefill/Decode disaggregation (PD separation) | §7.3.2, §7.4.6 | S01, S02, S05 (out of scope), P04 | OUT OF SCOPE | - | Cluster/serving-layer placement |
| OPT-I08 | Continuous batching / chunked prefill / prefix sharing | §7.3.2 | S02, A01, C01 | OUT OF SCOPE | - | Serving scheduler |
| OPT-I09 | Speculative decoding (EAGLE-2/3 1.5–6.5×, P-EAGLE, MTP, Medusa, DFlash2) | §7.3.2; Strata decode 19.9 ms window = 84.9% verify | S02, O06, P02, A01 | OUT OF SCOPE | - | Engine-layer algorithm; ACE accelerates the verify kernels via C/O/M |
| OPT-I10 | FP8 / NVFP4 / MXFP4 training and inference formats | §7.3.1–§7.3.2; DeepSeek-V3 FP8 MoE; NVFP4 ≤1% drop vs FP8 | Q02, T04, T12, Q05 (no built-in dequant kernels) | OUT OF SCOPE | - | Format content is kernel-layer; descriptors/MMA tracked in T/Q |
| OPT-I11 | W8A8 / SmoothQuant / AWQ / GPTQ | §7.3.2 (SmoothQuant 1.40× in TRT-LLM) | Q04, Q06, T03 | OUT OF SCOPE | - | Quantization algorithm / kernel layer |
| OPT-I12 | CUDA Graph capture of decode windows (`FULL_AND_PIECEWISE`) | §7.3.2; Strata `cudaGraph` 359 hits | `ace_graph_*` (OPT-P02 IMPLEMENTED); batched-submit benchmark is O06; auto-capture is O13 | OUT OF SCOPE | - | Engine integration; mechanisms tracked in O06/O13/P02 |
| OPT-I13 | 3D parallelism, ZeRO-1/2/3, DualPipe, DeepEP, Wide-EP, EPLB | §7.3.1–§7.3.2; ZeRO-3 near-linear to 2T params | S01, S02, P04 (no distributed collectives in ACE) | OUT OF SCOPE | - | Multi-node training/serving layer |
| OPT-I14 | Activation checkpointing, mixed-precision training, BF16 optimizer states | §7.3.1 | `ACE_KERNEL_MIXED` (Q01), `ace_float*_to_*` host conversions | OUT OF SCOPE | - | Training framework layer |
| OPT-I15 | Tile-level authoring DSLs (CUTLASS 3.x/CuTe DSL, Triton, cuTile, TileLang) | §7.3.2: industry shift from thread-level to tile-level | ACE uses stringified C-style source + `ACE_KERNEL`; C01/G7/T02 bring tile concepts | OUT OF SCOPE | - | Authoring language choice; ACE stays a mechanism provider |
| OPT-I16 | Serving frameworks (vLLM, SGLang, TensorRT-LLM, llama.cpp/ggml, MLX, KTransformers) | §7.3.2 | Public C/C++ API consumable by such engines | OUT OF SCOPE | - | Downstream consumers, not ACE features |

#### Group B — Backend Infrastructure and Runtime Knobs

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-B01 | CUDA Hopper/Blackwell async pipeline (TMA, WGMMA, UMMA, TMEM, `setmaxnreg`) | §7.4.1; Strata `dflash2.cu`, `dense_fp4_tc.cu` | NVRTC compiled source can use inline PTX, but no portable primitives; no sm_90+ machine locally | NOT IMPLEMENTED | P1 / G5/G8 | Provide M08/T02 mechanisms; validate when sm_90+/sm_100 hardware is available |
| OPT-B02 | CUDA `cp.async` multi-stage SMEM pipeline + XOR swizzle | Strata `dense_q6k_cpasync.cuh` (325 `cp.async` hits) | M05 (`k_swizzle_xor`/`k_lds_pad`) + M08 (`ACE_ASYNC_COPY*`) enable a portable double-buffered 4-tile SMEM pipeline (`tests/test_pipeline.c`); sm_80+ `cp.async` instruction-level overlap still unmeasured on this sm_50 machine | IMPLEMENTED | P0 / G5/G7 | `test_pipeline` PASS on 5 local devices (FLOAT32/16/BF16 × sizes × unaligned offsets); sm_80+ hardware cp.async overlap measurement remains future work |
| OPT-B03 | CUDA `HIP_FORCE_DEV_KERNARG`-equivalent kernel-arg optimization | §7.5.3, §7.5.4 | No kernarg pooling option (O07); CUDA sync uses `cuStreamSynchronize` (O08) | PARTIAL | P0 | O07 acceptance |
| OPT-B04 | HIP wave64-aware codegen (`k_wave_size`, `k_lane_id`, shuffle trees) | Strata wave64 swizzle/reduce12; gfx906 correctness rule | `src/hip/hip_type_utils.c`: `k_wave_size()`=`warpSize`; `k_reduce_*` handles `_acegws >= 64` with an explicit 32-lane shuffle step; `k_lane_id()` returns `[0,32)` within the 32-lane subgroup, matching `__shfl_*` default width and the documented contract in `docs/API.md` | IMPLEMENTED | - / G2 | Intentional 32-lane subgroup contract (not a bug); cross-backend `test_portability.c`; HIP wave64 hardware validation pending locally |
| OPT-B05 | HIP `hipFuncSetAttribute` dynamic shared memory opt-in | Strata 155 `cudaFuncSetAttribute` hits | Automatically invoked on CUDA/HIP for `shared_mem > 48 KB` | IMPLEMENTED | - / G3 | O01 acceptance for carveout extension |
| OPT-B06 | Version-guarded rocBLAS/hipBLASLt solution tables | Strata `tuning/rocblas/`, `hipblaslt_tuning.hpp` | None (A03/A04) | NOT IMPLEMENTED | P1 / G11 | A03/A04 acceptance; requires ROCm toolchain |
| OPT-B07 | HIP Graph + `HIP_FORCE_DEV_KERNARG` launch floor | §7.5.4 | `ace_graph_*` on HIP (P02); no kernarg knob (B03) | PARTIAL | P0 | O06 acceptance on MI50/gfx906 when ROCm available |
| OPT-B08 | Vulkan multi-function source splitting (`ACE_DEVICE_LIB` parity) | ROADMAP "Vulkan pending" note | **Implemented in code**: `src/vulkan/vulkan_type_utils.c:690,1143` calls `ace_split_functions` and `vk_split_and_translate_helpers`; ROADMAP text is stale | IMPLEMENTED | - | Add `test_device_lib` Vulkan case; sync ROADMAP wording with code |
| OPT-B09 | Vulkan subgroup-shuffle driver divergence workaround | §7.5.5 (Intel ARL `gl_SubgroupSize`) | `k_reduce_sum` tree fallback documented in `docs/BACKEND_STATUS.md` | IMPLEMENTED | - | `test_portability.c` on Vulkan |
| OPT-B10 | Vulkan Intel ANV/Mesa `pWaitDstStageMask=TOP_OF_PIPE` workaround | §7.5.5 | In `src/vulkan/vulkan_runtime_ext.c` | IMPLEMENTED | - | Vulkan runtime tests when driver available |
| OPT-B11 | Vulkan push-constant alignment handling | §7.5.5 | In `src/vulkan/vulkan_kernel.c` | IMPLEMENTED | - | `test_kernel.c` Vulkan case |
| OPT-B12 | OpenCL scalar-argument value caching (pointer args excluded) | §7.5.1, §7.5.6 | Implemented in OpenCL launch path | IMPLEMENTED | - | §2.2, §2.7; `test_kernel.c` |
| OPT-B13 | OpenCL subgroup opt-in (`ACE_OCL_SUBGROUPS=1`) | §7.5.6; §3.6: Intel UHD 630 declares `cl_khr_subgroups` but built-ins misbehave; subgroup size varies 8/16/32/64 and must be queried; Strata main SYCL uses a 32-lane sub-group contract and bounds spins | First-use compile-and-run subgroup correctness self-probe (OPT-A09) auto-enables native subgroups only on verified devices and adopts the probed `get_sub_group_size()`; fallback `warp_size=1`; `ACE_OCL_SUBGROUPS=0/1` kept as debug override; `k_subgroup_reduce_*` helpers | PARTIAL | P2 / G13 | Probe + width alignment implemented (`test_device_calibration`); remaining: broaden conformance coverage across Intel/AMD subgroup sizes (local NVIDIA OpenCL ICD exposes no `cl_khr_subgroups`, so only the fallback path is exercised here) |
| OPT-B14 | Metal backend: unified memory, `MTLHeap`/`MTLResidencySet`, Metal 4 Tensor API, MPS | §7.4.4, §7.5.7; Strata `MAC.md`, `mma.metal` | `ACE_DEVICE_METAL` reserved with count = 0; no backend | DEFERRED | P2 / G8/G12 | Implement Metal backend + capability version guards; no Apple hardware locally |
| OPT-B15 | CPU persistent OpenMP team + fixed-2-barrier block reduce/scan | §7.5.2; ROADMAP v1.2.3/v1.2.4 | `src/core/engine_cpu.c`, `engine_primitives.c`: 996 ms/iter → 377 ms/iter on `bench_vec_gemv CPU 64` | IMPLEMENTED | - | `ctest` 17/17 on `build-cpu`; `test_portability.c` |
| OPT-B16 | CPU grid-parallel scheduling without inter-block barriers | §7.5.2, ROADMAP next phase | `ace_device_auto_launch_1d()` converges block-level kernels to power-of-two `[4,64]` at ~half `compute_units` on software-SIMT devices, cutting CPU barrier storms without caller branching; CPU dispatch adds 1D fast indexing (per-thread incremental `(bid,lid)`, no per-element divisions), blocked 1D info fill without per-block division, and a 1D contiguous-range execution entry (`ace_cpu_thread_range_fn_t` / `ace_cpu_dispatch_range`) that updates coordinates incrementally and calls the kernel member directly (no per-element indirect call); CPU backend still has a generic end-of-block barrier and no grid-parallel schedule selection | PARTIAL | P1 | `test_launch_geometry` + fixed `bench_launch_geometry` (M1: auto 0.35–0.44 vs fixed-256 10.1–14.3 ms/launch, ~29–33×; GPU auto keeps 256); `bench_backends CPU` vec_add 1.36→2.10→6.77–7.10 GB/s, gemm_fp32 0.18→0.40–0.48 GFLOPS; multi-team concurrent blocks tested and reverted (HT barrier contention 2× regression on small blocks, only 1.18× on compute-heavy); row/grid-parallel schedule remains |
| OPT-B17 | CPU `#pragma omp simd` / explicit vector inner loops | §7.5.2; §3.3: measured CPU `fma_peak_est` 5.32 GFLOPS vs AVX2 FMA ~150–290 GFLOPS (30–50×), `vec_add` 8.13 GB/s vs ~35–40 GB/s; root cause: `_ACE_CPU_RANGE_BODY` (`include/ace.h:1109-1136`) writes thread_local `GID/LID/BID` and kernel fields every element, blocking auto-vectorization; industry AVX2 quant dot 15–37× scalar; Strata main `nvfp4_avx512.cpp` (512-bit lanes `vpdpbusd`, 1.76–3.66× over ggml-cpu) / `nvfp4_avx2.cpp` show the per-ISA hand-written ceiling ACE should reach by code generation | `include/ace.h`: kernel thread coordinates are instance members on a per-thread stack object (`_ACE_CPU_RANGE_BODY` / `_ACE_CPU_THREAD_BODY`), removing per-element `thread_local` writes so GCC auto-vectorizes; GCC and Clang x86-64 emit baseline + AVX2+FMA (`target("avx2,fma")`, `fp-contract=off`) variants selected by `ace::cpu::use_avx2_tier()` (`ace_cpu_isa_caps()`); `ace_detail_fma` software fallback fixed to double-intermediate single rounding for MinGW libm parity (§2.8.14). AVX-512/MSVC tiers and explicit `#pragma omp simd`/restrict hints remain in OPT-C12/T13 | IMPLEMENTED | - / G14 | §2.8.14: M2 GCC `bench_backends CPU` vec_add 2.13–9.38→17.8–18.9 GB/s (≥2×), fma_peak_est 1.78→324–366 GFLOPS (~180–200×); M1 Clang 17 fma_peak_est 5.22→53.02 GFLOPS (~10.2×), vec_add 17.1–17.8 GB/s, `CPU_ISA_Tiers_Test` base 12.32 ms vs avx2/default 6.01 ms bit-identical, full `ctest` 27/27; disassembly `addps`/`vaddps ymm`/`vfmadd132ps ymm`/`vfmadd213ss`; `CPU_ISA_Tiers_Test` + `AB_Harness_Test` bit-identical gates (base/avx2/default, 6 kernel shapes) |
| OPT-B18 | Lightweight CPU block barrier replacing libgomp `#pragma omp barrier` | Windows MinGW/libgomp barrier 79.9/153.6/312.0 µs for 2/4/8 threads | `src/cpu/cpu_dispatch.c` + `cpu_backend.c`: cache-line-separated seq_cst generation barrier, thread-private barrier context (`BARRIER()` and inter-block sync both use it), x86 `pause` spin hint, and adaptive short-spin+yield when `team_size > omp_get_max_threads()` (oversubscribed); caller API and kernel source unchanged | IMPLEMENTED | P0 / G3 | Micro-benchmark 4-thread barrier 153.6→0.28–0.34 µs (~450×); M1 re-measure (2000 barriers/launch): 2/4 threads 0.11/0.20 µs, 8 threads 5.8→3.9 µs, 16 threads 73.2→14.7 µs (~5×); `ctest` 25/25, wall time 144.5→121.9 s |
| OPT-B19 | CPU topology-aware team sizing and affinity (physical cores / P-core-E-core / NUMA / SMT avoidance) | §3.3; industry: 12 vCPU EPYC sweet spot 8 threads (12 threads collapses to 0.5 tok/s); Intel hybrid P-core affinity avoids 50%+ barrier slowdown; llama.cpp PR adds P-core detection; Strata main `--pool-workers` (physical cores only, no SMT siblings, single socket unless pinned, cap 32, container CPU limit, hybrid P-cores all + E-cores half), `--pool-cores LIST` binding, NUMA per-node slices with independent task counters | PARTIAL: CPU `compute_units` = physical cores (affinity + sysfs topology dedup, commit `fb0ef43`); CPU block-level kernels now run multiple block groups concurrently inside one OpenMP team (each group keeps full BSIZE logical threads with its own barrier/shared-memory slice; groups = clamp(available threads / BSIZE, 1, min(nblocks,16)); shared-memory slices capped at 64 MB); large-input auto geometry picks block=4 so non-power-of-two core counts (e.g. 20 cores → 5 groups) are fully utilized. Local A/B (block reduction kernel, n=1,048,576): block=4×5 groups 99.5 ms/launch vs block=16×1 group 296.9 ms/launch (2.98×). Not yet implemented: P-core/E-core detection, explicit affinity/pinning, NUMA slices, SMT-sibling exclusion for affinity | PARTIAL | P1 / G14 | `tests/test_launch_geometry.c` (`concurrent_block_groups` case) verifies per-block shared-memory/barrier independence and large-n auto block=4 on CPU across all devices; remaining topology-aware affinity/NUMA policy tracked for follow-up |
| OPT-B20 | Device/driver-keyed errata guard registry (bounded spins, duplicate-page checks, precision flags, THP/KFD workarounds, cache-persistent off) | Strata main: Intel xe `preempt_timeout_us`, `malloc_device_guarded` 2 MiB duplicate-page detection, `SYCL_CACHE_PERSISTENT=0`, `-fp-model=precise` / `-cl-fp32-correctly-rounded-divide-sqrt`, THP/KFD settle causing MES reset on iGPU (`STRATA_NO_ARENA_THP`), `wsl2_ryzen_apu_unsupported`, ANV/Mesa `TOP_OF_PIPE` (B10), OpenCL Intel subgroup misbehaviour (B13) | Individual ad-hoc workarounds exist (B09/B10/B13, OpenCL `CL_TRUE` avoidance) but there is no unified registry keyed by `(backend, device/vendor, driver version)` that auto-applies and documents them | PARTIAL | P1 / G13 | `ace_device_guard_t` table keyed by backend/vendor/device/driver range; guards auto-apply with a log line and can be disabled for A/B; each entry cites the failure mode and a regression test; unknown devices get no guards (safe default) |

---

## 6. Gap Index, Priority Queue, Update Protocol and Coverage

### 6.1 Gap-to-Item Index (G1–G15)

| Gap | Framework gap | Tracked OPT items | Leading status |
|---|---|---|---|
| G1 | Compile-time specialization beyond dtype | OPT-C01, C03, A07 | PARTIAL |
| G2 | Architecture-scoped compile guards | OPT-C04, M04, B04, S03 | PARTIAL |
| G3 | Occupancy & persistent-grid planning | OPT-C08, C09, C10, O01, O02, O03, O09, B05 | PARTIAL |
| G4 | Bounded grid barrier / TDR-safe spin | OPT-O04 | NOT IMPLEMENTED |
| G5 | Async copy & double-buffer pipeline | OPT-M04, M08, B01, B02 | PARTIAL |
| G6 | Inter-kernel overlap / PDL & dependency tokens | OPT-P01, P03, P04, S09 | NOT IMPLEMENTED |
| G7 | Layout / swizzle / alignment descriptors | OPT-M05, M06, M07, Q03, Q06, T12 | PARTIAL |
| G8 | Tile-level MMA & capability discovery | OPT-T01..T06, T08, T11, T12, B01, B13, B14 | PARTIAL |
| G9 | CPU ISA-tiered dispatch | OPT-T09, T10, B17 | PARTIAL |
| G10 | Numeric contract & activation ABI | OPT-C05, C07, Q04, Q05, Q06 | NOT IMPLEMENTED |
| G11 | Versioned BLAS solution table / autotune | OPT-A03, A04, B06 | NOT IMPLEMENTED |
| G12 | Residency & phase profiling | OPT-M09 (landed), M14, S06, S07, A05, B14 | PARTIAL |
| G13 | Device self-calibration, default profiles & autotuning (§4.1–§4.2, §8) | OPT-A07, A09, O12, O14, B20, O03, O10, B13 | PARTIAL |
| G14 | CPU SIMD / matrix-engine code generation & topology (§3.3, §8.4) | OPT-B17, C12, T13, T10, B19 | PARTIAL |
| G15 | Persistent compile cache & transparent submission/graph (§4.3–§4.4, §8.10) | OPT-C11, O13, O06, P02 | PARTIAL |

### 6.2 Prioritized Action Queue (Derived from Matrix)

Items with status `PARTIAL`, `NOT IMPLEMENTED`, or `VALIDATION PENDING`. Out-of-scope and deferred
items are excluded. Detailed acceptance criteria live in §5.3. The magnitude-sorted view is §4.7.

#### P0 — Foundation for expressing Strata-class kernels
- **G1 + G2**: OPT-C01, C03, C04, C07, Q05
- **G3 + G4**: OPT-C09, O01, O02, O03, O04
- **G7 + G10**: OPT-M05, M06, M07, Q03, Q04
- **G5 + G6**: OPT-P01
- **Launch floor**: OPT-O06, O07, B03, B07
- **Headroom P0**: OPT-A09 (device self-calibration),
  O13 (transparent submission/auto-graph) (B17 landed — §2.8.14; O12 core landed — §2.8.15)

#### P1 — Compute, numeric contracts and tuning
- **G8 + G9**: OPT-T02, T04, T05, T09, T10, B16
- **G10 + G7**: OPT-Q06, T12, M04
- **G11 + G12**: OPT-A03, A05, S06, S07, B06 (M09, A06, A04 landed)
- **Codegen stability**: OPT-O09, P05 (C10 landed)
- **Headroom P1**: OPT-C11 (persistent compile cache), C12 (vector-width
  polymorphism), M14 (pinned staging + async DMA), T13 (CPU matrix engines), B19 (CPU topology)
- **Strata main-repo additions (§8.12)**: OPT-A07 (quality-gated device default profiles),
  O14 (optimization-tier contract & variant selection), B20 (device/driver errata guard registry)

#### P2 — Ecosystem and heterogeneous orchestration
- OPT-T06, T11, P04, S09, B13, B14

### 6.3 Update Protocol and State Change Log

#### How to update an item

1. Change only the `Status` cell (and, when needed, `AgCompute Counterpart` / `Acceptance & Verification`)
   in the §5.3 row for a stable `OPT-*` ID. Never renumber or delete a row.
2. Attach **concrete evidence**: commit hash, test name, and the backends actually measured.
   A status may not be promoted on code inspection alone — use `VALIDATION PENDING` until tested.
3. Update §5.2 dashboard counts (or regenerate them from the table) and, if a priority/gap changes,
   refresh §6.1 and §6.2.
4. Append one line to the state change log below with date, ID, old → new status, evidence, and commit.
5. Commit using a Chinese Conventional Commit message (`docs:` prefix), one logical group per
   commit; do not push unless asked.

#### State change log

| Date | ID | Transition | Evidence | Commit |
|---|---|---|---|---|
| 2026-12-29 | All 108 items | Initial baseline | Audit of `include/`, `src/`, `tests/`, `docs/` in `D:/bing/agCompute` vs `D:/bing/Strata-gfx906`; CPU ctest 17/17, CPU/CUDA/OpenCL local benchmarks | `ed0b26f` (research), this tracking baseline |
| 2026-12-29 | OPT-B04 | `PARTIAL` → `IMPLEMENTED` | Re-check confirmed `k_lane_id() & 31` is the documented 32-lane subgroup contract (`docs/API.md`, `src/hip/hip_type_utils.c`), not a bug; `__shfl_*` defaults to 32-lane subgroups on wave64 | `082ebd6` + this commit |
| 2026-12-29 | OPT-S04 | `IMPLEMENTED` (hardened) | `ace_device_get` now rejects negative `idx` in `src/core/engine_device.c`; `tests/test_api.c` adds `ACE_DEVICE_ALL` and `ACE_DEVICE_CPU` negative-index assertions | negative-index fix commit (2026-12-29) |
| 2026-12-30 | OPT-C04 | `PARTIAL` → `IMPLEMENTED` | `ace_device_guards_prelude` injects `ACE_ARCH_IS`/`ACE_ARCH_AT_LEAST`/`ACE_WAVE_SIZE`/`ACE_HAS_*` on all five backends; `test_arch_guards` 8/8 (CPU/CUDA/OpenCL/HIP/Vulkan host-parity probes) | `9c46f17` |
| 2026-12-30 | OPT-T04 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `ACE_DEVICE_CAP_*` bitmask + `ace_device_props_t.capabilities` + JIT `ACE_DEVICE_CAPS`/`ACE_HAS_*` single source; `test_arch_guards` probes 6–7 on all five backends | `fd2cd48` |
| 2026-12-30 | OPT-O03 | `PARTIAL` → `IMPLEMENTED` | `ace_device_suggest_grid()` (compute_units × ceil(max_threads_per_cu/block), conservative fallback 1); `test_perf_primitives` `persistent_grid` exactly-once coverage | `c3cf6a6` |
| 2026-12-30 | OPT-M04 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `k_nt_load`/`k_prefetch` (CUDA `__ldcs` + PTX L2 prefetch; documented degradation elsewhere); `test_perf_primitives` `nt_load_probe` | `c3cf6a6` |
| 2026-12-30 | OPT-M05 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `k_swizzle_xor`/`k_lds_pad` shared prelude + `ace::cpu` twins (GLSL-compatible); `test_perf_primitives` `layout_parity` bijection check | `c3cf6a6` |
| 2026-12-30 | OPT-T09 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `engine_cpu_isa.c`: `ace_cpu_isa_caps()` + `ACE_FORCE_CPU_ISA` downgrade-only override + runtime function table; `ace_cpu_dot4_i8` portable/AVX2 dispatch; `test_cpu_isa` registered twice (default + `ACE_FORCE_CPU_ISA=base`) | `bb6ddad` |
| 2026-12-30 | OPT-O06 | `PARTIAL` → `IMPLEMENTED` | `bench_launch_floor` on 8 local devices: batch-32 async floor CUDA 1.61 / OpenCL 1.69 / HIP 2.27 µs/call (≤2 µs acceptance met on CUDA/OpenCL); small-graph replay slower than batched submit — decode-window-scale graph validation moved to O13 | `8a7da70` |
| 2026-12-30 | OPT-O10 (new) | `NOT IMPLEMENTED` → `IMPLEMENTED` | Internal `ace_device_auto_launch_1d` + cached `ace_kernel_needs_block`; `test_launch_geometry` + `bench_launch_geometry` A/B (CPU 1.41×, CUDA/OpenCL small gain) on CPU/CUDA/OpenCL/Vulkan | `8776862` |
| 2026-12-30 | OPT-B16 | `NOT IMPLEMENTED` → `PARTIAL` | Auto block convergence `[32,64]` for CPU software-SIMT block kernels via OPT-O10; generic end-of-block barrier still present | `8776862` |
| 2026-12-30 | OPT-M08 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT` five-backend primitive; `test_async_copy` 12 cases PASS on CPU/CUDA/OpenCL/Vulkan ×2 (5 devices); sm_80+ `cp.async` and HIP code-level aligned only | `1f1de65` |
| 2026-12-30 | OPT-B02 | `PARTIAL` → `IMPLEMENTED` | Portable double-buffered 4-tile SMEM pipeline `tests/test_pipeline.c` built on M05 + M08; `Pipeline_Test` PASS on CPU/CUDA/OpenCL/Vulkan ×2 (5 devices); sm_80+ hardware overlap still unmeasured | `1f1de65`, `66ae1f6` |
| 2026-12-30 | OPT-O10 / OPT-B16 | `IMPLEMENTED` (refined) | CPU software-SIMT block team size refined from `[32,64]`/`4×compute_units` to power-of-two `[4,64]` at ~half hardware concurrency; CPU A/B improves 1.41× → 2.69×; `test_launch_geometry` + `bench_launch_geometry` 25/25 | `12cd194` |
| 2026-12-30 | OPT-M09 | `NOT IMPLEMENTED` → `IMPLEMENTED` | Core-internal best-fit device buffer reuse pool (no public API, `ACE_BUFFER_POOL=0` A/B); `test_buffer_pool` + `bench_buffer_pool` PASS on 5 devices; CUDA/Vulkan repeated alloc/free ~500–600 µs → ~0.1–0.2 µs | `29b6e70` |
| 2026-12-30 | OPT-O11 (new) | `NOT IMPLEMENTED` → `IMPLEMENTED` | Vulkan descriptor-set value caching + up to 32 dispatches per stream batch, with flush+wait before descriptor mutation or pipeline rebuild; `bench_launch_floor` async 201→5.02 µs/call (GTX 960M) and 204→13.23 µs/call (Intel HD 530); `ctest` 25/25 | `8efd5ee` |
| 2026-12-30 | OPT-B18 (new) | `NOT IMPLEMENTED` → `IMPLEMENTED` | Lightweight CPU generation barrier with adaptive spin and thread-private context replaces libgomp `#pragma omp barrier` in blocked dispatch and `BARRIER()`; 4-thread barrier 153.6→0.34 µs, CPU block kernel 327→1.6 ms/launch; `ctest` 25/25 | `5b22971`, `da935db` |
| 2026-12-30 | OPT-P05 | `PARTIAL` → `IMPLEMENTED` | Vulkan `vk_stream_launch_host_func` (flush+wait then host-ordered callback) + `test_runtime.c:stream_host_func` covering all 5 local devices; `ctest` 25/25 | `96bdec1` |
| 2026-12-29 | build | CUDA 12 compatibility | `cuGraphInstantiateWithFlags` for CUDA 11+ (CUDA 12 removed `_v2` symbol); current host rebuilt, `ctest` 25/25 on 5 devices | `0a2db50` |
| 2026-12-29 | OPT-B16 | refined (`PARTIAL`) | CPU 1D fast indexing (`vec_add` 1.36→2.10 GB/s); multi-team concurrent blocks measured and reverted (HT contention: barrier-heavy kernels ~2× slower); `bench_launch_geometry` buffer/warm-up fix → auto vs fixed-256 0.35–0.39 vs 10.1–12.1 ms/launch (~29–31×) | `b2d1670` |
| 2026-12-29 | OPT-B18 | refined (`IMPLEMENTED`) | x86 `pause` spin hint + oversubscription-aware yield (16-thread barrier 73.2→14.7 µs, 8-thread 5.8→3.9 µs); `ctest` 25/25, wall 144.5→121.9 s | `81f2dac` |
| 2026-12-29 | OPT-B16 | refined (`PARTIAL`) | CPU 1D contiguous-range execution entry (`ace_cpu_thread_range_fn_t` / `ace_cpu_dispatch_range`): per-thread range, incremental coordinate update, direct member call (no per-element indirect call); `bench_backends CPU` vec_add 2.10→6.77–7.10 GB/s, gemm_fp32 0.18→0.40–0.48 GFLOPS; auto vs fixed-256 0.435 vs 14.3 ms/launch (~33×); `ctest` 25/25, wall 126.0 s | `fbdc828` |
| 2026-12-29 | OPT-B16 | refined (`PARTIAL`) | CPU range entry preloads kernel arguments into a local tuple before the loop (`cpu_load_member_args` / `cpu_call_member_loaded`), keeping reference parameters by reference; `bench_backends CPU` vec_add 6.7–8.7 GB/s, fma_peak_est 3.7–4.2 GFLOPS (host-noisy); `ctest` 25/25, wall 123.6 s | `af5272e` |
| 2026-12-29 | OPT-O02 | refined (`PARTIAL`) | CUDA auto-fills `max_threads` from launch block size so NVRTC emits `__launch_bounds__` (HIP parity); M1 `bench_backends CUDA` gemm_fp32 1145.7→1204–1229 GFLOPS (+5–7%), vec_add/fma unchanged; `ctest` 25/25, wall 123.6→149.0 s (extra JIT variants for multiple block sizes) | `9d7835b` |
| 2026-12-29 | OPT-T10 | refined (`PARTIAL`) | FP16/BF16 bit conversion moved to header-inline `ace_detail_*` helpers shared by exported API and `ace::fp16/bf16` operators; `ctest` 25/25, wall 149.0→117.5 s (`Qwen4_Kernel_Test` 48.5→29.2 s, `Data_Type_Test` 6.9→5.8 s, `Mixed_Dtype_Test` 6.9→6.0 s) | `4b9efb6` |
| 2026-12-29 | OPT-M13 (new) | `NOT IMPLEMENTED` → `IMPLEMENTED` | Vulkan allocator prefers `DEVICE_LOCAL` memory; reusable per-device staging buffer + `vkCmdCopyBuffer` for host transfers, cached-staging readback for write-combined mappings, direct `vkCmdCopyBuffer` D2D; M1 GTX 1050 Ti `vec_add` 11.67→80.82 GB/s, `gemm_fp32` 77.8→870.7 GFLOPS, `d2d` 0.05→41.0 GB/s; UHD 630 no regression; `ctest` 25/25 | `f39d4ed` |
| 2026-12-29 | OPT-T10 | refined (`PARTIAL`) | CPU `k_fma` → header-inline `std::fma`, all `k_*` half/bf16 conversions → `ace_detail_*`; removed unused `ace_cpu_fma` and 4 `ace_cpu_*` conversion exports; `fma_peak_est` 3.89→5.32 GFLOPS, `vec_add` 7.50→8.13 GB/s; `ctest` 25/25, wall 137.3 s | `894e9f9` |
| 2026-12-29 | OPT-M13 | refined (`IMPLEMENTED`) | Pooled one-shot command buffer for staging copies (`cmd_busy` atomic), `vk_copy_async` delegates to `vk_mem_copy` removing duplicated transient pool; `ctest` 25/25, wall 137.3→125.4 s | `e621fd9` |
| 2026-12-29 | docs | dedup + device inventory | Added `docs/DEVICES.md` (single source for supported/verified devices); deduplicated README/BACKEND_STATUS/API/PERFORMANCE/ROADMAP sections to reference it and the tracker | this commit |
| 2026-12-29 | OPT-C10 | `NOT IMPLEMENTED` → `IMPLEMENTED` | CUDA opt-in `ACE_JIT_REPORT=1` reports per-kernel registers, local spills and static shared via `cuFuncGetAttribute`; cached in `cuda_kernel_t`; `ACE_JIT_REPORT=1 bench_backends CUDA` (`bb_gemm_tile` regs=64 local=0 shared=8192), `ctest` 25/25, wall 136.20 s | `77fe50e` |
| 2026-12-29 | OPT-A06 | `PARTIAL` → `IMPLEMENTED` | `tests/lib/ace_ab.h` + `tests/test_ab_harness.c`: restart-per-arm child processes, median of 5 trials, bit-exact output-equality gate; `AB_Harness_Test` PASS on two internal-switch pairs (`ACE_BUFFER_POOL`, `ACE_FORCE_CPU_ISA`), negative result for single-call AVX2 `dot4_i8` logged in §2.8.11; full `ctest` 26/26, wall 133.20 s | `add1446` |
| 2026-12-29 | OPT-T10 / OPT-T09 | refined (`PARTIAL` / `IMPLEMENTED`) | `k_dot4_i8` / `k_vdot4_i8` header-inline via `ace_detail_dot4_i8`; removed slower single-call AVX2 `dot4_i8` dispatch; 2M packed calls 76.171→19.125 ms (3.98×, bit-exact), single dot4 40.932→8.054 ms (5.08×); `test_cpu_isa` + `AB_Harness_Test` parity PASS, full `ctest` 26/26 | `17da5e7` |
| 2026-12-29 | OPT-T09 / OPT-T10 | refined (`IMPLEMENTED` / `PARTIAL`) | `ACE_CPU_ISA_FMA` bit + runtime FMA3 dispatch in `ace_detail_fma` (`k_fma`), avoids libm `fmaf` call; 10M dependent FMAs 31.429→20.617 ms (1.52×, bit-exact); `AB_Harness_Test` gates `base` vs `all` bit equivalence + 100k random/edge parity | this commit |
| 2026-12-30 | Headroom research | docs | Added the per-device large-gain headroom analysis (now §3–§4); new tracker items C11, C12, O12, O13, M14, T13, A09, B19 (`NOT IMPLEMENTED`); B17 `P1`→`P0`; B13/T02/T05/T06/T10 notes updated with industry evidence; dashboard corrected 112→120 rows (previous 113 double-counted), backlog 37→45; gap index adds G13–G15 | `6188057` |
| 2026-12-30 | docs | four-document merge + Strata main repo analysis | Merged `PERFORMANCE_RESEARCH.md`, `PERFORMANCE_MECHANISMS_RESEARCH.md` and `PERFORMANCE_OPPORTUNITIES.md` into this single `PERFORMANCE.md` (old files removed, all repository references updated); added §8 deep analysis of `D:/bing/strata` (v0.2.46); enriched evidence for A03/A09/A06/C12/M07/M09/M14/O12/O13/Q05/Q06/S05/S06/S07/T02/T05/T10/T12/T13/B13/B17/B19 | this commit |
| 2026-12-30 | OPT-A07 | `OUT OF SCOPE` → `NOT IMPLEMENTED` | Reclassified after the Strata main repo analysis: framework-internal per-device default configuration profiles are in remit (the user-visible env switch table is not); acceptance requires quality-gated entries and user-override-wins semantics | this commit |
| 2026-12-30 | OPT-O14 (new) | `NOT IMPLEMENTED` | Strata main `provider.hpp`/`capabilities.hpp`: value-type optimization-tier contract (`portable`/`family`/`device`), `OperationSupport`, `DeviceLimits` with 0 = unknown; ACE has capability bits but no tier/support query or variant registry | this commit |
| 2026-12-30 | OPT-B20 (new) | `PARTIAL` | Strata main driver/hardware errata guards (bounded spins, 2 MiB duplicate-page check, `-fp-model=precise`, THP/KFD reset avoidance, `SYCL_CACHE_PERSISTENT=0`); ACE has ad-hoc workarounds (B09/B10/B13) but no unified device/driver-keyed guard registry | this commit |
| 2026-12-30 | OPT-B17 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `include/ace.h`: instance-member coordinates remove per-element `thread_local` writes from `_ACE_CPU_RANGE_BODY`; GCC x86-64 baseline + AVX2+FMA multiversioning (`fp-contract=off`) selected by `ace_cpu_isa_caps()`; MinGW `fmaf` fallback fixed to double-intermediate single rounding; M2 vec_add 9.38→17.8–18.9 GB/s, fma_peak_est 1.78→324–366 GFLOPS, `CPU_ISA_Tiers_Test` + `AB_Harness_Test` bit-identical gates | `b8522cb` |
| 2026-12-30 | OPT-B17 (continuation) | refined (`IMPLEMENTED`) | Clang x86-64 now also emits the AVX2+FMA variant (`#pragma clang attribute push(target("avx2,fma"))` + `#pragma clang fp contract(off)`), enabling the tier on the llvm-mingw build; M1 Clang `fma_peak_est` 5.22→53.02 GFLOPS (~10.2×), vec_add unchanged 17.1–17.8 GB/s, `CPU_ISA_Tiers_Test` bit-identical base/avx2/default, full `ctest` 27/27; negative result logged for CUDA pinned staging probe (§2.8.15, reverted) | this commit |
| 2026-12-31 | OPT-A09 / OPT-B13 | `NOT IMPLEMENTED` → `PARTIAL` | OpenCL: first-use compile-and-run subgroup correctness self-probe (same built-ins as native path, scalar reference check; failure/mismatch falls back to wave=1; probed width adopted; `ACE_OCL_SUBGROUPS=0/1` debug override only) — internal mechanism, no new public tuning API; CPU physical cores + Vulkan vendor-extension CU from `fb0ef43` now tracked under A09; `tests/test_device_calibration.c` (`Device_Calibration_Test`) verifies kernel wave view, shuffle exchange semantics and env override on all 8 local devices | this commit |
| 2026-12-31 | OPT-C11 | `NOT IMPLEMENTED` → `IMPLEMENTED` | Persistent cross-process compiled-artifact cache implemented internally (no caller tuning API): shared core cache with 128-bit content key, integrity-checked header, atomic writes and size/count LRU trim; CUDA PTX / HIP code object / OpenCL program binary / Vulkan SPIR-V hooks; corrupt or incompatible artifacts fall back to recompilation. Local first-invoke latency (cold → warm, separate processes): CUDA 27.4→1.4 ms, HIP 167.6→15.6 ms, OpenCL 31.0→2.0 ms, Vulkan NVIDIA 64.2→1.6 ms. `tests/test_compile_cache.c` (`Compile_Cache_Test`) verifies store/hit/corrupt-fallback/`ACE_CACHE=0`/key isolation per available JIT device | this commit |
| 2026-12-31 | OPT-B19 | `NOT IMPLEMENTED` → `PARTIAL` | CPU block-level dispatch now executes multiple block groups concurrently inside one OpenMP team (per-group barrier + shared-memory slice, correct semantics for BARRIER/ACE_SHARED), and large-input CPU auto geometry selects block=4 so non-power-of-two core counts fill all cores; combined with earlier physical-core `compute_units` (fb0ef43). Local block-reduction A/B at n=1,048,576: 99.5 ms/launch (block=4, 5 groups) vs 296.9 ms/launch (block=16, 1 group) = 2.98×. Shared-memory overflow tracking moved to an atomic flag so any group's overflow is observed. `test_launch_geometry` adds `concurrent_block_groups` across all 8 devices; portability suite unchanged | this commit |
| 2026-12-31 | OPT-M13 | refined (`IMPLEMENTED`) | Vulkan staging/memory policy: cached non-coherent host staging fallback with explicit flush/invalidate (`vkFlush/InvalidateMappedMemoryRanges`), heap-size-aware device-local choice for regular and managed buffers (avoid tiny BAR windows; keep UMA direct mapping), managed memory coherent/cached preference. Local `bench_backends VULKAN`: Intel ARL d2h 0.18→8.31 GB/s, d2d 6.31→21.23 GB/s; NVIDIA A3000 d2d 83→95 GB/s, memset 22.6→176.7 GB/s; RADV/llvmpipe unchanged; `Memory_Test`, `Async_Copy_Test`, `Pipeline_Test`, `Native_Interop_Test` pass | this commit |
| 2026-12-31 | OPT-O06 / OPT-M14 | `IMPLEMENTED` (refined) / evaluated negative | Vulkan `vk_wait_fence_fast` bounded-poll wait replaces blocking `vkWaitForFences` in sync launch, stream/event sync: NVIDIA A3000 sync launch 34.5→21.8 µs (1.58×), RADV 37.0→31.9 µs, event round-trip NVIDIA 26.0→17.9 µs; `bench_backends VULKAN`. OPT-M14 pinned/async host transfer locally measured negative (link already saturated at ~6.5 GB/s by pageable path; pinned staging adds host memcpy; Vulkan chunk pipeline no stable gain, experiment reverted) and documented in the M14 row | this commit |
| 2027-01-01 | OPT-O12 | `NOT IMPLEMENTED` → `IMPLEMENTED` | Internal hotspot-triggered (default on, `ACE_AUTOTUNE=0` to disable) launch/compile autotuner in `src/core/engine_autotune.c`: private-buffer snapshot sessions on dedicated internal stream with event bracketing, untimed warm-up + min-of-batches timing, bit-exact + ≥3% gain + back-to-back confirmation gates, per-key negative-result caching, persistence and version-guarded offline seed loading; hooked only into auto-geometry branches of `engine_kernel.c` (explicit launch/compile configs always win); `ace_device_props` static hardware cache cuts CUDA prop query 443.9→0.34 µs. `tests/test_autotune.c` (`Autotune_Unit_Test`, `Autotune_Online_Test`) + `bench_autotune` (`Autotune_Bench_Test`); M3 hot reduction 1.45× CUDA, 1.50–1.63× HIP, 1.11× OpenCL; cold resolve 120–134 ns; full `ctest` 34/34 on M3 (CPU/CUDA/OpenCL/Vulkan×4/HIP; Metal untested) | `48eb077` + `7150a8b` |
| 2027-01-01 | OPT-A04 | `NOT IMPLEMENTED` → `IMPLEMENTED` | `tools/ace_tune_configs.c` (`bin/ace_tune_configs`) shape-sweep calibration utility sharing O12 measurement session and gates over 4 built-in portable kernels; emits atomic version/device/kernel-hash guarded `# ACE-AUTOTUNE-TABLE v1` tables (`--out`/`--emit-table`) consumed by O12 (`ACE_AUTOTUNE_TABLE`), `--verify` re-measurement (rc 0 pass / 1 verify fail / 2 guard mismatch); M3 CUDA gated entry verified 18.14% vs recorded 18.71%, cross-device CPU table on CUDA rejected rc=2; `Calibration_Tool_Test` in CTest | `0bf6b47` + `7150a8b` |
| 2027-01-01 | OPT-A09 | refined (`PARTIAL`) | Internal effective-parallelism calibration probe (`src/core/engine_calibration.c`): portable dependent-FMA probe launched through backend ops finds the compute-saturation thread count, persisted as checksummed `# ACE-CALIBRATION v1` files keyed by the O12 device guard; consumed by `ace_device_suggest_grid()` as a lower bound fixing Vulkan placeholder `compute_units=1`. M3 probe results: CUDA/OpenCL/HIP 16384, Vulkan NVIDIA 4096 / RADV 8192 / Intel ARL 2048 / llvmpipe 1024; `Device_Calibration_Test` 24/24 + `Calibration_Persist_Write/Read_Test` + `Calibration_Disabled_Test`; full `ctest` 41/41 on 8 devices (43.8–50.7 s; Metal/Windows untested). Remaining: bandwidth/block-sweep probes, autotune consumption | this commit |
| 2027-01-01 | OPT-O12 / OPT-O03 / OPT-A09 | refined | Persistent-grid candidates for grid-stride kernels (`NBLOCKS`/`GRID_X` in source): grid = `ace_device_suggest_grid()` (prop + OPT-A09 calibrated bound) ×1/×2/×4 below the full grid, persisted as 18th table column with 15/17-field legacy parsing, applied through `ace_autotune_resolve()` and clamped per shape; fixes to two session/guard bugs found while validating: (1) device guard-hash cache keyed by pointer reused the previous device's hash after `ace_device_release()` (new `instance_id` / template `serial`), (2) measurement sessions now device-sync after default-stream host-copy restores before launching on the non-blocking internal stream (previously intermittent CUDA bit-exact failures). `bench_autotune` `grid_stride` n=131072: OpenCL 512→128 1.15×, CUDA 512→192 1.14× when grid wins, Vulkan Intel 2.2× one run, llvmpipe 1.0–3.7× across runs, HIP/RADV/NVIDIA ~1×; `Autotune_Unit_Test` 64/64 (12× repeat stable), full `ctest` 41/41 on 8 devices (48.2 s; Metal/Windows untested). Remaining: vector-width dimension, tuned-gate order/drift robustness | this commit |

| 2027-01-01 | OPT-C12 | `NOT IMPLEMENTED` → `IMPLEMENTED` | Device-agnostic vector-width polymorphism: `ACE_VEC_WIDTH` / `ACE_VEC_LOAD` / `ACE_VEC_STORE` DSL in `include/ace.h` and CUDA/HIP/OpenCL/Vulkan preludes (native aligned `float2`/`float4` / `vload2`/`vload4` with scalar bounds-checked fallback; GLSL coalesced scalar), `ace_compile_config_t.vector_width` + `ACE_COMPILE_KNOB_VECTOR_WIDTH` + cache key, O12 candidates {2,4} for kernels referencing the vector macros, 19th persisted column (15/17/18 legacy parsing), 64-candidate arrays; `Autotune_Unit_Test` 80/80 (2 new vector cases across 8 devices), `Portability_Test` 290 passed, full `ctest` 41/41 (45.66 s; Metal/Windows untested); `bench_autotune vec_scale` CPU 1.157×, Vulkan NVIDIA 1.024×, CUDA/OpenCL/HIP 0.94–0.99× (scalar kept, no regression) | this commit |

| 2027-01-01 | OPT-O01 | `PARTIAL` → `IMPLEMENTED` | Device-independent `ACE_SHARED_DYN(type,name,count)` declaration: `ace_launch_config_t.shared_mem` / `kernel_def.shared_mem` carried into compile macros and all cache keys; CUDA/HIP auto >48 KB dynamic shared opt-in + carveout attributes; OpenCL/Vulkan/CPU equivalent compile-time-sized or allocated shared semantics; fixes OpenCL byte-count injection outside `config`, Vulkan `hoist_shared_decls()` for `ACE_SHARED_DYN`, and SPIR-V cache key missing `shared_mem`. `Dynamic_Smem_Test` 32 passed / 0 failed / 8 skipped (CUDA/HIP 64 KB + carveout verified), full `ctest` 42/42; Metal/Windows untested | `07edead` |

| 2027-01-01 | OPT-A09 | refined (`PARTIAL`) | Streaming bandwidth + block/vector-width sweep probe (`ace_calib_bw_probe`) reusing the OPT-C12 `ACE_VEC_WIDTH` DSL on a 32 MiB buffer with single-pass timed launches; persists `# ACE-CALIBRATION v2` (v1-compatible, FNV checksummed, O12 device guard) adding `sustained_bw_mbps` / `preferred_block` / `preferred_vector_width` to `ace_device_calibration_t`; calibrated `preferred_block` and `preferred_vector_width` now seed O12 block candidates and vector-width candidate order under the unchanged bit-exact + ≥3% gain gates. M3: CUDA 566338 MB/s/256/4, OpenCL 253514/256/4, Vulkan NVIDIA 561387/256/4, RADV 589015/512/2, Intel ARL 124298/512/4, llvmpipe 10641/256/4, HIP 788356/512/4; `Device_Calibration_Test` 24/24 + persist v2/v1 + corruption fallback + disabled, full `ctest` 42/42 on 8 devices (Metal/Windows untested). Remaining: occupancy/VGPR-aware derivation | this commit |

### 6.4 Verification Coverage and Limitations

- **Measured locally**: M1 Windows host (2026-12-29, Core i5-8300H 4C/8T, CPU + CUDA
  GTX 1050 Ti NVRTC 12.9 sm_61 + OpenCL Intel UHD 630 + Vulkan Intel UHD 630/GTX 1050 Ti,
  SDK 1.4.370.0): full `ctest` **26/26 passing** on 5 devices (after the A/B harness and
  `ACE_JIT_REPORT` additions). M2 Windows host (2026-12-30, Core i7-6700HQ 4C/8T, CUDA GTX 960M
  NVRTC 11.8 + OpenCL NVIDIA ICD + Vulkan GTX 960M/Intel HD 530): 20/22 `test_*.exe` PASS with
  `CPU_ISA_Tiers_Test` + `AB_Harness_Test` bit-identical; 2 pre-existing environment failures
  (`test_portability` `shared_adaptive [OPENCL]` needs 0xc010 bytes > NVIDIA ICD's 0xc000 shared
  limit; `test_runtime` `adaptive_alloc_and_hints [CUDA]` `alloc_async` failure). Linux 8-device
  baseline (M3) passed 22/22. Full device inventory and capabilities: `docs/DEVICES.md`.
- **Not measurable locally**: HIP/ROCm (gfx906), Metal (Apple Silicon), Hopper/Blackwell
  (sm_90+/sm_100), Intel Xe/XMX, CUDA sm_80+ `cp.async` execution, Vulkan cooperative matrix.
  Claims about those devices come from `D:/bing/Strata-gfx906` / `D:/bing/strata` documents/code or
  industry sources and are explicitly marked as such; OPT-M08's CUDA sm_80+ and HIP paths are
  code-level aligned but not locally executed.
- **`OUT OF SCOPE` is a disposition, not a dismissal**: every such row names the ACE enabling
  mechanism. If an enabling mechanism is missing, its own row carries the actionable status.
- **External "ACE" A/B data caveat**: `engine/docs/ACE_INTEGRATION.md` in `D:/bing/Strata-gfx906`
  compares Strata against an external `agierCompute` runtime with built-in `ace_llm_*` kernels,
  **not** the current `D:/bing/agCompute` tree. It is used as design evidence only.
- **Strata main repo scope (§8)**: `D:/bing/strata` (v0.2.46) is a reference project; all numbers in
  §8 are Strata's own measurements on its named hardware, not agCompute measurements. They are used
  for mechanism design and order-of-magnitude reference; each transferable item is mapped to an
  `OPT-*` row with an agCompute acceptance test.

---

## 7. Industry Research and Performance Model

> This part (formerly Volume I) is the industry and case-study survey behind the mechanisms in
> §3–§4 and the tracker in §5. It covers (1) industry practice across 2024–2026, (2) device-level
> optimization principles, (3) back-end-specific techniques for CPU / CUDA / HIP / Vulkan / OpenCL /
> Metal, and (4) a deep case study of the local `D:/bing/Strata-gfx906` project, including its
> direct A/B comparisons against an external "ACE" engine.
>
> Evidence discipline: every quantitative claim states its source and measurement conditions.
> Industry numbers from secondary sources are treated as order-of-magnitude references, not as
> reproducible local benchmarks. Local Strata numbers are real measurements on MI50 (gfx906) and
> other named machines; agCompute numbers are from §2 on this Windows/Linux host set.
>
> **Important scope note**: `engine/docs/ACE_INTEGRATION.md` in `Strata-gfx906` compares Strata
> against an external "ace (AgierCompute)" runtime that ships built-in LLM kernels
> (`ace_llm_moe_gu`, `ace_llm_moe_down`, `ace_llm_rmsnorm`, `ace_gdn_scan`,
> `ace_gemv_q8_0_batch_lds_body`, `ace_set_active_stream`). That runtime is **not** the current
> `D:/bing/agCompute` workspace (which has no `ace_llm_*` built-ins; see `src/core/`). Its A/B
> results are still highly actionable as design evidence for ACE, but must not be reported as
> measurements of the current agCompute tree.

### 7.1 Executive Summary

1. **The governing law is memory traffic, not peak FLOPS.** Training is bounded by the memory wall plus
   the communication wall; inference Prefill is compute-bound while Decode is HBM-bandwidth-bound. Every
   successful optimization family attacks one of: bytes moved (quantization, KV compression, fusion,
   weight layout), useful work per byte (tiling, tensor cores, batching/speculative decoding), or exposed
   latency (launch overhead, synchronization, scheduling).
2. **Kernel-level wins do not automatically become end-to-end wins.** Strata's gfx906 campaign recorded
   as many negative as positive A/B results (online-softmax attention, i8-tile full-wave unrolling,
   GDN `PP=2`, loop unroll hints); the main-repo campaign (§8.11) adds more (batched DMA default-off,
   `PF_FUSED` slower on 48-SM SM120, `pcie-frac` inert on Intel xe). The reason is consistently either
   compiler codegen regression, changed wave occupancy, or a hotspot smaller than assumed. A disciplined
   per-phase GPU-event timing breakdown plus restart-per-arm A/B is the precondition for any optimization.
3. **The highest-leverage gaps for agCompute are at the system/kernel boundary, not the JIT translator:**
   - launch/sync floor (Strata measured a ~4.7 µs per-call floor on ACE for small GEMVs; agCompute's own
     `bench_backends` shows 12–15 µs CUDA sync launch vs 0.10 µs CPU launch);
   - fused, format-aware LLM kernels (packed Q8_0/Q4_K/Q5_K, small-M/batched GEMV, grouped MoE, GDN/SSM,
     split-KV attention) rather than generic scalar primitives;
   - activation ABI alignment (int8/Q8_1 vs F32 activations: 4× activation bytes);
   - architecture-specific tuning (gfx906 wave64/LDS/VGPR, rocBLAS solution tables, Hopper/Blackwell
     async pipelines, Vulkan cooperative matrix, Metal 4 tensor API).
4. **Cross-backend semantic consistency is a competitive advantage, but must not freeze performance.**
   ACE's uniform `ACE_T`/`ACE_T2` placeholder model, unified `sizes` contract, common event/stream
   semantics, and `ACE_DEVICE_LIB` give a clean portability base. Performance-specific paths should be
   exposed as measured, documented capabilities (compile config, device capability macros, auto-tuned
   kernels) rather than silent backend divergence.

### 7.2 Fundamental Performance Model

#### 7.2.1 Roofline and Arithmetic Intensity

For a kernel with `F` FLOPs and `B` bytes moved from/to HBM:

```
T >= max(F / Peak_FLOPS, B / Peak_BW)
AI = F / B   (FLOPs/byte)
```

- Ridge point `Peak_FLOPS / Peak_BW`: H100 FP16 ≈ 989 TFLOPS / 3.35 TB/s ≈ 295 FLOP/B;
  MI50 FP16 ≈ 13.8 TFLOPS / 1.02 TB/s ≈ 13.5 FLOP/B (illustrative; check exact SKU specs).
- **Decode (M=1)**: a weight element is read once and used in one multiply-add, AI ≈ 1–2 FLOP/B for
  FP16 weights, ≈ 2–4 for INT4/INT8 weights → always memory-bound. Quantization directly multiplies
  effective bandwidth by `bytes_FP16 / bytes_quant`.
- **Prefill / verify (M≥8–64)**: weight reuse across M rows raises AI by ~M, moving GEMMs toward
  tensor cores; this is why Strata's `STRATA_DENSE_I8_TC_MIN_T=4` (tensor-core path for verify width
  T≥4) gave +6.6% decode on long contexts while `MIN_T=2/3` changed logits enough to diverge.
- **Attention**: `O(N²)` compute but `O(N·d)` KV traffic in FlashAttention-style tiling; decode attention
  is again KV-bandwidth-bound, which motivates split-KV (FlashDecoding), KV quantization, and paged KV.

#### 7.2.2 The Four Cost Layers of an ACE Kernel Launch

| Layer | Typical cost | ACE current observation | Dominant fixes |
|---|---|---|---|
| Host API + argument marshalling + cache lookup | sub-µs to few µs | `gateway_hot` 0.16 µs CPU, 12.66 µs CUDA, 8.79 µs OpenCL | cached scalar args (done for OpenCL), persistent handles, graph capture |
| Runtime submission / driver / queue wake | 3–15 µs GPU, 8–110 µs OpenCL | CUDA async 12.46 µs, OpenCL async 8.32 µs / sync 89.38 µs | batch async + one `ace_stream_sync`; CUDA/HIP graphs; avoid per-call sync |
| Kernel execution (compute / memory) | 5 µs–100 ms | Q8_0 2048→512 only ~5–15 µs; GEMM gate/up dominates prefill 30.6% | packed layouts, small-M LDS tiling, vector/non-temporal loads, tensor cores, fusion |
| Data movement between devices / host | PCIe / HBM bandwidth | CPU→CUDA 16 MB 4.17 GB/s after staging reuse | pinned staging, P2P, async overlap, device-role placement |

A key practical consequence from Strata's A/B: when the kernel itself takes 5–20 µs, a fixed 3.7–4.7 µs
runtime overhead is a 20–90% tax. **Small-kernel optimization must start with the launch path, not the
arithmetic.**

### 7.3 Industry Experience Survey

#### 7.3.1 Training Side

| Technique | Mechanism | Representative result / note |
|---|---|---|
| 3D parallelism (DP/TP/PP) + EP | Replicate / shard layers / shard experts; DeepSpeed ZeRO-1/2/3 shards optimizer, gradients, parameters | ZeRO-3 + CPU offload achieved near-linear scaling to 2T params on 1024 GPUs (>157 TFLOPs/GPU) |
| Activation checkpointing + mixed precision | Recompute activations to save memory; BF16/FP16/FP8 compute | Standard for >100B training |
| FlashAttention family | IO-aware tiling + online softmax + backward recompute; O(N²)→O(N) memory | FA1 2–4× and 10–20× less memory; FA2 ~73% A100 peak; FA3 ~740 TFLOPS FP16 / ~1.2 PFLOPS FP8 on H100 (≈75% peak vs FA2's ~35%); FA4 ~1600 TFLOPS/s on B200 (≈71% peak) |
| FP8 training | E4M3 with per-tile (1×128) / per-group (128×128) scaling; BF16 optimizer states | DeepSeek-V3 large-scale FP8 MoE training; ~2× theoretical throughput vs BF16, half memory |
| Communication overlap | DualPipe (fwd/bwd communication fusion), DeepEP (FP8, NVLink↔RDMA, hook-based overlap), Ring/Ulysses sequence parallelism | DeepSeek-V3 trained on ~2048 H800 with ~2.788M GPU-hours, no unrecoverable loss spikes |
| Architecture–system co-design | MLA (low-rank KV, ~70 KB/token in DeepSeek-V3 ≈ 1/7 of LLaMA-3.1), MoE sparsity (671B/37B active), auxiliary-loss-free balancing, MTP | Directly reduces both decode bandwidth and KV memory |

#### 7.3.2 Inference Side

**KV Cache management (largest single lever)**
- **PagedAttention (vLLM)**: fixed pages (16–512 tokens) with a block table; fragmentation from 20–40% to
  near zero, GPU memory utilization 30% → 80–95%, QPS 5–10×; copy-on-write prefix sharing.
- **RadixAttention (SGLang)**: radix tree of shared prefixes with LRU; multi-turn / Agent / RAG workloads
  report up to 5× throughput vs vLLM on Llama-7B multi-turn tests.
- **GQA/MQA**: 32 Q heads / 8 KV heads cuts KV cache ~75% with small quality loss.
- **MLA / linear attention / SSM**: DeepSeek MLA reduces KV to 4–13% of traditional MHA; Mamba-like
  constant-state models trade exact associative recall for linear-time decoding (hybrid is current practice).
- **KV quantization and hierarchy**: FP8 KV, NVFP4 KV (~50% less than FP8, <1% accuracy loss on
  LiveCodeBench/MMLU-PRO/MBPP/Ruler 64K, TTFT up to 3× better), HiCache / NVIDIA Dynamo tiered KV
  across GPU/CPU/storage, Prefix Caching, PD disaggregation (SGLang on 96×H100: 52.3k input / 22.3k output
  tok/s per node, up to 5× output throughput vs naive TP).

**Quantization**
| Format | Hardware | Key property |
|---|---|---|
| FP8 E4M3/E5M2 | Hopper WGMMA | per-tensor or per-128 block scaling; DeepGEMM uses FP32 promotion and CUDA-core two-level accumulation to counter Hopper's ~14-bit FP8 accumulator truncation |
| MXFP4 | Blackwell | 4-bit E2M1 + UE8M0 scale per 32 values; coarser |
| NVFP4 | Blackwell | 4-bit E2M1 + FP8 E4M3 scale per 16 values + FP32 tensor scale; ≤1% accuracy drop vs FP8 on DeepSeek-R1-0528; ~3.5× smaller than FP16, ~1.8× smaller than FP8 |
| INT4 / GGUF K-quants / IQ | Dequant-then-compute on most GPUs | Q4_K_M + imatrix is the quality/throughput knee for local inference (Strata measured top-1 agreement 93.09% vs Q8_0, KL 0.056 for UD-Q4_K_XL) |
| W8A8 / SmoothQuant / AWQ / GPTQ | INT8/INT4 tensor cores or dequant kernels | AWQ protects salient activation channels; SmoothQuant migrates activation outliers to weights (1.40× in TRT-LLM) |

**Speculative decoding**
- Standard drafter: 1.5–2.5×, mathematically lossless under the accept/reject rule.
- EAGLE-2 / EAGLE-3: lightweight feature-level drafter; EAGLE-3 paper up to 6.5×; SGLang on H100
  Llama-3.1-8B MT-Bench: 158 → 244 (EAGLE-2) → 373 tok/s (EAGLE-3).
- P-EAGLE: single-forward parallel drafting, 1.05–1.69× over EAGLE-3 on B200.
- MTP (DeepSeek-V3), Medusa, n-gram/suffix, DFlash / DFlash2.
- Caveats: extra draft VRAM; loses effectiveness when large batches make decode compute-bound; quality of
  drafter and target quantization must be aligned (both at 4-bit can reduce acceptance rate).

**Scheduling and runtime**
- Continuous batching, chunked prefill, prefix caching, CUDA Graph (`FULL_AND_PIECEWISE`),
  Dual-batch Overlap (DBO), Wide-EP, EPLB (expert parallel load balancing), PD separation.
- vLLM V1 + Wide-EP + DBO + EPLB + DeepGEMM/DeepEP reached ≈2.2k tok/s per H200 on CoreWeave H200
  clusters (up from ~1.5k); SGLang PD+EP on 96×H100 ≈ $0.20 / 1M output tokens.
- torch.compile for inference reduces to three things: fusion (fewer HBM round trips), CUDA Graph
  (fewer launches), max-autotune (better GEMM); only pays when shapes are stable and fusable.
- Fusion must be guarded by quality gates: Strata/vLLM experience shows over-fusion can change logits
  enough to alter argmax (e.g., Strata's `STRATA_DENSE_I8_TC_MIN_T=2/3` diverged at token 13).

**Kernel authoring stack**
- CUTLASS 3.x / CuTe → CuTe DSL (CUTLASS 4, Python eDSL, ~20–30× faster compile than C++ templates;
  FA4 written in it), Triton (tile-level DSL with automatic layout/swizzle), cuTile (CUDA 13.1, Tile IR),
  TileLang (for domestic accelerators). Industry is moving from thread-level to **tile-level abstraction**.

**Frameworks**: vLLM (de-facto general standard, V1 default), SGLang (prefix reuse / structured output /
large MoE), TensorRT-LLM (NVIDIA-compiled peak throughput, ~28 min cold compile reported), llama.cpp/ggml
(ubiquitous local backend, 17 backends), MLX (Apple Silicon), KTransformers (CPU/GPU heterogeneous MoE),
LMDeploy / MindIE / CANN (domestic accelerators).

### 7.4 Hardware-Device-Specific Optimization

#### 7.4.1 NVIDIA (Ampere / Ada / Hopper / Blackwell)

| Generation | Key primitives | Optimization pattern |
|---|---|---|
| Ampere sm_80 | `cp.async`, `mma.sync`, `ldmatrix` | software multi-stage pipeline, XOR swizzle for SMEM, `float4/uint4` loads, `__dp4a` INT8 dot, `__launch_bounds__` |
| Ada sm_89 | similar to Ampere + FP8 support | consumer GPU decode, Vulkan vs CUDA trade-offs |
| Hopper sm_90 | TMA, WGMMA (`wgmma.mma_async`), `setmaxnreg`, named barriers, FP8 TC | producer/consumer warp specialization, multi-stage SMEM ring, GEMM–softmax ping-pong, persistent kernels, non-power-of-two tiles (e.g. `BLOCK_N=112` so 128 SMs stay busy), L2 rasterization |
| Blackwell sm_100 | TMA warp (2-CTA multicast), `tcgen05.mma` (UMMA), TMEM 256 KB, hardware block scaling for NVFP4/MXFP4 | 128×128 big tiles, 5-stage async pipeline, conditional softmax rescaling (FA4 skips ~90% rescales), MUFU.EX2 polynomial approximation, `TMEM` for accumulators |
| SM120 (RTX PRO 6000 Blackwell) | different TC layout | SageAttention3 NVFP4 QK+PV with two-level P scaling |

**Practical rules**: address swizzle to avoid SMEM bank conflicts (XOR swizzle on `sq[G][HD]` reduced
2-way LDS.128 to 1-way in Strata's gfx906 kernel); keep TMA strides ≥16-byte aligned; size KV page
blocks to balance prefix-cache granularity vs wide tile fetches (page 16 for cache granularity vs 128/256
for TMA efficiency); CUDA Graph requires stable tensor addresses (`cuMemMap` / persistent buffers).

#### 7.4.2 AMD (GCN/CDNA gfx906, CDNA3/4, RDNA2/3/4)

- **Wave width is the first correctness and performance fact**: CDNA (MI50/MI60/MI300) = wave64;
  RDNA (RX 7000/9000, Strix Halo) = wave32. Assuming 32 on gfx906 is the single most common CUDA→HIP
  migration bug; wave64 changes reduction trees, lane ownership, and VGPR pressure.
- **gfx906 (MI50/MI60/Radeon VII, 60 CU, wave64)**: 16-lane/64-lane ownership, `sdot4`/`dp4a` INT8 dot,
  LDS bank-conflict swizzling, `__builtin_nontemporal_load` for streaming weights, explicit
  `__launch_bounds__` control (default 1024-thread bound forces VGPR≈64 → heavy private-memory spills;
  Strata's `GDN_COMMIT_HI` relaxed to 138 VGPR / 0 spill → 116.8→119.5 tok/s).
- **CDNA3/4 (MI300/355) and ROCm ecosystem**: vLLM ROCm V1 + AITER, `HIP_FORCE_DEV_KERNARG=1`,
  `SAFETENSORS_FAST_GPU=1`, hipBLASLt calibration tables, HIP Graphs, RCCL/Quick Reduce tuning,
  FP8/FP4 support. ROCm's MFU still trails CUDA in large clusters (public reports ~45% vs ~93%).
- **RDNA**: Wave32 WMMA/WMAC, ROCm vs RADV Vulkan trade-off (on R9700, ROCm 7.1 often wins prompt
  processing while RADV Vulkan often wins text generation). ROCm 6.4+ dropped official MI50/gfx906
  support, so gfx906 work must target a compatible ROCm toolchain.

#### 7.4.3 Intel Arc / Xe (SYCL, OpenCL, Vulkan)

- **XMX / ESIMD matrix engines**: Alchemist grouped XMX expert launch raised prompt 1K–6K from
  35.1/61.7/79.3/66.3 to 46.4/83.1/110.4/114.8 tok/s (Strata `docs/INTEL.md`); Battlemage AOT builds
  use oneMKL/XMX with 128K int8 KV at 888 tok/s prefill / 66.6 tok/s decode on a 24–32 GB card.
- **PCIe / host mirror is often the real bottleneck**: A770 behind PCIe 3.0 x4 measured only 1.7–1.8 GB/s
  transfer; moving missing experts to the CPU pool (9–11 tok/s) beat pinned-mirror GPU fetch (2.5 tok/s).
- **Vulkan coopmat**: `VK_KHR_cooperative_matrix` enabled on Intel Xe2; on RDNA3 it can be enabled
  (no longer needing `GGML_VK_DISABLE_COOPMAT`), giving ~+5% token generation with `-fa 1`.

#### 7.4.4 Apple Silicon (Metal)

- Unified memory removes CPU↔GPU copies: MLX reports 20–40% faster and 10–20% less memory than PyTorch
  MPS; M5 adds per-core Neural Accelerators exposed via Metal 4 Tensor API, 120→153 GB/s (+27.5%),
  Apple reports Qwen3-14B-4bit TTFT 4.06× faster than M4 and TGS 1.19–1.27× faster.
- **Prefill is compute-bound (TTFT 4×) while decode tracks bandwidth (+27.5%)** — another direct
  confirmation of the roofline split.
- Strata's Metal engine: M5 Max 128 GB resident model reaches ~1,240–1,460 tok/s prompt and ~50+ tok/s
  decode; a 32 GB M4 streaming from SSD achieves ~9.14 tok/s decode / 109 tok/s 4K prompt, with a
  repacked `<model>.experts` file giving +17% decode and +30% prompt by collapsing 3 reads/expert to 1.
- Metal fast prompt kernels rely on `MetalPerformancePrimitives` (macOS 26+); on macOS 15 prompt drops
  ~10× (60 vs 635 tok/s) unless routed through decode windows.

#### 7.4.5 CPU

- Decode CPU inference is **memory-bandwidth-bound**: multi-channel DDR capacity and bandwidth dominate
  more than core count. Quantized GGUF (Q4_K_M + imatrix) + mmap is the standard baseline.
- **AVX-512 / AVX2 / AMX**: KTransformers uses arithmetic-intensity-aware hybrid kernels — high-ARI
  prefill experts on Intel AMX with 64-byte-aligned, tile-aware weight layouts; low-ARI decode on a
  different path. DeepSeek V3-0324 on a single machine: 17.2 tok/s single batch, 32 tok/s 4-batch,
  >400 tok/s prefill.
- **Synchronization/penalty**: Strata's CPU pool on EPYC 7452 (8-channel DDR4-2400, 106 GB/s) shows
  that when all experts fit in RAM the CPU path can be competitive; when PCIe and host staging dominate,
  CPU misses beat GPU pinned-mirror fetches.

#### 7.4.6 Multi-Device and Heterogeneous Placement

- **PD disaggregation**: prefill and decode have opposite compute/bandwidth profiles → separate hardware
  pools; production in vLLM/SGLang/Dynamo/llm-d.
- **Device roles (Strata `DEVICE_POLICY.md`)**: `hot` (dense weights + KV + hot expert cache),
  `cold` (cold experts), `PLE` (table gather/dequant). Measured on RTX A3000 12 GB + MI50 32 GB:
  `cuda-cpu` 52.28 tok/s decode, `cuda-ram` 27.74 tok/s, `cuda-hip` 102.79 tok/s (MI50 computes cold
  experts and PLE; PLE read drops from 408 ms to 0.1 ms). Async helper pipeline overlaps helper round
  trip with hot-device work: verify pool `plan` 5.610→0.092 ms/round, `run` 0.077→5.278 ms/round.
- **Cross-vendor helper** is engineering-heavy: Strata's single process cannot load HIP and CUDA kernels
  simultaneously; `SPLIT_SERVE.md` cross-brand hand-over is explicitly "not built, not measured".
  ACE's unified multi-backend process model is structurally better positioned here, but transfer and
  consistency costs still dominate for small tasks.

### 7.5 Per-Backend Optimization Guide for AgCompute

#### 7.5.1 Current Baseline

Live per-phase measurements, environment IDs and the latest internal mechanisms are in §2; verified
devices are listed in [`DEVICES.md`](DEVICES.md); per-technique status is tracked in §5.3. This part is
the industry/case-study survey behind those mechanisms; it intentionally does not duplicate measurement
tables.

Baseline mechanisms already implemented when this survey was written: cache key includes
`dtype/dtype2/device-lib version/compile config`; OpenCL scalar-arg value cache (pointer args
deliberately not cached); `CL_QUEUE_PROFILING_ENABLE` removed from default queue; CUDA/HIP sync
launch narrowed to default stream; reusable host staging buffer; `getenv` cached;
`ACE_DEBUG_KERNEL` gating; profiling callback `ace_kernel_profile_set` (host_us only, zero sync
in launch path).

#### 7.5.2 CPU Backend

- **Current**: persistent OpenMP team; `ACE_SHARED`/`BARRIER()` triggers block-level scheduling;
  block reduce/scan uses fixed 2 barriers; `GID/LID/BSIZE` thread-local; CPU primitives exported from
  `ace_core` in `engine_primitives.c` / `engine_cpu.c`.
- **Known semantic constraint**: shrinking the OpenMP team for software SIMT batching broke
  `k_reduce_sum`/`k_prefix_scan` because all `BSIZE` logical threads must hit the barrier together
  (reverted). **Block-level barrier semantics outrank CPU scheduling micro-optimization.**
- **Optimization priorities**:
  1. SIMD vectorization of the generated C++ kernel loops (compile with `-O3 -march=native` when
     available; emit `#pragma omp simd` or explicit AVX2/AVX-512/NEON paths for the inner K loop).
  2. Grid-parallel / row-parallel scheduling that avoids inter-block barriers (see ROADMAP):
     let one logical thread own an independent reduction output so no `ACE_SHARED`/`BARRIER()` is needed.
  3. Native FP16/BF16 compute (`_Float16` / `__bf16` where supported) instead of scalar emulation.
  4. Quantized weight kernels with AVX2/AVX-512 VNNI `vpdpbusd` / AMX tile instructions for high-ARI
     prefill; cache-blocked weight layout (64-byte aligned, tile-aware) matching the instruction width.
  5. Prefer `ace_kernel_launch_async` + batched submission; CPU launch is already 0.10 µs so batching
     mainly benefits mixed CPU+GPU pipelines.

#### 7.5.3 CUDA Backend

- **Leverage existing primitives**: `k_mma_f16_16x32x16` (CUDA sm_80+ `mma.sync.m16n8k16`, portable
  fallback), `k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`, `k_dot4_i8` (`__dp4a`), `k_ldg`,
  `ace_compile_config_t` (`max_threads`, `max_regs`, `opt_level`).
- **Priorities**:
  1. **Graph capture** (`ace_graph_*` already exists on CUDA/HIP): capture decode verify windows with
     stable buffer addresses; measure launch floor reduction from ~12 µs to ~1–2 µs per kernel.
  2. **Persistent kernels + grid-stride workgroups** for small-M GEMV and MoE experts (Strata's Q8P
     uses 640 persistent workgroups and two partial buffers); avoids tail waves and launch floods.
  3. **Packed weight layouts + streaming loads**: Q8_0 planes (`qs` int8 row-major + `d` half row-major)
     with `__ldcs` / non-temporal loads, 16-byte aligned vector reads, LDS activation staging shared
     across warps (`Q8P_SMEM`), multiple rows per block reusing activation in registers (`Q8P_R`).
  4. **Async pipeline for Hopper/Blackwell**: `cp.async` (sm_80) → TMA + WGMMA + warp specialization
     (sm_90) → UMMA + TMEM (sm_100), XOR SMEM swizzle, FP8/NVFP4 block scaling, `setmaxnreg`.
  5. **Tiled GEMM / grouped GEMM**: non-power-of-two tiles to avoid tail-wave SM idling, L2-friendly
     rasterization, FP32 promotion for FP8 accumulation, shape-specialized JIT constants.
  6. **Launch floor**: `HIP_FORCE_DEV_KERNARG`-equivalent kernel-argument optimization, precompiled
     module/handle retention, avoid `cuCtxSynchronize` (already fixed to `cuStreamSynchronize`).

#### 7.5.4 HIP Backend (with gfx906 emphasis)

- **Already present and valuable**: `src/hip/hip_kernel.c:180` auto-generates `__launch_bounds__(launch_threads)`
  when no explicit `max_threads` is given, specifically to avoid gfx906's default 1024-thread bound
  forcing VGPR≈64 with heavy private-segment spills. This is the exact mechanism behind Strata's
  `STRATA_GDN_COMMIT_HI` finding (64 VGPR / 72 spill → 138 VGPR / 0 spill, 116.8→119.5 tok/s).
- **Priorities**:
  1. Make the auto `__launch_bounds__` behavior a documented, tested capability across wave32/wave64
     devices; expose `max_regs` / occupancy hints via `ace_compile_config_t` so callers can tune
     VGPR-vs-occupancy per kernel (Strata's `gdn_step_commit_layers_hi_kernel` precedent).
  2. **wave64-aware codegen**: never hardcode `32` lanes; use `k_wave_size()` / `k_lane_id()`;
     specialize LDS swizzle and reduction trees for wave64 (Strata's `ATTN_QUERY_SWIZZLE` XOR on
     `sq[G][HD]`, `ATTN_REDUCE12` single shuffle-chain reduce-scatter across 12 heads).
  3. **Compiler codegen stability**: Strata found that writing a Q8 packed kernel as a parameterised
     group loop produced a single fall-through loop with batched vector loads (10.1 µs, 439 GB/s),
     whereas folding the stride into `n_in` made LLVM sink bounds checks into exec-mask conditional
     blocks with a branch back edge (45.8 µs, 97 GB/s) — **4.5× from source shape alone**. Keep
     generated kernel templates stable and add codegen regression checks (inspect ISA / timing).
  4. **Non-temporal streaming loads** (`__builtin_nontemporal_load`) for weights; LDS activation reuse
     across warps; two-pass persistent grid over rows.
  5. **BLAS solution tables**: rocBLAS default solution selection can be up to 6× slower on specific
     shapes; Strata's `(arch, rocBLAS version)` shape→solution table for `STRATA_HIP_PROMPT_F16`
     removes this. ACE's gateway already supports native-kernel fallback — a natural place to plug
     calibrated hipBLASLt/rocBLAS solutions with architecture+version guards and fallback on mismatch.
  6. **HIP Graphs + `HIP_FORCE_DEV_KERNARG`** for launch floor; AITER/Triton attention on CDNA3/4.

#### 7.5.5 Vulkan Backend

- **Current**: GLSL 450 + SPIR-V translation, subgroup built-ins (`GL_KHR_shader_subgroup_*`),
  push constants with alignment handling, `sync`/`query`/`wait_event` stream extensions, empty-batch
  event implementation, `pWaitDstStageMask=TOP_OF_PIPE` workaround for Intel ANV/Mesa, debug output
  gated by `ACE_DEBUG_KERNEL`. Known gaps: Vulkan shader driver shuffle behavior can diverge from
  `gl_SubgroupSize` (Intel ARL) → prefer `k_reduce_sum`; Vulkan multi-function source splitting is
  implemented (`src/vulkan/vulkan_type_utils.c`), conformance tests remain.
- **Priorities**:
  1. **Cooperative matrix (`VK_KHR_cooperative_matrix` / `VK_NV_cooperative_matrix`)**: expose an
     optional tensor-core path with capability detection and portable fallback; this is the single
     biggest Vulkan LLM gap vs CUDA/HIP (llama.cpp reports coopmat + `-fa 1` ≈ +5% on RDNA3 and Xe2
     support).
  2. `subgroup_size_control` / `VK_EXT_subgroup_size_control` to select wave32/wave64 explicitly.
  3. Persistent compute workgroups + shared-memory swizzle; minimize push-constant updates (batch
     parameters into a storage buffer when > limits).
  4. Finish multi-function source splitting to enable `ACE_DEVICE_LIB` parity.

#### 7.5.6 OpenCL Backend

- **Current**: scalar-arg value cache (pointer args never cached due to handle reuse bug), subgroup
  path opt-in via `ACE_OCL_SUBGROUPS=1` (default `warp_size=1` fallback), uniform 3D NDRange
  (adaptive dimensions reverted after Intel CPU runtime hangs), profiling disabled on default queue,
  `-DACE_DEVICE_*` and `-cl-fast-relaxed-math` compile options.
- **Priorities**:
  1. **Vectorized tiled GEMM** for Intel SIMD8/16 (`float4`/`vload4`/`vstore4`, local memory tiling
     with bank-conflict padding) — `gemm_fp32` is only 38.55 GFLOP/s on UHD 630, an operator-level
     gap rather than a runtime gap.
  2. Enable `cl_khr_subgroups` when available and align `warp_size` with `ACE_DEVICE_WARP_SIZE`.
  3. Batch submissions + one wait: synchronous launch 89.38 µs vs async 8.32 µs is a 10× runtime tax.
  4. USM / pinned host buffers where supported to cut H2D overhead; OpenCL remains a portability
     fallback rather than a primary performance target (industry-wide consensus).

#### 7.5.7 Metal Backend (currently reserved: `ACE_DEVICE_METAL`, count=0)

- If implemented: use unified memory (zero-copy buffers / `MTLBuffer` with `MTLStorageModeShared`),
  `simdgroup` matrix functions and Metal 4 Tensor API / Neural Accelerators on M5+, `MTLComputePipelineState`
  caching and command-buffer batching (one command buffer per verify window), `MTLHeap` residency sets
  (macOS 15+) for ~3/4 RAM residency, MPS for fast prefill GEMMs where available, and a repacked
  expert layout for SSD streaming. Guard macOS version capabilities in backend capability macros.

### 7.6 Deep Dive: `D:/bing/Strata-gfx906`

#### 7.6.1 Project and Hardware Context

`Strata-gfx906` is a gfx906 optimization branch of Strata (baseline upstream main Release 0.2.33),
targeting **AMD Instinct MI50 / MI60 / Radeon VII (gfx906, wave64)**. All numbers below are from real
MI50 32 GB hardware, ROCm 5.10, Qwen4-35B-A3B UD-Q4_K_M, INT8 KV, 256K context, DFlash2 speculative
decoding. Strata itself uses mutually exclusive CUDA / HIP / SYCL / Metal backends (one GPU backend per
build); gfx906 is a HIP build with a CUDA→HIP compatibility layer (`STRATA_HIP_GFX906`), not a fifth
backend. Local machine also has RTX A3000 Mobile 12 GB (sm_86), Intel Arrow Lake iGPU + NPU, and
20-core Core Ultra 7 265K — useful for cross-device policy analysis. (The newer main repository
`D:/bing/strata`, v0.2.46, is analysed separately in §8.)

#### 7.6.2 Profiling-Driven Methodology (the most transferable practice)

`docs/KERNEL_TIMING_BREAKDOWN.md` uses engine built-in phase timing (`STRATA_PREFILL_TIMING=1`,
26 GPU-event phases; `STRATA_DECODE_TIMING=1`) with zero side effects on throughput, then assigns
GPU time by phase:

**Prefill phase share (all lengths / 1K / 4K / 16K)**
| Phase | All | ~1K | ~4K | ~16K |
|---|---:|---:|---:|---:|
| `gemm gate/up` (MoE gate+up) | **30.6%** | **49.3%** | 31.9% | 28.1% |
| `qsa attn` | 18.5% | 5.1% | 16.1% | **20.6%** |
| `gdn` + `gdn recurrence` + `gdn out proj` | ~25.8% | ~21.0% | ~26.2% | ~26.3% |
| `qsa proj` + `qsa select` | 7.4% | 4.7% | 6.1% | 8.1% |
| `hc read` (down+silu, up) | 7.9% | 9.5% | 9.0% | 7.4% |
| `router+shared` | 3.3% | 4.3% | 3.9% | 3.1% |

Grouped: MoE GEMM ≈35%, Attention ≈26%, GDN ≈27%, HC read ≈11%.

**Decode per window (19.9 ms)**: `verify` = 17.01 ms (**84.9%**, of which 99.4% GPU compute),
`draft` = 3.02 ms (15.1%), commit/emit ≈0, host staging 0.10 ms (0.6%), PCIe/expert swaps = 0.
Conclusion: **optimize verify (the reused prefill hotspots), not the drafter or host scheduler.**

#### 7.6.3 gfx906-Specific Optimizations (verified positive)

| Area | Mechanism | Measured effect |
|---|---|---|
| QSA attention | `STRATA_GFX906_ATTN_QUERY_SWIZZLE`: bijective XOR swizzle on `sq[G][HD]` (2-way→1-way LDS.128, 0-conflict STS); `STRATA_GFX906_ATTN_REDUCE12`: one shuffle reduce-scatter chain across 12 heads in wave64 instead of 5 shuffles/head | attention ≈20% of 16K prefill; key long-context win |
| rocBLAS solution table | `tuning/rocblas/gfx906-rocblas-5.10.0.ffa945c6e.txt` pins best solution per shape for `(arch, rocBLAS version)`; rocBLAS default can be 6× slower on some shapes; `tune_rocblas` calibrated on gfx906 (gain 2.30 for `f16o 256 8192 256 526`) | stabilizes FP16 prompt GEMM (`STRATA_HIP_PROMPT_F16`) |
| INT8 expert auto tile | auto tile by active experts/group (tm=8/NR variants); explicit tm=2/4 slower | gate/up ≈30% of prefill at optimal tile |
| Q8 packed expert GEMV | `STRATA_Q8_PACKED` + `Q8P_SMEM` + `Q8P_R` (lossless repack to `qs` int8 plane + `d` fp16 plane, non-temporal vector loads, LDS activation staging, multi-row register reuse, 640 persistent workgroups); loop shape keeps LLVM from emitting exec-mask branch blocks | 10.1 µs / 439 GB/s vs 45.8 µs / 97 GB/s for equivalent code with folded stride; decode main path |
| GDN fast path | `GDN_HEAD`, `PP=1`, `NOY`, `CONVL2`, `PREFILL_RING=256` | GDN ≈27% of prefill |
| GDN commit high VGPR | `STRATA_GDN_COMMIT_HI=1` relaxes `__launch_bounds__` to 138 VGPR / 0 spill (default 64 VGPR / 72 spill) | 116.8 → 119.5 tok/s (+2.2–2.4% paired requests) |
| GR split/fuse/w9 | `STRATA_GR_SPLIT`, `GR_FUSE`, `GR_W9` (9-way weight specialization) | reduces per-window GR/HC read cost |
| `-O3` build | gfx906 toolchain optimization level | benefits all kernels |
| Defaults in engine | `arch_defaults.cpp` embeds 20 measured switches for gfx906 + auto-discovers `tuning/rocblas/`; user env wins; `STRATA_GFX906_DEFAULTS=0` disables | no env vars needed for optimal defaults |

**End-to-end measured results (MI50 32 GB, Qwen4-35B-A3B UD-Q4_K_M, KV int8, 256K)**:
- pure tuning switches: prefill 711/811/789 → 729/916/962 tok/s (+2.5%/+13.0%/+21.9% at 1K/4K/16K);
- with `-O3`, FP16 prompt, rocBLAS table, kernel optimizations: prefill **1074 / 1395 / 1474 tok/s**
  (1K/4K/16K), 32K/128K ≈ **1447 / 1240 tok/s**, decode **≈119–120 tok/s** (DFlash2, 27-sample median);
- merged main engine 0.1.83 vs dedicated gfx906 engine: decode 117.9 vs 119.3 tok/s, prefill within
  <1%, 9/9 identical draft-hit patterns (semantics preserved).

#### 7.6.4 Negative Results (equally valuable)

| Experiment | Result | Root cause |
|---|---|---|
| `STRATA_I8_TM=2` / `4` | 16K −7.7% at tm=4, worse at tm=2 | auto tile by active-expert count already optimal; fewer entries/block loses throughput |
| `STRATA_GDN_PP=2` (RDNA4 layout) | slower at all lengths | PP=1 better on gfx906 |
| attention value loop `#pragma unroll 4`, `I8_BLK_UNROLL=2` | within noise / slightly slower | compiler already schedules well; reverted |
| `attn_online_kernel` (single-pass online softmax split-K) | 4K −7.6%, 16K −7.3%, decode 115.9→113.5 | 2× `__syncthreads()` per chunk and serial tile traversal lose to existing split-K, whose loads are already optimized by swizzle/reduce12 |
| `i8b_block_dot` full-wave fast path | 4K −3.4%, 16K −1.3% | removing tail branch degraded compiler scheduling near the full/partial wave boundary |
| `STRATA_FUSE_WAIT=1`, `STRATA_QFUSE`, `STRATA_GU_NT512`, etc. | −5.2% to noise | no reproducible gain; kept opt-in/off |
| Cross-vendor helper (MI50 + RTX A3000) | single-request 12–23% slower than tuned MI50 | RTX prefill slower; helper requires engine-level refactor |

**Lesson**: "source-level obvious" simplifications (removing a branch, switching to online softmax,
adding unroll hints) repeatedly lost on real hardware. Any ACE optimization must be A/B measured on the
target architecture with restart-per-arm discipline.

#### 7.6.5 Multi-Device Device-Role Policy (`DEVICE_POLICY.md`)

- Roles: `hot` (dense weights + KV + hot experts), `cold` (cold experts), `PLE` (lookup table).
- Policies `cuda-cpu`, `cuda-ram`, `cuda-hip`, `hip-cpu`, `hip-ram`; `cuda-hip` uses a local
  `strata-hip-helper` process with POSIX shared memory (atomic sequence counters + fixed buffers).
- Measured (RTX A3000 12 GB + MI50 32 GB, 4095-token prompt, 96 decode tokens):
  `cuda-cpu` 52.28 tok/s, `cuda-ram` 27.74 tok/s, `cuda-hip` **102.79 tok/s**; PLE read 408 ms → 0.1 ms.
- Async helper split (`submit_experts` / `wait_experts`) overlaps helper round trip with resident experts;
  verify pool `plan` 5.610→0.092 ms/round, `run` 0.077→5.278 ms/round, GDN `waitCPU` 4.52→2.27 ms/window.
- Fused PLE IQ4_NL gather+dequant kernel: helper kernel 31.7→26.7 µs, call total 52.2→44.1 µs
  (client-visible round trip ~117–131 µs due to helper sleep between bursts).
- Long-context (16383 prompt / 1000 decode): `STRATA_DENSE_I8_TC_MIN_T=4` +6.6% (167.4→178.7 tok/s),
  `STRATA_VHEAD_BITPLANE=1` +1.2% more (180.8 tok/s, +277.6 MiB VRAM, 149 fewer hot-cache slots),
  combined **+7.8%**; `MIN_T=2/3` diverges; `QDEDUP` neutral once `MIN_T=4` is on.

#### 7.6.6 Direct A/B: External "ACE (AgierCompute)" vs Strata on MI50 (`engine/docs/ACE_INTEGRATION.md`)

This is the most directly relevant evidence for agCompute's roadmap. Same MI50, same day, same weights
and scales, grouped restart-per-arm A/B (200 iterations; ±2–5% repeatability).

**Q8_0 GEMV (`native_mmvq` vs `builtin_gemv[_batch]`, ratio <1 means ACE faster)**
| Shape | cols=1 | cols=4 | cols=6 |
|---|---|---|---|
| 2048→8192 (17.83 MB) | Strata 31.3 / 569 GB/s vs ACE 36.5 / 488 (**1.17×**) | 53.6 vs **80.3** (1.50×) | 98.1 vs **111.9** (1.14×) |
| 4096→2048 (8.91 MB) | Strata 53.3 / 167 vs **ACE 27.6 / 323 (0.52×, ACE 1.9× faster)** | 46.5 vs 53.2 (1.14×) | 46.7 vs 74.8 (1.60×) |
| 2048→512 (1.11 MB) | 5.3 vs 14.5 (2.76×) | 8.4 vs 23.3 (2.77×) | 10.7 vs 28.1 (2.62×) |

After ACE added `ace_gemv_q8_0_batch_lds_body` (small-M LDS activation tiling + lane-cooperative weight
reads + 2-byte-aligned 32-bit decode), the large-shape multi-column gap closed from 2.6–4.5× to 1.1–1.6×.
Remaining two gaps: **2048→512 launch floor** (ACE fixed ~4.7 µs/call: async 23.4 µs vs sync 28.1 µs,
while the kernel is 5–15 µs) and **activation ABI** (ACE consumes F32 activations, Strata consumes
pre-quantized int8 Q8_1 — 4× activation bytes).

**GDN (S=128, h_k=16, h_v=32, state 2.10 MB)**
| Window | ACE combination | Strata | Verdict |
|---|---|---|---|
| T=1 | 27.37 (step, no out-norm) + 13.94 (out_norm) = 41.31 µs | **25.54 µs** (`fused_gdn_step_norm`) | Strata 1.62× faster: fusion of out-norm + sigmoid(z) gate |
| T=8 | 44.61 (scan, no out-norm) + 14.19 = 58.80 µs | 82.38 µs (10.30 µs/token) | **ACE 1.41× faster**: 5.53 µs/token scan |

**MoE expert FFN, T=1, layer, top-8, H=2048 / I=512 (26.74 / 15.20 / 28.31 MB weights)**
| Side | Time | Effective BW |
|---|---:|---:|
| Strata `native_expert_grouped` + `native_moe_combine`, Q8_0 | 70.4 µs | 380 GB/s |
| Strata same, Q4_K/Q5_K (real UD-Q4_K_M experts) | **62.4 µs** | 244 GB/s |
| ACE `moe_gu` + `moe_down` (int8, two sync calls) | 69.3 µs (net 69.0) | 408 GB/s |
| ACE same, one stream + one sync | **61.9 µs** | 458 GB/s |
| Strata input `native_quantize_q8_1` (excluded from both sides above) | 10.7 µs | — |

Interpretation:
1. Same precision/geometry (int8): ACE is 1.14× faster (61.9 vs 70.4 µs) when streams are batched;
   including Strata's required q8_1 input quantization (81.1 µs) ACE is 1.31× faster despite 5.9% more
   weight bytes (float vs fp16 scales).
2. **ACE's waste is synchronization**: two calls each sync = 69.3 µs, one stream + one sync = 61.9 µs;
   the 7.4 µs difference (3.7 µs/call) is independent of kernel size. Integration must use
   `ace_set_active_stream` + one sync per batch.
3. **On real quantization Strata wins**: Q4_K/Q5_K experts are 62.4 µs (43% fewer bytes) vs int8 70.4 µs,
   at 244 GB/s (4.5-bit unpack is compute-bound, not bandwidth-bound). ACE has no Q4_K/Q5_K expert
   kernels; switching to int8 experts increases weight bytes by 74% (26.74 vs 15.20 MB).
4. Numerical difference: same int8 weights/scales, 1.1% relative max difference (Strata int8 vs ACE F16
   activations) — not a bug; mismatched slot→expert mapping produced 69% in an early version.
5. Remaining ACE gaps identified by Strata: small-shape launch floor, F32 activation ABI, missing
   Q4_K/Q5_K expert kernels, and T≥8 (verify window) expert kernels (ACE only had T=1 `moe_gu`/`moe_down`;
   `ace_llm_moe_ffn_i8` grouped GEMM was 543 µs/layer at M=1).

### 7.7 Gap Analysis: agCompute vs Strata vs Industry

| Dimension | agCompute (current tree) | Strata-gfx906 / main | Industry best practice | Priority |
|---|---|---|---|---|
| Public kernel model | `ACE_KERNEL` / `ACE_KERNEL_MIXED` / `ACE_DEVICE_LIB`, `ACE_T`/`ACE_T2`, unified `sizes` | Hardcoded CUDA/HIP/SYCL/Metal `.cu`/`.metal` + value-type provider contract (§8.2) | CUTLASS/CuTe DSL, Triton, tile-level DSL | keep clean API |
| Built-in LLM kernels | none (framework = primitives + user kernels; Qwen4 suite in `include/ace_qwen4_kernels.h` + tests) | deep fused Q8/Q4_K/Q5_K/GDN/QSA/MoE family | vLLM/SGLang/TRT-LLM operator libraries | **P0** |
| Small-kernel launch floor | CUDA 12.46 µs async, OpenCL 8.32 µs async; `ace_graph_*` exists but not used in decode path | ~3.7 µs/call sync tax measured on ACE; Strata uses event timing + async helper; main repo graph replay contract (§8.5) | CUDA/HIP Graph, persistent kernels, kernel-arg caching | **P0** |
| gfx906 VGPR / wave64 | auto `__launch_bounds__` in `hip_kernel.c`; `k_wave_size()`/`k_lane_id()`; `k_mma_f16_16x32x16` | wave64 swizzle, reduce12, `GDN_COMMIT_HI` 138 VGPR/0 spill | architecture-specialized kernels + codegen validation | **P0** |
| Quantization formats | INT8/FP16/BF16/FP32 + `k_dot4_i8` + `k_vload4*`; no Q4_K/Q5_K/IQ kernels | Q8_0, Q4_K, Q5_K, Q6_K, Q5_1, IQ3_S, IQ4_NL, NVFP4 | FP8/NVFP4/MXFP4, AWQ/GPTQ, GGUF K-quants | **P0/P1** |
| Weight layout & activation ABI | user-managed buffers; Q8_PACKED in `ace_qwen4_kernels.h` | lossless planes + non-temporal loads + LDS staging; int8 Q8_1 activations | dequant-hidden-in-MMA, layout fused with tile | **P0** |
| Tensor cores | `k_mma_f16_16x32x16` (sm_80+), portable fallback | WMMA/WMMAC on RDNA3/4, MFMA on CDNA, MMQ | WGMMA/UMMA/TMEM, coopmat, XMX, Metal 4 Tensor | **P1** |
| BLAS solution selection | JIT only; `ace_gateway_*` for native fallback | rocBLAS + hipBLASLt calibration tables keyed by arch/lib/version | CUTLASS autotune, cuBLASLt heuristics | **P1** |
| Autotune / config exposure | `ace_compile_config_t` internal; `ace_kernel_profile_set` host_us | 200+ switches, per-arch default tables, 70 tuning JSON configs, A/B harness, parse_kernel_timing.py; main repo `MMVQ_IL_TABLE` calibrated tables | torch.compile max-autotune, vLLM V1 autotune | **P1** |
| Device capability / contract model | capability bitmask + props (unknown fields not distinguished from facts) | value-type provider contract, tier/support query, 0=unknown limits, numerical contract (§8.2) | CUDA runtime attrs, Vulkan physical-device features | **P1** |
| Multi-device | CPU/CUDA/HIP/OpenCL/Vulkan in one process; streams/events/graphs/copy present | mutually exclusive backends; helper via POSIX shm; `cuda-hip` 102.79 tok/s; main repo layer split + pipeline windows | PD separation, Wide-EP, EPLB, Dynamo | **P2** |
| Vulkan / OpenCL / Metal | Vulkan subgroup + GLSL, OpenCL fallback, Metal reserved | Vulkan not used; OpenCL not used; Metal full engine | Vulkan coopmat; OpenCL fallback; Metal 4 + MLX | **P2** |

### 7.8 From Research to Roadmap

The actionable, prioritized backlog (P0/P1/P2) with acceptance criteria and current status is
maintained in §5.3 (matrix) and §6.2 (queue); this part is the survey behind it and does not keep a
second copy. The per-device headroom research is §3–§4, and the `D:/bing/strata` reference analysis
is §8. Guiding principles (from `AGENTS.md`): project goals and long-term quality first; public API
stays small; cross-backend semantic consistency with documented, predictable degradation; incremental
verifiable deliverables; no silent divergence.

---

## 8. Strata Reference Deep Analysis: Cross-Device Optimization Experience

> Reference project: `D:/bing/strata` — the current Strata main repository (v0.2.46, commit
> `60ae5d102`; `docs/` ≈ 20k lines / 100+ Markdown files; `engine/` covers CUDA / HIP / SYCL / Metal
> plus a CPU pool). This is a **different snapshot** from `D:/bing/Strata-gfx906` analysed in §7.6;
> this section adds what the main repo teaches beyond the gfx906 branch. All numbers are Strata's own
> measurements on its named hardware (unless marked industry), not agCompute measurements; they are
> used for mechanism design and order-of-magnitude reference. Every transferable item is mapped to an
> `OPT-*` row in §5.3.

### 8.1 Object, Scope and Evidence Rules

What was read: `docs/DETAILS.md` (1999 lines), `AMD_HIP.md`, `AMD_HIP_PERFORMANCE.md`, `INTEL.md`,
`INTEL_ARC.md`, `A770_SPEED_SPEC.md`, `MAC.md`, `OLDER_GPUS.md`, `NVIDIA_V100.md`, `NVFP4.md`,
`MMVQ_IL_TABLE.md`, `BATCHED_DMA.md`, `KV_PREFETCH.md`, `STRIX_HALO.md`, `MULTI_GPU.md`,
`DGX_SPARK_LINUX.md`, `BENCHMARK_PROTOCOL.md`, `HOW_IT_WORKS.md`, `DISJOINT_EXPERT_CACHE.md`,
`VRAM_ELASTIC.md`, `CAPABILITIES.md`; code headers
`engine/include/strata/backends/provider.hpp`, `execution/capabilities.hpp`,
`execution/numerical_contract.hpp`, `core/arch_defaults.{hpp,cpp}`, `core/dma_batch.hpp`,
`core/pcie_fetch_overlap.hpp`, `core/graph.hpp`, `core/expert_cache.hpp`, `core/cpu_moe_pool.hpp`,
`core/auto_cache.hpp`, `core/device.hpp`; plus `engine/src/backends/{cuda,hip,metal,sycl}/provider.hpp`
and `engine/src/kernels/cpu/nvfp4_avx{512,2}.cpp`.

Why this is relevant to agCompute: Strata is a product-grade inference engine that has already fought
every device family (NVIDIA from Maxwell to Blackwell, AMD from gfx906 to RDNA4, Intel iGPU/Arc,
Apple Silicon, ARM DGX Spark) and recorded **both** what worked and what failed, with per-device
measurement evidence. agCompute is a **framework**, so the question is not "copy Strata's kernels"
but "which framework-level mechanisms made those per-device wins possible, and which of them must be
automatic and device-agnostic in ACE".

### 8.2 How Strata Collapses Device Differences into Contracts

Strata's most transferable architectural idea is that device differences are exposed as **plain value
contracts**, not as ad-hoc branches:

| Contract (Strata main) | Shape | What it gives the engine |
|---|---|---|
| `BackendKind` | enum `{cuda, hip, metal, sycl, cpu}` | one identity for dispatch and diagnostics |
| `OptimizationTier` | enum `{portable, family, device}` | how specialized an implementation is; a kernel/op can declare its max reachable tier |
| `OperationKind` / `OperationSupport` | `{kind, supported, max_tier, max_quality, supports_hybrid}` | per-operation capability query: "can this device run this op, at what tier and numeric quality, does hybrid placement work" |
| `ProviderContract` / `BackendProfile` | value type: no virtual functions, no heap allocation, no backend runtime headers; carries `execution::DeviceCapabilities`, `policy_code`, `graph_threads`, `shared_per_block`, `emulated`, `max_tier`, `Nvfp4Capabilities` | the engine can query every backend through one POD-like struct; backends stay independently buildable |
| `DeviceLimits` (`execution/capabilities.hpp`) | `{processors, warps_per_processor, shared_per_processor, shared_per_block, l2_bytes, memory_bytes, graph_threads}` + `allocatable(free, reserve)` | **0 means unknown, never infinite**; unknown values must not be fed into sizing arithmetic; allocation advice separates free memory from reserve |
| `NumericalContract` (`execution/numerical_contract.hpp`) | `Quality{unchecked, bitwise, bounded_drift}`; `BoundedDrift{max_kld <= 0.015, needle_recall == 1.0}`; `Placement{unspecified, all_gpu, hybrid}`; `ReferenceProfile`; `stock(backend, resident)` | every optimization carries its numeric promise; bit-changing paths are either opt-in or gated by a drift bound measured against a reference profile |

**What agCompute has today**: `ACE_DEVICE_CAP_*` bitmask + `ace_device_props_t` + JIT-injected
`ACE_HAS_*` macros (OPT-T04/S03), which is a good *capability* substrate but has no *tier*, no
*operation support* query, and no *numeric contract*. Unknown values are not distinguished from facts:
Vulkan `compute_units` is a placeholder 1 and is consumed by `ace_device_suggest_grid()`, OpenCL
subgroups are off because the driver's declaration cannot be trusted, CPU reports logical cores.

**What to adopt** (OPT-O14 new, OPT-A09, OPT-Q05):
1. Represent every uncertain device property as **0 = unknown**, and make all heuristics branch on
   "known" rather than treating a placeholder as data.
2. Add an internal tier notion (`portable` / `family` / `device`) and a query "max tier for this
   kernel/op on this device" so autotuning (O12), variant selection and diagnostics share one answer.
3. Add a numeric contract object (`bitwise` / `bounded_drift` / `unchecked`, plus reduction order and
   reference profile) to `ace_compile_config_t` and the cache key; wire the bounded-drift gate into
   `ace_ab.h`. Every default-on optimization must be bitwise or drift-gated.

### 8.3 Per-Architecture Default Configuration Tables: the Most Transferable Engineering Practice

`engine/src/core/arch_defaults.cpp` + `arch_defaults.hpp` predefine, per architecture, dozens of
default switches with **evidence attached**:

- **Exact (bit-identical) switches** carry a byte-identical verification note and the measured gain;
  they are enabled by default only when proven bit-identical on that architecture. Tables exist for
  gfx1200/1201 (RDNA4), gfx1150, gfx1151 (Strix Halo), gfx1103/780M, sm_86/sm_70/sm_60/sm_120/sm_121
  (and more), with a separate `nv_defaults.hpp` per-card table.
- **Bit-changing switches** (`PF_GEMM`, `PF_FUSED`, `HIP_WMMA`, `HC_Q8`, ...) are **never** default-on
  from the table; they are opt-in or KL-gated.
- **User values are never overridden**: if the user set an env var, the table does not touch it.
  `STRATA_GFX*_DEFAULTS=0` / `STRATA_DEFAULTS=026` roll back the whole table; per-feature knobs
  (`STRATA_NV8211`, `STRATA_SM120_PERF`) are named and documented.
- **Rules, not just tables**: helper functions encode device-class policies —
  `gfx12_prefill_share_default`, `igpu_default_env`, `parallel_default_env_cuda`,
  `gdn_default_env_cuda`, `gdn_chunked_default_env`, `prompt_f16_resolve`, `arena_skip_thp_request`,
  `wsl2_ryzen_apu_unsupported`.
- **Granularity is SKU-level when needed**: the RTX 5070 (sm_120, 48 SMs) was measured 4.7% slower with
  `PF_FUSED`, so routing is conditional on SM count rather than architecture family; Strix Halo
  (gfx1151) has its own defaults (measured +2.4–6.7% prompt / +3.9–6.3% output with defaults alone on
  Linux, 128 GB); DGX Spark (GB10, sm_121, 48 SMs, 20 Arm cores, 128 GB unified) has a `STRATA_SM121_PERF`
  table plus measured config (`--prefill auto:32768` because the automatic 8192 was 2–6% slower,
  `--mmap-experts`, `--mtp-q4 all` +3.5%, `--mtp-hnorm stream` +4.3%).

**Why this matters for agCompute**: this is the concrete implementation of "users do not distinguish
devices" — the device-specific knowledge lives inside the framework as data with evidence, not in user
code and not in scattered `if (backend == ...)` branches. But agCompute cannot copy the *maintenance
model* (hundreds of hand-tuned per-arch switches, a product team's measurement farm). The adapted
version is **OPT-A07 redefined**:

- Internal device profile keyed by calibrated identity from OPT-A09 (`backend`, device id, driver,
  framework version) → defaults for `ace_compile_config_t` and launch geometry;
- Every entry must be backed by a bit-exact or bounded-drift gate (OPT-Q05) and a measured gain;
- Explicit caller config always wins; env rollback exists only for A/B and support;
- When the profile is stale (driver/framework changed) it invalidates to the calibrated heuristic,
  never to stale numbers;
- Runtime self-calibration (A09) is the primary source; curated per-arch tables are an optional seed
  for devices the project has measured, and each entry is re-validated at init (cheap probe or hash
  match).

### 8.4 CPU: Thread Placement, Topology and SIMD Kernels

**Thread placement rules** (`docs/DETAILS.md` §CPU workers and thread placement):

- `--pool-workers` selects by **physical core** (no SMT siblings), stays on the primary thread's socket
  unless pinned, caps at 32, respects container CPU limits, and on hybrid Intel uses all P-cores plus
  half the E-cores.
- `--pool-cores LIST` pins to explicit cores, e.g. `2-14:2` for a Ryzen 9950X3D 3D-V-Cache chiplet.
- Dual-socket NUMA: per-node slices, independent task counters, memory placed on the owning node.
- `STRATA_POOL_SPIN_US` controls spin duration; `--aux-cpus` moves helper threads to idle CPUs.

**SIMD kernels**: `engine/src/kernels/cpu/nvfp4_avx512.cpp` uses 512-bit lanes and `vpdpbusd`
(1.76–3.66× over ggml-cpu) with an AVX2 twin (`nvfp4_avx2.cpp`); Strata's own bandwidth table
(12–74 GB/s across machines) is used to argue that decode is bandwidth-bound while prefill is
instruction-bound.

**Mapping to agCompute**: OPT-B19 (topology-aware team sizing/affinity; currently
`cpu_compute_units()` returns logical processors), OPT-B17/C12/T13 (ISA multiversioning — base +
AVX2+FMA landed in §2.8.14 — vector-width polymorphism, CPU matrix engines), OPT-A09 (probe physical
cores/P-cores/E-cores/NUMA once). The key
difference: Strata exposes these as user flags (`--pool-workers`, `--pool-cores`); agCompute must make
the good choice **automatic by default** and expose pinning only as a diagnostic override. Note also
Strata's CPU pool rules confirm agCompute's own finding in §2.8.5 that spinning threads on SMT
siblings hurts barrier-heavy kernels.

### 8.5 CUDA / NVIDIA: Per-Card Defaults, Older GPUs, Batched DMA, Graph Laws, NVFP4

**Per-card and older-GPU experience** (`OLDER_GPUS.md`, `NVIDIA_V100.md`, `DETAILS.md`):

- Pascal sm_61 (P40): wide dequant 8 values/thread, expert mode 8, `kIlRows_61` interleaved rows,
  `STRATA_DENSE_F32=1` opt-in; a fanless P40's temperature drift invalidated A/B until controlled;
  CPUs without AVX-512 showed unstable greedy output (measurement-hygiene lesson).
- Pascal sm_60 (P100): 7 default switches, dp4a emulation, `STRATA_Q8_SM60`.
- Volta sm_70 (V100): FP16 Tensor Cores on BF16, `prompt_attn_v70_kernel` with `mma.m8n8k4`,
  21 bit-exact default switches, `volta-forever` (`libcuda.so.1` probe with `volta_forever_version`).
- Turing sm_75: `STRATA_BF16_TC=1` prompt +20–34%.
- Maxwell sm_52: no FP16 arithmetic.
- Engine variant choice: CUDA 12 engine vs CUDA 13 engine is chosen by the **oldest card present**;
  `STRATA_EXPERIMENTAL_SM60` gates sm_60.

**Batched DMA — a valuable negative result** (`dma_batch.hpp`, `BATCHED_DMA.md`):
`cudaMemcpyBatchAsync` with `STRATA_DMA_BATCH=0/1/2`, a Windows `cudaHostGetDevicePointer` alias cache,
fallback to per-copy `cudaMemcpyAsync` above 128 groups and on failure with a warning. Measured:
16×2 MiB submit latency 0.0936→0.0162 ms (**−82.7%**), but total transfer time only **−1.3%**, and no
stable model-level gain → **default off**. Lesson for OPT-M14: submission-latency reduction is not
end-to-end throughput; acceptance must separate "submit latency" from "end-to-end tok/s", and pinned
staging (the actual bandwidth lever) comes first.

**CUDA Graph laws** (`graph.hpp`: `CapturedGraph`, `GraphRegistry` captured per
`(layer_type, n_tokens)`; capturing 0 nodes is an error). Three measured rules that any auto-graph
mechanism (OPT-O13) must encode in its contract:

1. Waiting for completion must **poll the driver per event**, not spin on memory.
2. Graph replay **re-reads input buffers but not kernel parameters** — any per-step varying value
   must be **device-buffer data**, not a scalar argument captured at replay time.
3. **Fixed addresses are the caller's obligation**; a changed pointer or shape requires re-capture.
4. Each driver call costs 10–22 µs, which is what graph replay amortizes; full-graph mode also costs
   ~+15% startup time (matches the vLLM number in §3.4).

**NVFP4 and block-scaled formats** (`NVFP4.md`): ModelOpt layout = 64-value E2M1 block + 4 UE4M3
sub-block scales + FP32 `weight_scale_2`; expert size 2.76 MB drives `--pcie-frac 0.25`; the global
scale **cannot be folded into the up-projection** because of FP16 subnormal error (2–12%); CPU experts
use AVX-512/AVX2 kernels, w4a8 int8 MMQ from sm_75, w4a4 on Blackwell. Mapping: OPT-T12/Q06/Q05 —
ACE needs block-scale descriptors and an explicit "scale multiply order / accumulation precision"
contract, not just byte counts.

**Calibrated interleaved matvec tables** (`MMVQ_IL_TABLE.md`): small-batch matvec uses a table keyed by
`(quant type, token count 2–4 / 5–8, row-count class)`, calibrated offline with `--emit-table` /
`mmvq_il_parity --bench`; an entry stays non-zero only with **≥3% measured gain**, otherwise the plain
kernel runs; the 5–8-token second table exists only on sm_120. Mapping: OPT-O12 acceptance — offline
calibrated tables are allowed as a seed, but every entry needs a measured gain threshold and a
fallback.

### 8.6 AMD / HIP: RDNA and CDNA Measured Experience

- **RX 7900 XTX (gfx1100)** (`AMD_HIP_PERFORMANCE.md`): HIP MMQ + hipBLASLt calibration table
  `gfx1100-hipblaslt-100100.txt`; new engine prefill 1.80–2.02× over the old path, fresh-prompt wall
  time −40–46%; 9 classes of rejected experiments documented; CTest 29/29.
- **RDNA4 (R9700)** (`AMD_HIP.md`): `--pcie-frac` 0.15 default gave +25.6% on 32K decode; a 78M/R9700
  iGPU prompt set +111% on 4K prompt; `STRATA_Q8_INPLACE=1` does zero-VRAM in-place packing
  (5,433→5,923 slots, decode 121.2→128.3 tok/s); `STRATA_GDN_CHUNKED` +1.4–2.1%;
  `STRATA_SCORES_THREAD` 3.6× on 131K scorer; `STRATA_PF_FUSED` on 780M Q2_0 prompt ×1.30/×1.13.
- Mapping: OPT-A03/A04 (version-guarded BLAS solution tables via the gateway), OPT-S06 (in-place repack
  / residency), OPT-O12 (chunked/threaded knobs become calibrated heuristics), OPT-T02/T05 (MFMA/WMMA
  with capability gating). Negative results: RDNA WMMA regressions require gating; `--pcie-frac` is
  inert on Intel xe — parameters must be calibrated per backend/device and must not be copied across.

### 8.7 Intel / SYCL: Driver and Hardware Trap Catalogue

Strata's Intel support is a separate SYCL port (`INTEL.md`, `INTEL_ARC.md`, `A770_SPEED_SPEC.md`), and
its value for ACE is the trap list rather than the implementation:

- `SYCL_CACHE_PERSISTENT=0` (persistent kernel cache caused problems); `-ze-opt-greater-than-4GB-buffer-required`;
  `-fp-model=precise` and `-cl-fp32-correctly-rounded-divide-sqrt` for numeric correctness;
  32-lane sub-group contract; `STRATA_SYCL_SPIN_MAX=2000000` bounded spins; a stager using page-locked
  sequence-number polling instead of queue events; `malloc_device_guarded` detecting duplicate 2 MiB
  pages.
- Device-specific kernels/switches: `STRATA_PF_XMX`, `STRATA_SYCL_QWEN4_DEVICE_EXPERTS`,
  `STRATA_SYCL_BMG_ROUTED_EXPERTS`, `STRATA_SYCL_BMG_EXPERT_WINDOW`, `STRATA_BMG_GGUF_FUSED_GU`,
  `STRATA_BMG_GGUF_KQ_PANELS`, `STRATA_PF_KQ_GROUP` (B70 prompt ×1.07–2.5).
- Exhaustion conclusions: A770 optimization was measured to its ceiling (~12.0–12.6 tok/s); dual-GPU
  SYCL is unusable because of the missing multi-context graph; `--spec-split` is negative; `--pcie-frac`
  is inert on xe; A770 on PCIe 3.0 x4 gets only 1.7–1.8 GB/s, so the CPU expert pool beats the pinned
  mirror; 2× Arc Pro B65 with `--pipeline-windows 2` decode +17–23%.
- Mapping: OPT-B13/B20 (subgroup self-probe; errata guard registry), OPT-O04 (bounded spins), OPT-P04
  (doorbell/stager polling pattern), OPT-A09 (whether a device is worth using at all). Even without a
  SYCL backend, the Intel iGPU/ANV experience applies directly to ACE's Vulkan and OpenCL backends.

### 8.8 Apple Metal: Unified Memory and Version Gates

`MAC.md`: unified memory with ~3/4 of RAM resident via `residency set`; `MetalPerformancePrimitives`
requires macOS 26 — on macOS 15 prompt speed drops ~10× (635→60 t/s) unless routed through decode
windows, so capability gates must include OS version; `MetalSTREAM` streams experts from SSD in 1.5 GB
step arenas with `mlock`; a repacked `<model>.experts` file (single read per expert instead of three)
gives +17% decode/+30% prompt; M5 Max decode 119.5/108.2 tok/s vs llama.cpp 56.6; M4 32 GB streaming
14.1 tok/s; `STRATA_METAL_F16=1` decode +9–15%; MTP `--spec 2` 119.5 vs 87.4 without. Mapping:
OPT-B14 (DEFERRED), OPT-A09 (OS/driver version in the device identity), OPT-S06 (residency).

### 8.9 Multi-Device and Memory Hierarchy

**Layer split** (`MULTI_GPU.md`): cards have roles **Main / Helper / Off**; Main runs the last stage
(output head, draft layer, verify); recommendation rule: faster card is Main where speed =
SMs × max clock, cards within 5% count as the same and more memory wins, an 8 GB card is Off beside a
bigger card, integrated graphics beside a discrete card is Off. `--pipeline-windows 2` overlaps the
next verify window's first stage with the current window's last stage (default on RDNA4
gfx1200/1201 with `--serve` + drafter + ≥2/3 stages; 2× Arc Pro B65 decode +17–23%; cost: a second
verify window per card, 160 MiB less cache per card). `STRATA_SPLIT_CHUNK16K=1`: 2× RTX 5090
(PCIe 4.0 x2+x8), 73% experts cached, 16K prompt 11.2→8.7 s, 32K 20.0→12.0 s. `STRATA_SPLIT_OVERLAP`
overlaps stage hand-off with a ready flag. The cost model prints `FEWER CARDS` when decode is predicted
≥20% shorter without a card. Measured on two RTX 2080 Ti 22 GB over dual-socket Xeon E5-2696 v4:
decode 35.2→51.0 tok/s (+45%), 11.6K prompt 672→908 tok/s (+35%), because the CPU pool dropped from
9.52 to 0.79 ms/window. Small-card degradation ladder (trim stage weights, KV window 20480/8192/4096,
drop drafter, shrink prompt buffers, head to pinned host, fewer cards) is a good example of
**predictable graceful degradation**, which matches AGENTS.md principle 3.

**Memory hierarchy** (`HOW_IT_WORKS.md`, `expert_cache.hpp`, `auto_cache.hpp`, `cpu_moe_pool.hpp`,
`VRAM_ELASTIC.md`, `DISJOINT_EXPERT_CACHE.md`, `device.hpp`): three tiers GPU / RAM / SSD; expert
cache persisted as `profile.bin` (`STRP` format) with a frequency table and adaptive tier
(`--adapt-every`, `--adapt-async`, `STRATA_RAM_ADAPT`); `--vram-elastic` 512 MiB segments shrink/grow
online; `auto_cache` keeps `kLateAllocMib=256` free for post-cache allocations and checks profile
integrity; `CpuMoeActivationPlan` / `CpuMoeMissPool` self-calibrate the CPU-miss vs PCIe-DMA split
(`pcie_frac`) online with thresholds `cpu_on_pool_frac=0.99`, `cpu_off_link_gbs=10`,
`fast_link_ratio=0.80`, `share_ceiling=0.95`, `share_floor=0.10`, `batch_dma_max_rows=4` (default auto);
`DeviceArena` is a single `cudaMalloc` bump arena with no free.

Mapping: OPT-M09 (arena/pool), OPT-S06/S07 (residency, budget-aware staging), OPT-A09/O12 (online
self-calibration of a split parameter is the same pattern ACE needs for block/team sizing), OPT-S05
(placement policy stays OUT OF SCOPE — engine layer; ACE supplies calibrated bandwidth/capacity
profiles and multi-device primitives).

### 8.10 Transfers, Prefetch and Overlap

- `BATCHED_DMA.md` / `dma_batch.hpp`: see §8.5 — submission latency −82.7%, total transfer −1.3%,
  default off.
- `KV_PREFETCH.md`: staged KV upload overlapped with prefill gave 32K −5.3% / 64K −4.1% wall time,
  decode unchanged — overlap pays only where a long compute phase exists.
- `pcie_fetch_overlap.hpp`: inside a CUDA graph, a side stream overlaps PCIe expert fetch with
  VRAM-hit MoE work, gated by a 0-ULP bit-exact precondition, default 32 CTA clamp 1..384 — overlap
  mechanisms must be gated on exactness and bounded in resource use.
- Mapping: OPT-M14 (pinned staging + async DMA; batched submission optional), OPT-P02/O13 (graph +
  side-stream overlap), OPT-Q05 (0-ULP precondition), OPT-A05 (phase timing to know where overlap pays).

### 8.11 Methodology and Negative-Result Register

- **Every switch carries evidence**: byte-identical verification notes, 10-prompt + `exact_pp` gates,
  interleaved A/B pairs, `STRATA_DETAILS=026` rollback, `--emit-table` offline calibration, a community
  benchmark protocol (`BENCHMARK_PROTOCOL.md`). Mapping: OPT-A06 (extend the existing harness with a
  tiered gate per Q05), OPT-O09 (codegen regression gate), OPT-A08.
- **Negative results are first-class documentation** (not hidden): batched DMA default-off;
  `--pcie-frac` inert on Intel xe; A770 at its optimization ceiling; dual-GPU SYCL unusable without
  multi-context graph; `--spec-split` negative; `PF_FUSED` −4.7% on a 48-SM SM120; `PF_GEMM`/`HIP_WMMA`
  bit-changing and opt-in. Mapping: §4.8, §9 and the `OPT-*` rows keep the same discipline.
- **Hygiene traps**: fanless P40 thermal drift, non-AVX-512 CPUs producing unstable greedy output,
  shared-host prompt noise (read as unchanged when within swing). agCompute's `ace_ab.h` already
  enforces restart-per-arm and median-of-N; the missing piece is the tiered quality gate (bitwise vs
  bounded drift).

### 8.12 Transferable vs Non-Transferable: Mapping to agCompute

| Strata mechanism | Transferability | agCompute landing point | Concrete proposal |
|---|---|---|---|
| Value-type provider contract, `OptimizationTier`, `OperationSupport`, `BackendProfile` | High | OPT-O14 (new), S03, T04 | Internal tier/support query + variant registry; plain value structs, no backend headers; diagnostics can print "why this variant" |
| `DeviceLimits` 0 = unknown, `allocatable(free, reserve)` | High | OPT-S03, A09 | Never feed placeholders (Vulkan CU=1) into sizing; add allocatable advice to props |
| `NumericalContract` / `Quality` / `BoundedDrift` / `Placement` / `ReferenceProfile` | High | OPT-Q05, Q04 | Add quality tier + reduction order to config/cache key; wire KL/needle/top-1 gate into `ace_ab.h`; bit-changing paths opt-in |
| Per-arch default tables with evidence, user-override-wins, rollback, SKU routing | High (institution), medium (tables) | OPT-A07 (reclassified NOT IMPLEMENTED), A09, O12 | Internal device profile keyed by calibrated identity; entries gated bit-exact/drift; caller config always wins; env rollback for A/B; no user-visible switch table |
| CPU thread placement (physical cores, no SMT siblings, single socket, hybrid half E-cores, NUMA slices, pinning, spin) | High | OPT-B19, A09 | Automatic physical-core team sizing; pinning only as diagnostic override; NUMA-aware slices |
| CPU per-ISA SIMD kernels (AVX-512 `vpdpbusd`, AVX2 twin) | High | OPT-B17, C12, T13 | ISA-multiversioned codegen from scalar kernels instead of hand-written per-ISA kernels |
| Batched DMA submission | Medium (negative) | OPT-M14 | Keep pinned staging first; treat batched submit as optional sub-optimization; acceptance split into submit latency vs end-to-end |
| Graph capture laws (event poll, device-buffer params, stable addresses, 0-node error, driver call cost) | High | OPT-O13, P02, P03 | Encode as auto-graph contract clauses; test re-capture on changed scalar arg; document startup cost |
| KV prefetch / side-stream overlap (0-ULP gated) | Medium | OPT-P02, A05, Q05 | Side-stream overlap gated on exactness; phase timing to decide when overlap pays |
| Arena / elastic VRAM / expert cache persistence / CPU-miss split self-calibration | Medium (engine layer) | OPT-M09, S06, S07, A09, O12 | ACE keeps the memory primitives and calibrated profiles; placement policy stays engine-layer |
| Version-guarded BLAS solution tables | High | OPT-A03, A04, B06 | Gateway solution registry keyed by arch/lib/shape with fallback; offline calibration tool |
| Offline calibrated tables + ≥3% gain threshold + fallback | High | OPT-O12, O09 | Autotuner may seed from offline tables; every entry needs measured gain and fallback |
| Device/driver errata guard registry (bounded spins, duplicate-page check, precise FP, THP/KFD, cache-persistent off, OS version gates) | High | OPT-B20 (new), B09, B10, B13 | `ace_device_guard_t` keyed by backend/vendor/device/driver/OS; auto-apply with log, disable for A/B, regression test per entry |
| Hundreds of user-visible env switches | Not transferable | — | Conflicts with "users do not distinguish devices"; only diagnostic/A-B env vars, never required for best performance |
| Built-in LLM kernels, fusion, quantization formats, MoE expert kernels | Not transferable | I/Q groups OUT OF SCOPE + enabling mechanisms | ACE stays a mechanism provider; kernels are user `ACE_KERNEL` code; provide layout/MMA/numeric primitives |
| Per-model / per-SKU hand-tuned tables as the primary source | Not directly | OPT-A09 first, A07 optional | Runtime self-calibration is primary; curated tables are optional seeds, invalidated on driver/framework change |
| Expert cache / layer-split placement / serving policy | Not transferable | OPT-S05 OUT OF SCOPE | Engine-layer; ACE supplies multi-device primitives + calibrated bandwidth/capacity profiles |

**Suggested next steps in priority order (from the Strata evidence)**:

1. **OPT-A09 + OPT-A07 + OPT-O14 together**: calibration produces a device identity and profile;
   default config profiles and tier queries consume it; unknown values are 0. This is the foundation
   that makes every other device-specific decision automatic and auditable.
2. **OPT-O13 with the graph contract**: submission batching + auto-graph with the three laws; the
   biggest low-batch decode lever and the easiest to get wrong silently.
3. **OPT-B17/C12/T13 + B19**: CPU code generation and topology; Strata's CPU results confirm the
   bandwidth-bound decode vs instruction-bound prefill split and that per-ISA kernels are hand-written
   effort ACE should generate.
4. **OPT-Q05**: numeric contract and tiered gates before enabling any bit-changing default; this is
   what lets default profiles and auto-graph be turned on safely.
5. **OPT-M14 + C11 + O12**: pinned staging, persistent compile cache, autotuner (with offline table
   seeding and ≥3% threshold).
6. **OPT-B20**: device/driver errata guard registry; cheap to add, prevents silent regressions and
   gives a place to record every trap found on new hardware.

---

## 9. Risks and Open Questions

- **Semantic consistency vs architecture specialization**: Strata's fastest paths are often
  architecture-specific and not bitwise identical (e.g. TC path rel_rms ~1.2e-7, `MIN_T=2/3` argmax
  divergence). ACE should keep opt-in, documented precision/launch contracts and test token-level
  equivalence.
- **Compiler codegen fragility**: Strata's 4.5× regression from a loop-shape change shows that JIT
  template refactoring needs ISA/timing regression gates, not only correctness tests.
- **Small-kernel optimization ceiling**: once the kernel is 5–15 µs, runtime overhead dominates;
  improving only the arithmetic yields diminishing returns.
- **ROCm version drift**: gfx906 is no longer officially supported in ROCm 6.4+, so HIP/gfx906 tuning
  must be tied to a pinned toolchain and rocBLAS version (solution tables must include version guards).
- **Device-profile maintenance drift** (from §8.3): a curated default profile keyed by device/driver
  goes stale silently; it must be invalidated on driver/framework/version change, fall back to the
  calibrated heuristic, and every entry must carry its gate and evidence.
- **Auto-graph contract risk** (from §8.5): graph replay does not re-read kernel parameters and requires
  stable addresses and event-poll completion; auto-graph must detect parameter/address/shape changes and
  fall back to normal submission, or results silently go stale.
- **Bounded-drift gating depends on a model-level metric** (from §8.2): KL/needle/top-1 gates belong to
  the evaluation layer; ACE can supply the contract, reference profile and harness hooks, but cannot
  decide quality thresholds for users — the framework must make the threshold configurable and the
  default conservative (bitwise).
- **Measurement coverage**: this machine has no ROCm/HIP, Vulkan SDK, SYCL, or Apple Silicon; all HIP,
  Vulkan, SYCL and Metal performance claims in this report come from Strata's documents or industry
  sources and are explicitly marked as such. agCompute's local measurements cover CPU, CUDA (GTX
  1050 Ti), OpenCL (UHD 630), Vulkan (GTX 1050 Ti / UHD 630) and the historical Linux M3 set.

---

## 10. References

### Industry sources (2024–2026)

- FlashAttention-3 (Hopper async pipeline, TMA/WGMMA, warp specialization, FP8 block quant):
  https://llm-infra-atlas.github.io/attention/fa/03_fa3_hopper_async ; arXiv:2407.08608
- FlashAttention-4 (Blackwell, TMEM, conditional rescaling, CuTe DSL):
  https://baike.baidu.com/item/FlashAttention-4/67461770 ; https://cname.openbayes.net/cn/stories/8cb5ad2290d4bb8392cbd3a780655f8b
- vLLM large-scale serving / Wide-EP / DBO / EPLB (2.2k tok/s/H200): https://vllm.com.cn/blog/large-scale-serving
- vLLM PR #25444 (`CUDAGraphMode` → `FULL_AND_PIECEWISE`, Qwen3-Coder-30B-A3B-FP8 4.07→5.98 req/s):
  https://github.com/vllm-project/vllm/pull/25444
- CUDA Graph and kernel launch overhead (H100 2.37 µs/launch, ~330 launches/token):
  https://mlinterviewnotes.com/courses/inference/08-compilation-and-runtime/08-01-cuda-graphs.html
- Stanford Hazy Research, "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B":
  https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
- Cohere decode megakernel (H100 batch 1 292 tok/s vs vLLM 185): https://cohere.com/blog/megakernels
- Mirage Persistent Kernel (SM-level task graph, 1.0–1.7×): https://arxiv.org/pdf/2512.22219.pdf
- FlashAttention-3 GTC session (H100 FP16 util 35%→75%, FP8 1.3 PFLOPS):
  https://www.nvidia.com/en-us/on-demand/session/gtc25-S71368/
- PDL measurements (B200 single-request decode +2–3%, disappears at concurrency ≥16):
  https://tiwen.com/news/zh-tw/tech/pdl-llm-sglang-b200.html
- KTransformers (SOSP'25, AMX + arithmetic-intensity-aware switching + dynamic scheduling + NUMA):
  https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
- llama.cpp CPU/AMX/AVX2 measurements (Q4_0 repack prefill 93.5→261.1 tok/s; 16-thread 193.5 GB/s line):
  https://github.com/ShaneLiu04/edge-inference/blob/main/solutions/edge-runtime/llama-cpp-7b/README.md
- AVX2 quantized dot vs scalar 15–37× (llama-go port): https://gitcode.com/any-to-go/llama-go/tree/main
- Vulkan cooperative matrix / NV_coopmat2 (RTX 6000 Ada: Phi-3-mini q4 3500→6300→11800 t/s):
  https://github.com/ggml-org/llama.cpp/pull/14001
- vLLM / SGLang / TensorRT-LLM framework comparison:
  https://ascendai.csdn.net/69dcb60072111d255bf8a2dd.html ; https://weimeta.cn/support/glossary/vllm-sglang
- 2026 LLM inference acceleration survey (KV compression, speculative decoding, quantization):
  https://blog.csdn.net/DK_Allen/article/details/163128598
- Stanford CS336 Lecture 10 (Inference Optimization): https://gitcode.csdn.net/69ba062054b52172bc6230ad.html
- GPU kernel principles (XOR swizzle, DeepGEMM FP8 accumulation, FA2/3/4 pipeline):
  https://solariar.net/llm_inference/llm_gpu_kernels.html
- AI compute chip landscape (B200 / MI300X / TPU v7 / domestic accelerators):
  https://www.eefocus.com/article/2036144.html ; https://cj.sina.com.cn/articles/view/1651428902/626ece2602001n45q
- CANN ecosystem and migration cost:
  https://forum.huawei.com/enterprise/cn/zh/thread/blog/3cb835a3-b0fd-45aa-86a2-db5c8fbe1e2d?blogId=3cb835a3-b0fd-45aa-86a2-db5c8fbe1e2d
- AMD gfx906 wave64 migration and ROCm support status:
  https://modelscope.cn/posts/440916 ; https://github.com/ollama/ollama/issues/11569
- HIP MFMA / RDNA WMMA and Vulkan/ROCm comparisons (MFMA prefill 4k→6.9k t/s; RDNA4 Vulkan decode
  +35–42%): llama.cpp PRs/issues and community benchmarks (see llama.cpp history)
- OpenCL subgroups/vectorization and Adreno coopmat (prefill +42–48%): Qualcomm IWOCL 2026 report and
  llama.cpp PR #32686

### Local Strata-gfx906 sources (`D:/bing/Strata-gfx906`)

- `docs/GFX906_BRANCH.md` — branch overview, gfx906 optimizations, measured prefill/decode
- `docs/KERNEL_TIMING_BREAKDOWN.md` — phase timing breakdown, 3 rounds of positive/negative A/B
- `docs/LOCAL_MULTIHW_ASSESSMENT.md` — multi-hardware feasibility, merge validation, switch inventory
- `docs/DEVICE_POLICY.md` — hot/cold/PLE roles, `cuda-hip` helper, async pipeline, long-context A/B
- `docs/AMD_HIP_PERFORMANCE.md` — RX 7900 XTX / gfx1100 HIP MMQ + hipBLASLt calibration
- `docs/QUANTS.md`, `docs/INTEL.md`, `docs/INTEL_ARC.md`, `docs/A770_SPEED_SPEC.md`, `docs/MAC.md`
- `engine/docs/ACE_INTEGRATION.md` — direct external-ACE vs Strata A/B on MI50 (GEMV / GDN / MoE)
- `engine/src/core/arch_defaults.cpp` — gfx906/gfx1150/gfx1151/gfx12 default switch tables
- `engine/src/kernels/cuda/qsa_decode_attn.cu` — XOR swizzle, reduce12, PDL pipelining
- `engine/src/kernels/cuda/native_mmvq.cu` — Q8_PACKED planes, non-temporal loads, LDS tiling, loop-shape codegen note
- `engine/src/kernels/cuda/verify_kernels.cu` — `GDN_COMMIT_HI` VGPR/spill analysis
- `tuning/best.json`, `tuning/cuda-hip-best.json`, `tuning/rocblas/` — calibrated configurations
- `bench/prefill_ab.py`, `bench/decode_ab.py`, `bench/parse_kernel_timing.py`, `bench/multi_gpu_probe.py`

### Local Strata main repository sources (`D:/bing/strata`, v0.2.46, commit `60ae5d102`)

- Docs: `DETAILS.md` (1999 lines; CPU workers and thread placement, per-card defaults, memory modes),
  `AMD_HIP.md`, `AMD_HIP_PERFORMANCE.md`, `INTEL.md`, `INTEL_ARC.md`, `A770_SPEED_SPEC.md`, `MAC.md`,
  `OLDER_GPUS.md`, `NVIDIA_V100.md`, `NVFP4.md`, `MMVQ_IL_TABLE.md`, `BATCHED_DMA.md`, `KV_PREFETCH.md`,
  `STRIX_HALO.md`, `STRIX_HALO_WINDOWS.md`, `MULTI_GPU.md`, `DGX_SPARK_LINUX.md`, `BENCHMARK_PROTOCOL.md`,
  `HOW_IT_WORKS.md`, `DISJOINT_EXPERT_CACHE.md`, `VRAM_ELASTIC.md`, `CAPABILITIES.md`, `QUANTS.md`,
  `SECOND_GPU.md`, `SPLIT_SERVE.md`
- Contracts & core headers: `engine/include/strata/backends/provider.hpp`,
  `engine/include/strata/execution/capabilities.hpp`,
  `engine/include/strata/execution/numerical_contract.hpp`,
  `engine/include/strata/core/arch_defaults.hpp`, `engine/src/core/arch_defaults.cpp`,
  `engine/include/strata/core/dma_batch.hpp`, `pcie_fetch_overlap.hpp`, `graph.hpp`,
  `expert_cache.hpp`, `cpu_moe_pool.hpp`, `auto_cache.hpp`, `device.hpp`, `arch_probe.hpp`
- Kernels: `engine/src/kernels/cpu/nvfp4_avx512.cpp`, `nvfp4_avx2.cpp`;
  `engine/src/kernels/cuda/` (QSA attention, `native_mmvq.cu`, verify kernels, dense FP4/FP8 GEMMs)
- Backend providers: `engine/src/backends/{cuda,hip,metal,sycl}/provider.hpp`
- Calibration tables: `terminal/tools/hip/gfx1100-hipblaslt-100100.txt`,
  `gfx1151-hipblaslt-100401.txt`, `tuning/rocblas/`

### Local agCompute sources (`D:/bing/agCompute`)

- `docs/PERFORMANCE.md` — this document (baselines, mechanisms, headroom, tracker, research, Strata analysis)
- `docs/BACKEND_STATUS.md`, `docs/API.md`, `docs/ROADMAP.md`, `docs/LLM_GUIDE.md`, `docs/DEVICES.md`,
  `docs/QWEN4_BACKEND_ANALYSIS.md`, `docs/ACE_INVOKE_GUIDE.md`
- `src/hip/hip_kernel.c` — auto `__launch_bounds__` for gfx906 VGPR spill avoidance
- `src/core/engine_kernel.c`, `src/core/engine_runtime.c`, `src/core/engine_primitives.c`,
  `src/core/engine_device.c`, `src/core/engine_memory.c`, `src/core/engine_cpu_isa.c`
- `include/ace.h`, `include/ace_runtime.h`, `include/ace_qwen4_kernels.h`
- `tests/bench_backends.c`, `tests/bench_gemm.c`, `tests/bench_gemv_quant.c`, `tests/bench_qwen4.c`,
  `tests/bench_launch_floor.c`, `tests/bench_launch_geometry.c`, `tests/bench_buffer_pool.c`,
  `tests/lib/ace_ab.h`


