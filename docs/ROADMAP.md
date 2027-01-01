# AgCompute Roadmap

Goal: let LLM inference projects (e.g. Qwen-series MoE models) develop with one kernel codebase on CPU/AMD/NVIDIA/OpenCL devices, with multi-device collaborative inference support.

## Completed (performance tuning track)

Device-agnostic mechanism track driven by [`PERFORMANCE.md`](PERFORMANCE.md) §5–§6
(per-item status, evidence and the prioritized backlog; single source of truth).
Principle: callers and kernel authors never see device/vendor/ISA differences — the framework
internalizes dispatch. Every item is verified by `ctest` before commit.

- **Compile-time / capability mechanisms**: JIT-time arch guards (OPT-C04), device capability
  bitmask (OPT-T04), CPU ISA-tiered dispatch with deterministic override (OPT-T09).
- **Portable perf primitives**: persistent grid suggestion (OPT-O03), non-temporal load/prefetch
  and layout helpers (OPT-M04/M05), async global→shared copy (OPT-M08), double-buffered pipeline
  (OPT-B02).
- **Internal runtime mechanisms**: launch-geometry auto-tuning (OPT-O10 / partial OPT-B16),
  hotspot-triggered internal launch/compile autotuner (OPT-O12, core landed 2027-01-01 and extended
  with the internal device profile: default-on `ACE_AUTOTUNE=0`-disableable profile-derived block
  candidates plus compile-config variants limited to backend-declared knobs, parameterized kernels
  using device-agnostic `ACE_TILE`/`ACE_UNROLL` macros with compile-config-only tuning even on
  explicit-block and 2D/3D launch paths, profile-derived occupancy (`min_blocks_per_cu`) and
  shared-memory carveout candidates on CUDA/HIP with `ACE_SHARED` literal capacity as a block-sweep
  safety bound, persistent-grid candidates for `NBLOCKS`/`GRID_X` grid-stride kernels derived from
  `ace_device_suggest_grid()` (clamped below the full grid, 18th persisted column), and
  device-derived `ACE_VEC_WIDTH` vector-width candidates ({2,4}, 19th persisted column, OPT-C12), on
  private-buffer snapshots with bit-exact + ≥3% gain gates and version-guarded seed tables), 2D/3D
  auto launch geometry (profile-aware thread limit and wave alignment), and
  `ace_kernel_launch_pick` equivalent-candidate auto-selection,
  internal device self-calibration probes with checksummed cross-process persisted cache
  (OPT-A09, `src/core/engine_calibration.c`: portable dependent-FMA micro-probe measures the
  compute-saturation thread count, and a device-independent streaming probe over the OPT-C12
  `ACE_VEC_WIDTH` DSL measures sustained bandwidth plus fastest block/vector width;
  `ace_device_suggest_grid()` uses `effective_threads` as a lower bound, fixing Vulkan placeholder
  `compute_units=1` under-subscription and feeding O12 persistent-grid candidates, while
  `preferred_block`/`preferred_vector_width` prioritize O12 block/vector candidate order under the
  bit-exact + ≥3% gain gate),
  internal device buffer pool (OPT-M09), Vulkan descriptor cache + stream batching (OPT-O11),
  lightweight adaptive CPU block barrier (OPT-B18), CPU 1D fast indexing, Vulkan stream-host
  callback (OPT-P05).
- **Measurement / validation**: `bench_launch_floor` (OPT-O06), `ace_tune_configs` shape-sweep
  calibration tool with `--verify` and version-guarded solution tables (OPT-A04, landed 2027-01-01),
  `bench_autotune` (OPT-O12 A/B), `bench_launch_geometry`
  (buffer sizing + per-path warm-up fixed), full cross-backend regression on current Windows host
  (25/25, 5 devices) and Linux baseline (22/22, 8 devices). Details and measurements:
  [`PERFORMANCE.md`](PERFORMANCE.md); verified device inventory: [`DEVICES.md`](DEVICES.md).

## Completed (v1.2.6)

- **Global device function library `ACE_DEVICE_LIB`**: register a pure C-style, dtype-agnostic device helper source once and share it across all `ACE_KERNEL` definitions (cross-kernel device-side helper reuse). GPU backends inject it during translation (CUDA/HIP `__device__ inline`, OpenCL `inline`, Vulkan plain functions); the CPU backend expands it in an anonymous namespace at compile time; the device library version is part of the cache key.
- Added `Device_Lib_Test` (3 kernels sharing 3 helpers, FLOAT32/FLOAT16/BFLOAT16 × CPU/OpenCL passing).

## Completed (v1.2.5)

- **Dual-type kernels `ACE_KERNEL_MIXED` + dtype2 cache key**: one kernel source can use both `ACE_T` (`dtype`) and `ACE_T2` (`ace_launch_config_t.dtype2`, `ACE_DTYPE_AUTO` means follow the main dtype) template types, with `k_to_float/k_from_float` and `k_to_float2/k_from_float2` conversion helpers, enabling single kernels with different input/output precision (e.g. F16 input + F32 accumulation/output). Regular `ACE_KERNEL` stays single-type (`using ACE_T2 = ACE_T;`) with zero combination-instantiation overhead; only `ACE_KERNEL_MIXED` pays the `(dtype, dtype2)` combination cost (compile-cost experiment: 70 kernels × 100 combinations ≈ 45s, hence on-demand expansion).
- All five backends inject `ACE_T2`, `k_to_float2/k_from_float2`, and emulated type definitions (CUDA/HIP/OpenCL/Vulkan; CPU-side template dispatch); `ace_kernel_def_t` and `ace_kernel_cache_key` include `dtype2`, so different `(dtype, dtype2)` combinations never share cache entries.
- `tests/test_mixed_dtype.c` (`Mixed_Dtype_Test`) covers 5 `(ACE_T, ACE_T2)` pairs × 2 mixed kernels, passing on CPU/OpenCL; also fixed missing placeholders and argument misalignment in the Vulkan translator's `VK_MIXED_PREFIX`.

## Completed (v1.2.4)

- **128-bit vector load/store and packed dot-product primitives** (top priority for Qwen4 decode bandwidth bottlenecks): added `k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`, `k_vdot4_i8`, `k_f16x2_to_f32/k_bf16x2_to_f32`, unified across five backends (CUDA/HIP `float4/uint4`, OpenCL `vload4/vstore4`, CPU reference semantics + unaligned fallback).
- **Qwen4 vector kernels and microbenchmarks**: `include/ace_qwen4_kernels.h` added `q4_gemv_q8_vec` (helper `q4_unpack_dot4` + vector loads), `q4_vec_dot_i8`, `q4_vec_half2_unpack`; `tests/bench_vec_gemv.c` compares scalar vs vector Q8 GEMV (CPU ~1.2x, OpenCL ~1.17x), with an optional block argument.
- **CPU block-level collective primitives exposed as API**: `k_reduce_sum/max/min`, `k_prefix_scan`, and `_ace_shared_alloc` moved from macro implementations in `include/ace.h` into `engine_primitives.c` / `engine_cpu.c` (`ace_cpu_block_reduce/scan`, `ace_cpu_shared_begin/alloc`); the header keeps only one-line thin forwarding, and element operations reuse `X`'s own operators via a `combine` callback; shared-memory thread_local state converged from "one per kernel class per dtype" to "one per thread".
- **Fixed CPU reduction barrier storm**: CPU block-level reduce/scan changed from tree reduction with `log2(BSIZE)+1` barriers to sequential reduce/scan with a fixed 2 barriers, correct for any block size; `bench_vec_gemv CPU 64` dropped from 996 ms/iter to 377 ms/iter.
- Fixed a correctness bug in the vectorized `q4_gemv_q8_vec` reduction write-back not using `work[0]`.

## Completed (v1.2.3)

- **CPU complex primitives exposed as API**: `k_f16_to_f32/k_f32_to_f16/k_bf16_to_f32/k_f32_to_bf16`, `k_dot4_i8`, `k_fma`, and 13 CPU atomic primitives (`ace_cpu_atomic_*`) are all implemented in `src/core/engine_primitives.c` and exported with `ACE_API` via `ace_core`; `include/ace.h` keeps only declarations + one-line thin forwarding, removing `<intrin.h>` and `__atomic`/`Interlocked` platform branches.
- **New mixed-precision and general primitives**: `k_fma`, `k_ldg`, `k_syncwarp`, `k_warp_reduce_sum/max/min`, and 16-bit half/bf16 bit-pattern conversions (allowing multiple dtypes in one kernel).
- **Multi-function source support**: CUDA/HIP/OpenCL translators split helpers + entry function with `ace_split_functions`; helpers are compiled as `__device__ inline` / `inline` while the entry stays a kernel. The Vulkan translator also splits and translates helpers (`src/vulkan/vulkan_type_utils.c`); conformance tests for full `ACE_DEVICE_LIB` parity remain to be added.
- **Qwen4-35B-A3B-style kernel suite and end-to-end inference benchmarks**: `include/ace_qwen4_kernels.h` (RMSNorm, RoPE, SwiGLU, Q8_PACKED GEMV, GQA+int8 KV attention, mixed-precision conversion, warp reduction, int8 quantization, residual add, KV offset append); `tests/test_qwen4_kernels.c` and `tests/bench_qwen4.c` cover FLOAT32/FLOAT16/BFLOAT16 × CPU/OpenCL, with end-to-end single decode layer compared token-by-token against host reference.
- **CPU block-level scheduling optimization**: persistent OpenMP team replaces per-block fork/join; benchmarks select reduction block size per backend, CPU reaches thousands of tok/s.

## Completed (v1.2.2)

- Removed built-in DSL kernels (GEMM/GEMV series are no longer injected into compilation units); the framework returns to its "primitives + user kernels" positioning.
- Extended public primitives: block-level `k_reduce_sum/max/min` and `k_prefix_scan` gained warp-shuffle fast paths; added `k_dot4_i8` (CUDA `__dp4a` / HIP `sdot4` / scalar elsewhere).
- Moved built-in kernels one by one into performance test cases: `tests/bench_gemm.c` (tiled GEMM, INT8 GEMM, MoE grouped GEMM), `tests/bench_gemv_quant.c` (Q8_PACKED / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K), all ordinary `ACE_KERNEL` sources.
- Internal compile config extensions: `max_threads` (`__launch_bounds__`), `max_regs` (`--maxrregcount`), `opt_level` (HIP `-O3`), included in the cache key; not exposed publicly yet.
- Fixes: duplicate BF16 emulation type injection (`kmul`/`ksub`), uninitialized `kernel_def.config` on the async path, Windows scanning for `libace_be_*.dll`, OpenCL subgroup default fallback.

## Completed (v1.2.1)

- `ACE_SHARED(type, name, count)` and `BARRIER()`: block-level shared memory and barriers on CUDA/HIP/OpenCL/CPU; CPU automatically switches to block-level OpenMP scheduling.
- GPU backend argument limit raised to 32; OpenCL argument-setting error checks; debug printing of generated kernel code off by default (`ACE_DEBUG_KERNEL=1` to enable).

## Completed (v1.2.0)

- Unified 1D/2D/3D index variables across CPU/CUDA/HIP/OpenCL: `GID/GID_X/Y/Z`, `LID/LID_X/Y/Z`, `BID/BID_X/Y/Z`, `BSIZE`, `NBLOCKS`, `GRID_X/Y/Z`.
- Added LLM-friendly type conversion and math functions: `k_to_float`, `k_from_float`, `kexp`, `klog`, `kpow`, `ksqrt`, `krsqrt`, `ktanh`, `kabs`, `kmax`, `kmin`.
- Added `ace_buffer_copy` supporting same-device direct copy and cross-device host-staged copy.
- Fixed CUDA context selection for memory read/write/free under multi-device contexts.
- Added representative LLM kernel tests: RMSNorm, SwiGLU, softmax, row-vector linear layer.
- Added multi-device interop tests: buffer copy and kernel execution across CPU/CUDA/OpenCL/HIP.
- Moved CPU dispatch into the CPU backend and enabled OpenMP automatically (backend auto-detection).

## Next Phase: Device Self-Characterization and Large-Gain Optimization (PERFORMANCE.md §3–§4)

Research completed 2026-12-30: [`PERFORMANCE.md`](PERFORMANCE.md) §3–§4
(per-device headroom, magnitudes and framework-internal mechanisms; tracker IDs in §5–§6).
Principle unchanged: **callers and kernel authors never distinguish devices**; the framework
identifies device capabilities and tunes internally. Priority order by magnitude:

1. **P0 — Device self-calibration (OPT-A09)**: OpenCL subgroup correctness self-probe, CPU
   physical-core/topology probe, Vulkan vendor-extension CU/wave probe, and the effective-
   parallelism timing probe with checksummed cross-process persisted cache (landed 2027-01-01;
   `ace_device_suggest_grid()` consumes it as a lower bound, fixing Vulkan placeholder CU=1).
   Remaining: sustained bandwidth probe, generic block/vector-width sweep, autotune/occupancy
   consumption.
2. **P0 — CPU SIMD/ISA code generation (OPT-B17 landed 2026-12-30; T13, C12 remain)**:
   OPT-B17 removed per-element thread_local writes in `_ACE_CPU_RANGE_BODY` and added baseline +
   AVX2+FMA multiversioning selected by `ace_cpu_isa_caps()` (`fma_peak_est` 1.78→324–366 GFLOPS,
   `vec_add` 9.38→17.8–18.9 GB/s on M2, bit-identical via `CPU_ISA_Tiers_Test`; §2.8.14).
   Remaining: AVX-512/VNNI/AMX tiers, MSVC equivalent (Clang x86-64 landed 2026-12-30),
   `__restrict__` alias hints (C07), CPU matrix-engine lowering (T13), and GEMM tile-loop
   vectorization. Device-agnostic vector-width polymorphism (C12) landed via `ACE_VEC_WIDTH` /
   `ACE_VEC_LOAD` / `ACE_VEC_STORE` + O12 tuning.
3. **Autotuner extended search space (OPT-O12 core landed 2027-01-01, `PERFORMANCE.md` §2.8.15)**:
   online profile-derived block search with backend-declared compile knobs (tile/unroll/fast-math/
   launch bounds/register budget/opt-level where supported), per-kernel×device×shape cache and
   offline calibration (`ace_tune_configs`, OPT-A04) are implemented. Remaining extensions:
   deeper A09 calibrated properties (sustained bandwidth/block-sweep probes) feeding candidate
   generation. Persistent-grid (O03/O12) and vector-width (C12) candidate dimensions are landed.
4. **P0 — Transparent submission batching / auto-graph mode (OPT-O13)**: merge async
   submissions on all backends (Vulkan already batches 32), optional documented auto-capture of
   repeated launch sequences; sync API semantics unchanged by default.
5. **P1 — Matrix-engine forms and fallback chain (OPT-T02, T05, T06, B01)**: parameterized
   `k_mma_tile` lowering to CUDA mma/WGMMA/TMA/tcgen05 → HIP MFMA/WMMA → Vulkan cooperative
   matrix → CPU vector/VNNI/AMX → scalar reference; init-time correctness probe for driver safety.
6. **P1 — Pinned staging + async DMA (OPT-M14)**: internal pinned staging for blocking
   `buffer_read/write` (CUDA/OpenCL/Vulkan use pageable blocking copies today); overlap with compute.
7. **P1 — Persistent compiled-artifact cache (OPT-C11, landed 2026-12-31)**: NVRTC PTX/hipRTC
   code object/OpenCL binary/Vulkan SPIR-V on disk keyed by final source+config+device+driver,
   integrity checked with LRU trim; cold start ~10–40× lower (CUDA/HIP/OpenCL/Vulkan verified).
   Remaining refinement: `VkPipelineCache` persistence.
8. **P1 — CPU topology-aware scheduling (OPT-B19, partial 2026-12-31)**: physical-core
   `compute_units`, concurrent block groups inside one OpenMP team with per-group barrier/shared
   memory, large-input auto block=4; remaining P/E-core affinity and NUMA/SMT policy.
   **P2 — multi-device P2P/overlap (OPT-S01/S02/S07)**.

Validation: every item goes through `tests/lib/ace_ab.h` (restart-per-arm, median, bit-exact
gate) and adds tests per `PERFORMANCE.md` §4.9. HIP/ROCm, CUDA sm_80+, Vulkan
cooperative matrix and Metal remain unverifiable on the current host and stay code-aligned until
target hardware is available.

## Next Phase: Advanced Kernel Capabilities and Performance Optimization

> Superseded in priority by the headroom phase above where they overlap; items below remain
> valid background and are kept for continuity.

1. **Block-level reductions and GEMM basics**
   - Use `ACE_SHARED`/`BARRIER()` to add reusable block-level reduction patterns and rewrite row-parallel RMSNorm/softmax versions.
   - Implement tiled GEMM in tests (FP32/FP16/BF16/INT8 accumulation) to validate multi-level tiling and edge handling.
   - Provide reusable kernel patterns for QKV projection, SwiGLU, and MoE expert matrix multiplications.
2. **Warp/subgroup and vectorization**
   - Portable warp/subgroup shuffle, atomics, block-level reduce/scan, `k_dot4_i8`, 128-bit vector load/store / half2·bf16x2 unpack, and the 16x32x16 packed FP16 MMA tile primitive (CUDA sm_80+ `mma.sync`, portable fallback on other backends) are available; next, extend to wider vectors (256-bit) and rocWMMA / fuller Tensor Core forms.
   - Per-kernel compile config (`max_threads` / `max_regs` / `opt_level`) is wired into backends and cache keys; expose publicly once stable.
3. **CPU block-level scheduling performance**
   - Persistent OpenMP team avoids rebuilding thread groups per block; further optimize thread count vs block size matching.
   - Block-level reduce/scan barriers reduced to a fixed 2, alleviating barrier storms in multi-block scenarios; the CPU backend still has a generic barrier at the end of each block, so reduction kernels are recommended to use block=1 on CPU (parallelize across the grid); later introduce a "grid-dimension parallelism + per-thread independent reduction" schedule to eliminate inter-block barriers further.
   - CPU vectorization and native FP16/BF16 compute paths.
4. **Kernel-to-kernel calls and multi-function sources**
   - `ACE_KERNEL_MIXED` + dtype2 cache key (v1.2.5) and global device function library `ACE_DEVICE_LIB` (v1.2.6) are complete; next, consider semantic types `ace_half` / `ace_bf16`.
   - Device-side dynamic kernel launch is not portable across backends and is out of scope for now; public helper reuse is covered by `ACE_DEVICE_LIB`.
   - Vulkan multi-function source conformance tests (splitting is implemented; verify `ACE_DEVICE_LIB` parity).
5. **Higher-performance kernel mechanisms**
   - Dynamic shared memory >48 KB opt-in + carveout are implemented behind the device-agnostic `ACE_SHARED_DYN` declaration (OPT-O01, `Dynamic_Smem_Test`); next: Tensor Core / WMMA primitives.
   - Disk/AOT caching and autotune to further close the gap between custom kernels and hand-tuned libraries.

## Multi-Device Inference Direction

1. **Asynchronous execution**
   - Per-device stream/queue and events to overlap host-device and device-device copy and compute.
   - Add async versions and explicit synchronization for `ace_buffer_write/read/copy`.
2. **Large cross-device transfers**
   - Chunked host staging (bounded temporary memory usage).
   - Detect and enable P2P/peer copy (direct CUDA/HIP device-to-device copy), falling back to host staging on failure.
3. **Multi-device scheduling layer**
   - Select devices by properties (memory, compute capability, type).
   - Provide tensor-splitting / multi-device parallel execution examples covering multi-GPU attention/expert layers for Qwen-like models.
4. **Common quantization and MoE patterns**
   - INT8/INT4 dequantization-load and mixed-precision accumulation helpers.
   - General pattern tests for MoE routing / expert-index kernels.

## Quality and Compatibility

- Add every new kernel capability to `tests/test_kernel.c` / `tests/test_llm_kernels.c` / `tests/test_multidevice.c`.
- Keep `math` function numerical error within FLOAT32/FLOAT16/BFLOAT16 tolerances.
- Bring the Vulkan backend to equivalent DSL coverage in environments with the SDK.
