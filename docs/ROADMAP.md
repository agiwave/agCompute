# AgCompute Roadmap

Goal: let LLM inference projects (e.g. Qwen-series MoE models) develop with one kernel codebase on CPU/AMD/NVIDIA/OpenCL devices, with multi-device collaborative inference support.

## Completed (performance tuning track, 2026-12-30)

Device-agnostic mechanism track driven by `docs/PERFORMANCE_MECHANISMS_RESEARCH.md` (Vol II tracker); every item verified by ctest before commit. Principle: callers and kernel authors never see device/vendor/ISA differences — the framework internalizes dispatch.

- **OPT-C04 JIT-time architecture guards** (`9c46f17`): `ace_device_guards_prelude` injects `ACE_DEVICE_ARCH_TIER` / `ACE_DEVICE_CAPS` / `ACE_WAVE_SIZE` + `ACE_ARCH_IS` / `ACE_ARCH_AT_LEAST` / `ACE_HAS_*` on all five backends; GLSL-preprocessor-compatible forms throughout (`test_arch_guards` 8/8).
- **OPT-T04 device capability bitmask** (`fd2cd48`): `ACE_DEVICE_CAP_{MMA_F16,DP4A,FP8,XMX,VNNI,NATIVE_F16}` + `ace_device_props_t.capabilities`; host query and JIT macro injection share one source per device (`test_arch_guards` probes 6–7).
- **OPT-O03/M04/M05 portable perf primitives** (`c3cf6a6`): `ace_device_suggest_grid()` (persistent grid from device metadata, conservative fallback), `k_nt_load`/`k_prefetch` (CUDA `__ldcs` + PTX L2 prefetch, documented no-op degradation), `k_swizzle_xor`/`k_lds_pad` (bank-conflict helpers, pure-int GLSL-safe) — `test_perf_primitives` 24/24.
- **OPT-T09 CPU ISA-tiered dispatch** (`bb6ddad`): `ace_cpu_isa_caps()` runtime probe (SSE2/AVX/AVX2/AVX512F/VNNI/NEON), `ACE_FORCE_CPU_ISA` deterministic downgrade-only override, runtime function table dispatching `ace_cpu_dot4_i8` (portable vs AVX2, bit-exact); CPU VNNI capability reporting via the single source (`test_cpu_isa` ×2 ctest entries).
- **OPT-O06 launch floor benchmark** (`8a7da70`): `bench_launch_floor` measures N×sync vs batch-32 async+single sync vs graph replay on all 8 local devices; batch-mode floor CUDA 1.61 / OpenCL 1.69 / HIP 2.27 µs/call — CUDA/OpenCL meet the ≤2 µs/call acceptance; decode path should use async submission + single stream sync. Small-graph replay is slower than batched submit (instance/upload not amortized at 32 nodes); decode-window-scale graph validation is next.
- **Local cross-backend regression hardening** (`d37474e`, `24e0637`): CUDA 11+ `cuGraphInstantiate_v2` and shared FP16/BF16 emulation conversion (`test_qwen4_kernels` FLOAT16), OpenCL `clFlush` on idle-stream query + MinGW `SwitchToThread` pause, Vulkan internal filtering of non-conformant Mesa Dozen D3D12 bridge ICDs + `ACE_DEBUG=1` pipeline error reporting; enables full Windows CPU/CUDA/OpenCL/Vulkan validation.
- **OPT-O10 / partial OPT-B16 internal launch geometry auto-tuning** (`8776862`, `12cd194`): `ace_device_auto_launch_1d` + cached `ace_kernel_needs_block` remove the hardcoded `block=256` from `ace_kernel_invoke`; hardware-subgroup GPUs keep 256, software-SIMT block kernels converge to power-of-two `[4,64]` at ~half `compute_units`, explicit `ace_launch_config_t` always wins. `test_launch_geometry` + `bench_launch_geometry` A/B (CPU ~9× with OPT-B18: 4.6–5.1 vs 43–47 ms/launch; Vulkan 1.11×).
- **OPT-B18 lightweight CPU block barrier** (`5b22971`, `da935db`): CPU blocked dispatch and `BARRIER()` use a cache-line-separated `seq_cst` generation barrier with adaptive spin (4096 spins then OS yield) and thread-private context instead of `#pragma omp barrier`, eliminating Windows libgomp's 153–312 µs barrier cost; fully internal to the CPU backend. 4-thread barrier 153.6→0.34 µs (~450×), CPU block kernel 327→1.6 ms/launch (~200×), `ctest` wall time 153.7→108.9 s.
- **OPT-M08 portable async global→shared copy** (`1f1de65`): `ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT` with array base + element offsets (no C pointer arithmetic) maps to CUDA sm_80+ `cp.async.cg/ca` + commit/wait groups, OpenCL `async_work_group_copy`, and documented work-group-distributed scalar copy + barrier on HIP/CPU/Vulkan; `test_async_copy` 12 cases PASS on 5 local devices.
- **OPT-B02 portable double-buffered pipeline** (`test_pipeline`): 4-tile global→shared pipeline built on M08 + M05 (`ACE_SHARED` + `ACE_ASYNC_COPY*`), `Pipeline_Test` PASS on 5 local devices; sm_80+ hardware `cp.async` overlap remains unmeasured locally.
- **OPT-M09 internal device buffer reuse pool** (`29b6e70`): core-level best-fit reuse of regular `ace_buffer_alloc/free` native buffers, no public API; Managed/Async/Wrap semantics unchanged; flushed on device release / `ace_cleanup`. `test_buffer_pool` + `bench_buffer_pool` PASS on 5 devices; CUDA/Vulkan repeated alloc/free ~500–600 µs → ~0.1–0.2 µs (`ACE_BUFFER_POOL=0` A/B).
- **OPT-O11 Vulkan descriptor cache + stream batching** (`8efd5ee`): cache bound `VkBuffer` handles and accumulate up to 32 dispatches per `vkQueueSubmit`, flush+wait before descriptor mutation or pipeline rebuild; caller API unchanged. `bench_launch_floor` Windows Vulkan async 201.44→5.02 µs/call (GTX 960M), 204.00→13.23 µs/call (Intel HD 530).
- **OPT-P05 Vulkan stream-host callback** (`96bdec1`): `vk_stream_launch_host_func` flushes and waits prior stream work then invokes the callback on the host thread, giving all five backends consistent `ace_stream_launch_host_func` semantics with no caller branching; `test_runtime.c:stream_host_func` PASS on 5 local devices.
- Docs synced: `PERFORMANCE_MECHANISMS_RESEARCH.md` (C04/T04/O03/M04/M05/T09/O10/M08/B02/M09/O11/B18/P05 → IMPLEMENTED, B16 → PARTIAL, O06 benchmark landed; dashboard 45/19/19, 112 tracked), `PERFORMANCE.md` §3.1 Linux re-baseline + §3.2 internal launch geometry / async copy + §3.3 buffer pool / Vulkan batching + §3.4 CPU block barrier, `BACKEND_STATUS.md` (primitive matrix + ctest 22/22 Linux, 25/25 Windows), `API.md` / `LLM_GUIDE.md` (stream-batched submission guidance).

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

## Next Phase: Advanced Kernel Capabilities and Performance Optimization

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
   - Dynamic shared memory, Tensor Core / WMMA primitives.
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
