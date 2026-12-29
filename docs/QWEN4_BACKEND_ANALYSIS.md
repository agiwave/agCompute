# Qwen4 Backend Capability and Performance Analysis (main branch)

> Scope: kernel-layer case study (Qwen4-style quantized GEMV, attention, MoE, GDN kernels) and the
> backend mechanism fixes it required. Device inventory/verification: [`DEVICES.md`](DEVICES.md);
> framework-level tuning status and measurements: [`PERFORMANCE_MECHANISMS_RESEARCH.md`](PERFORMANCE_MECHANISMS_RESEARCH.md),
> [`PERFORMANCE.md`](PERFORMANCE.md). Kernel-layer gaps listed here are inputs to the tracker, not
> framework built-in kernels (ACE remains primitives + user kernels).

## Conclusion

The main branch **can** serve as a custom-kernel inference backend for models such as Qwen4-35B-A3B, and already has the main mechanisms needed for high performance. However, the performance kernels in the current test suite are still naive implementations, with a clear gap to the tuned built-in kernels on the Qwen4 branch. The gap comes mainly from **kernel implementation style** (multi-row shared activations, vectorized block decoding, flash attention / GQA merging, dp4a grouped GEMM, LDS staging, etc.), not from the engine being unusable. Before migration, several mechanism defects on HIP/CUDA/Vulkan in main were fixed; otherwise custom kernels would fail to compile or give inconsistent results across the five backends.

## Mechanism Fixes and Enhancements in This Round

| Location | Issue / Enhancement |
|----------|---------------------|
| `src/hip/hip_type_utils.c` | Fixed `k_prefix_scan` macro string truncation and misplaced `dot4` prefix |
| `src/cuda/cuda_type_utils.c` | Fixed `__dp4a` overload ambiguity (explicit `(int)` on both operands) |
| `src/vulkan/vulkan_device.c` | Instance API 1.2; enabled `shaderInt8`, `shaderFloat16`, 8/16-bit storage device features |
| `src/vulkan/vulkan_type_utils.c` | Multi-function source (helper translation, pointer-helper specialization per call site); C integer to GLSL type rewriting; buffer element type mapping (including `unsigned short`/`short`/`char`); boolean condition rewriting; int8/16 extensions; mixed-precision `uint16_t`; vector macro `while(false)`; explicit casts in `k_vdot4_i8`; subgroup reductions; device function library placed before argument macros to avoid naming conflicts |
| `src/cuda/cuda_kernel.c` / `src/cuda/cuda_backend.h` | Automatically call `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` when dynamic shared memory >48KB |
| `src/hip/hip_kernel.c` / `src/hip/hip_runtime_ext.c` / `src/hip/hip_backend.h` | Automatically call `hipFuncSetAttribute` when dynamic shared memory >48KB |
| `include/ace_qwen4_kernels.h` / `tests/test_qwen4_kernels.c` | Fixed the assumption that device buffers are zero-initialized; added migrated Qwen4 tuned kernels and correctness tests |

## Migrated Qwen4 Tuned Kernels (main test cases)

1. `q4_gemv_q8_4rows` / `q4_gemv_q8p_4rows`: Q8_PACKED GEMV, 4 rows per block sharing activations, each thread processes 8/16 K elements, 4 groups of `k_reduce_sum` reductions.
2. `q4_gemv_gguf_4rows`: **single-kernel format dispatch** for GGUF Q8_0/Q4_0/Q4_K/Q5_K/Q6_K, 8-element per-thread chunking (block scale decoded only once), 4-row shared activations, linear decoding `w = A*q + C`; the loop/shared activations/reduction/write-back are written once, with format differences encapsulated in decode helpers within the same `ACE_KERNEL` multi-function source (fmt 0..4 selector).
3. `q4_attention_flash_split` + `q4_attention_combine`: tiled flash attention (GQA + int8 KV + causal/sliding window), tile=128 online softmax, split-KV partial results written to scratch then combined. Current version block=512: each block handles 4 query tokens of the same head (degrades to 1 when M=1), with K/V loaded once per tile and shared. In the score phase 4 threads cooperate on one KV token (each thread handles D/4 columns, partial sums written to red[4*512], lane4==0 aggregates), masked by each query token's causal/window range; softmax updates per query token using block-level `k_reduce_max` / `k_reduce_sum`; in the PV phase 4 thread groups handle token subsets by mod 4, reusing the same V bytes across 4 query tokens, acc[4] stays in registers, and results are merged in shared memory at the end; K dot-product and PV 4-token loops are unrolled at compile time. On HIP prefill dropped from 9.524 ms to 2.277 ms (4.2×), decode from 0.355 ms to 0.256 ms (1.4×). Corresponds to the tiling and split-KV approach in the Qwen4 branch's `attention_flash_device.h`. Tried block=1024 (8 groups) but it got slower due to occupancy / reduction overhead, reverted to 512.
4. `q4_attention_flash_tile` + `q4_attention_combine`: portable tiled flash attention (plain FP32 primitives). Each block covers 8 query tokens × up to 4 query heads (32 rows), block=512 (32 rows × 16 lanes), grid=(ceil(M/8), Hkv*ceil(gq/4), nsplit); BK=16, Q/K/V/P staged in LDS (~27KB, fits Vulkan 32KB shared limit), K/V reused across 32 rows; row stride 129 avoids bank conflicts; score loop unrolled by 4 columns, PV accumulates 8 columns per thread in registers, BK=16 unrolled over 4 tokens, out-of-D columns zeroed on load to remove inner branches; invalid rows skip score/PV. M<=4 still uses the old `q4_attention_flash_split` (fixed 32-row tile is wasteful for decode), M>4 uses tile, selected on the host. HIP prefill 2.277→1.390 ms (1545 GFLOPS, 1.6×), CUDA 3.752→2.336 ms (1.6×), Vulkan RADV 3.223→2.386 ms.
5. `q4_moe_gate_up_i8`: MoE gate/up fused int8 dp4a GEMM + SwiGLU, using `k_vload4u` + `k_vdot4_i8` to handle packed weights and quantized activations.
6. `q4_gdn_step`: GDN step, following the Qwen4 branch's row-group merged memory-access geometry: block=(32,8) (32 consecutive columns × 8 row-groups), grid=(h_v, ceil(S/32), 1); when S<=128 each thread caches S/8 rows of state in a local array and reads/writes state only once; when S>128 it uses the generic two-pass scan path; shared work[256] performs cross-row-group reduction. pair_mode 0/1 covers `qh=head/(h_v/h_k)` and `qh=head%h_k` respectively. Added `BARRIER()` between the reduction read and the second work write to avoid cross-row-group races on CPU/Vulkan.

All of the above kernels are ordinary `ACE_KERNEL` custom kernels using only public primitives, with no built-in DSL.

### Deduplication Mechanism for Multi-Format Quantized Kernels

- The 5 GGUF quantization formats no longer each have their own GEMV kernel: they share the block loop and reduction skeleton of `q4_gemv_gguf_4rows`, with format decoding encapsulated as helpers in the same multi-function source;
- The `ACE_DEVICE_LIB` device library is suited to pure scalar helpers unrelated to ACE_T/buffer pointers and reusable across kernels; here, decode helpers taking weight-buffer pointers live inside the kernel's multi-function source (Vulkan specializes pointers per call site);
- Q8_PACKED keeps a separate kernel because it uses `unsigned int*` packed words and a separate scale array;
- Trade-off: single-kernel runtime `fmt` dispatch adds a small branch/register overhead. On HIP, Q4_K/Q5_K/Q6_K measured equal or faster, Q8_0 about -3%, Q4_0 (cheapest to decode) about -23%; if a format becomes hot, keep a dedicated kernel or split helpers further per format.

## Verification Results (Measured in This Round)

- `build-main/bin/test_qwen4_kernels`: **21 passed, 0 failed** (CPU, CUDA, HIP, 4 Vulkan devices × FLOAT32/FLOAT16/BFLOAT16; includes 6 quantized GEMV variants, MoE int8 fusion, tiled flash attention / split-KV combine, and GDN step tests). GDN cases cover S=64 (pair_mode 0/1, register path) and S=136 (two-pass path), checking both outputs and updated state; attention covers M=2 (old split path) and M=5/128 (tile path), including M=2,N=140,D=64 multi-tile and M=5,N=33,winsz=7 scenarios.
- `ctest` under `build-main`: **14/14 passed** (baseline before changes).
- `bench_gemv_quant` HIP (gfx906) FLOAT32 N=K=4096 comparison (GB/s):

| Format | Naive | Optimized (dedicated kernels) | Optimized (single-kernel dispatch) |
|--------|-------|-------------------------------|------------------------------------|
| Q8_PACKED | 187.4 | 232.8 | 232.6 |
| Q8_0 | 130.0 | 187.4 | 180.8 |
| Q4_0 | 69.0 | 129.1 | 99.3 |
| Q4_K | 39.0 | 72.1 | 75.2 |
| Q5_K | 44.1 | 82.4 | 87.5 |
| Q6_K | 56.8 | 92.5 | 129.3 |

- `bench_gemv_quant` CUDA optimized version (measured during the dedicated-kernel phase; no reliable re-measurement after refactoring because other processes occupied the GPU): Q8_PACKED 142.0→190.1, Q8_0 98.9→160.0, Q4_0 54.4→105.6, Q4_K 31.0→88.8, Q5_K 33.5→88.3, Q6_K 48.2→114.8 GB/s.
- Added `bench_attention` (naive `q4_attention_gqa_i8` vs flash split-KV + combine; decode compares against naive for validation, prefill only measures flash because the naive kernel triggers RADV device timeout), measured (FLOAT32, causal, nsplit=4, D=128, M=128/N=2048 prefill):
  - Current (tile prefill + old split decode): HIP gfx906 prefill 1.390 ms / 1545 GFLOPS, decode 0.252 ms / 66.7 GFLOPS; CUDA RTX A3000 prefill 2.336 ms / 920 GFLOPS, decode 0.098 ms / 172 GFLOPS.
  - Vulkan: RADV VEGA20 prefill 2.386 ms / 900 GFLOPS, decode 0.521 ms; NVIDIA RTX A3000 prefill 13.13 ms / 164 GFLOPS, decode 0.752 ms; Intel ARL prefill 25.83 ms / 83 GFLOPS, decode 1.416 ms; llvmpipe prefill 65.92 ms / 33 GFLOPS, decode 2.677 ms (running multiple Vulkan devices consecutively occasionally produced one RADV launch failure; rerunning alone was normal, readings vary).
  Initially HIP prefill was 9.524 ms / 225.5 GFLOPS; compared with Qwen4 branch records (HIP 0.290 ms / 7167 GFLOPS, CUDA 0.61 ms), the current gap is about 4.8× (HIP) / 3.8× (CUDA). The early gap was mainly because each block had only one `(m,h)`, causing K/V to be reread; the tile kernel now shares KV across 32 rows, but a gap to Qwen4 remains: Qwen4 shares KV across 128 rows (32 tokens × 4 heads) and uses half2 packed dot products; this implementation uses 32 rows × plain FP32 primitives, limited by Vulkan's 32KB shared memory and public primitives.
- `bench_gemv_quant` main naive kernel baseline (N=4096, K=4096, FLOAT32):

| Backend | Format | Effective Bandwidth | Compute | Time |
|---------|--------|---------------------|---------|------|
| HIP (gfx906) | Q8_PACKED | 187.47 GB/s | 332.71 GFLOPS | 0.101 ms |
| HIP (gfx906) | Q4_K | 43.00 GB/s | 152.36 GFLOPS | 0.220 ms |
| HIP (gfx906) | Q5_K | 49.99 GB/s | 145.03 GFLOPS | 0.231 ms |
| HIP (gfx906) | Q6_K | 70.05 GB/s | 170.38 GFLOPS | 0.197 ms |
| CUDA (RTX A3000) | Q8_PACKED | 141.38 GB/s | 250.90 GFLOPS | 0.134 ms |
| CUDA (RTX A3000) | Q4_K | 30.68 GB/s | 108.70 GFLOPS | 0.309 ms |
| CUDA (RTX A3000) | Q5_K | 33.60 GB/s | 97.48 GFLOPS | 0.344 ms |
| CUDA (RTX A3000) | Q6_K | 48.36 GB/s | 117.62 GFLOPS | 0.285 ms |

- `bench_qwen4 CUDA`: correctness OK, 478.0 tok/s (2.092 ms/tok, naive kernels).
- OpenCL backend was not built on this machine and was not verified.

Qwen4 branch documented records (for reference, not re-measured on main): gfx906 MoE gate/up prefill 28.62→2.41 ms, afmt=INT8 0.56→5.47 TFLOPS; flash attention 6.22 ms / 334 GFLOPS→0.290 ms / 7167 GFLOPS; RTX A3000 flash attention 5.17→0.61 ms; GEMV 8-element blocks/multi-row sharing about 1.5–1.7×; decode attention GQA merge + split-KV 0.123→0.057 ms; GDN step S=128 19.2→8.2 µs.

## Remaining Mechanism and Migration Gaps (by Priority)

1. **Attention performance details**: the current tiled kernel shares KV across 32 rows (HIP prefill 1.390 ms / 1545 GFLOPS), still about 4.8× from the Qwen4 branch (HIP 0.290 ms). The gap comes from 32-row vs 128-row KV reuse, FP32 scalar primitives vs half2 packed dot products, and the Vulkan 32KB shared budget. Next, without breaking portability, evaluate a 64-row tile (needs F16 shared or smaller BK), packed dot-product primitives, and decode-specific geometry (decode still uses the old split kernel).
2. **Further quantized GEMV optimization**: 8-element chunking and multi-row shared activations are migrated; can still add unaligned 32-bit word assembly/64-bit loads, F32-path LDS activation staging, and streaming load primitives (`k_ldcg`), and continue evaluating the impact of single-kernel dispatch on low-overhead formats.
3. **MoE grouped GEMM**: `tests/bench_gemm.c`'s `bench_gemm_grouped` already has per-expert grouped int8 tile GEMM (including transposed B layout and correctness checks); activation quantization fusion, weight prefetch/multi-stage pipelining, and per-expert tile scheduling have not yet been migrated into the Qwen4 test suite and benchmarks.
4. **GDN multi-token / chunk paths**: step is migrated; chunked scan / prefill paths have not been migrated or verified.
5. **Primitives and mechanisms**:
   - Missing `k_ldcg` (streaming/cache-bypass load) and half2/bf16x2 packed dot-product primitives;
   - `max_threads` / `max_regs` / `opt_level` compile config remain internal and are not exposed via `ace.h` (high-performance tuning needs per-kernel launch bounds);
   - Async streams/events and zero-copy external memory import interfaces do not cover all inference paths;
   - Some Vulkan drivers (Intel ARL) have inconsistent warp-level shuffle and `gl_SubgroupSize` behavior; cross-backend kernels should prefer block-level `k_reduce_sum` (already the fallback in test kernels); that path is not suitable as the sole reduction method for Vulkan performance-critical kernels.

## Suggested Next Steps

1. Add dedicated performance benchmarks for flash attention, quantized GEMV, and GDN step (including decode shapes), and re-measure CUDA/HIP/Vulkan when the machine is idle.
2. Migrate MoE grouped GEMM activation quantization fusion and tile scheduling into Qwen4 tests/benchmarks.
3. Expose compile config as needed, add `k_ldcg` / half2 dot primitives, and update `docs/API.md`.
