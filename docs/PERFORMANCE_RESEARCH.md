# High-Performance LLM Compute Optimization: Research and Reference Analysis

> Volume I (industry and case-study overview). For the capability-level analysis of hardware
> optimization mechanisms across all Strata backends and the **progress tracker mapping every
> researched technique to its agCompute status**, see `docs/PERFORMANCE_MECHANISMS_RESEARCH.md`
> (Volume II — single source of truth for implementation status).
>
> Purpose: a foundational reference for planning AgCompute (ACE) performance work. It combines
> (1) industry practice across 2024–2026, (2) device-level optimization principles, (3) backend-specific
> techniques for CPU / CUDA / HIP / Vulkan / OpenCL / Metal, and (4) a deep case study of the local
> `D:/bing/Strata-gfx906` project, including its direct A/B comparisons against an "ACE" engine.
>
> Evidence discipline: every quantitative claim states its source and measurement conditions.
> Industry numbers from secondary sources are treated as order-of-magnitude references, not as
> reproducible local benchmarks. Local Strata numbers are real measurements on MI50 (gfx906) and
> other named machines; agCompute numbers are from `docs/PERFORMANCE.md` on this Windows machine.
>
> **Important scope note**: `engine/docs/ACE_INTEGRATION.md` in `Strata-gfx906` compares Strata against an
> external "ace (AgierCompute)" runtime that ships built-in LLM kernels (`ace_llm_moe_gu`,
> `ace_llm_moe_down`, `ace_llm_rmsnorm`, `ace_gdn_scan`, `ace_gemv_q8_0_batch_lds_body`, `ace_set_active_stream`).
> That runtime is **not** the current `D:/bing/agCompute` workspace (which has no `ace_llm_*` built-ins;
> see `src/core/`). Its A/B results are still highly actionable as design evidence for ACE, but must
> not be reported as measurements of the current agCompute tree.

---

## 1. Executive Summary

1. **The governing law is memory traffic, not peak FLOPS.** Training is bounded by the memory wall plus
   the communication wall; inference Prefill is compute-bound while Decode is HBM-bandwidth-bound. Every
   successful optimization family attacks one of: bytes moved (quantization, KV compression, fusion,
   weight layout), useful work per byte (tiling, tensor cores, batching/speculative decoding), or exposed
   latency (launch overhead, synchronization, scheduling).
2. **Kernel-level wins do not automatically become end-to-end wins.** Strata's gfx906 campaign recorded
   as many negative as positive A/B results (online-softmax attention, i8-tile full-wave unrolling,
   GDN `PP=2`, loop unroll hints). The reason is consistently either compiler codegen regression,
   changed wave occupancy, or a hotspot that was smaller than assumed. A disciplined per-phase GPU-event
   timing breakdown plus restart-per-arm A/B is the precondition for any optimization.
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

---

## 2. Fundamental Performance Model

### 2.1 Roofline and Arithmetic Intensity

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

### 2.2 The Four Cost Layers of an ACE Kernel Launch

| Layer | Typical cost | ACE current observation | Dominant fixes |
|---|---|---|---|
| Host API + argument marshalling + cache lookup | sub-µs to few µs | `gateway_hot` 0.16 µs CPU, 12.66 µs CUDA, 8.79 µs OpenCL | cached scalar args (done for OpenCL), persistent handles, graph capture |
| Runtime submission / driver / queue wake | 3–15 µs GPU, 8–110 µs OpenCL | CUDA async 12.46 µs, OpenCL async 8.32 µs / sync 89.38 µs | batch async + one `ace_stream_sync`; CUDA/HIP graphs; avoid per-call sync |
| Kernel execution (compute / memory) | 5 µs–100 ms | Q8_0 2048→512 only ~5–15 µs; GEMM gate/up dominates prefill 30.6% | packed layouts, small-M LDS tiling, vector/non-temporal loads, tensor cores, fusion |
| Data movement between devices / host | PCIe / HBM bandwidth | CPU→CUDA 16 MB 4.17 GB/s after staging reuse | pinned staging, P2P, async overlap, device-role placement |

A key practical consequence from Strata's A/B: when the kernel itself takes 5–20 µs, a fixed 3.7–4.7 µs
runtime overhead is a 20–90% tax. **Small-kernel optimization must start with the launch path, not the
arithmetic.**

---

## 3. Industry Experience Survey

### 3.1 Training Side

| Technique | Mechanism | Representative result / note |
|---|---|---|
| 3D parallelism (DP/TP/PP) + EP | Replicate / shard layers / shard experts; DeepSpeed ZeRO-1/2/3 shards optimizer, gradients, parameters | ZeRO-3 + CPU offload achieved near-linear scaling to 2T params on 1024 GPUs (>157 TFLOPs/GPU) |
| Activation checkpointing + mixed precision | Recompute activations to save memory; BF16/FP16/FP8 compute | Standard for >100B training |
| FlashAttention family | IO-aware tiling + online softmax + backward recompute; O(N²)→O(N) memory | FA1 2–4× and 10–20× less memory; FA2 ~73% A100 peak; FA3 ~740 TFLOPS FP16 / ~1.2 PFLOPS FP8 on H100 (≈75% peak vs FA2's ~35%); FA4 ~1600 TFLOPS/s on B200 (≈71% peak) |
| FP8 training | E4M3 with per-tile (1×128) / per-group (128×128) scaling; BF16 optimizer states | DeepSeek-V3 large-scale FP8 MoE training; ~2× theoretical throughput vs BF16, half memory |
| Communication overlap | DualPipe (fwd/bwd communication fusion), DeepEP (FP8, NVLink↔RDMA, hook-based overlap), Ring/Ulysses sequence parallelism | DeepSeek-V3 trained on ~2048 H800 with ~2.788M GPU-hours, no unrecoverable loss spikes |
| Architecture–system co-design | MLA (low-rank KV, ~70 KB/token in DeepSeek-V3 ≈ 1/7 of LLaMA-3.1), MoE sparsity (671B/37B active), auxiliary-loss-free balancing, MTP | Directly reduces both decode bandwidth and KV memory |

### 3.2 Inference Side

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

---

## 4. Hardware-Device-Specific Optimization

### 4.1 NVIDIA (Ampere / Ada / Hopper / Blackwell)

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

### 4.2 AMD (GCN/CDNA gfx906, CDNA3/4, RDNA2/3/4)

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

### 4.3 Intel Arc / Xe (SYCL, OpenCL, Vulkan)

- **XMX / ESIMD matrix engines**: Alchemist grouped XMX expert launch raised prompt 1K–6K from
  35.1/61.7/79.3/66.3 to 46.4/83.1/110.4/114.8 tok/s (Strata `docs/INTEL.md`); Battlemage AOT builds
  use oneMKL/XMX with 128K int8 KV at 888 tok/s prefill / 66.6 tok/s decode on a 24–32 GB card.
- **PCIe / host mirror is often the real bottleneck**: A770 behind PCIe 3.0 x4 measured only 1.7–1.8 GB/s
  transfer; moving missing experts to the CPU pool (9–11 tok/s) beat pinned-mirror GPU fetch (2.5 tok/s).
- **Vulkan coopmat**: `VK_KHR_cooperative_matrix` enabled on Intel Xe2; on RDNA3 it can be enabled
  (no longer needing `GGML_VK_DISABLE_COOPMAT`), giving ~+5% token generation with `-fa 1`.

### 4.4 Apple Silicon (Metal)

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

### 4.5 CPU

- Decode CPU inference is **memory-bandwidth-bound**: multi-channel DDR capacity and bandwidth dominate
  more than core count. Quantized GGUF (Q4_K_M + imatrix) + mmap is the standard baseline.
- **AVX-512 / AVX2 / AMX**: KTransformers uses arithmetic-intensity-aware hybrid kernels — high-ARI
  prefill experts on Intel AMX with 64-byte-aligned, tile-aware weight layouts; low-ARI decode on a
  different path. DeepSeek V3-0324 on a single machine: 17.2 tok/s single batch, 32 tok/s 4-batch,
  >400 tok/s prefill.
- **Synchronization/penalty**: Strata's CPU pool on EPYC 7452 (8-channel DDR4-2400, 106 GB/s) shows
  that when all experts fit in RAM the CPU path can be competitive; when PCIe and host staging dominate,
  CPU misses beat GPU pinned-mirror fetches.

### 4.6 Multi-Device and Heterogeneous Placement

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

---

## 5. Per-Backend Optimization Guide for AgCompute

### 5.1 Current Baseline (this workspace, `docs/PERFORMANCE.md`)

| Phase | CPU | CUDA (GTX 1050 Ti) | OpenCL (UHD 630) | HIP / Vulkan |
|---|---|---|---|---|
| `launch_sync` | 0.10 µs | 14.84 µs | 89.38 µs | not measured on this machine |
| `launch_async` | 0.10 µs | 12.46 µs | 8.32 µs | not measured |
| `event_rt` | 0.03 µs | 13.12 µs | 115.46 µs | not measured |
| `compile_cold` | N/A | 64.73 ms | 409.37 ms | not measured |
| `h2d` / `d2h` | 12.33 / 12.89 GB/s | 7.47 / 6.48 GB/s | 9.34 / 9.53 GB/s | not measured |
| `d2d` / `memset` | 12.33 / 23.60 GB/s | 383.13 / 48.24 GB/s | 11.94 / 18.98 GB/s | not measured |
| `vec_add` (4M) | 1.28 GB/s | 95.45 GB/s | 21.50 GB/s | not measured |
| `fma_peak_est` | 3.91 GFLOP/s | 2488 GFLOP/s | 306.82 GFLOP/s | not measured |
| `gemm_fp32` (512×2048×1024) | 0.10 GFLOP/s | 1148 GFLOP/s | 38.55 GFLOP/s | not measured |

Baseline optimizations already implemented: cache key includes `dtype/dtype2/device-lib version/compile
config`; OpenCL scalar-arg value cache (pointer args deliberately not cached); `CL_QUEUE_PROFILING_ENABLE`
removed from default queue; CUDA/HIP sync launch narrowed to default stream; reusable host staging
buffer (CPU→CUDA 16 MB copy 1.69→4.17 GB/s); `getenv` cached; `ACE_DEBUG_KERNEL` gating; profiling
callback `ace_kernel_profile_set` (host_us only, zero sync in launch path).

### 5.2 CPU Backend

- **Current**: persistent OpenMP team; `ACE_SHARED`/`BARRIER()` triggers block-level scheduling;
  block reduce/scan uses fixed 2 barriers; `GID/LID/BSIZE` thread-local; CPU primitives exported from
  `ace_core` in `engine_primitives.c` / `engine_cpu.c`.
- **Known semantic constraint**: shrinking the OpenMP team for software SIMT batching broke
  `k_reduce_sum`/`k_prefix_scan` because all `BSIZE` logical threads must hit the barrier together
  (reverted). **Block-level barrier semantics outrank CPU scheduling micro-optimization.**
- **Optimization priorities**:
  1. SIMD vectorization of the generated C++ kernel loops (compile with `-O3 -march=native` when
     available; emit `#pragma omp simd` or explicit AVX2/AVX-512/NEON paths for the inner K loop).
  2. Grid-parallel / row-parallel scheduling that avoids inter-block barriers (align with ROADMAP §3):
     let one logical thread own an independent reduction output so no `ACE_SHARED`/`BARRIER()` is needed.
  3. Native FP16/BF16 compute (`_Float16` / `__bf16` where supported) instead of scalar emulation.
  4. Quantized weight kernels with AVX2/AVX-512 VNNI `vpdpbusd` / AMX tile instructions for high-ARI
     prefill; cache-blocked weight layout (64-byte aligned, tile-aware) matching the instruction width.
  5. Prefer `ace_kernel_launch_async` + batched submission; CPU launch is already 0.10 µs so batching
     mainly benefits mixed CPU+GPU pipelines.

### 5.3 CUDA Backend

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

### 5.4 HIP Backend (with gfx906 emphasis)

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

### 5.5 Vulkan Backend

- **Current**: GLSL 450 + SPIR-V translation, subgroup built-ins (`GL_KHR_shader_subgroup_*`),
  push constants with alignment handling, `sync`/`query`/`wait_event` stream extensions, empty-batch
  event implementation, `pWaitDstStageMask=TOP_OF_PIPE` workaround for Intel ANV/Mesa, debug output
  gated by `ACE_DEBUG_KERNEL`. Known gaps: Vulkan shader driver shuffle behavior can diverge from
  `gl_SubgroupSize` (Intel ARL) → prefer `k_reduce_sum`; Vulkan multi-function source splitting is implemented (`src/vulkan/vulkan_type_utils.c`), conformance tests remain.
- **Priorities**:
  1. **Cooperative matrix (`VK_KHR_cooperative_matrix` / `VK_NV_cooperative_matrix`)**: expose an
     optional tensor-core path with capability detection and portable fallback; this is the single
     biggest Vulkan LLM gap vs CUDA/HIP (llama.cpp reports coopmat + `-fa 1` ≈ +5% on RDNA3 and Xe2
     support).
  2. `subgroup_size_control` / `VK_EXT_subgroup_size_control` to select wave32/wave64 explicitly.
  3. Persistent compute workgroups + shared-memory swizzle; minimize push-constant updates (batch
     parameters into a storage buffer when > limits).
  4. Finish multi-function source splitting to enable `ACE_DEVICE_LIB` parity.

### 5.6 OpenCL Backend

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

### 5.7 Metal Backend (currently reserved: `ACE_DEVICE_METAL`, count=0)

- If implemented: use unified memory (zero-copy buffers / `MTLBuffer` with `MTLStorageModeShared`),
  `simdgroup` matrix functions and Metal 4 Tensor API / Neural Accelerators on M5+, `MTLComputePipelineState`
  caching and command-buffer batching (one command buffer per verify window), `MTLHeap` residency sets
  (macOS 15+) for ~3/4 RAM residency, MPS for fast prefill GEMMs where available, and a repacked
  expert layout for SSD streaming. Guard macOS version capabilities in backend capability macros.

---

## 6. Deep Dive: `D:/bing/Strata-gfx906`

### 6.1 Project and Hardware Context

`Strata-gfx906` is a gfx906 optimization branch of Strata (baseline upstream main Release 0.2.33),
targeting **AMD Instinct MI50 / MI60 / Radeon VII (gfx906, wave64)**. All numbers below are from real
MI50 32 GB hardware, ROCm 5.10, Qwen4-35B-A3B UD-Q4_K_M, INT8 KV, 256K context, DFlash2 speculative
decoding. Strata itself uses mutually exclusive CUDA / HIP / SYCL / Metal backends (one GPU backend per
build); gfx906 is a HIP build with a CUDA→HIP compatibility layer (`STRATA_HIP_GFX906`), not a fifth
backend. Local machine also has RTX A3000 Mobile 12 GB (sm_86), Intel Arrow Lake iGPU + NPU, and
20-core Core Ultra 7 265K — useful for cross-device policy analysis.

### 6.2 Profiling-Driven Methodology (the most transferable practice)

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

### 6.3 gfx906-Specific Optimizations (verified positive)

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

### 6.4 Negative Results (equally valuable)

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

### 6.5 Multi-Device Device-Role Policy (`DEVICE_POLICY.md`)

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

### 6.6 Direct A/B: "ACE (AgierCompute)" vs Strata on MI50 (`engine/docs/ACE_INTEGRATION.md`)

This is the most directly relevant evidence for agCompute's roadmap. Same MI50, same day, same weights
and scales, grouped restart-per-arm A/B (200 iterations; ±2–5% repeatability).

**Q8_0 GEMV (`native_mmvq` vs `builtin_gemv[_batch]`, ratio <1 means ACE faster)**
| Shape | cols=1 | cols=4 | cols=6 |
|---|---|---|---|
| 2048→8192 (17.83 MB) | Strata 31.3 / 569 GB/s vs ACE 36.5 / 488 (**1.17×**) | 53.6 vs **80.3** (1.50×) | 98.1 vs **111.9** (1.14×) |
| 4096→2048 (8.91 MB) | Strata 53.3 / 167 vs **ACE 27.6 / 323 (0.52×, ACE 1.9× faster)** | 46.5 vs 53.2 (1.14×) | 46.7 vs 74.8 (1.60×) |
| 2048→512 (1.11 MB) | 5.3 vs 14.5 (2.76×) | 8.4 vs 23.3 (2.77×) | 10.7 vs 28.1 (2.62×) |

After ACE added `ace_gemv_q8_0_batch_lds_body` (small-M LDS activation tiling + lane-cooperative weight reads +
2-byte-aligned 32-bit decode), the large-shape multi-column gap closed from 2.6–4.5× to 1.1–1.6×.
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

---

## 7. Gap Analysis: agCompute vs Strata vs Industry

| Dimension | agCompute (current tree) | Strata-gfx906 | Industry best practice | Priority |
|---|---|---|---|---|
| Public kernel model | `ACE_KERNEL` / `ACE_KERNEL_MIXED` / `ACE_DEVICE_LIB`, `ACE_T`/`ACE_T2`, unified `sizes` | Hardcoded CUDA/HIP/SYCL/Metal `.cu`/`.metal` | CUTLASS/CuTe DSL, Triton, tile-level DSL | keep clean API |
| Built-in LLM kernels | none (framework = primitives + user kernels; Qwen4 suite in `include/ace_qwen4_kernels.h` + tests) | deep fused Q8/Q4_K/Q5_K/GDN/QSA/MoE family | vLLM/SGLang/TRT-LLM operator libraries | **P0** |
| Small-kernel launch floor | CUDA 12.46 µs async, OpenCL 8.32 µs async; `ace_graph_*` exists but not used in decode path | ~3.7 µs/call sync tax measured on ACE; Strata uses event timing + async helper | CUDA/HIP Graph, persistent kernels, kernel-arg caching | **P0** |
| gfx906 VGPR / wave64 | auto `__launch_bounds__` in `hip_kernel.c`; `k_wave_size()`/`k_lane_id()`; `k_mma_f16_16x32x16` | wave64 swizzle, reduce12, `GDN_COMMIT_HI` 138 VGPR/0 spill | architecture-specialized kernels + codegen validation | **P0** |
| Quantization formats | INT8/FP16/BF16/FP32 + `k_dot4_i8` + `k_vload4*`; no Q4_K/Q5_K/IQ kernels | Q8_0, Q4_K, Q5_K, Q6_K, Q5_1, IQ3_S, IQ4_NL, NVFP4 | FP8/NVFP4/MXFP4, AWQ/GPTQ, GGUF K-quants | **P0/P1** |
| Weight layout & activation ABI | user-managed buffers; Q8_PACKED in `ace_qwen4_kernels.h` | lossless planes + non-temporal loads + LDS staging; int8 Q8_1 activations | dequant-hidden-in-MMA, layout fused with tile | **P0** |
| Tensor cores | `k_mma_f16_16x32x16` (sm_80+), portable fallback | WMMA/WMMAC on RDNA3/4, MFMA on CDNA, MMQ | WGMMA/UMMA/TMEM, coopmat, XMX, Metal 4 Tensor | **P1** |
| BLAS solution selection | JIT only; `ace_gateway_*` for native fallback | rocBLAS + hipBLASLt calibration tables keyed by arch/lib/version | CUTLASS autotune, cuBLASLt heuristics | **P1** |
| Autotune / config exposure | `ace_compile_config_t` internal; `ace_kernel_profile_set` host_us | 200+ switches, 20 gfx906 defaults, 70 tuning JSON configs, A/B harness, parse_kernel_timing.py | torch.compile max-autotune, vLLM V1 autotune | **P1** |
| Multi-device | CPU/CUDA/HIP/OpenCL/Vulkan in one process; streams/events/graphs/copy present | mutually exclusive backends; helper via POSIX shm; `cuda-hip` 102.79 tok/s | PD separation, Wide-EP, EPLB, Dynamo | **P2** |
| Vulkan / OpenCL / Metal | Vulkan subgroup + GLSL, OpenCL fallback, Metal reserved | Vulkan not used; OpenCL not used; Metal full engine | Vulkan coopmat; OpenCL fallback; Metal 4 + MLX | **P2** |

---

## 8. Recommended Optimization Roadmap for agCompute

Guiding principles (from `AGENTS.md`): project goals and long-term quality first; public API stays small;
cross-backend semantic consistency with documented, predictable degradation; incremental verifiable
deliverables; no silent divergence.

### P0 — Remove the floor, then fix the dominant LLM kernels (highest confident ROI)

1. **Stream-batched submission and launch-floor instrumentation**
   - Add `bench_launch_floor` measuring: N launches with per-call sync vs N launches + one
     `ace_stream_sync` vs `ace_graph_*` across CPU/CUDA/HIP/OpenCL/Vulkan.
   - Document and encourage "one stream + one sync per batch" in `docs/API.md` and the LLM guide.
   - Acceptance: CUDA/HIP per-call overhead ≤2 µs in graph/batch mode on the local GTX 1050 Ti /
     MI50 (where available); no semantic change.
2. **Packed Q8_0/Q4_K/Q5_K GEMV and small-M LDS tiling**
   - Port the measured Strata insights into reusable `ACE_KERNEL` patterns / `ACE_DEVICE_LIB` helpers:
     lossless plane repack, 16-byte aligned vector + non-temporal loads, LDS activation staging
     (`ACE_SHARED`), `R` rows per block, persistent grid-stride workgroups, single fall-through loop
     shape (avoid LLVM exec-mask branch regression).
   - Add int8/Q8_1 activation ABI option alongside F32 so activation bytes drop 4×.
   - Acceptance: on MI50 gfx906, 2048→8192 Q8_0 multi-column GEMV ≥400 GB/s; 2048→512 small-shape
     launch-floor overhead isolated and reported; `bench_gemv_quant` extended to Q4_K/Q5_K.
3. **Fused GDN/RMSNorm+GATE and MoE expert paths**
   - Single-token path: fuse recurrence + out-norm + sigmoid(z) gate (Strata 25.54 µs vs ACE 41.31 µs).
   - Multi-token (T≥8) path: scan-style kernel with low µs/token (Strata observed ACE scan 5.53 µs/token).
   - MoE: T=1 grouped gate/up+SwiGLU+down+weighted combine; add T≥8 window expert kernel before
     claiming verify-window parity; compare Q4_K/Q5_K vs int8 weight bytes end-to-end.
4. **gfx906 / wave64 codegen hardening**
   - Document auto `__launch_bounds__` and expose `max_regs`/occupancy via compile config; add a
     `test_wave64` parity+timing case for `k_warp_reduce_*`, `ACE_SHARED`, `BARRIER()`, and LDS swizzle.
   - Add an ISA/spill check (`--print-resource-usage` for HIP) in the gfx906 benchmark path.

### P1 — Debug/profiling, autotune, tensor cores

5. **Phase-level profiling facility**: complement `ace_kernel_profile_set` (host_us only, zero sync) with
   an opt-in, documented stream-event timing API for per-phase GPU ms (never inserted implicitly into the
   launch path; keeps cross-backend semantics uniform).
6. **Shape→solution table for native BLAS fallback**: extend `ace_gateway_register_kernel` with a
   `(device arch, library version, shape/stride/workspace)` keyed solution table, guarded fallback when
   incompatible, plus a calibration tool (`ace_tune_blas` analogue of `tune_rocblas`).
7. **Tensor-core GEMM / grouped GEMM**: extend `k_mma_f16_16x32x16` to INT8/FP8, add tiled GEMM and
   grouped MoE GEMM benchmarks on CUDA sm_80+ and HIP (MFMA/WMMA), with XOR SMEM swizzle and
   non-power-of-two tile occupancy checks.
8. **Reproducible A/B harness**: adopt Strata's discipline — restart-per-arm, fixed synthetic prompts,
   median of N trials, log both positive and negative results, parse phase timings into a report,
   and gate merged optimizations on end-to-end token output equality (not just kernel microbenchmarks).

### P2 — Backend breadth and multi-device

9. **Vulkan cooperative matrix** + `subgroup_size_control` + multi-function source splitting;
   **OpenCL vectorized tiled GEMM** + subgroup opt-in; **Metal backend** on unified memory with
   Metal 4 Tensor API if Apple Silicon support becomes a goal.
10. **Multi-device orchestration examples**: device-role placement (`hot`/`cold`/`PLE`), async helper
    overlap with pinned staging buffers, PD separation demo, and cross-backend consistency tests.

---

## 9. Risks and Open Questions

- **Semantic consistency vs architecture specialization**: Strata's fastest paths are often architecture-
  specific and not bitwise identical (e.g. TC path rel_rms ~1.2e-7, `MIN_T=2/3` argmax divergence).
  ACE should keep opt-in, documented precision/launch contracts and test token-level equivalence.
- **Compiler codegen fragility**: Strata's 4.5× regression from a loop-shape change shows that JIT
  template refactoring needs ISA/timing regression gates, not only correctness tests.
- **Small-kernel optimization ceiling**: once the kernel is 5–15 µs, runtime overhead dominates;
  improving only the arithmetic yields diminishing returns.
- **ROCm version drift**: gfx906 is no longer officially supported in ROCm 6.4+, so HIP/gfx906 tuning
  must be tied to a pinned toolchain and rocBLAS version (solution tables must include version guards).
- **Measurement coverage**: this machine has no ROCm/HIP, Vulkan SDK, or Apple Silicon; all HIP,
  Vulkan, and Metal performance claims in this report come from Strata's documents or industry sources
  and are explicitly marked as such. agCompute's local measurements cover CPU, CUDA (GTX 1050 Ti),
  and OpenCL (UHD 630) only.

---

## 10. References

### Industry sources
- FlashAttention-3 (Hopper async pipeline, TMA/WGMMA, warp specialization, FP8 block quant):
  https://llm-infra-atlas.github.io/attention/fa/03_fa3_hopper_async ; arXiv:2407.08608
- FlashAttention-4 (Blackwell, TMEM, conditional rescaling, CuTe DSL):
  https://baike.baidu.com/item/FlashAttention-4/67461770 ; https://cname.openbayes.net/cn/stories/8cb5ad2290d4bb8392cbd3a780655f8b
- vLLM large-scale serving / Wide-EP / DBO / EPLB (2.2k tok/s/H200): https://vllm.com.cn/blog/large-scale-serving
- vLLM / SGLang / TensorRT-LLM framework comparison:
  https://ascendai.csdn.net/69dcb60072111d255bf8a2dd.html ; https://weimeta.cn/support/glossary/vllm-sglang
- 2026 LLM inference acceleration survey (KV compression, speculative decoding, quantization):
  https://blog.csdn.net/DK_Allen/article/details/163128598
- Stanford CS336 Lecture 10 (Inference Optimization): https://gitcode.csdn.net/69ba062054b52172bc6230ad.html
- GPU kernel principles (XOR swizzle, DeepGEMM FP8 accumulation, FA2/3/4 pipeline):
  https://solariar.net/llm_inference/llm_gpu_kernels.html
- AI compute chip landscape (B200 / MI300X / TPU v7 / domestic accelerators):
  https://www.eefocus.com/article/2036144.html ; https://cj.sina.com.cn/articles/view/1651428902/626ece2602001n45q
- CANN ecosystem and migration cost: https://forum.huawei.com/enterprise/cn/zh/thread/blog/3cb835a3-b0fd-45aa-86a2-db5c8fbe1e2d?blogId=3cb835a3-b0fd-45aa-86a2-db5c8fbe1e2d
- AMD gfx906 wave64 migration and ROCm support status:
  https://modelscope.cn/posts/440916 ; https://github.com/ollama/ollama/issues/11569
- Vulkan cooperative matrix / llama.cpp backend:
  https://github.com/ggml-org/llama.cpp/pull/14001 ; https://blog.csdn.net/gitblog_00896/article/details/154901263

### Local Strata-gfx906 sources (`D:/bing/Strata-gfx906`)
- `docs/GFX906_BRANCH.md` — branch overview, gfx906 optimizations, measured prefill/decode
- `docs/KERNEL_TIMING_BREAKDOWN.md` — phase timing breakdown, 3 rounds of positive/negative A/B
- `docs/LOCAL_MULTIHW_ASSESSMENT.md` — multi-hardware feasibility, merge validation, switch inventory
- `docs/DEVICE_POLICY.md` — hot/cold/PLE roles, `cuda-hip` helper, async pipeline, long-context A/B
- `docs/AMD_HIP_PERFORMANCE.md` — RX 7900 XTX / gfx1100 HIP MMQ + hipBLASLt calibration
- `docs/QUANTS.md`, `docs/INTEL.md`, `docs/INTEL_ARC.md`, `docs/A770_SPEED_SPEC.md`, `docs/MAC.md`
- `engine/docs/ACE_INTEGRATION.md` — direct ACE vs Strata A/B on MI50 (GEMV / GDN / MoE)
- `engine/src/core/arch_defaults.cpp` — gfx906/gfx1150/gfx1151/gfx12 default switch tables
- `engine/src/kernels/cuda/qsa_decode_attn.cu` — XOR swizzle, reduce12, PDL pipelining
- `engine/src/kernels/cuda/native_mmvq.cu` — Q8_PACKED planes, non-temporal loads, LDS tiling, loop-shape codegen note
- `engine/src/kernels/cuda/verify_kernels.cu` — `GDN_COMMIT_HI` VGPR/spill analysis
- `tuning/best.json`, `tuning/cuda-hip-best.json`, `tuning/rocblas/` — calibrated configurations
- `bench/prefill_ab.py`, `bench/decode_ab.py`, `bench/parse_kernel_timing.py`, `bench/multi_gpu_probe.py`

### Local agCompute sources (`D:/bing/agCompute`)
- `docs/PERFORMANCE.md` — phase-by-phase baseline and optimizations
- `docs/BACKEND_STATUS.md`, `docs/API.md`, `docs/ROADMAP.md`, `docs/LLM_GUIDE.md`, `docs/QWEN4_BACKEND_ANALYSIS.md`
- `src/hip/hip_kernel.c` — auto `__launch_bounds__` for gfx906 VGPR spill avoidance
- `src/core/engine_kernel.c`, `src/core/engine_runtime.c`, `src/core/engine_primitives.c`
- `include/ace.h`, `include/ace_runtime.h`, `include/ace_qwen4_kernels.h`
- `tests/bench_backends.c`, `tests/bench_gemm.c`, `tests/bench_gemv_quant.c`, `tests/bench_qwen4.c`
