# Performance Optimization Tracker: Research Findings vs. AgCompute Implementation Status

> Volume II (progress tracker). Extends `docs/PERFORMANCE_RESEARCH.md` (Volume I, industry and
> case-study survey). This document is the **single source of truth** for tracking every optimization
> technique discovered in the research against agCompute's actual implementation status.
>
> **Central thesis**: AgCompute should remain a **mechanism provider** — it does not define concrete
> LLM kernels, but provides the cross-device / cross-platform mechanisms needed to define and run them.
> `D:/bing/Strata-gfx906` is therefore treated as a large, real-world catalog of *requests to a kernel
> framework*: every hardware optimization there maps to a concrete capability requirement
> (compile-time specialization, occupancy control, memory/pipeline primitives, numeric contracts,
> runtime dispatch, calibration). Techniques that belong to the kernel or inference-engine layer are
> tracked explicitly as `OUT OF SCOPE` with their agCompute enabling mechanism noted, so nothing
> discovered in the research is left without a disposition.
>
> Audit baseline: **2026-12-29**, against the local `D:/bing/agCompute` tree and `D:/bing/Strata-gfx906`.
> All code references are local; Strata's backends are mutually exclusive CUDA / HIP / SYCL / Metal
> (plus CPU pool), and gfx906 is one architecture inside the HIP backend, not the whole story.

---

## 1. Status Taxonomy and Traceability Rules

### 1.1 Status codes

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
`Gap` links to the twelve framework-level gaps `G1`–`G12` defined in §4.

### 1.2 Traceability ID scheme

`OPT-<group><NN>` where group is `C` (compile-time/codegen), `O` (occupancy/launch),
`M` (memory/layout/pipeline), `P` (overlap/graph/dependency), `T` (tensor cores/ISA),
`Q` (quantization/numeric contract), `S` (runtime/residency/multi-device),
`A` (calibration/profiling/A-B), `I` (industry/engine-layer), `B` (backend infrastructure).
IDs are stable: never renumber an existing item; append new items to the appropriate group.

### 1.3 What each row must contain

Every researched optimization technique has exactly one row with: **source evidence** (file, marker,
or measured effect), **agCompute counterpart** (concrete code location or explicit absence),
**status**, **priority / gap**, and **acceptance & verification scope**. Status changes require the
protocol in §6.

---

## 2. Progress Dashboard

### 2.1 Status distribution (baseline 2026-12-29, updated 2026-12-30)

| Status | Count | Share |
|---|---:|---:|
| `IMPLEMENTED` | 48 | 42.5% |
| `PARTIAL` | 18 | 15.9% |
| `NOT IMPLEMENTED` | 18 | 15.9% |
| `DEFERRED` | 2 | 1.8% |
| `OUT OF SCOPE` | 25 | 22.1% |
| `VALIDATION PENDING` | 1 | 0.9% |
| **Total tracked techniques** | **113** | 100% |

> Updated 2026-12-30: C04, T04, O03, M04, M05, T09, O10, M08, B02, M09, O11, B18, P05 promoted
> `PARTIAL`/`NOT IMPLEMENTED` → `IMPLEMENTED` (commits `9c46f17`, `fd2cd48`, `c3cf6a6`, `bb6ddad`,
> `8776862`, `1f1de65`, `66ae1f6`, `29b6e70`, `8efd5ee`, `5b22971`, `da935db`, `96bdec1`); O06 benchmark landed
> (`8a7da70`, CUDA/OpenCL batch-mode ≤2 µs/call; see §6.2).
> Local Windows regression added `d37474e` (CUDA/OpenCL build + FP16 emulation consistency),
> `24e0637` (Vulkan non-conformant D3D12 bridge ICD filtering); internal launch geometry
> auto-tuning (OPT-O10 + partial OPT-B16), portable async copy (OPT-M08), double-buffered pipeline
> (OPT-B02), internal buffer pool (OPT-M09), Vulkan descriptor cache + stream batching (OPT-O11)
> and the lightweight CPU block barrier (OPT-B18) are all internal to the framework; `ctest` 25/25
> on CPU / CUDA / OpenCL / Vulkan ×2.
> 2026-12-29 current-host update: CUDA 12 graph-instantiate compatibility (`0a2db50`), CPU 1D fast
> indexing and adaptive barrier spin/oversubscription yield (`b2d1670`, `81f2dac`); `ctest` 25/25 on
> 5 devices (CPU / CUDA GTX 1050 Ti / OpenCL UHD 630 / Vulkan ×2), wall time 144.5 → 121.9 s;
> device inventory in `docs/DEVICES.md`. OPT-B16 remains `PARTIAL`, OPT-B18 stays `IMPLEMENTED`.
> 2026-12-29 CPU range-execution callback: `ACE_KERNEL` also emits a contiguous-range entry
> (`ace_cpu_dispatch_range`), removing per-element indirect calls on 1D grids; `bench_backends CPU`
> vec_add 2.10→6.77–7.10 GB/s, gemm_fp32 0.18→0.40–0.48 GFLOPS; `ctest` 25/25.
> 2026-12-29 OPT-O02 continuation: CUDA auto-fills `max_threads` from the launch block size so
> NVRTC emits `__launch_bounds__` like HIP; M1 `gemm_fp32` 1145.7→1204–1229 GFLOPS (+5–7%),
> `ctest` 25/25.
> 2026-12-29 OPT-T10 continuation: FP16/BF16 bit conversion moved to header-inline
> `ace_detail_*` helpers shared by exported API and `ace::fp16/bf16` operators; `ctest` 25/25,
> wall 149.0→117.5 s (`Qwen4_Kernel_Test` 48.5→29.2 s).
> 2026-12-29 OPT-M13 (new): Vulkan allocator prefers device-local memory with transparent
> staging; discrete GTX 1050 Ti `vec_add` 11.67→80.82 GB/s, `gemm_fp32` 77.8→870.7 GFLOPS
> (11.2×), `d2d` 0.05→41.0 GB/s; integrated UHD 630 unchanged; `ctest` 25/25.
> 2026-12-29 OPT-T10 continuation: CPU `k_fma` and all `k_*` half/bf16 conversions inlined;
> redundant `ace_cpu_*` exports removed; `fma_peak_est` 3.89→5.32 GFLOPS, `ctest` 25/25.
> 2026-12-29 OPT-M13 continuation: pooled staging command buffer (`cmd_busy` atomic) and
> `vk_copy_async` → `vk_mem_copy`; `ctest` 25/25, wall 137.3→125.4 s (`e621fd9`).
> 2026-12-29 OPT-C10 (new): CUDA opt-in JIT resource reporting (`ACE_JIT_REPORT=1`) via
> `cuFuncGetAttribute` (regs / local spills / static shared), cached in `cuda_kernel_t` for CI gates;
> off by default, no API change; `ctest` 25/25.
> 2026-12-29 OPT-A06: reproducible A/B harness (`tests/lib/ace_ab.h`) with restart-per-arm,
> median of N, and bit-exact output-equality gate; `AB_Harness_Test` runs two internal-switch
> pairs and caught a negative result for single-call AVX2 `dot4_i8`, resolved in §3.12.
> 2026-12-29 OPT-T10 continuation: `k_dot4_i8` / `k_vdot4_i8` header-inline via
> `ace_detail_dot4_i8`, slower single-call AVX2 dispatch removed; packed dot4 3.98× (bit-exact).
> 2026-12-29 OPT-T10 continuation: `ACE_CPU_ISA_FMA` + runtime FMA3 dispatch in `ace_detail_fma`
> (`k_fma`), avoids libm `fmaf` call; 10M dependent FMAs 31.429→20.617 ms (1.52×, bit-exact).

### 2.2 Distribution by layer

| Group | Theme | Total | Implemented | Partial | Not impl. | Deferred | Out of scope | Validation pending |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C | Compile-time specialization & codegen | 10 | 4 | 3 | 1 | 0 | 2 | 0 |
| O | Occupancy, launch floor & persistent grid | 11 | 6 | 3 | 1 | 0 | 0 | 1 |
| M | Memory hierarchy, layout & async pipeline | 13 | 11 | 2 | 0 | 0 | 0 | 0 |
| P | Inter-kernel overlap, graph & dependency | 6 | 3 | 1 | 2 | 0 | 0 | 0 |
| T | Tensor cores, ISA tiers & compute | 12 | 4 | 2 | 4 | 1 | 1 | 0 |
| Q | Quantization & numeric contract | 8 | 2 | 1 | 3 | 0 | 2 | 0 |
| S | Runtime scheduling, residency & multi-device | 10 | 5 | 2 | 1 | 0 | 2 | 0 |
| A | Calibration, profiling & A/B methodology | 8 | 3 | 0 | 3 | 0 | 2 | 0 |
| I | Industry & engine-layer algorithms | 16 | 0 | 0 | 0 | 0 | 16 | 0 |
| B | Backend infrastructure & runtime knobs | 18 | 10 | 4 | 3 | 1 | 0 | 0 |
| **Total** | | **113** | **48** | **18** | **18** | **2** | **25** | **1** |

### 2.3 Actionable backlog by priority (excluding `OUT OF SCOPE` / `DEFERRED`)

| Priority | Open items (`NOT IMPLEMENTED` + `PARTIAL` + `VALIDATION PENDING`) |
|---|---:|
| P0 | 16 |
| P1 | 18 |
| P2 | 5 |
| **Total open** | **39** |

---

## 3. Master Traceability Matrix

### Group C — Compile-time Specialization and Code Generation

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-C01 | Compile-time boolean/integer specialization (`if constexpr`, `template <bool>`) | Strata: 2058 `if constexpr` / 99 files, 184 `template <bool` / 59 files; `qsa_decode_attn.cu:attn_chunk_body<KV_MODE,LANE_CELL,QUERY_SWIZZLE,REDUCE12>` | `src/ace_compile_config.h`: internal `tile_size`, `unroll`, `fast_math` fields are in `ace_kernel_cache_key`; no arbitrary typed constants, not public | PARTIAL | P0 / G1 | `ace_kernel_specialize` or typed `const_expr[]` in config; distinct compiled artifacts per key verified by `test_specialization` |
| OPT-C02 | Explicit loop-unroll factors | Strata: 7562 `#pragma unroll` / 156 files | `include/ace.h:393-405` `ACE_LOOP_UNROLL` / `ACE_LOOP_UNROLL_N(n)`; internal `ace_compile_config_t.unroll` | IMPLEMENTED | - | Source-level unroll control available on all five backends; covered by `test_kernel.c` |
| OPT-C03 | Compile config included in JIT cache key | Strata relies on template instantiation partitions | `src/ace_backend_api.h:ace_kernel_cache_key` includes `dtype/dtype2/device-lib version/compile config`; `ace_kernel_set_config/get_config` in internal header | PARTIAL | P0 / G1 | Internally correct; promote stable fields to `include/ace.h` and add specialization cache-isolation test |
| OPT-C04 | JIT-time architecture guards (`__CUDA_ARCH__`, `__HIPCC__`, `ACE_ARCH_AT_LEAST`) | Strata: 949 `__HIPCC__` / 84 files, 506 `__CUDA_ARCH__` / 47 files | `ace_device_guards_prelude()` in `src/ace_backend_api.h` injects `ACE_DEVICE_ARCH_TIER`/`ACE_DEVICE_CAPS`/`ACE_WAVE_SIZE` + `ACE_ARCH_IS`/`ACE_ARCH_AT_LEAST`/`ACE_HAS_*` on all five backends; defaults in `include/ace.h` | IMPLEMENTED | P0 / G2 | `test_arch_guards` (8/8: tier/wave/caps probes vs host `ace_device_props` parity on CPU/CUDA/OpenCL/HIP/Vulkan) |
| OPT-C05 | 0-ULP exact tensor-core emulation with fixed reduction order | Strata: `q8_tc_exact.cuh`, `dense_wmma_exact_hip.cuh`, `moe_wmma_kq_exact_hip.cuh` | None; requires `ACE_MATH_EXACT` contract (Q05) and tile MMA (T02) | OUT OF SCOPE | - / G10 | Kernel-layer numerical technique; ACE must supply exact/fast mode + reduction-order contract, not the kernel |
| OPT-C06 | ISA-specific numeric bit-tricks (zero-I2F `0x4B400000`, IQ4 LUT + `bfn` ESIMD decode) | Strata: `strata_ampere_i8.cuh`, `strata_pascal_dp4a.cuh`, `b70_xmx_esimd.dp.cpp:iq4_lut` | `k_f16_to_f32`/`k_bf16_to_f32` RNE conversions exist; no target-ISA constant injection | OUT OF SCOPE | - / G2/G8 | Kernel-authoring detail; ACE supplies arch guards (C04) and capability flags (T04) |
| OPT-C07 | Conditional `__restrict__` for alias/load-hoisting control (`STRATA_PDL_RESTRICT`) | Strata: `include/strata/kernels/pdl.hpp` removes `__restrict__` on sm_70+ activations, keeps it on Pascal | Generated kernel signatures have no aliasing contract; only `ACE_ARG_BUFFER` size metadata | NOT IMPLEMENTED | P0 / G10 | Opt-in aliasing/restrict hint in config, included in cache key; parity test on exact mode |
| OPT-C08 | Auto `__launch_bounds__` derived from launch thread count (gfx906 VGPR spill avoidance) | Strata: `verify_kernels.cu:486` `GDN_COMMIT_HI` 64 VGPR/72 spills → 138 VGPR/0 spills, 116.8→119.5 tok/s | `src/hip/hip_kernel.c:180` auto-generates `__launch_bounds__(launch_threads)` when `max_threads <= 0`; CUDA uses `ace_compile_config_t.max_threads` | IMPLEMENTED | - / G3 | Documented and tested across wave32/wave64 devices; add `test_wave64` resource-usage check |
| OPT-C09 | Register cap / optimization-level knobs (`--maxrregcount`, HIP `-O3`) | Strata: `-O3` gfx906 build, explicit VGPR budget | `src/ace_compile_config.h`: `max_regs` (CUDA), `opt_level` (HIP `-O3`), both in cache key; internal header only | PARTIAL | P0 / G3 | Expose publicly and validate on HIP wave32/wave64; see O02 |
| OPT-C10 | Compiler codegen / ISA spill regression reporting | Strata: `tree_verify_kernels.cu` 0 stack spills, 0 odd-UR LDGSTS quality gate | `src/cuda/cuda_kernel.c`: opt-in `ACE_JIT_REPORT=1` queries `cuFuncGetAttribute` (`NUM_REGS`/`LOCAL_SIZE_BYTES`/`SHARED_SIZE_BYTES`) after NVRTC compile and caches regs/local spills in `cuda_kernel_t`; no equivalent counter on HIP/OpenCL/Vulkan | IMPLEMENTED | - / G3 | `ACE_JIT_REPORT=1 bench_backends CUDA` verified on sm_61 (`bb_gemm_tile` regs=64 local=0 shared=8192); `ctest` 25/25 |

### Group O — Occupancy, Launch Floor and Persistent Grid

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-O01 | Dynamic shared memory > 48 KB opt-in | Strata: `cudaFuncSetAttribute` 155 hits / 26 files | `ace_launch_config_t.shared_mem`; CUDA/HIP auto-call `cu/hipFuncSetAttribute` before launch; shared/L1 carveout not exposed | PARTIAL | P0 / G3 | Add opt-in carveout attribute in backend op table; `test_dynamic_smem` across CUDA/HIP |
| OPT-O02 | Occupancy + register budget planning (`min_blocks_per_cu`, `shared_carveout`) | Strata: `__launch_bounds__` 683 hits / 85 files; `compute_safe_persistent_grid` in `rdna3_wddm_guard.hpp` | Internal `max_threads`/`max_regs`; CUDA and HIP both auto-fill `max_threads` from the actual launch block when unset (`__launch_bounds__`); no `min_blocks_per_cu` or device-derived occupancy hint | PARTIAL | P0 / G3 | Extend config with append-only fields (default 0 = current behavior); occupancy parity test; M1 CUDA auto launch_bounds: gemm_fp32 1145.7→1204–1229 GFLOPS (+5–7%), `ctest` 25/25 (wall 123.6→149.0 s from per-block-size JIT variants in Qwen4 test) |
| OPT-O03 | Persistent grid / grid-stride workgroups with device-derived sizing | Strata: `Q8P_PERSIST_GRID=640` in `native_mmvq.cu:3896`; `megakernel_gdn.cu` | `ace_device_suggest_grid()` in `src/core/engine_device.c`: `compute_units × ceil(max_threads_per_cu/block)`, conservative fallback 1 on unknown metadata; declared in `include/ace.h` | IMPLEMENTED | P0 / G3 | `test_perf_primitives` `persistent_grid` (grid-stride coverage exactly-once, block=0 fallback parity) on all available backends |
| OPT-O04 | Bounded device-side grid barrier / TDR-safe spin budget | Strata: `rdna3_spin_budget_ticks` 150 ms WDDM / 1500 ms Linux, `wall_clock64()` sampled every 256 iterations, `mapped_stall` | `BARRIER()` is block-level only; `k_clock_ns()` exists (CPU `ace_cpu_clock_ns`, GPU clock64); no grid barrier or spin budget | NOT IMPLEMENTED | P0 / G4 | `k_grid_barrier()` + `k_spin_budget_ns()` with stall reporting; WDDM-safe budget test on HIP |
| OPT-O05 | Device wall-clock / timing primitive | Strata: `wall_clock64()` | `k_clock_ns()` in `include/ace.h` mapped on CPU/CUDA/HIP/OpenCL/Vulkan | IMPLEMENTED | - | Portable primitive with documented units; `test_kernel.c` |
| OPT-O06 | Launch-floor reduction via graph / batched async submission | Strata ACE A/B: 3.7 µs/call sync tax; agCompute `bench_backends`: CUDA 12.46 µs async vs CPU 0.10 µs | `tests/bench_launch_floor.c` exercises N×sync vs batch-32 async+single `ace_stream_sync` vs graph capture/replay on all 8 local devices; measured batch-mode floor: CUDA 1.61 / OpenCL 1.69 / HIP 2.27 µs/call (Ultra 7 265K + RTX A3000 + gfx906) | IMPLEMENTED | P0 | `bench_launch_floor` (commit `8a7da70`): CUDA/OpenCL meet the ≤2 µs/call batch-mode acceptance; small-graph (32 noop nodes) replay is slower than batched submit (instance/upload cost not amortized) — decode-window-scale (hundreds of nodes) graph validation remains future work |
| OPT-O07 | Kernel-argument value caching | Strata: `HIP_FORCE_DEV_KERNARG=1` | OpenCL scalar-arg value cache (pointer args excluded); no CUDA/HIP kernarg pooling knob | PARTIAL | P0 | Extend argument caching where safe; measure per-call host overhead before/after |
| OPT-O08 | Synchronous launch narrowed to default stream | Strata: sync launch tax analysis | CUDA/HIP sync path uses `cu/hipStreamSynchronize` on default stream only; `cuCtxSynchronize` removed | IMPLEMENTED | - | `bench_backends` launch_sync column; no cross-stream stalls |
| OPT-O09 | Codegen fragility guard against loop-shape rewrites | Strata: `native_mmvq.cu:3991` loop shape alone 10.1 µs/439 GB/s vs 45.8 µs/97 GB/s (4.5×) | No ISA/timing gate for JIT template refactors | VALIDATION PENDING | P1 / G3 | Add `bench_codegen_parity` with ISA/timing regression gate before merging JIT template changes |
| OPT-O10 | Internal launch-geometry auto-tuning in the invoke path (no caller device branching) | Vol I §5.2; CPU 8-core block barrier storm at `block=256` | `ace_device_auto_launch_1d()` in `src/core/engine_device.c` + `ace_kernel_needs_block()` cached per template: GPU keeps 256; software-SIMT block kernels converge to power-of-two `[4,64]` at ~half `compute_units`; explicit `ace_launch_config_t` always wins | IMPLEMENTED | P0 / G3 | `test_launch_geometry` + `bench_launch_geometry` A/B: CPU auto 4.6–5.1 vs fixed256 43–47 ms/launch (~9× with OPT-B18; 2.69× before B18), CUDA 0.048 vs 0.047, Vulkan 0.288 vs 0.321 (1.11×) |
| OPT-O11 | Backend-internal descriptor caching + stream batching to cut the launch floor | Windows Vulkan `bench_launch_floor`: ~201–204 µs/call async from per-launch command buffer submit + `vkUpdateDescriptorSets` | `vk_cached_kernel_t.last_buffers/desc_valid` + `vk_stream_flush`/`vk_stream_sync` in `src/vulkan/vulkan_kernel.c` & `vulkan_runtime_ext.c`: update descriptors only when `VkBuffer` bindings change, accumulate up to 32 dispatches per `vkQueueSubmit`; flush+wait before descriptor mutation or pipeline rebuild; caller API unchanged | IMPLEMENTED | P0 | `bench_launch_floor` Windows: Vulkan async 201.44→5.02 µs/call (GTX 960M, 40×), 204.00→13.23 µs/call (Intel HD 530, 15×); full `ctest` 25/25 |

### Group M — Memory Hierarchy, Layout and Async Pipeline

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-M01 | Unified buffer argument & `sizes` contract (`ACE_ARG_BUFFER` = 0, positive = scalar bytes) | Strata has per-kernel custom signatures | `include/ace.h`, `include/ace_runtime.h`: `const size_t*` unified across all launch/invoke/gateway entries | IMPLEMENTED | - | `test_api.c`, `test_kernel.c`, `test_runtime.c` |
| OPT-M02 | 128-bit vector load/store primitives | Strata: `uint4`/`float4` aligned streams | `k_vload4f/k_vstore4f/k_vload4u/k_vstore4u`, `k_vload4f_a`, `k_vdot4_i8` across five backends | IMPLEMENTED | - | `bench_vec_gemv.c`, `test_portability.c` |
| OPT-M03 | Read-only / non-coherent load path | Strata: `__ldg` 735 hits / 57 files | `k_ldg` maps to `__ldg` on CUDA/HIP, direct load elsewhere | IMPLEMENTED | - | `docs/BACKEND_STATUS.md` primitive matrix |
| OPT-M04 | Non-temporal streaming weight loads (`__ldcs`, `__builtin_nontemporal_load`) | Strata: `native_mmvq.cu` plane repack gives 10.1 µs / 439 GB/s | `k_nt_load`/`k_prefetch` in `src/ace_gpu_primitives.h` (CUDA `__ldcs` + PTX `prefetch.global.L2`; documented no-op/plain-load degradation elsewhere); CPU `ace::cpu` twins in `include/ace.h` | IMPLEMENTED | P1 / G2/G5 | `test_perf_primitives` `nt_load_probe` (value parity vs `k_ldg`, prefetch smoke) on all available backends |
| OPT-M05 | XOR swizzle / bank-conflict padding helpers | Strata: `qsa_decode_attn.cu:2265` 2-way→1-way LDS.128; `dense_fp4_tc.cu` `W_STRIDE=48` | `k_swizzle_xor`/`k_lds_pad` shared prelude (`src/ace_backend_api.h`) + `ace::cpu` twins; GLSL-compatible pure-int bit ops | IMPLEMENTED | P0 / G7 | `test_perf_primitives` `layout_parity` (XOR-fold bijection on [0,32), padding linear arithmetic) on all available backends |
| OPT-M06 | Layout descriptors (stride, alignment, swizzle, plane layout, block scale) | Strata: Q8P `qs`+`d` planes, FP4/FP8 block scales | `ace_quant_layout_t` (4 uint32 fields) covers logical↔byte counting only | PARTIAL | P0 / G7 | Extend to `ace_layout_t` metadata usable at host + compile-time specialization key |
| OPT-M07 | Lossless plane repack for quantized weights (Q8_PACKED) | Strata: `native_mmvq.cu:3863` bitwise identical repack; ACE A/B Q8_0 GEMV 1.1–1.6× gap after small-M LDS | `include/ace_qwen4_kernels.h` contains Q8_PACKED GEMV kernels; `tests/bench_gemv_quant.c` | PARTIAL | P0 / G7 | Kernel examples exist; promote layout/repack into reusable mechanism and verify bitwise parity |
| OPT-M08 | Async global→shared copy + commit/wait, double buffering | Strata: `cp.async` 325 hits / 32 files; `dense_q6k_cpasync.cuh` `cp.async.cg` + commit/wait 0 | `ACE_ASYNC_COPY_BEGIN/COPY/COMMIT/WAIT` in `include/ace.h` (array base + element offsets, no C pointer arithmetic): CUDA/HIP `src/ace_gpu_primitives.h` `cp.async.cg/ca` on sm_80+ with documented scalar fallback, OpenCL `async_work_group_copy`, Vulkan/CPU work-group distributed scalar copy + barrier; `test_async_copy` 12 cases (FLOAT32/16/BF16 × sizes × unaligned offsets) | IMPLEMENTED | P0 / G5 | `test_async_copy` PASS on CPU/CUDA/OpenCL/Vulkan ×2 (5 devices); CUDA sm_80+ `cp.async` path and HIP code-level aligned but not locally executed (local CUDA is sm_50, no ROCm); multi-stage double-buffer pipeline kernel (`test_pipeline`) remains future work under B02 |
| OPT-M09 | Internal device buffer reuse pool (no public API) | Strata: `gemm_mxfp8.cuh` single-slab VRAM bump allocator, 0 `cudaMalloc` during prefill | `src/core/engine_memory.c` `ace_buf_pool_take/put`: best-fit reuse of regular `ace_buffer_alloc/free` native buffers (128 entries, ≤16 MB each, ≤64 MB/device, `ACE_BUFFER_POOL=0` A/B switch); Managed/Async/Wrap semantics unchanged; flushed on device release / `ace_cleanup` | IMPLEMENTED | P1 / G12 | `test_buffer_pool` + `bench_buffer_pool`: repeated alloc/free CUDA/Vulkan ~500–600 µs → ~0.1–0.2 µs; OpenCL ~2.2 → ~0.12 µs; CPU ~1.05/31.5 → ~0.11 µs; 5 devices PASS |
| OPT-M10 | Reusable pinned host staging buffer | Strata: `AMD_HIP_PERFORMANCE.md` reusable pinned staging for HIP expert uploads | Reusable host staging buffer in engine; CPU→CUDA 16 MB copy 1.69→4.17 GB/s | IMPLEMENTED | - | `docs/PERFORMANCE.md` H2D baseline |
| OPT-M11 | Managed allocation and prefetch hints | Strata: pinned + cgroup-aware host RAM mirror | `ace_buffer_alloc_managed`, `ace_buffer_prefetch` | IMPLEMENTED | - | `test_memory.c`, `test_multidevice.c` |
| OPT-M12 | Native memory handle export / import + ownership release | Strata: cross-process helper buffers | `ace_buffer_export_mem_handle`, `ace_buffer_release_mem_handle`, `ace_buffer_import_mem_handle`, `ace_buffer_release_mapped_ptr` | IMPLEMENTED | - | `test_api.c` ownership assertions; CUDA/HIP/OpenCL/Vulkan mapping |
| OPT-M13 | Device-local allocation with transparent staging (discrete GPU VRAM vs host-visible memory) | Strata/industry: discrete GPUs must keep buffers in VRAM; host-visible mapped memory caps bandwidth at PCIe speed | `src/vulkan/vulkan_memory.c`: allocator prefers `DEVICE_LOCAL` (`HOST_VISIBLE|COHERENT`, ideally `HOST_CACHED` on integrated; otherwise unmapped device-local on discrete), host transfers via reusable per-device staging buffer + `vkCmdCopyBuffer` (`vkCmdFillBuffer` for aligned memsets), cached-staging readback for write-combined mappings, direct `vkCmdCopyBuffer` D2D; reusable pooled one-shot command buffer with atomic busy flag; `vk_copy_async` delegates to `vk_mem_copy`; backend-internal, no API change | IMPLEMENTED | P0 / G3 | M1 `bench_backends VULKAN` GTX 1050 Ti: `vec_add` 11.67→80.82 GB/s (6.9×), `gemm_fp32` 77.8→870.7 GFLOPS (11.2×), `d2d` 0.05→41.0 GB/s, `d2h` 0.04→3.75 GB/s; Intel UHD 630 no regression (17.20 GB/s / 51.25 GFLOPS); `ctest` 25/25, wall 125.4 s |

### Group P — Inter-Kernel Overlap, Graph Capture and Dependency

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-P01 | Programmatic Dependent Launch (PDL) `wait` / `trigger` + launch attribute | Strata: `pdl_`/`griddepcontrol` 318 hits / 24 files; `pdl.hpp` wait-before-trigger, kernel→kernel graph-edge legality | None | NOT IMPLEMENTED | P0 / G6 | `ACE_PDL_WAIT()`/`ACE_PDL_TRIGGER()` + `ACE_LAUNCH_PDL` with documented aliasing constraints and graph-edge validation; no-op fallback elsewhere |
| OPT-P02 | Graph capture / instantiation / launch on CUDA & HIP | Strata: `cudaGraph` 359 hits / 22 files | `ace_graph_begin_capture/end_capture/instantiate/launch/upload/destroy` on CUDA/HIP | IMPLEMENTED | - / P0 | `test_runtime.c`, `test_gateway.c`; benchmark decode-window capture (see O06) |
| OPT-P03 | Per-kernel graph-capture compatibility metadata | Strata: PDL only between kernel nodes, never after memcpy/memset/host func/event | No kernel metadata for capture legality | NOT IMPLEMENTED | P1 / G6 | Kernel capability flags validated at graph edge construction; `test_graph_legality` |
| OPT-P04 | Device-side stream wait value (`ace_stream_wait_value32`) | Strata: atomic sequence counters / device doorbell | CUDA and HIP only; CPU/OpenCL/Vulkan return `ACE_ERROR_NOT_SUPPORTED` | PARTIAL | P2 / G6 | Portable doorbell/dependency token abstraction across CUDA semaphore, HSA signal, Vulkan timeline semaphore, OpenCL marker, CPU atomic |
| OPT-P05 | Stream-host callback (`ace_stream_launch_host_func`) | Strata: async helper protocol | Implemented on all five backends; `src/vulkan/vulkan_runtime_ext.c:vk_stream_launch_host_func` flushes+waits prior stream work then invokes the callback on the host thread (stricter host-ordered semantics than CUDA/OpenCL async callbacks, no extra thread, caller API unchanged) | IMPLEMENTED | P1 | `test_runtime.c:stream_host_func` PASS on CPU/CUDA/OpenCL/Vulkan ×2 (5 devices): callback fires after preceding async kernel and buffer contents are correct |
| OPT-P06 | Stream priorities and event-based cross-stream sync | Strata: hot/cold/PLE stream roles | `ace_stream_create_with_priority`, `ace_event_*`, `ace_stream_wait_event` | IMPLEMENTED | - | `test_runtime.c`, `test_multidevice.c` |

### Group T — Tensor Cores, ISA Tiers and Compute

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-T01 | Fixed FP16 16×32×16 MMA tile primitive | Strata: `wmma`/`WMMA` 1250+467 hits / 47 files; `mma.sync` 114 hits / 33 files | `k_mma_f16_16x32x16` (CUDA sm_80+ `mma.sync.m16n8k16`, portable fallback) | IMPLEMENTED | - / G8 | `test_portability.c`, `bench_gemm.c` |
| OPT-T02 | Parameterized tile-level MMA `(M,N,K,A,B,C,Scale)` | Strata: `q8_tc_exact.cuh`, `dense_fp4_tc.cu`, `dense_wmma_exact_hip.cuh` | Single fixed FP16 tile only | NOT IMPLEMENTED | P1 / G8 | `k_mma_tile<M,N,K,A,B,C,Scale>()` or `ace_mma_query(dev,spec)` + documented fallback/rounding; tensor-core parity tests |
| OPT-T03 | Packed INT8 dot product (`__dp4a` / `sdot4` / scalar) | Strata: `dp4a` 861 hits / 39 files, `sdot4` 31 hits | `k_dot4_i8` mapped across five backends | IMPLEMENTED | - | `docs/BACKEND_STATUS.md`, `bench_gemm.c` |
| OPT-T04 | Matrix-instruction capability discovery (`ACE_HAS_MMA_*`, DP4A/FP8/FP4/WMMA/XMX/VNNI) | Strata: runtime `caps()` + compile guards | `ACE_DEVICE_CAP_{MMA_F16,DP4A,FP8,XMX,VNNI,NATIVE_F16}` bitmask in `include/ace.h` + `ace_device_props_t.capabilities`; JIT injects `ACE_DEVICE_CAPS`/`ACE_HAS_*` from the same source (`ace_device_guards_prelude`); CPU reports VNNI via `ace_cpu_isa_caps()` | IMPLEMENTED | P1 / G8 | `test_arch_guards` probes 6–7 (`ACE_DEVICE_CAPS & ACE_DEVICE_CAP_ALL`, `ACE_HAS_NATIVE_F16`) vs host `props.capabilities` parity on CPU/CUDA/OpenCL/HIP/Vulkan |
| OPT-T05 | AMD CDNA MFMA / RDNA Wave32 WMMA exact paths | Strata: `dense_wmma_exact_hip.cuh`, `moe_wmma_kq_exact_hip.cuh` | None (HIP uses scalar `k_dot4_i8` / fixed FP16 tile) | NOT IMPLEMENTED | P1 / G8 | Requires T02 + T04; HIP-only validation (no ROCm toolchain on this machine → stays `NOT IMPLEMENTED` until validated) |
| OPT-T06 | Vulkan `VK_KHR_cooperative_matrix` / `VK_NV_cooperative_matrix` | Strata/industry: RDNA3 ~+5% TGS with `-fa 1`, Xe2 enabled | None; Vulkan has subgroup built-ins only | NOT IMPLEMENTED | P2 / G8 | Capability-gated optional path with portable fallback; Vulkan SDK unavailable locally |
| OPT-T07 | Intel XMX / pure-ESIMD `dpas<8,8,int32_t>` + CuTe TLA 2D copies | Strata: `b70_xmx_esimd.dp.cpp`, `qsa_prompt_attn_tla.dp.cpp`; 273 `xmx` hits | No SYCL backend in agCompute; SYCL-specific intrinsics cannot be exposed portably | OUT OF SCOPE | - / G8 | Out of scope for a portable API; equivalent capability reached via T04/T06/VNNI on supported backends |
| OPT-T08 | Apple `simdgroup_matrix` / Metal 4 Tensor API / Neural Accelerators | Strata: `mma.metal`, `MAC.md` (M5 TTFT 4.06×, TGS 1.19–1.27×) | `ACE_DEVICE_METAL` reserved, `ace_device_count` = 0; backend not implemented | DEFERRED | P2 / G8 | Implement Metal backend first (B14), then map MMA capability via T02/T04 |
| OPT-T09 | CPU ISA-tiered dispatch (base / AVX2 / AVX-512 VNNI / AMX / NEON) with override | Strata: `quant/isa.cpp`, `sk_tiers.hpp`, `STRATA_FORCE_ISA` | `src/core/engine_cpu_isa.c`: `ace_cpu_isa_caps()` (SSE2/AVX/AVX2/AVX512F/VNNI/NEON, `__builtin_cpu_supports` + MSVC CPUID/XGETBV), `ACE_FORCE_CPU_ISA` downgrade-only override, runtime function table (`ace_cpu_isa_fns`); CPU backend VNNI reporting uses the single source of truth. Single-call AVX2 `dot4_i8` removed after A/B measured 1.39× regression (kernel hot path now header-inline) | IMPLEMENTED | - / G9 | `test_cpu_isa` (caps-bit sanity + dot4 parity vs portable reference, 100k random + edge samples) registered twice in ctest: default and `ACE_FORCE_CPU_ISA=base`; `AB_Harness_Test` ISA arm pair validates bit-exact equivalence under override |
| OPT-T10 | CPU native FP16/BF16 compute and SIMD loop vectorization | Strata/industry: `_Float16`/`__bf16`, `#pragma omp simd`, high-ARI prefill on AMX | Host-side RNE conversions are header-inline `ace_detail_*` helpers shared by the exported API and all CPU `k_*` conversion helpers; CPU `k_fma` uses header-inline runtime FMA3 dispatch (`ACE_CPU_ISA_FMA`) with `std::fma` fallback; unused `ace_cpu_f16_to_f32` / `ace_cpu_f32_to_f16` / `ace_cpu_bf16_to_f32` / `ace_cpu_f32_to_bf16` / `ace_cpu_fma` exports removed (host `ace_float*_to_*` API kept); `k_dot4_i8` / `k_vdot4_i8` also header-inline via `ace_detail_dot4_i8` (single bit-exact definition shared with `dot4_i8_portable`, 3.98× on 2M packed calls); arithmetic still converts to FP32; no explicit SIMD loop vectorization | PARTIAL | P1 / G9 | Native half/bf16 arithmetic path or documented scalar fallback; SIMD parity test; M1 `ctest` 25/25, wall 149.0→117.5 s, `Qwen4_Kernel_Test` 48.5→29.2 s, `fma_peak_est` 3.89→5.32 GFLOPS, `vec_add` 7.50→8.13 GB/s; dot4 inline A/B in `PERFORMANCE.md` §3.12 |
| OPT-T11 | Explicit subgroup/wave width control (`VK_EXT_subgroup_size_control`, `cl_khr_subgroups`) | Strata/industry: wave32/wave64 split is correctness-critical | OpenCL `ACE_OCL_SUBGROUPS=1` opt-in (default `warp_size=1` fallback); Vulkan exposes `k_wave_size` but no size-control request | PARTIAL | P2 / G8 | Capability-gated subgroup-size selection; `test_wave64` parity on CPU/CUDA/HIP/OpenCL/Vulkan |
| OPT-T12 | Block-scaled arithmetic descriptors (NVFP4/MXFP8: UE8M0, E4M3, E2M1, per-16/32 scale) | Strata: `dense_fp4_tc.cu`, `gemm_mxfp8.cuh`, `nvfp4_decode_sm120.cu` | None; `ace_quant_layout_t` has no scale dtype/granularity fields | NOT IMPLEMENTED | P1 / G7/G8 | Host scale-layout descriptor + compile-time constants + documented fallback |

### Group Q — Quantization and Numeric Contract

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-Q01 | Non-colliding type placeholders `ACE_T`/`ACE_T2` + `ACE_KERNEL_MIXED` + `dtype2` cache key | Researched API usability issue (`T`/`T2` collided with kernel source) | `include/ace.h`, `src/ace_backend_api.h`; all five backends inject `ACE_T2`; no legacy compatibility aliases | IMPLEMENTED | - | `test_mixed_dtype.c` (5 pairs × 2 kernels), `test_dtype.c` |
| OPT-Q02 | Host-side quantization layout helper (logical↔byte counting) | Strata GGUF block layouts | `ace_quant_layout_t`, `ace_quant_layout_valid`, `ace_quant_block_count`, `ace_quant_byte_size` | IMPLEMENTED | - | `test_api.c` |
| OPT-Q03 | Q8_0 / Q4_K / Q5_K / Q6_K quantized GEMV kernels | Strata: Q4_K/Q5_K experts 62.4 µs vs int8 70.4 µs on MI50; `ACE_INTEGRATION.md` | `tests/bench_gemv_quant.c` and `include/ace_qwen4_kernels.h` as ordinary `ACE_KERNEL` sources (not framework built-ins) | PARTIAL | P0 / G7 | Test kernels demonstrate expressiveness; needs layout descriptors (M06) + activation ABI (Q04) to be generally reusable |
| OPT-Q04 | Activation ABI choice (F32 vs int8/Q8_1 block-scaled) | Strata ACE A/B: F32 activation ABI costs 4× activation bytes; `native_quantize_q8_1` 10.7 µs | Fixed F32/FP16/BF16 scalar arguments in `ace_launch_config_t`; no activation ABI option | NOT IMPLEMENTED | P0 / G10 | `ace_launch_config_t` activation-ABI hint / scale descriptor in cache key; end-to-end byte-count and parity test |
| OPT-Q05 | Explicit exactness contract (`EXACT` vs `FAST`, tolerance, reduction order) | Strata: 0-ULP TC paths vs `rel_rms ~1.2e-7` fast paths, `MIN_T=4` quality gate | `ace_compile_config_t.fast_math` (internal) is the only math knob; no numeric contract or tolerance | NOT IMPLEMENTED | P0 / G10 | `math_mode` + `reduction_order` in config and cache key; `test_layout_parity` bitwise check in exact mode |
| OPT-Q06 | Scale / block / nibble-order descriptors | Strata: Q8_0, Q4_K, Q5_K, IQ4, NVFP4 decode paths | No scale metadata beyond `ace_quant_layout_t` byte counts | NOT IMPLEMENTED | P1 / G7/G10 | Unified descriptor shared with M06/T12; serialization parity test |
| OPT-Q07 | Quality gate (4995-position top-1 / KL / perplexity vs Q8_0) | Strata `docs/QUANTS.md`, `bench/*_ab.py` | None in agCompute | OUT OF SCOPE | - | Model/evaluation-layer methodology; ACE supplies A/B harness (A05) and exactness contract (Q05) |
| OPT-Q08 | Specific quantized format catalog (GGUF K-quants, IQ, AWQ, GPTQ, NVFP4 decode kernels) | Strata `docs/QUANTS.md`; industry survey Vol I §3.2 | Framework deliberately has no built-in quantized kernels (v1.2.2 removal); users author via `ACE_KERNEL` | OUT OF SCOPE | - / G7/G8/G10 | Kernel-layer content; ACE supplies M06/Q02/Q04/Q05/T02/T12 so users can express them portably |

### Group S — Runtime Scheduling, Residency and Multi-Device

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-S01 | Multi-backend devices in one process + P2P | Strata backends are mutually exclusive per build | CPU/CUDA/HIP/OpenCL/Vulkan coexist in one process; `ace_device_can_access_peer`, `ace_device_enable_peer` | IMPLEMENTED | - | `test_multidevice.c` |
| OPT-S02 | Streams, events, graphs, async buffer ops, native kernel gateway | Strata uses CUDA/HIP streams + POSIX helper process | Full `ace_runtime.h` surface including `ace_gateway_launch/launch_on_stream` | IMPLEMENTED | - | `test_runtime.c`, `test_gateway.c`, `test_native_interop.c` |
| OPT-S03 | Device capability props (`arch`, `compute_units`, `warp_size`, `max_shared*`, L2, bus width, PCI, integrated) | Strata `caps()`, per-device policy | `include/ace.h:ace_device_props_t` + `-DACE_DEVICE_*` compile macros | IMPLEMENTED | - / G2/G3 | `test_api.c`, `docs/BACKEND_STATUS.md` |
| OPT-S04 | Well-defined device-enumeration errors (`ACE_DEVICE_COUNT`/out-of-range) | Usability audit | `ace_device_count/get` return `ACE_ERROR_INVALID` on sentinel/out-of-range/negative `idx`; `ACE_DEVICE_METAL` reserved | IMPLEMENTED | - | `test_api.c` (sentinel, out-of-range and negative-index assertions); `src/core/engine_device.c:ace_device_get` |
| OPT-S05 | Device-role / placement policy (`hot`/`cold`/`PLE`, PD separation, EPLB) | Strata `DEVICE_POLICY.md`: `cuda-hip` 102.79 tok/s vs `cuda-cpu` 52.28; vLLM/SGLang PD | No policy API (S01+S03 provide the substrate) | OUT OF SCOPE | - | Serving-engine scheduling policy; ACE provides multi-device primitives + S03 capability queries |
| OPT-S06 | Residency priority / eviction hints across VRAM/host/SSD | Strata: `MTLResidencySet` ~3/4 RAM, `mlock` SSD arena, KV host lazy/shrink | `ace_buffer_prefetch` exists; no residency priority or eviction hint | NOT IMPLEMENTED | P1 / G12 | `ace_buffer_set_residency(buf, priority)` with documented no-op fallback |
| OPT-S07 | Budget/cgroup-aware pinned staging arena | Strata `AMD_HIP_PERFORMANCE.md`: cgroup-v2-aware RAM mirror + reused pinned staging | Reusable staging buffer exists (M10); no cgroup/budget policy | PARTIAL | P1 / G12 | Budgeted pinned arena API; cgroup-v2 test on Linux |
| OPT-S08 | Cross-process helper protocol (POSIX shm, `submit_experts`/`wait_experts`, `SPLIT_SERVE`) | Strata `DEVICE_POLICY.md`, `SPLIT_SERVE.md` (not built, not measured) | None; agCompute's unified multi-backend process model structurally supersedes cross-vendor helpers | OUT OF SCOPE | - | Engine/process orchestration; ACE supplies P04/S01/M12 for engines that need helpers |
| OPT-S09 | Portable device doorbell / async transfer-compute dependency token | Strata: device atomic sequence counters | `ace_stream_wait_value32` on CUDA/HIP only (P04) | PARTIAL | P2 / G6 | Cross-backend token abstraction with documented fallback |
| OPT-S10 | Native stream / buffer wrap and handle interop | Strata helper integration | `ace_stream_wrap_native`, `ace_buffer_wrap_native`, `ace_buffer_native_ptr`, `ace_device_native_handle` | IMPLEMENTED | - | `test_native_interop.c` |

### Group A — Calibration, Profiling and A/B Methodology

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-A01 | Zero-sync host profiling callback (`host_us`) | Strata phase timing methodology | `ace_kernel_profile_set` covering invoke/launch/invoke_async/launch_async/gateway; no implicit sync | IMPLEMENTED | - | `test_profile.c` (5 callback records including `ace_kernel_invoke_async`) |
| OPT-A02 | Native kernel gateway + launch statistics | Strata native cuBLAS/rocBLAS fallback | `ace_gateway_register_kernel`, `ace_gateway_launch[_on_stream]`, `ace_gateway_stats`, `ace_native_module_load*` | IMPLEMENTED | - | `test_gateway.c`, `test_native_interop.c` |
| OPT-A03 | Version-guarded BLAS solution table `(arch, lib_version, shape/stride/workspace)` | Strata `tuning/rocblas/`: default rocBLAS up to 6× slower than best solution; `getAlgoName()` V2 IDs | Gateway has no shape/version keyed solution registry | NOT IMPLEMENTED | P1 / G11 | `ace_gateway_register_solution()` + guarded fallback on arch/lib mismatch |
| OPT-A04 | Calibration tool (`tune_rocblas` analogue) | Strata `tune_rocblas` built for gfx906 | None | NOT IMPLEMENTED | P1 / G11 | Shape-sweep calibration utility producing version-guarded solution tables |
| OPT-A05 | Opt-in phase-level GPU timing via stream events | Strata `KERNEL_TIMING_BREAKDOWN.md`: 26 prefill phases + decode window breakdown | Host-only `ace_kernel_profile_set`; `ace_event_*` can be composed by users, no phase API | NOT IMPLEMENTED | P1 / G12 | `ace_phase_profile_set()` with opt-in stream events, never implicit in launch path |
| OPT-A06 | Reproducible A/B harness (restart-per-arm, median of N, output-equality gate) | Strata `bench/prefill_ab.py`, `decode_ab.py`, `run_ab.sh`; 70 tuning configs; positive & negative results logged | `tests/lib/ace_ab.h` + `tests/test_ab_harness.c`: fresh child process per arm, median of N trials, FNV-1a 64-bit output-equality gate; `AB_Harness_Test` runs `ACE_BUFFER_POOL` and `ACE_FORCE_CPU_ISA` A/B pairs | IMPLEMENTED | - | `AB_Harness_Test` PASS (gate accepts bit-identical arms, rejects intentional mismatch); negative single-call AVX2 `dot4_i8` result logged in `PERFORMANCE.md` §3.11 |
| OPT-A07 | Architecture default switch tables (`arch_defaults.cpp` 623 lines, 20 gfx906 switches) | Strata per-arch defaults with user-env override | No default switch table in ACE; compile config is internal and zero-defaulted | OUT OF SCOPE | - / G1/G2 | Engine-layer policy; ACE's replacement mechanism is C01/G1 + C04/G2 specialization |
| OPT-A08 | Phase attribution & negative-result reporting practice | Strata negative results: online softmax −7.6%, `I8_BLK_UNROLL=2` slower, `GDN_PP=2` slower | Vol I §6.4 records them; no automated reporting in ACE | OUT OF SCOPE | - | Methodology inherited via A05/A06, not a runtime API |

### Group I — Industry and Engine-Layer Algorithms (Disposition Register)

Every widely cited LLM optimization from Volume I §3–§4 is registered here so that its relationship to
agCompute is explicit. `OUT OF SCOPE` does **not** mean unsupported forever: the `Enabling mechanism`
column names the exact ACE mechanism the engine needs, and the associated gap IDs (if any) are tracked
in groups C–A.

| ID | Technique | Evidence / Source | AgCompute Counterpart (enabling mechanism) | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-I01 | FlashAttention family (IO-aware tiling, online softmax, backward recompute) | FA1 2–4×; FA3 ~740 TFLOPS FP16 / 1.2 PFLOPS FP8 H100; FA4 ~1600 TFLOPS/s B200 | `ACE_SHARED`, `k_exp`/`k_rsqrt`, C01, M05, M08, Q05 (no built-in attention kernel) | OUT OF SCOPE | - | Kernel/engine-layer algorithm; tracked by its enabling gaps |
| OPT-I02 | FlashDecoding / split-KV decode attention | Decode is KV-bandwidth-bound | M05, M08, S02, A01 | OUT OF SCOPE | - | Kernel-layer algorithm |
| OPT-I03 | PagedAttention / block table (vLLM: 30%→80–95% memory util, 5–10× QPS) | Vol I §3.2 | `ace_buffer_*` + `ACE_ARG_BUFFER` + host index metadata (M06) | OUT OF SCOPE | - | Engine-layer KV memory manager |
| OPT-I04 | RadixAttention / prefix caching (SGLang up to 5× multi-turn) | Vol I §3.2 | M06, S02, S06 | OUT OF SCOPE | - | Engine-layer scheduler |
| OPT-I05 | GQA/MQA, MLA, linear attention / SSM (KV 4–13% of MHA) | Vol I §3.2, §4.2 | No model-layer primitives in ACE; C01/M06/Q05 for user kernels | OUT OF SCOPE | - | Model architecture |
| OPT-I06 | KV cache quantization and tiered KV (FP8/NVFP4 KV, HiCache, Dynamo) | NVFP4 KV ~50% less than FP8, <1% accuracy loss | Q02, Q04, Q06, S06 | OUT OF SCOPE | - | Engine-layer KV store; enabling gaps tracked in Q/S |
| OPT-I07 | Prefill/Decode disaggregation (PD separation) | Vol I §3.2, §4.6 | S01, S02, S05 (out of scope), P04 | OUT OF SCOPE | - | Cluster/serving-layer placement |
| OPT-I08 | Continuous batching / chunked prefill / prefix sharing | Vol I §3.2 | S02, A01, C01 | OUT OF SCOPE | - | Serving scheduler |
| OPT-I09 | Speculative decoding (EAGLE-2/3 1.5–6.5×, P-EAGLE, MTP, Medusa, DFlash2) | Vol I §3.2; Strata decode 19.9 ms window = 84.9% verify | S02, O06, P02, A01 | OUT OF SCOPE | - | Engine-layer algorithm; ACE accelerates the verify kernels via C/O/M |
| OPT-I10 | FP8 / NVFP4 / MXFP4 training and inference formats | Vol I §3.1–3.2; DeepSeek-V3 FP8 MoE; NVFP4 ≤1% drop vs FP8 | Q02, T04, T12, Q05 (no built-in dequant kernels) | OUT OF SCOPE | - | Format content is kernel-layer; descriptors/MMA tracked in T/Q |
| OPT-I11 | W8A8 / SmoothQuant / AWQ / GPTQ | Vol I §3.2 (SmoothQuant 1.40× in TRT-LLM) | Q04, Q06, T03 | OUT OF SCOPE | - | Quantization algorithm / kernel layer |
| OPT-I12 | CUDA Graph capture of decode windows (`FULL_AND_PIECEWISE`) | Vol I §3.2; Strata `cudaGraph` 359 hits | `ace_graph_*` (OPT-P02 IMPLEMENTED); batched-submit benchmark is O06 | OUT OF SCOPE | - | Engine integration; mechanism DONE, adoption tracked in O06 |
| OPT-I13 | 3D parallelism, ZeRO-1/2/3, DualPipe, DeepEP, Wide-EP, EPLB | Vol I §3.1–3.2; ZeRO-3 near-linear to 2T params | S01, S02, P04 (no distributed collectives in ACE) | OUT OF SCOPE | - | Multi-node training/serving layer |
| OPT-I14 | Activation checkpointing, mixed-precision training, BF16 optimizer states | Vol I §3.1 | `ACE_KERNEL_MIXED` (Q01), `ace_float*_to_*` host conversions | OUT OF SCOPE | - | Training framework layer |
| OPT-I15 | Tile-level authoring DSLs (CUTLASS 3.x/CuTe DSL, Triton, cuTile, TileLang) | Vol I §3.2: industry shift from thread-level to tile-level | ACE uses stringified C-style source + `ACE_KERNEL`; C01/G7/T02 bring tile concepts | OUT OF SCOPE | - | Authoring language choice; ACE stays a mechanism provider |
| OPT-I16 | Serving frameworks (vLLM, SGLang, TensorRT-LLM, llama.cpp/ggml, MLX, KTransformers) | Vol I §3.2 | Public C/C++ API consumable by such engines | OUT OF SCOPE | - | Downstream consumers, not ACE features |

### Group B — Backend Infrastructure and Runtime Knobs

| ID | Technique | Evidence / Source | AgCompute Counterpart | Status | Priority / Gap | Acceptance & Verification |
|---|---|---|---|---|---|---|
| OPT-B01 | CUDA Hopper/Blackwell async pipeline (TMA, WGMMA, UMMA, TMEM, `setmaxnreg`) | Vol I §4.1; Strata `dflash2.cu`, `dense_fp4_tc.cu` | NVRTC compiled source can use inline PTX, but no portable primitives; no sm_90+ machine locally | NOT IMPLEMENTED | P1 / G5/G8 | Provide M08/T02 mechanisms; validate when sm_90+/sm_100 hardware is available |
| OPT-B02 | CUDA `cp.async` multi-stage SMEM pipeline + XOR swizzle | Strata `dense_q6k_cpasync.cuh` (325 `cp.async` hits) | M05 (`k_swizzle_xor`/`k_lds_pad`) + M08 (`ACE_ASYNC_COPY*`) enable a portable double-buffered 4-tile SMEM pipeline (`tests/test_pipeline.c`); sm_80+ `cp.async` instruction-level overlap still unmeasured on this sm_50 machine | IMPLEMENTED | P0 / G5/G7 | `test_pipeline` PASS on 5 local devices (FLOAT32/16/BF16 × sizes × unaligned offsets); sm_80+ hardware cp.async overlap measurement remains future work |
| OPT-B03 | CUDA `HIP_FORCE_DEV_KERNARG`-equivalent kernel-arg optimization | Vol I §5.3, §5.4 | No kernarg pooling option (O07); CUDA sync uses `cuStreamSynchronize` (O08) | PARTIAL | P0 | O07 acceptance |
| OPT-B04 | HIP wave64-aware codegen (`k_wave_size`, `k_lane_id`, shuffle trees) | Strata wave64 swizzle/reduce12; gfx906 correctness rule | `src/hip/hip_type_utils.c`: `k_wave_size()`=`warpSize`; `k_reduce_*` handles `_acegws >= 64` with an explicit 32-lane shuffle step; `k_lane_id()` returns `[0,32)` within the 32-lane subgroup, matching `__shfl_*` default width and the documented contract in `docs/API.md` | IMPLEMENTED | - / G2 | Intentional 32-lane subgroup contract (not a bug); cross-backend `test_portability.c`; HIP wave64 hardware validation pending locally |
| OPT-B05 | HIP `hipFuncSetAttribute` dynamic shared memory opt-in | Strata 155 `cudaFuncSetAttribute` hits | Automatically invoked on CUDA/HIP for `shared_mem > 48 KB` | IMPLEMENTED | - / G3 | O01 acceptance for carveout extension |
| OPT-B06 | Version-guarded rocBLAS/hipBLASLt solution tables | Strata `tuning/rocblas/`, `hipblaslt_tuning.hpp` | None (A03/A04) | NOT IMPLEMENTED | P1 / G11 | A03/A04 acceptance; requires ROCm toolchain |
| OPT-B07 | HIP Graph + `HIP_FORCE_DEV_KERNARG` launch floor | Vol I §5.4 | `ace_graph_*` on HIP (P02); no kernarg knob (B03) | PARTIAL | P0 | O06 acceptance on MI50/gfx906 when ROCm available |
| OPT-B08 | Vulkan multi-function source splitting (`ACE_DEVICE_LIB` parity) | ROADMAP "Vulkan pending" note | **Implemented in code**: `src/vulkan/vulkan_type_utils.c:690,1143` calls `ace_split_functions` and `vk_split_and_translate_helpers`; ROADMAP text is stale | IMPLEMENTED | - | Add `test_device_lib` Vulkan case; sync ROADMAP wording with code |
| OPT-B09 | Vulkan subgroup-shuffle driver divergence workaround | Vol I §5.5 (Intel ARL `gl_SubgroupSize`) | `k_reduce_sum` tree fallback documented in `docs/BACKEND_STATUS.md` | IMPLEMENTED | - | `test_portability.c` on Vulkan |
| OPT-B10 | Vulkan Intel ANV/Mesa `pWaitDstStageMask=TOP_OF_PIPE` workaround | Vol I §5.5 | In `src/vulkan/vulkan_runtime_ext.c` | IMPLEMENTED | - | Vulkan runtime tests when driver available |
| OPT-B11 | Vulkan push-constant alignment handling | Vol I §5.5 | In `src/vulkan/vulkan_kernel.c` | IMPLEMENTED | - | `test_kernel.c` Vulkan case |
| OPT-B12 | OpenCL scalar-argument value caching (pointer args excluded) | Vol I §5.1, §5.6 | Implemented in OpenCL launch path | IMPLEMENTED | - | `docs/PERFORMANCE.md`; `test_kernel.c` |
| OPT-B13 | OpenCL subgroup opt-in (`ACE_OCL_SUBGROUPS=1`) | Vol I §5.6; `cl_khr_subgroups` on some Intel parts misbehaves | Opt-in env var; default `warp_size=1` fallback; `k_subgroup_reduce_*` helpers | PARTIAL | P2 / G8 | Align detected subgroup size with `ACE_DEVICE_WARP_SIZE`; expand conformance tests |
| OPT-B14 | Metal backend: unified memory, `MTLHeap`/`MTLResidencySet`, Metal 4 Tensor API, MPS | Vol I §4.4, §5.7; Strata `MAC.md`, `mma.metal` | `ACE_DEVICE_METAL` reserved with count = 0; no backend | DEFERRED | P2 / G8/G12 | Implement Metal backend + capability version guards; no Apple hardware locally |
| OPT-B15 | CPU persistent OpenMP team + fixed-2-barrier block reduce/scan | Vol I §5.2; ROADMAP v1.2.3/v1.2.4 | `src/core/engine_cpu.c`, `engine_primitives.c`: 996 ms/iter → 377 ms/iter on `bench_vec_gemv CPU 64` | IMPLEMENTED | - | `ctest` 17/17 on `build-cpu`; `test_portability.c` |
| OPT-B16 | CPU grid-parallel scheduling without inter-block barriers | Vol I §5.2, ROADMAP next phase | `ace_device_auto_launch_1d()` converges block-level kernels to power-of-two `[4,64]` at ~half `compute_units` on software-SIMT devices, cutting CPU barrier storms without caller branching; CPU dispatch adds 1D fast indexing (per-thread incremental `(bid,lid)`, no per-element divisions), blocked 1D info fill without per-block division, and a 1D contiguous-range execution entry (`ace_cpu_thread_range_fn_t` / `ace_cpu_dispatch_range`) that updates coordinates incrementally and calls the kernel member directly (no per-element indirect call); CPU backend still has a generic end-of-block barrier and no grid-parallel schedule selection | PARTIAL | P1 | `test_launch_geometry` + fixed `bench_launch_geometry` (M1: auto 0.35–0.44 vs fixed-256 10.1–14.3 ms/launch, ~29–33×; GPU auto keeps 256); `bench_backends CPU` vec_add 1.36→2.10→6.77–7.10 GB/s, gemm_fp32 0.18→0.40–0.48 GFLOPS; multi-team concurrent blocks tested and reverted (HT barrier contention 2× regression on small blocks, only 1.18× on compute-heavy); row/grid-parallel schedule remains |
| OPT-B17 | CPU `#pragma omp simd` / explicit vector inner loops | Vol I §5.2 | Generated C++ kernels rely on compiler `-O3` only; no SIMD pragma injection | NOT IMPLEMENTED | P1 / G9 | T09/T10 acceptance |
| OPT-B18 | Lightweight CPU block barrier replacing libgomp `#pragma omp barrier` | Windows MinGW/libgomp barrier 79.9/153.6/312.0 µs for 2/4/8 threads | `src/cpu/cpu_dispatch.c` + `cpu_backend.c`: cache-line-separated seq_cst generation barrier, thread-private barrier context (`BARRIER()` and inter-block sync both use it), x86 `pause` spin hint, and adaptive short-spin+yield when `team_size > omp_get_max_threads()` (oversubscribed); caller API and kernel source unchanged | IMPLEMENTED | P0 / G3 | Micro-benchmark 4-thread barrier 153.6→0.28–0.34 µs (~450×); M1 re-measure (2000 barriers/launch): 2/4 threads 0.11/0.20 µs, 8 threads 5.8→3.9 µs, 16 threads 73.2→14.7 µs (~5×); `ctest` 25/25, wall time 144.5→121.9 s |

---

## 4. Gap-to-Item Index (G1–G12)

| Gap | Framework gap (Vol II original) | Tracked OPT items | Leading status |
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
| G12 | Residency & phase profiling | OPT-M09 (landed), S06, S07, A05, B14 | PARTIAL |

---

## 5. Prioritized Action Queue (Derived from Matrix)

Items with status `PARTIAL`, `NOT IMPLEMENTED`, or `VALIDATION PENDING`. Out-of-scope and deferred
items are excluded. Detailed acceptance criteria live in §3.

### P0 — Foundation for expressing Strata-class kernels
- **G1 + G2**: OPT-C01, C03, C04, C07, Q05
- **G3 + G4**: OPT-C09, O01, O02, O03, O04
- **G7 + G10**: OPT-M05, M06, M07, Q03, Q04
- **G5 + G6**: OPT-P01
- **Launch floor**: OPT-O06, O07, B03, B07

### P1 — Compute, numeric contracts and tuning
- **G8 + G9**: OPT-T02, T04, T05, T09, T10, B16, B17
- **G10 + G7**: OPT-Q06, T12, M04
- **G11 + G12**: OPT-A03, A04, A05, S06, S07, B06 (M09, A06 landed)
- **Codegen stability**: OPT-O09, P05 (C10 landed)

### P2 — Ecosystem and heterogeneous orchestration
- OPT-T06, T11, P04, S09, B13, B14

---

## 6. Update Protocol and State Change Log

### 6.1 How to update an item

1. Change only the `Status` cell (and, when needed, `AgCompute Counterpart` / `Acceptance & Verification`)
   in the §3 row for a stable `OPT-*` ID. Never renumber or delete a row.
2. Attach **concrete evidence**: commit hash, test name, and the backends actually measured.
   A status may not be promoted on code inspection alone — use `VALIDATION PENDING` until tested.
3. Update §2 dashboard counts (or regenerate them from the table) and, if a priority/gap changes,
   refresh §4 and §5.
4. Append one line to §6.2 with date, ID, old → new status, evidence, and commit.
5. Commit using a Chinese Conventional Commit message (`docs:` prefix), one logical group per
   commit; do not push unless asked.

### 6.2 State change log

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
| 2026-12-30 | OPT-O06 | `PARTIAL` → `IMPLEMENTED` | `bench_launch_floor` on 8 local devices: batch-32 async floor CUDA 1.61 / OpenCL 1.69 / HIP 2.27 µs/call (≤2 µs acceptance met on CUDA/OpenCL); small-graph replay slower than batched submit — decode-window-scale graph validation left as future work | `8a7da70` |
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
| 2026-12-29 | OPT-M13 | refined (`IMPLEMENTED`) | Pooled one-shot command buffer for staging copies (`cmd_busy` atomic), `vk_copy_async` delegates to `vk_mem_copy` removing duplicated transient pool; `ctest` 25/25, wall 137.3→125.4 s | this commit |
| 2026-12-29 | docs | dedup + device inventory | Added `docs/DEVICES.md` (single source for supported/verified devices); deduplicated README/BACKEND_STATUS/API/PERFORMANCE/ROADMAP/RESEARCH sections to reference it and the tracker | this commit |
| 2026-12-29 | OPT-C10 | `NOT IMPLEMENTED` → `IMPLEMENTED` | CUDA opt-in `ACE_JIT_REPORT=1` reports per-kernel registers, local spills and static shared via `cuFuncGetAttribute`; cached in `cuda_kernel_t`; `ACE_JIT_REPORT=1 bench_backends CUDA` (`bb_gemm_tile` regs=64 local=0 shared=8192), `ctest` 25/25, wall 136.20 s | `77fe50e` |
| 2026-12-29 | OPT-A06 | `PARTIAL` → `IMPLEMENTED` | `tests/lib/ace_ab.h` + `tests/test_ab_harness.c`: restart-per-arm child processes, median of 5 trials, bit-exact output-equality gate; `AB_Harness_Test` PASS on two internal-switch pairs (`ACE_BUFFER_POOL`, `ACE_FORCE_CPU_ISA`), negative result for single-call AVX2 `dot4_i8` logged in `PERFORMANCE.md` §3.11; full `ctest` 26/26, wall 133.20 s | `add1446` |
| 2026-12-29 | OPT-T10 / OPT-T09 | refined (`PARTIAL` / `IMPLEMENTED`) | `k_dot4_i8` / `k_vdot4_i8` header-inline via `ace_detail_dot4_i8`; removed slower single-call AVX2 `dot4_i8` dispatch; 2M packed calls 76.171→19.125 ms (3.98×, bit-exact), single dot4 40.932→8.054 ms (5.08×); `test_cpu_isa` + `AB_Harness_Test` parity PASS, full `ctest` 26/26 | `17da5e7` |
| 2026-12-29 | OPT-T09 / OPT-T10 | refined (`IMPLEMENTED` / `PARTIAL`) | `ACE_CPU_ISA_FMA` bit + runtime FMA3 dispatch in `ace_detail_fma` (`k_fma`), avoids libm `fmaf` call; 10M dependent FMAs 31.429→20.617 ms (1.52×, bit-exact); `AB_Harness_Test` gates `base` vs `all` bit equivalence + 100k random/edge parity | this commit |

---

## 7. Verification Coverage and Limitations

- **Measured locally**: current Windows host (2026-12-29, Core i5-8300H 4C/8T, CPU + CUDA
  GTX 1050 Ti NVRTC 12.9 sm_61 + OpenCL Intel UHD 630 + Vulkan Intel UHD 630/GTX 1050 Ti,
  SDK 1.4.370.0): full `ctest` **25/25 passing** on 5 devices. Earlier M2 Windows host (GTX 960M
  NVRTC 11.8 + NVIDIA OpenCL ICD + Vulkan GTX 960M/Intel HD 530) also passed 25/25; Linux 8-device
  baseline (M3) passed 22/22. Full device inventory and capabilities: `docs/DEVICES.md`.
- **Not measurable locally**: HIP/ROCm (gfx906), Metal (Apple Silicon), Hopper/Blackwell
  (sm_90+/sm_100), Intel Xe/XMX, CUDA sm_80+ `cp.async` execution. Claims about those devices come from
  `D:/bing/Strata-gfx906` documents/code or industry sources and are explicitly marked as such;
  OPT-M08's CUDA sm_80+ and HIP paths are code-level aligned but not locally executed.
- **`OUT OF SCOPE` is a disposition, not a dismissal**: every such row names the ACE enabling
  mechanism. If an enabling mechanism is missing, its own row carries the actionable status.
- **External "ACE" A/B data caveat**: `engine/docs/ACE_INTEGRATION.md` compares Strata against an
  external `agierCompute` runtime with built-in `ace_llm_*` kernels, **not** the current
  `D:/bing/agCompute` tree. It is used as design evidence only.

---

## 8. References

### Strata-gfx906 (`D:/bing/Strata-gfx906`)
- Compile-time specialization & exactness: `engine/src/kernels/cuda/q8_tc_exact.cuh`,
  `strata_ampere_i8.cuh`, `strata_pascal_dp4a.cuh`, `dense_wmma_exact_hip.cuh`,
  `moe_wmma_kq_exact_hip.cuh`, `t32_dense_exact.cuh`
- PDL & launch: `include/strata/kernels/pdl.hpp`, `engine/src/kernels/cuda/dense_i8_tc.cu`,
  `engine/src/kernels/cuda/dflash2.cu`, `engine/src/kernels/cuda/moe_sh9_q4.cuh`
- Occupancy & persistent grid: `engine/src/kernels/cuda/verify_kernels.cu`,
  `engine/src/kernels/cuda/megakernel_gdn.cu`, `include/strata/kernels/rdna3_wddm_guard.hpp`,
  `engine/src/kernels/cuda/tree_verify_kernels.cu`
- Memory/layout: `engine/src/kernels/cuda/native_mmvq.cu`, `dense_q6k_cpasync.cuh`,
  `engine/src/prefill/dense_fp4_tc.cu`, `gemm_mxfp8.cuh`, `qsa_decode_attn.cu`
- Intel: `engine/sycl/src/kernels/cuda/b70_xmx_esimd.dp.cpp`,
  `qsa_prompt_attn_tla.dp.cpp`, `qsa_prompt_attn_xmx.dp.cpp`, `INTEL.md`
- Metal: `engine/metal/kernels/mma.metal`, `gridbar.metal`, `engine/metal/src/mtl_rt.mm`, `MAC.md`
- CPU ISA tiers: `engine/src/quant/isa.cpp`, `sk_tiers.hpp`, `sk_dispatch.cpp`, `x86/*`, `arm/*`
- Runtime & calibration: `engine/src/core/arch_defaults.cpp`, `engine/src/prefill/rocblas_tuning.hpp`,
  `hipblaslt_tuning.hpp`, `per_device_cache.hpp`, `docs/DEVICE_POLICY.md`,
  `docs/AMD_HIP_PERFORMANCE.md`, `docs/LOCAL_MULTIHW_ASSESSMENT.md`,
  `docs/KERNEL_TIMING_BREAKDOWN.md`, `engine/docs/ACE_INTEGRATION.md`, `tuning/*.json`

### AgCompute (`D:/bing/agCompute`)
- `include/ace.h`, `include/ace_runtime.h`
- `src/ace_backend_api.h`, `src/ace_compile_config.h`
- `src/core/engine_kernel.c`, `engine_runtime.c`, `engine_device_lib.c`, `engine_primitives.c`,
  `engine_cpu.c`, `engine_profile.c`
- `src/hip/hip_kernel.c`, `hip_type_utils.c`, `src/cuda/cuda_kernel.c`, `cuda_type_utils.c`,
  `src/opencl/opencl_kernel.c`, `opencl_type_utils.c`, `src/vulkan/vulkan_kernel.c`, `vulkan_type_utils.c`
- `tests/bench_*.c`, `tests/test_*.c`
- `docs/PERFORMANCE_RESEARCH.md` (Volume I), `docs/PERFORMANCE.md`, `docs/BACKEND_STATUS.md`,
  `docs/ROADMAP.md`
