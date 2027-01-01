# Supported Architectures, Runtime Requirements and Verified Devices

This is the **single source of truth** for what AgCompute (ACE) supports, which architecture and
runtime combinations have been verified, and how to query capabilities at runtime. Performance
numbers, mechanisms and per-item tuning status live in [`PERFORMANCE.md`](PERFORMANCE.md).

## Support model: architecture + capability + runtime version, not device model

ACE does **not** maintain a device-model allowlist. Support is defined by:

1. **Backend + architecture family / instruction tier** (e.g. CUDA `sm_50` baseline vs `sm_80+`
   async-copy path; HIP wave64/wave32; CPU SSE2/AVX2/AVX-512 tiers; Vulkan 1.1+ feature set).
2. **Runtime capability bits** reported by the device (`ACE_DEVICE_CAP_*` / `ACE_HAS_*`:
   `MMA_F16`, `DP4A`, `FP8`, `XMX`, `VNNI`, `NATIVE_F16`) and generic resource metadata
   (`compute_units`, `warp_size`, `max_threads`, `max_shared_memory`).
3. **Compiler / driver / runtime version** for the JIT path (NVRTC, hipRTC, OpenCL runtime,
   Vulkan driver + shaderc). Driver-level quirks are handled internally, never exposed to callers
   (examples: Mesa Dozen D3D12 bridge ICD filtering, Intel ANV `pWaitDstStageMask` and push-constant
   alignment, OpenCL subgroup opt-in, CUDA 11/12 graph-instantiate API differences).

Concrete models below are **validation samples only** — they prove an architecture/runtime
combination works; other models of the same architecture with an equivalent capability set and
runtime are expected to work without code changes. Likewise, tuning is keyed on architecture tier,
capability bits and device properties, not on model names.

---

## 1. Architecture and Runtime Support Matrix

| Backend | Supported architecture / capability scope | Build & runtime versions verified | Notes / documented degradation |
|---|---|---|---|
| CPU | x86-64 (SSE2 baseline; runtime AVX / AVX2 / AVX-512F / VNNI tiers) and ARM64 (NEON) | C++20 compiler; OpenMP (libomp) optional but required for block-level `ACE_SHARED`/`BARRIER`; ISA override `ACE_FORCE_CPU_ISA` | Software SIMT; runtime ISA dispatch (`OPT-T09`); kernels compile as C++ |
| CUDA | NVIDIA GPUs, `sm_50`+ baseline path; `sm_53+` native FP16, `sm_61+` DP4A, `sm_80+` `cp.async` async copy, `sm_80+` `mma.sync` FP16 tile | NVRTC / CUDA 11.8, 12.9, 13.1 (verified); graph instantiate uses `cuGraphInstantiateWithFlags` on CUDA 11+ | Compute capability 6.0+ recommended; below `sm_80`, `ACE_ASYNC_COPY*` degrades to documented work-group scalar copy + barrier with identical results |
| HIP | AMD GCN / CDNA / RDNA via hipRTC; wave64 (e.g. `gfx906`) and wave32 handled internally (`k_lane_id` 32-lane subgroup contract, auto `__launch_bounds__`) | ROCm 9.0 on `gfx906` (verified on M3 historically) | Build-gated on ROCm/HIP SDK; not testable on the current host |
| OpenCL | OpenCL 1.2+ devices; FP16 via `cl_khr_fp16`; subgroups auto-calibrated by a compile-and-run correctness self-probe (falls back to `warp_size=1` tree path; `ACE_OCL_SUBGROUPS=0/1` is debug override only) | Intel OpenCL runtime and NVIDIA CUDA ICD (verified) | FP16/BF16 via extensions or emulation; `cl_khr_subgroups` is enabled only after the self-probe passes, due to driver divergence; optional NVIDIA/AMD device-attribute extensions populate standard props (`arch`, compute capability, wave width, per-CU local memory) when present, unavailable fields stay `0`/generic |
| Vulkan | Vulkan 1.1+; optional `shaderFloat16`, `shaderInt8/16/64`, 8/16-bit storage, `shaderFloat64`, buffer float atomics; timeline/external-memory/BDA queried at runtime | LunarG Vulkan SDK 1.4.370.0 + shaderc (verified on Intel ANV, NVIDIA, RADV, llvmpipe) | Non-conformant Mesa Dozen D3D12 bridge ICDs filtered internally; graph capture returns `ACE_ERROR_NOT_SUPPORTED` |
| Metal | Reserved | — | `ACE_DEVICE_METAL` reserved, device count is 0 |

`ACE_DEVICE_ALL` enumerates every available device across all compiled-in backends.

---

## 2. Verified Device Instances (current Windows host, 2026-12-29)

These are validation samples for the matrix above. Host: Intel Core i5-8300H (4 cores / 8 logical
threads), 32 GB RAM, Windows, Ninja + clang 17 (llvm-mingw 17.0.6), Release build. Full `ctest`:
**26/26 passed** across all 5 devices below.

| # | Backend | Sample device | Architecture tier | Runtime / compiler | Compute units | Warp / subgroup | Max threads/block | Shared mem/block | Capability bits |
|---|---|---|---|---|---|---|---|---|---|
| 0 | CPU | Intel Core i5-8300H (reported as `CPU`) | `cpu`, x86-64, 8 logical threads | static templates, OpenMP libomp | 8 | 1 (no shuffle) | 256 | 256 KB | none |
| 1 | CUDA | NVIDIA GeForce GTX 1050 Ti (4 GB) | `sm_61` (Pascal), 1620 MHz, 6 SM, L2 1 MB | NVRTC 12.9 / CUDA 12.9 | 6 | 32 | 1024 (2048/SM) | 48 KB | `DP4A` + `NATIVE_F16` (`0x22`) |
| 2 | OpenCL | Intel(R) UHD Graphics 630 | `opencl`, 23 EU, 1000 MHz, L2 512 KB, integrated | Intel OpenCL runtime | 23 | self-probe result (fallback 1 if built-ins fail) | 256 | 64 KB | `NATIVE_F16` (`0x20`) |
| 3 | Vulkan | Intel(R) UHD Graphics 630 | `vulkan_1_1` (Gen9-class), integrated | SDK 1.4.370.0 + shaderc | 1 (reported) | 32 | 1024 | 32 KB | `NATIVE_F16` (`0x20`) |
| 4 | Vulkan | NVIDIA GeForce GTX 1050 Ti | `vulkan_1_4`, `sm_61`-class hardware | SDK 1.4.370.0 + shaderc | 1 (reported) | 32 | 1536 | 48 KB | none reported |

Feature notes observed on this host:
- OpenCL UHD 630: `FP16=YES, FP64=YES, INT64=YES, INT8=NO, INT16=NO, SUBGROUPS=YES`.
- Vulkan Intel UHD 630: `shaderFloat16`, `shaderInt8/16/64`, 8/16-bit storage, `shaderFloat64`,
  `shaderBufferFloat32/64AtomicAdd`; runtime extensions `bda=0, timeline=1, external_mem=1`.
- Vulkan GTX 1050 Ti: `shaderInt8/16/64`, 8/16-bit storage, `shaderFloat64`,
  `shaderBufferFloat32/64AtomicAdd`; runtime extensions `bda=1, timeline=1, external_mem=1, api12=1`.

### Test coverage on this host

`ctest --output-on-failure` (26 tests, ~140 s wall time):

| Group | Tests |
|---|---|
| Examples | `Example_DeviceEnum`, `Example_UserKernels`, `Demo_CPP`, `Example_RuntimeAdvanced` |
| Core contracts | `API_Test`, `Memory_Test`, `Kernel_Test`, `Data_Type_Test`, `LLM_Kernel_Test`, `Portability_Test`, `Qwen4_Kernel_Test`, `Mixed_Dtype_Test`, `Device_Lib_Test`, `Gateway_Test` |
| Runtime / tuning mechanisms | `Runtime_Test`, `Arch_Guards_Test`, `Perf_Primitives_Test`, `Launch_Geometry_Test`, `Async_Copy_Test`, `Pipeline_Test`, `Buffer_Pool_Test`, `Cpu_Isa_Test`, `Cpu_Isa_Force_Base_Test`, `Profile_Test`, `MultiDevice_Test` |

Manual benchmarks (`build/bin/bench_*`) are not part of CTest; see `PERFORMANCE.md`.

---

## 3. Enumerating Devices at Runtime

```bash
./bin/example_device_enum        # prints every device, properties and a memory round-trip check
```

```c
int n = 0;
ace_device_count(ACE_DEVICE_ALL, &n);
for (int i = 0; i < n; i++) {
    ace_device_t dev = NULL;
    if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != ACE_OK) continue;
    ace_device_props_t p;
    ace_device_props(dev, &p);
    /* p.type / p.name / p.vendor / p.arch / p.compute_units / p.warp_size /
       p.max_threads / p.max_shared_memory / p.capabilities ... */
    ace_device_release(dev);
}
```

Kernel code must not branch on vendor/backend/model names. Use the neutral capability vocabulary
injected at JIT time (and defined as defaults in `include/ace.h`):
`ACE_DEVICE_ARCH_TIER`, `ACE_WAVE_SIZE`, `ACE_DEVICE_CAPS`, `ACE_HAS_MMA_F16`, `ACE_HAS_DP4A`,
`ACE_HAS_FP8`, `ACE_HAS_XMX`, `ACE_HAS_VNNI`, `ACE_HAS_NATIVE_F16`. Launch geometry, buffer
pooling, staging reuse, compile caching and backend selection are handled internally by ACE;
callers use the same code on every device (see `PERFORMANCE.md` and `API.md`).

### Shared-memory capacity and adaptive tiling

`p.max_shared_memory` (per work group) and `p.max_shared_memory_per_cu` (per compute unit, where
reported) vary across the devices above: 256 KB on CPU, 48 KB / 96 KB on CUDA `sm_61`, 64 KB on
OpenCL UHD 630, 32 KB on Vulkan UHD 630, 48 KB on Vulkan GTX 1050 Ti. Each GPU backend injects
`ACE_DEVICE_MAX_SHARED_MEMORY` and `ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU` into JIT compilation
from these exact properties; CPU uses its static 256 KB default. Kernel authors do not select a
shared-memory size per device: `ACE_SHARED_ELEMS(bytes_per_item, max_items)` derives the tile
element count from a single budget formula (default `ACE_SHARED_POLICY_BLOCKS_PER_CU = 2` for at
least two resident work groups per CU, minus `ACE_SHARED_POLICY_RESERVE = 256` bytes for
compiler/driver static shared-memory overhead), and `ace_shared_plan_1d` derives the identical
value on the host. See `API.md` "Adaptive shared memory" for the formula and usage; `Portability_Test`
verifies host/kernel identity and round-trip correctness on all devices above.

---

## 4. Historical Verification Environments

These environments produced the measurements referenced in `PERFORMANCE.md` §2.8.1–§2.8.4. They are
recorded for traceability; re-run the commands on the current host for up-to-date numbers.

| ID | Environment | Architecture/runtime combinations verified |
|---|---|---|
| M1 | Windows, 8 logical cores, OpenMP; MSYS2/Ninja | CPU x86-64; CUDA `sm_61` (NVRTC 12.9); OpenCL Intel UHD 630 — historical `bench_backends` baseline (`PERFORMANCE.md` §2) |
| M2 | Windows, MSYS2/Ninja, VS 2022 CMake | CPU x86-64; CUDA `sm_50` (NVRTC 11.8); OpenCL NVIDIA CUDA ICD; Vulkan 1.1+ on Intel Gen9-class + NVIDIA Maxwell — 5 devices, `ctest` 25/25 (`PERFORMANCE.md` §2.8.2–§2.8.4) |
| M3 | Linux, Intel Core Ultra 7 265K (20 threads, AVX2) | CPU x86-64 AVX2; CUDA RTX A3000 (CUDA 13.1); OpenCL; HIP `gfx906` wave64 (ROCm 9.0); Vulkan ×4 (Intel ARL, RADV VEGA20, RTX A3000, llvmpipe) — 8 devices, `ctest` 22/22 (`PERFORMANCE.md` §2.8.1) |

---

## 5. Not Locally Verifiable / Known Limits

| Capability | Status on current host | Behavior |
|---|---|---|
| HIP / ROCm (AMD `gfx906`/wave64) | Not built (no ROCm toolchain) | Backend disabled at configure time; code paths kept in sync, verified on M3 historically |
| Metal | Not implemented | `ace_device_count(ACE_DEVICE_METAL)` returns 0 |
| CUDA `cp.async` (`sm_80+`) | Not executable on `sm_61` | `ACE_ASYNC_COPY*` falls back to documented work-group scalar copy + barrier; results identical |
| CUDA graphs (`ace_graph_*`) | Supported (CUDA 12.9) | Small 32-node graph replay is slower than batched async submission (`PERFORMANCE.md` §2.8.1) |
| OpenCL native subgroups | Auto self-probe at first device acquisition (compile + run a tiny kernel, compare with scalar; `ACE_OCL_SUBGROUPS=0/1` overrides for debugging) | On probe failure or mismatched results falls back to `warp_size=1` tree reductions; width comes from the probed `get_sub_group_size()` |
| Vulkan graph capture | Not supported | `ace_graph_*` returns `ACE_ERROR_NOT_SUPPORTED` |
| Dynamic shared memory > 48 KB | Device-dependent (`sm_61` / Vulkan Intel report 48 KB / 32 KB) | CUDA/HIP opt-in path exists and is applied automatically when device allows |
| Vulkan `compute_units` | Probed from vendor property extensions (`VK_AMD_shader_core_properties`, `VK_NV_shader_sm_builtins`); e.g. RADV VEGA20 = 60, NVIDIA RTX A3000 = 32 | When neither extension is exposed (e.g. Intel ANV, llvmpipe) falls back to the limits-derived lower bound `1`; treat `1` as unknown for sizing. `max_threads_per_cu` is also probed from the same extensions (AMD SIMD×wavefronts×wave, NVIDIA warps/SM × wave) |
| CPU `compute_units` | Physical cores among the process CPU affinity mask (`/sys/.../topology` package+core dedup); falls back to logical count if topology is unreadable | Physical cores keep software-SIMT barrier teams from SMT oversubscription; logical threads are still used by the CPU dispatch pool and long 1D ranges |
