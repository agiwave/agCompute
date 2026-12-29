# Supported Devices and Verification Inventory

This is the **single source of truth** for which backends/devices AgCompute (ACE) can run on,
which devices have actually been verified, and how to query device capabilities at runtime.
Performance numbers live in [`PERFORMANCE.md`](PERFORMANCE.md); per-item tuning status lives in
[`PERFORMANCE_MECHANISMS_RESEARCH.md`](PERFORMANCE_MECHANISMS_RESEARCH.md).

---

## 1. Backend Support Matrix

| Backend | Status | Kernel path | Build dependency | Runtime requirement | Notes |
|---|---|---|---|---|---|
| CPU | Supported | Static C++ templates (no JIT) | C++20 compiler; OpenMP recommended (`ACE_CPU_ENABLE_OPENMP=ON`) | Any x86-64/ARM64 host | Software SIMT; `ACE_KERNEL` sources must be compiled as C++ |
| CUDA | Supported | NVRTC runtime compilation | CUDA headers + NVRTC + driver lib (`cuda.h`, `nvrtc`, `cuda`) | NVIDIA GPU + driver | Compute capability 6.0+ recommended; `cp.async` path requires sm_80+ |
| OpenCL | Supported | Runtime `clBuildProgram` | OpenCL SDK/headers | OpenCL 1.2+ platform/device | FP16/BF16 via extensions or emulation; subgroup path opt-in (`ACE_OCL_SUBGROUPS=1`) |
| Vulkan | Supported | GLSL → SPIR-V via shaderc | Vulkan SDK + shaderc | Vulkan 1.1+ driver | Non-conformant Mesa Dozen D3D12 bridge ICDs are filtered internally |
| HIP | Supported (build-gated) | hipRTC runtime compilation | ROCm/HIP SDK (`hip_runtime.h`, `hiprtc`) | AMD GPU + ROCm driver | Auto `__launch_bounds__` from launch threads; wave64 handled via 32-lane subgroup contract |
| Metal | Reserved, not implemented | — | — | — | `ACE_DEVICE_METAL` reserved, device count is 0 |

`ACE_DEVICE_ALL` enumerates every available device across all compiled-in backends.

---

## 2. Local Verified Devices (current Windows host, 2026-12-29)

Host: Intel Core i5-8300H (4 cores / 8 logical threads), 32 GB RAM, Windows, MSYS2-style
Ninja + clang 17 (llvm-mingw 17.0.6), Release build. Full `ctest`: **25/25 passed** across all
5 devices below.

| # | Backend | Device | Arch / driver | Compute units | Warp / subgroup | Max threads/block | Shared mem/block | Capability bits | Runtime |
|---|---|---|---|---|---|---|---|---|---|
| 0 | CPU | Intel Core i5-8300H (reported as `CPU`) | `cpu`, 8 logical threads, OpenMP (libomp) | 8 | 1 (no shuffle) | 256 | 256 KB | none | static templates |
| 1 | CUDA | NVIDIA GeForce GTX 1050 Ti (4 GB) | `sm_61`, 1620 MHz, 6 SM, L2 1 MB | 6 | 32 | 1024 (2048/SM) | 48 KB | `DP4A` + `NATIVE_F16` (`0x22`) | NVRTC 12.9 / CUDA 12.9 |
| 2 | OpenCL | Intel(R) UHD Graphics 630 | `opencl`, 23 EU, 1000 MHz, L2 512 KB, integrated | 23 | 1 by default (subgroups reported, opt-in) | 256 | 64 KB | `NATIVE_F16` (`0x20`) | Intel OpenCL runtime |
| 3 | Vulkan | Intel(R) UHD Graphics 630 | `vulkan_1_1`, integrated | 1 (reported) | 32 | 1024 | 32 KB | `NATIVE_F16` (`0x20`) | LunarG Vulkan SDK 1.4.370.0 + shaderc |
| 4 | Vulkan | NVIDIA GeForce GTX 1050 Ti | `vulkan_1_4` | 1 (reported) | 32 | 1536 | 48 KB | none reported | LunarG Vulkan SDK 1.4.370.0 + shaderc |

Feature notes observed on this host:
- OpenCL UHD 630: `FP16=YES, FP64=YES, INT64=YES, INT8=NO, INT16=NO, SUBGROUPS=YES`.
- Vulkan Intel UHD 630: `shaderFloat16`, `shaderInt8/16/64`, 8/16-bit storage, `shaderFloat64`,
  `shaderBufferFloat32/64AtomicAdd`; runtime extensions `bda=0, timeline=1, external_mem=1`.
- Vulkan GTX 1050 Ti: `shaderInt8/16/64`, 8/16-bit storage, `shaderFloat64`,
  `shaderBufferFloat32/64AtomicAdd`; runtime extensions `bda=1, timeline=1, external_mem=1, api12=1`.

### Test coverage on this host

`ctest --output-on-failure` (25 tests, ~122 s wall time):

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

Kernel code must not branch on vendor/backend names. Use the neutral capability vocabulary
injected at JIT time (and defined as defaults in `include/ace.h`):
`ACE_DEVICE_ARCH_TIER`, `ACE_WAVE_SIZE`, `ACE_DEVICE_CAPS`, `ACE_HAS_MMA_F16`, `ACE_HAS_DP4A`,
`ACE_HAS_FP8`, `ACE_HAS_XMX`, `ACE_HAS_VNNI`, `ACE_HAS_NATIVE_F16`. Launch geometry, buffer
pooling, staging reuse, compile caching and backend selection are handled internally by ACE;
callers use the same code on every device (see `PERFORMANCE.md` and `API.md`).

---

## 4. Historical Verification Environments

These environments produced the measurements referenced in `PERFORMANCE.md` §3.1–§3.4. They are
recorded for traceability; re-run the commands on the current host for up-to-date numbers.

| ID | Environment | Devices verified |
|---|---|---|
| M1 | Windows, 8 logical cores, OpenMP; MSYS2/Ninja | CPU; CUDA GTX 1050 Ti (NVRTC 12.9); OpenCL Intel UHD 630 — historical `bench_backends` baseline (`PERFORMANCE.md` §2–§3) |
| M2 | Windows, MSYS2/Ninja, VS 2022 CMake | CPU; CUDA GTX 960M (NVRTC 11.8, sm_50); OpenCL NVIDIA CUDA ICD; Vulkan GTX 960M + Intel HD 530 (SDK 1.4.370.0) — 5 devices, `ctest` 25/25 (`PERFORMANCE.md` §3.2–§3.4) |
| M3 | Linux, Intel Core Ultra 7 265K (20 threads, AVX2) | CPU; CUDA RTX A3000 Laptop (CUDA 13.1); OpenCL; HIP gfx906 (ROCm 9.0); Vulkan ×4 (Intel ARL, RADV VEGA20, RTX A3000, llvmpipe) — 8 devices, `ctest` 22/22 (`PERFORMANCE.md` §3.1) |

---

## 5. Not Locally Verifiable / Known Limits

| Capability | Status on current host | Behavior |
|---|---|---|
| HIP / ROCm (AMD gfx906) | Not built (no ROCm toolchain) | Backend disabled at configure time; code paths kept in sync, verified on M3 historically |
| Metal | Not implemented | `ace_device_count(ACE_DEVICE_METAL)` returns 0 |
| CUDA `cp.async` (sm_80+) | Not executable on sm_61 | `ACE_ASYNC_COPY*` falls back to documented work-group scalar copy + barrier; results identical |
| CUDA graphs (`ace_graph_*`) | Supported (CUDA 12.9) | Small 32-node graph replay is slower than batched async submission (`PERFORMANCE.md` §3.1) |
| OpenCL native subgroups | Opt-in (`ACE_OCL_SUBGROUPS=1`) | Default `warp_size=1` fallback; tree reductions used |
| Vulkan graph capture | Not supported | `ace_graph_*` returns `ACE_ERROR_NOT_SUPPORTED` |
| Dynamic shared memory > 48 KB | Not available on GTX 1050 Ti (48 KB) / Vulkan Intel (32 KB) | CUDA/HIP opt-in path exists and is applied automatically when device allows |
