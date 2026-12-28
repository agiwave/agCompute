# AgCompute - Cross-Platform GPU Computing Framework

A computing framework that makes it **easy to write cross-GPU kernels**.

## Core Philosophy

**No prebuilt kernels** — only tools that make it easy for users to write their own kernels.

## Quick Start

### 1. Define a Kernel

```c
#include "ace.h"

ACE_KERNEL(vec_add,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);
```

### 2. Select a Device

```c
ace_device_t dev;
ace_device_get(ACE_DEVICE_CUDA, 0, &dev);  // or OPENCL/VULKAN
```

### 3. Run the Kernel

#### Option 1: Use the ACE_INVOKE Macro (Recommended)

```c
const int N = 1000;
float a[N], b[N], c[N];

ace_buffer_t ba, bb, bc;
ace_buffer_alloc(dev, N * sizeof(float), &ba);
ace_buffer_alloc(dev, N * sizeof(float), &bb);
ace_buffer_alloc(dev, N * sizeof(float), &bc);

ace_buffer_write(ba, a, N * sizeof(float));
ace_buffer_write(bb, b, N * sizeof(float));

/* Use ACE_INVOKE - argument types are handled automatically */
int n = N;  /* Note: scalar arguments must be variables, not literals */
ACE_INVOKE(dev, vec_add, ACE_DTYPE_FLOAT32, N, n, ba, bb, bc);
ace_device_sync(dev);

ace_buffer_read(bc, c, N * sizeof(float));
ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
ace_device_release(dev);
```

#### Option 2: Use the Raw API

```c
int n = N;
void* args[] = {&n, ba, bb, bc};
size_t sizes[] = {sizeof(int), 0, 0, 0};  /* 0 means buffer */

ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32, N, args, sizes, 4);
ace_device_sync(dev);
```

> **Important**: scalar arguments to the `ACE_INVOKE` macro must be **lvalues (variables)**, not literals or expressions.
> - ✅ Correct: `int n = 100; ACE_INVOKE(..., n, ...);`
> - ❌ Wrong: `ACE_INVOKE(..., 100, ...);`
> - ❌ Wrong: `ACE_INVOKE(..., N + 1, ...);`
>
> To pass a literal or expression, assign it to a local variable first.

## Supported Backends

| Backend | Status | Compilation | Notes |
|---------|--------|-------------|-------|
| CUDA | ✅ | NVRTC | Table-driven architecture |
| HIP | ✅ | hipRTC | AMD ROCm/HIP, table-driven architecture |
| OpenCL | ✅ | Runtime | Table-driven architecture |
| Vulkan | ✅ | shaderc | Table-driven architecture |
| CPU | ✅ | Static templates + backend dispatch | The same kernel source generates a CPU implementation automatically; dispatch/OpenMP live in the CPU backend (must be compiled as C++) |
| Metal | ❌ | - | Not implemented |

> Use `ACE_DEVICE_ALL` to iterate over all available devices. See [API docs](docs/API.md).

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
```

### Dependencies

- **CUDA**: NVIDIA CUDA Driver + NVRTC/CUDA development headers. Installing into standard system directories is recommended; avoid `/tmp` paths.
  - On Ubuntu 26.04 you can install CUDA 13.1 directly: `sudo apt-get update && sudo apt-get install -y cuda-toolkit-13-1`
  - Or install the distro-provided CUDA 12.4: `sudo apt-get install -y nvidia-cuda-toolkit`
  - CMake searches `/usr`, `/usr/local/cuda`, and `/usr/local/cuda-*` automatically; if CUDA is installed elsewhere, pass `-DCUDAToolkit_ROOT=/path/to/cuda`. Building the CUDA backend does not require `nvcc`, only `cuda.h`, NVRTC, and the driver library.
- **HIP**: AMD ROCm/HIP (including `hip/hip_runtime.h`, `hip/hiprtc.h`, `libamdhip64`, `libhiprtc`); searches `/opt/rocm` by default, or specify with `-DHIP_ROOT_DIR=/path/to/rocm`.
- **OpenCL**: OpenCL SDK
- **Vulkan**: Vulkan development headers + shaderc. On Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y libvulkan-dev libshaderc-dev` (optionally `vulkan-tools` for `vulkaninfo`).

## Running Tests

```bash
cd build
ctest --output-on-failure      # all tests
ctest -L Core                  # core tests only
ctest -R Runtime_Test          # a single test
./bin/benchmark                # performance benchmark (manual)
./bin/bench_backends           # per-phase cross-backend comparison (launch/bandwidth/compute/compile/gateway)
```

### Test Suite

Tests are split into the following core executables by responsibility (plus manual `bench_*` benchmarks):

| Test | Description | Device Coverage |
|------|-------------|-----------------|
| `API_Test` | C API contract: device enumeration, dtype helpers (including FP16/BF16 RNE/subnormal/NaN edge cases), error strings, memory/kernel argument validation | Global |
| `Memory_Test` | Read/write, partial read/write, multi-buffer isolation, copy/2D copy, memset, host memory registration, async streams | Per device |
| `Kernel_Test` | Binary ops, scalar arguments, fill/copy, activations/math functions, bounds guards, custom launch, 2D/3D indexing, shared-memory/barrier reductions | Per device |
| `Data_Type_Test` | 9 dtypes × 15 operations matrix | Per device |
| `LLM_Kernel_Test` | RMSNorm, SwiGLU, softmax, row-vector linear layer; FLOAT32/FLOAT16/BFLOAT16 | Per device |
| `MultiDevice_Test` | Cross-device buffer copy, kernel execution on each device, inter-device data interoperability | Global (multi-device) |
| `Portability_Test` | warp/subgroup primitives, fixed-width subgroup reductions, atomics, portable `k_*` primitives | Per device |
| `Qwen4_Kernel_Test` | Q4/Q8 quantized GEMV, Flash Attention, RoPE/RMSNorm/SwiGLU, GDN kernel regressions | Per device |
| `Mixed_Dtype_Test` | `ACE_KERNEL_MIXED` dual-type kernels | Per device |
| `Device_Lib_Test` | `ACE_DEVICE_LIB` device function library reuse | Per device |
| `Gateway_Test` | Unified launch gateway hot-kernel routing, native fallback, and statistics | Global |
| `Runtime_Test` | Cross-backend runtime contract: device properties, capability macros, stream/event lifecycle, async call fallback, native wrapper ownership | Per device |
| `Profile_Test` | Kernel profiling callback: immediate host-side timing, async device-side timing with graceful degradation, zero callbacks when disabled | Per device |
| `Native_Interop_Test` | Native stream/pointer wrapping and custom async launch (HIP, conditional build) | HIP |

The current environment (CPU + NVIDIA CUDA + OpenCL) has verified all tests pass:
- `API_Test`: 7/7
- `Memory_Test`: 27/27
- `Kernel_Test`: 30/30
- `Data_Type_Test`: 27/27
- `LLM_Kernel_Test`: 9/9
- `Portability_Test`: 69/69
- `Qwen4_Kernel_Test`: 9/9
- `Mixed_Dtype_Test`: 3/3
- `Device_Lib_Test`: 9/9
- `Gateway_Test`: PASS
- `Runtime_Test`: 15/15 (CPU / CUDA / OpenCL)
- `Profile_Test`: 9/9 (CPU / CUDA / OpenCL)
- `MultiDevice_Test`: 2/2

For per-phase cross-backend performance analysis and measurements, see [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md);
for deep kernel tuning, use the `ace_kernel_profile_set` callback mechanism (see `docs/API.md`).

## Example Programs

| Example | Description |
|---------|-------------|
| `example_device_enum` | Device enumeration example |
| `example_user_kernels` | User-defined kernel example |
| `demo` | C++ example |
| `benchmark` | Performance benchmark |

## Kernel Built-in Variables

| Variable | Description |
|----------|-------------|
| `GID` | Global thread ID |
| `LID` | Local thread ID |
| `BSIZE` | Work-group size |
| `GID_X / GID_Y / GID_Z` | 3D global thread coordinates, identical across backends |
| `LID_X / LID_Y / LID_Z` | 3D local thread coordinates |
| `BID_X / BID_Y / BID_Z` | 3D work-group coordinates |
| `BSIZE_X / BSIZE_Y / BSIZE_Z` | Work-group dimensions; `BSIZE` is the total thread count |
| `GRID_X / GRID_Y / GRID_Z` | Grid dimensions; `NBLOCKS` is the total work-group count |
| `ACE_SHARED(type, name, count)` | Work-group shared memory; `__shared__` on CUDA/HIP, `__local` on OpenCL, block-level shared buffer on CPU (256KB default, adjustable via `cfg.shared_mem`) |
| `BARRIER()` | Work-group barrier synchronization; `__syncthreads()` on CUDA/HIP, `barrier(CLK_LOCAL_MEM_FENCE)` on OpenCL, block-level OpenMP barrier on CPU |

### LLM Kernel Helpers

- Type conversion: `k_to_float(x)`, `k_from_float(x)` — uniformly convert FLOAT16/BFLOAT16/integer values to FP32 for accumulation, then write back to `ACE_T`.
- Math functions: `kexp`, `ksqrt`, `krsqrt`, `ktanh`, `klog`, `kpow`, `kabs`, `kmax`, `kmin`.
- The same `ACE_KERNEL` code works for FLOAT32/FLOAT16/BFLOAT16; see the [LLM Kernel Development Guide](docs/LLM_GUIDE.md).
- Dual-type kernels `ACE_KERNEL_MIXED`: kernel source can use both `ACE_T` (`dtype`) and `ACE_T2` (`cfg.dtype2`) template types plus `k_to_float2/k_from_float2` conversion helpers, ideal for single kernels with different input/output precision; regular `ACE_KERNEL` stays single-type with zero overhead. See the [API docs](docs/API.md).
- Global device function library `ACE_DEVICE_LIB`: register a dtype-agnostic device helper source once and share it across all `ACE_KERNEL` definitions for cross-kernel helper reuse.

## Architecture

### Table-Driven Design

```
┌─────────────────────────────────────────────────────┐
│                   User Application                   │
│              ACE_KERNEL, ace_kernel_invoke           │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                    Core Engine                       │
│    device management, memory management,            │
│    kernel scheduling, argument marshalling          │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                  Backend Layer                       │
│  ┌──────────┬──────────┬──────────┬──────────┬────────────┐  │
│  │   CUDA   │    HIP   │  OpenCL  │  Vulkan  │    CPU     │  │
│  │ dtype_   │ dtype_   │ dtype_   │ dtype_   │ templates  │  │
│  │ table    │ table    │ table    │ table    │ + dispatch │  │
│  │ ops_     │ ops_     │ ops_     │ ops_     │  loop      │  │
│  │ table    │ table    │ table    │ table    │            │  │
│  └──────────┴──────────┴──────────┴──────────┴────────────┘  │
└─────────────────────────────────────────────────────┘
```

**Architecture benefits:**
- **High cohesion**: each operation's full implementation lives in a single inject function
- **Low coupling**: types and operations are fully isolated
- **Easy to extend**: adding a new type only requires a new entry in the type table
- **Easy to maintain**: all type/operation logic is centralized in tables

See [Backend Status](docs/BACKEND_STATUS.md) for details.

## Data Type Support

| Data Type | Size | CUDA | HIP | OpenCL | Vulkan | CPU | Notes |
|-----------|------|------|-----|--------|--------|-----|-------|
| **FLOAT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | Single-precision float |
| **FLOAT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | Double-precision float |
| **INT32** | 4B | ✅ | ✅ | ✅ | ✅ | ✅ | 32-bit integer |
| **INT64** | 8B | ✅ | ✅ | ✅ | ✅ | ✅ | 64-bit integer |
| **FLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | Half-precision float (AI) |
| **BFLOAT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | Brain float (AI) |
| **INT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8-bit integer (quantization) |
| **UINT8** | 1B | ✅ | ✅ | ✅ | ✅ | ✅ | 8-bit unsigned integer |
| **INT16** | 2B | ✅ | ✅ | ✅ | ✅ | ✅ | 16-bit integer |

## Documentation

- [API Reference](docs/API.md) - Complete API documentation
- [LLM Kernel Development Guide](docs/LLM_GUIDE.md) - Common LLM kernel patterns, multi-device data movement, and limitations
- [Roadmap](docs/ROADMAP.md) - Future plans for LLM inference and multi-device support
- [Backend Status](docs/BACKEND_STATUS.md) - Implementation status and test reports per backend

## License

MIT License
