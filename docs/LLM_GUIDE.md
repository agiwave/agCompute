# AgCompute LLM Kernel Development Guide

Goal: write and run key LLM kernels with the same `ACE_KERNEL` code on CPU/CUDA/HIP/OpenCL, and move data between devices with `ace_buffer_copy`.

## 1. Unified LLM Data Types and FP32 Accumulation

LLM kernels often need:

- FLOAT16 or BFLOAT16 inputs/weights, writing results back as FP16/BF16;
- FP32 accumulation inside reductions, dot products, softmax, and RMSNorm.

The framework provides backend-independent conversion and math functions:

| Function | Purpose |
|----------|---------|
| `k_to_float(x)` | Convert an element of type `ACE_T` to `float` |
| `k_from_float(x)` | Convert `float` back to `ACE_T` for writing |
| `kexp/klog/kpow/ksqrt/krsqrt/ktanh/kabs/kmax/kmin` | Common math functions computed uniformly in FP32 |

Note: `k_to_float` is for values of type `ACE_T` (such as `x[i]`, `weight[j]`). For integer indices or literals use `(float)dim` directly; do not pass them to `k_to_float`, or FP16/BF16 backends will treat them as bit-pattern conversions.

## 2. Common LLM Kernel Templates

### RMSNorm (one thread per row, internal FP32 accumulation)

```cpp
ACE_KERNEL(rmsnorm,
    void rmsnorm(int rows, int dim, float eps, ACE_T* x, ACE_T* weight, ACE_T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float sum = 0.0f;
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                sum += v * v;
            }
            float inv = krsqrt(sum / (float)dim + eps);
            for (int j = 0; j < dim; j++) {
                float v = k_to_float(x[base + j]);
                float w = k_to_float(weight[j]);
                out[base + j] = k_from_float(v * inv * w);
            }
        }
    }
)
```

### SwiGLU

```cpp
ACE_KERNEL(swiglu,
    void swiglu(int n, ACE_T* gate, ACE_T* up, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float g = k_to_float(gate[i]);
            float u = k_to_float(up[i]);
            out[i] = k_from_float((g / (1.0f + kexp(-g))) * u);
        }
    }
)
```

### Row Softmax

```cpp
ACE_KERNEL(softmax_rows,
    void softmax_rows(int rows, int dim, ACE_T* x, ACE_T* out) {
        int row = GID;
        if (row < rows) {
            int base = row * dim;
            float maxv = k_to_float(x[base]);
            for (int j = 1; j < dim; j++)
                maxv = kmax(maxv, k_to_float(x[base + j]));
            float sum = 0.0f;
            for (int j = 0; j < dim; j++)
                sum += kexp(k_to_float(x[base + j]) - maxv);
            float inv = 1.0f / sum;
            for (int j = 0; j < dim; j++)
                out[base + j] = k_from_float(kexp(k_to_float(x[base + j]) - maxv) * inv);
        }
    }
)
```

### Linear Layer / GEMV Row Dot Product

```cpp
ACE_KERNEL(matvec_row,
    void matvec_row(int m, int k, ACE_T* x, ACE_T* w, ACE_T* out) {
        int row = GID;
        if (row < m) {
            float sum = 0.0f;
            int wbase = row * k;
            for (int j = 0; j < k; j++)
                sum += k_to_float(x[j]) * k_to_float(w[wbase + j]);
            out[row] = k_from_float(sum);
        }
    }
)
```

These kernels are covered in `tests/test_llm_kernels.c` for FLOAT32/FLOAT16/BFLOAT16 × CPU/CUDA/OpenCL/HIP.

## 3. 1D/2D/3D Index Semantics

All backends now use the same coordinate definitions:

| Built-in | Meaning |
|----------|---------|
| `GID` | Linear global thread ID: `GID_X + nx * (GID_Y + ny * GID_Z)` |
| `GID_X / GID_Y / GID_Z` | 3D global thread coordinates |
| `LID` | Linear local thread ID |
| `LID_X / LID_Y / LID_Z` | 3D local thread coordinates |
| `BID` | Linear work-group ID |
| `BID_X / BID_Y / BID_Z` | 3D work-group coordinates |
| `BSIZE`, `BSIZE_X/Y/Z` | Total threads per work-group and per-dimension sizes |
| `NBLOCKS`, `GRID_X/Y/Z` | Total work-groups in the grid and per-dimension sizes |

2D/3D launch example:

```cpp
ace_launch_config_t cfg = ace_launch_2d(nx, ny, bx, by);
int n = nx * ny;
void* args[] = {&n, buf_out};
size_t sizes[] = {sizeof(int), 0};
ace_kernel_launch(dev, _ace_get_my_kernel(), ACE_DTYPE_FLOAT32,
                  &cfg, args, sizes, 2);
```

## 4. Multi-Device Data Movement

```c
int count = 0;
ace_device_count(ACE_DEVICE_ALL, &count);

/* Each device has its own buffers; a kernel runs on the device owning the buffer */
ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);
```

Behavior:

- Same device: if the backend provides `mem_copy`, call device-local copy directly (CUDA/HIP/OpenCL/CPU).
- Cross-device: automatically stage through host memory then write to the destination device; works for any CPU/CUDA/OpenCL/HIP combination.
- `size` must not exceed the source or destination buffer size; out-of-bounds returns `ACE_ERROR_INVALID`.
- `ace_kernel_invoke` / `ace_kernel_launch` are synchronous launches (wait for this launch to complete); for pipelines use `ace_kernel_invoke_async` / `ace_kernel_launch_async` + `ace_stream_*` for async submission (backends without a native async entry, such as CPU, degrade to synchronous). Cross-device copy is whole-buffer (zero-offset) copy, suitable for inter-layer activations/tensors.

## 5. Current Limitations and Notes

- **Shared memory and barriers**: `ACE_SHARED(type, name, count)` and `BARRIER()` are supported across CUDA/HIP/OpenCL/Vulkan/CPU. For capacity-dependent tile buffers, use `ACE_SHARED_ELEMS(bytes_per_item, max_items)` and host `ace_shared_plan_1d`: they derive the same tile count from the current device's shared-memory budget (default two resident blocks/CU), so one kernel source adapts to 32KB–256KB devices without a JIT `#error` or device-specific kernel variants. When `ACE_SHARED`/`BARRIER()` are detected, the CPU backend automatically switches to block-level scheduling (each block runs on an OpenMP thread group, default shared buffer 256KB, adjustable via `cfg.shared_mem`); a CPU backend built without OpenMP returns an error, and a fixed-size kernel exceeding the CPU block buffer returns `ACE_ERROR_MEM` instead of crashing.
- **Device-agnostic compile-time tuning**: express tile/rows-per-block and unroll depth with `ACE_TILE` / `ACE_UNROLL` (always defined, default `1`) instead of hard-coding per-device constants or env knobs. The framework detects the macros and automatically selects their values per device and shape after the kernel becomes hot (bit-exact + ≥3% gain gate, cached/persisted, explicit compile config still wins); this also works for explicit-block launches (`ACE_1D_BLOCK`, 2D/3D configs) without changing the caller's geometry. See `docs/API.md#ace_tile--ace_unroll-compile-time-tuning-knobs`.
- **Warp/subgroup primitives and Tensor Core**: portable wrappers are available for `k_wave_size`/`k_shuffle*`/`k_ballot`, `k_warp_reduce_*`, `atomic_*`, block-level reduce/scan, `k_dot4_i8`, mixed-precision conversions, etc.; WMMA/MMA (Tensor Core) and vector load/store still need follow-up work. If strata kernels depend on these advanced instructions, a cross-backend op table or backend-specific kernel entry will be needed.
- **Vulkan**: built and verified in the current environment (`libvulkan-dev` + `libshaderc-dev`); `ACE_SHARED`/`BARRIER()` are supported.
- **OpenCL FP16**: when the device lacks `cl_khr_fp16`, `ushort` emulation is used; performance and precision differ from native FP16.
- **Async/streams**: `ace_stream_*` / `ace_event_*` / graph capture and `ace_kernel_invoke_async` / `ace_kernel_launch_async` are available; backends without a native async entry (such as CPU) degrade to synchronous launch. For decode/window pipelines, submit the whole batch with `*_async` on one stream and call `ace_stream_sync` once per batch (not per kernel); this is the device-independent way to cut the launch floor (see `docs/PERFORMANCE.md` §2.8.1).
- **Large-tensor cross-device copy**: currently staged once through host memory; very large tensors need chunked/peer-copy support later.

## 6. Related Documentation

- [API Reference](API.md)
- [Roadmap](ROADMAP.md)
- [Backend Status](BACKEND_STATUS.md)
