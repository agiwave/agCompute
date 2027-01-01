# AgCompute API Reference

## Overview

AgCompute is a cross-platform GPU compute framework built on a table-driven architecture, making it easy to write kernels that run across GPUs.

### Core Design Philosophy

**No built-in kernels** - only tools that make it easy for users to write their own kernels.

### Architectural Characteristics

- **Table-driven design**: all backends share the same data type table and kernel ops table
- **High cohesion**: each operation's full implementation lives in one inject function
- **Low coupling**: types and operations are fully isolated
- **Easy to extend**: adding a new type only requires a new entry in the type table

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
ace_device_get(ACE_DEVICE_CUDA, 0, &dev);  /* or OPENCL/VULKAN */
```

### 3. Invoke the Kernel

#### Option 1: Use the ACE_INVOKE macro (recommended)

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
int n = N;  /* note: scalar arguments must be variables, not literals */
ACE_INVOKE(dev, vec_add, ACE_DTYPE_FLOAT32, N, n, ba, bb, bc);
ace_device_sync(dev);

ace_buffer_read(bc, c, N * sizeof(float));
ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
ace_device_release(dev);
```

#### Option 2: Use the raw API

```c
int n = N;
void* args[] = {&n, ba, bb, bc};
size_t sizes[] = {sizeof(int), 0, 0, 0};  /* 0 means buffer */

ace_kernel_invoke(dev, _ace_get_vec_add(), ACE_DTYPE_FLOAT32, N, args, sizes, 4);
ace_device_sync(dev);
```

> **Important (C only)**: scalar arguments of the `ACE_INVOKE` macro must be **lvalues (variables)**, not literals or expressions. In C++, arguments are collected by value, so literals and expressions are allowed.
> - Correct: `int n = 100; ACE_INVOKE(..., n, ...);`
> - Wrong: `ACE_INVOKE(..., 100, ...);`
> - Wrong: `ACE_INVOKE(..., N + 1, ...);`
>
> To pass a literal or expression, assign it to a local variable first.

---

## Naming Conventions

All public symbols follow `ace_<module>_<action>[_<type suffix>]` (lowercase with underscores, module prefix mandatory):

| Prefix | Purpose |
|--------|---------|
| `ace_device_*` | Device management (count / get / props / release / sync) |
| `ace_buffer_*` | Buffer management (alloc / free / write / read / copy / ...) |
| `ace_kernel_*` | Kernel registration and execution (register / register_cpu / invoke / launch) |
| `ace_dtype_*` | Data type helpers (size / name) |
| `ace_quant_*` | Quantization/packed layout helpers (layout_valid / block_count / byte_size) |
| `ace_launch_*` | Launch configuration helpers (1d / 2d / 3d) |
| `ace_error_*` | Error helpers (string) |
| `ace_stream_*` / `ace_event_*` / `ace_graph_*` / `ace_native_*` / `ace_backend_*` | Runtime capabilities (see `ace_runtime.h`) |
| `ace_cpu_*` | CPU backend internal primitives (exported by `ace_core`, thin-forwarded by headers, not called directly by users) |

- Host-side 16-bit float conversion: `ace_float_to_float16` / `ace_float16_to_float` / `ace_float_to_bfloat16` / `ace_bfloat16_to_float` (consistent with the `ace_float16_t` / `ace_bfloat16_t` type names); in-kernel primitives use the `k_*` form (unified across all five backends).
- Types are `ace_<name>_t`, callback types are `ace_<name>_fn`, macro/enum constants are `ACE_<MODULE>_<NAME>`.

---

## Core API

### Device Management

```c
/* Get the device count (type=ACE_DEVICE_ALL iterates all backends) */
ace_error_t ace_device_count(ace_device_type_t type, int* count);

/* Get a device */
ace_error_t ace_device_get(ace_device_type_t type, int idx, ace_device_t* dev);

/* Release a device */
void ace_device_release(ace_device_t dev);

/* Get device properties (common metadata: arch/integrated/compute capability/shared memory/L2/width/clock/PCI) */
ace_error_t ace_device_props(ace_device_t dev, ace_device_props_t* props);

/* Query free/total device memory in bytes; returns ACE_ERROR_NOT_SUPPORTED if unsupported */
ace_error_t ace_device_memory_info(ace_device_t dev, size_t* free_bytes, size_t* total_bytes);
```

**Device types:**
```c
typedef enum {
    ACE_DEVICE_CPU    = 0,   /* Unified kernels execute statically */
    ACE_DEVICE_CUDA   = 1,
    ACE_DEVICE_OPENCL = 2,
    ACE_DEVICE_VULKAN = 3,
    ACE_DEVICE_METAL  = 4,   /* Not implemented */
    ACE_DEVICE_HIP    = 5,
    ACE_DEVICE_ALL    = 6,   /* Iterate all available devices */
    ACE_DEVICE_COUNT  = 7,
} ace_device_type_t;
```

**Notes:**
- Out-of-range values or enum sentinels (`ACE_DEVICE_COUNT`, etc.) are not valid device types; `ace_device_count` / `ace_device_get` return `ACE_ERROR_INVALID`, and `count` is written as `0` on the error path.
- For a valid type whose backend is not loaded in the current process (e.g. unimplemented/unloaded Metal), `ace_device_count` returns `ACE_OK` with `count = 0`.

**Example:**
```c
/* Iterate all devices */
int count;
ace_device_count(ACE_DEVICE_ALL, &count);
for (int i = 0; i < count; i++) {
    ace_device_t dev;
    ace_device_get(ACE_DEVICE_ALL, i, &dev);

    ace_device_props_t props;
    ace_device_props(dev, &props);
    printf("Device: %s\n", props.name);

    ace_device_release(dev);
}
```

---

### Memory Management

```c
/* Allocate device memory */
ace_error_t ace_buffer_alloc(ace_device_t dev, size_t size, ace_buffer_t* buf);

/* Free device memory */
void ace_buffer_free(ace_buffer_t buf);

/* Create a non-owning view of [byte_offset, byte_offset + size) in buf */
ace_error_t ace_buffer_offset(ace_buffer_t buf, size_t byte_offset, size_t size,
                              ace_buffer_t* out);

/* Write data to the device (asynchronous) */
ace_error_t ace_buffer_write(ace_buffer_t buf, const void* data, size_t size);

/* Read data from the device (synchronizes automatically) */
ace_error_t ace_buffer_read(ace_buffer_t buf, void* data, size_t size);

/* Copy buffer data (direct copy on the same backend, host staging across devices) */
ace_error_t ace_buffer_copy(ace_buffer_t dst, ace_buffer_t src, size_t size);

/* Fill byte range [offset, offset+size) with the low 8 bits of value */
ace_error_t ace_buffer_memset(ace_buffer_t buf, size_t offset, int value, size_t size);

/* 2D device copy: copy width bytes x height rows with row pitch */
ace_error_t ace_buffer_copy_2d(ace_buffer_t dst, size_t dst_offset, size_t dst_pitch,
                               ace_buffer_t src, size_t src_offset, size_t src_pitch,
                               size_t width, size_t height);
```

Read, write, and copy all check `size <= buffer.size` and return `ACE_ERROR_INVALID` on out-of-bounds access.
Async variants (`ace_buffer_memset_async` / `ace_buffer_copy_2d_async`), `ace_buffer_copy_async`
(prefers P2P across devices), `ace_host_register` / `ace_host_unregister`, and `ace_graph_upload`
are described in `ace_runtime.h`.

**Buffer views (`ace_buffer_offset`)**: creates a non-owning view of `[byte_offset,
byte_offset + size)` relative to `buf`'s data region (bounds violations return
`ACE_ERROR_INVALID`; nested views accumulate offsets). A view behaves like an independent
buffer on **all five backends** — the engine and backends apply the byte offset internally
(descriptor offset on Vulkan, sub-buffer on OpenCL when the offset meets
`CL_DEVICE_MEM_BASE_ADDR_ALIGN` alignment else a temporary staging buffer, base adjustment
on CPU/CUDA/HIP), so callers do not need device-specific code. `ace_buffer_read` / `write` / `copy` / `memset` /
`copy_2d`, their async range variants (`copy_async`, `memset_async`, `copy_2d_async`), and
synchronous `ace_kernel_invoke` / `ace_kernel_launch` all honor the view offset.
`ace_buffer_free(view)` frees only the view wrapper, leaving the underlying buffer intact.
Async views (`ace_buffer_write_async` / `ace_buffer_read_async`,
`ace_kernel_invoke_async` / `ace_kernel_launch_async`) also honor the view offset: when the
backend has no offset-capable async entry, the engine drains the stream and takes the
equivalent synchronous offset path internally, so callers need no view-specific branches.
The only exception is `ace_native_kernel_launch` (raw precompiled kernels have no argument
offset channel); view arguments there return `ACE_ERROR_NOT_SUPPORTED` instead of silently
accessing the underlying buffer start.

**Example:**
```c
ace_buffer_t buf;
ace_buffer_alloc(dev, 1024 * sizeof(float), &buf);

float data[1024];
/* ... initialize data ... */

ace_buffer_write(buf, data, sizeof(data));  /* async write */
/* ... invoke kernels ... */
ace_buffer_read(buf, data, sizeof(data));   /* read (synchronizes automatically) */

ace_buffer_free(buf);
```

---

### Kernel Management

```c
/* Register a kernel (usually via the ACE_KERNEL macro) */
ace_kernel_t ace_kernel_register(const char* name, const char* src);

/* Invoke a kernel */
ace_error_t ace_kernel_invoke(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, size_t n,
    void** args, const size_t* sizes, int nargs);

/* Invoke a kernel with a custom 3D launch configuration */
ace_error_t ace_kernel_launch(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype,
    ace_launch_config_t* config, void** args, const size_t* sizes, int nargs);

/* Equivalent candidates: same semantics, same argument signature. */
typedef struct {
    ace_kernel_t kernel;
    ace_dtype_t dtype;
    ace_launch_config_t config; /* block[0]==0 selects automatic geometry (recommended) */
} ace_kernel_candidate_t;

/* Auto-select and launch the fastest equivalent candidate for this device/shape.
 * First call measures candidates on private buffer snapshots after a bit-exact
 * gate; a winner must gain >=3% over candidate 0; later calls reuse the cached
 * winner. Scalar values do not affect the cache key. ACE_AUTOTUNE=0 launches
 * candidate 0 directly. The caller's buffers are only modified by the final
 * single launch, and trials never invoke the profile callback. */
ace_error_t ace_kernel_launch_pick(
    ace_device_t dev, const ace_kernel_candidate_t* candidates,
    int num_candidates, void** args, const size_t* sizes, int nargs);
```

**Argument sizes (`sizes` array):**
- Positive value: byte size of a scalar argument, e.g. `sizeof(int)`, `sizeof(float)`
- `ACE_ARG_BUFFER` (0): buffer (`ace_buffer_t`)

**Example:**
```c
/* 2 scalars + 2 buffers */
int n = N;
float alpha = 2.0f;
void* args[] = {&n, &alpha, buf_a, buf_c};
size_t sizes[] = {sizeof(int), sizeof(float), ACE_ARG_BUFFER, ACE_ARG_BUFFER};

ace_kernel_invoke(dev, kernel, ACE_DTYPE_FLOAT32, N, args, sizes, 4);
```

---

### Synchronization

```c
/* Wait for all operations on the device to complete */
ace_error_t ace_device_sync(ace_device_t dev);
```

**Note**: `ace_buffer_read` synchronizes automatically, so explicit `ace_device_sync` calls are usually unnecessary.

---

### Cross-Backend Runtime Contract

The runtime extension API (`ace_runtime.h`) follows an **adaptive contract** across backends:
portable capabilities are absorbed inside the core layer so upper-layer code does not need to
probe or branch per device. Only semantically unemulable native interop returns
`ACE_ERROR_NOT_SUPPORTED`; `ace_runtime_caps(dev)` reports those capabilities once at
initialization time so callers never need per-call trial-and-error.

- **Adaptive fallbacks (never return `ACE_ERROR_NOT_SUPPORTED`)**:
  - View arguments on `ace_kernel_invoke_async` / `ace_kernel_launch_async` and
    `ace_buffer_write_async` / `ace_buffer_read_async`: drain the stream and take the
    offset-aware synchronous or `kernel_launch_ex` path.
  - `ace_buffer_alloc_managed` / `ace_buffer_alloc_async`: fall back to a regular device
    allocation; `ace_buffer_free_async` drains the stream and frees normally.
  - `ace_buffer_prefetch` / `ace_graph_upload`: performance hints, no-op (`ACE_OK`).
  - `ace_buffer_memset` / `ace_buffer_memset_async`: host-staging fill when the backend has
    no native memset; `ace_copy_async_range` / `ace_buffer_copy_2d_async`: staged or
    row-wise fallback.
  - `ace_stream_wait_event` (blocking `ace_event_sync`), `ace_stream_query` /
    `ace_event_query` (blocking wait then `ACE_OK` when no non-blocking query exists),
    `ace_stream_is_capturing` (`*capturing = 0`), `ace_stream_launch_host_func`
    (drain stream then invoke on host).
  - `ace_kernel_invoke_async` / `ace_kernel_launch_async` on backends without a native
    async entry (e.g. CPU) degrade to a synchronous launch; `ace_stream_sync` still succeeds.
- **One-shot capability query (`ace_runtime_caps`)**: bitmask of native interop abilities.
  An unset bit guarantees the corresponding API returns `ACE_ERROR_NOT_SUPPORTED` on that
  device; a set bit means the capability family exists (individual entry points may still
  depend on device/driver conditions). Callers who rely on these should guard once at
  initialization, not per call:
  `ACE_RUNTIME_CAP_IPC_HANDLE` (cross-process handle export/import),
  `ACE_RUNTIME_CAP_NATIVE_MODULE` (precompiled binary kernels, CUDA/HIP/Vulkan),
  `ACE_RUNTIME_CAP_NATIVE_HANDLE` (native device/buffer handle access),
  `ACE_RUNTIME_CAP_PINNED_HOST` (pinned device-visible host memory),
  `ACE_RUNTIME_CAP_DEVICE_VALUE_WAIT` (`ace_stream_wait_value32`; CPU provides an equivalent
  software wait), `ACE_RUNTIME_CAP_P2P` (same-backend peer access),
  `ACE_RUNTIME_CAP_GRAPH_CAPTURE` (`ace_graph_*`, CUDA/HIP only).
  Native kernel launches (`ace_native_kernel_launch`) additionally reject view arguments
  because raw precompiled kernels have no parameter offset channel.
- **Device properties** (`ace_device_props`): `name` / `vendor` / `arch` / `total_memory` /
  `max_threads` / `compute_units` / `max_shared_memory` are valid on all backends;
  `warp_size` gives a definite wave width (`1` for backends without cross-thread shuffles or on degraded paths, never `0`).
  Unknown optional fields are `0` or an empty string.
- **Device capability compile macros** (unified across all JIT backends via `src/ace_backend_api.h`
  `ace_device_prelude`, single source with `ace_device_props`; CPU static path uses the defaults in
  `include/ace.h`): `ACE_DEVICE_MAX_SHARED_MEMORY` / `ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU` /
  `ACE_DEVICE_MAX_SHARED_MEMORY_OPTIN` / `ACE_DEVICE_MAX_THREADS` /
  `ACE_DEVICE_MAX_THREADS_PER_CU` / `ACE_DEVICE_COMPUTE_UNITS` / `ACE_DEVICE_WARP_SIZE` /
  `ACE_DEVICE_WAVES_PER_CU` (= `max(1, MAX_THREADS_PER_CU / WARP_SIZE)`).
  GPU backends inject actual device values from `ace_device_props` and kernel definitions can use
  them in `#if` to pick tile/unroll/shared shapes without knowing vendor or backend;
  unknown fields degrade to documented conservative values (`MAX_THREADS_PER_CU` falls back to
  `MAX_THREADS`, `WAVES_PER_CU` to `1`, CPU `COMPUTE_UNITS` is a lower bound `1`).
- **Streams and events**: `ace_stream_*` and `ace_event_*` (`create` / `record` / `sync` / `query`)
  work on all backends. An event's completion point means "all stream work enqueued before `record`
  has completed", so `ace_event_sync` is a real GPU completion wait; `ace_event_query` returns
  `ACE_ERROR_NOT_READY` when incomplete on backends with a non-blocking query (and blocks then
  returns `ACE_OK` on the fallback path). Events only express completion points and carry no
  device-side timestamps, so device-side timing is uniformly unavailable across all five backends.
  `ace_stream_wait_event` avoids blocking the host on backends with native wait edges (Vulkan
  attaches a wait edge to `vkQueueSubmit`) and works on all five backends.
- **Recommended launch-floor pattern (device-agnostic)**: submit a batch of kernels asynchronously on one
  stream and call `ace_stream_sync` once at the end of the batch, instead of synchronizing after every launch;
  `bench_launch_floor` measured batch-32 async at 1.61 µs/call on CUDA and 1.69 µs/call on OpenCL, versus
  5.75 / 6.04 µs/call for per-launch sync. CUDA/HIP graph replay only pays off at decode-window scale
  (hundreds of nodes), not a 32-node batch.
- **Buffer wrapping**: objects created by `ace_buffer_wrap_native` do not own the native memory, and
  `ace_buffer_free` only frees the wrapper itself.
- **Wait scope of synchronous launches**: `ace_kernel_launch` (synchronous) waits only on the default stream where the launch ran
  (CUDA `CU_STREAM_LEGACY` / HIP default stream / OpenCL default queue) and no longer performs a
  device-wide context sync, avoiding needless waiting on other async streams on the same device; CUDA/HIP/OpenCL behave identically.

### Kernel Profiling Callback (Deep Tuning)

`ace_runtime.h` provides an optional kernel launch overhead callback for locating host-side bottlenecks:

```c
static void on_kernel(const ace_kernel_profile_record_t* r, void* ud) {
    printf("%s host=%.2fus status=%d\n", r->kernel_name, r->host_us, r->status);
}
ace_kernel_profile_set(on_kernel, ACE_PROFILE_HOST, NULL);
/* ... launch kernels (sync/async/gateway paths are all covered) ... */
ace_kernel_profile_set(NULL, 0, NULL);  /* disable */
```

- `ACE_PROFILE_HOST`: reports host-side elapsed time (`host_us`) immediately when the launch API returns,
  and **never blocks the launch stream for timing**.
- Device-side execution time is not provided: events only express completion points and carry no device timestamps,
  uniformly across all five backends, so there is no timing field that exists only on some backends. To measure
  device-side time, wrap `ace_stream_sync` with an external timer.
- Disabled by default; when disabled the launch hot path only performs one null check on the callback pointer. It is a
  single process-wide callback slot, and setting it again replaces the previous callback. Records include `kernel_name` / `device` / `dtype` /
  `grid[3]` / `block[3]` / `seq` / `status` for auto-tuning and flame graphs.

---

## Macros

### ACE_KERNEL

Defines a generic kernel.

```c
ACE_KERNEL(name, code)
```

**Type placeholders:**
- `ACE_T` - the kernel element type, determined by the launch `dtype` (e.g. `ACE_DTYPE_FLOAT32` -> `float`).
- Only `ACE_T` / `ACE_T2` are injected by the framework; `T` / `T2` are no longer placeholders and can be freely used in kernel source as local variable or parameter names.
- Other reserved identifiers: `GID*` / `LID*` / `BID*` / `BSIZE*` / `GRID_*` / `NBLOCKS`,
  `K_ZERO` / `K_ONE` / `K_NEG_ONE`, `k_*` kernel primitives, `atomic_*`, `BARRIER`, `ACE_SHARED`.

**Built-in kernel variables and helpers:**
- `GID` / `GID_X` / `GID_Y` / `GID_Z` - global thread ID (consistent across 1D/2D/3D)
- `LID` / `LID_X` / `LID_Y` / `LID_Z` - local thread ID
- `BID` / `BID_X` / `BID_Y` / `BID_Z` - work-group ID
- `BSIZE` / `BSIZE_X` / `BSIZE_Y` / `BSIZE_Z` - work-group size
- `GRID_X` / `GRID_Y` / `GRID_Z` / `NBLOCKS` - grid size
- `k_to_float(x)` / `k_from_float(x)` - convert between FP32 and the kernel data type
- `kexp` / `klog` / `kpow` / `ksqrt` / `krsqrt` / `ktanh` / `kabs` / `kmax` / `kmin` - generic math functions
- `ACE_SHARED(type, name, count)` - work-group shared memory array
- `ACE_SHARED_ELEMS(bytes_per_item, max_items)` - compile-time constant deriving the number of tile elements that fit the current device's shared-memory budget (see "Adaptive shared memory" below)
- `BARRIER()` - work-group barrier synchronization (native GPU/OpenCL barrier; CPU supports block-level OpenMP barriers, requiring `ACE_CPU_ENABLE_OPENMP`)

Shared memory example:
```c
ACE_KERNEL(reduce_sum,
    void reduce_sum(int n, ACE_T* out) {
        ACE_SHARED(float, smem, 64);
        smem[LID] = (GID < n) ? (float)GID : 0.0f;
        BARRIER();
        for (int s = 32; s > 0; s >>= 1) {
            if (LID < s) smem[LID] += smem[LID + s];
            BARRIER();
        }
        if (LID == 0) out[BID] = k_from_float(smem[0]);
    }
)
```

Notes:
- `ACE_SHARED` declarations must be executed in the same order by all threads in the work group; the total shared array size is limited by the device's shared memory.
- The CPU backend's block-level mode is detected automatically by the framework (enabled when the kernel source contains `ACE_SHARED(` or `BARRIER(`), and each block runs on an OpenMP thread group; keep the block size within the thread limit. If a legacy fixed-size kernel exceeds the CPU block buffer, the launch returns `ACE_ERROR_MEM` instead of dereferencing `NULL`.
- `ACE_SHARED` / `BARRIER()` are supported on all five backends: CUDA / HIP / OpenCL / Vulkan / CPU; OpenCL dynamic `cfg.shared_mem` and Vulkan shared memory also work.

### Adaptive shared memory (capacity as a derived quantity)

Device shared-memory capacity differs widely (e.g. 256 KB on CPU, 48 KB/block on CUDA
`sm_61`, 32 KB on Vulkan UHD 630, 64 KB on OpenCL UHD 630). Hard-coding the element count in
`ACE_SHARED` forces either portable-but-underutilized kernels or device-specific kernel variants.
Instead, declare capacity-dependent arrays with `ACE_SHARED_ELEMS`:

```c
ACE_KERNEL(adaptive_row,
    void adaptive_row(const float* in, float* out) {
        ACE_SHARED(float, cache, ACE_SHARED_ELEMS(4, 0));  /* 4B per tile element, no algorithm upper bound */
        int tile = ACE_SHARED_ELEMS(4, 0);
        int row = BID;
        for (int i = LID; i < tile; i += BSIZE) cache[i] = in[row * tile + i];
        BARRIER();
        for (int i = LID; i < tile; i += BSIZE) out[row * tile + i] = cache[i] + 1.0f;
    }
)

ace_shared_plan_t plan;
ace_shared_plan_1d(dev, _ace_get_adaptive_row(), n, 4, 0, &plan);
/* plan.tile_elems == kernel's ACE_SHARED_ELEMS(4, 0); plan.cfg is ready for ace_kernel_launch */
```

The single formula, shared by host C and the JIT prefix injected into CUDA/HIP/OpenCL/Vulkan:

```c
budget = ACE_SHARED_POLICY_BUDGET(ACE_DEVICE_MAX_SHARED_MEMORY,
                                  ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU,
                                  ACE_SHARED_POLICY_BLOCKS_PER_CU)
tile   = ACE_SHARED_POLICY_ELEMS(budget, bytes_per_item, max_items)
```

- `ACE_DEVICE_MAX_SHARED_MEMORY` / `ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU` are injected at JIT
  compile time from the target device's properties (CPU uses the 256 KB static default).
- `ACE_SHARED_POLICY_BLOCKS_PER_CU` defaults to `2`, reserving room for at least two resident
  work groups per compute unit when the device reports a per-CU total larger than the
  per-block limit; override with `-DACE_SHARED_POLICY_BLOCKS_PER_CU=1` to use the full
  per-block limit at the cost of lower occupancy.
- `ACE_SHARED_POLICY_RESERVE` defaults to `256` bytes subtracted from the raw budget before
  deriving `tile`, leaving headroom for static array alignment and backend/driver implicit
  shared-memory overhead (e.g. NVIDIA OpenCL `ptxas` adds 16 bytes to static `__local`
  usage). Override with `-DACE_SHARED_POLICY_RESERVE=N`; tiny devices with
  `raw <= reserve` keep `budget = raw`.
- `bytes_per_item` is the total shared bytes per tile element across all `ACE_SHARED` arrays in
  the kernel; `max_items` is an algorithm upper bound (`0` = unlimited), not a device limit.
- The formula is a pure integer constant expression that **always clamps** and never emits a
  JIT `#error`; kernel authors do not need a low-LDS fallback kernel version. Only when a
  single element itself exceeds the budget (`bytes_per_item > budget`) does
  `ace_shared_plan_1d` return `ACE_ERROR_NOT_SUPPORTED` with a diagnostic — that requires
  splitting the algorithm into smaller tiles.
- `tile_elems` is a *capacity* derived from the device, distinct from the *algorithm* block
  size `BSIZE`; host and kernel derive the same value from the same macros, so there is no
  second source of truth. Covered by `Portability_Test` cases `shared_adaptive`,
  `shared_adaptive_cap`, and `shared_adaptive_limits` across all available backends.

**Example:**
```c
ACE_KERNEL(vec_add,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);
```

### ACE_LOOP_UNROLL

Portable loop-unroll annotations placed before a `for` / `while` statement.

```c
ACE_LOOP_UNROLL
for (int k = 0; k < 8; ++k) { ... }

ACE_LOOP_UNROLL_N(4)
for (int k = 0; k < n; ++k) { ... }
```

- `ACE_LOOP_UNROLL` requests full unrolling of the immediately following loop; `ACE_LOOP_UNROLL_N(n)` requests unrolling by `n` (`1` means no unrolling), where `n` must be a compile-time non-negative integer constant.
- These are optimization hints only and do not change loop semantics or results; backends may ignore them or use an approximate strategy.
- Supported on all five backends: CPU (Clang/GCC pragma), CUDA/HIP (unroll pragma), OpenCL (unrolled by the Clang compiler, ignored by other compilers), Vulkan (GLSL has no equivalent, removed during translation and left to the shader compiler).
- Because `ACE_KERNEL` source goes through macro stringification, `#pragma` cannot be written directly in kernel source; use the macros above to control unrolling and avoid compiler-specific syntax.

### ACE_TILE / ACE_UNROLL (compile-time tuning knobs)

Device-agnostic compile-time integer constants for kernels whose blocking or loop-unrolling
factor should follow the device and shape. Authors write a single kernel source; the framework
selects the value per `(kernel, dtype, device, shape)` internally — callers and kernel source
never branch on device, vendor or backend.

```c
ACE_KERNEL(row_tile_scale,
    void row_tile_scale(int n, ACE_T alpha, const ACE_T* in, ACE_T* out) {
        int i = GID;
        if (i < n) {
            float acc = 0.0f;
            for (int t = 0; t < ACE_TILE; ++t)
                acc += k_to_float(in[i]) * k_to_float(alpha) * (1.0f / (float)ACE_TILE);
            out[i] = k_from_float(acc);
        }
    }
)
```

- Both macros are always defined and default to `1`, so a kernel is correct without any tuning
  (CPU uses the fixed default; it does not consume `ace_compile_config_t`).
- On GPU backends the framework detects that the kernel source references `ACE_TILE` /
  `ACE_UNROLL` and, after the kernel becomes hot, searches device-profile-derived compile
  candidates (tile values scaled by the device wave width, unroll depth by architecture tier,
  plus the backend's declared compile knobs) on private buffer snapshots. A candidate is adopted
  only if it is **bit-identical** to the baseline and **≥3%** faster, re-confirmed back-to-back.
- Tuning applies on **every launch form**, including explicit `ACE_1D_BLOCK(n, b)`,
  `ace_launch_2d/3d` and multi-dimensional auto geometry: the framework only selects compile
  configuration and never changes the caller's grid/block/shared memory.
- An explicit template compile configuration (`ace_kernel_set_config`) always wins and disables
  automatic selection for that kernel. Default-on (`ACE_AUTOTUNE=0` disables); results are cached
  in-process and optionally persisted with the version/device-guarded table (same mechanism as
  autonomous block tuning; see `docs/PERFORMANCE.md` §2.8.15).
- `ACE_TILE` / `ACE_UNROLL` are reserved names for this protocol; use them as compile-time
  constants in loop bounds / expressions (avoid using them to size shared-memory declarations if
  the value could exceed the device's shared-memory budget).

### ACE_KERNEL_MIXED

Defines a dual-type kernel that uses both `ACE_T` (primary type, given by `dtype` in `ace_kernel_launch`) and `ACE_T2` (secondary type, given by `ace_launch_config_t.dtype2`).

```c
ACE_KERNEL_MIXED(name, code)
```

- Conversion helpers for `ACE_T`: `k_to_float(x)` / `k_from_float(x)`; for `ACE_T2`: `k_to_float2(x)` / `k_from_float2(x)`.
- When `cfg.dtype2` is `ACE_DTYPE_AUTO` (the default), `ACE_T2` follows the primary `dtype`; when set to a concrete type, `ACE_T2` is instantiated independently.
- Only `ACE_KERNEL_MIXED` pays the `(dtype, dtype2)` combination instantiation cost; a regular `ACE_KERNEL` keeps `using ACE_T2 = ACE_T;` with zero overhead for single-type use.
- `dtype2` is part of the backend cache key, so different `(dtype, dtype2)` combinations never share compiled output.
- `cfg.dtype2` only takes effect through `ace_kernel_launch` / `ace_kernel_launch_async`; `ace_kernel_invoke` / `ace_kernel_invoke_async` are single-type 1D entries where `ACE_T2` always follows `dtype`.
- Semantics are consistent across all five backends (CPU/CUDA/HIP/OpenCL/Vulkan).

Example (F16 input + F32 weights/output):
```c
ACE_KERNEL_MIXED(mix_widen_mul,
    void mix_widen_mul(ACE_T* X, ACE_T2* W, ACE_T2* Y, int n) {
        if (GID < n) {
            float x = k_to_float(X[GID]);
            float w = k_to_float2(W[GID]);
            Y[GID] = k_from_float2(x * w + 1.0f);
        }
    }
);
ace_launch_config_t cfg = ace_launch_1d(n, 64);
cfg.dtype2 = ACE_DTYPE_FLOAT32;
ace_kernel_launch(dev, _ace_get_mix_widen_mul(), ACE_DTYPE_FLOAT16,
                  &cfg, args, sizes, 4);
```

### ACE_DEVICE_LIB

Registers a **global device function library**: a block of plain C-style device helper source shared by all subsequent `ACE_KERNEL` blocks, enabling cross-kernel reuse of device-side subroutines.

```c
ACE_DEVICE_LIB(name, code)
```

**Conventions:**
- `code` contains plain function definitions without storage classes/qualifiers (no `static`, `inline`, or `__device__`);
- keep it dtype-agnostic (do not rely on `ACE_T`/`ACE_T2`/`GID`/`k_*`); kernels connect to it via `k_to_float` / `k_from_float`;
- all library function names must be unique within the program, and must use built-ins available on all five backends (e.g. `exp` rather than `expf`, since OpenCL C has no `expf`).

**How it takes effect:**
- When a GPU backend translates any kernel, it automatically injects all registered helpers into the generated code (CUDA/HIP as `__device__ inline`, OpenCL as `inline`, Vulkan as plain functions);
- the CPU backend expands them at compile time as internal-linkage functions in an anonymous namespace, so kernel member functions can call them unqualified;
- the device library version is part of the backend cache key, so registering a new library never hits stale compiled output.

**Example:**
```c
ACE_DEVICE_LIB(q4_shared,
    float ace_lib_silu(float x) { return x / (1.0f + exp(-x)); }
    float ace_lib_dequant_q8(int q, float scale) { return (float)q * scale; }
);

ACE_KERNEL(lib_act,
    void lib_act(int n, ACE_T* a, ACE_T* o, float scale) {
        if (GID < n) o[GID] = k_from_float(ace_lib_silu(k_to_float(a[GID])) * scale);
    }
);
```

### ACE_CHECK

Error check (for functions returning `ace_error_t`).

```c
ACE_CHECK(ace_buffer_alloc(dev, size, &buf));
```

### ACE_CHECK_VOID

Error check (for void functions).

```c
ACE_CHECK_VOID(some_void_function());
```

### ACE_INVOKE

Convenience kernel invocation macro (C).

```c
ACE_INVOKE(dev, kernel_name, dtype, n, arg1, arg2, ...);
```

**Arguments:**
- `dev` - device handle
- `kernel_name` - kernel name (matching the name given to `ACE_KERNEL`)
- `dtype` - data type (`ace_dtype_t`)
- `n` - total number of global threads
- `arg1, arg2, ...` - kernel arguments (up to 16 in C; up to 32 in C++)

**Automatic argument type detection:**
- `ace_buffer_t` -> detected as a buffer (pointer is passed)
- other types -> detected as scalar values (address is passed)

**Important limitation (C only):**

In C, scalar arguments must be **lvalues (variables)**, not literals or expressions. In C++, arguments are collected by value, so literals and expressions are allowed.

| Usage | Example | Status |
|-------|---------|--------|
| Variable | `int n = 100; ACE_INVOKE(..., n, ...);` | Correct |
| Literal | `ACE_INVOKE(..., 100, ...);` | Compile error |
| Expression | `ACE_INVOKE(..., N + 1, ...);` | Compile error |
| Address-of | `ACE_INVOKE(..., &n, ...);` | Wrong (pass `n`) |

**Correct usage example:**

```c
/* Define a kernel */
ACE_KERNEL(vec_scale,
    void vec_scale(int n, ACE_T alpha, ACE_T* a, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = alpha * a[i];
    }
);

/* Invoke the kernel */
const int N = 1024;
float alpha = 2.0f;
ace_buffer_t buf_a, buf_c;

/* Correct: use variables */
int n = N;
ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, n, alpha, buf_a, buf_c);

/* Wrong: literals cause a compile error */
/* ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, N, 2.0f, buf_a, buf_c); */

/* Fix: assign to variables first */
int n_val = N;
float alpha_val = 2.0f;
ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, n_val, alpha_val, buf_a, buf_c);
```

**Technical notes:**

The `ACE_INVOKE` macro uses C11 `_Generic` for automatic type detection:
- internally maintains an argument pointer array and a size array
- distinguishes buffers (pointer passed) from scalars (address passed)
- supports 1-16 arguments in C (1-32 in C++, where arguments are collected by value and literals and expressions are allowed)

For more arguments or more flexible control, use the raw `ace_kernel_invoke` API.

---

## Data Types

```c
typedef enum {
    ACE_DTYPE_FLOAT32 = 0,   /* Single-precision float */
    ACE_DTYPE_FLOAT64 = 1,   /* Double-precision float */
    ACE_DTYPE_INT32   = 2,   /* 32-bit integer */
    ACE_DTYPE_INT64   = 3,   /* 64-bit integer */
    ACE_DTYPE_FLOAT16 = 4,   /* Half-precision float (AI inference) */
    ACE_DTYPE_BFLOAT16 = 5,  /* Brain float (AI training) */
    ACE_DTYPE_INT8    = 6,   /* 8-bit integer (quantization) */
    ACE_DTYPE_UINT8   = 7,   /* 8-bit unsigned integer */
    ACE_DTYPE_INT16   = 8,   /* 16-bit integer */
    ACE_DTYPE_BOOL    = 9,   /* Boolean */
    ACE_DTYPE_AUTO    = -1,  /* Only for cfg.dtype2: secondary type follows primary dtype */
} ace_dtype_t;
```

Host-side helpers: `ace_dtype_size(dtype)` returns the element size in bytes, and `ace_dtype_name(dtype)` returns the type name;
invalid or unknown dtypes return `0` / `"unknown"` respectively rather than silently being treated as `float32`. Passing
`ACE_DTYPE_AUTO` or an out-of-range value as the primary dtype makes kernel launch APIs return `ACE_ERROR_INVALID`.

### Type Conversion Helpers

```c
/* FP16 conversion */
uint16_t ace_float_to_float16(float f);
float ace_float16_to_float(uint16_t h);

/* BF16 conversion */
uint16_t ace_float_to_bfloat16(float f);
float ace_bfloat16_to_float(uint16_t h);
```

**Example:**
```c
/* FLOAT16 scalar argument */
uint16_t alpha = ace_float_to_float16(2.0f);
ace_kernel_invoke(dev, kernel, ACE_DTYPE_FLOAT16, N,
                  (void*[]){&n, &alpha, buf_a, buf_c},
                  (size_t[]){sizeof(int), sizeof(uint16_t), 0, 0}, 4);
```

### Quantization / Packed Layouts (Host-Side Metadata)

Quantized formats use a **block layout** rather than a scalar type, so they are not part of `ace_dtype_t`.
`ace_dtype_t` determines the type of the scalar template `ACE_T` in `ACE_KERNEL`; quantized weights are still written in kernels as explicit pointer types (such as `unsigned char*` / `unsigned int*`) and decoded by user kernels or `ACE_DEVICE_LIB`.

The host side can describe a block layout with the format-agnostic struct below, used only to convert between logical element counts and stored byte counts:

```c
typedef struct {
    uint32_t block_elems;  /* logical elements per block, > 0 */
    uint32_t block_bytes;  /* stored bytes per block (including scale and other metadata), > 0 */
    uint32_t pack_elems;   /* elements per smallest packing unit, > 0 */
    uint32_t pack_bytes;   /* bytes occupied by the smallest packing unit, > 0 */
} ace_quant_layout_t;

int    ace_quant_layout_valid(const ace_quant_layout_t* layout);
size_t ace_quant_block_count(const ace_quant_layout_t* layout, size_t n_elems);
size_t ace_quant_byte_size(const ace_quant_layout_t* layout, size_t n_elems);
```

- `ace_quant_layout_valid`: checks that fields are non-zero, `pack_elems <= block_elems`, and `block_elems` is divisible by `pack_elems`.
- `ace_quant_block_count` / `ace_quant_byte_size`: round up per block; an invalid layout returns 0.
- `pack_elems` / `pack_bytes` describe the smallest packing granularity, e.g. 2 elements/1 byte for Q4_0 and 4 elements/4 bytes (uint32) for Q8_PACKED.

Example:

```c
const ace_quant_layout_t q4_0 = {32, 18, 2, 1};  /* 32 elements/block, 18 bytes/block */
size_t row_bytes = ace_quant_byte_size(&q4_0, K);  /* bytes per weight row */
```

> The concrete layouts of common formats (Q4_0 / Q4_K / Q5_K / Q6_K, etc.) are defined by users; the engine does not
> ship built-in format constants and does not put them into `ace_dtype_t`.

---

## Kernel Primitives (`k_*`, unified across all five backends)

The following primitives can be called directly inside `ACE_KERNEL` source without worrying about backend differences:

| Category | Primitives | Notes |
|----------|------------|-------|
| Math | `kexp` `ksqrt` `krsqrt` `ktanh` `klog` `kpow` `kabs` `kmax` `kmin` `k_fma(a,b,c)` | Floating-point math and fused multiply-add |
| Conversion | `k_to_float(x)` `k_from_float(x)` | Convert between `ACE_T` and `float` |
| Mixed precision | `k_f16_to_f32` `k_f32_to_f16` `k_bf16_to_f32` `k_f32_to_bf16` | Pass FP16/BF16 as `unsigned short` bit patterns for mixing precisions in one kernel; `k_f16_to_f32` sets the quiet bit for NaN and preserves the payload, consistently across all five backends |
| Bit reinterpretation | `k_f32_to_u32_bits(f)` `k_u32_to_f32_bits(u)` | Pure bit reinterpretation between FP32 and `unsigned int` (32-bit patterns); preserves NaN payload, signaling NaN, ±0 and subnormals without NaN canonicalization or flush-to-zero, consistently across all five backends |
| Memory/sync | `k_ldg(p, i)` `k_syncwarp()` `k_threadfence()` `k_threadfence_system()` `ACE_SHARED(type, name, count)` `BARRIER()` | Read-only load, warp sync, global write visibility barriers (device scope / including host), block shared memory and barriers (CPU switches to block-level scheduling automatically); OpenCL/Vulkan have no separate host-scope barrier and map both levels to a global memory barrier |
| Warp/subgroup | `k_wave_size()` `k_lane_id()` `k_wave_active_mask()` `k_shuffle(v, lane)` `k_shuffle_up/down(v, d)` `k_shuffle_xor(v, m)` `k_ballot(pred)` `k_warp_reduce_sum/max/min(v)` | `k_lane_id()` returns the current thread's index within its 32-lane subgroup `[0,32)` (provided by the device; users never hand-write backend built-ins); backends without subgroup support (`k_wave_size()==1`, such as CPU and the OpenCL degraded path) always return 0, and the remaining shuffle primitives degrade to single-lane semantics |
| Atomics | `atomic_add/max/min/cas/xchg/inc/dec/or/and/xor` | Supports int / long long / float / double; true concurrent semantics on CPU |
| Block reductions | `k_reduce_sum(v, work)` `k_reduce_max` `k_reduce_min` | Require `ACE_SHARED(float, work, BSIZE)`; CUDA/HIP/OpenCL take the shuffle fast path, writing the result to `work[0]` |
| Block scan | `k_prefix_scan(v, work)` | Inclusive scan writing results to `work[LID]`; supports any block size |
| 4xint8 dot product | `k_dot4_i8(a, b, c)` | Little-endian dot product of 4 signed chars accumulated into `c`; CUDA `__dp4a` (sm_61+), HIP `sdot4` (selected architectures), scalar expansion elsewhere |
| 128-bit vector access | `k_vload4f(p,i,a,b,c,d)` `k_vstore4f` `k_vload4u` `k_vstore4u` | Read/write 4 floats or uints (16 bytes) at once; CUDA/HIP use `float4/uint4` (when aligned), OpenCL uses `vload4/vstore4`, other backends use scalar expansion with unaligned fallback |
| 16xint8 vector dot product | `k_vdot4_i8(a0..a3, b0..b3)` | Dot product over 4 uints (16 signed chars); expanded via `k_dot4_i8` |
| Packed half2/bf16x2 unpack | `k_f16x2_to_f32(w, lo, hi)` `k_bf16x2_to_f32` | Unpack 2 FP16/BF16 bit patterns in one uint into floats at once |
| Packed FP16 matrix tile | `k_mma_f16_16x32x16(d, a, lda, b, ldb)` | `D[16x32] += A[16x16] * B[32x16]^T`, with A/B row-major half2 and `d` holding 16 FP32 accumulators per lane (4 m16n8 C fragments with the same layout as `mma.sync.m16n8k16`); called cooperatively by a 32-lane warp, with lane index provided by device-side `k_lane_id()`; CUDA sm_80+ uses `mma.sync.m16n8k16`, other backends use the portable `k_f16x2_dot` path (rounding details may differ between hardware paths) |
| Device-side clock | `k_clock_ns()` | Monotonic clock in ns for in-kernel profiling; CUDA `%globaltimer`, HIP `wall_clock64()` scaled by the architecture TSC frequency, CPU `clock_gettime(CLOCK_MONOTONIC)`; OpenCL/Vulkan degrade to returning 0 when no reliable device clock is available |

Complex CPU-side primitives (mixed-precision conversion, `k_dot4_i8`, `k_fma`, `ace_cpu_clock_ns`, `ace_cpu_mma_f16_16x32x16`, atomics, block reduce/scan `ace_cpu_block_reduce/scan`, shared memory allocation `ace_cpu_shared_begin/alloc`) are built into `ace_core` via `ACE_API` (see `src/core/engine_primitives.c` and `src/core/engine_cpu.c`); `ace.h` only keeps declarations and a one-line thin forward, not exposing compiler/runtime details such as `<intrin.h>`, `__atomic` / `Interlocked`, barrier loops, or `thread_local` shared memory allocation. Block reduce/scan combines elements through a `combine` callback that reuses the operators provided by `X`, matching the prefix semantics injected by GPU backends at JIT time.
As an exception, `k_f32_to_u32_bits` / `k_u32_to_f32_bits` are zero-cost header inline functions using C++20 `std::bit_cast` in `ace.h`, so kernels using them do not need an `ace_core` link dependency.

A single `ACE_KERNEL` source may contain multiple functions: helpers are compiled as `__device__ inline` on CUDA/HIP and `inline` on OpenCL, while the entry function with the same name as `kernel_name` is the kernel (supported on CUDA/HIP/OpenCL, and on Vulkan via `ace_split_functions` in `src/vulkan/vulkan_type_utils.c`).

> Compile configuration (JIT knobs such as `max_threads` / `max_regs` / `opt_level`) is currently internal and not exposed through `ace.h`.

---

## Error Codes

```c
#define ACE_OK              0   /* Success */
#define ACE_ERROR          -1   /* General error */
#define ACE_ERROR_MEM      -2   /* Memory error */
#define ACE_ERROR_DEVICE   -3   /* Device error */
#define ACE_ERROR_COMPILE  -4   /* Compile error */
#define ACE_ERROR_LAUNCH   -5   /* Launch error */
#define ACE_ERROR_IO       -6   /* I/O error */
#define ACE_ERROR_BACKEND  -7   /* Backend error */
#define ACE_ERROR_NOT_FOUND -8  /* Not found */
#define ACE_ERROR_INVALID   -9  /* Invalid argument */
#define ACE_ERROR_NOT_SUPPORTED -10 /* Native interop capability unavailable (query ace_runtime_caps; portable APIs adapt internally) */
#define ACE_ERROR_NO_PEER   -11 /* P2P access not supported between devices */
#define ACE_ERROR_NOT_READY -12 /* Stream/event query not yet complete (not an error) */
```

**Error handling:**
```c
const char* ace_error_string(ace_error_t err);  /* Get an error description */
```

---

## 3D Launch Configuration

```c
typedef struct ace_launch_config_ {
    size_t grid[3];     /* number of work groups */
    size_t block[3];    /* threads per work group */
    size_t shared_mem;  /* dynamic shared memory size */
    ace_dtype_t dtype2; /* secondary type (for ACE_KERNEL_MIXED; ACE_DTYPE_AUTO follows dtype) */
} ace_launch_config_t;

/* Helpers */
ace_launch_config_t ace_launch_1d(size_t n, size_t block);
ace_launch_config_t ace_launch_2d(size_t nx, size_t ny, size_t bx, size_t by);
ace_launch_config_t ace_launch_3d(size_t nx, size_t ny, size_t nz,
                                   size_t bx, size_t by, size_t bz);

/* Shorthand macros (device-agnostic; automatic work-group sizes) */
#define ACE_1D(n) ace_launch_1d(n, 0)
#define ACE_2D(nx, ny) ace_launch_auto_nd(nx, ny, 1)
#define ACE_3D(nx, ny, nz) ace_launch_auto_nd(nx, ny, nz)
#define ACE_1D_BLOCK(n, b) ace_launch_1d(n, b)

/* Adaptive shared-memory planning (host side) */
typedef struct {
    size_t tile_elems;      /* identical to kernel ACE_SHARED_ELEMS(bytes_per_item, max_items) */
    size_t budget_bytes;    /* per-block budget derived from device properties */
    size_t block;           /* suggested work-group thread count */
    size_t grid;            /* suggested grid (>= 1), ceil(n / block) */
    ace_launch_config_t cfg;/* pass directly to ace_kernel_launch / ace_kernel_invoke */
} ace_shared_plan_t;

ace_error_t ace_shared_plan_1d(ace_device_t dev, ace_kernel_t kernel,
                               size_t n, size_t bytes_per_item,
                               size_t max_items, ace_shared_plan_t* plan);
```

`ace_launch_1d(n, 0)` (and the `ACE_1D(n)` macro) is the **automatic work-group
size** form: `grid[0]` temporarily carries the element count `n` and
`ace_kernel_launch` resolves block/grid from the target device's generic
properties (wave width, max threads per block/per CU, block-level kernel
detection). `ACE_2D(nx, ny)` / `ACE_3D(nx, ny, nz)` are also automatic: they
preserve the 2D/3D grid shape and split the device-derived thread budget across
x/y/z (falling back cleanly when an extent is smaller than the chosen block).
Callers write the same launch code on every device; `ACE_1D_BLOCK(n, b)` (or
explicit `ace_launch_1d/2d/3d`) always pins the requested block size.

`ace_shared_plan_1d` returns `ACE_ERROR_INVALID` for `dev == NULL`, `plan == NULL`, or
`bytes_per_item == 0`, and `ACE_ERROR_NOT_SUPPORTED` when `bytes_per_item` exceeds the
device's shared budget. `kernel` may be `NULL` (defaults to a 256-thread block).

---

## Test Framework

Located in `tests/lib/ace_test.h` and `tests/lib/ace_test.c`.

```c
#define ACE_TEST_PASS 0
#define ACE_TEST_FAIL 1
#define ACE_TEST_SKIP 2

typedef int (*ace_test_fn_t)(ace_device_t dev, void* user_data);

typedef struct {
    const char* name;
    ace_test_fn_t run;
    void* user_data;
} ace_test_case_t;

/* Run each case on all available devices */
int ace_test_run_devices(const char* suite, ace_test_case_t* cases, size_t count);
/* Device-independent global cases */
int ace_test_run_once(const char* suite, ace_test_case_t* cases, size_t count);
```

Assertion macros: `ACE_TEST_CHECK`, `ACE_TEST_CHECK_MSG`, `ACE_TEST_NEAR`; on failure they report the file name, line number, and expected value.

**Example:**
```c
#include "ace.h"
#include "ace_test.h"

static int test_vec_add(ace_device_t dev, void* user_data) {
    (void)user_data;
    const int N = 1024;
    float a[N], b[N];
    /* ... initialize data, allocate buffers, invoke the kernel ... */
    for (int i = 0; i < N; i++) {
        ACE_TEST_NEAR(out[i], a[i] + b[i], 1e-5f);
    }
    return ACE_TEST_PASS;
}

int main(void) {
    ace_test_case_t cases[] = {
        {"vec_add", test_vec_add, NULL},
    };
    return ace_test_run_devices("Vector Tests", cases,
                                sizeof(cases) / sizeof(cases[0]));
}
```

---

## Backend Architecture and Devices

The table-driven backend architecture (device-scoped dtype tables + globally unique kernel ops
tables) and per-backend implementation details are documented in
[`BACKEND_STATUS.md`](BACKEND_STATUS.md). Supported architectures/runtimes, verified devices and
capability-query guidance are in [`DEVICES.md`](DEVICES.md).

> Use `ACE_DEVICE_ALL` to iterate all available devices; kernels select behavior by neutral
> capability macros (`ACE_HAS_*`, `ACE_ARCH_AT_LEAST`), never by vendor or backend name.
