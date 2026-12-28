# ACE_INVOKE Macro Guide

## Overview

`ACE_INVOKE` is a convenience macro provided by AgCompute for kernel invocation. It automatically detects argument types, so users do not have to build the argument array manually.

## Basic Usage

```c
#include "ace.h"

/* 1. Define a kernel */
ACE_KERNEL(vec_add,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

/* 2. Invoke the kernel */
const int N = 1024;
float a[N], b[N], c[N];
ace_buffer_t ba, bb, bc;

/* Initialize buffers ... */

/* Invoke with the ACE_INVOKE macro */
int n = N;
ACE_INVOKE(dev, vec_add, ACE_DTYPE_FLOAT32, N, n, ba, bb, bc);
```

## Automatic Argument Type Detection

The `ACE_INVOKE` macro uses C11 `_Generic` to detect argument types:

| Argument type | Detected as | How it is passed |
|---------------|-------------|------------------|
| `ace_buffer_t` | Buffer | Passed directly as a pointer |
| `int`, `float`, `double`, etc. | Scalar value | Address is passed |

```c
/* Example: mixed arguments */
int n = 1024;
float alpha = 2.0f;
ace_buffer_t buf_a, buf_c;

/* The macro detects: n (scalar), alpha (scalar), buf_a (buffer), buf_c (buffer) */
ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, n, alpha, buf_a, buf_c);
```

## Important Limitations

### Scalar arguments must be lvalues (variables)

`ACE_INVOKE` takes the address of each argument, so scalar arguments must be **lvalues (variables with a memory address)**.

#### Correct usage

```c
/* Use variables */
int n = 100;
float alpha = 2.0f;
ACE_INVOKE(dev, kernel, dtype, N, n, alpha, buf);

/* Use existing variables */
const int N = 1024;
int n_val = N;
ACE_INVOKE(dev, kernel, dtype, N, n_val, buf);
```

#### Incorrect usage

```c
/* Literal - cannot take its address */
ACE_INVOKE(dev, kernel, dtype, N, 100, 2.0f, buf);  /* compile error! */

/* Expression - cannot take its address */
ACE_INVOKE(dev, kernel, dtype, N, N + 1, buf);  /* compile error! */

/* Unnecessary address-of */
int n = 100;
ACE_INVOKE(dev, kernel, dtype, N, &n, buf);  /* wrong! pass n, not &n */
```

### Common Scenarios and Solutions

| Scenario | Wrong | Right |
|----------|-------|-------|
| Pass a constant | `ACE_INVOKE(..., 100, ...)` | `int n = 100; ACE_INVOKE(..., n, ...)` |
| Pass an expression | `ACE_INVOKE(..., N*2, ...)` | `int n = N*2; ACE_INVOKE(..., n, ...)` |
| Pass a computed value | `ACE_INVOKE(..., a+b, ...)` | `float sum = a+b; ACE_INVOKE(..., sum, ...)` |
| Pass an array size | `ACE_INVOKE(..., sizeof(arr), ...)` | `size_t sz = sizeof(arr); ACE_INVOKE(..., sz, ...)` |

## Complete Examples

### Vector Addition

```c
#include "ace.h"

/* Define a kernel */
ACE_KERNEL(vec_add,
    void vec_add(int n, ACE_T* a, ACE_T* b, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = a[i] + b[i];
    }
);

int main() {
    /* Setup */
    ace_device_t dev;
    ace_device_get(ACE_DEVICE_CUDA, 0, &dev);

    const int N = 1024;
    float h_a[N], h_b[N], h_c[N];
    for (int i = 0; i < N; i++) {
        h_a[i] = i * 1.0f;
        h_b[i] = i * 2.0f;
    }

    /* Allocate device memory */
    ace_buffer_t ba, bb, bc;
    ace_buffer_alloc(dev, N * sizeof(float), &ba);
    ace_buffer_alloc(dev, N * sizeof(float), &bb);
    ace_buffer_alloc(dev, N * sizeof(float), &bc);

    ace_buffer_write(ba, h_a, N * sizeof(float));
    ace_buffer_write(bb, h_b, N * sizeof(float));

    /* Invoke the kernel - note the variable argument */
    int n = N;
    ACE_INVOKE(dev, vec_add, ACE_DTYPE_FLOAT32, N, n, ba, bb, bc);
    ace_device_sync(dev);

    /* Read back the result */
    ace_buffer_read(bc, h_c, N * sizeof(float));

    /* Cleanup */
    ace_buffer_free(ba); ace_buffer_free(bb); ace_buffer_free(bc);
    ace_device_release(dev);

    return 0;
}
```

### Kernel with a Scalar Argument

```c
/* Define a kernel with a scalar argument */
ACE_KERNEL(vec_scale,
    void vec_scale(int n, ACE_T alpha, ACE_T* a, ACE_T* c) {
        int i = GID;
        if (i < n) c[i] = alpha * a[i];
    }
);

/* Invoke */
const int N = 1024;
float alpha = 2.5f;
ace_buffer_t buf_a, buf_c;

/* Correct: use variables */
int n = N;
float alpha_val = alpha;
ACE_INVOKE(dev, vec_scale, ACE_DTYPE_FLOAT32, N, n, alpha_val, buf_a, buf_c);
```

## Technical Details

### How the Macro Works

Internally, `ACE_INVOKE`:

1. Detects each argument's type using `_Generic`
2. For `ace_buffer_t`: uses the pointer value directly
3. For all other types: takes the address and passes it
4. Builds the argument pointer array and size array
5. Calls `ace_kernel_invoke`

```c
/* Simplified illustration of the implementation */
#define _ACE_AP(a) _Generic((a), \
    ace_buffer_t: (void*)(a), \
    default: (void*)&(a) \
)

#define ACE_INVOKE(dev, kernel, dtype, n, ...) \
    ({ \
        void* _args[] = { _ACE_AP(__VA_ARGS__) }; \
        size_t _sizes[] = { /* automatically computed sizes */ }; \
        ace_kernel_invoke(dev, _ace_get_##kernel(), dtype, n, _args, _sizes, nargs); \
    })
```

### Argument Count Limit

- **Maximum**: 32 arguments in C++, 16 in C
- **Reason**: the macro expands code for each argument position

To pass more arguments, use the raw API:

```c
/* Use the raw API when you need more arguments */
void* args[] = {&n, &alpha, &beta, buf1, buf2, buf3, buf4, buf5, buf6};
size_t sizes[] = {sizeof(int), sizeof(float), sizeof(float), 0, 0, 0, 0, 0, 0};
ace_kernel_invoke(dev, _ace_get_kernel(), dtype, N, args, sizes, 9);
```

## FAQ

### Q: Why can't I pass a literal directly?

A: In C, literals (such as `100`, `3.14`) have no memory address, so `&` cannot be applied to them. `ACE_INVOKE` needs to take each argument's address to pass it to the kernel.

### Q: Can `const` variables be passed as arguments?

A: Yes. A `const` variable is still an lvalue and has a memory address:

```c
const int N = 1024;
int n = N;  /* or directly: const int n = N; */
ACE_INVOKE(dev, kernel, dtype, N, n, buf);
```

### Q: How do I pass a struct?

A: Structs are treated as scalars (the address is passed):

```c
typedef struct { int x, y; } Point;
Point p = {10, 20};
ACE_INVOKE(dev, kernel, dtype, N, p, buf);
```

### Q: How do I pass an array pointer?

A: Arrays decay to pointers and are treated as scalars:

```c
int arr[10];
int* p = arr;
ACE_INVOKE(dev, kernel, dtype, N, p, buf);
```

## Related Documents

- [API Reference](API.md) - complete API documentation
- [README](../README.md) - project overview
