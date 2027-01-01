/**
 * @file ace_gpu_primitives.h
 * @brief 共享 GPU 原语前缀字符串（CUDA / HIP 共用；OpenCL 有独立实现）
 *
 * 这些前缀与内核 dtype T 无关，任何内核（任意 T）都可用：
 *   - 混合精度转换：k_f16_to_f32 / k_f32_to_f16 / k_bf16_to_f32 / k_f32_to_bf16
 *     （16 位数据以 unsigned short 位模式存取，用于 FP16/BF16 权重 + FP32 累加）
 *   - k_fma(a,b,c)：融合乘加
 *   - k_ldg(p,i)：只读缓存加载（__ldg）
 *   - k_syncwarp()：warp 内同步
 *   - k_threadfence() / k_threadfence_system()：内存写可见性屏障（设备内 / 含宿主）
 *   - k_warp_reduce_sum/max/min(v)：warp 级归约（不占共享内存）
 *   - k_shuffle_*_w(v, ..., width) / k_subgroup_reduce_sum/max/min(v, width)：
 *     固定宽度 subgroup 原语，用于在宽 wave（如 wave64）上表达 32-lane 子组语义
 */
#ifndef ACE_GPU_PRIMITIVES_H
#define ACE_GPU_PRIMITIVES_H

#include "core/ace_shared_policy.h"

static const char* ACE_GPU_MIXED_PREFIX =
    "#define ACE_LOOP_PRAGMA(x) _Pragma(#x)\n"
    "#define ACE_LOOP_UNROLL ACE_LOOP_PRAGMA(unroll)\n"
    "#define ACE_LOOP_UNROLL_N(n) ACE_LOOP_PRAGMA(unroll n)\n"
    "#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)\n"
    "__device__ inline float k_f16_to_f32(unsigned short h) {\n"
    "    union { unsigned short u; __half hf; } cv;\n"
    "    cv.u = h;\n"
    "    return __half2float(cv.hf);\n"
    "}\n"
    "__device__ inline unsigned short k_f32_to_f16(float f) {\n"
    "    union { unsigned short u; __half hf; } cv;\n"
    "    cv.hf = __float2half_rn(f);\n"
    "    unsigned int u = __float_as_uint(f);\n"
    "    int is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;\n"
    "    unsigned short sw = (unsigned short)(((u >> 16) & 0x8000u) | 0x7E00u);\n"
    "    return is_nan ? sw : cv.u;\n"
    "}\n"
    "#elif defined(__CUDACC__)\n"
    "__device__ inline float k_f16_to_f32(unsigned short h) {\n"
    "    union { unsigned short u; __half hf; } cv;\n"
    "    cv.u = h;\n"
    "    float f = __half2float(cv.hf);\n"
    "    unsigned int man = h & 0x3FFu;\n"
    "    int is_nan = (((h >> 10) & 0x1Fu) == 31u) && (man != 0u);\n"
    "    unsigned int sw = (((unsigned int)(h & 0x8000u)) << 16) | (man ? 0x7FC00000u : 0x7F800000u) | (man << 13);\n"
    "    return is_nan ? __uint_as_float(sw) : f;\n"
    "}\n"
    "__device__ inline unsigned short k_f32_to_f16(float f) {\n"
    "    union { unsigned short u; __half hf; } cv;\n"
    "    cv.hf = __float2half_rn(f);\n"
    "    unsigned int u = __float_as_uint(f);\n"
    "    int is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;\n"
    "    unsigned short sw = (unsigned short)(((u >> 16) & 0x8000u) | 0x7E00u);\n"
    "    return is_nan ? sw : cv.u;\n"
    "}\n"
    "#else\n"
    "__device__ inline float k_f16_to_f32(unsigned short h) {\n"
    "    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;\n"
    "    unsigned int exp = (h >> 10) & 0x1Fu;\n"
    "    unsigned int man = h & 0x3FFu;\n"
    "    if (exp == 0u) {\n"
    "        if (man == 0u) return __uint_as_float(sign);\n"
    "        float v = (float)man * 5.9604644775390625e-8f;\n"
    "        return sign ? -v : v;\n"
    "    }\n"
    "    if (exp == 31u) return __uint_as_float(sign | (man ? 0x7FC00000u : 0x7F800000u) | (man << 13));\n"
    "    return __uint_as_float(sign | ((exp + 112u) << 23) | (man << 13));\n"
    "}\n"
    "__device__ inline unsigned short k_f32_to_f16(float f) {\n"
    "    unsigned int u = __float_as_uint(f);\n"
    "    unsigned int sign = (u >> 16) & 0x8000u;\n"
    "    unsigned int absu = u & 0x7FFFFFFFu;\n"
    "    if (absu >= 0x7F800000u) return (unsigned short)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));\n"
    "    if (absu < 0x38800000u) {\n"
    "        if (absu < 0x33000000u) return (unsigned short)sign;\n"
    "        unsigned int e = absu >> 23;\n"
    "        unsigned int mant = (absu & 0x7FFFFFu) | 0x800000u;\n"
    "        unsigned int shift = 126u - e;\n"
    "        unsigned int k = mant >> shift;\n"
    "        unsigned int rem = mant & ((1u << shift) - 1u);\n"
    "        unsigned int half = 1u << (shift - 1u);\n"
    "        if (rem > half || (rem == half && (k & 1u))) k++;\n"
    "        return (unsigned short)(sign | k);\n"
    "    }\n"
    "    unsigned int exp = (absu >> 23) - 112u;\n"
    "    unsigned int mant = absu & 0x7FFFFFu;\n"
    "    unsigned int m = mant >> 13;\n"
    "    unsigned int rem = mant & 0x1FFFu;\n"
    "    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) m++;\n"
    "    if (m >= 1024u) { m = 0u; exp++; }\n"
    "    if (exp >= 31u) return (unsigned short)(sign | 0x7C00u);\n"
    "    return (unsigned short)(sign | (exp << 10) | m);\n"
    "}\n"
    "#endif\n"
    "__device__ inline float k_bf16_to_f32(unsigned short h) {\n"
    "    return __uint_as_float(((unsigned int)h) << 16);\n"
    "}\n"
    "__device__ inline unsigned short k_f32_to_bf16(float f) {\n"
    "    unsigned int u = __float_as_uint(f);\n"
    "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x40u);\n"
    "    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);\n"
    "}\n"
    "__device__ inline unsigned int k_f32_to_u32_bits(float f) { return __float_as_uint(f); }\n"
    "__device__ inline float k_u32_to_f32_bits(unsigned int u) { return __uint_as_float(u); }\n"
    "#define k_fma(a, b, c) fmaf((a), (b), (c))\n"
    "#define k_ldg(p, i) __ldg((p) + (i))\n"
    /* OPT-M04：非临时流式加载与全局预取。
     * k_nt_load(p,i)：只读一次、不再复用权重的流式读路径——CUDA 用
     *   __ldcs（evict-first，不污染 L1/L2）；其余编译路径退化为普通
     *   load（语义不变，仅无缓存策略优化），调用者无需感知。
     * k_prefetch(p)：提前把全局地址拉入 L2——CUDA 用 PTX prefetch；
     *   其余路径为 no-op（文档化的可移植退化）。 */
    "#if defined(__CUDACC__)\n"
    "#define k_nt_load(p, i) __ldcs((p) + (i))\n"
    "__device__ inline void k_prefetch(const void* p) {\n"
    "    asm volatile(\"prefetch.global.L2 [%0];\" :: \"l\"(p));\n"
    "}\n"
    "#else\n"
    "#define k_nt_load(p, i) ((p)[(i)])\n"
    "__device__ inline void k_prefetch(const void* p) { (void)p; }\n"
    "#endif\n"
    "#define k_syncwarp() __syncwarp()\n"
    "#define k_threadfence() __threadfence()\n"
    "#define k_threadfence_system() __threadfence_system()\n"
    "__device__ inline unsigned long long k_clock_ns() {\n"
    "#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)\n"
    /* wall_clock64() 返回 TSC 周期数：gfx908/gfx90a 为 25 MHz（40 ns/cycle），
     * 其余 gfx9/RDNA 架构按 ROCm libhipcxx 的默认 100 MHz（10 ns/cycle）换算。 */
    "#if defined(__gfx908__) || defined(__gfx90a__)\n"
    "    return (unsigned long long)wall_clock64() * 40ull;\n"
    "#else\n"
    "    return (unsigned long long)wall_clock64() * 10ull;\n"
    "#endif\n"
    "#elif defined(__CUDACC__)\n"
    "    unsigned long long t;\n"
    "    asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t));\n"
    "    return t;\n"
    "#else\n"
    "    return 0ull;\n"
    "#endif\n"
    "}\n";

static const char* ACE_GPU_WARP_REDUCE =
    "template<typename X> __device__ inline X k_warp_reduce_sum(X v) {\n"
    "    int _ws = k_wave_size();\n"
    "    if (_ws >= 64) { X _t = k_shuffle_down(v, 32); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 16); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 8); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 4); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 2); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 1); v = v + _t; }\n"
    "    return v;\n"
    "}\n"
    "template<typename X> __device__ inline X k_warp_reduce_max(X v) {\n"
    "    int _ws = k_wave_size();\n"
    "    if (_ws >= 64) { X _t = k_shuffle_down(v, 32); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 16); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 8); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 4); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 2); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 1); if (_t > v) v = _t; }\n"
    "    return v;\n"
    "}\n"
    "template<typename X> __device__ inline X k_warp_reduce_min(X v) {\n"
    "    int _ws = k_wave_size();\n"
    "    if (_ws >= 64) { X _t = k_shuffle_down(v, 32); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 16); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 8); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 4); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 2); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 1); if (_t < v) v = _t; }\n"
    "    return v;\n"
    "}\n";

/* ---------------------------------------------------------------------------
 * 固定宽度 subgroup（warp 子组）原语（CUDA / HIP 共用；OpenCL/Vulkan 有对应实现）
 *
 * 背景：wave64 硬件（如 gfx906）的 wavefront 为 64 lane，而量化块、int8 dot、
 * 局部归约等常见算法以 32（或更小）lane 为一个逻辑子组。仅提供「按整个 wave
 * 宽度」的 k_shuffle_* / k_warp_reduce_* 时，宿主无法在可移植 ACE_KERNEL 中
 * 表达「只在 32-lane 子组内交换/归约」，只能各写一份后端专用的 intrinsic 分支。
 *
 * 调用形式（五端统一，width 为 2 的幂且 <= 硬件 wave/subgroup 宽度）：
 *   k_shuffle_w(v, lane, width)         子组内按 lane 广播
 *   k_shuffle_up_w(v, delta, width)     子组内向上移位（越界返回自身）
 *   k_shuffle_down_w(v, delta, width)   子组内向下移位（越界返回自身）
 *   k_shuffle_xor_w(v, mask, width)     子组内按 mask 异或交换
 *   k_subgroup_reduce_sum/max/min(v, width)
 *       XOR butterfly 归约，子组内每个 lane 均得到相同的子组归约结果
 *
 * 请求宽度 width > k_wave_size() 时统一退化为恒等（不做跨子组交换），
 * 保证同一份 ACE_KERNEL 在窄 lane 硬件上不会出现未定义的 shuffle 宽度。
 * CUDA 的 warp 为 32，width 上限 32；HIP 的 wave 可为 64，width 上限 64；
 * 无 subgroup 能力的后端（CPU / 无 subgroup 的 OpenCL / 软件 Vulkan）
 * k_wave_size()==1，仅 width=1 有效，所有 shuffle 恒等。
 * --------------------------------------------------------------------------- */
static const char* ACE_GPU_SUBGROUP_PREFIX =
    "#define k_shuffle_w(v, lane, w) ((w) <= k_wave_size() ? K_SHUFFLE_W((v), (lane), (w)) : (v))\n"
    "#define k_shuffle_up_w(v, d, w) ((w) <= k_wave_size() ? K_SHUFFLE_UP_W((v), (d), (w)) : (v))\n"
    "#define k_shuffle_down_w(v, d, w) ((w) <= k_wave_size() ? K_SHUFFLE_DOWN_W((v), (d), (w)) : (v))\n"
    "#define k_shuffle_xor_w(v, m, w) ((w) <= k_wave_size() ? K_SHUFFLE_XOR_W((v), (m), (w)) : (v))\n"
    "template<typename X> __device__ inline X k_subgroup_reduce_sum(X v, int w) {\n"
    "    if (w <= k_wave_size())\n"
    "        for (int o = w >> 1; o > 0; o >>= 1) v = v + k_shuffle_xor_w(v, o, w);\n"
    "    return v;\n"
    "}\n"
    "template<typename X> __device__ inline X k_subgroup_reduce_max(X v, int w) {\n"
    "    if (w <= k_wave_size())\n"
    "        for (int o = w >> 1; o > 0; o >>= 1) { X _t = k_shuffle_xor_w(v, o, w); if (_t > v) v = _t; }\n"
    "    return v;\n"
    "}\n"
    "template<typename X> __device__ inline X k_subgroup_reduce_min(X v, int w) {\n"
    "    if (w <= k_wave_size())\n"
    "        for (int o = w >> 1; o > 0; o >>= 1) { X _t = k_shuffle_xor_w(v, o, w); if (_t < v) v = _t; }\n"
    "    return v;\n"
    "}\n";

/* ---------------------------------------------------------------------------
 * 128-bit 向量访存与打包运算原语（CUDA / HIP 共用；OpenCL/Vulkan 有独立实现）
 *
 * 调用形式五端统一，全部为宏以避免 OpenCL 指针地址空间限定问题：
 *   k_vload4f(p, i, a, b, c, d)  从 ((float*)(p)) + i*4 读 4 个 float
 *   k_vstore4f(p, i, a, b, c, d) 写 4 个 float
 *   k_vload4u(p, i, a, b, c, d)  读 4 个 uint（= 16 个打包 int8）
 *   k_vstore4u(p, i, a, b, c, d) 写 4 个 uint
 *   k_vdot4_i8(...)              两个 ace_u32x4 的 16 个 int8×int8 累加
 *   k_f16x2_to_f32(h2, a, b)     解包一个 32 位字中的两个 FP16
 *   k_bf16x2_to_f32(h2, a, b)    解包一个 32 位字中的两个 BF16
 *   k_f16x2_dot(ha, hb, c)       两个打包 half2 的点积累加到 FP32 c
 *                                （CUDA/HIP 用原生 half2 指令路径，语义五端一致）
 *
 * 对齐时走原生 128-bit 向量 load/store（LDG.E.128 / STG.E.128），
 * 未对齐时退化为标量读写，保证任意子指针安全。
 * --------------------------------------------------------------------------- */
static const char* ACE_GPU_VECTOR_PREFIX =
    "#define k_vload4f(p, i, a, b, c, d) do { \\\n"
    "    const float* _vp = (const float*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long long)_vp) & 15ULL) == 0ULL) { \\\n"
    "        float4 _vv = *reinterpret_cast<const float4*>(_vp); \\\n"
    "        (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "    } else { (a) = _vp[0]; (b) = _vp[1]; (c) = _vp[2]; (d) = _vp[3]; } \\\n"
    "} while (0)\n"
    "#define k_vstore4f(p, i, a, b, c, d) do { \\\n"
    "    float* _vp = (float*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long long)_vp) & 15ULL) == 0ULL) { \\\n"
    "        float4 _vv; _vv.x = (a); _vv.y = (b); _vv.z = (c); _vv.w = (d); \\\n"
    "        *reinterpret_cast<float4*>(_vp) = _vv; \\\n"
    "    } else { _vp[0] = (a); _vp[1] = (b); _vp[2] = (c); _vp[3] = (d); } \\\n"
    "} while (0)\n"
    "#define k_vload4u(p, i, a, b, c, d) do { \\\n"
    "    const unsigned int* _vp = (const unsigned int*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long long)_vp) & 15ULL) == 0ULL) { \\\n"
    "        uint4 _vv = *reinterpret_cast<const uint4*>(_vp); \\\n"
    "        (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "    } else { (a) = _vp[0]; (b) = _vp[1]; (c) = _vp[2]; (d) = _vp[3]; } \\\n"
    "} while (0)\n"
    "#define k_vstore4u(p, i, a, b, c, d) do { \\\n"
    "    unsigned int* _vp = (unsigned int*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long long)_vp) & 15ULL) == 0ULL) { \\\n"
    "        uint4 _vv; _vv.x = (a); _vv.y = (b); _vv.z = (c); _vv.w = (d); \\\n"
    "        *reinterpret_cast<uint4*>(_vp) = _vv; \\\n"
    "    } else { _vp[0] = (a); _vp[1] = (b); _vp[2] = (c); _vp[3] = (d); } \\\n"
    "} while (0)\n"
    /* 调用方保证 16 字节对齐（如 LDS 视图/对齐缓冲）：直接生成 128-bit 访存，
     * 无运行期对齐分支，避免内层循环被 exec 掩码与屏障打断。 */
    "#define k_vload4f_a(p, i, a, b, c, d) do { \\\n"
    "    const float4 _vv = *reinterpret_cast<const float4*>((const float*)(p) + (i)*4); \\\n"
    "    (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "} while (0)\n"
    "#define k_vstore4f_a(p, i, a, b, c, d) do { \\\n"
    "    float4 _vv; _vv.x = (a); _vv.y = (b); _vv.z = (c); _vv.w = (d); \\\n"
    "    *reinterpret_cast<float4*>((float*)(p) + (i)*4) = _vv; \\\n"
    "} while (0)\n"
    "#define k_vload4u_a(p, i, a, b, c, d) do { \\\n"
    "    const uint4 _vv = *reinterpret_cast<const uint4*>((const unsigned int*)(p) + (i)*4); \\\n"
    "    (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "} while (0)\n"
    "#define k_vstore4u_a(p, i, a, b, c, d) do { \\\n"
    "    uint4 _vv; _vv.x = (a); _vv.y = (b); _vv.z = (c); _vv.w = (d); \\\n"
    "    *reinterpret_cast<uint4*>((unsigned int*)(p) + (i)*4) = _vv; \\\n"
    "} while (0)\n"
    /* OPT-O01：设备无关动态共享内存声明；CUDA/HIP 走运行时 extern __shared__，
     * 启动字节数由 ace_launch_config_t.shared_mem 给出（>48KB 自动 opt-in） */
    "#define ACE_SHARED_DYN(type, name, count) extern __shared__ __align__(16) type name[]\n"
    "#define k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3) \\\n"
    "    k_dot4_i8((a0), (b0), k_dot4_i8((a1), (b1), \\\n"
    "              k_dot4_i8((a2), (b2), k_dot4_i8((a3), (b3), 0))))\n"
    /* OPT-C12：设备无关向量访存（宽度由 ACE_VEC_WIDTH 编译期特化；
     * 对齐且完全在界内时走原生 float2/float4 64/128-bit 访存，否则逐分量回退）。 */
    "#define ACE_VEC_LOAD(p, base, n, vals) float vals[ACE_VEC_WIDTH]; do { \\\n"
    "    int _ab = (int)(base); int _an = (int)(n); \\\n"
    "    if (ACE_VEC_WIDTH == 4 && _ab + 4 <= _an && \\\n"
    "        ((((unsigned long long)((const float*)(p) + _ab)) & 15ULL) == 0ULL)) { \\\n"
    "        float4 _av = *reinterpret_cast<const float4*>((const float*)(p) + _ab); \\\n"
    "        vals[0] = _av.x; vals[1] = _av.y; vals[2] = _av.z; vals[3] = _av.w; \\\n"
    "    } else if (ACE_VEC_WIDTH == 2 && _ab + 2 <= _an && \\\n"
    "        ((((unsigned long long)((const float*)(p) + _ab)) & 7ULL) == 0ULL)) { \\\n"
    "        float2 _av = *reinterpret_cast<const float2*>((const float*)(p) + _ab); \\\n"
    "        vals[0] = _av.x; vals[1] = _av.y; \\\n"
    "    } else { \\\n"
    "        for (int _al = 0; _al < ACE_VEC_WIDTH; ++_al) \\\n"
    "            vals[_al] = (_ab + _al < _an) ? (float)((p)[_ab + _al]) : 0.0f; \\\n"
    "    } \\\n"
    "} while (0)\n"
    "#define ACE_VEC_STORE(p, base, n, vals) do { \\\n"
    "    int _ab = (int)(base); int _an = (int)(n); \\\n"
    "    if (ACE_VEC_WIDTH == 4 && _ab + 4 <= _an && \\\n"
    "        ((((unsigned long long)((float*)(p) + _ab)) & 15ULL) == 0ULL)) { \\\n"
    "        float4 _av; _av.x = vals[0]; _av.y = vals[1]; _av.z = vals[2]; _av.w = vals[3]; \\\n"
    "        *reinterpret_cast<float4*>((float*)(p) + _ab) = _av; \\\n"
    "    } else if (ACE_VEC_WIDTH == 2 && _ab + 2 <= _an && \\\n"
    "        ((((unsigned long long)((float*)(p) + _ab)) & 7ULL) == 0ULL)) { \\\n"
    "        float2 _av; _av.x = vals[0]; _av.y = vals[1]; \\\n"
    "        *reinterpret_cast<float2*>((float*)(p) + _ab) = _av; \\\n"
    "    } else { \\\n"
    "        for (int _al = 0; _al < ACE_VEC_WIDTH; ++_al) \\\n"
    "            if (_ab + _al < _an) (p)[_ab + _al] = (float)(vals[_al]); \\\n"
    "    } \\\n"
    "} while (0)\n"
    "#define k_f16x2_to_f32(h2, a, b) do { \\\n"
    "    unsigned int _h = (unsigned int)(h2); \\\n"
    "    (a) = k_f16_to_f32((unsigned short)(_h & 0xFFFFu)); \\\n"
    "    (b) = k_f16_to_f32((unsigned short)((_h >> 16) & 0xFFFFu)); \\\n"
    "} while (0)\n"
    "#define k_bf16x2_to_f32(h2, a, b) do { \\\n"
    "    unsigned int _h = (unsigned int)(h2); \\\n"
    "    (a) = k_bf16_to_f32((unsigned short)(_h & 0xFFFFu)); \\\n"
    "    (b) = k_bf16_to_f32((unsigned short)((_h >> 16) & 0xFFFFu)); \\\n"
    "} while (0)\n"
    "#if defined(__HIP__)\n"
    "__device__ inline float k_f16x2_dot(unsigned int a, unsigned int b, float c) {\n"
    "    union { unsigned int u; __half2 h; } ua, ub;\n"
    "    ua.u = a; ub.u = b;\n"
    "    return amd_mixed_dot(ua.h, ub.h, c, false);\n"
    "}\n"
    "#else\n"
    "__device__ inline float k_f16x2_dot(unsigned int a, unsigned int b, float c) {\n"
    "    union { unsigned int u; __half2 h; } ua, ub;\n"
    "    ua.u = a; ub.u = b;\n"
    "    float2 fa = __half22float2(ua.h);\n"
    "    float2 fb = __half22float2(ub.h);\n"
    "    return c + fa.x * fb.x + fa.y * fb.y;\n"
    "}\n"
    "#endif\n"
    /* 16x32x16 packed FP16 matrix tile: D[16x32] += A[16x16] * B[32x16]^T.
     * A is row-major half2 (row stride lda), B is row-major half2 (row stride ldb),
     * d holds 16 FP32 accumulators per lane in 4 m16n8 output tiles:
     *   d[j*4 + q], j=0..3 selects columns [j*8, j*8+8),
     *   q=0..3 is the mma.m16n8 C fragment layout (rows group/group+8, cols tid*2,+1).
     * All 32 lanes of a warp call together; the lane id is supplied by the device
     * via k_lane_id(), so callers never write backend-specific lane expressions.
     * CUDA sm_80+ uses mma.sync.m16n8k16; other backends use the portable
     * k_f16x2_dot fallback with the same fragment semantics. */
    "#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n"
    "__device__ inline void k_mma_f16_16x32x16(float* d, const unsigned int* a, int lda, const unsigned int* b, int ldb) {\n"
    "    const int lane = k_lane_id();\n"
    "    const int g = lane >> 2;\n"
    "    const int t = lane & 3;\n"
    "    const unsigned int a0 = a[g * lda + t];\n"
    "    const unsigned int a1 = a[(g + 8) * lda + t];\n"
    "    const unsigned int a2 = a[g * lda + t + 4];\n"
    "    const unsigned int a3 = a[(g + 8) * lda + t + 4];\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "        const unsigned int b0 = b[(j * 8 + g) * ldb + t];\n"
    "        const unsigned int b1 = b[(j * 8 + g) * ldb + t + 4];\n"
    "        asm volatile(\n"
    "            \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"\n"
    "            \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n\"\n"
    "            : \"+f\"(d[j*4+0]), \"+f\"(d[j*4+1]), \"+f\"(d[j*4+2]), \"+f\"(d[j*4+3])\n"
    "            : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
    "    }\n"
    "}\n"
    "#else\n"
    "__device__ inline void k_mma_f16_16x32x16(float* d, const unsigned int* a, int lda, const unsigned int* b, int ldb) {\n"
    "    const int lane = k_lane_id();\n"
    "    const int g = lane >> 2;\n"
    "    const int t = lane & 3;\n"
    "    const unsigned int* ar0 = a + g * lda;\n"
    "    const unsigned int* ar1 = a + (g + 8) * lda;\n"
    "    for (int j = 0; j < 4; ++j) {\n"
    "        const unsigned int* bc0 = b + (j * 8 + t * 2) * ldb;\n"
    "        const unsigned int* bc1 = b + (j * 8 + t * 2 + 1) * ldb;\n"
    "        float d0 = d[j*4+0], d1 = d[j*4+1], d2 = d[j*4+2], d3 = d[j*4+3];\n"
    "        for (int p = 0; p < 8; ++p) {\n"
    "            const unsigned int av0 = ar0[p];\n"
    "            const unsigned int av1 = ar1[p];\n"
    "            const unsigned int bv0 = bc0[p];\n"
    "            const unsigned int bv1 = bc1[p];\n"
    "            d0 = k_f16x2_dot(av0, bv0, d0);\n"
    "            d1 = k_f16x2_dot(av0, bv1, d1);\n"
    "            d2 = k_f16x2_dot(av1, bv0, d2);\n"
    "            d3 = k_f16x2_dot(av1, bv1, d3);\n"
    "        }\n"
    "        d[j*4+0] = d0; d[j*4+1] = d1; d[j*4+2] = d2; d[j*4+3] = d3;\n"
    "    }\n"
    "}\n"
    "#endif\n";

/* ---------------------------------------------------------------------------
 * OPT-M08：可移植异步全局->共享内存拷贝原语组（CUDA / HIP 共用前缀）
 *
 * 五端统一宏（数组基址 + 元素偏移，不依赖 C 指针算术）：
 *   ACE_ASYNC_COPY_BEGIN() /
 *   ACE_ASYNC_COPY(dst, dst_off, src, src_off, count) /
 *   ACE_ASYNC_COPY_COMMIT() / ACE_ASYNC_COPY_WAIT()
 *
 * 语义：工作组协同把 src[src_off .. src_off+count) 拷贝到
 * dst[dst_off .. dst_off+count)，按 LID/BSIZE 分摊字节区间。
 * CUDA sm_80+：cp.async.cg/ca.shared.global 按 16B/4B 对齐分块异步拷贝，
 *   commit_group 与 wait_group 0 形成可与其他计算重叠的拷贝组；
 *   不对齐的区间走普通共享内存写入（commit 前即完成）。
 * CUDA sm_50~75 与 HIP：无等价异步拷贝指令，退化为普通逐字节拷贝 +
 *   __syncthreads()，文档化等价退化，内核源码零分支。
 * --------------------------------------------------------------------------- */
static const char* ACE_GPU_ASYNC_COPY_PREFIX =
    "__device__ inline void k_async_copy(void* dst, int dst_off, const void* gsrc, int src_off,\n"
    "                                     int count, int elem_size) {\n"
    "    unsigned int nbytes = (unsigned int)(count) * (unsigned int)(elem_size);\n"
    "    if (nbytes == 0u) return;\n"
    "    unsigned char* d = (unsigned char*)dst + (unsigned int)dst_off * (unsigned int)elem_size;\n"
    "    const unsigned char* s = (const unsigned char*)gsrc + (unsigned int)src_off * (unsigned int)elem_size;\n"
    "    unsigned int nthreads = (unsigned int)BSIZE;\n"
    "    unsigned int chunk = ((nbytes + nthreads - 1u) / nthreads + 15u) & ~15u;\n"
    "    unsigned int begin = (unsigned int)LID * chunk;\n"
    "    unsigned int end = begin + chunk;\n"
    "    if (begin >= nbytes) return;\n"
    "    if (end > nbytes) end = nbytes;\n"
    "    unsigned int off = begin;\n"
    "#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n"
    "    unsigned int daddr = (unsigned int)__cvta_generic_to_shared((void*)d);\n"
    "    while (off + 16u <= end &&\n"
    "           ((((unsigned long long)(s + off)) & 15ULL) == 0ULL) && (((daddr + off) & 15u) == 0u)) {\n"
    "        unsigned long long gaddr = __cvta_generic_to_global((void*)(s + off));\n"
    "        asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\\n\"\n"
    "                     :: \"r\"(daddr + off), \"l\"(gaddr));\n"
    "        off += 16u;\n"
    "    }\n"
    "    while (off + 4u <= end &&\n"
    "           ((((unsigned long long)(s + off)) & 3ULL) == 0ULL) && (((daddr + off) & 3u) == 0u)) {\n"
    "        unsigned long long gaddr = __cvta_generic_to_global((void*)(s + off));\n"
    "        asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4;\\n\"\n"
    "                     :: \"r\"(daddr + off), \"l\"(gaddr));\n"
    "        off += 4u;\n"
    "    }\n"
    "#endif\n"
    "    for (; off < end; ++off) d[off] = s[off];\n"
    "}\n"
    "__device__ inline void k_async_copy_commit(void) {\n"
    "#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n"
    "    asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");\n"
    "#endif\n"
    "}\n"
    "__device__ inline void k_async_copy_wait(void) {\n"
    "#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n"
    "    asm volatile(\"cp.async.wait_group 0;\\n\" ::: \"memory\");\n"
    "#endif\n"
    "    __syncthreads();\n"
    "}\n"
    "#define ACE_ASYNC_COPY_BEGIN() do { } while (0)\n"
    "#define ACE_ASYNC_COPY(dst, dst_off, src, src_off, count) \\\n"
    "    k_async_copy((dst), (dst_off), (src), (src_off), (count), (int)sizeof(*(dst)))\n"
    "#define ACE_ASYNC_COPY_COMMIT() k_async_copy_commit()\n"
    "#define ACE_ASYNC_COPY_WAIT() k_async_copy_wait()\n";

#endif /* ACE_GPU_PRIMITIVES_H */
