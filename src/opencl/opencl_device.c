/**
 * @file opencl_device.c
 * @brief OpenCL backend device management
 */
#include "opencl_backend.h"

#ifdef OPENCL_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef CL_DEVICE_SUB_GROUP_SIZES_INTEL
#define CL_DEVICE_SUB_GROUP_SIZES_INTEL 0x4108
#endif
#ifndef CL_DEVICE_MAX_NUM_SUB_GROUPS
#define CL_DEVICE_MAX_NUM_SUB_GROUPS 0x1055
#endif
#ifndef CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV
#define CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV 0x4000
#endif
#ifndef CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV
#define CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV 0x4001
#endif
#ifndef CL_DEVICE_WARP_SIZE_NV
#define CL_DEVICE_WARP_SIZE_NV 0x4003
#endif
#ifndef CL_DEVICE_WAVEFRONT_WIDTH_AMD
#define CL_DEVICE_WAVEFRONT_WIDTH_AMD 0x4043
#endif
#ifndef CL_DEVICE_LOCAL_MEM_SIZE_PER_COMPUTE_UNIT_AMD
#define CL_DEVICE_LOCAL_MEM_SIZE_PER_COMPUTE_UNIT_AMD 0x4047
#endif
#ifndef CL_DEVICE_GFXIP_MAJOR_AMD
#define CL_DEVICE_GFXIP_MAJOR_AMD 0x404A
#endif
#ifndef CL_DEVICE_GFXIP_MINOR_AMD
#define CL_DEVICE_GFXIP_MINOR_AMD 0x404B
#endif

cl_platform_id g_opencl_platform;

/* 与 opencl_type_utils.c 中的 use_subgroups 判定保持一致 */
int ocl_use_subgroups(const ocl_device_t* dev) {
    if (!dev) return 0;
    return dev->subgroup_ok != 0;
}

/* OPT-A09：子组正确性自检微探针（设备无关的内部校准，无调用方开关）。
 * 部分驱动（如 Intel UHD 630）声明 cl_khr_subgroups 但 builtin 结果错误或
 * 编译崩溃，另一些设备声明了却需要显式开启；这里在首次获取设备时编译并
 * 运行一个极小的内核——故意使用 native 子组路径实际依赖的那组内建
 * （sub_group_get_size / get_sub_group_local_id / sub_group_shuffle /
 * sub_group_ballot），与宿主按子组划分计算的标量结果逐元素比对：
 *   - 通过：自动启用 native 子组，并以探测到的真实宽度更新 subgroup_size；
 *   - 编译/运行失败或结果不符：保守回退到 workgroup 模拟（wave=1），语义
 *     仍正确，不会让损坏的驱动影响数值。
 * 环境变量仅作调试/回归覆盖：ACE_OCL_SUBGROUPS=0 强制关闭并跳过探针；
 * 非 0 强制启用（跳过探针，保留旧行为）。 */
static const char* OCL_SG_PROBE_SRC =
    "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
    "typedef unsigned long ace_u64;\n"
    "__kernel void ace_sg_probe(__global int* out) {\n"
    "  int lid = (int)get_local_id(0);\n"
    "  int sgl = (int)get_sub_group_local_id();\n"
    "  int s = (int)sub_group_get_size(max_size_t(1));\n"
    "  int v = lid * 3 + 1;\n"
    "  int sh = sub_group_shuffle(v, 0);\n"
    "  ace_u64 mask = (ace_u64)sub_group_ballot(1);\n"
    "  out[lid * 6 + 0] = s;\n"
    "  out[lid * 6 + 1] = sgl;\n"
    "  out[lid * 6 + 2] = sh;\n"
    "  out[lid * 6 + 3] = (int)(mask & 0xffffffffull);\n"
    "  out[lid * 6 + 4] = (int)(mask >> 32);\n"
    "  out[lid * 6 + 5] = v;\n"
    "}\n";

static int ocl_calibrate_subgroups(ocl_device_t* d) {
    d->subgroup_ok = 0;
    const char* env = getenv("ACE_OCL_SUBGROUPS");
    if (!d->dtype_table.exts.has_subgroups) return 0;
    if (env) {
        d->subgroup_ok = (env[0] != '0') ? 1 : 0;
        return d->subgroup_ok;
    }
    if (!d->context || !d->queue) return 0;

    size_t local = (size_t)(d->subgroup_size > 1 ? d->subgroup_size : 32);
    if (d->max_threads > 0 && local > (size_t)d->max_threads) local = (size_t)d->max_threads;
    if (local < 2) return 0;
    size_t global = local * 2;
    const size_t nints = global * 6;
    const size_t nbytes = nints * sizeof(int);

    cl_int err = CL_SUCCESS;
    cl_program prog = clCreateProgramWithSource(d->context, 1, &OCL_SG_PROBE_SRC, NULL, &err);
    if (err != CL_SUCCESS || !prog) return 0;

    cl_int berr = clBuildProgram(prog, 1, &d->device, "", NULL, NULL);
    if (berr != CL_SUCCESS) {
        /* 某些实现要求显式 OpenCL 2.0 标准才开放子组内建 */
        berr = clBuildProgram(prog, 1, &d->device, "-cl-std=CL2.0", NULL, NULL);
    }
    if (berr != CL_SUCCESS) { clReleaseProgram(prog); return 0; }

    cl_kernel k = clCreateKernel(prog, "ace_sg_probe", &err);
    if (err != CL_SUCCESS || !k) { clReleaseProgram(prog); return 0; }

    cl_mem buf = clCreateBuffer(d->context, CL_MEM_READ_WRITE, nbytes, NULL, &err);
    int ok = 0;
    if (err == CL_SUCCESS && buf) {
        err = clSetKernelArg(k, 0, sizeof(cl_mem), &buf);
        if (err == CL_SUCCESS) {
            err = clEnqueueNDRangeKernel(d->queue, k, 1, NULL, &global, &local, 0, NULL, NULL);
        }
        if (err == CL_SUCCESS) err = clFinish(d->queue);
        int* out = (int*)malloc(nbytes);
        if (err == CL_SUCCESS && out) {
            err = clEnqueueReadBuffer(d->queue, buf, CL_TRUE, 0, nbytes, out, 0, NULL, NULL);
        }
        if (err == CL_SUCCESS && out) {
            int S = out[0];
            if (S >= 2 && (size_t)S <= local && (local % (size_t)S) == 0) {
                ok = 1;
                for (size_t g = 0; g < 2 && ok; g++) {
                    for (size_t i = 0; i < local && ok; i++) {
                        size_t idx = g * local + i;
                        size_t chunk = (i / (size_t)S) * (size_t)S;
                        int first = (int)(chunk * 3 + 1);
                        unsigned int exp_lo, exp_hi;
                        if (S >= 64) { exp_lo = 0xffffffffu; exp_hi = 0xffffffffu; }
                        else if (S == 32) { exp_lo = 0xffffffffu; exp_hi = 0; }
                        else { exp_lo = (1u << S) - 1u; exp_hi = 0; }
                        /* 64 宽子组的高 32 位 ballot 允许实现只返回低 32 位 */
                        int hi_ok = (S >= 64) ? 1
                                              : ((unsigned int)out[idx * 6 + 4] == exp_hi);
                        if (out[idx * 6 + 0] != S ||
                            out[idx * 6 + 1] != (int)(i % (size_t)S) ||
                            out[idx * 6 + 2] != first ||
                            (unsigned int)out[idx * 6 + 3] != exp_lo ||
                            !hi_ok ||
                            out[idx * 6 + 5] != (int)(idx * 3 + 1)) {
                            ok = 0;
                        }
                    }
                }
                if (ok) d->subgroup_size = S;
            }
        }
        free(out);
    }
    if (buf) clReleaseMemObject(buf);
    clReleaseKernel(k);
    clReleaseProgram(prog);
    d->subgroup_ok = ok;
    return ok;
}

int ocl_effective_warp_size(const ocl_device_t* dev) {
    if (!dev) return 1;
    if (!ocl_use_subgroups(dev)) return 1;
    return dev->subgroup_size > 0 ? dev->subgroup_size : 32;
}

/* 检查设备扩展支持 */
static void check_device_extensions(cl_device_id device, ocl_device_extensions_t* exts) {
    char extensions[2048] = "";
    clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof(extensions), extensions, NULL);

    /* FP16/BF16/FP64 支持检测 */
    exts->has_fp16 = (strstr(extensions, "cl_khr_fp16") != NULL);
    exts->has_fp64 = (strstr(extensions, "cl_khr_fp64") != NULL);
    
    /* INT64: OpenCL 1.0+ 都支持 */
    exts->has_int64 = 1;
    
    /* INT8/INT16: 通过扩展检测 */
    exts->has_int8 = (strstr(extensions, "cl_khr_int8") != NULL);
    exts->has_int16 = (strstr(extensions, "cl_khr_int16") != NULL);
    
    /* 8/16 位存储支持 */
    exts->has_8bit_storage = (strstr(extensions, "cl_khr_8bit_storage") != NULL);
    exts->has_16bit_storage = (strstr(extensions, "cl_khr_16bit_storage") != NULL);

    /* subgroup（warp）支持：cl_khr_subgroups 或 OpenCL 2.0+ 内建子组 */
    exts->has_subgroups = (strstr(extensions, "cl_khr_subgroups") != NULL);

    /* int8 点积指令（OPT-T04 能力位输入） */
    exts->has_dot_product = (strstr(extensions, "cl_khr_integer_dot_product") != NULL);

    printf("[OpenCL] Device extensions: FP16=%s, FP64=%s, INT64=%s, INT8=%s, INT16=%s, SUBGROUPS=%s\n",
           exts->has_fp16 ? "YES" : "NO",
           exts->has_fp64 ? "YES" : "NO",
           exts->has_int64 ? "YES" : "NO",
           exts->has_int8 ? "YES" : "NO",
           exts->has_int16 ? "YES" : "NO",
           exts->has_subgroups ? "YES" : "NO");
}

ace_error_t ocl_init(ace_backend_info_t* info) {
    (void)info;
    cl_uint num_platforms;
    if (clGetPlatformIDs(1, &g_opencl_platform, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        printf("[OpenCL] No platforms found\n");
        return ACE_ERROR_BACKEND;
    }

    char name[128];
    clGetPlatformInfo(g_opencl_platform, CL_PLATFORM_NAME, sizeof(name), name, NULL);
    printf("[OpenCL] Backend initialized (platform: %s)\n", name);
    return ACE_OK;
}

void ocl_shutdown(ace_backend_info_t* info) {
    (void)info;
    /* OpenCL cleanup is automatic */
}

ace_error_t ocl_device_count(int* count) {
    cl_uint num = 0;
    cl_int err = clGetDeviceIDs(g_opencl_platform, CL_DEVICE_TYPE_GPU, 0, NULL, &num);
    if (err != CL_SUCCESS || num == 0) {
        err = clGetDeviceIDs(g_opencl_platform, CL_DEVICE_TYPE_CPU, 0, NULL, &num);
        if (err != CL_SUCCESS) num = 0;
    }
    *count = num;
    return ACE_OK;
}

ace_error_t ocl_device_get(int idx, void** dev) {
    cl_device_id devices[16];
    cl_uint num;

    cl_int err = clGetDeviceIDs(g_opencl_platform, CL_DEVICE_TYPE_GPU, 16, devices, &num);
    if (err != CL_SUCCESS || idx >= (int)num) {
        err = clGetDeviceIDs(g_opencl_platform, CL_DEVICE_TYPE_CPU, 16, devices, &num);
        if (err != CL_SUCCESS || idx >= (int)num) {
            return ACE_ERROR_DEVICE;
        }
    }

    ocl_device_t* d = (ocl_device_t*)calloc(1, sizeof(*d));
    d->device = devices[idx];

    clGetDeviceInfo(d->device, CL_DEVICE_NAME, sizeof(d->name), d->name, NULL);
    clGetDeviceInfo(d->device, CL_DEVICE_VENDOR, sizeof(d->vendor), d->vendor, NULL);

    /* 厂商属性扩展（可选，仅驱动实际支持时采用查询值）：
     *  - NVIDIA cl_nv_device_attribute_query：计算能力 -> sm_<MM>，wave 宽度；
     *  - AMD cl_amd_device_attribute_query：GFXIP 主/次版本、wavefront 宽度、
     *    每 CU 本地内存（用于多工作组共享内存预算）。
     * 未支持的标准 OpenCL 不暴露微架构/每 CU 线程上限，保持 0=未知，
     * 由核心层按保守回退处理，不臆造硬件事实。 */
    unsigned int vendor_wave = 0;
    cl_device_type dev_type = 0;
    clGetDeviceInfo(d->device, CL_DEVICE_TYPE, sizeof(dev_type), &dev_type, NULL);
    int is_cpu_dev = (dev_type & CL_DEVICE_TYPE_CPU) ? 1 : 0;
    d->max_shared_memory_per_cu = 0;
    d->max_threads_per_cu = 0;
    {
        cl_uint cc_major = 0, cc_minor = 0;
        if (clGetDeviceInfo(d->device, CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV,
                            sizeof(cc_major), &cc_major, NULL) == CL_SUCCESS &&
            clGetDeviceInfo(d->device, CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV,
                            sizeof(cc_minor), &cc_minor, NULL) == CL_SUCCESS) {
            d->compute_major = (int)cc_major;
            d->compute_minor = (int)cc_minor;
            snprintf(d->arch, sizeof(d->arch), "sm_%d%d",
                     d->compute_major, d->compute_minor);
        }
        cl_uint nv_warp = 0;
        if (clGetDeviceInfo(d->device, CL_DEVICE_WARP_SIZE_NV,
                            sizeof(nv_warp), &nv_warp, NULL) == CL_SUCCESS && nv_warp > 0) {
            vendor_wave = nv_warp;
        }
        cl_ulong local_cu = 0;
        if (clGetDeviceInfo(d->device, CL_DEVICE_LOCAL_MEM_SIZE_PER_COMPUTE_UNIT_AMD,
                            sizeof(local_cu), &local_cu, NULL) == CL_SUCCESS && local_cu > 0) {
            d->max_shared_memory_per_cu = (size_t)local_cu;
        }
        cl_uint amd_wave = 0;
        if (clGetDeviceInfo(d->device, CL_DEVICE_WAVEFRONT_WIDTH_AMD,
                            sizeof(amd_wave), &amd_wave, NULL) == CL_SUCCESS && amd_wave > 0) {
            if (vendor_wave == 0) vendor_wave = amd_wave;
        }
        cl_uint gfx_major = 0, gfx_minor = 0;
        if (clGetDeviceInfo(d->device, CL_DEVICE_GFXIP_MAJOR_AMD,
                            sizeof(gfx_major), &gfx_major, NULL) == CL_SUCCESS &&
            clGetDeviceInfo(d->device, CL_DEVICE_GFXIP_MINOR_AMD,
                            sizeof(gfx_minor), &gfx_minor, NULL) == CL_SUCCESS &&
            gfx_major > 0) {
            /* 扩展只给主/次版本（无 stepping）：按 gfx<major><minor> 记录
             * 设备族标识，分层映射对其保持保守归类。 */
            if (gfx_minor < 10)
                snprintf(d->arch, sizeof(d->arch), "gfx%d%u", (int)gfx_major, (unsigned)gfx_minor);
            else
                snprintf(d->arch, sizeof(d->arch), "gfx%d_%u", (int)gfx_major, (unsigned)gfx_minor);
        }
        if (!d->arch[0]) {
            /* 规范架构标识（OPT-C04）：无厂商扩展时按设备类型给出通用标识 */
            if (is_cpu_dev) strcpy(d->arch, "cpu");
            else strcpy(d->arch, "opencl");
        }
    }

    cl_ulong mem;
    clGetDeviceInfo(d->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, NULL);
    d->total_mem = mem;

    cl_uint cu;
    clGetDeviceInfo(d->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    d->compute_units = cu;

    size_t wg;
    clGetDeviceInfo(d->device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wg), &wg, NULL);
    d->max_threads = (int)wg;

    cl_ulong local_mem = 0;
    clGetDeviceInfo(d->device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(local_mem), &local_mem, NULL);
    d->max_shared_memory = (size_t)local_mem;

    cl_uint mhz = 0;
    if (clGetDeviceInfo(d->device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL) == CL_SUCCESS)
        d->clock_rate_khz = (int)mhz * 1000;

    d->context = clCreateContext(NULL, 1, &d->device, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        free(d);
        return ACE_ERROR_DEVICE;
    }

    /* 默认队列不启用 profiling：部分 OpenCL 运行时（如 Intel CPU）在带
     * CL_QUEUE_PROFILING_ENABLE 的队列上每次 clFinish 都有显著额外开销；
     * 需要设备侧计时时使用 ace_stream_create 创建的 profiling 流与事件。 */
    {
        cl_command_queue q = NULL;
#ifdef CL_VERSION_2_0
        cl_queue_properties qprops[] = { CL_QUEUE_PROPERTIES, 0, 0 };
        q = clCreateCommandQueueWithProperties(d->context, d->device, qprops, &err);
#endif
        if (!q || err != CL_SUCCESS) {
            /* 回退到 OpenCL 1.2 API 以兼容仅支持 1.2 的驱动 */
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
            q = clCreateCommandQueue(d->context, d->device, 0, &err);
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
        }
        if (err != CL_SUCCESS || !q) {
            if (q) clReleaseCommandQueue(q);
            clReleaseContext(d->context);
            free(d);
            return ACE_ERROR_DEVICE;
        }
        d->queue = q;
    }

    /* 检查设备扩展支持并初始化类型表 */
    ocl_device_extensions_t exts;
    check_device_extensions(d->device, &exts);
    ocl_dtype_table_init(&d->dtype_table, &exts);

    /* 子组宽度：优先查询厂商扩展给出的可选宽度集合（取最大值），
     * 无扩展查询但声明支持子组时按厂商 wave 宽度/常见 32 处理；
     * 不支持子组时为 1。 */
    d->subgroup_size = exts.has_subgroups
                           ? (vendor_wave > 0 ? (int)vendor_wave : 32) : 1;
    if (exts.has_subgroups) {
        size_t sizes[16];
        size_t ret = 0;
        if (clGetDeviceInfo(d->device, CL_DEVICE_SUB_GROUP_SIZES_INTEL,
                            sizeof(sizes), sizes, &ret) == CL_SUCCESS &&
            ret >= sizeof(size_t)) {
            size_t n = ret / sizeof(size_t);
            size_t best = 0;
            for (size_t i = 0; i < n; i++) {
                if (sizes[i] > best && sizes[i] <= 128) best = sizes[i];
            }
            if (best > 0) d->subgroup_size = (int)best;
        }
    }

    /* OPT-A09：子组正确性自检（设备首次获取时一次；失败保守回退 wave=1） */
    ocl_calibrate_subgroups(d);

    /* 初始化内核缓存与设参锁 */
    memset(&d->kernel_cache, 0, sizeof(d->kernel_cache));
    OCL_MUTEX_INIT(d->arg_mutex);

    *dev = d;
    return ACE_OK;
}

void ocl_device_release(void* dev) {
    ocl_device_t* d = (ocl_device_t*)dev;
    if (d) {
        /* 释放内核缓存 */
        for (int i = 0; i < KERNEL_CACHE_SIZE; i++) {
            ocl_kernel_t* k = d->kernel_cache.buckets[i];
            while (k) {
                ocl_kernel_t* next = k->next;
                if (k->kernel) clReleaseKernel(k->kernel);
                if (k->program) clReleaseProgram(k->program);
                free(k->name);
                free(k);
                k = next;
            }
        }
        OCL_MUTEX_DESTROY(d->arg_mutex);
        if (d->queue) clReleaseCommandQueue(d->queue);
        if (d->context) clReleaseContext(d->context);
        free(d);
    }
}

ace_error_t ocl_device_props(void* dev, void* props) {
    ocl_device_t* d = (ocl_device_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    if (!d || !p) return ACE_ERROR_DEVICE;

    memset(p, 0, sizeof(*p));
    p->type = (ace_device_type_t)ACE_BACKEND_DEVICE_OPENCL;
    strncpy(p->name, d->name, sizeof(p->name) - 1);
    strncpy(p->vendor, d->vendor[0] ? d->vendor : "OpenCL", sizeof(p->vendor) - 1);
    strcpy(p->arch, d->arch);
    p->total_memory = d->total_mem;
    p->max_threads = d->max_threads;
    p->compute_units = d->compute_units;
    p->max_shared_memory = d->max_shared_memory;
    p->max_shared_memory_optin = d->max_shared_memory;
    p->max_shared_memory_per_cu = d->max_shared_memory_per_cu > 0
                                      ? d->max_shared_memory_per_cu
                                      : d->max_shared_memory;
    p->max_threads_per_cu = d->max_threads_per_cu;
    p->compute_major = d->compute_major;
    p->compute_minor = d->compute_minor;
    p->warp_size = (size_t)ocl_effective_warp_size(d);
    p->clock_rate_khz = d->clock_rate_khz;
    /* 能力位掩码（OPT-T04）：由设备扩展探测得出，未探测=0 */
    {
        uint64_t caps = 0;
        if (d->dtype_table.exts.has_fp16) caps |= ACE_DEVICE_CAP_NATIVE_F16;
        if (d->dtype_table.exts.has_dot_product) caps |= ACE_DEVICE_CAP_DP4A;
        p->capabilities = caps;
    }
    cl_bool unified = CL_FALSE;
    if (clGetDeviceInfo(d->device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL) == CL_SUCCESS)
        p->integrated = unified ? 1 : 0;
    cl_ulong cache = 0;
    if (clGetDeviceInfo(d->device, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof(cache), &cache, NULL) == CL_SUCCESS)
        p->l2_cache_size = (size_t)cache;
    return ACE_OK;
}

#endif /* OPENCL_AVAILABLE */
