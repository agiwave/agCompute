/**
 * @file vulkan_kernel.c
 * @brief Vulkan backend kernel compilation and execution
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef SHADERC_AVAILABLE

static int ace_debug_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = getenv("ACE_DEBUG");
        enabled = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return enabled;
}

static ace_error_t compile_spirv(const char* glsl_src, uint32_t** spirv_out,
                                 size_t* spirv_size_out, const ace_kernel_def_t* def) {
    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    if (!compiler) {
        return ACE_ERROR_COMPILE;
    }

    /* 使用 compile options 显式指定 SPIR-V 1.3 / Vulkan 1.1 目标：
     * subgroup 原语（GL_KHR_shader_subgroup_*）与 GL_EXT_shader_atomic_float
     * 都要求 SPIR-V >= 1.3，默认目标（1.0）会编译失败。 */
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    if (options) {
        shaderc_compile_options_set_target_env(options,
                                               shaderc_target_env_vulkan,
                                               shaderc_env_version_vulkan_1_1);
        /* 每核编译配置：优化级别 + tile/unroll 宏（fast-math 通过宏间接体现） */
        if (def && def->config) {
            const ace_compile_config_t* cc = (const ace_compile_config_t*)def->config;
            char def_buf[128];
            if (cc->fast_math) {
                shaderc_compile_options_set_optimization_level(options,
                                                               shaderc_optimization_level_performance);
            }
            if (cc->unroll > 0) {
                snprintf(def_buf, sizeof(def_buf), "%d", cc->unroll);
                shaderc_compile_options_add_macro_definition(
                    options, "ACE_UNROLL", strlen("ACE_UNROLL"),
                    def_buf, strlen(def_buf));
            }
            if (cc->tile_size > 0) {
                snprintf(def_buf, sizeof(def_buf), "%d", cc->tile_size);
                shaderc_compile_options_add_macro_definition(
                    options, "ACE_TILE", strlen("ACE_TILE"),
                    def_buf, strlen(def_buf));
            }
            if (cc->vector_width > 0) {
                snprintf(def_buf, sizeof(def_buf), "%d", cc->vector_width);
                shaderc_compile_options_add_macro_definition(
                    options, "ACE_VEC_WIDTH", strlen("ACE_VEC_WIDTH"),
                    def_buf, strlen(def_buf));
            }
        }
        if (def && def->shared_mem > 0) {
            char smem_buf[64];
            snprintf(smem_buf, sizeof(smem_buf), "%zu", def->shared_mem / 4);
            shaderc_compile_options_add_macro_definition(
                options, "ACE_DYN_SHARED_ELEMS", strlen("ACE_DYN_SHARED_ELEMS"),
                smem_buf, strlen(smem_buf));
        }
    }

    shaderc_compilation_result_t result = shaderc_compile_into_spv(
        compiler,
        glsl_src, strlen(glsl_src),
        shaderc_compute_shader,
        "main",
        "main",
        options
    );

    if (options) shaderc_compile_options_release(options);
    shaderc_compiler_release(compiler);

    if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
        printf("[Vulkan] Shader compilation error:\n%s\n", shaderc_result_get_error_message(result));
        /* 编译失败时把展开后的 GLSL 落盘，便于对照 shaderc 报告的行列定位。
         * 生成的内核是单行 main()，行号只指向宏展开处，没有源码就无从下手。 */
        const char* dump_path = getenv("ACE_DUMP_GLSL_ON_ERROR");
        if (dump_path && *dump_path) {
            FILE* f = fopen(dump_path, "w");
            if (f) {
                fwrite(glsl_src, 1, strlen(glsl_src), f);
                fclose(f);
                printf("[Vulkan] Expanded GLSL written to %s\n", dump_path);
            }
        }
        shaderc_result_release(result);
        return ACE_ERROR_COMPILE;
    }

    *spirv_size_out = shaderc_result_get_length(result);
    *spirv_out = (uint32_t*)malloc(*spirv_size_out);
    memcpy(*spirv_out, shaderc_result_get_bytes(result), *spirv_size_out);

    shaderc_result_release(result);
    return ACE_OK;
}

#endif /* SHADERC_AVAILABLE */

/* 编译着色器模块：工作组大小在 vk_translate_to_glsl 中写入 GLSL 的
 * local_size 限定符，而不是通过 specialization constants 传入。
 *
 * 原因：glslang/shaderc 对 local_size_*_id 生成的 SPIR-V 带 SpecConstant，
 * 执行模式却是固定的 LocalSize 1 1 1；即使手工修正成 LocalSizeId，RADV
 * 在应用 specialization 创建管线时仍会段错误。编译期固定工作组大小也
 * 与其他后端（CUDA/HIP/OpenCL）的语义一致。 */
static ace_error_t build_shader_module(vk_device_internal_t* d,
                                        ace_kernel_def_t* kernel_def,
                                        const uint32_t block[3],
                                        int* n_buffers, int* n_scalars,
                                        VkShaderModule* shader_out) {
    ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
    ace_dtype_t dtype2 = (ace_dtype_t)kernel_def->dtype2;
    char* glsl_src = vk_translate_to_glsl(d, kernel_def->name, kernel_def->src, dtype, dtype2,
                                          block, n_buffers, n_scalars);

    /* 可选调试输出：与 CUDA/OpenCL 一致，仅在 ACE_DEBUG_KERNEL 开启时打印 */
    {
        static int debug_enabled = -1;
        if (debug_enabled < 0) {
            const char* e = getenv("ACE_DEBUG_KERNEL");
            debug_enabled = (e && e[0] && e[0] != '0') ? 1 : 0;
        }
        if (debug_enabled) {
            printf("[Vulkan] Generated GLSL for %s (dtype=%d):\n---\n%s\n---\n",
                   kernel_def->name, dtype, glsl_src);
        }
    }

    uint32_t* spirv = NULL;
    size_t spirv_size = 0;
#ifdef SHADERC_AVAILABLE
    /* OPT-C11：跨进程 SPIR-V 缓存。键含最终 GLSL（内含设备前奏/类型/工作组
     * 大小）、编译配置宏、动态共享字节数（决定 ACE_DYN_SHARED_ELEMS 宏值，
     * 但源码文本里只有宏名）、设备名/厂商/设备号/驱动版本与框架版本；命中
     * 直接创建 Shader Module，省去 shaderc 编译。损坏/不兼容由重新编译兜底。 */
    ace_cache_hash_t ckey;
    ace_cache_hash_init(&ckey);
    ace_cache_hash_update_str(&ckey, "vulkan.spv");
    ace_cache_hash_update_str(&ckey, ACE_VERSION);
    ace_cache_hash_update_str(&ckey, d->dev->props.deviceName);
    ace_cache_hash_update_u64(&ckey, (unsigned long long)d->dev->props.vendorID);
    ace_cache_hash_update_u64(&ckey, (unsigned long long)d->dev->props.deviceID);
    ace_cache_hash_update_u64(&ckey, (unsigned long long)d->dev->props.driverVersion);
    ace_cache_hash_update_u64(&ckey, (unsigned long long)d->dev->props.apiVersion);
    if (kernel_def->config) {
        const ace_compile_config_t* cc = (const ace_compile_config_t*)kernel_def->config;
        ace_cache_hash_update_u64(&ckey, (unsigned long long)cc->fast_math);
        ace_cache_hash_update_u64(&ckey, (unsigned long long)cc->unroll);
        ace_cache_hash_update_u64(&ckey, (unsigned long long)cc->tile_size);
    }
    ace_cache_hash_update_u64(&ckey, (unsigned long long)kernel_def->shared_mem);
    ace_cache_hash_update_str(&ckey, glsl_src);

    void* cached_spv = NULL;
    size_t cached_len = 0;
    if (ace_cache_get("vulkan.spv", &ckey, &cached_spv, &cached_len) &&
        cached_spv && cached_len >= 4 && (cached_len % 4) == 0) {
        spirv = (uint32_t*)cached_spv;
        spirv_size = cached_len;
        if (spirv[0] != 0x07230203) {
            free(spirv);
            spirv = NULL;
            spirv_size = 0;
        }
    }
    if (!spirv) {
        ace_error_t err = compile_spirv(glsl_src, &spirv, &spirv_size, kernel_def);
        if (err != ACE_OK) {
            free(glsl_src);
            return ACE_ERROR_COMPILE;
        }
        ace_cache_put("vulkan.spv", &ckey, spirv, spirv_size);
    }

    /* 保存 SPIR-V 到文件用于调试 */
    /*
    FILE* f = fopen("/tmp/test.spv", "wb");
    if (f) {
        fwrite(spirv, 1, spirv_size, f);
        fclose(f);
    }
    */
#else
    (void)spirv;
    (void)spirv_size;
    free(glsl_src);
    return ACE_ERROR_COMPILE;
#endif

    if (spirv_size < 4 || spirv[0] != 0x07230203) {
        printf("[Vulkan] Invalid SPIR-V magic number: 0x%08x\n", spirv[0]);
        free(spirv);
        free(glsl_src);
        return ACE_ERROR_COMPILE;
    }

    VkShaderModuleCreateInfo sm_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv_size,
        .pCode = spirv
    };
    VkResult result = vkCreateShaderModule(d->dev->device, &sm_info, NULL, shader_out);
    free(spirv);
    free(glsl_src);
    return result == VK_SUCCESS ? ACE_OK : ACE_ERROR_COMPILE;
}

/* 计算管线不含 specialization：工作组大小固定在着色器里。 */
static ace_error_t create_pipeline_object(vk_device_internal_t* d, vk_cached_kernel_t* k) {
    VkPipelineShaderStageCreateInfo stage_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = k->shader,
        .pName = "main"
    };
    VkComputePipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage_info,
        .layout = k->layout
    };
    VkPipeline new_pipeline = VK_NULL_HANDLE;
    VkResult pres = vkCreateComputePipelines(d->dev->device, VK_NULL_HANDLE, 1,
                                             &pipeline_info, NULL, &new_pipeline);
    if (pres != VK_SUCCESS) {
        if (ace_debug_enabled()) {
            printf("[Vulkan] vkCreateComputePipelines failed: VkResult=%d\n", (int)pres);
        }
        return ACE_ERROR_COMPILE;
    }
    if (k->pipeline) vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
    k->pipeline = new_pipeline;
    return ACE_OK;
}

/* 同一内核切换工作组大小时重新编译着色器并替换管线。 */
static ace_error_t rebuild_kernel_for_block(vk_device_internal_t* d,
                                             vk_cached_kernel_t* k,
                                             ace_kernel_def_t* kernel_def,
                                             const uint32_t block[3]) {
    int n_buffers = 0, n_scalars = 0;
    VkShaderModule new_shader = VK_NULL_HANDLE;
    if (build_shader_module(d, kernel_def, block, &n_buffers, &n_scalars, &new_shader) != ACE_OK)
        return ACE_ERROR_COMPILE;

    VkPipelineShaderStageCreateInfo stage_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = new_shader,
        .pName = "main"
    };
    VkComputePipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage_info,
        .layout = k->layout
    };
    VkPipeline new_pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(d->dev->device, VK_NULL_HANDLE, 1,
                                 &pipeline_info, NULL, &new_pipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(d->dev->device, new_shader, NULL);
        return ACE_ERROR_COMPILE;
    }

    vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
    vkDestroyShaderModule(d->dev->device, k->shader, NULL);
    k->shader = new_shader;
    k->pipeline = new_pipeline;
    k->n_buffers = n_buffers;
    k->n_scalars = n_scalars;
    k->block[0] = block[0] ? block[0] : 1u;
    k->block[1] = block[1] ? block[1] : 1u;
    k->block[2] = block[2] ? block[2] : 1u;
    k->desc_valid = 0;  /* 管线重建后描述符集需重新写入 */
    return ACE_OK;
}

/* 将非 buffer 标量/结构体参数按 GLSL push constant 对齐规则打包。
 * sizes[i] > 0 表示按值传入的参数，长度由宿主给出（支持结构体）；sizes[i] == 0 为 buffer。 */
static size_t vk_pack_scalar_args(void** args, const size_t* sizes, int n, int max_scalars,
                                  uint8_t* out, size_t out_cap) {
    size_t used = 0;
    int scalar_idx = 0;
    for (int i = 0; i < n && scalar_idx < max_scalars; i++) {
        if (sizes[i] == 0) continue;
        size_t sz = sizes[i];
        size_t align = (sz > 4 && (sz % 8) == 0) ? 8 : 4;
        used = (used + align - 1) & ~(align - 1);
        size_t copy = sz;
        if (copy == 2) copy = 2;
        if (copy <= 4 && copy < 4) {
            if (out && used + 4 <= out_cap) {
                memset(out + used, 0, 4);
                memcpy(out + used, args[i], copy);
            }
            used += 4;
        } else {
            if (out && used + copy <= out_cap)
                memcpy(out + used, args[i], copy);
            used += copy;
            size_t pad = (used + 3) & ~(size_t)3;
            if (out && pad <= out_cap && pad > used) memset(out + used, 0, pad - used);
            used = pad;
        }
        scalar_idx++;
    }
    return used;
}

static ace_error_t create_pipeline(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                                    int* n_buffers, int* n_scalars, const uint32_t block[3],
                                    void** args, const size_t* sizes, int n_args) {
    if (d->kernel_count >= MAX_CACHED_KERNELS) return ACE_ERROR_COMPILE;

    vk_cached_kernel_t* k = &d->kernels[d->kernel_count];
    k->id = ace_kernel_cache_key(kernel_def);
    k->name = strdup(kernel_def->name);
    k->src = strdup(kernel_def->src);

    /* 翻译 GLSL、编译 SPIR-V 并创建 Shader Module；工作组大小编入着色器 */
    VkResult result;
    ace_error_t shader_err = build_shader_module(d, kernel_def, block,
                                                  n_buffers, n_scalars, &k->shader);
    if (shader_err != ACE_OK) {
        free(k->name);
        free(k->src);
        return shader_err;
    }
    k->n_buffers = *n_buffers;
    k->n_scalars = *n_scalars;
    k->block[0] = block[0] ? block[0] : 1u;
    k->block[1] = block[1] ? block[1] : 1u;
    k->block[2] = block[2] ? block[2] : 1u;

    /* 创建 Descriptor Set Layout */
    VkDescriptorSetLayoutBinding bindings[8];
    int binding_count = 0;
    for (int i = 0; i < *n_buffers && i < 8; i++) {
        bindings[binding_count].binding = i;
        bindings[binding_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[binding_count].descriptorCount = 1;
        bindings[binding_count].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[binding_count].pImmutableSamplers = NULL;
        binding_count++;
    }

    VkDescriptorSetLayoutCreateInfo dsl_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = binding_count,
        .pBindings = bindings
    };

    result = vkCreateDescriptorSetLayout(d->dev->device, &dsl_info, NULL, &k->desc_layout);
    if (result != VK_SUCCESS) {
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    /* 创建 Pipeline Layout - 需要预先计算 push constants 的大小 */
    VkPushConstantRange pc_range = {0};
    VkPipelineLayoutCreateInfo pl_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &k->desc_layout
    };

    if (*n_scalars > 0) {
        pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0;
        /* 计算 push constants 大小，考虑 8 字节对齐
         * 第一个参数总是 int (4 字节)，后续参数根据 GLSL 类型确定大小
         */
        size_t total_size = vk_pack_scalar_args(args, sizes, n_args, *n_scalars, NULL, 0);
        pc_range.size = (uint32_t)total_size;
        pl_info.pushConstantRangeCount = 1;
        pl_info.pPushConstantRanges = &pc_range;
    }

    result = vkCreatePipelineLayout(d->dev->device, &pl_info, NULL, &k->layout);
    if (result != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    /* 创建 Compute Pipeline（工作组大小已在着色器中固定，无 specialization） */
    ace_error_t pipeline_err = create_pipeline_object(d, k);
    if (pipeline_err != ACE_OK) {
        vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return pipeline_err;
    }

    /* 创建 Descriptor Pool 和 Set */
    VkDescriptorPoolSize pool_sizes[8];
    int pool_size_count = 0;
    for (int i = 0; i < binding_count; i++) {
        pool_sizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sizes[pool_size_count].descriptorCount = 1;
        pool_size_count++;
    }

    VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = pool_size_count,
        .pPoolSizes = pool_sizes
    };

    result = vkCreateDescriptorPool(d->dev->device, &pool_info, NULL, &k->desc_pool);
    if (result != VK_SUCCESS) {
        vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
        vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    VkDescriptorSetAllocateInfo set_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = k->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &k->desc_layout
    };

    result = vkAllocateDescriptorSets(d->dev->device, &set_info, &k->desc_set);
    if (result != VK_SUCCESS) {
        vkDestroyDescriptorPool(d->dev->device, k->desc_pool, NULL);
        vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
        vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    d->kernel_count++;
    return ACE_OK;
}

static vk_cached_kernel_t* find_cached_kernel(vk_device_internal_t* d, int kernel_id) {
    for (int i = 0; i < d->kernel_count; i++) {
        if (d->kernels[i].id == kernel_id) {
            return &d->kernels[i];
        }
    }
    return NULL;
}

/* ============================================================================
 * Shared prepare/record helpers (used by the sync path below and by the
 * async runtime-extension path in vulkan_runtime_ext.c).
 *
 * vk_prepare_kernel: compile (or fetch from cache) the pipeline for the
 * given kernel definition and workgroup size, update the descriptor set to
 * point at the current buffer arguments, and pack scalar args into push_data
 * following the same layout the pipeline layout was built with.
 *
 * IMPORTANT: vkUpdateDescriptorSets is a CPU-side operation that MUST run
 * BEFORE vkBeginCommandBuffer (some drivers - notably NVIDIA - reject or
 * mis-order descriptor updates issued while a command buffer is being
 * recorded against a set that the same buffer will bind). All descriptor
 * updating therefore lives here, in the prepare phase; vk_record_dispatch
 * only issues the vkCmdBind* recording calls.
 *
 * vk_record_dispatch: bind pipeline + descriptors + push constants and
 * emit vkCmdDispatch into `cmd`. Caller owns begin/end of the command
 * buffer. Descriptors must already have been updated by vk_prepare_kernel.
 * grid 必须一并传入：漏发 dispatch 会让提交静默成功而不执行任何工作。
 * ============================================================================ */

ace_error_t vk_prepare_kernel(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                              void** args, size_t* sizes, int n,
                              const uint32_t block[3],
                              const vk_cached_kernel_t** k_out,
                              uint8_t* push_data, size_t* push_size_out,
                              void* stream) {
    return vk_prepare_kernel_ex(d, kernel_def, args, sizes, n, block, k_out,
                                push_data, push_size_out, stream, NULL);
}

ace_error_t vk_prepare_kernel_ex(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                                 void** args, size_t* sizes, int n,
                                 const uint32_t block[3],
                                 const vk_cached_kernel_t** k_out,
                                 uint8_t* push_data, size_t* push_size_out,
                                 void* stream, const size_t* offs) {
    if (!d || !d->dev || !kernel_def || !k_out || !push_data || !push_size_out)
        return ACE_ERROR_DEVICE;

    int kernel_id = ace_kernel_cache_key(kernel_def);
    vk_cached_kernel_t* k = find_cached_kernel(d, kernel_id);
    int pipeline_changed = 0;

    if (!k) {
        int n_buffers = 0, n_scalars = 0;
        ace_error_t err = create_pipeline(d, kernel_def, &n_buffers, &n_scalars, block, args, sizes, n);
        if (err != ACE_OK) return err;
        k = &d->kernels[d->kernel_count - 1];
        pipeline_changed = 1;
    } else {
        if (k->block[0] != block[0] || k->block[1] != block[1] || k->block[2] != block[2]) {
            if (stream) {
                /* 管线重建会销毁旧 shader/pipeline，须等待在飞批次完成。 */
                ace_error_t fe = vk_stream_sync(stream);
                if (fe != ACE_OK) return fe;
            }
            ace_error_t err = rebuild_kernel_for_block(d, k, kernel_def, block);
            if (err != ACE_OK) return err;
            pipeline_changed = 1;
        }
    }

    /* Update the descriptor set to reference the current buffer arguments.
     * CPU-side, must precede vkBeginCommandBuffer (see header comment).
     * OPT-O11: 缓存上次绑定的 VkBuffer 句柄，仅在变化时更新；若需更新则
     * 先 flush 并等待该流在飞批次完成，保证描述符更新不会与在飞命令缓冲竞争。 */
    if (k->n_buffers > 0 && k->desc_set != VK_NULL_HANDLE) {
        VkWriteDescriptorSet writes[8];
        VkDescriptorBufferInfo buf_infos[8];
        memset(writes, 0, sizeof(writes));
        memset(buf_infos, 0, sizeof(buf_infos));
        int buf_idx = 0;
        int changed = (!k->desc_valid || pipeline_changed);
        for (int i = 0; i < n && buf_idx < k->n_buffers && buf_idx < 8; i++) {
            if (sizes[i] == 0) {
                vk_buffer_t* buf = (vk_buffer_t*)args[i];
                if (!buf) return ACE_ERROR_DEVICE;
                /* 视图参数：descriptor 用 offset 指向底层 VkBuffer 的 [off, off+range)。
                 * 注意 range 取 buf->size - off（底层 buffer 大小），保证不越界。 */
                size_t off = offs ? offs[i] : 0;
                if (off > buf->size) return ACE_ERROR_DEVICE;
                buf_infos[buf_idx].buffer = buf->buffer;
                buf_infos[buf_idx].offset = off;
                buf_infos[buf_idx].range = (off == 0 && buf->size > 0)
                                             ? VK_WHOLE_SIZE
                                             : (buf->size - off);
                /* 偏移或句柄任一变化都必须刷新 descriptor。 */
                if (!changed && (k->last_buffers[buf_idx] != buf->buffer ||
                                 k->last_offsets[buf_idx] != off)) changed = 1;

                writes[buf_idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[buf_idx].dstSet = k->desc_set;
                writes[buf_idx].dstBinding = buf_idx;
                writes[buf_idx].descriptorCount = 1;
                writes[buf_idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[buf_idx].pBufferInfo = &buf_infos[buf_idx];
                buf_idx++;
            }
        }
        if (buf_idx > 0 && changed) {
            if (stream) {
                ace_error_t fe = vk_stream_sync(stream);
                if (fe != ACE_OK) return fe;
            }
            vkUpdateDescriptorSets(d->dev->device, buf_idx, writes, 0, NULL);
            for (int i = 0; i < buf_idx; i++) {
                k->last_buffers[i] = buf_infos[i].buffer;
                k->last_offsets[i] = buf_infos[i].offset;
            }
            k->desc_valid = 1;
        }
    }

    /* Pack scalar args into push_data (same layout as create_pipeline's
     * push-constant size computation: 8B align for 8B params, 4B align
     * for 2B params padded to 4). */
    size_t push_size = vk_pack_scalar_args(args, sizes, n, k->n_scalars, push_data, 256);

    *k_out = k;
    *push_size_out = push_size;
    return ACE_OK;
}

ace_error_t vk_record_dispatch(vk_device_internal_t* d, VkCommandBuffer cmd,
                               const vk_cached_kernel_t* k,
                               const size_t grid[3],
                               void** args, size_t* sizes, int n,
                               const uint8_t* push_data, size_t push_size) {
    (void)args; (void)sizes; (void)n;  /* descriptors already updated in prepare */
    if (!d || !d->dev || !cmd || !k || !grid) return ACE_ERROR_DEVICE;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);

    if (k->n_buffers > 0 && k->desc_set != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k->layout,
                                0, 1, &k->desc_set, 0, NULL);
    }

    if (push_size > 0) {
        vkCmdPushConstants(cmd, k->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, push_size, push_data);
    }

    vkCmdDispatch(cmd, grid[0], grid[1], grid[2]);

    return ACE_OK;
}

/* 同步 launch 公共路径：offs 为 per-buffer 字节偏移（NULL 表示全 0）。
 * 描述符更新已在 prepare 阶段完成（含视图偏移），record 只发 dispatch。 */
static ace_error_t vk_kernel_launch_impl(void* dev, ace_kernel_def_t* kernel_def,
                                          ace_launch_config_t* cfg, void** args, size_t* sizes,
                                          int n, const size_t* offs) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !d->dev->queue) {
        return ACE_ERROR_LAUNCH;
    }

    uint32_t block[3] = {
        (uint32_t)(cfg->block[0] ? cfg->block[0] : 1),
        (uint32_t)(cfg->block[1] ? cfg->block[1] : 1),
        (uint32_t)(cfg->block[2] ? cfg->block[2] : 1)
    };

    /* Compile (or fetch from cache) the pipeline and pack push constants. */
    const vk_cached_kernel_t* k = NULL;
    uint8_t push_data[256];
    size_t push_size = 0;
    ace_error_t err = vk_prepare_kernel_ex(d, kernel_def, args, sizes, n,
                                           block, &k, push_data, &push_size, NULL, offs);
    if (err != ACE_OK) {
        return err;
    }

    /* 使用环形命令缓冲池 */
    int cmd_idx = d->cmd_buffer_index;
    VkCommandBuffer cmd = d->cmd_buffers[cmd_idx];
    VkFence fence = d->fences[cmd_idx];

    /* 等待之前的 fence */
    vk_wait_fence_fast(d->dev->device, fence);
    vkResetFences(d->dev->device, 1, &fence);

    /* 重置命令缓冲 */
    vkResetCommandBuffer(cmd, 0);

    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(cmd, &begin_info);

    err = vk_record_dispatch(d, cmd, k, cfg->grid, args, sizes, n,
                             push_data, push_size);
    if (err != ACE_OK) {
        vkEndCommandBuffer(cmd);
        return err;
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        return ACE_ERROR_LAUNCH;
    }

    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };

    if (vkQueueSubmit(d->dev->queue, 1, &submit, fence) != VK_SUCCESS) {
        return ACE_ERROR_LAUNCH;
    }
    /* 当前运行时默认同步，保证 buffer_read 和后续 launch 能看到结果。 */
    if (!vk_wait_fence_fast(d->dev->device, fence)) {
        return ACE_ERROR_LAUNCH;
    }

    /* 更新命令缓冲索引 */
    d->cmd_buffer_index = (cmd_idx + 1) % MAX_CMD_BUFFERS;

    return ACE_OK;
}

ace_error_t vk_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    return vk_kernel_launch_impl(dev, kernel_def, cfg, args, sizes, n, NULL);
}

ace_error_t vk_kernel_launch_ex(void* dev, ace_kernel_def_t* kernel_def,
                                 ace_launch_config_t* cfg, void** args, size_t* sizes,
                                 int n, const size_t* offs) {
    return vk_kernel_launch_impl(dev, kernel_def, cfg, args, sizes, n, offs);
}

#endif /* VULKAN_AVAILABLE */
