/**
 * @file vulkan_dtype_table.c
 * @brief Vulkan 数据类型表实现 - 设备级别
 */
#include "vulkan_dtype_table.h"
#include <string.h>

/* 类型定义和转换函数
 * 软件 FP16/BF16 转换与主机侧 ace_cpu_f32_to_f16 / ace_cpu_f16_to_f32 /
 * ace_cpu_f32_to_bf16 / ace_cpu_bf16_to_f32 逐位对齐（round-to-nearest-even，
 * 正确处理次正规数、下溢、Inf 与 NaN 载荷），保证跨后端语义一致。 */
static const char* FP16_DEF =
    "float f16_to_f32(uint16_t h) {\n"
    "    uint sign = uint(h & 0x8000u) << 16u;\n"
    "    uint exp = (uint(h) >> 10u) & 0x1Fu;\n"
    "    uint man = uint(h) & 0x3FFu;\n"
    "    if (exp == 0u) {\n"
    "        if (man == 0u) return uintBitsToFloat(sign);\n"
    "        float v = float(man) * 5.9604644775390625e-8;\n"
    "        return sign != 0u ? -v : v;\n"
    "    } else if (exp == 31u) {\n"
    "        return uintBitsToFloat(sign | (man != 0u ? 0x7FC00000u : 0x7F800000u) | (man << 13u));\n"
    "    }\n"
    "    return uintBitsToFloat(sign | ((exp + 112u) << 23u) | (man << 13u));\n"
    "}\n"
    "uint16_t f32_to_f16(float x) {\n"
    "    uint u = floatBitsToUint(x);\n"
    "    uint sign = (u >> 16u) & 0x8000u;\n"
    "    uint absu = u & 0x7FFFFFFFu;\n"
    "    if (absu >= 0x7F800000u)\n"
    "        return uint16_t(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));\n"
    "    if (absu < 0x38800000u) {\n"
    "        if (absu < 0x33000000u) return uint16_t(sign);\n"
    "        uint e = absu >> 23u;\n"
    "        uint mant = (absu & 0x7FFFFFu) | 0x800000u;\n"
    "        uint shift = 126u - e;\n"
    "        uint k = mant >> shift;\n"
    "        uint rem = mant & ((1u << shift) - 1u);\n"
    "        uint hval = 1u << (shift - 1u);\n"
    "        if (rem > hval || (rem == hval && (k & 1u) != 0u)) k++;\n"
    "        return uint16_t(sign | k);\n"
    "    }\n"
    "    uint exp = (absu >> 23u) - 112u;\n"
    "    uint mant = absu & 0x7FFFFFu;\n"
    "    uint m = mant >> 13u;\n"
    "    uint rem = mant & 0x1FFFu;\n"
    "    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) m++;\n"
    "    if (m >= 1024u) { m = 0u; exp++; }\n"
    "    if (exp >= 31u) return uint16_t(sign | 0x7C00u);\n"
    "    return uint16_t(sign | (exp << 10u) | m);\n"
    "}\n";

static const char* BF16_DEF =
    "float bf16_to_f32(uint16_t x) {\n"
    "    return uintBitsToFloat(uint(x) << 16u);\n"
    "}\n"
    "uint16_t f32_to_bf16(float x) {\n"
    "    uint u = floatBitsToUint(x);\n"
    "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x40u);\n"
    "    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);\n"
    "}\n";

static const char* EXT_NONE = "";
static const char* EXT_FP16 = "#extension GL_EXT_shader_16bit_storage : require\n"
                              "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";
static const char* EXT_FP64 = "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
                              "#extension GL_EXT_shader_explicit_arithmetic_types_float64 : require\n";
static const char* EXT_INT64 = "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
                               "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n";
static const char* EXT_INT8 = "#extension GL_EXT_shader_8bit_storage : require\n"
                              "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n";
static const char* EXT_INT16 = "#extension GL_EXT_shader_16bit_storage : require\n"
                               "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n";
static const char* EXT_EMU = "#extension GL_EXT_shader_explicit_arithmetic_types : require\n"
                             "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n"
                             "#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n";

static int check_native(ace_dtype_t dtype, const vk_device_features_t* features) {
    switch (dtype) {
        case ACE_DTYPE_FLOAT32: case ACE_DTYPE_INT32: return 1;
        case ACE_DTYPE_FLOAT64: return features->has_float64 && features->has_64bit_storage;
        case ACE_DTYPE_INT64: return features->has_int64 && features->has_64bit_storage;
        case ACE_DTYPE_FLOAT16: return features->has_float16 && features->has_16bit_storage;
        case ACE_DTYPE_BFLOAT16: return 0;
        case ACE_DTYPE_INT8: case ACE_DTYPE_UINT8: return features->has_int8 && features->has_8bit_storage;
        case ACE_DTYPE_INT16: return features->has_int16 && features->has_16bit_storage;
        default: return 1;
    }
}

void vk_dtype_table_init(vk_dtype_table_t* table, const vk_device_features_t* features) {
    if (!table || !features) return;
    
    table->features = *features;

    int native_fp64 = check_native(ACE_DTYPE_FLOAT64, features);
    int native_int64 = check_native(ACE_DTYPE_INT64, features);
    int native_fp16 = check_native(ACE_DTYPE_FLOAT16, features);
    int native_int8 = check_native(ACE_DTYPE_INT8, features);
    int native_int16 = check_native(ACE_DTYPE_INT16, features);

    table->entries[ACE_DTYPE_FLOAT32] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT32, .name = "float", .extensions = EXT_NONE,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO float(0)",
        .k_one = "#define K_ONE float(1)", .k_neg_one = "#define K_NEG_ONE float(-1)",
        .size = 4, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_FLOAT64] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT64, .name = "double", .extensions = EXT_FP64,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO double(0)",
        .k_one = "#define K_ONE double(1)", .k_neg_one = "#define K_NEG_ONE double(-1)",
        .size = 8, .needs_emulation = !native_fp64
    };
    table->entries[ACE_DTYPE_INT32] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT32, .name = "int", .extensions = EXT_NONE,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO int(0)",
        .k_one = "#define K_ONE int(1)", .k_neg_one = "#define K_NEG_ONE int(-1)",
        .size = 4, .needs_emulation = 0
    };
    table->entries[ACE_DTYPE_INT64] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT64, .name = "int64_t", .extensions = EXT_INT64,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO int64_t(0)",
        .k_one = "#define K_ONE int64_t(1)", .k_neg_one = "#define K_NEG_ONE int64_t(-1)",
        .size = 8, .needs_emulation = !native_int64
    };
    table->entries[ACE_DTYPE_FLOAT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_FLOAT16, .name = native_fp16 ? "float16_t" : "uint16_t",
        .extensions = native_fp16 ? EXT_FP16 : EXT_EMU,
        .type_def = FP16_DEF,
        .k_zero = native_fp16 ? "#define K_ZERO float16_t(0)" : "#define K_ZERO uint16_t(0)",
        .k_one = native_fp16 ? "#define K_ONE float16_t(1)" : "#define K_ONE f32_to_f16(1.0)",
        .k_neg_one = native_fp16 ? "#define K_NEG_ONE float16_t(-1)" : "#define K_NEG_ONE f32_to_f16(-1.0)",
        .fn_to_f32 = "f16_to_f32", .fn_from_f32 = "f32_to_f16",
        .size = 2, .needs_emulation = !native_fp16
    };
    table->entries[ACE_DTYPE_BFLOAT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_BFLOAT16, .name = "uint16_t", .extensions = EXT_EMU,
        .type_def = BF16_DEF, .k_zero = "#define K_ZERO uint16_t(0)",
        .k_one = "#define K_ONE f32_to_bf16(1.0)", .k_neg_one = "#define K_NEG_ONE f32_to_bf16(-1.0)",
        .fn_to_f32 = "bf16_to_f32", .fn_from_f32 = "f32_to_bf16",
        .size = 2, .needs_emulation = 1
    };
    table->entries[ACE_DTYPE_INT8] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT8, .name = "int8_t", .extensions = EXT_INT8,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO int8_t(0)",
        .k_one = "#define K_ONE int8_t(1)", .k_neg_one = "#define K_NEG_ONE int8_t(-1)",
        .size = 1, .needs_emulation = !native_int8
    };
    table->entries[ACE_DTYPE_UINT8] = (dtype_info_t){
        .dtype = ACE_DTYPE_UINT8, .name = "uint8_t", .extensions = EXT_INT8,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO uint8_t(0)",
        .k_one = "#define K_ONE uint8_t(1)", .k_neg_one = "#define K_NEG_ONE uint8_t(-1)",
        .size = 1, .needs_emulation = !native_int8
    };
    table->entries[ACE_DTYPE_INT16] = (dtype_info_t){
        .dtype = ACE_DTYPE_INT16, .name = "int16_t", .extensions = EXT_INT16,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO int16_t(0)",
        .k_one = "#define K_ONE int16_t(1)", .k_neg_one = "#define K_NEG_ONE int16_t(-1)",
        .size = 2, .needs_emulation = !native_int16
    };
    table->entries[ACE_DTYPE_BOOL] = (dtype_info_t){
        .dtype = ACE_DTYPE_BOOL, .name = "bool", .extensions = EXT_NONE,
        .type_def = EXT_NONE, .k_zero = "#define K_ZERO false",
        .k_one = "#define K_ONE true", .k_neg_one = "#define K_NEG_ONE true",
        .size = 1, .needs_emulation = 0
    };
}
