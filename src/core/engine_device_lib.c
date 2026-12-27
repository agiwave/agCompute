/**
 * @file engine_device_lib.c
 * @brief 全局设备函数库注册表（跨 ACE_KERNEL 的公共设备侧 helper 复用）
 *
 * ACE_DEVICE_LIB(name, code) 把一段纯 C 风格设备函数源码注册到 ace_core，
 * 各 GPU 后端在翻译任何 ACE_KERNEL 时把这些 helper 函数注入到生成代码，
 * 使不同内核可以共享同一份设备侧函数实现（如量化解包、激活、位操作等）。
 *
 * CPU 后端不需要运行时注入：ACE_DEVICE_LIB 宏在 C++ 编译期已把 code 展开
 * 为全局 inline 函数，供 CPU 内核成员函数直接调用。
 *
 * 约定：
 *  - code 内为不带存储类/限定符（无 static/inline/__device__）的普通函数定义；
 *  - 不依赖 T/T2/GID/k_* 等内核内建，保持 dtype 无关；
 *  - 所有库函数名在程序内唯一（同名函数重复注入会冲突）。
 */
#include "engine_internal.h"

#include <stdlib.h>
#include <string.h>

#define DEVICE_LIBS_INIT_CAP 64
#define DEVICE_LIBS_MAX_CAP  (1 << 20)

static char** g_devlibs = NULL;
static int g_devlib_count = 0;
static int g_devlib_cap = 0;
static int g_devlib_version = 0;

void ace_device_lib_register(const char* src) {
    if (!src || !src[0]) return;
    /* 同一份源码只注册一次（ACE_DEVICE_LIB 在头文件中被多 TU 包含时去重） */
    for (int i = 0; i < g_devlib_count; i++) {
        if (strcmp(g_devlibs[i], src) == 0) return;
    }
    if (g_devlib_count >= g_devlib_cap) {
        if (g_devlib_cap >= DEVICE_LIBS_MAX_CAP) return;
        int new_cap = g_devlib_cap ? g_devlib_cap * 2 : DEVICE_LIBS_INIT_CAP;
        char** grown = (char**)realloc(g_devlibs, (size_t)new_cap * sizeof(char*));
        if (!grown) return;
        g_devlibs = grown;
        g_devlib_cap = new_cap;
    }
    char* copy = strdup(src);
    if (!copy) return;
    g_devlibs[g_devlib_count++] = copy;
    g_devlib_version++;
}

int ace_device_lib_count(void) {
    return g_devlib_count;
}

const char* ace_device_lib_get(int idx) {
    if (idx < 0 || idx >= g_devlib_count) return NULL;
    return g_devlibs[idx];
}

int ace_device_lib_version(void) {
    return g_devlib_version;
}
