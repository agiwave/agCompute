/**
 * @file ace_shared_policy.h
 * @brief GPU JIT 注入的共享内存自适应策略前缀（五端共用）
 *
 * ACE_SHARED_POLICY_BUDGET / ACE_SHARED_POLICY_ELEMS 的公式定义在
 * include/ace.h（宿主与 CPU 后端直接使用），此处通过字符串化同一宏生成
 * JIT 前缀，确保宿主规划与内核编译恒等、不存在两份独立公式漂移。
 * ACE_DEVICE_MAX_SHARED_MEMORY 与 ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU 在
 * 生成的前缀中保持符号形式，由各 GPU 后端编译时按实际设备 -D 注入。
 */
#ifndef ACE_SHARED_POLICY_H
#define ACE_SHARED_POLICY_H

#include "ace.h"

#define ACE_SHARED_STR_(x)  #x
#define ACE_SHARED_XSTR_(x) ACE_SHARED_STR_(x)

static const char* ACE_SHARED_POLICY_PREFIX =
    "#define ACE_SHARED_POLICY_BUDGET(max_shared, per_cu, bpcu) " \
    ACE_SHARED_XSTR_(ACE_SHARED_POLICY_BUDGET(max_shared, per_cu, bpcu)) "\n"
    "#define ACE_SHARED_POLICY_ELEMS(budget, bytes_per_item, max_items) " \
    ACE_SHARED_XSTR_(ACE_SHARED_POLICY_ELEMS(budget, bytes_per_item, max_items)) "\n"
    "#define ACE_SHARED_ELEMS(bpi, mi) " \
    "ACE_SHARED_POLICY_ELEMS(" \
    "ACE_SHARED_POLICY_BUDGET(ACE_DEVICE_MAX_SHARED_MEMORY, " \
    "ACE_DEVICE_MAX_SHARED_MEMORY_PER_CU, " \
    ACE_SHARED_XSTR_(ACE_SHARED_POLICY_BLOCKS_PER_CU) "), (bpi), (mi))\n";

#endif /* ACE_SHARED_POLICY_H */
