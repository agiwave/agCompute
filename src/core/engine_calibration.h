/**
 * @file engine_calibration.h
 * @brief OPT-A09 内部设备自校准（有效并行度探针 + 跨进程持久化缓存）
 *
 * 仅存在于核心层内部，不进入公共 API 或内核源码。调用方仍只写设备无关
 * 代码；框架在首次需要时测量设备真实并行度，修正通用设备属性中的占位值
 * （典型如 Vulkan 无厂商属性扩展时 compute_units 恒为 1）。
 */
#ifndef ENGINE_CALIBRATION_H
#define ENGINE_CALIBRATION_H

#include "ace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 内部校准结果（只读）。effective_threads 为实测“计算吞吐达到饱和所需的
 * 并发线程数”估计；sustained_bw_mbps / preferred_block /
 * preferred_vector_width 由设备无关的流式带宽与 block/vector sweep 探针实测，
 * 0 = 该维度未能校准（探针失败或设备无需校准）。未校准/设备无需校准（如 CPU）
 * 时 available=0，调用方保守回退到通用设备属性推导。 */
typedef struct {
    int available;              /* 1 = 存在有效校准结果 */
    int from_persisted;         /* 1 = 结果来自跨进程持久化缓存 */
    size_t effective_threads;   /* 饱和并发线程数估计（0=未知） */
    size_t sustained_bw_mbps;   /* 流式读持续带宽估计（十进制 MB/s，0=未知） */
    size_t preferred_block;     /* sweep 实测最快的块大小（0=未知） */
    int preferred_vector_width; /* sweep 实测最快的向量宽度（0/1/2/4，0=未知） */
} ace_device_calibration_t;

/* 获取设备校准结果：首次访问执行一次轻量微探针（结果按设备守卫与校验和
 * 跨进程持久化）。探针经后端原生接口直接执行，不触发宿主剖析回调、不修改
 * 任何用户缓冲、不进入自动调优；失败/超限/并发探测中均保守返回 0。
 * 说明：内部实现会读取缓存属性（短暂获取引擎锁），请仅在未持锁的调用路径
 * 使用（与 ace_device_profile_get 相同的调用约束）。 */
ACE_API int ace_device_calibration_get(ace_device_t dev, ace_device_calibration_t* out);

/* 校准缓存文件路径（持久化关闭/无法解析目录时返回 0）；仅内部诊断与测试使用。 */
ACE_API int ace_device_calibration_cache_path(ace_device_t dev, char* out, size_t cap);

#ifdef __cplusplus
}
#endif
#endif /* ENGINE_CALIBRATION_H */
