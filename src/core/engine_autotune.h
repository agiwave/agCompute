/**
 * @file engine_autotune.h
 * @brief 内部头文件：OPT-O12 启动/编译配置自动调优器与 OPT-A04 版本守卫解表格式
 *
 * 该机制完全内化在核心层，不引入任何调用方可见的公共 API 或厂商概念：
 *   - 调用方仍只写 ACE_KERNEL / ACE_1D(n) 或 ace_kernel_invoke；
 *   - 显式 ace_launch_config_t / ace_compile_config_t 始终优先；
 *   - 在线调优默认开启（ACE_AUTOTUNE=0 可关闭）；自动几何路径上热核触发，默认热路径只做一次缓存标志判断；
 *   - 调优试验在私有缓冲副本与默认流内部事件上完成，绝不污染宿主侧
 *     ace_kernel_profile_set 回调，也不会修改调用方的输入输出缓冲；
 *   - 采纳条件为逐位一致且相对默认启发式 ≥3% 增益。
 *
 *   - ace_kernel_launch_pick 复用同一套私有快照/逐位一致/≥3% 增益/剖析隔离口径，
 *     对调用方声明的等价候选做自动择优，并以带版本和设备守卫的原子表持久化。
 *
 * 校准工具（OPT-A04）与在线调优器共用测量会话与解表读写，保证二者口径一致。
 */
#ifndef ENGINE_AUTOTUNE_H
#define ENGINE_AUTOTUNE_H

#include "ace.h"
#include "ace_compile_config.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACE_AUTOTUNE_TABLE_MAGIC   "# ACE-AUTOTUNE-TABLE v1"
#define ACE_AUTOTUNE_TABLE_VERSION 1
#define ACE_AUTOTUNE_MIN_GAIN_PCT  3.0
#define ACE_AUTOTUNE_MAX_SNAPSHOT  (16u * 1024u * 1024u) /* 单会话私有快照上限 */

typedef struct {
    size_t block;                  /* 1D block 线程数 */
    ace_compile_config_t config;   /* 编译配置；全 0 表示沿用后端自动 launch_bounds */
    size_t grid;                   /* 1D grid 块数；0 = 按 n/block 推导（默认满网格）。
                                    * 仅对网格步进内核（源码引用 NBLOCKS/GRID_X）
                                    * 生成，且必须小于默认满网格，否则忽略。 */
} ace_autotune_choice_t;

/* 解表行（与版本守卫头一起读写） */
typedef struct {
    char kernel_name[128];
    unsigned long long kernel_hash;/* 内核名+源码哈希，防止源码变更后误用旧表 */
    int dtype;
    int dtype2;
    unsigned long long bucket;     /* 形状桶键：floor(log2(n)) 对应的 2 的幂 */
    size_t shape_n;                /* 校准时实测的具体形状（供 --verify 精确复测） */
    ace_autotune_choice_t choice;
    double gain_pct;               /* 相对默认启发式的实测增益（百分比） */
    int bit_exact;                 /* 1 = 与基线输出逐位一致 */
} ace_autotune_record_t;

/* 设备+运行时+内核守卫哈希；版本/架构/设备/内核任一变化即失配并回退 */
ACE_API unsigned long long ace_autotune_guard_hash(ace_device_t dev, ace_kernel_t kernel);
ACE_API unsigned long long ace_autotune_kernel_hash(ace_kernel_t kernel);
ACE_API void ace_autotune_guard_string(ace_device_t dev, char* out, size_t cap);

/* 形状桶：floor(log2(n)) 对应的 2 的幂（n<=1 时返回 1） */
ACE_API size_t ace_autotune_shape_bucket(size_t n);

/* 依据校准后的通用设备属性与内核形态生成候选配置（自动几何路径）。
 * 返回写入数量；out 至少容纳 max_out 项。 */
ACE_API int ace_autotune_supports_compile_cfg(ace_device_t dev);
ACE_API int ace_autotune_candidates(ace_device_t dev, ace_kernel_t kernel, size_t n,
                                    ace_autotune_choice_t* out, int max_out);
/* 完整在线搜索空间：设备画像驱动的块候选 + 后端实际消费的编译字段变体。
 * 仅在支持编译配置的后端生成非默认 config；返回值写入数量。 */
ACE_API int ace_autotune_search_candidates(ace_device_t dev, ace_kernel_t kernel, size_t n,
                                           ace_autotune_choice_t* out, int max_out);

/* 内核源码引用的编译期调优宏位掩码（ACE_AUTOTUNE_KNOB_*）：
 * 内核用 ACE_TILE / ACE_UNROLL / ACE_VEC_WIDTH 表达设备无关的分块/展开/向量自由度时非零，
 * 框架据此开启编译配置自动调优；普通内核为 0，不付出任何调优开销。 */
#define ACE_AUTOTUNE_KNOB_TILE   1
#define ACE_AUTOTUNE_KNOB_UNROLL 2
#define ACE_AUTOTUNE_KNOB_VECTOR  4
ACE_API int ace_autotune_kernel_tunables(ace_kernel_t kernel);

/* 固定启动几何（显式 block 或多维自动几何）下的编译配置候选：
 * 只返回由设备画像与后端 compile_knobs 推导、且对应内核实际引用的调优宏
 * 的编译变体；块尺寸保持不变。供内部解析与测试使用。 */
ACE_API int ace_autotune_compile_candidates(ace_device_t dev, ace_kernel_t kernel,
                                            size_t block,
                                            ace_autotune_choice_t* out, int max_out);

/* 核心层自动几何入口。返回最终启动配置；若选中带编译配置的条目，
 * *out_config 指向内部表项（只读，生命周期至 ace_cleanup），否则为 NULL。
 * 未开启 ACE_AUTOTUNE 或模板存在显式配置时原样返回 heuristic（零开销）。
 * args/sizes/nargs 为本次启动的原始参数，仅在触发在线调优时用于建立私有快照。 */
ACE_API ace_launch_config_t ace_autotune_resolve(ace_device_t dev, ace_kernel_t kernel,
                                                 ace_dtype_t dtype, ace_dtype_t dtype2,
                                                 size_t n, const ace_launch_config_t* heuristic,
                                                 void** args, const size_t* sizes, int nargs,
                                                 const ace_compile_config_t** out_config);

/* 固定启动几何路径的编译配置自适配（显式 block / 2D / 3D 自动几何）：
 * 不改动调用方给定的 grid/block/shared_mem/dtype2，仅在以下条件全部满足时
 * 按设备画像与形状搜索编译配置（逐位一致且 ≥3% 增益 + 二次确认，带持久化
 * 守卫与剖析隔离）：内核引用了 ACE_TILE/ACE_UNROLL/ACE_VEC_WIDTH、模板未设置显式编译配置、
 * 后端声明并消费编译字段、ACE_AUTOTUNE 开启（默认）且达到热点阈值。
 * 返回选中的内部只读配置指针（生命周期至 ace_cleanup）；无则返回 NULL。
 * 调用方未达到热点时仅一次缓存查询，零额外编译/启动。 */
ACE_API const ace_compile_config_t* ace_autotune_resolve_compile(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    const ace_launch_config_t* launch_cfg, void** args, const size_t* sizes, int nargs);

/* 解表读写：read 会校验文件头 guard 与当前设备一致性，guard_ok=0 时
 * 返回 0 条记录（调用方回退到启发式）；write 原子替换同守卫表文件。 */
ACE_API int ace_autotune_read_table(const char* path, ace_device_t dev,
                                    ace_autotune_record_t* out, int max_out,
                                    int* guard_ok, int* count_out);
ACE_API int ace_autotune_write_table(const char* path, ace_device_t dev,
                                     const ace_autotune_record_t* rows, int count,
                                     int merge_existing);
ACE_API int ace_autotune_load_seed_table(const char* path, ace_device_t dev,
                                         int* loaded_entries);
ACE_API int ace_autotune_lookup_seed(ace_kernel_t kernel, ace_dtype_t dtype,
                                     ace_dtype_t dtype2, ace_device_t dev, size_t bucket,
                                     ace_autotune_choice_t* out);

/* 测量会话：私有缓冲快照 + 默认流内部事件计时 + 逐位一致门禁。
 * 供在线调优器与 OPT-A04 校准工具共用。 */
typedef struct ace_autotune_session_s ace_autotune_session_t;

ACE_API ace_autotune_session_t* ace_autotune_session_create(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    size_t n, void** args, const size_t* sizes, int nargs,
    const ace_autotune_choice_t* baseline);
/* 以给定完整启动几何（多维 grid/block、shared_mem）建立测量会话：
 * 候选编译配置在相同几何上测量，块尺寸保持不变。 */
ACE_API ace_autotune_session_t* ace_autotune_session_create_geom(
    ace_device_t dev, ace_kernel_t kernel, ace_dtype_t dtype, ace_dtype_t dtype2,
    const ace_launch_config_t* geom, void** args, const size_t* sizes, int nargs,
    const ace_autotune_choice_t* baseline);
ACE_API void ace_autotune_session_destroy(ace_autotune_session_t* s);

/* 测量基线（同时生成逐位比对用的基线输出） */
ACE_API ace_error_t ace_autotune_session_baseline(ace_autotune_session_t* s, int repeats,
                                                  double* us_out);
/* 重新计时基线（min-of-batches，不重建快照），供二次确认门禁消除首测偏差 */
ACE_API ace_error_t ace_autotune_session_retime_baseline(ace_autotune_session_t* s,
                                                         int repeats, double* us_out);
/* 测量候选，返回单次耗时、逐位一致标志与相对基线增益百分比 */
ACE_API ace_error_t ace_autotune_session_measure(ace_autotune_session_t* s,
                                                 const ace_autotune_choice_t* choice,
                                                 int repeats, double* us_out,
                                                 int* bit_exact_out, double* gain_pct_out);

/* 通用候选搜索 + 二次确认门禁（在线 O12 与校准工具 A04 共用） */
ACE_API int ace_autotune_search_best(ace_device_t dev, ace_kernel_t kernel,
                                     ace_autotune_session_t* sess,
                                     const ace_autotune_choice_t* base,
                                     const ace_autotune_choice_t* cands, int ncand,
                                     int repeats, double min_gain_pct,
                                     ace_autotune_choice_t* best_out,
                                     double* best_gain_out);

/* 内部诊断：ace_kernel_launch_pick 的缓存命中/未命中累计计数（非公共 API） */
ACE_API void ace_autotune_pick_stats(unsigned long long* hits,
                                     unsigned long long* misses);

#ifdef __cplusplus
}
#endif

#endif /* ENGINE_AUTOTUNE_H */
