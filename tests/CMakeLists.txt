# =============================================================================
# AgCompute Test Suite
# =============================================================================
#
# Test architecture:
#   test_api.c     - C API contract tests (compiled as C)
#   test_memory.c  - device memory tests (compiled as C)
#   test_kernel.c  - user kernel/launch tests (compiled as C++ for CPU backend)
#   test_dtype.c   - data type x operation matrix (compiled as C++)
#   benchmark.c    - bandwidth benchmark (not a CTest test)
# =============================================================================

add_library(ace_test STATIC lib/ace_test.c)
target_include_directories(ace_test
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

# ACE_KERNEL requires C++ for the CPU backend implementation.
# Explicit -x c++ avoids Clang's deprecation warning for compiling .c inputs in C++ mode.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    set(ACE_CXX_SOURCE_OPTIONS -x c++)
endif()
set_source_files_properties(
    test_kernel.c
    test_dtype.c
    test_multidevice.c
    test_llm_kernels.c
    test_portability.c
    benchmark.c
    bench_gemm.c
    bench_gemv_quant.c
    bench_attention.c
    test_qwen4_kernels.c
    test_mixed_dtype.c
    test_device_lib.c
    test_gateway.c
    test_runtime.c
    test_profile.c
    test_arch_guards.c
    test_perf_primitives.c
    test_launch_geometry.c
    test_async_copy.c
    test_pipeline.c
    test_native_interop.c
    bench_qwen4.c
    bench_vec_gemv.c
    bench_backends.c
    test_ab_harness.c
    test_cpu_isa_tiers.c
    test_device_calibration.c
    test_compile_cache.c
    test_kernel_pick.c
    test_dynamic_smem.c
    PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "${ACE_CXX_SOURCE_OPTIONS}"
)

# 1. C API contract tests
add_executable(test_api test_api.c)
target_link_libraries(test_api PRIVATE ace_test ace_core)

# 2. Device memory tests
add_executable(test_memory test_memory.c)
target_link_libraries(test_memory PRIVATE ace_test ace_core)

# 3. Kernel execution tests
add_executable(test_kernel test_kernel.c)
if(WIN32)
    target_link_libraries(test_kernel PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_kernel PRIVATE ace_test ace_core m)
endif()

# 4. Data type x operation matrix
add_executable(test_dtype test_dtype.c)
if(WIN32)
    target_link_libraries(test_dtype PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_dtype PRIVATE ace_test ace_core m)
endif()

# 5. Representative LLM kernels
add_executable(test_llm_kernels test_llm_kernels.c)
if(WIN32)
    target_link_libraries(test_llm_kernels PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_llm_kernels PRIVATE ace_test ace_core m)
endif()

# 6. Multi-device copy and launch tests
add_executable(test_multidevice test_multidevice.c)
if(WIN32)
    target_link_libraries(test_multidevice PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_multidevice PRIVATE ace_test ace_core m)
endif()

# 7. Portability tests (warp/subgroup + atomics, compiled as C++)
add_executable(test_portability test_portability.c)
if(WIN32)
    target_link_libraries(test_portability PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_portability PRIVATE ace_test ace_core m)
endif()

# 8. Bandwidth benchmark (manual)
add_executable(benchmark benchmark.c)
if(WIN32)
    target_link_libraries(benchmark PRIVATE ace_core)
else()
    target_link_libraries(benchmark PRIVATE ace_core m)
endif()

# 9. 原内置内核移出后的性能测试用例（manual，非 CTest）
#    bench_gemm        : tiled GEMM（FP32/FP16/BF16）、INT8 GEMM、MoE 分组 GEMM
#    bench_gemv_quant  : 量化 GEMV（Q8_PACKED / Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K）
add_executable(bench_gemm bench_gemm.c)
if(WIN32)
    target_link_libraries(bench_gemm PRIVATE ace_core)
else()
    target_link_libraries(bench_gemm PRIVATE ace_core m)
endif()

add_executable(bench_gemv_quant bench_gemv_quant.c)
if(WIN32)
    target_link_libraries(bench_gemv_quant PRIVATE ace_core)
else()
    target_link_libraries(bench_gemv_quant PRIVATE ace_core m)
endif()

# =============================================================================
# CTest
# =============================================================================

add_test(NAME API_Test COMMAND test_api)
set_tests_properties(API_Test PROPERTIES LABELS "Core;API" TIMEOUT 60)

add_test(NAME Memory_Test COMMAND test_memory)
set_tests_properties(Memory_Test PROPERTIES LABELS "Core;Memory" TIMEOUT 120)

add_test(NAME Kernel_Test COMMAND test_kernel)
set_tests_properties(Kernel_Test PROPERTIES LABELS "Core;Kernel" TIMEOUT 300)

add_test(NAME Data_Type_Test COMMAND test_dtype)
set_tests_properties(Data_Type_Test PROPERTIES LABELS "Core;DataType" TIMEOUT 300)

add_test(NAME LLM_Kernel_Test COMMAND test_llm_kernels)
set_tests_properties(LLM_Kernel_Test PROPERTIES LABELS "Core;LLM" TIMEOUT 300)

add_test(NAME MultiDevice_Test COMMAND test_multidevice)
set_tests_properties(MultiDevice_Test PROPERTIES LABELS "Core;MultiDevice" TIMEOUT 300)

add_test(NAME Portability_Test COMMAND test_portability)
set_tests_properties(Portability_Test PROPERTIES LABELS "Core;Portability" TIMEOUT 300)

# OPT-O01: portable dynamic shared memory (>48KB opt-in + carveout on CUDA/HIP)
add_executable(test_dynamic_smem test_dynamic_smem.c)
target_include_directories(test_dynamic_smem PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core)
if(WIN32)
    target_link_libraries(test_dynamic_smem PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_dynamic_smem PRIVATE ace_test ace_core m)
endif()
add_test(NAME Dynamic_Smem_Test COMMAND test_dynamic_smem)
set_tests_properties(Dynamic_Smem_Test PROPERTIES LABELS "Core;Memory" TIMEOUT 300)

add_executable(test_qwen4_kernels test_qwen4_kernels.c)
if(WIN32)
    target_link_libraries(test_qwen4_kernels PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_qwen4_kernels PRIVATE ace_test ace_core m)
endif()
add_test(NAME Qwen4_Kernel_Test COMMAND test_qwen4_kernels)
set_tests_properties(Qwen4_Kernel_Test PROPERTIES LABELS "Core;LLM;Qwen4" TIMEOUT 300)

add_executable(test_mixed_dtype test_mixed_dtype.c)
if(WIN32)
    target_link_libraries(test_mixed_dtype PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_mixed_dtype PRIVATE ace_test ace_core m)
endif()
add_test(NAME Mixed_Dtype_Test COMMAND test_mixed_dtype)
set_tests_properties(Mixed_Dtype_Test PROPERTIES LABELS "Core;DataType;Mixed" TIMEOUT 300)

add_executable(test_device_lib test_device_lib.c)
if(WIN32)
    target_link_libraries(test_device_lib PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_device_lib PRIVATE ace_test ace_core m)
endif()
add_test(NAME Device_Lib_Test COMMAND test_device_lib)
set_tests_properties(Device_Lib_Test PROPERTIES LABELS "Core;Kernel;DeviceLib" TIMEOUT 300)

# Unified launch gateway test: hot-kernel routing + native fallback + stats.
add_executable(test_gateway test_gateway.c)
target_compile_definitions(test_gateway PRIVATE
    ACE_TEST_BACKEND_DIR="${PROJECT_BINARY_DIR}/lib")
if(WIN32)
    target_link_libraries(test_gateway PRIVATE ace_core)
else()
    target_link_libraries(test_gateway PRIVATE ace_core m)
endif()
add_test(NAME Gateway_Test COMMAND test_gateway)
set_tests_properties(Gateway_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# Cross-backend runtime contract test: device props, capability macros,
# stream/event lifecycle, async invoke fallback, native wrap ownership.
add_executable(test_runtime test_runtime.c)
if(WIN32)
    target_link_libraries(test_runtime PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_runtime PRIVATE ace_test ace_core m)
endif()
add_test(NAME Runtime_Test COMMAND test_runtime)
set_tests_properties(Runtime_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# OPT-C04: JIT-injected device-independent arch guard macros (ACE_ARCH_IS /
# ACE_ARCH_AT_LEAST / ACE_WAVE_SIZE) must match the framework mapping table.
add_executable(test_arch_guards test_arch_guards.c)
if(WIN32)
    target_link_libraries(test_arch_guards PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_arch_guards PRIVATE ace_test ace_core m)
endif()
add_test(NAME Arch_Guards_Test COMMAND test_arch_guards)
set_tests_properties(Arch_Guards_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# OPT-A09: internal device self-calibration consistency (subgroup self-probe
# view matches kernel wave macros; shuffle reduce semantics; env override;
# effective-parallelism probe, persisted cache and ACE_CALIBRATION=0 override).
add_executable(test_device_calibration test_device_calibration.c)
if(WIN32)
    target_link_libraries(test_device_calibration PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_device_calibration PRIVATE ace_test ace_core m)
endif()
target_include_directories(test_device_calibration PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core)
add_test(NAME Device_Calibration_Test COMMAND test_device_calibration)
set_tests_properties(Device_Calibration_Test PROPERTIES
    ENVIRONMENT "ACE_CALIBRATION_PERSIST=0"
    LABELS "Core;Runtime" TIMEOUT 180)
add_test(NAME Calibration_Persist_Write_Test COMMAND test_device_calibration persist_write)
set_tests_properties(Calibration_Persist_Write_Test PROPERTIES
    ENVIRONMENT "ACE_CALIBRATION=1;ACE_CALIBRATION_PERSIST=1;ACE_CALIBRATION_DIR=${CMAKE_BINARY_DIR}/test_calibration_persist"
    FIXTURES_SETUP CalibPersist
    LABELS "Core;Runtime" TIMEOUT 180)
add_test(NAME Calibration_Persist_Read_Test COMMAND test_device_calibration persist_read)
set_tests_properties(Calibration_Persist_Read_Test PROPERTIES
    ENVIRONMENT "ACE_CALIBRATION=1;ACE_CALIBRATION_PERSIST=1;ACE_CALIBRATION_DIR=${CMAKE_BINARY_DIR}/test_calibration_persist"
    FIXTURES_REQUIRED CalibPersist
    LABELS "Core;Runtime" TIMEOUT 180)
add_test(NAME Calibration_Disabled_Test COMMAND test_device_calibration disabled)
set_tests_properties(Calibration_Disabled_Test PROPERTIES
    ENVIRONMENT "ACE_CALIBRATION=0;ACE_CALIBRATION_DIR=${CMAKE_BINARY_DIR}/test_calibration_disabled"
    LABELS "Core;Runtime" TIMEOUT 120)

# OPT-C11: persistent cross-process compiled-artifact cache (CUDA/HIP/OpenCL/
# Vulkan): cold store, warm hit, corrupt fallback, ACE_CACHE=0, key isolation.
add_executable(test_compile_cache test_compile_cache.c)
if(WIN32)
    target_link_libraries(test_compile_cache PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_compile_cache PRIVATE ace_test ace_core m)
endif()
add_test(NAME Compile_Cache_Test COMMAND test_compile_cache)
set_tests_properties(Compile_Cache_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 180)

# OPT-O03/M04/M05: portable perf primitives — device-derived persistent grid
# suggestion (ace_device_suggest_grid), non-temporal load / prefetch
# (k_nt_load / k_prefetch), and bank-conflict layout helpers (k_swizzle_xor /
# k_lds_pad) must behave identically across all backends.
add_executable(test_perf_primitives test_perf_primitives.c)
if(WIN32)
    target_link_libraries(test_perf_primitives PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_perf_primitives PRIVATE ace_test ace_core m)
endif()
add_test(NAME Perf_Primitives_Test COMMAND test_perf_primitives)
set_tests_properties(Perf_Primitives_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# OPT-O02/B16: core-internal device-agnostic 1D launch geometry policy.
add_executable(test_launch_geometry test_launch_geometry.c)
if(WIN32)
    target_link_libraries(test_launch_geometry PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_launch_geometry PRIVATE ace_test ace_core m)
endif()
add_test(NAME Launch_Geometry_Test COMMAND test_launch_geometry)

# OPT-O12 / OPT-A04：内部自动调优与校准工具测试
set_source_files_properties(test_autotune.c bench_autotune.c PROPERTIES LANGUAGE CXX)
add_executable(test_autotune test_autotune.c)
if(WIN32)
    target_link_libraries(test_autotune PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_autotune PRIVATE ace_test ace_core m)
endif()
target_include_directories(test_autotune PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core)
add_test(NAME Autotune_Unit_Test COMMAND test_autotune unit)
set_tests_properties(Autotune_Unit_Test PROPERTIES
    ENVIRONMENT "ACE_AUTOTUNE=0;ACE_AUTOTUNE_PERSIST=0")
add_test(NAME Autotune_Online_Test COMMAND test_autotune online)
set_tests_properties(Autotune_Online_Test PROPERTIES
    ENVIRONMENT "ACE_AUTOTUNE=1;ACE_AUTOTUNE_HOT=4;ACE_AUTOTUNE_PERSIST=0;ACE_AUTOTUNE_REPEATS=4")
add_test(NAME Autotune_Bench_Test COMMAND bench_autotune cpu)
add_test(NAME Calibration_Tool_Test
    COMMAND $<TARGET_FILE:ace_tune_configs> --device cpu:0 --kernel at_block_sum
            --shapes 4096,16384 --repeats 4
            --out ${CMAKE_BINARY_DIR}/test_calibration_cpu.tbl)

# ace_kernel_launch_pick: 等价候选自动择优（语义/缓存/剖析隔离/持久化）
add_executable(test_kernel_pick test_kernel_pick.c)
if(WIN32)
    target_link_libraries(test_kernel_pick PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_kernel_pick PRIVATE ace_test ace_core m)
endif()
target_include_directories(test_kernel_pick PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core)
add_test(NAME Pick_Online_Test COMMAND test_kernel_pick online)
set_tests_properties(Pick_Online_Test PROPERTIES
    ENVIRONMENT "ACE_AUTOTUNE=1;ACE_AUTOTUNE_HOT=4;ACE_AUTOTUNE_PERSIST=0"
    LABELS "Core;Autotune")
add_test(NAME Pick_Disabled_Test COMMAND test_kernel_pick disabled)
set_tests_properties(Pick_Disabled_Test PROPERTIES
    ENVIRONMENT "ACE_AUTOTUNE=0;ACE_AUTOTUNE_PERSIST=0"
    LABELS "Core;Autotune")
add_test(NAME Pick_Persist_Write_Test COMMAND test_kernel_pick persist_write)
set_tests_properties(Pick_Persist_Write_Test PROPERTIES
    ENVIRONMENT "ACE_AUTOTUNE=1;ACE_AUTOTUNE_PERSIST=1;ACE_AUTOTUNE_DIR=${CMAKE_BINARY_DIR}/test_pick_persist"
    FIXTURES_SETUP PickPersist
    LABELS "Core;Autotune")
add_test(NAME Pick_Persist_Read_Test COMMAND test_kernel_pick persist_read)
set_tests_properties(Pick_Persist_Read_Test PROPERTIES
    ENVIRONMENT "ACE_AUTOTUNE=1;ACE_AUTOTUNE_PERSIST=1;ACE_AUTOTUNE_DIR=${CMAKE_BINARY_DIR}/test_pick_persist"
    FIXTURES_REQUIRED PickPersist
    LABELS "Core;Autotune")

add_executable(bench_autotune bench_autotune.c)
if(WIN32)
    target_link_libraries(bench_autotune PRIVATE ace_core)
else()
    target_link_libraries(bench_autotune PRIVATE ace_core m)
endif()
target_include_directories(bench_autotune PRIVATE
    ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/core)
set_tests_properties(Launch_Geometry_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# OPT-M08: portable async global->shared copy primitive group (five backends).
add_executable(test_async_copy test_async_copy.c)
if(WIN32)
    target_link_libraries(test_async_copy PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_async_copy PRIVATE ace_test ace_core m)
endif()
add_test(NAME Async_Copy_Test COMMAND test_async_copy)
set_tests_properties(Async_Copy_Test PROPERTIES LABELS "Core;Kernel;Portability" TIMEOUT 180)

# OPT-B02: portable double-buffered global->shared pipeline over OPT-M08.
add_executable(test_pipeline test_pipeline.c)
if(WIN32)
    target_link_libraries(test_pipeline PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_pipeline PRIVATE ace_test ace_core m)
endif()
add_test(NAME Pipeline_Test COMMAND test_pipeline)
set_tests_properties(Pipeline_Test PROPERTIES LABELS "Core;Kernel;Portability" TIMEOUT 180)

# OPT-M09: core-internal device buffer reuse pool (correctness + A/B benchmark).
add_executable(test_buffer_pool test_buffer_pool.c)
if(WIN32)
    target_link_libraries(test_buffer_pool PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_buffer_pool PRIVATE ace_test ace_core m)
endif()
add_test(NAME Buffer_Pool_Test COMMAND test_buffer_pool)
set_tests_properties(Buffer_Pool_Test PROPERTIES LABELS "Core;Memory" TIMEOUT 180)

add_executable(bench_buffer_pool bench_buffer_pool.c)
target_link_libraries(bench_buffer_pool PRIVATE ace_core)

# OPT-T09: CPU ISA layered dispatch — capability-bit sanity, dot4_i8 parity
# against the portable reference (native AND base-downgraded paths).
# Registered twice: default env and with ACE_FORCE_CPU_ISA=base override.
add_executable(test_cpu_isa test_cpu_isa.c)
if(WIN32)
    target_link_libraries(test_cpu_isa PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_cpu_isa PRIVATE ace_test ace_core m)
endif()
add_test(NAME Cpu_Isa_Test COMMAND test_cpu_isa)
set_tests_properties(Cpu_Isa_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)
add_test(NAME Cpu_Isa_Force_Base_Test COMMAND test_cpu_isa)
set_tests_properties(Cpu_Isa_Force_Base_Test PROPERTIES
    ENVIRONMENT "ACE_FORCE_CPU_ISA=base" LABELS "Core;Runtime" TIMEOUT 120)

# Kernel profiling callback contract test: host-side immediate records,
# device-side async timing (graceful degradation), callback disable.
add_executable(test_profile test_profile.c)
if(WIN32)
    target_link_libraries(test_profile PRIVATE ace_test ace_core)
else()
    target_link_libraries(test_profile PRIVATE ace_test ace_core m)
endif()
add_test(NAME Profile_Test COMMAND test_profile)
set_tests_properties(Profile_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 120)

# OPT-A06: reproducible A/B harness — restart-per-arm, median of N, output-equality gate.
add_executable(test_ab_harness test_ab_harness.c)
target_include_directories(test_ab_harness PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib)
if(WIN32)
    target_link_libraries(test_ab_harness PRIVATE ace_core)
else()
    target_link_libraries(test_ab_harness PRIVATE ace_core m)
endif()
add_test(NAME AB_Harness_Test COMMAND test_ab_harness)
set_tests_properties(AB_Harness_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 180)

# OPT-B17: CPU kernel ISA multiversioning — base vs AVX2+FMA tier bit-equivalence
# gate (restart-per-arm; covers range path, k_fma, mixed dtype, blocked path,
# device-lib helper and double instantiation).
add_executable(test_cpu_isa_tiers test_cpu_isa_tiers.c)
target_include_directories(test_cpu_isa_tiers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lib)
if(WIN32)
    target_link_libraries(test_cpu_isa_tiers PRIVATE ace_core)
else()
    target_link_libraries(test_cpu_isa_tiers PRIVATE ace_core m)
endif()
add_test(NAME CPU_ISA_Tiers_Test COMMAND test_cpu_isa_tiers)
set_tests_properties(CPU_ISA_Tiers_Test PROPERTIES LABELS "Core;Runtime" TIMEOUT 180)

# Native interop test (HIP): verify external stream/pointer wrapping and async custom launch.
find_path(_TEST_HIP_INCLUDE hip/hip_runtime.h HINTS /opt/rocm /usr/local /usr PATH_SUFFIXES include)
find_library(_TEST_HIP_RT amdhip64 HINTS /opt/rocm/lib /usr/local/lib /usr/lib)
if(_TEST_HIP_INCLUDE AND _TEST_HIP_RT)
  add_executable(test_native_interop test_native_interop.c)
  target_include_directories(test_native_interop PRIVATE ${_TEST_HIP_INCLUDE} ${PROJECT_SOURCE_DIR}/include)
  target_compile_definitions(test_native_interop PRIVATE TEST_NATIVE_INTEROP_HIP=1 __HIP_PLATFORM_AMD__=1)
  target_link_libraries(test_native_interop PRIVATE ace_test ace_core ${_TEST_HIP_RT})
  add_test(NAME Native_Interop_Test COMMAND test_native_interop)
  set_tests_properties(Native_Interop_Test PROPERTIES LABELS "Core;Runtime;HIP" TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

add_executable(bench_qwen4 bench_qwen4.c)
if(WIN32)
    target_link_libraries(bench_qwen4 PRIVATE ace_core)
else()
    target_link_libraries(bench_qwen4 PRIVATE ace_core m)
endif()

add_executable(bench_vec_gemv bench_vec_gemv.c)
if(WIN32)
    target_link_libraries(bench_vec_gemv PRIVATE ace_core)
else()
    target_link_libraries(bench_vec_gemv PRIVATE ace_core m)
endif()

add_executable(bench_attention bench_attention.c)
if(WIN32)
    target_link_libraries(bench_attention PRIVATE ace_core)
else()
    target_link_libraries(bench_attention PRIVATE ace_core m)
endif()

# 跨后端逐段性能对比基准（launch/event/mem/compute/compile/gateway/cross-device）
add_executable(bench_backends bench_backends.c)
if(WIN32)
    target_link_libraries(bench_backends PRIVATE ace_core)
else()
    target_link_libraries(bench_backends PRIVATE ace_core m)
endif()

# OPT-O06: launch floor — N×sync vs batched async+single sync vs graph replay
set_source_files_properties(bench_launch_floor.c bench_launch_geometry.c PROPERTIES LANGUAGE CXX)
add_executable(bench_launch_floor bench_launch_floor.c)
if(WIN32)
    target_link_libraries(bench_launch_floor PRIVATE ace_core)
else()
    target_link_libraries(bench_launch_floor PRIVATE ace_core m)
endif()

add_executable(bench_launch_geometry bench_launch_geometry.c)
if(WIN32)
    target_link_libraries(bench_launch_geometry PRIVATE ace_core)
else()
    target_link_libraries(bench_launch_geometry PRIVATE ace_core m)
endif()

# =============================================================================
# Custom targets
# =============================================================================

add_custom_target(test-quick
    COMMAND ${CMAKE_CTEST_COMMAND} -L "API|Memory" --output-on-failure
    DEPENDS test_api test_memory
    COMMENT "Running quick API and memory tests..."
)

add_custom_target(test-all
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS test_api test_memory test_kernel test_dtype test_llm_kernels test_multidevice
            test_portability test_qwen4_kernels test_mixed_dtype test_device_lib
            test_gateway test_runtime test_profile
    COMMENT "Running all tests..."
)
if(TARGET test_native_interop)
  add_dependencies(test-all test_native_interop)
endif()

add_custom_target(test-benchmark
    COMMAND benchmark
    COMMAND bench_gemm
    COMMAND bench_gemv_quant
    COMMAND bench_qwen4
    COMMAND bench_vec_gemv
    COMMAND bench_attention
    COMMAND bench_backends
    COMMAND bench_launch_floor
    COMMAND bench_launch_geometry CPU
    COMMAND bench_buffer_pool CPU on
    COMMAND bench_buffer_pool CPU off
    DEPENDS benchmark bench_gemm bench_gemv_quant bench_qwen4 bench_vec_gemv bench_attention bench_backends bench_launch_floor bench_launch_geometry bench_buffer_pool
    COMMENT "Running benchmarks..."
)
