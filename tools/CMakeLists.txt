# =============================================================================
# AgCompute calibration tools (OPT-A04)
# =============================================================================

# ACE_KERNEL 展开依赖 C++20；与 tests 一致显式以 C++ 编译 .c 源文件
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    set(ACE_TOOL_CXX_OPTIONS -x c++)
    set_source_files_properties(ace_tune_configs.c
        PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "${ACE_TOOL_CXX_OPTIONS}")
else()
    set_source_files_properties(ace_tune_configs.c PROPERTIES LANGUAGE CXX)
endif()

add_executable(ace_tune_configs ace_tune_configs.c)
if(WIN32)
    target_link_libraries(ace_tune_configs PRIVATE ace_core)
else()
    target_link_libraries(ace_tune_configs PRIVATE ace_core m)
endif()
target_include_directories(ace_tune_configs PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/src/core)
