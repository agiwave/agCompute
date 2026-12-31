# =============================================================================
# AgCompute Vulkan Backend
# =============================================================================

find_package(Vulkan QUIET)

if(Vulkan_FOUND)
    add_library(ace_be_vulkan SHARED
        vulkan_backend.c
        vulkan_device.c
        vulkan_device_features.c
        vulkan_memory.c
        vulkan_kernel.c
        vulkan_runtime_ext.c
        vulkan_type_utils.c
        vulkan_dtype_table.c
        vulkan_kernel_ops_table.c
        vulkan_wait.c
    )

    target_include_directories(ace_be_vulkan
        PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${PROJECT_SOURCE_DIR}/src
            ${Vulkan_INCLUDE_DIRS}
    )

    target_compile_definitions(ace_be_vulkan PRIVATE
        ACE_BACKEND_EXPORTS
        VULKAN_AVAILABLE=1
    )

    # 查找 shaderc（不同发行版库名可能是 shaderc_shared 或 shaderc）
    find_library(SHADERC_LIB
        NAMES shaderc_shared shaderc
        HINTS
            $ENV{VULKAN_SDK}/Lib
            $ENV{VULKAN_SDK}/lib
            /usr/lib
            /usr/local/lib
            "C:/VulkanSDK/*/Lib"
    )
    find_path(SHADERC_INCLUDE_DIR shaderc/shaderc.h
        HINTS
            $ENV{VULKAN_SDK}/Include
            $ENV{VULKAN_SDK}/include
            /usr/include
            /usr/local/include
            "C:/VulkanSDK/*/Include"
    )

    if(SHADERC_LIB AND SHADERC_INCLUDE_DIR)
        target_compile_definitions(ace_be_vulkan PRIVATE SHADERC_AVAILABLE=1)
        target_include_directories(ace_be_vulkan PRIVATE ${SHADERC_INCLUDE_DIR})
        target_link_libraries(ace_be_vulkan PRIVATE ${SHADERC_LIB})
        # Windows 下 shaderc_shared.dll 不在系统 PATH 时，随后端 DLL 一起部署
        if(WIN32)
            get_filename_component(_shaderc_lib_dir "${SHADERC_LIB}" DIRECTORY)
            foreach(_shaderc_bin "${_shaderc_lib_dir}/../Bin/shaderc_shared.dll"
                                 "${_shaderc_lib_dir}/../bin/shaderc_shared.dll")
                if(EXISTS "${_shaderc_bin}")
                    add_custom_command(TARGET ace_be_vulkan POST_BUILD
                        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            "${_shaderc_bin}" "$<TARGET_FILE_DIR:ace_be_vulkan>"
                    )
                    break()
                endif()
            endforeach()
        endif()
        message(STATUS "shaderc found (${SHADERC_LIB}) - Vulkan backend will support SPIR-V compilation")
    elseif(SHADERC_LIB)
        message(STATUS "shaderc library found but shaderc/shaderc.h missing - SPIR-V compilation disabled")
    else()
        message(STATUS "shaderc not found - Vulkan backend will work but cannot compile shaders")
    endif()

    target_link_libraries(ace_be_vulkan PRIVATE
        Vulkan::Vulkan
        ace_core
    )

    set_target_properties(ace_be_vulkan PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        OUTPUT_NAME ace_be_vulkan
        EXPORT_NAME ace_be_vulkan
    )

    # 安装
    install(TARGETS ace_be_vulkan
        EXPORT ${PROJECT_NAME}Targets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
else()
    message(STATUS "Vulkan SDK not found - Vulkan backend disabled")
    add_library(ace_be_vulkan INTERFACE)
endif()
