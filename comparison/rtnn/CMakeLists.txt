# This comparison is deliberately isolated from the production target.
if(NOT GSPH_HEADLESS OR NOT GSPH_USE_REGISTER_SMS OR GSPH_ENABLE_SAME_CELL_PAIR_FORCE OR GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE)
    message(FATAL_ERROR "Configure the RTNN comparison with the default register kernels and GSPH_HEADLESS=ON")
endif()
# The CUDA-only comparisons do not need an RTNN or OptiX checkout.
if(NOT GSPH_BUILD_RTNN)
    target_include_directories(gsph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_definitions(gsph PRIVATE GSPH_COMPARE_REPLAY=1)
    include(sph_backends.cmake)
    include(kernel_timing.cmake)
    return()
endif()
set(RTNN_ROOT "${PROJECT_SOURCE_DIR}/reference/rtnn" CACHE PATH "RTNN source checkout")
set(search "${RTNN_ROOT}/src/optixNSearch")
if(NOT EXISTS "${search}/aabb.cu" OR NOT EXISTS "${RTNN_ROOT}/include/optix.h")
    message(FATAL_ERROR "Set RTNN_ROOT to the supplied RTNN repository")
endif()

# OptiX resolves its own device intrinsics when it JITs the PTX at startup.
list(GET CMAKE_CUDA_ARCHITECTURES 0 arch)
string(REGEX REPLACE "-(real|virtual)$" "" arch "${arch}")
set(ptx "${CMAKE_CURRENT_BINARY_DIR}/rtnn.ptx")
set(ptx_flags --ptx --relocatable-device-code=true --use_fast_math -std=c++17
              "-arch=compute_${arch}")
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    list(APPEND ptx_flags --skip-ptx-semantics-check)
endif()
if(MSVC)
    get_filename_component(host_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    list(APPEND ptx_flags "-ccbin=${host_bin}" -Xcompiler=/utf-8)
endif()
add_custom_command(OUTPUT "${ptx}"
    COMMAND "${CMAKE_CUDA_COMPILER}" ${ptx_flags}
        "-I${RTNN_ROOT}/include" "-I${PROJECT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/rtnn_device.cu" -o "${ptx}"
    DEPENDS rtnn_device.cu rtnn_params.h "${PROJECT_SOURCE_DIR}/src/core/cuda_math.cuh"
        "${PROJECT_SOURCE_DIR}/src/core/sph_parameter.h" "${RTNN_ROOT}/include/optix.h"
    VERBATIM)
add_custom_target(rtnn_programs DEPENDS "${ptx}")

add_executable(gsph_rtnn ${gsph_SOURCES} optix_host.cpp rtnn.cu list_force.cu "${search}/aabb.cu")
add_dependencies(gsph_rtnn rtnn_programs)
target_compile_features(gsph_rtnn PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(gsph_rtnn PRIVATE "${PROJECT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}" "${RTNN_ROOT}/include" "${RTNN_ROOT}/src" "${search}")
target_compile_definitions(gsph_rtnn PRIVATE GSPH_RTNN=1 GSPH_HEADLESS=1
    GSPH_PROJECT_ROOT_DIR="${PROJECT_SOURCE_DIR}" GSPH_RTNN_PTX_PATH="${ptx}")
target_compile_options(gsph_rtnn PRIVATE "$<TARGET_PROPERTY:gsph,COMPILE_OPTIONS>")
target_link_libraries(gsph_rtnn PRIVATE CUDA::cudart CUDA::cuda_driver JsonCpp::JsonCpp)
set_target_properties(gsph_rtnn PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
    INTERPROCEDURAL_OPTIMIZATION_RELEASE "${GSPH_ENABLE_IPO}"
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO "${GSPH_ENABLE_IPO}"
    VS_DEBUGGER_WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
target_sources(gsph PRIVATE grid_range.cu replay.h)
target_include_directories(gsph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
foreach(target IN ITEMS gsph gsph_rtnn)
    target_sources(${target} PRIVATE frozen_range.cu)
    target_compile_definitions(${target} PRIVATE GSPH_COMPARE_RANGE=1 GSPH_COMPARE_REPLAY=1)
endforeach()

add_subdirectory(basic)
include(sph_backends.cmake)
include(kernel_timing.cmake)

option(GSPH_BUILD_RTNN_PROBE "Enable the original RTNN fixed-lattice diagnostic" OFF)
if(GSPH_BUILD_RTNN_PROBE)
    include(probe.cmake)
endif()

if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    add_test(NAME rtnn_sph_validation COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/validate.py" "$<TARGET_FILE:gsph>" "$<TARGET_FILE:gsph_rtnn>")
    # Exercise direct traversal, cached rows and a deliberately undersized
    # cache that forces a mixture of list evaluation and exact re-tracing.
    foreach(mode IN ITEMS morton_cache first_hit_fallback)
        add_test(NAME rtnn_${mode} COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/validate.py" "$<TARGET_FILE:gsph>" "$<TARGET_FILE:gsph_rtnn>")
    endforeach()
    set_tests_properties(rtnn_sph_validation rtnn_morton_cache rtnn_first_hit_fallback
        PROPERTIES LABELS "cuda;optix" TIMEOUT 300 RUN_SERIAL TRUE)
    set_tests_properties(rtnn_sph_validation PROPERTIES ENVIRONMENT
        "GSPH_RTNN_FIRST_HIT=1;GSPH_RTNN_CACHE=0;GSPH_RANGE_ONLY=0")
    set_tests_properties(rtnn_morton_cache PROPERTIES ENVIRONMENT
        "GSPH_RTNN_FIRST_HIT=0;GSPH_RTNN_CACHE=1536;GSPH_RANGE_ONLY=0")
    set_tests_properties(rtnn_first_hit_fallback PROPERTIES ENVIRONMENT
        "GSPH_RTNN_FIRST_HIT=1;GSPH_RTNN_CACHE=96;GSPH_RANGE_ONLY=0")
endif()
