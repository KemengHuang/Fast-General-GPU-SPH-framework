# The other OptiX targets still use the supplied RTNN 7.1 headers.
set(GSPH_OPTIX8_ROOT "${PROJECT_SOURCE_DIR}/build/references/optix-dev" CACHE PATH "NVIDIA optix-dev v8.0.0")
set(hiprt_dir "${CMAKE_CURRENT_LIST_DIR}")
set(optix8 "${GSPH_OPTIX8_ROOT}/include")
if(NOT EXISTS "${optix8}/optix.h")
    message(FATAL_ERROR "Set GSPH_OPTIX8_ROOT to the optix-dev v8.0.0 checkout")
endif()
set(hiprt_ptx "${CMAKE_CURRENT_BINARY_DIR}/hiprt_optix.ptx")
set(timed_ptx "${CMAKE_CURRENT_BINARY_DIR}/hiprt_timed.ptx")
add_custom_command(OUTPUT "${hiprt_ptx}" "${timed_ptx}"
    COMMAND "${CMAKE_CUDA_COMPILER}" ${ptx_flags} "-I${optix8}" "-I${PROJECT_SOURCE_DIR}/src"
        "${hiprt_dir}/device.cu" -o "${hiprt_ptx}"
    COMMAND "${CMAKE_CUDA_COMPILER}" ${ptx_flags} "-I${optix8}" "-I${PROJECT_SOURCE_DIR}/src"
        -DGSPH_SKIP_COUNTS=1 "${hiprt_dir}/device.cu" -o "${timed_ptx}"
    DEPENDS hiprt/device.cu hiprt/params.h "${PROJECT_SOURCE_DIR}/src/core/cuda_math.cuh"
        "${PROJECT_SOURCE_DIR}/src/core/sph_parameter.h" "${optix8}/optix.h"
    VERBATIM)
add_custom_target(hiprt_optix_programs DEPENDS "${hiprt_ptx}" "${timed_ptx}")
add_dependencies(gsph_hiprt_optix hiprt_optix_programs)
target_sources(gsph_hiprt_optix PRIVATE optix_host.cpp hiprt/system.cu)
target_include_directories(gsph_hiprt_optix PRIVATE "${optix8}" "${search}")
target_compile_definitions(gsph_hiprt_optix PRIVATE GSPH_HIPRT_TIMED_PTX="${timed_ptx}" GSPH_RTNN_PTX_PATH="${hiprt_ptx}")
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    foreach(mode IN ITEMS reference fused ordered fast_build)
        add_test(NAME hiprt_${mode} COMMAND Python3::Interpreter "${hiprt_dir}/validate.py"
                 "$<TARGET_FILE:gsph>" "$<TARGET_FILE:gsph_hiprt_optix>")
        set_tests_properties(hiprt_${mode} PROPERTIES TIMEOUT 300 LABELS "cuda;optix" RUN_SERIAL TRUE)
    endforeach()
    set_tests_properties(hiprt_reference PROPERTIES ENVIRONMENT
        "GSPH_HIPRT_FUSED=0;GSPH_HIPRT_FAST_TRACE=0;GSPH_HIPRT_MORTON=0")
    set_tests_properties(hiprt_fast_build PROPERTIES ENVIRONMENT
        "GSPH_HIPRT_FUSED=1;GSPH_HIPRT_FAST_TRACE=0;GSPH_HIPRT_MORTON=0")
    set_tests_properties(hiprt_fused PROPERTIES ENVIRONMENT
        "GSPH_HIPRT_FUSED=1;GSPH_HIPRT_FAST_TRACE=1;GSPH_HIPRT_MORTON=0")
    set_tests_properties(hiprt_ordered PROPERTIES ENVIRONMENT
        "GSPH_HIPRT_FUSED=1;GSPH_HIPRT_FAST_TRACE=1;GSPH_HIPRT_MORTON=1")
endif()
