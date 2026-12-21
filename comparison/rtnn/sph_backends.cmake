option(GSPH_BUILD_GRANIT "Build the GRANIT SPH neighbor adapter" OFF)
option(GSPH_GRANIT_SINGLE_PASS "Keep GRANIT ContactPair output and expand it to CSR (requires enough memory)" OFF)
option(GSPH_BUILD_DXR "Build the RayTracedSPH DXR 1.1 adapter" OFF)

function(add_sph_backend name)
    set(target "gsph_${name}")
    string(TOUPPER "${name}" define)
    add_executable(${target} ${gsph_SOURCES} replay.h)
    target_compile_features(${target} PRIVATE cxx_std_17 cuda_std_17)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_definitions(${target} PRIVATE GSPH_${define}=1 GSPH_HEADLESS=1
        GSPH_PROJECT_ROOT_DIR="${PROJECT_SOURCE_DIR}" GSPH_COMPARE_REPLAY=1)
    target_compile_options(${target} PRIVATE "$<TARGET_PROPERTY:gsph,COMPILE_OPTIONS>")
    target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cuda_driver JsonCpp::JsonCpp)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
        INTERPROCEDURAL_OPTIMIZATION_RELEASE "${GSPH_ENABLE_IPO}"
        INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO "${GSPH_ENABLE_IPO}")
    if(BUILD_TESTING AND Python3_Interpreter_FOUND AND NOT name STREQUAL "hiprt_optix")
        add_test(NAME ${name}_validation COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/check_backends.py"
            "$<TARGET_FILE:gsph>" "$<TARGET_FILE:${target}>")
        set_tests_properties(${name}_validation PROPERTIES TIMEOUT 300 LABELS "cuda;${name}" RUN_SERIAL TRUE)
    endif()
endfunction()

function(add_csr_backend name)
    add_sph_backend(${name})
    target_compile_definitions(gsph_${name} PRIVATE GSPH_COMPARE_CSR=1)
    target_sources(gsph_${name} PRIVATE cunsearch/system.cu granit/gather.cu)
    if(BUILD_TESTING AND Python3_Interpreter_FOUND AND NOT name STREQUAL "grid_csr")
        add_test(NAME ${name}_sorted_validation COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/check_backends.py"
            "$<TARGET_FILE:gsph>" "$<TARGET_FILE:gsph_${name}>")
        set_tests_properties(${name}_sorted_validation PROPERTIES ENVIRONMENT "GSPH_CSR_REORDER=1"
            TIMEOUT 300 LABELS "cuda;${name}" RUN_SERIAL TRUE)
        add_test(NAME ${name}_per_particle COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/hiprt/validate.py"
            "$<TARGET_FILE:gsph>" "$<TARGET_FILE:gsph_${name}>")
        set_tests_properties(${name}_per_particle PROPERTIES TIMEOUT 300 LABELS "cuda;${name}" RUN_SERIAL TRUE)
        set_tests_properties(${name}_validation ${name}_per_particle PROPERTIES ENVIRONMENT "GSPH_CSR_REORDER=0")
    endif()
endfunction()

if(GSPH_BUILD_PERIDYNO)
    add_sph_backend(peridyno)
    target_compile_definitions(gsph_peridyno PRIVATE GSPH_COMPARE_CSR=1)
    target_sources(gsph_peridyno PRIVATE peridyno/system.cu peridyno/morton.cu granit/gather.cu)
    include(peridyno/backend.cmake)
    if(BUILD_TESTING AND Python3_Interpreter_FOUND)
        set_tests_properties(peridyno_validation PROPERTIES ENVIRONMENT
            "GSPH_PERI_PATH=csr;GSPH_PERI_ORDER=morton;GSPH_PERI_TIMED=0")
        foreach(path IN ITEMS csr direct tiled)
            add_test(NAME peridyno_${path}_per_particle COMMAND Python3::Interpreter
                "${CMAKE_CURRENT_SOURCE_DIR}/hiprt/validate.py"
                "$<TARGET_FILE:gsph>" "$<TARGET_FILE:gsph_peridyno>")
            set_tests_properties(peridyno_${path}_per_particle PROPERTIES TIMEOUT 300
                LABELS "cuda;peridyno" RUN_SERIAL TRUE ENVIRONMENT
                "GSPH_PERI_PATH=${path};GSPH_PERI_ORDER=none;GSPH_PERI_TIMED=0")
        endforeach()
    endif()
endif()

if(GSPH_BUILD_CUNSEARCH)
    include(cunsearch/library.cmake)
    add_csr_backend(cunsearch)
    target_link_libraries(gsph_cunsearch PRIVATE gsph_cun_lib)
endif()
if(GSPH_BUILD_TREENS_CUDA)
    add_csr_backend(treens_cuda)
    target_sources(gsph_treens_cuda PRIVATE cunsearch/tree.cu)
endif()
if(GSPH_BUILD_GRID_CSR)
    add_csr_backend(grid_csr)
    target_sources(gsph_grid_csr PRIVATE cunsearch/grid_csr.cu grid_range.cu)
endif()

option(GSPH_BUILD_HIPRT_OPTIX "Port GPUOpen SPH traversal to NVIDIA OptiX 8" OFF)
if(GSPH_BUILD_HIPRT_OPTIX)
    add_sph_backend(hiprt_optix)
    include(hiprt/backend.cmake)
endif()

if(GSPH_BUILD_DXR)
    add_sph_backend(dxr)
    include(dxr/dxr.cmake)
endif()

if(GSPH_BUILD_GRANIT)
    add_sph_backend(granit)
    add_sph_backend(granit_lbvh)
    set(GRANIT_ROOT "${PROJECT_SOURCE_DIR}/build/references/GRANIT" CACHE PATH "GRANIT checkout")
    set(granit_rt "${GRANIT_ROOT}/src/core/neighbor/rt")
    set(local "${CMAKE_CURRENT_SOURCE_DIR}/granit")
    set(shader "${granit_rt}/rt_device.cu")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader}")
    file(READ "${shader}" source)
    include(granit/lbvh.cmake)
    set(extra_ptx_flags)
    set(extra_deps)
    if(GSPH_GRANIT_SINGLE_PASS)
        # Use the original RT any-hit and CUDA pair-emission kernels, plus
        # the exact upstream pair layout and the two pair-to-CSR kernels.
        set(types_file "${granit_rt}/../neighbor_types.h")
        set(csr_file "${lbvh_dir}/lbvh_sph.cuh")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${types_file}" "${csr_file}")
        file(READ "${types_file}" pair_types)
        file(READ "${csr_file}" csr_code)
        granit_extract(pair_type pair_types "struct ContactPair {" "// Contact List Buffer")
        granit_extract(csr csr_code "__global__ void sph_count_rows_kernel" "__global__ void sph_cache_motion_kernel")
        set(pair_header "${CMAKE_CURRENT_BINARY_DIR}/granit_pair_type.cuh")
        file(CONFIGURE OUTPUT "${pair_header}" CONTENT "${pair_type}" @ONLY NEWLINE_STYLE LF)
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/granit_csr.cuh" CONTENT "${csr}" @ONLY NEWLINE_STYLE LF)
        list(APPEND extra_ptx_flags -DGSPH_GRANIT_SINGLE_PASS=1 "-I${CMAKE_CURRENT_BINARY_DIR}")
        list(APPEND extra_deps "${pair_header}")
    else()
        # Keep upstream raygen, ownership, SPH predicate, and intersection.
        # Swap only the output callback to avoid the global int32 pair limit.
        string(FIND "${source}" "extern \"C\" __global__ void __anyhit__neighbors()" end)
        if(end LESS 1)
            message(FATAL_ERROR "Use GRANIT revision fd6fb20cd39200c71e2021adb7253ade654bafaa")
        endif()
        string(SUBSTRING "${source}" 0 ${end} source)
        string(APPEND source "\n#include \"emit.cuh\"\n")
    endif()
    string(REPLACE "rt_launch_params.h" "params.h" source "${source}")
    string(REPLACE "cudadem::rt::LaunchParams params = {}" "sph::GranitParams params = {}" source "${source}")
    set(device "${CMAKE_CURRENT_BINARY_DIR}/granit_device.cu")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/granit.ptx")
    file(CONFIGURE OUTPUT "${device}" CONTENT "${source}" @ONLY NEWLINE_STYLE LF)
    add_custom_command(OUTPUT "${output}"
        COMMAND "${CMAKE_CUDA_COMPILER}" ${ptx_flags} ${extra_ptx_flags} "-I${RTNN_ROOT}/include"
            "-I${local}" "-I${granit_rt}" "${device}" -o "${output}"
        DEPENDS ${extra_deps} "${device}" "${shader}" "${local}/params.h" "${local}/emit.cuh" "${local}/append.cuh"
            "${granit_rt}/rt_backend.h" "${granit_rt}/../sph_pair.cuh" VERBATIM)
    add_custom_target(granit_programs DEPENDS "${output}")
    add_dependencies(gsph_granit granit_programs)
    foreach(backend IN ITEMS gsph_granit gsph_granit_lbvh)
        if(GSPH_GRANIT_SINGLE_PASS)
            target_compile_definitions(${backend} PRIVATE GSPH_GRANIT_SINGLE_PASS=1)
            target_include_directories(${backend} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
        endif()
        target_sources(${backend} PRIVATE granit/granit.cu granit/gather.cu)
        target_include_directories(${backend} PRIVATE "${RTNN_ROOT}/include" "${granit_rt}")
        target_compile_definitions(${backend} PRIVATE GSPH_GRANIT=1)
    endforeach()
    target_sources(gsph_granit PRIVATE optix_host.cpp)
    target_compile_definitions(gsph_granit PRIVATE GSPH_RTNN_PTX_PATH="${output}")
endif()
