cmake_minimum_required(VERSION 3.21)
project(rtnn_native LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(RTNN_ROOT "${root}/reference/rtnn" CACHE PATH "RTNN source checkout")
set(src "${RTNN_ROOT}/src")
set(search "${src}/optixNSearch")
set(gen "${CMAKE_CURRENT_BINARY_DIR}/adapted")
file(MAKE_DIRECTORY "${gen}")

# Use precompiled PTX rather than the SDK's Linux NVRTC launch path.
list(GET CMAKE_CUDA_ARCHITECTURES 0 arch)
get_filename_component(host_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
set(ptx_flags --ptx --relocatable-device-code=true --use_fast_math -std=c++17
    "-arch=compute_${arch}" "-ccbin=${host_bin}" -Xcompiler=/utf-8
    "-I${RTNN_ROOT}/include" "-I${src}" "-I${search}" -DK=5
    -Duint_as_float=__uint_as_float -Dfloat_as_uint=__float_as_uint)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    list(APPEND ptx_flags --skip-ptx-semantics-check)
endif()
foreach(program camera geometry)
    add_custom_command(OUTPUT "${gen}/${program}.cu.ptx"
        COMMAND "${CMAKE_CUDA_COMPILER}" ${ptx_flags} "${search}/${program}.cu" -o "${gen}/${program}.cu.ptx"
        DEPENDS "${search}/${program}.cu" "${search}/optixNSearch.h" "${search}/helpers.h"
        VERBATIM)
endforeach()
add_custom_target(ptx DEPENDS "${gen}/camera.cu.ptx" "${gen}/geometry.cu.ptx")

# Apply Win32/CUDA compatibility and measurement hooks only in the build tree.
foreach(name IN ITEMS main optix util sort check search)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${search}/${name}.cpp")
    file(READ "${search}/${name}.cpp" code)
    string(REPLACE "state.knn = K;" "state.knn = 5;" code "${code}")
    string(REPLACE "#include <sutil/sutil.h>" "#include \"ptx.h\"" code "${code}")
    string(REPLACE "OPTIX_SAMPLE_NAME, OPTIX_SAMPLE_DIR, " "" code "${code}")
    if(name STREQUAL "main")
        string(REPLACE "    initBatches(state);" "    initBatches(state);\n    prepare(state);" code "${code}")
        string(REPLACE "    if(state.sanCheck)" "    results(state);\n    if(state.sanCheck)" code "${code}")
    elseif(name STREQUAL "sort")
        # Preserve RTNN's partitioning. Skip zero-size allocations and limit
        # the representative kernel to the valid prefix from unique_by_key.
        string(REPLACE "state.numActQueries[batchId] = numActQs;"
            "state.numActQueries[batchId] = numActQs;\n    if (!numActQs) { lastMask = maxMask; continue; }"
            code "${code}")
        string(REPLACE "kCalcSearchSize(numOfBlocks,"
            "gridInfo.ParticleCount = numUniqQs;\n    kCalcSearchSize(numOfBlocks,"
            code "${code}")
    elseif(name STREQUAL "optix")
        # Refresh the CUDA wrapper even if the VS CUDA integration misses nested headers.
        set(validation "${CMAKE_CURRENT_SOURCE_DIR}/../validation.h")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/metrics.h" "${validation}")
        file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/metrics.h" metrics_hash)
        file(SHA256 "${validation}" validation_hash)
        string(PREPEND code "// metrics.h ${metrics_hash}\n// validation.h ${validation_hash}\n")
        string(REPLACE "    OPTIX_CHECK( optixLaunch(" "    beforeLaunch(state, batch_id);\n    OPTIX_CHECK( optixLaunch(" code "${code}")
        string(REPLACE "1           // launch depth\n    ) );" "1           // launch depth\n    ) );\n    afterLaunch(state, batch_id);" code "${code}")
    endif()
    file(CONFIGURE OUTPUT "${gen}/${name}.cu" CONTENT "#include \"compat.h\"\n${code}" @ONLY NEWLINE_STYLE LF)
    list(APPEND sources "${gen}/${name}.cu")
endforeach()

add_executable(optixNSearch ${sources} "${src}/sutil/Timing.cpp" "${src}/sutil/IDFactory.cpp"
    thrust_compat.cu grid_compat.cu "${search}/aabb.cu")
add_dependencies(optixNSearch ptx)
target_compile_features(optixNSearch PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(optixNSearch PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${RTNN_ROOT}/include" "${src}" "${search}")
target_compile_definitions(optixNSearch PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES
    _CRT_SECURE_NO_WARNINGS RTNN_PTX_DIR="${gen}/")
target_compile_options(optixNSearch PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda;-Xcompiler=/utf-8;-Xcompiler=/Zc:preprocessor>")
target_link_libraries(optixNSearch PRIVATE CUDA::cudart CUDA::cuda_driver)
