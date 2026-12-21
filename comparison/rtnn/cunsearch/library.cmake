# cuNSearch 9575b429e4f51ff2b706f09ef062681247799089. Keep the checkout intact.
set(CUNSEARCH_ROOT "${PROJECT_SOURCE_DIR}/build/references/cuNSearch" CACHE PATH
    "Path to the cuNSearch source checkout (9575b42)")
if(NOT EXISTS "${CUNSEARCH_ROOT}/include/DeviceNeighborList.h")
    message(FATAL_ERROR "Set CUNSEARCH_ROOT to the cuNSearch 9575b42 source checkout")
endif()
set(CUNSEARCH_QUERY_GROUP "4" CACHE STRING "cuNSearch threads per query when writing neighbor lists")
set_property(CACHE CUNSEARCH_QUERY_GROUP PROPERTY STRINGS 1 2 4 8 16 32)
if(NOT CUNSEARCH_QUERY_GROUP MATCHES "^(1|2|4|8|16|32)$")
    message(FATAL_ERROR "CUNSEARCH_QUERY_GROUP must be a power of two between 1 and 32")
endif()

# Keep quoted includes consistent across all translation units and the adapter.
set(cun_dir "${CMAKE_CURRENT_BINARY_DIR}/cun")
function(gsph_cun_copy path)
    set(input "${CUNSEARCH_ROOT}/${path}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    file(READ "${input}" source)
    set(i 1)
    while(i LESS ARGC)
        math(EXPR next "${i} + 1")
        string(FIND "${source}" "${ARGV${i}}" match)
        if(match EQUAL -1)
            message(FATAL_ERROR "Unexpected cuNSearch source in ${path}. Use commit 9575b42.")
        endif()
        string(REPLACE "${ARGV${i}}" "${ARGV${next}}" source "${source}")
        math(EXPR i "${i} + 2")
    endwhile()
    file(CONFIGURE OUTPUT "${cun_dir}/${path}" CONTENT "${source}" @ONLY NEWLINE_STYLE LF)
endfunction()

foreach(path IN ITEMS include/ActivationTable.h include/Common.h include/cuNSearch.h
        src/PointSet.cu src/PointSetImplementation.cu src/cuNSearch.cu
        src/Types.h src/cuNSearchDeviceData.h src/GridInfo.h src/NotImplementedException.h
        src/helper_mortonCode.h src/helper_linearIndex.h)
    configure_file("${CUNSEARCH_ROOT}/${path}" "${cun_dir}/${path}" COPYONLY)
endforeach()

# The default scene exceeds 2^32 directed edges. Only global CSR offsets and
# totals need widening. Preserve 32-bit per-particle counts and neighbor IDs.
gsph_cun_copy(include/DeviceNeighborList.h
    "unsigned int* offsets" "unsigned long long* offsets"
    "unsigned int n_total" "unsigned long long n_total")
gsph_cun_copy(include/PointSet.h
    "uint *Offsets" "unsigned long long *Offsets")
gsph_cun_copy(src/PointSetImplementation.h
    "device_vector<uint> d_Offsets" "device_vector<unsigned long long> d_Offsets"
    "PinnedBuffer<uint> h_Offsets" "PinnedBuffer<unsigned long long> h_Offsets"
    "uint TotalCount" "unsigned long long TotalCount")
gsph_cun_copy(src/cuNSearchKernels.cuh
    "#define CUDA_QUERY_GROUP_SIZE 4" "#define CUDA_QUERY_GROUP_SIZE ${CUNSEARCH_QUERY_GROUP}"
    "uint *neighborWriteOffsets" "unsigned long long *neighborWriteOffsets")
gsph_cun_copy(src/cuNSearchKernels.cu
    "uint *neighborWriteOffsets" "unsigned long long *neighborWriteOffsets"
    "0 < |p - q|^2 < r^2" "1e-12 <= |p - q|^2 <= r^2"
    "(squaredDistance < squaredRadius) && (squaredDistance > 0.0f)"
    "(squaredDistance <= squaredRadius) && (squaredDistance >= 1.0e-12f)")

# A wider output pointer alone would leave CUB's sum accumulator at 32 bits.
# Avoid keeping old and doubled multi-GiB lists simultaneously on growth.
gsph_cun_copy(src/cuNSearchDeviceData.cu
    "#include <thrust/scan.h>" "#include <thrust/scan.h>\n#include <cuda/std/functional>\n#include \"gpu_timing.h\""
    "LaunchComputeCounts(" "::sph::timing::phase(::sph::timing::Count);\n            LaunchComputeCounts("
    "// offsets[0] = 0" "::sph::timing::phase(::sph::timing::Scan);\n            // offsets[0] = 0"
    "LaunchNeighborhoodQuery(" "::sph::timing::phase(::sph::timing::Scatter);\n                LaunchNeighborhoodQuery("
    "result.d_Offsets), 0, sizeof(uint)" "result.d_Offsets), 0, sizeof(unsigned long long)"
    "uint *offsets" "unsigned long long *offsets"
    "InclusiveSum(temp, bytes, counts, offsets,"
    "InclusiveScan(temp, bytes, counts, offsets, cuda::std::plus<unsigned long long>{},"
    "uint totalNeighborCount" "unsigned long long totalNeighborCount"
    "result.d_Neighbors.resize(totalNeighborCount);" [=[
if (totalNeighborCount > result.d_Neighbors.capacity() && totalNeighborCount >= (1ull << 28))
            {
                thrust::device_vector<uint>().swap(result.d_Neighbors);
                result.d_Neighbors.reserve(totalNeighborCount + totalNeighborCount / 16);
            }
            result.d_Neighbors.resize(totalNeighborCount);]=])

# Use the official library sources and FP32 ABI without its demos or install rules.
add_library(gsph_cun_lib STATIC
    "${cun_dir}/src/PointSet.cu"
    "${cun_dir}/src/PointSetImplementation.cu"
    "${cun_dir}/src/cuNSearch.cu"
    "${cun_dir}/src/cuNSearchDeviceData.cu"
    "${cun_dir}/src/cuNSearchKernels.cu"
    "${CUNSEARCH_ROOT}/Utils/cuda_helper.cu"
    "${CUNSEARCH_ROOT}/Utils/Timing.cpp"
    "${CUNSEARCH_ROOT}/Utils/IDFactory.cpp")
include(GenerateExportHeader)
generate_export_header(gsph_cun_lib BASE_NAME cuNSearch EXPORT_MACRO_NAME cuNSearch_EXPORT
    EXPORT_FILE_NAME "${cun_dir}/include/cuNSearch_export.h")
target_include_directories(gsph_cun_lib PUBLIC "${cun_dir}/include"
    PRIVATE "${CUNSEARCH_ROOT}/Utils" "${CMAKE_CURRENT_LIST_DIR}/..")
target_compile_features(gsph_cun_lib PUBLIC cxx_std_17 cuda_std_17)
target_link_libraries(gsph_cun_lib PUBLIC CUDA::cudart)
target_compile_definitions(gsph_cun_lib PRIVATE $<$<CONFIG:Debug>:DEBUG>)
target_compile_options(gsph_cun_lib PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --default-stream=per-thread>)
if(MSVC)
    target_compile_options(gsph_cun_lib PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor /utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor -Xcompiler=/utf-8>)
endif()
