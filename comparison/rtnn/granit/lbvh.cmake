# Select standalone kernels from GRANIT fd6fb20c. Its full solver also
# depends on MPI, material models, and global particle state.
set(lbvh_dir "${GRANIT_ROOT}/src/core/neighbor/lbvh")
foreach(name IN ITEMS lbvh_types.h lbvh_kernels.cu lbvh_leaf_bounds.cuh lbvh_sph_pair_query.cuh)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${lbvh_dir}/${name}")
endforeach()
file(READ "${lbvh_dir}/lbvh_types.h" types)
file(READ "${lbvh_dir}/lbvh_kernels.cu" kernels)
file(READ "${lbvh_dir}/lbvh_sph_pair_query.cuh" query)

foreach(text IN ITEMS types kernels query)
    string(REPLACE "\r\n" "\n" ${text} "${${text}}")
endforeach()

function(granit_extract out source start_marker end_marker)
    string(FIND "${${source}}" "${start_marker}" first)
    string(FIND "${${source}}" "${end_marker}" last)
    if(first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Cannot extract GRANIT ${out}. Check the pinned upstream revision.")
    endif()
    math(EXPR length "${last} - ${first}")
    string(SUBSTRING "${${source}}" ${first} ${length} text)
    set(${out} "${text}" PARENT_SCOPE)
endfunction()

granit_extract(nodes types "struct LBVHNode {" "// Kept in cache order")
granit_extract(operations types "__device__ __host__ __forceinline__\nbool lbvh_intersects" "} // namespace lbvh")
granit_extract(morton kernels "__device__ __host__ __forceinline__\nuint32_t lbvh_expand_bits" "// LBVHSearchImpl Static Members")
granit_extract(tree kernels "__global__ void\nlbvh_compute_morton_codes_kernel" "// 6. Broad + Narrow query")
granit_extract(merge kernels "struct AABBMergeOp {" "// Periodic-Aware Contact Finding Kernel")
granit_extract(init kernels "__global__ void lbvh_make_unique_codes_kernel" "void LBVHSearchImpl::rebuild(")

if(GSPH_GRANIT_SINGLE_PASS)
    # Use the pinned upstream kernel verbatim, including warp-aggregated
    # ContactPair allocation and its full count on capacity overflow.
    set(query "#include \"lbvh_sph_pair_query.cuh\"")
else()
    # Preserve upstream stack traversal and pair ownership. Adapt only output
    # storage to the same count/scatter interface as the hardware RT variant.
    granit_extract(emission query "// Active lanes reserve" "\n        }\n      } else if (top < 128)")
    string(REPLACE "${emission}" "::sph::appendNeighbor(params, i, j);\n          ::sph::appendNeighbor(params, j, i);" query "${query}")
    string(REPLACE "ContactPair* pairs, unsigned long long* count, int32_t capacity,"
        "::sph::GranitParams params," query "${query}")
    string(REPLACE "int32_t* overflow" "unsigned* overflow" query "${query}")
    string(REPLACE "atomicExch(overflow, 1)" "atomicExch(overflow, 1u)" query "${query}")
endif()

set(generated "${CMAKE_CURRENT_BINARY_DIR}/granit_lbvh_kernels.cuh")
file(CONFIGURE OUTPUT "${generated}"
    CONTENT "${nodes}\n${operations}\n${morton}\n${tree}\n${merge}\n${init}\n${query}"
    @ONLY NEWLINE_STYLE LF)
target_sources(gsph_granit_lbvh PRIVATE "${CMAKE_CURRENT_LIST_DIR}/lbvh.cu" "${generated}")
target_include_directories(gsph_granit_lbvh PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${lbvh_dir}")
