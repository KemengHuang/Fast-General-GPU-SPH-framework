# Standalone extraction of the UNIFORM, SizeLimit=0 path from reference/peridyno.
# Adaptations are generated into the build tree only; check inputs after LF normalization.
set(PERIDYNO_ROOT "${PROJECT_SOURCE_DIR}/reference/peridyno" CACHE PATH
    "PeriDyno source checkout at 6bb01b4af32566d0f2a15e930e511481ade8c31f")
function(peri_read out relative expected)
    set(path "${PERIDYNO_ROOT}/src/Topology/Cuda/${relative}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
    file(READ "${path}" source)
    string(REPLACE "\r\n" "\n" source "${source}")
    string(SHA256 actual "${source}")
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Unexpected PeriDyno source ${relative}. Use commit 6bb01b4.")
    endif()
    set(${out} "${source}" PARENT_SCOPE)
endfunction()

function(peri_extract out input start end)
    string(FIND "${${input}}" "${start}" first)
    string(FIND "${${input}}" "${end}" last)
    if(first LESS 0 OR last LESS_EQUAL first)
        message(FATAL_ERROR "Cannot extract PeriDyno ${out}.")
    endif()
    math(EXPR length "${last} - ${first}")
    string(SUBSTRING "${${input}}" ${first} ${length} section)
    set(${out} "${section}" PARENT_SCOPE)
endfunction()

peri_read(grid_h Topology/GridHash.h ee5465c9ec58172a0c97d452d3fbdaa90d81daf297ed0dbe5e74bdb5eb8048fa)
peri_read(grid_cu Topology/GridHash.cu 153a885feafad6dd24c1209ba34816df51261bee9b5cc48ce54cf1fbc5270e0b)
peri_read(query_cu Collision/NeighborPointQuery.cu 296e189484d79cfc95d37d82e0d03713dd592e6972e068a34254fc4327439218)
peri_extract(getters grid_h "GPU_FUNC inline int getIndex(int i," "DYN_FUNC int getResolution(")
peri_extract(construction grid_cu "template<typename TDataType>\n\t__global__ void K_CalculateParticleNumber("
    "template<typename TDataType>\n\tvoid GridHash<TDataType>::construct(")
peri_extract(offsets query_cu "__constant__ int offset_nq" "IMPLEMENT_TCLASS(")
peri_extract(queries query_cu "template<typename Real, typename Coord, typename TDataType>\n\t__global__ void K_CalNeighborSize("
    "template<typename TDataType>\n\tvoid NeighborPointQuery<TDataType>::requestDynamicNeighborIds(")

# Read XYZ from the solver's float4. Do not read the reciprocal-density lane.
string(REPLACE "GPU_FUNC" "__device__" getters "${getters}")
string(REPLACE "(int)floor(" "__float2int_rd(" getters "${getters}")
foreach(axis RANGE 0 2)
    string(SUBSTRING "xyz" ${axis} 1 component)
    foreach(name IN ITEMS lo pos)
        string(REPLACE "${name}[${axis}]" "${name}.${component}" getters "${getters}")
    endforeach()
endforeach()

# Use the common support interval and 64-bit scan. Each thread owns one
# output row so a lightweight cursor can stand in for a mutable List object.
string(REPLACE "DArray<uint> count" "DArray<Offset> count" queries "${queries}")
string(REPLACE "List<int>& list_i" "List<int> list_i" queries "${queries}")
string(REPLACE "(pos_ijk - position[nbId]).norm()" "distance_square(pos_ijk, position[nbId])"
    queries "${queries}")
string(REPLACE "Real h)" "Real h2)" queries "${queries}")
string(REPLACE "if (d_ij < h)" "if (d_ij >= kFloatSmall && d_ij <= h2)" queries "${queries}")

set(peri_note "// PeriDyno 6bb01b4 (Apache-2.0). Adapted for the gsph CUDA benchmark.")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/peridyno_grid.cuh"
    CONTENT "${peri_note}\n${getters}\n" @ONLY NEWLINE_STYLE LF)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/peridyno_kernels.cuh"
    CONTENT "${peri_note}\n${offsets}\n${construction}\n${queries}\n" @ONLY NEWLINE_STYLE LF)

target_sources(gsph_peridyno PRIVATE peridyno/hash.cu peridyno/hash.h)
target_include_directories(gsph_peridyno PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
