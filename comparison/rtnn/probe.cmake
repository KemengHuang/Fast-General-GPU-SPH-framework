# Diagnostic pipeline only. Its two reference programs come from the checkout.
set(camera_ptx "${CMAKE_CURRENT_BINARY_DIR}/probe_camera.ptx")
set(geometry_ptx "${CMAKE_CURRENT_BINARY_DIR}/probe_geometry.ptx")
set(probe_flags ${ptx_flags} "-I${RTNN_ROOT}/include" "-I${RTNN_ROOT}/src" "-I${search}" -DK=5
    # Legacy intrinsics used only by the unused KNN entry in geometry.cu.
    -Duint_as_float=__uint_as_float -Dfloat_as_uint=__float_as_uint)
add_custom_command(OUTPUT "${camera_ptx}" "${geometry_ptx}"
    COMMAND "${CMAKE_CUDA_COMPILER}" ${probe_flags} "${CMAKE_CURRENT_SOURCE_DIR}/probe_camera.cu" -o "${camera_ptx}"
    COMMAND "${CMAKE_CUDA_COMPILER}" ${probe_flags} "${search}/geometry.cu" -o "${geometry_ptx}"
    DEPENDS probe_camera.cu "${search}/camera.cu" "${search}/geometry.cu"
        "${search}/helpers.h" "${search}/optixNSearch.h"
    VERBATIM)
add_custom_target(probe_programs DEPENDS "${camera_ptx}" "${geometry_ptx}")
add_dependencies(gsph_rtnn probe_programs)
target_sources(gsph_rtnn PRIVATE reference_probe.cpp)
target_compile_definitions(gsph_rtnn PRIVATE
    GSPH_PROBE_CAMERA="${camera_ptx}" GSPH_PROBE_GEOMETRY="${geometry_ptx}")
