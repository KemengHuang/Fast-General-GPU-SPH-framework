# Native inline ray queries require the Shader Model 6.5 compiler.
set(dxr_dir "${CMAKE_CURRENT_LIST_DIR}")
set(dxr_bin "${CMAKE_CURRENT_BINARY_DIR}/dxr")
file(MAKE_DIRECTORY "${dxr_bin}")
find_program(GSPH_DXC NAMES dxc.exe
    HINTS "C:/Program Files (x86)/Windows Kits/10/bin/${CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION}/x64"
          "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64" REQUIRED)
foreach(stage IN ITEMS Bounds Density Force)
    set(header "${dxr_bin}/dxr${stage}.h")
    add_custom_command(OUTPUT "${header}"
        COMMAND "${GSPH_DXC}" -T cs_6_5 -E "${stage}" -O3 -WX
            -Vn "kDxr${stage}" -Fh "${header}" "${dxr_dir}/sph.hlsl"
        DEPENDS "${dxr_dir}/sph.hlsl" VERBATIM)
    target_sources(gsph_dxr PRIVATE "${header}")
endforeach()
target_include_directories(gsph_dxr PRIVATE "${dxr_dir}" "${dxr_bin}")
target_sources(gsph_dxr PRIVATE "${dxr_dir}/dxr.h" "${dxr_dir}/dxr.cpp" "${dxr_dir}/publish.cu")
target_link_libraries(gsph_dxr PRIVATE d3d12 dxgi)
