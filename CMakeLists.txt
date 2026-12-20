cmake_minimum_required(VERSION 3.21)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures")
endif()
project(LegacySPH LANGUAGES CXX CUDA)

option(GSPH_HEADLESS "Build without the legacy OpenGL viewer" OFF)
option(GSPH_ENABLE_IPO "Enable host IPO and CUDA device LTO in Release" ON)
option(GSPH_OLD_MATCH_SURFACE "Use the corrected 0.75f surface coefficient (OFF reproduces historical integer division)" ON)

find_package(CUDAToolkit REQUIRED)
find_package(jsoncpp CONFIG REQUIRED)
set(legacy "${CMAKE_CURRENT_SOURCE_DIR}/sph_fastest/Hybrid_Fluid_Simulation")
add_executable(gsph
    "${legacy}/benchmark.cpp"
    "${legacy}/cuda_prescan/scan.cu"
    "${legacy}/gpu_model.cu"
    "${legacy}/gpu_model_reader.cpp"
    "${legacy}/parameters.cpp"
    "${legacy}/pcisph_factor.cpp"
    "${legacy}/sph_arrangement.cu"
    "${legacy}/sph_hybrid_system.cpp"
    "${legacy}/sph_kernel.cu"
    "${legacy}/sph_marching_cube.cpp"
    "${legacy}/sph_particle.cpp"
)
target_compile_features(gsph PRIVATE cxx_std_17 cuda_std_17)
target_compile_definitions(gsph PRIVATE
    GSPH_HEADLESS=$<BOOL:${GSPH_HEADLESS}>
    GSPH_OLD_MATCH_SURFACE=$<BOOL:${GSPH_OLD_MATCH_SURFACE}>
    GSPH_OLD_SOURCE_DIR="${legacy}"
)
target_link_libraries(gsph PRIVATE CUDA::cudart JsonCpp::JsonCpp)
set(assets scene_default.json scene_default1.json insts_latency.json
    sph_sms_arti_block_statistics.json sph_tra_arti_block_statistics.json)
if(NOT GSPH_HEADLESS)
    find_package(GLEW REQUIRED)
    find_package(GLUT REQUIRED)
    find_package(OpenGL REQUIRED)
    target_sources(gsph PRIVATE "${legacy}/gl_main.cpp" "${legacy}/sph_timer.cpp" "${legacy}/lodepng.cpp")
    target_link_libraries(gsph PRIVATE GLUT::GLUT GLEW::GLEW OpenGL::GL OpenGL::GLU)
    list(APPEND assets ball32.png)
endif()
target_compile_options(gsph PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;--extended-lambda;--expt-relaxed-constexpr;--default-stream=per-thread>
)
if(MSVC)
    target_compile_options(gsph PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor;-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING>)
endif()
set_target_properties(gsph PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
    INTERPROCEDURAL_OPTIMIZATION_RELEASE "${GSPH_ENABLE_IPO}"
    VS_DEBUGGER_WORKING_DIRECTORY "${legacy}")
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT gsph)

foreach(asset IN LISTS assets)
    add_custom_command(TARGET gsph POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${legacy}/${asset}" "$<TARGET_FILE_DIR:gsph>/" VERBATIM)
endforeach()
enable_testing()
add_test(NAME legacy_smoke COMMAND gsph --benchmark 6)
set_tests_properties(legacy_smoke PROPERTIES TIMEOUT 120)
if(GSPH_OLD_MATCH_SURFACE)
    find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME legacy_regression COMMAND Python3::Interpreter
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/hybrid_regression.py" "$<TARGET_FILE:gsph>")
        set_tests_properties(legacy_regression PROPERTIES TIMEOUT 180)
    endif()
endif()
