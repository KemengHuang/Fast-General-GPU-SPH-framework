# Point cloud only. No simulation system, force/density kernels or integrator.
set(src "${PROJECT_SOURCE_DIR}/src")
add_executable(gsph_range grid_cli.cpp ../grid_range.cu
    "${src}/solver/device_context.cu"
    "${src}/grid/sph_arrangement.cu"
    "${src}/particle/particle_buffer.cpp"
    "${src}/cuda_prescan/scan.cu"
    "${src}/io/gpu_model.cu"
    "${src}/io/gpu_model_reader.cpp")
target_compile_features(gsph_range PRIVATE cxx_std_17 cuda_std_17)
target_include_directories(gsph_range PRIVATE "${src}" ..)
target_compile_definitions(gsph_range PRIVATE GSPH_HEADLESS=1 GSPH_USE_REGISTER_SMS=1
    GSPH_PROJECT_ROOT_DIR="${PROJECT_SOURCE_DIR}")
target_compile_options(gsph_range PRIVATE "$<TARGET_PROPERTY:gsph,COMPILE_OPTIONS>")
target_link_libraries(gsph_range PRIVATE CUDA::cudart JsonCpp::JsonCpp)
set_target_properties(gsph_range PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
    INTERPROCEDURAL_OPTIMIZATION_RELEASE "${GSPH_ENABLE_IPO}"
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO "${GSPH_ENABLE_IPO}")

if(BUILD_TESTING AND EXISTS "${RTNN_ROOT}/src/samplepc.txt")
    add_test(NAME rtnn_sample_grid COMMAND gsph_range -f "${RTNN_ROOT}/src/samplepc.txt")
    set_tests_properties(rtnn_sample_grid PROPERTIES
        LABELS "cuda" RUN_SERIAL TRUE TIMEOUT 60 PASS_REGULAR_EXPRESSION "hits 16")
endif()
