#include "core/compile_config.h"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "simulation/sph_hybrid_system.h"

#if !GSPH_HEADLESS
#include "render/gui_application.h"
#endif

namespace {

struct CliOptions
{
    int benchmark_frames = GSPH_HEADLESS ? 200 : 0;
    std::string scene_file = sph::kDefaultSceneFileName;
};

CliOptions parseCliOptions(int argc, char **argv)
{
    CliOptions options;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--headless") == 0 ||
            std::strcmp(argv[i], "--benchmark") == 0)
        {
            if (++i == argc)
                throw std::invalid_argument("Missing benchmark frame count.");
            const char *end = argv[i] + std::strlen(argv[i]);
            const auto result = std::from_chars(argv[i], end, options.benchmark_frames);
            if (result.ec != std::errc{} || result.ptr != end || options.benchmark_frames <= 0)
                throw std::invalid_argument("Benchmark frame count must be a positive integer.");
        }
        else if (std::strcmp(argv[i], "--scene") == 0 ||
                 std::strcmp(argv[i], "-s") == 0)
        {
            if (++i == argc || !*argv[i])
                throw std::invalid_argument("Missing scene file path.");
            options.scene_file = argv[i];
        }
    }
    return options;
}

int runHeadlessBenchmark(const CliOptions &options)
{
    if (!sph::initializeCudaDevice()) return EXIT_FAILURE;

    const float3 world_origin = make_float3(-40.0f, -40.0f, -40.0f);
    const float3 world_size = make_float3(80.0f, 80.0f, 80.0f);
    sph::HybridSystem system(world_size, world_origin, true, options.scene_file);
    system.runBenchmark(options.benchmark_frames);
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const CliOptions options = parseCliOptions(argc, argv);
        if (options.benchmark_frames > 0 || GSPH_HEADLESS)
            return runHeadlessBenchmark(options);

#if GSPH_HEADLESS
        return EXIT_FAILURE;
#else
        return runGuiApplication(argc, argv, options.scene_file);
#endif
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
