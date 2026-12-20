// The legacy viewer and benchmark share the original HybridSystem::tick path.
#include "sph_hybrid_system.h"
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#if !GSPH_HEADLESS
int runGuiApplication(int argc, char **argv, const std::string &scene_file);
#endif

void sph::HybridSystem::runBenchmark(int frames)
{
    if (!benchmark_mode_ || frames < 1)
        throw std::invalid_argument("Invalid benchmark configuration.");

    is_running_ = true;
    get_detailed_time_ = true;
    const int warmup = frames < 5 ? frames : 5;
    double arrange = 0.0, density = 0.0, force = 0.0, total = 0.0;
    for (int i = 0; i < warmup; ++i)
    {
        tick();
        arrange += pre_time_;
        density += density_time_;
        force += force_time_;
        total += total_time_;
    }

    // Match main's timed interval. Keep the old sort and launch sizing syncs.
    const int measured = frames - warmup;
    get_detailed_time_ = false;
    HighResolutionTimerForWin timer;
    timer.set_start();
    for (int i = 0; i < measured; ++i) tick();
    if (measured > 0) CUDA_SAFE_CALL(cudaDeviceSynchronize());
    timer.set_end();
    const double elapsed = timer.get_millisecond();
    const double avg = measured ? elapsed / measured : total / warmup;

    // Legacy position.w is density. Match main's reciprocal checksum after timing.
    auto *pos = host_buff_.get_buff_list().position_d;
    CUDA_SAFE_CALL(cudaMemcpy(pos, device_buff_.get_buff_list().position_d,
                             nump_ * sizeof(float4), cudaMemcpyDeviceToHost));
    double x = 0, y = 0, z = 0, inverse_density = 0, weighted = 0;
    for (unsigned int i = 0; i < nump_; ++i)
    {
        const float4 p = pos[i];
        if (!(p.w > 0) || !std::isfinite(p.w))
            throw std::runtime_error("Invalid density at particle " + std::to_string(i));
        x += p.x;
        y += p.y;
        z += p.z;
        inverse_density += 1.0 / p.w;
        weighted += ((i & 1023u) + 1u) * (p.x + 3.0 * p.y + 7.0 * p.z);
    }
    if (!std::isfinite(weighted)) throw std::runtime_error("Invalid particle state.");

    std::cout << "Legacy surface coefficient: " << (GSPH_OLD_MATCH_SURFACE ? "0.75" : "0 (original)") << "\n"
              << "Headless benchmark (" << measured << " measured + " << warmup << " warm-up frames)\n"
              << "Total wall time: " << elapsed << " ms\n"
              << "Average frame time: " << avg << " ms\n"
              << "FPS: " << 1000.0 / avg << "\n"
              << std::setprecision(17) << "State checksum: " << x << ", " << y << ", " << z
              << ", " << inverse_density << ", " << weighted << "\n"
              << "Hybrid split: " << tra_count_ << " TRA particles, "
              << arrangement_->getNumBlockSMSMode() << " SMS tasks\n"
              << std::setprecision(6) << "Per-stage averages (CUDA events, warm-up frames):\n"
              << "  arrange/grid : " << arrange / warmup << " ms\n"
              << "  density      : " << density / warmup << " ms\n"
              << "  force        : " << force / warmup << " ms\n"
              << "  total kernel : " << total / warmup << " ms\n";
}

int main(int argc, char **argv)
{
    try
    {
        namespace fs = std::filesystem;
        int frames = GSPH_HEADLESS ? 200 : 0;
        fs::path scene;
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg(argv[i]);
            if (arg == "--benchmark" || arg == "--headless")
            {
                if (++i == argc) throw std::invalid_argument("Missing frame count.");
                const char *end = argv[i] + std::strlen(argv[i]);
                const auto result = std::from_chars(argv[i], end, frames);
                if (result.ec != std::errc{} || result.ptr != end || frames < 1)
                    throw std::invalid_argument("Frame count must be a positive integer.");
            }
            else if (arg == "--scene" || arg == "-s")
            {
                if (++i == argc || !*argv[i]) throw std::invalid_argument("Missing scene file.");
                scene = argv[i];
                if (fs::exists(scene)) scene = fs::absolute(scene);
            }
            else throw std::invalid_argument("Unknown option: " + arg);
        }

        // The old GPU model and viewer load files relative to the working directory.
        const fs::path source(GSPH_OLD_SOURCE_DIR);
        const fs::path exe = fs::absolute(argv[0]).parent_path();
        fs::current_path(fs::exists(source / "insts_latency.json") ? source : exe);
        if (scene.empty()) scene = "scene_default.json";
        const auto path = fs::absolute(scene).lexically_normal().string();
        std::cout << "Loading scene: " << path << "\n";
#if !GSPH_HEADLESS
        if (!frames) return runGuiApplication(argc, argv, path);
#endif
        CUDA_SAFE_CALL(cudaSetDevice(0));
        sph::HybridSystem system(make_float3(80, 80, 80), make_float3(-40, -40, -40),
                                 path, true);
        system.runBenchmark(frames);
        return EXIT_SUCCESS;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
