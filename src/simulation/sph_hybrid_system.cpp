//
// sph_hybrid_system.cpp
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#define _USE_MATH_DEFINES

#include "simulation/sph_hybrid_system.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include "json/json.h"
#include "json/reader.h"
#include "core/cuda_math.cuh"
#include "core/cuda_call_check.h"
#include "core/runtime_path.h"
#include "core/sph_utils.cuh"
#include "solver/kernel_dispatch.cuh"
#if GSPH_KERNEL_TIMING
#include "gpu_timing.h"
#define GPU_MARK(name) timing::phase(timing::name)
#else
#define GPU_MARK(name) ((void)0)
#endif
#if GSPH_COMPARE_REPLAY
#include "replay.h"
#endif
#if GSPH_COMPARE_CSR
#include "cunsearch/system.h"
#elif GSPH_HIPRT_OPTIX
#include "hiprt/system.h"
#elif GSPH_GRANIT
#include "granit/granit.h"
#elif GSPH_DXR
#include "dxr/dxr.h"
#elif GSPH_RTNN
#include "rtnn.h"
#endif


namespace sph
{

const char *kDefaultSceneFileName = "assets/scene_default.json";
const uint kDefaultBufferCapacity = 65536U;

bool initializeCudaDevice()
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0)
    {
        std::fprintf(stderr, "There is no CUDA device.\n");
        return false;
    }

    for (int device = 0; device < device_count; ++device)
    {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, device) == cudaSuccess &&
            properties.major >= 1)
        {
            if (cudaSetDevice(device) != cudaSuccess)
            {
                std::fprintf(stderr, "Failed to select CUDA device %d.\n", device);
                return false;
            }
            std::printf("CUDA initialized.\n");
            return true;
        }
    }

    std::fprintf(stderr, "There is no supported CUDA device.\n");
    return false;
}

namespace {

struct BenchmarkStateChecksum {
    double position_x = 0.0;
    double position_y = 0.0;
    double position_z = 0.0;
    double inverse_density = 0.0;
    double weighted_position = 0.0;
};

BenchmarkStateChecksum computeBenchmarkStateChecksum(
    const float4 *device_positions, uint particle_count)
{
    BenchmarkStateChecksum checksum;
    if (particle_count == 0 || !device_positions) return checksum;

    std::vector<float4> host_positions(particle_count);
    CUDA_SAFE_CALL(cudaMemcpy(host_positions.data(), device_positions,
                              static_cast<size_t>(particle_count) * sizeof(float4),
                              cudaMemcpyDeviceToHost));

    for (uint i = 0; i < particle_count; ++i)
    {
        const float4 position = host_positions[i];
        checksum.position_x += position.x;
        checksum.position_y += position.y;
        checksum.position_z += position.z;
        checksum.inverse_density += position.w;
        checksum.weighted_position += static_cast<double>((i & 1023u) + 1u)
            * (position.x + 3.0 * position.y + 7.0 * position.z);
    }
    return checksum;
}

// Retain the FP32 addition sequence used by the original lattice loops.
// Replacing it with begin + index * step changes some cell memberships.
struct FluidLattice
{
    std::vector<float> axes;
    uint3 dims{};

    uint appendAxis(float begin, float end, float step)
    {
        const size_t start = axes.size();
        for (float x = begin; x < end; x += step)
        {
            if (x + step <= x)
                throw std::runtime_error("Particle spacing is below float precision.");
            axes.push_back(x);
        }
        return static_cast<uint>(axes.size() - start);
    }
};

unsigned short gridDimension(float extent, float kernel)
{
    const float cells = std::ceil(extent / kernel);
    // Four micro-cells per coarse cell must fit a ushort coordinate.
    if (!std::isfinite(cells) || cells < 1 || cells > (USHRT_MAX + 1) / 4)
        throw std::runtime_error("Scene grid extent exceeds the micro-cell coordinate range.");
    return static_cast<unsigned short>(cells);
}

Scene readSceneFromJsonFile(const std::string &file_name)
{
    const std::string path = resolveRuntimePath(file_name);
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open scene file: " + path);
    std::cout << "Loading scene: " << path << std::endl;

    Json::Value root;
    std::string errors;
    if (!Json::parseFromStream(Json::CharReaderBuilder{}, input, &root, &errors))
        throw std::runtime_error("Cannot parse scene " + path + "\n" + errors);
    if (!root.isObject() || !root["fluid_block"].isArray())
        throw std::runtime_error("Scene requires a fluid_block array: " + path);

    Scene scene;
    scene.x = root.get("xx", scene.x).asFloat();
    scene.y = root.get("yy", scene.y).asFloat();
    scene.z = root.get("zz", scene.z).asFloat();
    scene.mass = root.get("mass", scene.mass).asFloat();
    scene.interval = root.get("interval", scene.interval).asFloat();
    scene.recomm_nump = root.get("recomm_nump", scene.recomm_nump).asUInt();
    scene.kernel = root.get("kernel", scene.kernel).asFloat();
    scene.time_step = root.get("time_step", scene.time_step).asFloat();
    scene.rest_density = root.get("rest_density", scene.rest_density).asFloat();
    scene.gas_constant = root.get("gas_constant", scene.gas_constant).asFloat();
    scene.viscosity = root.get("viscosity", scene.viscosity).asFloat();
    scene.wall_damping = root.get("wall_damping", scene.wall_damping).asFloat();
    for (const auto &block : root["fluid_block"])
    {
        const float3 begin = make_float3(block["begin_x"].asFloat(),
                                         block["begin_y"].asFloat(),
                                         block["begin_z"].asFloat());
        const float3 end = make_float3(block["end_x"].asFloat(),
                                       block["end_y"].asFloat(),
                                       block["end_z"].asFloat());
        scene.fluid_blocks.emplace_back(begin, end);
    }
    return scene;
}

void initializeSPHParameters(SystemParameter &sys_para, Scene &scene,
                             const std::string &scene_file)
{
    const auto requirePositive = [&](float value, const char *name)
    {
        if (!std::isfinite(value) || value <= 0.0f)
            throw std::runtime_error(std::string("Scene ") + name +
                                     " must be finite and positive: " + scene_file);
    };
    requirePositive(scene.kernel, "kernel");
    requirePositive(scene.interval, "interval");
    requirePositive(scene.kernel * scene.interval, "particle spacing");
    requirePositive(scene.mass, "mass");
    requirePositive(scene.rest_density, "rest_density");
    if (!std::isfinite(scene.time_step) || !std::isfinite(scene.gas_constant) ||
        !std::isfinite(scene.viscosity) || !std::isfinite(scene.wall_damping))
        throw std::runtime_error("Non-finite scene physics parameter: " + scene_file);
    if (scene.x <= 0.0f || scene.y <= 0.0f || scene.z <= 0.0f)
    {
        float max_x = 1.0f;
        float max_y = 1.0f;
        float max_z = 1.0f;
        for (const auto &block : scene.fluid_blocks)
        {
            if (block.second.x + 2.0f * scene.kernel > max_x)
                max_x = block.second.x + 2.0f * scene.kernel;
            if (block.second.y + 2.0f * scene.kernel > max_y)
                max_y = block.second.y + 2.0f * scene.kernel;
            if (block.second.z + 2.0f * scene.kernel > max_z)
                max_z = block.second.z + 2.0f * scene.kernel;
        }
        if (scene.x <= 0.0f) scene.x = max_x;
        if (scene.y <= 0.0f) scene.y = max_y;
        if (scene.z <= 0.0f) scene.z = max_z;
    }

    sys_para.to = 0.0000005f;
    sys_para.limita = 0.0005f;

    sys_para.viscosity1 = scene.viscosity;
    sys_para.viscosity2 = scene.viscosity;

    sys_para.kernel = scene.kernel;
    sys_para.mass = scene.mass;
    sys_para.kernel_2 = sys_para.kernel * sys_para.kernel;

    sys_para.world_size = make_float3(scene.x, scene.y, scene.z);
    sys_para.cell_size = sys_para.kernel;
    sys_para.inv_cell_size = 1.0f / sys_para.cell_size;
    const ushort3 grid = make_ushort3(gridDimension(scene.x, scene.kernel),
                                      gridDimension(scene.y, scene.kernel),
                                      gridDimension(scene.z, scene.kernel));
#if !GSPH_ADAPTIVE_GRID
    const std::uint64_t cells = static_cast<std::uint64_t>(grid.x) * grid.y * grid.z;
    if (cells * 64 + 1 > INT_MAX)
        throw std::runtime_error("Scene grid exceeds 32-bit micro-cell offsets: " + scene_file);
#endif
    sys_para.grid_size = grid;

    sys_para.gravity = make_float3(0.0f, -9.8f, 0.0f);
    sys_para.wall_damping = scene.wall_damping;

    sys_para.rest_density = scene.rest_density;
    sys_para.rest_density1 = scene.rest_density;
    sys_para.rest_density2 = scene.rest_density;

    sys_para.gas_constant = scene.gas_constant;
    sys_para.viscosity = scene.viscosity;
    sys_para.time_step = scene.time_step;
    sys_para.surface_normal = 0.1f;
    sys_para.surface_coe = 0.2f;

    const double h6 = std::pow(sys_para.kernel, 6);
    const double h9 = std::pow(sys_para.kernel, 9);
    sys_para.poly6_value = static_cast<float>(315.0 / (64.0 * M_PI * h9));
    sys_para.spiky_value = static_cast<float>(-45.0 / (M_PI * h6));
    sys_para.visco_value = -sys_para.spiky_value;
    sys_para.grad_poly6 = static_cast<float>(-945.0 / (32.0 * M_PI * h9));
    sys_para.lplc_poly6 = static_cast<float>(945.0 / (8.0 * M_PI * h9));
    sys_para.self_density = static_cast<float>(sys_para.mass * sys_para.poly6_value * h6);
    sys_para.self_lplc_color = 0.0f; // Unused legacy coefficient, historically zero.

    sys_para.inv_rest_density = 1.0f / sys_para.rest_density;
    sys_para.density_scale = sys_para.mass * sys_para.poly6_value;
    sys_para.half_spiky_value = sys_para.spiky_value * 0.5f;
    sys_para.viscosity_visco_value =
        sys_para.viscosity * sys_para.visco_value;
    sys_para.grad_color_scale = sys_para.grad_poly6 * sys_para.mass;
    sys_para.lplc_color_scale = sys_para.lplc_poly6 * sys_para.mass;

    // CUDA fast math flushes subnormal floats to zero.
    if (!std::isnormal(sys_para.self_density) || !std::isnormal(sys_para.inv_rest_density))
        throw std::runtime_error("Scene density exceeds the normal float range: " + scene_file);
    if (!std::isfinite(sys_para.density_scale) || !std::isfinite(sys_para.half_spiky_value) ||
        !std::isfinite(sys_para.viscosity_visco_value) || !std::isfinite(sys_para.grad_color_scale) ||
        !std::isfinite(sys_para.lplc_color_scale))
        throw std::runtime_error("Scene coefficients exceed float precision: " + scene_file);

    sys_para.bound_interval = sys_para.kernel;
    sys_para.bound_min = make_float3(sys_para.bound_interval, sys_para.bound_interval, sys_para.bound_interval);
    sys_para.bound_max = make_float3(sys_para.world_size.x - sys_para.bound_interval,
                                     sys_para.world_size.y - sys_para.bound_interval,
                                     sys_para.world_size.z - sys_para.bound_interval);
}

} // namespace

/****************************** HybridSystem ******************************/

HybridSystem::HybridSystem(const float3 &real_world_side,
                           const float3 &sim_origin,
                           bool headless,
                           const std::string &scene_file)
#if GSPH_HEADLESS
    : headless_mode_(true)
#else
    : headless_mode_(headless)
#endif
{
#if GSPH_HEADLESS
    (void)headless;
#endif
    const std::string path = scene_file.empty() ? kDefaultSceneFileName : scene_file;
    Scene scene = readSceneFromJsonFile(path);
    initializeSPHParameters(sys_para_, scene, path);
    sys_para_.sim_ratio = make_float3(real_world_side.x / sys_para_.world_size.x,
                                      real_world_side.y / sys_para_.world_size.y,
                                      real_world_side.z / sys_para_.world_size.z);
    sys_para_.sim_origin = sim_origin;

    // Headless benchmark mode needs timing events, so decide before creating them.
    get_detailed_time_ = headless_mode_;

    initializeKernel();
    initializeScene(path, scene);
    createPersistentCudaResources();

#if !GSPH_HEADLESS
    initializeGraphics();
    if (!headless_mode_ && !vbo_resources_registered_)
    {
        host_buff_.allocate(buff_capacity_, kBuffTypeHostPinned);
        // A new window starts paused, so the first draw also needs valid data.
        stageParticleDataForGraphics();
    }
#endif

    generate_mesh_ = false;
    add_smoke_ = false;
}

HybridSystem::~HybridSystem()
{
#if !GSPH_HEADLESS
    shutdownGraphics();
#endif
    destroyPersistentCudaResources();
#if GSPH_RTNN || GSPH_DXR || GSPH_GRANIT || GSPH_HIPRT_OPTIX || GSPH_COMPARE_CSR
    comparison_.reset();
#endif
    arrangement_.reset();
    resetBuffer(0);
    releaseKernel();
}

void HybridSystem::tick(bool single_step)
{
    if (!is_running_ && !single_step) return;
    tick_timer_.set_start();
    if (get_detailed_time_ && !tick_events_created_)
    {
        createPersistentCudaResources();
    }
#if GSPH_RTNN || GSPH_DXR || GSPH_GRANIT || GSPH_HIPRT_OPTIX || GSPH_COMPARE_CSR
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[0]));
    GPU_MARK(Prepare);
    comparison_->arrange(device_buff_, device_buff_temp_);
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[1]));
    GPU_MARK(Density);
    comparison_->density();
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[2]));
    GPU_MARK(Force);
    comparison_->force();
#else
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[0]));

    GPU_MARK(Prepare);
    arrangement_->arrangeHybridFrame();
    // An expanding search window may have grown the backing allocation.
    const auto search = arrangement_->searchGrid();
    int *compact_indices = arrangement_->getDevCellIndex();
    int *cell_offsets = arrangement_->getDevCellOffset();
    int *micro_cell_offsets = arrangement_->getDevCellOffsetM();
    int *cell_particle_counts = arrangement_->getDevCellNumP();

#if HYBRID_DEVICE_GRID_SIZING
    // TRA particles occupy [0, middle) of the compaction index. The physics kernels
    // read the split point from device memory without a task-count readback.
    ParticleIdxRange tra_range(0, nump_);
    int sms_task_upper_bound = arrangement_->smsTaskUpperBound();
#else
    // Host-synced sizing: middle_value_ is valid after the arrange sync.
    int middle_host = arrangement_->getTraParticleCount();
    if (middle_host < 0 || middle_host > static_cast<int>(nump_))
        middle_host = nump_;
    ParticleIdxRange tra_range(0, middle_host);
    int sms_task_upper_bound = 0;  // unused on the host-synced path
#endif
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[1]));

    GPU_MARK(Density);
    computeDensityHybrid(
        search, micro_cell_offsets, tra_range, device_buff_.get_buff_list(),
        compact_indices, cell_offsets, cell_particle_counts,
        arrangement_->getSmsTasks(), arrangement_->getSmsTaskCount(),
        arrangement_->getDeviceSmsTaskCount(),
        arrangement_->getDeviceTraParticleCount(),
        sms_task_upper_bound, arrangement_->getSmsSelfIndices());
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[2]));

    GPU_MARK(Force);
    computeForceHybrid(
        search, micro_cell_offsets, tra_range, device_buff_.get_buff_list(),
        compact_indices, cell_offsets, cell_particle_counts,
        arrangement_->getSmsTasks(), arrangement_->getSmsTaskCount(),
        arrangement_->getDeviceSmsTaskCount(),
        arrangement_->getDeviceTraParticleCount(),
        sms_task_upper_bound, arrangement_->getSmsSelfIndices()
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
        , arrangement_->getNumC(),
        arrangement_->getSameCellForceAccum()
#endif
        );
#endif
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[3]));

    GPU_MARK(Integrate);
    advance(device_buff_.get_buff_list(), nump_);
    GPU_MARK(End);
    if (get_detailed_time_) CUDA_SAFE_CALL(cudaEventRecord(tick_events_[4]));

#if !GSPH_HEADLESS
    stageParticleDataForGraphics();
#endif

    tick_timer_.set_end();
    total_time_ = static_cast<float>(tick_timer_.get_millisecond());

    if (get_detailed_time_)
    {
        // Events are recorded asynchronously; wait for the last one before
        // reading elapsed times so the measurements are accurate.
        CUDA_SAFE_CALL(cudaEventSynchronize(tick_events_[4]));

        CUDA_SAFE_CALL(cudaEventElapsedTime(&pre_time_, tick_events_[0], tick_events_[1]));
        CUDA_SAFE_CALL(cudaEventElapsedTime(&density_time_, tick_events_[1], tick_events_[2]));
        CUDA_SAFE_CALL(cudaEventElapsedTime(&force_time_, tick_events_[2], tick_events_[3]));
        CUDA_SAFE_CALL(cudaEventElapsedTime(&total_time_, tick_events_[0], tick_events_[4]));
    }
    ++frame_index_;
    loop = frame_index_;
}

void HybridSystem::runBenchmark(int frames)
{
    if (frames <= 0) return;
#if GSPH_COMPARE_RANGE
    if (const char *mode = std::getenv("GSPH_RANGE_ONLY"); mode && std::string(mode) == "1")
    {
        runRangeBenchmark(frames);
        return;
    }
#endif
#if GSPH_COMPARE_REPLAY
    ParticleBufferObject snapshot;
    const auto *replay = _wgetenv(L"GSPH_REPLAY");
    if (replay)
    {
        snapshot.allocate(nump_, kBuffTypeDevice);
        transferSnapshot(replay, snapshot.get_buff_list(), nump_, false);
        std::cout << "Replaying fixed SPH input\n";
    }
#endif

    // Make sure the simulation is running and detailed timing is enabled.
    if (!is_running_) setPause();
    get_detailed_time_ = true;
    if (!tick_events_created_)
    {
        destroyPersistentCudaResources();
        createPersistentCudaResources();
    }

#if GSPH_KERNEL_TIMING
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    timing::start();
#endif
    // Warm-up with detailed per-frame timing. The event synchronize in tick()
    // serializes CPU and GPU, so it is only used here to collect per-stage averages.
    const int warmup_frames = frames < 5 ? frames : 5;
    double total_arrange = 0.0;
    double total_density = 0.0;
    double total_force = 0.0;
    double total_kernel = 0.0;
    for (int i = 0; i < warmup_frames; ++i)
    {
#if GSPH_COMPARE_REPLAY
        if (replay) restoreSnapshot(snapshot.get_buff_list(), device_buff_.get_buff_list(), nump_);
#endif
        tick();
        total_arrange += pre_time_;
        total_density += density_time_;
        total_force += force_time_;
        total_kernel += total_time_;
    }

    // No end-of-frame timing wait in the measured loop. Exact grids still
    // wait for the two scheduling counts during arrangement.
    const int measured_frames = frames - warmup_frames;
    get_detailed_time_ = false;
    HighResolutionTimerForWin bench_timer;
    double elapsed_ms = 0.0;
#if GSPH_COMPARE_REPLAY
    if (replay)
    {
        // Exclude input restoration and time one complete synchronized step.
        for (int i = 0; i < measured_frames; ++i)
        {
            restoreSnapshot(snapshot.get_buff_list(), device_buff_.get_buff_list(), nump_);
            bench_timer.set_start();
            tick();
            CUDA_SAFE_CALL(cudaDeviceSynchronize());
            bench_timer.set_end();
            elapsed_ms += bench_timer.get_millisecond();
        }
    }
    else
#endif
    {
        bench_timer.set_start();
        for (int i = 0; i < measured_frames; ++i)
        {
            tick();
        }
        if (measured_frames > 0) CUDA_SAFE_CALL(cudaDeviceSynchronize());
        bench_timer.set_end();
        elapsed_ms = bench_timer.get_millisecond();
    }
    get_detailed_time_ = true;
#if GSPH_COMPARE_REPLAY
    if (const auto *path = _wgetenv(L"GSPH_CAPTURE"))
        transferSnapshot(path, device_buff_.get_buff_list(), nump_, true);
#endif

#if GSPH_KERNEL_TIMING
    CUDA_SAFE_CALL(cudaDeviceSynchronize());
    timing::finish();
#endif
    double avg_frame = measured_frames > 0 ? elapsed_ms / measured_frames
                                           : total_kernel / warmup_frames;
    double fps = 1000.0 / avg_frame;

    // The copy and reduction happen after the measured interval.
    const BenchmarkStateChecksum checksum = computeBenchmarkStateChecksum(
        device_buff_.get_buff_list().position_d, nump_);

    std::cout << "\n========== Headless benchmark (" << measured_frames
              << " measured + " << warmup_frames
              << " warm-up frames) ==========\n";
    std::cout << "Total wall time: " << elapsed_ms << " ms\n";
    std::cout << "Average frame time: " << avg_frame << " ms\n";
    std::cout << "FPS: " << fps << "\n";
    std::cout << std::setprecision(17);
    std::cout << "State checksum: " << checksum.position_x << ", "
              << checksum.position_y << ", " << checksum.position_z << ", "
              << checksum.inverse_density << ", "
              << checksum.weighted_position << "\n";
    std::cout << std::setprecision(6);
#if GSPH_RTNN || GSPH_DXR || GSPH_GRANIT || GSPH_HIPRT_OPTIX || GSPH_COMPARE_CSR
    comparison_->report();
#else
    const auto window = arrangement_->searchGrid();
    const auto world = sys_para_.grid_size;
    std::cout << "Search grid: " << (GSPH_ADAPTIVE_GRID ? "adaptive" : "fixed")
              << " world=" << world.x << ',' << world.y << ',' << world.z
              << " origin=" << window.origin.x << ',' << window.origin.y << ',' << window.origin.z
              << " size=" << window.size.x << ',' << window.size.y << ',' << window.size.z
              << " capacity=" << arrangement_->gridCapacity() << '\n'
              << "Search grid retries: " << arrangement_->gridRetries() << '\n';
    const SmsTaskPairStats sms_pair_stats = arrangement_->getSmsTaskPairStats();
    std::cout << "Hybrid split: " << sms_pair_stats.tra_particles
              << " TRA particles, " << sms_pair_stats.sms_tasks
              << " SMS tasks\n";
    std::cout << "judgeTask isSame SMS pairs: "
              << sms_pair_stats.is_same_pairs
              << " / " << sms_pair_stats.total_pairs
              << " (same-cell pairs: "
              << sms_pair_stats.same_cell_pairs
              << ", full: " << sms_pair_stats.full_is_same_pairs
              << ", partial: " << sms_pair_stats.partial_is_same_pairs
              << ", compact: "
              << sms_pair_stats.compact_is_same_pairs
              << ", widened: "
              << sms_pair_stats.widened_is_same_pairs
              << ")\n";
#endif
    std::cout << "Per-stage averages (CUDA events, warm-up frames):\n";
    std::cout << "  arrange/grid : " << (total_arrange / warmup_frames) << " ms\n";
    std::cout << "  density      : " << (total_density / warmup_frames) << " ms\n";
    std::cout << "  force        : " << (total_force / warmup_frames) << " ms\n";
    std::cout << "  total kernel : " << (total_kernel / warmup_frames) << " ms\n";
    std::cout << "==================================================\n" << std::endl;
}

void HybridSystem::initializeScene(const std::string &file_name, const Scene &scene)
{
    const float step = scene.kernel * scene.interval;
    std::vector<FluidLattice> lattices;
    // Partial warps and the historical odd-pair pad still form signed indices.
    constexpr uint max_particles = INT_MAX - kSmsBlockThreads;
    uint total = 0;
    for (const auto &[begin, end] : scene.fluid_blocks)
    {
        for (float coordinate : {begin.x, begin.y, begin.z, end.x, end.y, end.z})
            if (!std::isfinite(coordinate))
                throw std::runtime_error("Non-finite fluid block coordinate: " + file_name);
        if (begin.x >= end.x || begin.y >= end.y || begin.z >= end.z) continue;

        FluidLattice &block = lattices.emplace_back();
        block.dims.x = block.appendAxis(begin.x, end.x, step);
        block.dims.y = block.appendAxis(begin.y, end.y, step);
        block.dims.z = block.appendAxis(begin.z, end.z, step);
        const std::uint64_t xy = static_cast<std::uint64_t>(block.dims.x) * block.dims.y;
        if (xy > (max_particles - total) / block.dims.z)
            throw std::runtime_error("Scene exceeds 32-bit particle indexing: " + file_name);
        total += static_cast<uint>(xy * block.dims.z);
    }
    if (total == 0)
        throw std::runtime_error("Scene generated 0 particles: " + file_name);

    transSysParaToDevice(&sys_para_);
    resetBuffer(total);
    for (const auto &block : lattices)
    {
        initializeFluidBlock(device_buff_.get_buff_list(),
                             device_buff_temp_.get_buff_list().position_d,
                             block.axes.data(), block.dims, nump_);
        nump_ += block.dims.x * block.dims.y * block.dims.z;
    }
    std::cout << "Number of particles: " << nump_ << std::endl;
#if GSPH_RTNN || GSPH_DXR || GSPH_GRANIT || GSPH_HIPRT_OPTIX || GSPH_COMPARE_CSR
    comparison_ = std::make_unique<ComparisonSystem>(nump_, sys_para_);
#else
    arrangement_ = std::make_unique<Arrangement>(
        device_buff_, device_buff_temp_, nump_, buff_capacity_,
        sys_para_.inv_cell_size, sys_para_.grid_size);
#endif
}

void HybridSystem::initializeScene2(const std::string &file_name)
{
    Scene scene;
    transSysParaToDevice(&sys_para_);

    resetBuffer(scene.recomm_nump);

    printf("spacing_lava %f \n", sys_para_.spacing_fluid);
    printf("self_density %f \n", sys_para_.self_density);

    float3 vel = make_float3(0, 0, 0);
    float tempera_1 = 50;
    float tempera_2 = 100;
    condition pha = FLUID;




    float low = 0.01f;
    float hig = 2.99f;
    for (float x = low; x < hig; x += sys_para_.spacing_fluid) //sf float x = range.first.x; x < range.second.x / 4; x += sys_para_.kernel * scene.interval
    {
        for (float y = low; y < hig / 4; y += sys_para_.spacing_fluid)
        {
            for (float z = hig*3 / 4; z < hig; z += sys_para_.spacing_fluid)
            {
                addParticle2(make_float3(x, y, z), vel, pha, tempera_1);
            }
        }
    }




    low = 0.01f;
    hig = 2.99f;
    for (float x = low; x < hig; x += sys_para_.spacing_fluid) //sf float x = range.first.x; x < range.second.x / 4; x += sys_para_.kernel * scene.interval
    {
        for (float y = low; y < hig/4; y += sys_para_.spacing_fluid)
        {
            for (float z = low; z < hig/4; z += sys_para_.spacing_fluid)
            {
                addParticle2(make_float3(x, y, z), vel, pha, tempera_1);
            }
        }
    }
    //pha = SOLID;
    low = 1.25;
    hig = 1.75;
    for (float x = low; x < hig; x += sys_para_.spacing_fluid) //sf float x = range.first.x; x < range.second.x / 4; x += sys_para_.kernel * scene.interval
    {
        for (float y = low; y < hig; y += sys_para_.spacing_fluid)
        {
            for (float z = low; z < hig; z += sys_para_.spacing_fluid)
            {
                if (pow(x - 1.5, 2) + pow(y - 1.5, 2) + pow(z - 1.5, 2) < 0.0625f){

                    addParticle2(make_float3(x, y, z), vel, pha, tempera_1);
                }
            }
        }
    }

    std::cout << "Number of particles: " << nump_ << std::endl;

    host_buff_.transfer(device_buff_, 0, nump_, cudaMemcpyHostToDevice);
    arrangement_ = std::make_unique<Arrangement>(
        device_buff_, device_buff_temp_, nump_, buff_capacity_,
        sys_para_.inv_cell_size, sys_para_.grid_size);
}

void HybridSystem::setPause()
{
    is_running_ = !is_running_;
}

bool HybridSystem::isRunning()
{
    return is_running_;
}

uint HybridSystem::getNumParticles()
{
    return nump_;
}

float3 HybridSystem::getPosition(unsigned int idx)
{
    if (!host_buff_.get_buff_list().final_position || idx >= nump_)
    {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
    return host_buff_.get_buff_list().final_position[idx];
}

void HybridSystem::insertParticles(unsigned int type)
{
    if (1 == type)
    {
        action1_ = !action1_;
    }
}


void HybridSystem::resetBuffer(uint nump)
{
    nump_ = 0U;
    buff_capacity_ = nump;

    host_buff_.free();
    device_buff_.free();
    device_buff_temp_.free();

    if (0 == nump) return;

    device_buff_.allocate(nump, kBuffTypeDevice);
    device_buff_temp_.allocateSubBuffer(&device_buff_);
}

#define COLORA(r,g,b,a) ((uint((a)*255.0f)<<24) | (uint((b)*255.0f)<<16) | (uint((g)*255.0f)<<8) | uint((r)*255.0f))

void HybridSystem::addParticle2(float3 position, float3 velocity, condition phase, float temperature)
{
    (void)temperature;
    if (host_buff_.get_type() == kBuffTypeNone)
    {
        host_buff_.allocate(buff_capacity_ > 0 ? buff_capacity_ : kDefaultBufferCapacity,
                            kBuffTypeHostPageable);
    }
    if (nump_ + 1 > buff_capacity_)
    {
        buff_capacity_ = buff_capacity_ > 0 ? buff_capacity_ * 2 : kDefaultBufferCapacity;
        host_buff_.reallocate(buff_capacity_);
        device_buff_.reallocate(buff_capacity_);
        device_buff_temp_.reallocate(buff_capacity_);
    }

    ParticleBufferList &host_list = host_buff_.get_buff_list();
    host_list.position_d[nump_] = make_float4(position.x, position.y, position.z, 0.0f);
    host_list.velocity[nump_] = velocity;
    if (host_list.final_position)
    {
        host_list.final_position[nump_] =
            position * sys_para_.sim_ratio + sys_para_.sim_origin;
    }
    if (host_list.color)
    {
        float3 color = make_float3(0.0f, 0.0f, 1.0f);
        host_list.color[nump_] = COLORA(color.x, color.y, color.z, 1);
        if (phase == FLUID)
        {
            host_list.color[nump_] = COLORA(
                (position.y / 3.0f) + 0.2f,
                (position.y / 3.0f) + 0.2f,
                (position.y / 3.0f) + 0.2f, 1.0f);
        }
    }

    ++nump_;
}

#undef COLORA

void HybridSystem::action1()
{
    static uint step = 0;
    float3 range_min = make_float3(0.48f, 0.6f, 0.48f);
    float3 range_max = make_float3(0.52f, 0.7f, 0.52f);
    uint original_nump = nump_;

    ++step;
    //if (step % 2 == 0) return;

    for (float x = range_min.x; x < range_max.x; x += sys_para_.spacing_fluid)
    {
        for (float y = range_min.y; y < range_max.y; y += sys_para_.spacing_fluid)
        {
            for (float z = range_min.z; z < range_max.z; z += sys_para_.spacing_fluid)
            {
                addParticle2(make_float3(x, y, z), make_float3(0, -6, 0), FLUID, 50);
            }
        }
    }
    BuffInit(device_buff_.get_buff_list(), nump_);
    host_buff_.transfer(device_buff_, original_nump, nump_ - original_nump, cudaMemcpyHostToDevice);
    arrangement_->resetNumParticle(nump_);
}


void HybridSystem::createPersistentCudaResources()
{
    // Guarded so repeated calls (e.g. lazy tick-event creation in tick()) do not leak.
#if !GSPH_HEADLESS
    createGraphicsCudaResources();
#endif

    if (get_detailed_time_ && !tick_events_created_)
    {
        for (int i = 0; i < 5; ++i)
        {
            CUDA_SAFE_CALL(cudaEventCreate(&tick_events_[i]));
        }
        tick_events_created_ = true;
    }
}

void HybridSystem::destroyPersistentCudaResources()
{
    if (tick_events_created_)
    {
        for (int i = 0; i < 5; ++i)
        {
            if (tick_events_[i]) CUDA_SAFE_CALL(cudaEventDestroy(tick_events_[i]));
            tick_events_[i] = nullptr;
        }
        tick_events_created_ = false;
    }
#if !GSPH_HEADLESS
    destroyGraphicsCudaResources();
#endif
}
}
