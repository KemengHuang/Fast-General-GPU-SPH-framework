//
// sph_hybrid_system.h
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#ifndef _SPH_HYBRID_SYSTEM_H
#define _SPH_HYBRID_SYSTEM_H

#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime.h>

#include "core/compile_config.h"

#if !GSPH_HEADLESS
#include <GL/glew.h>
#include "render/gl_texture.h"
#endif

#include "core/high_resolution_timer.h"
#include "grid/sph_arrangement.h"
#include "core/sph_parameter.h"
#include "particle/particle_buffer.h"

typedef unsigned int uint;

namespace sph
{
#if GSPH_COMPARE_CSR
class CsrSystem;
using ComparisonSystem = CsrSystem;
#elif GSPH_HIPRT_OPTIX
class HiprtOptixSystem;
using ComparisonSystem = HiprtOptixSystem;
#elif GSPH_GRANIT
class GranitSystem;
using ComparisonSystem = GranitSystem;
#elif GSPH_DXR
class DxrSystem;
using ComparisonSystem = DxrSystem;
#elif GSPH_RTNN
class RtnnSystem;
using ComparisonSystem = RtnnSystem;
#endif

const int kDefaultNumParticles = 65536;
extern const char *kDefaultSceneFileName;

bool initializeCudaDevice();

struct Scene
{
    std::vector<std::pair<float3, float3>> fluid_blocks;
    float interval = 0.5f;
    float mass = 0.02f;
    uint recomm_nump = kDefaultNumParticles;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float kernel = 0.03f;
    float time_step = 0.003f;
    float rest_density = 1000.0f;
    float gas_constant = 1.0f;
    float viscosity = 6.5f;
    float wall_damping = -0.5f;
};

class HybridSystem
{
public:
    HybridSystem(const float3 &real_world_side,
                 const float3 &sim_origin,
                 bool headless = false,
                 const std::string &scene_file = kDefaultSceneFileName);
    ~HybridSystem();

    void tick(bool single_step = false);
    void runBenchmark(int frames);
    void setPause();
    bool isRunning();
    uint getNumParticles();
    float3 getPosition(uint idx);

    void insertParticles(unsigned int type);

#if !GSPH_HEADLESS
    void drawParticles(float rad, int size);
    void drawInfo(GLdouble w, GLdouble h);
#endif
    int loop = 0;

private:
#if GSPH_COMPARE_RANGE
    void runRangeBenchmark(int frames);
#endif
    void initializeScene(const std::string &file_name, const Scene &scene);
    void initializeScene2(const std::string &file_name);
    void resetBuffer(uint nump);
    void addParticle2(float3 position, float3 velocity, condition phase, float temperature);

    void createPersistentCudaResources();
    void destroyPersistentCudaResources();
#if !GSPH_HEADLESS
    void initializeGraphics();
    void shutdownGraphics();
    void stageParticleDataForGraphics();
    void createGraphicsCudaResources();
    void destroyGraphicsCudaResources();
    void waitForGraphicsCopy();
#endif

    bool is_running_ = false;
    int frame_index_ = 0;
    uint nump_ = 0U;
    uint buff_capacity_ = 0U;
    ParticleBufferObject host_buff_;
    ParticleBufferObject device_buff_;
    ParticleBufferObject device_buff_temp_;

    SystemParameter sys_para_{};
    std::unique_ptr<Arrangement> arrangement_;
#if GSPH_RTNN || GSPH_DXR || GSPH_GRANIT || GSPH_HIPRT_OPTIX || GSPH_COMPARE_CSR
    std::unique_ptr<ComparisonSystem> comparison_;
#endif
#if !GSPH_HEADLESS
    HighResolutionTimerForWin frame_timer_;
#endif
    HighResolutionTimerForWin tick_timer_;
    bool headless_mode_ = false;
    bool get_detailed_time_ = false;
    float total_time_ = 0.0f;
    float pre_time_ = 0.0f, density_time_ = 0.0f, force_time_ = 0.0f;
    bool generate_mesh_ = false;
    bool add_smoke_ = false;

#if !GSPH_HEADLESS
    // Rendering and CUDA-GL interop resources are absent from headless builds.
    PNGTexture particle_texture_;
    GLuint position_vbo_ = 0;
    GLuint color_vbo_ = 0;

    void registerGraphicsResources();
    void unregisterGraphicsResources();

    cudaGraphicsResource_t position_vbo_res_ = nullptr;
    cudaGraphicsResource_t color_vbo_res_ = nullptr;
    bool vbo_resources_registered_ = false;

    // Asynchronous fallback used when CUDA-GL interop is unavailable.
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t compute_done_event_ = nullptr;
    cudaEvent_t copy_done_event_ = nullptr;
#endif

    cudaEvent_t tick_events_[5] = {};
    bool tick_events_created_ = false;

    // action
    void action1();
    bool action1_ = false;

    float pcisph_density_factor = 0.0f;
};

}

#endif/*_SPH_HYBRID_SYSTEM_H*/
