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
#if !GSPH_HEADLESS
#include <GL/glew.h>
#include "gl_texture.h"
#endif
#include "high_resolution_timer.h"
#include "sph_arrangement.cuh"
#include "sph_parameter.h"
#include "sph_particle.h"

typedef unsigned int uint;

namespace sph
{

const int kDefaultNumParticles = 65536;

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
    HybridSystem(const float3 &real_world_side, const float3 &sim_origin,
                 const std::string &scene_file = "scene_default.json",
                 bool benchmark = false);
    void runBenchmark(int frames);
    ~HybridSystem();

    void tick();                            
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
    void initializeScene(const std::string &file_name, Scene scene);
    void initializeScene2(const std::string &file_name);
    void resetBuffer(uint nump);
	void addParticle2(float3 position, float3 velocity, condition phase, float temperature);
    void addParticle(float3 position, float3 velocity = make_float3(0.0f, 0.0f, 0.0f), int color_type = 1);
    bool is_running_ = false;
    uint nump_ = 0U;
    uint buff_capacity_ = 0U;
    ParticleBufferObject host_buff_;
    ParticleBufferObject device_buff_;
    ParticleBufferObject device_buff_temp_;

    ParticleBufferObject device_buff_data_;

    SystemParameter sys_para_{};
    bool benchmark_mode_ = false;
    int tra_count_ = 0;
    //std::unique_ptr<Arrangement> arrangement_;
    Arrangement *arrangement_ = nullptr;
	float particle_interval = 0.5f;
    HighResolutionTimerForWin frame_timer_;
    bool get_detailed_time_;
    float total_time_ = 0.0f;
    float pre_time_ = 0.0f, density_time_ = 0.0f, force_time_ = 0.0f;
    bool generate_mesh_;
	bool add_smoke_;

#if !GSPH_HEADLESS
    // render
    PNGTexture particle_texture_;
    GLuint position_vbo_ = 0;
    GLuint color_vbo_ = 0;
#endif

	// action
	void action1();
	bool action1_ = false;

	//sf add
	float pcisph_density_factor;
};

}

#endif/*_SPH_HYBRID_SYSTEM_H*/
