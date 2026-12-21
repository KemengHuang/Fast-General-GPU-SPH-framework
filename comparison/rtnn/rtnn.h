#pragma once

#include "core/sph_parameter.h"
#include "particle/particle_buffer.h"
#include <memory>

namespace sph {

class RtnnSystem
{
public:
    RtnnSystem(unsigned int count, const SystemParameter &physics);
    ~RtnnSystem();
    void arrange(ParticleBufferObject &particles, ParticleBufferObject &alternate);
    void density();
    void force();
    void report() const;
    void range();
    const struct RtnnParams &parameters() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
