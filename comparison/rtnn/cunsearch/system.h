#pragma once
#include "core/sph_parameter.h"
#include "particle/particle_buffer.h"
#include <memory>

namespace sph {

class CsrSystem
{
public:
    CsrSystem(unsigned count, const SystemParameter &physics);
    ~CsrSystem();
    void arrange(ParticleBufferObject &particles, ParticleBufferObject &alternate);
    void density();
    void force();
    void report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
