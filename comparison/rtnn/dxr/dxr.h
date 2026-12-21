#pragma once

#include <memory>

namespace sph {

struct SystemParameter;
class ParticleBufferObject;

// Native D3D12 DXR 1.1 inline-query variant of StarsX/RayTracedSPH.
class DxrSystem
{
public:
    DxrSystem(unsigned count, const SystemParameter &);
    ~DxrSystem();
    void arrange(ParticleBufferObject &particles, ParticleBufferObject &alternate);
    void density();
    void force();
    void report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
