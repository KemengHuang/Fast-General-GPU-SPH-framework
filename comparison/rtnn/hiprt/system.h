#pragma once
#include <memory>

namespace sph {

struct SystemParameter;
class ParticleBufferObject;

class HiprtOptixSystem
{
public:
    HiprtOptixSystem(unsigned count, const SystemParameter &physics);
    ~HiprtOptixSystem();
    void arrange(ParticleBufferObject &particles, ParticleBufferObject &);
    void density();
    void force();
    void report() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
