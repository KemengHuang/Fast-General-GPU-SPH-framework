#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace sph {

class ParticleBufferObject;

class PeriMorton
{
public:
    explicit PeriMorton(unsigned n);
    ~PeriMorton();
    PeriMorton(const PeriMorton &) = delete;
    PeriMorton &operator=(const PeriMorton &) = delete;

    void sort(ParticleBufferObject &particles, ParticleBufferObject &alternate);

private:
    unsigned n_;
    float4 *lower_ = nullptr;
    unsigned *keys_ = nullptr;
    unsigned *sortedKeys_ = nullptr;
    unsigned *indices_ = nullptr;
    unsigned *sortedIndices_ = nullptr;
    std::size_t bytes_ = 0;
    void *scratch_ = nullptr;
};

} // namespace sph
