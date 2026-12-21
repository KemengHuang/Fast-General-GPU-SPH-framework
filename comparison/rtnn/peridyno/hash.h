#pragma once

#include "core/sph_parameter.h"
#include <memory>

namespace sph {

namespace peri {
#ifdef __CUDACC__
extern __constant__ int offset_nq[27][3];
#endif
} // namespace peri

struct PeriGrid
{
    using Coord = float4;
    static constexpr int INVALID = -1;
    int num, nx, ny, nz, particle_num;
    float ds;
    float3 lo;
    int *ids, *counter, *index;
#ifdef __CUDACC__
    #include "peridyno_grid.cuh"
#endif
};

class PeriHash
{
public:
    PeriHash(unsigned n, const SystemParameter &s);
    ~PeriHash();
    void build(const float4 *positions);
    PeriGrid grid() const;
    void search(const float4 *positions);
    const unsigned long long *offsets() const;
    const unsigned *ids() const;
    unsigned long long edges() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
