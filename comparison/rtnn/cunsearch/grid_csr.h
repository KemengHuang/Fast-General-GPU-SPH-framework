#pragma once

#include "core/sph_parameter.h"
#include <cstddef>
#include <memory>

namespace sph {

class Arrangement;
class ParticleBufferObject;

// Materialize the production grid traversal as directed CSR. Rows and IDs
// refer to the sorted particles returned by search(), valid until the next call.
class GridCsr {
public:
    GridCsr(unsigned n, const SystemParameter &physics);
    ~GridCsr();
    GridCsr(const GridCsr &) = delete;
    GridCsr &operator=(const GridCsr &) = delete;

    void search(ParticleBufferObject &particles, ParticleBufferObject &alternate);
    const unsigned long long *offsets() const { return offsets_; }
    const unsigned *ids() const { return ids_; }
    unsigned long long edges() const { return edges_; }

private:
    const unsigned n_;
    const float invCellSize_;
    const ushort3 gridSize_;
    std::unique_ptr<Arrangement> grid_;
    ParticleBufferObject *particles_ = nullptr;
    ParticleBufferObject *alternate_ = nullptr;
    unsigned long long *offsets_ = nullptr;
    unsigned *ids_ = nullptr;
    unsigned long long edges_ = 0;
    unsigned long long capacity_ = 0;
    void *scanTemp_ = nullptr;
    std::size_t scanBytes_ = 0;
};

} // namespace sph
