#pragma once

#include "core/sph_parameter.h"

namespace sph {

// Unofficial GPU adaptation of TreeNSearch for a single fixed-radius point set.
// CSR rows and neighbor IDs are in input order, even when Morton order changes.
class TreeCuda {
public:
    TreeCuda(unsigned n, const SystemParameter &physics);
    ~TreeCuda();
    TreeCuda(const TreeCuda &) = delete;
    TreeCuda &operator=(const TreeCuda &) = delete;

    void search(const float4 *positions);
    const unsigned long long *offsets() const;
    const unsigned *ids() const;
    unsigned long long edges() const;

private:
    struct Impl;
    Impl *impl_;
};

} // namespace sph
