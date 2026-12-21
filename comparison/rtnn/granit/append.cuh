#pragma once

#include "params.h"

namespace sph {

static __forceinline__ __device__ void appendNeighbor(const GranitParams &params, unsigned i, unsigned j)
{
    const unsigned slot = atomicAdd(params.cursor + i, 1u);
    if (params.ids)
    {
        const auto index = params.offsets[i] + slot;
        if (index < params.offsets[i + 1])
            params.ids[index] = j;
        else
            atomicExch(params.error, 1u);
    }
}

} // namespace sph
