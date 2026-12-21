#pragma once
#include "core/sph_parameter.h"
#include <optix_types.h>

namespace sph {

struct HiprtOptixParams
{
    SystemParameter physics;
    OptixTraversableHandle handle;
    float4 *positions;
    float4 *velocities;
    float3 *accelerations;
    unsigned *counts;
    const unsigned *order;
};

} // namespace sph
