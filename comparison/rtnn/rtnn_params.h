#pragma once

#include "core/sph_parameter.h"
#include <optix_types.h>

namespace sph {

struct RtnnParams
{
    OptixTraversableHandle handle;
    SystemParameter physics;
    const float3 *points;
    float4 *position_d;
    float4 *evaluated_velocity;
    float3 *acceleration;
    unsigned int *neighbor_counts;
    unsigned int *first_hit;
    const unsigned int *ray_to_query;
    unsigned int *neighbors;
    unsigned int capacity;
    unsigned int transposed;
};

} // namespace sph
