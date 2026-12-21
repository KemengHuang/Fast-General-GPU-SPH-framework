#pragma once

#include <optix_types.h>
#include "rt_backend.h"

#if GSPH_GRANIT_SINGLE_PASS
#include <type_traits>
namespace cudadem {
#include "granit_pair_type.cuh"
}
#endif

namespace sph {

// Both builds use upstream search inputs. Only the output storage changes.
struct GranitParams
{
    cudadem::rt::SearchInput input;
    OptixTraversableHandle traversable;
#if GSPH_GRANIT_SINGLE_PASS
    cudadem::ContactPair *pairs;
    unsigned long long *count;
    int capacity;
#else
    unsigned long long *offsets;
    unsigned *cursor;
    unsigned *ids;
#endif
    unsigned *error;
};

} // namespace sph
