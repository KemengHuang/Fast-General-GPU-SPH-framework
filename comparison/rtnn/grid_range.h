#pragma once

#include "grid/sph_arrangement.h"

namespace sph {

// Bounded RTNN radius queries include the query point and use strict r^2 < h^2.
// Rows have capacity slots and must be initialized to UINT_MAX before use.
enum class RangeMode { Full, Transposed, Bounded };

// Call after arrangeHybridFrame(), passing the newly sorted buffers. Counts
// refer to physical indices. By default neighbors[size_t(i) * capacity + k]
// belongs to i = rayToQuery[ray]. The optional transposed layout uses
// neighbors[(size_t(ray / 32) * capacity + k) * 32 + ray % 32] instead.
// Pad count to a multiple of 32 when allocating the transposed layout.
// Full and Transposed count all hits. Bounded does not write counts or rayToQuery.
void gridRange(Arrangement &grid, ParticleBufferList buffers, unsigned int count,
               unsigned int *neighbors, unsigned int *counts, unsigned int capacity,
               unsigned int *rayToQuery, RangeMode mode = RangeMode::Full);

#if GSPH_GRID_CSR
// Both passes use the same arranged particle order. Prefix-sum the n row
// counts into n + 1 offsets before filling the packed, unpadded ID array.
void gridCountCsr(Arrangement &grid, ParticleBufferList buffers, unsigned n,
                  unsigned long long *counts);
void gridFillCsr(Arrangement &grid, ParticleBufferList buffers, unsigned n,
                 const unsigned long long *offsets, unsigned *ids);
#endif

} // namespace sph
