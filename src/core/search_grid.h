#pragma once

#include "core/sph_utils.cuh"

namespace sph {

// Integer coordinates refer to coarse cells in the fixed world lattice.
// Only keys and neighbor indices are local. Positions stay in world space.
struct SearchGrid
{
    ushort3 origin;
    ushort3 size;

    __device__ __forceinline__ ushort3 microCell(const float4 &position, float inv_cell_size) const
    {
#if GSPH_ADAPTIVE_GRID
        const float scale = 4.f * inv_cell_size;
        return make_ushort3(localAxis(position.x * scale, origin.x, size.x),
                            localAxis(position.y * scale, origin.y, size.y),
                            localAxis(position.z * scale, origin.z, size.z));
#else
        return ParticlePos2CellPosM(position, inv_cell_size, size);
#endif
    }

private:
    __device__ static __forceinline__ unsigned short localAxis(
        float scaled, int first, int cells)
    {
        // Round on the original lattice before subtracting the integer
        // offset. A particle beyond the window marks its outermost cell.
        const int base = first << 2;
        const float last = static_cast<float>(base + (cells << 2) - 1);
        const float bounded = fminf(fmaxf(floorf(scaled), static_cast<float>(base)), last);
        return static_cast<unsigned short>(static_cast<int>(bounded) - base);
    }
};

} // namespace sph
