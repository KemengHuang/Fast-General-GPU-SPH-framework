//
// sph_utils.cuh
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#ifndef _SPH_UTILS_CUH
#define _SPH_UTILS_CUH

#include "core/compile_config.h"

#include <math.h>
#include <cuda_runtime.h>

// When 1, the hybrid density/force kernels read the TRA/SMS split point and the
// SMS task count from device memory and are launched with a conservatively
// over-provisioned grid (excess blocks exit immediately). Adaptive search then
// needs a separate bounds readback. When 0 (default), the host reads task counts
// and optional bounds together with one event wait and launches exact grids.
// Measured on RTX 4090 with 3.94M particles, the exact-grid path is slightly
// faster (~2%): scheduling the ~200k over-provisioned blocks costs more than
// the single mid-frame sync does.
#ifndef HYBRID_DEVICE_GRID_SIZING
#define HYBRID_DEVICE_GRID_SIZING 0
#endif

namespace sph
{

    // judgeTask pairs remain globally aligned even for eight-warp launches.
    constexpr int kSmsTaskParticles = 32;
    constexpr int kSmsBlockThreads = 64;
    constexpr int kSmsTasksPerBlock = kSmsBlockThreads / kSmsTaskParticles;
#if GSPH_USE_REGISTER_SMS
    constexpr int kHybridBlockThreads = 256;
#else
    constexpr int kHybridBlockThreads = kSmsBlockThreads;
#endif
    constexpr int kHybridSmsTasksPerBlock =
        kHybridBlockThreads / kSmsTaskParticles;
    constexpr int kForceBlockThreads = GSPH_USE_EXPERIMENTAL_FORCE
        ? kSmsBlockThreads : kHybridBlockThreads;
    constexpr int kForceSmsTasksPerBlock = kForceBlockThreads / kSmsTaskParticles;
    constexpr unsigned int kFullWarpMask = 0xffffffffu;

    constexpr int kInvalidCellIdx = -1;

    // Launch counts are non-negative. Round up without signed overflow.
    __device__ __host__ inline int ceil_int(int a, int b)
    {
        return (static_cast<unsigned int>(a) + b - 1u) / static_cast<unsigned int>(b);
    }

    __device__ inline unsigned short clampScaledCoord(float scaled_pos, int upper_exclusive)
    {
        const float max_coord =
            static_cast<float>(upper_exclusive > 0 ? upper_exclusive - 1 : 0);
        return static_cast<unsigned short>(
            fminf(fmaxf(floorf(scaled_pos), 0.0f), max_coord));
    }

    __device__ inline ushort3 ParticlePos2CellPos(const float4 &pos, float inv_cell_size)
    {
        return make_ushort3(
            clampScaledCoord(pos.x * inv_cell_size, 65535),
            clampScaledCoord(pos.y * inv_cell_size, 65535),
            clampScaledCoord(pos.z * inv_cell_size, 65535));
    }

    __device__ inline ushort3 ParticlePos2CellPos(const float4 &pos, float inv_cell_size, const ushort3 &grid_size)
    {
        return make_ushort3(
            clampScaledCoord(pos.x * inv_cell_size, grid_size.x),
            clampScaledCoord(pos.y * inv_cell_size, grid_size.y),
            clampScaledCoord(pos.z * inv_cell_size, grid_size.z));
    }

    __device__ inline ushort3 ParticlePos2CellPosM(const float4 &pos, float inv_cell_size)
    {
        const float rat = 4.f * inv_cell_size;
        return make_ushort3(
            clampScaledCoord(pos.x * rat, 65535),
            clampScaledCoord(pos.y * rat, 65535),
            clampScaledCoord(pos.z * rat, 65535));
    }

    __device__ inline ushort3 ParticlePos2CellPosM(const float4 &pos, float inv_cell_size, const ushort3 &grid_size)
    {
        const float rat = 4.f * inv_cell_size;
        return make_ushort3(
            clampScaledCoord(pos.x * rat, static_cast<int>(grid_size.x) << 2),
            clampScaledCoord(pos.y * rat, static_cast<int>(grid_size.y) << 2),
            clampScaledCoord(pos.z * rat, static_cast<int>(grid_size.z) << 2));
    }

    __device__ inline int CellPos2CellIdx(const ushort3 &cell_pos, const ushort3 &grid_size)
    {
        if (cell_pos.x >= grid_size.x ||
            cell_pos.y >= grid_size.y ||
            cell_pos.z >= grid_size.z)
            return kInvalidCellIdx;
        return cell_pos.x + grid_size.x * (cell_pos.y + grid_size.y * cell_pos.z);
    }

    __device__ inline int ParticlePos2CellIdx(const float4 &pos, const ushort3 &grid_size, float inv_cell_size)
    {
        const ushort3 cell_pos = ParticlePos2CellPos(pos, inv_cell_size, grid_size);
        return cell_pos.x + grid_size.x * (cell_pos.y + grid_size.y * cell_pos.z);
    }

    // X is the fastest-changing coarse coordinate. Within each coarse cell
    // the micro-cell key is X:Z:Y, so an X slice occupies 16 consecutive keys.
    __device__ inline int microCellIndex(ushort3 cell, ushort3 grid)
    {
        const int coarse = (cell.x >> 2) + grid.x * ((cell.y >> 2) + grid.y * (cell.z >> 2));
        const int local = ((cell.x & 3) << 4) | ((cell.z & 3) << 2) | (cell.y & 3);
        return (coarse << 6) | local;
    }

    __device__ inline int CellPos2CellIdxM(const ushort3 &cell_pos, const ushort3 &grid_size)
    {
        if (cell_pos.x >= (grid_size.x << 2) ||
            cell_pos.y >= (grid_size.y << 2) ||
            cell_pos.z >= (grid_size.z << 2))
            return kInvalidCellIdx;
        return microCellIndex(cell_pos, grid_size);
    }

    __device__ inline int ParticlePos2CellIdxM(
        const float4 &pos, const ushort3 &grid_size, float inv_cell_size)
    {
        const ushort3 cell = ParticlePos2CellPosM(pos, inv_cell_size, grid_size);
        return microCellIndex(cell, grid_size);
    }

    __device__ inline ushort3 CellIdx2CellPos(int idx, const ushort3 &grid_size)
    {
        return make_ushort3(idx % grid_size.x,
            idx / grid_size.x % grid_size.y,
            idx / grid_size.x / grid_size.y);
    }

}

#endif/*_SPH_UTILS_CUH*/
