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
// over-provisioned grid (excess blocks exit immediately), so a simulation frame
// needs no host-side synchronization. When 0 (default), the host reads the two
// scalars back once per frame with a single stream sync and launches exact grids.
// Measured on RTX 4090 with 3.94M particles, the exact-grid path is slightly
// faster (~2%): scheduling the ~200k over-provisioned blocks costs more than
// the single mid-frame sync does.
#ifndef HYBRID_DEVICE_GRID_SIZING
#define HYBRID_DEVICE_GRID_SIZING 0
#endif

namespace sph
{

    // One 32-particle task is assigned to each warp. Pairs marked by the
    // historical judgeTask policy may share one 64-neighbor batch; all other
    // pairs retain independent register iterators.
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
    constexpr int kSmsMinBlocksPerSm = 10;
    constexpr unsigned int kFullWarpMask = 0xffffffffu;

	const int kInvalidCellIdx = 0xffffffff;

	__device__ __host__
		inline int ceil_int(int a, int b) { return (a + b - 1) / b; }

	__device__
		inline unsigned short clampScaledCoord(float scaled_pos, int upper_exclusive)
	{
			const float max_coord =
				static_cast<float>(upper_exclusive > 0 ? upper_exclusive - 1 : 0);
			return static_cast<unsigned short>(
				fminf(fmaxf(floorf(scaled_pos), 0.0f), max_coord));
		}

	__device__
		inline ushort3 ParticlePos2CellPos(const float4 &pos, float inv_cell_size)
	{
			return make_ushort3(
				clampScaledCoord(pos.x * inv_cell_size, 65535),
				clampScaledCoord(pos.y * inv_cell_size, 65535),
				clampScaledCoord(pos.z * inv_cell_size, 65535));
		}
	__device__
		inline ushort3 ParticlePos2CellPos(const float4 &pos, float inv_cell_size, const ushort3 &grid_size)
	{
			return make_ushort3(
				clampScaledCoord(pos.x * inv_cell_size, grid_size.x),
				clampScaledCoord(pos.y * inv_cell_size, grid_size.y),
				clampScaledCoord(pos.z * inv_cell_size, grid_size.z));
		}
	__device__
		inline ushort3 ParticlePos2CellPosM(const float4 &pos, float inv_cell_size)
	{
			const float rat = 4.f * inv_cell_size;
			return make_ushort3(
				clampScaledCoord(pos.x * rat, 65535),
				clampScaledCoord(pos.y * rat, 65535),
				clampScaledCoord(pos.z * rat, 65535));
		}
	__device__
		inline ushort3 ParticlePos2CellPosM(const float4 &pos, float inv_cell_size, const ushort3 &grid_size)
	{
			const float rat = 4.f * inv_cell_size;
			return make_ushort3(
				clampScaledCoord(pos.x * rat, static_cast<int>(grid_size.x) << 2),
				clampScaledCoord(pos.y * rat, static_cast<int>(grid_size.y) << 2),
				clampScaledCoord(pos.z * rat, static_cast<int>(grid_size.z) << 2));
		}
	__device__
		inline int CellPos2CellIdx(const ushort3 &cell_pos, const ushort3 &grid_size)
	{
			if (cell_pos.x >= grid_size.x ||
				cell_pos.y >= grid_size.y ||
				cell_pos.z >= grid_size.z)
				return kInvalidCellIdx;
			return cell_pos.x + grid_size.x * (cell_pos.y + grid_size.y * cell_pos.z);
		}

	__device__
		inline int ParticlePos2CellIdx(const float4 &pos, const ushort3 &grid_size, float inv_cell_size)
	{
			const ushort3 cell_pos = ParticlePos2CellPos(pos, inv_cell_size, grid_size);
			return cell_pos.x + grid_size.x * (cell_pos.y + grid_size.y * cell_pos.z);
		}
	__device__
		inline int CellPos2CellIdxM(const ushort3 &cell_pos, const ushort3 &grid_size)
	{
			if (cell_pos.x >= (grid_size.x << 2) ||
				cell_pos.y >= (grid_size.y << 2) ||
				cell_pos.z >= (grid_size.z << 2))
				return kInvalidCellIdx;

			int x = cell_pos.x & 0x03;
			int y = cell_pos.y & 0x03;
			int z = cell_pos.z & 0x03;
			int xx = (cell_pos.x >> 2);
			int yy = (cell_pos.y >> 2);
			int zz = (cell_pos.z >> 2);

			int idc = xx + grid_size.x * (yy + grid_size.y * zz);

			int idi = y + ((z + (x<<2))<<2);
			int id = (idc << 6) | (idi);
			return id;
		}
	__device__
		inline int ParticlePos2CellIdxM(const float4 &pos, const ushort3 &grid_size, float inv_cell_size)
	{
			const ushort3 cell_pos = ParticlePos2CellPosM(pos, inv_cell_size, grid_size);
			const int x = cell_pos.x & 0x03;
			const int y = cell_pos.y & 0x03;
			const int z = cell_pos.z & 0x03;
			const int xx = (cell_pos.x >> 2);
			const int yy = (cell_pos.y >> 2);
			const int zz = (cell_pos.z >> 2);
			const int idc = xx + grid_size.x * (yy + grid_size.y * zz);
			const int idi = y + ((z + (x << 2)) << 2);
			return (idc << 6) | idi;
		}
	__device__
		inline ushort3 CellIdx2CellPos(int idx, const ushort3 &grid_size)
	{
			return make_ushort3(idx % grid_size.x,
				idx / grid_size.x % grid_size.y,
				idx / grid_size.x / grid_size.y);
		}

}

#endif/*_SPH_UTILS_CUH*/
