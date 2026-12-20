//
// sph_kernel_shared_data.cuh
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#ifndef _SOLVER_KERNEL_COMMON_CUH_
#define _SOLVER_KERNEL_COMMON_CUH_


#define LOG_NUM_BANKS_MINE	 5
#define CONFLICT_FREE_OFFSET_MINE(index) ((index) >> LOG_NUM_BANKS)


#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "core/cuda_math.cuh"
#include "particle/particle_buffer.h"
#include "core/sph_utils.cuh"
#include "core/sph_parameter.h"

namespace sph
{
// Thread/grid defaults (originally in sph_kernel.cu)
const int kDefaultNumThreadSMS = 32;
const int kDefulatMinBlocksSMS = 10;
const int kDefaultNumThreadSMS2 = 64;
const int kDefaultNumThreadTRA = 128;
const int kNumberNeighborCells = 27;

// Constant system parameter: single definition lives in device_context.cu
extern __constant__ SystemParameter kDevSysPara;

__device__ __host__
inline float3 cal_rePos(const float4 &pos4, const float4 &pos3) {
    return make_float3(pos3.x - pos4.x, pos3.y - pos4.y, pos3.z - pos4.z);
}

__device__ __host__
inline unsigned int ceil_uint(unsigned int a, unsigned int b) { return (a + b - 1) / b; }

__device__ __host__
inline float powf_2(float base) { return base * base; }

__device__ __host__
inline float powf_3(float base) { return base * base * base; }

__device__ __host__
inline float powf_7(float base)
{
    return base * base * base * base * base * base * base;
}

typedef unsigned int uint;

#define COLORA(r,g,b,a)    ( (uint((a)*255.0f)<<24) | (uint((b)*255.0f)<<16) | (uint((g)*255.0f)<<8) | uint((r)*255.0f) )

__device__ __host__
inline ushort3 calCI(const ushort3& in){
    ushort3 outd;
    outd.x = in.x >> 2;
    outd.y = in.y >> 2;
    outd.z = in.z >> 2;
    return outd;
}

__device__ __forceinline__ ParticleIdxRange findTraNeighborParticleRange(
    const int *micro_cell_offsets, const int *cell_offsets,
    const int *cell_particle_counts, const ushort3& coarse_cell,
    int local_micro_x, int y_offset, int z_offset,
    const ushort3& grid_size)
{
    const int neighbor_y = static_cast<int>(coarse_cell.y) + y_offset;
    const int neighbor_z = static_cast<int>(coarse_cell.z) + z_offset;
    if (neighbor_y < 0 || neighbor_y >= grid_size.y ||
        neighbor_z < 0 || neighbor_z >= grid_size.z)
        return ParticleIdxRange(0, 0);

    ushort3 neighbor_cell = make_ushort3(
        coarse_cell.x - 1, neighbor_y, neighbor_z);
    const int left_cell = CellPos2CellIdx(neighbor_cell, grid_size);
    ++neighbor_cell.x;
    const int middle_cell = CellPos2CellIdx(neighbor_cell, grid_size);
    ++neighbor_cell.x;
    const int right_cell = CellPos2CellIdx(neighbor_cell, grid_size);

    const int begin = left_cell == kInvalidCellIdx
        ? __ldg(&cell_offsets[middle_cell])
        : __ldg(&micro_cell_offsets[
            (left_cell << 6) + (local_micro_x << 4)]);
    int count = __ldg(&cell_particle_counts[middle_cell]);
    if (left_cell != kInvalidCellIdx)
        count += __ldg(&cell_offsets[middle_cell]) - begin;

    if (right_cell != kInvalidCellIdx)
    {
        if (local_micro_x == 3)
        {
            count += __ldg(&cell_particle_counts[right_cell]);
        }
        else
        {
            const int right_micro_begin = right_cell << 6;
            count += __ldg(&micro_cell_offsets[
                right_micro_begin + ((local_micro_x + 1) << 4)])
                - __ldg(&micro_cell_offsets[right_micro_begin]);
        }
    }
    return ParticleIdxRange(begin, begin + count);
}

#if GSPH_USE_REGISTER_SMS
__device__ __forceinline__ ParticleIdxRange findTraNeighborParticleRangeSpherical(
    const int *__restrict__ micro_cell_offsets,
    const float4& self_pos, const ushort3& coarse_cell,
    int ny, int nz, const ushort3& grid_size,
    float cell_size, float inv_cell_size, float eps_r2, float eps_d)
{
    const float oy = static_cast<float>(ny) * cell_size;
    const float oz = static_cast<float>(nz) * cell_size;
    const float dy_row = fmaxf(
        0.0f, fmaxf(oy - self_pos.y, self_pos.y - (oy + cell_size)));
    const float dz_row = fmaxf(
        0.0f, fmaxf(oz - self_pos.z, self_pos.z - (oz + cell_size)));
    const float rem_yz = eps_r2 - (dy_row * dy_row + dz_row * dz_row);
    if (rem_yz <= 0.0f)
        return ParticleIdxRange(0, 0);

    const float max_dx = sqrtf(rem_yz) + eps_d;
    const float inv_ms = 4.0f * inv_cell_size;
    const float x0 = (static_cast<float>(coarse_cell.x) - 1.0f) * cell_size;

    const int gx_dom_min = (coarse_cell.x > 0) ? 0 : 4;
    const int gx_dom_max = (coarse_cell.x + 1 < grid_size.x) ? 11 : 7;
    const int gx_min = max(gx_dom_min,
        static_cast<int>(floorf((self_pos.x - max_dx - x0) * inv_ms)));
    const int gx_max = min(gx_dom_max,
        static_cast<int>(floorf((self_pos.x + max_dx - x0) * inv_ms)));
    if (gx_min > gx_max)
        return ParticleIdxRange(0, 0);

    const int middle_cell_id = static_cast<int>(coarse_cell.x)
        + static_cast<int>(grid_size.x)
        * (ny + static_cast<int>(grid_size.y) * nz);
    const int micro_begin = (middle_cell_id << 6) + ((gx_min - 4) << 4);
    const int micro_end = micro_begin + ((gx_max - gx_min + 1) << 4);
    return ParticleIdxRange(
        __ldg(&micro_cell_offsets[micro_begin]),
        __ldg(&micro_cell_offsets[micro_end]));
}
#endif



const int kNumSharedData = 32;
const int kNumNeighborCells = 64;


const int rate = 2;


// Texture reads removed: use buff_list.position_d / buff_list.evaluated_velocity directly

struct GrediData
{
    float3  pos;
    float3  gradP1;
    float3  gradP2;
    float3  gradA1;
    float3  gradA2;
    float   sP1;
    float   sP2;
    float   sA1;
    float   sA2;
};

struct DivergData
{
    float3  pos;
    float3  mixVelo;
    float  diveVm1;
    float  diveVm2;
    float  diveAVm1;
    float  diveAVm2;
    float3   sVm1;
    float3   sVm2;
    float   sA1;
    float   sA2;
};

struct DivergTenData
{
    float3  pos;
    float3  mixVelo;
    float   mixVisc;
    float   mixPre;

    float3  diveTD;
    float3  diveTDM;
    float3  divePre;

    float3   sVm1;
    float3   sVm2;
    float   sA1;
    float   sA2;
};

struct CDAPData
{
    float4  pos;
};

struct CFData
{
    float4  pos;
    float4  ev;
//    float   pres;
    float3  grad_color;
    float   lplc_color;
};

//sf struct PCISPH
struct pciCDAPData
{
	float3  predicted_pos;
};

struct pciCFData
{
	float3  pos;
	float   correction_pres;
};

class SimDenSharedData
{
public:
    __device__ SimDenSharedData(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < 9) {
            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, idx % 3 - 1, idx / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[idx] = 0;
                cell_nump_[idx] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[idx] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[idx] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(const ParticleBufferList& buff_list) {

        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
       //     register float3 *tp
         //       register float3 *tp = (float3*)(buff_list.position_d + read_idx);

                position_[idx] = buff_list.position_d [read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float4 & getPos(uint idx) {
        return position_[idx];
    }
private:
    //  __device__ void addOneCellPos(ushort3 &cell_pos);

    float4 position_[kNumSharedData];
    int cell_offset_[9];
    int cell_nump_[9];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];
};
class SimDenSharedData128
{
public:
    __device__ SimDenSharedData128(){}

	__device__ void initialize(const int& minz, const int& maxz, const int& min, const int& max, int *celloffM, const int& isSame, int *cell_offset, int *cell_nump, ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = (idx>>5);
        int bj = idx % 32+(isSame)*(bi<<5);
        if (bj < 9) {
            int kk = bi * 9 + bj;
            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, bj % 3 - 1, bj / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[kk] = 0;
                cell_nump_[kk] = 0;
            }
			else {
				int nid_left, nid_mid, nid_right;
				nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
				++neighbor_pos.x;
				nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
				++neighbor_pos.x;
				nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
				cell_offset_[kk] =
					kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : celloffM[(nid_left << 6) + (min << 4)];
				int nc = 1;
				int my_cell_nump = cell_nump[nid_mid];
				if (kInvalidCellIdx != nid_left) {
					my_cell_nump += cell_offset[nid_mid] - celloffM[(nid_left << 6) + (min << 4)];
					nc++;
				}//cell_nump[nid_left];
				if (max == 3){
					if (kInvalidCellIdx != nid_right) {
						my_cell_nump += cell_nump[nid_right];
						nc++;
					}
				}
				else{
					if (kInvalidCellIdx != nid_right) {
						my_cell_nump += celloffM[(nid_right << 6) + ((max + 1) << 4)] - celloffM[(nid_right << 6)];//cell_nump[nid_right];
						nc++;
					}
				}
				int leftl = (kInvalidCellIdx == nid_left ? 0 : 4 - min);
				int rightl = (kInvalidCellIdx == nid_right ? 0 : 1 + max);
				int leng = 4 + leftl + rightl;

				if (my_cell_nump > leng * 22){
					if (((minz > 0) && ((kk % 9) < 3))){
						int begin_ = kInvalidCellIdx == nid_left ? (nid_mid << 6) : (nid_left << 6) + (min << 4);
						cell_begin[kk] = begin_;
						if (my_cell_nump>0){
							int lay = 0;
							while ((celloffM[begin_ + ((lay + 1) << 4)] - celloffM[begin_ + (minz << 2) + (lay << 4)]) == 0){
								lay++;
								if (lay >= leng){
									my_cell_nump = 0;
								}
							}
						}
					}
					else if (((maxz < 3) && ((kk % 9) > 5))){
						int begin_ = kInvalidCellIdx == nid_left ? (nid_mid << 6) : (nid_left << 6) + (min << 4);
						cell_begin[kk] = begin_;
						if (my_cell_nump > 0){
							int lay = 0;
							while ((celloffM[begin_ + (lay << 4) + ((maxz + 1) << 2)] - celloffM[begin_ + (lay << 4)]) == 0){
								lay++;
								if (lay >= leng){
									my_cell_nump = 0;
								}
							}
						}
					}
					else{
						cell_begin[kk] = -1;
					}
				}
				else{
					cell_begin[kk] = -1;
				}
				cell_nump_[kk] = my_cell_nump;
			}
        }
		if (bj == 31){
			ushort3 neighbor_pos = cell_pos + make_ushort3(-1, 0, 0);
			int nid_left, nid_mid, nid_right;
			nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
			++neighbor_pos.x;
			nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
			++neighbor_pos.x;
			nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
			int leftl = (kInvalidCellIdx == nid_left ? 0 : 4 - min);
			int rightl = (kInvalidCellIdx == nid_right ? 0 : 1+max);
			length[bi] = 4 + leftl + rightl;
			iminz[bi] = minz;
			imaxz[bi] = maxz;
		}
		depth[idx] = 0;
		int noCombie = (1 - isSame);
		current_cell_index_[idx] = 9 + bi * 9 * noCombie;
        offset_in_cell_[idx] = 0;
		__syncthreads();
		for (int i = bi * 9 * noCombie; i < bi * 9 * noCombie + 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

	__device__ int read32Data(int *celloffM, const int& isSame, const ParticleBufferList& buff_list) {
		unsigned int idx = threadIdx.x;
		int bi = (idx >> 5);
		int bj = idx % 32 + (isSame)*(bi << 5);
		int noCombine = (1 - isSame);
		int readDataSize = kNumSharedData*(1 + isSame);
		int curr_cell_index = current_cell_index_[idx];
		if (9 + bi * 9 * noCombine <= curr_cell_index) return 0;
		int cell_begin_ = cell_begin[curr_cell_index];
		if (cell_begin_ == -1){
			int offset_in_cell = offset_in_cell_[idx];
			int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
			int num_read = remain_nump > readDataSize ? readDataSize : remain_nump;
			if (num_read > bj) {
				int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
				position_[idx] = __ldg(&buff_list.position_d[read_idx]);
			}
			if (remain_nump > readDataSize) offset_in_cell_[idx] += readDataSize;
			else {
				int next_cell_idx = curr_cell_index + 1;
				while (next_cell_idx < 9 + bi * 9 * noCombine) {
					if (0 != cell_nump_[next_cell_idx]) break;
					++next_cell_idx;
				}
				current_cell_index_[idx] = next_cell_idx;
				offset_in_cell_[idx] = 0;
			}
			return num_read;
		}
		else{
			int min = iminz[bi*(1 - isSame)];
			int max = imaxz[bi*(1 - isSame)];
			int lgth = length[bi*(1 - isSame)];
			if (((min > 0) && ((curr_cell_index % 9) < 3))){
				int lay = depth[idx];
				while ((celloffM[cell_begin_ + ((lay + 1) << 4)] - celloffM[cell_begin_ + (min << 2) + (lay << 4)]) == 0){
					lay++;
				}
				depth[idx] = lay;
				int celloff = celloffM[cell_begin_ + (min << 2) + (lay << 4)];
				int offset_in_cell = offset_in_cell_[idx];
				int remain_nump = celloffM[cell_begin_ + ((lay + 1) << 4)] - celloff - offset_in_cell;
				int num_read = remain_nump > readDataSize ? readDataSize : remain_nump;
				if (num_read > bj) {
					int read_idx = celloff + offset_in_cell + bj;
					position_[idx] = __ldg(&buff_list.position_d[read_idx]);
				}
				if (remain_nump > readDataSize) offset_in_cell_[idx] += readDataSize;
				else {
					depth[idx]++;
					if (depth[idx] < lgth){
						while ((celloffM[cell_begin_ + ((depth[idx] + 1) << 4)] - celloffM[cell_begin_ + (min << 2) + (depth[idx] << 4)]) == 0){
							depth[idx]++;
							if (depth[idx] >= lgth) break;
						}
					}
					if (depth[idx] >= lgth){
						int next_cell_idx = curr_cell_index + 1;
						while (next_cell_idx < 9 + bi * 9 * noCombine) {
							if (0 != cell_nump_[next_cell_idx]) break;
							++next_cell_idx;
						}
						current_cell_index_[idx] = next_cell_idx;
						depth[idx] = 0;
					}
					offset_in_cell_[idx] = 0;
				}
				return num_read;
			}
			else if (((max < 3) && ((curr_cell_index % 9) > 5))){
				int lay = depth[idx];
				while ((celloffM[cell_begin_ + (lay << 4) + ((max + 1) << 2)] - celloffM[cell_begin_ + (lay << 4)]) == 0){
					lay++;
				}
				depth[idx] = lay;


				int celloff = celloffM[cell_begin_ + (lay << 4)];

				int offset_in_cell = offset_in_cell_[idx];
				int remain_nump = celloffM[cell_begin_ + (lay << 4) + ((max + 1) << 2)] - celloff - offset_in_cell;

				int num_read = remain_nump > readDataSize ? readDataSize : remain_nump;
				if (num_read > bj) {
					int read_idx = celloff + offset_in_cell + bj;
					position_[idx] = __ldg(&buff_list.position_d[read_idx]);
				}
				if (remain_nump > readDataSize) offset_in_cell_[idx] += readDataSize;
				else {
					depth[idx]++;
					if (depth[idx] < lgth){
						while ((celloffM[cell_begin_ + (depth[idx] << 4) + ((max + 1) << 2)] - celloffM[cell_begin_ + (depth[idx] << 4)]) == 0){
							depth[idx]++;
							if (depth[idx] >= lgth) break;
						}
					}
					if (depth[idx] >= lgth){
						int next_cell_idx = curr_cell_index + 1;
						while (next_cell_idx < 9 + bi * 9 * noCombine) {
							if (0 != cell_nump_[next_cell_idx]) break;
							++next_cell_idx;
						}
						current_cell_index_[idx] = next_cell_idx;
						depth[idx] = 0;
					}
					offset_in_cell_[idx] = 0;
				}
				return num_read;
			}
			return 0;
		}
	}
    __device__  float4 & getPos(uint idx) {
		return position_[idx];
    }
private:
    float4 position_[kNumSharedData * rate];
    int cell_offset_[9 * rate];
    int cell_nump_[9 * rate];
	int cell_begin[9 * rate];
	uint offset_in_cell_[kNumSharedData * rate];
    char current_cell_index_[kNumSharedData * rate];
	char depth[kNumSharedData * rate];
	char length[rate];
	char iminz[rate];
	char imaxz[rate];
};
struct SmsSharedIteratorState
{
    int iterator_cell;
    int iterator_offset;
    int iterator_segment;
    int neighbor_begin;
    int neighbor_count;
};

__device__ __forceinline__ void computeWarpPositionBounds(
    const float4& pos, float3& bmin, float3& bmax)
{
    float min_x = pos.x, max_x = pos.x;
    float min_y = pos.y, max_y = pos.y;
    float min_z = pos.z, max_z = pos.z;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        min_x = fminf(min_x, __shfl_down_sync(kFullWarpMask, min_x, offset));
        max_x = fmaxf(max_x, __shfl_down_sync(kFullWarpMask, max_x, offset));
        min_y = fminf(min_y, __shfl_down_sync(kFullWarpMask, min_y, offset));
        max_y = fmaxf(max_y, __shfl_down_sync(kFullWarpMask, max_y, offset));
        min_z = fminf(min_z, __shfl_down_sync(kFullWarpMask, min_z, offset));
        max_z = fmaxf(max_z, __shfl_down_sync(kFullWarpMask, max_z, offset));
    }
    bmin.x = __shfl_sync(kFullWarpMask, min_x, 0);
    bmax.x = __shfl_sync(kFullWarpMask, max_x, 0);
    bmin.y = __shfl_sync(kFullWarpMask, min_y, 0);
    bmax.y = __shfl_sync(kFullWarpMask, max_y, 0);
    bmin.z = __shfl_sync(kFullWarpMask, min_z, 0);
    bmax.z = __shfl_sync(kFullWarpMask, max_z, 0);
}

// Pure register-resident neighbor stream for the optimized SMS path.
// Lanes 0..8 of each warp hold the 9 spherically-clipped neighbor-row
// descriptors in registers; uniform cursor state packs contiguous micro-cell
// ranges into full 32- or 64-particle batches with zero shared-memory state
// and zero runtime integer divisions.
struct SmsRegisterNeighborStream
{
    int row_begin_or_micro;
    int row_cand_count;
    unsigned int row_packed;

    int cur_seg_ptr;
    int cur_seg_end;
    int cur_micro_base;
    // Bit-packed uniform cursor state:
    //   bits  0..14 : active cur_packed (x_count[0..3], mz_min[4..5], mz_max[6..7],
    //                 my_min[8..9], y_count[10..12], mode[13..14])
    //   bits 16..19 : cur_row (0..9)
    //   bits 20..23 : cur_x   (0..12)
    //   bits 24..25 : cur_z   (0..3)
    unsigned int cur_state;

    __device__ __forceinline__ void initialize(
        const float3& bmin, const float3& bmax,
        const int *__restrict__ micro_cell_offsets,
        const ushort3& cell_pos, const ushort3& grid_size,
        float cell_size, float inv_cell_size, float kernel_2)
    {
        const int warp_lane = threadIdx.x & (kSmsTaskParticles - 1);
        row_begin_or_micro = 0;
        row_cand_count = 0;
        row_packed = 0u;
        cur_seg_ptr = 0;
        cur_seg_end = 0;
        cur_micro_base = 0;
        cur_state = 0u;

        if (warp_lane < 9)
        {
            const int z_offset =
                (warp_lane >= 6) ? 1 : ((warp_lane >= 3) ? 0 : -1);
            const int y_offset = warp_lane - (z_offset + 1) * 3 - 1;
            const int ny = static_cast<int>(cell_pos.y) + y_offset;
            const int nz = static_cast<int>(cell_pos.z) + z_offset;

            if (ny >= 0 && ny < static_cast<int>(grid_size.y) &&
                nz >= 0 && nz < static_cast<int>(grid_size.z))
            {
                const float oy = static_cast<float>(ny) * cell_size;
                const float oz = static_cast<float>(nz) * cell_size;
                const float dy_row = fmaxf(
                    0.0f, fmaxf(oy - bmax.y, bmin.y - (oy + cell_size)));
                const float dz_row = fmaxf(
                    0.0f, fmaxf(oz - bmax.z, bmin.z - (oz + cell_size)));
                const float eps_r2 = kernel_2 * 1.0001f + 1e-12f;
                const float rem_yz =
                    eps_r2 - (dy_row * dy_row + dz_row * dz_row);

                if (rem_yz > 0.0f)
                {
                    const float eps_d = cell_size * 1e-4f;
                    const float max_dx = sqrtf(rem_yz) + eps_d;
                    const float max_dz =
                        sqrtf(fmaxf(0.0f, eps_r2 - dy_row * dy_row)) + eps_d;
                    const float max_dy =
                        sqrtf(fmaxf(0.0f, eps_r2 - dz_row * dz_row)) + eps_d;
                    const float inv_ms = 4.0f * inv_cell_size;
                    const float ox = static_cast<float>(cell_pos.x) * cell_size;
                    const float x0 = ox - cell_size;

                    const int gx_dom_min = (cell_pos.x > 0) ? 0 : 4;
                    const int gx_dom_max =
                        (cell_pos.x + 1 < grid_size.x) ? 11 : 7;
                    const int gx_min = max(gx_dom_min,
                        static_cast<int>(floorf((bmin.x - max_dx - x0) * inv_ms)));
                    const int gx_max = min(gx_dom_max,
                        static_cast<int>(floorf((bmax.x + max_dx - x0) * inv_ms)));
                    const int mz_min = max(0,
                        static_cast<int>(floorf((bmin.z - max_dz - oz) * inv_ms)));
                    const int mz_max = min(3,
                        static_cast<int>(floorf((bmax.z + max_dz - oz) * inv_ms)));
                    const int my_min = max(0,
                        static_cast<int>(floorf((bmin.y - max_dy - oy) * inv_ms)));
                    const int my_max = min(3,
                        static_cast<int>(floorf((bmax.y + max_dy - oy) * inv_ms)));

                    if (gx_min <= gx_max && mz_min <= mz_max &&
                        my_min <= my_max)
                    {
                        const int middle_cell_id =
                            static_cast<int>(cell_pos.x)
                            + static_cast<int>(grid_size.x)
                            * (ny + static_cast<int>(grid_size.y) * nz);
                        const int micro_begin =
                            (middle_cell_id << 6) + ((gx_min - 4) << 4);
                        const int x_count = gx_max - gx_min + 1;
                        const int p_begin =
                            __ldg(&micro_cell_offsets[micro_begin]);
                        const int cand =
                            __ldg(&micro_cell_offsets[
                                micro_begin + (x_count << 4)]) - p_begin;

                        if (cand > 0)
                        {
                            const int z_count = mz_max - mz_min + 1;
                            int eff_my_min = my_min;
                            int eff_y_count = my_max - my_min + 1;
                            if (eff_y_count == 3 || cand < x_count * 12)
                            {
                                eff_my_min = 0;
                                eff_y_count = 4;
                            }
                            unsigned int mode = 0u;
                            if (eff_y_count < 4)
                                mode = 2u;
                            else if (z_count < 4 && cand > 16)
                                mode = 1u;

                            row_cand_count = cand;
                            row_begin_or_micro =
                                (mode == 0u) ? p_begin : micro_begin;
                            row_packed = static_cast<unsigned int>(x_count)
                                | (static_cast<unsigned int>(mz_min) << 4)
                                | (static_cast<unsigned int>(mz_max) << 6)
                                | (static_cast<unsigned int>(eff_my_min) << 8)
                                | (static_cast<unsigned int>(eff_y_count) << 10)
                                | (mode << 13);
                        }
                    }
                }
            }
        }
    }

    __device__ __forceinline__ bool advanceSegment(
        const int *__restrict__ micro_cell_offsets)
    {
        while (true)
        {
            const unsigned int x_count = cur_state & 0xfu;
            unsigned int cur_x = (cur_state >> 20) & 0xfu;
            if (cur_x < x_count)
            {
                const unsigned int mode = (cur_state >> 13) & 0x3u;
                const unsigned int mz_min = (cur_state >> 4) & 0x3u;
                const unsigned int mz_max = (cur_state >> 6) & 0x3u;
                unsigned int cur_z = (cur_state >> 24) & 0x3u;
                int seg_begin_m;
                int seg_end_m;
                if (mode == 1u)
                {
                    seg_begin_m = cur_micro_base
                        + static_cast<int>((cur_x << 4) + (mz_min << 2));
                    seg_end_m = seg_begin_m
                        + static_cast<int>((mz_max - mz_min + 1u) << 2);
                    ++cur_x;
                }
                else
                {
                    const unsigned int my_min = (cur_state >> 8) & 0x3u;
                    const unsigned int y_count = (cur_state >> 10) & 0x7u;
                    seg_begin_m = cur_micro_base
                        + static_cast<int>((cur_x << 4) + (cur_z << 2) + my_min);
                    seg_end_m = seg_begin_m + static_cast<int>(y_count);
                    if (cur_z < mz_max)
                    {
                        ++cur_z;
                    }
                    else
                    {
                        cur_z = mz_min;
                        ++cur_x;
                    }
                }
                cur_state = (cur_state & 0x000fffffu)
                    | (cur_x << 20) | (cur_z << 24);

                const int p_begin = __ldg(&micro_cell_offsets[seg_begin_m]);
                const int p_end = __ldg(&micro_cell_offsets[seg_end_m]);
                if (p_end > p_begin)
                {
                    cur_seg_ptr = p_begin;
                    cur_seg_end = p_end;
                    return true;
                }
                continue;
            }

            unsigned int cur_row = (cur_state >> 16) & 0xfu;
            if (cur_row >= 9u)
                return false;

            const int cand =
                __shfl_sync(kFullWarpMask, row_cand_count, cur_row);
            const int base =
                __shfl_sync(kFullWarpMask, row_begin_or_micro, cur_row);
            const unsigned int packed =
                __shfl_sync(kFullWarpMask, row_packed, cur_row);
            ++cur_row;

            if (cand <= 0)
            {
                cur_state = (cur_row << 16);
                continue;
            }

            const unsigned int mode = (packed >> 13) & 0x3u;
            if (mode == 0u)
            {
                cur_state = (cur_row << 16);
                cur_seg_ptr = base;
                cur_seg_end = base + cand;
                return true;
            }

            cur_micro_base = base;
            const unsigned int mz_min = (packed >> 4) & 0x3u;
            cur_state = packed | (cur_row << 16) | (mz_min << 24);
        }
    }

    template <int kBatchSize>
    __device__ __forceinline__ int nextBatch(
        const int *__restrict__ micro_cell_offsets,
        int consumer_lane, int fallback_idx, int& out_neighbor_idx)
    {
        int filled = 0;
        int my_idx = fallback_idx;
        while (filled < kBatchSize)
        {
            const int avail = cur_seg_end - cur_seg_ptr;
            if (avail > 0)
            {
                const int need = kBatchSize - filled;
                const int take = (avail < need) ? avail : need;
                const int local_lane = consumer_lane - filled;
                if (local_lane >= 0 && local_lane < take)
                {
                    my_idx = cur_seg_ptr + local_lane;
                }
                cur_seg_ptr += take;
                filled += take;
                continue;
            }
            if (!advanceSegment(micro_cell_offsets))
                break;
        }
        out_neighbor_idx = my_idx;
        return filled;
    }
};

#if GSPH_USE_REGISTER_SMS
__device__ __forceinline__ float4 loadSharedFloat4(const float4 *ptr)
{
    float4 out;
    const unsigned int addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
                 : "r"(addr));
    return out;
}

struct SmsSharedRowDesc
{
    int begin_or_micro;
    int packed_or_neg_cand; // 0: empty; < 0: mode 0 (-cand); > 0: mode 1/2 packed
};

// Warp- or CTA-cooperative neighbor stream backed by a 72-byte shared-memory
// row table. Offloading the 9 row descriptors from per-lane registers to shared
// memory frees 3 persistent registers per thread across the inner density/force
// loops and replaces 27 warp shuffles with 9 uniform LDS.64 broadcasts.
struct SmsWarpSharedNeighborStream
{
    int cur_seg_ptr;
    int cur_seg_end;
    int cur_micro_base;
    unsigned int cur_state;

    __device__ __forceinline__ void resetCursor()
    {
        cur_seg_ptr = 0;
        cur_seg_end = 0;
        cur_micro_base = 0;
        cur_state = 0u;
    }

    __device__ __forceinline__ void initialize(
        const float3& bmin, const float3& bmax,
        SmsSharedRowDesc *warp_rows,
        const int *__restrict__ micro_cell_offsets,
        const ushort3& cell_pos, const ushort3& grid_size,
        float cell_size, float inv_cell_size, float kernel_2)
    {
        cur_seg_ptr = 0;
        cur_seg_end = 0;
        cur_micro_base = 0;
        cur_state = 0u;

        const int warp_lane = threadIdx.x & (kSmsTaskParticles - 1);
        if (warp_lane < 9)
        {
            int out_begin_or_micro = 0;
            int out_packed_or_neg_cand = 0;

            const int z_offset =
                (warp_lane >= 6) ? 1 : ((warp_lane >= 3) ? 0 : -1);
            const int y_offset = warp_lane - (z_offset + 1) * 3 - 1;
            const int ny = static_cast<int>(cell_pos.y) + y_offset;
            const int nz = static_cast<int>(cell_pos.z) + z_offset;

            if (ny >= 0 && ny < static_cast<int>(grid_size.y) &&
                nz >= 0 && nz < static_cast<int>(grid_size.z))
            {
                const float oy = static_cast<float>(ny) * cell_size;
                const float oz = static_cast<float>(nz) * cell_size;
                const float dy_row = fmaxf(
                    0.0f, fmaxf(oy - bmax.y, bmin.y - (oy + cell_size)));
                const float dz_row = fmaxf(
                    0.0f, fmaxf(oz - bmax.z, bmin.z - (oz + cell_size)));
                const float eps_r2 = kernel_2 * 1.0001f + 1e-12f;
                const float rem_yz =
                    eps_r2 - (dy_row * dy_row + dz_row * dz_row);

                if (rem_yz > 0.0f)
                {
                    const float eps_d = cell_size * 1e-4f;
                    const float max_dx = sqrtf(rem_yz) + eps_d;
                    const float max_dz =
                        sqrtf(fmaxf(0.0f, eps_r2 - dy_row * dy_row)) + eps_d;
                    const float max_dy =
                        sqrtf(fmaxf(0.0f, eps_r2 - dz_row * dz_row)) + eps_d;
                    const float inv_ms = 4.0f * inv_cell_size;
                    const float ox = static_cast<float>(cell_pos.x) * cell_size;
                    const float x0 = ox - cell_size;

                    const int gx_dom_min = (cell_pos.x > 0) ? 0 : 4;
                    const int gx_dom_max =
                        (cell_pos.x + 1 < grid_size.x) ? 11 : 7;
                    const int gx_min = max(gx_dom_min,
                        static_cast<int>(floorf((bmin.x - max_dx - x0) * inv_ms)));
                    const int gx_max = min(gx_dom_max,
                        static_cast<int>(floorf((bmax.x + max_dx - x0) * inv_ms)));
                    const int mz_min = max(0,
                        static_cast<int>(floorf((bmin.z - max_dz - oz) * inv_ms)));
                    const int mz_max = min(3,
                        static_cast<int>(floorf((bmax.z + max_dz - oz) * inv_ms)));
                    const int my_min = max(0,
                        static_cast<int>(floorf((bmin.y - max_dy - oy) * inv_ms)));
                    const int my_max = min(3,
                        static_cast<int>(floorf((bmax.y + max_dy - oy) * inv_ms)));

                    if (gx_min <= gx_max && mz_min <= mz_max &&
                        my_min <= my_max)
                    {
                        const int middle_cell_id =
                            static_cast<int>(cell_pos.x)
                            + static_cast<int>(grid_size.x)
                            * (ny + static_cast<int>(grid_size.y) * nz);
                        const int micro_begin =
                            (middle_cell_id << 6) + ((gx_min - 4) << 4);
                        const int x_count = gx_max - gx_min + 1;
                        const int p_begin =
                            __ldg(&micro_cell_offsets[micro_begin]);
                        const int cand =
                            __ldg(&micro_cell_offsets[
                                micro_begin + (x_count << 4)]) - p_begin;

                        if (cand > 0)
                        {
                            const int z_count = mz_max - mz_min + 1;
                            int eff_my_min = my_min;
                            int eff_y_count = my_max - my_min + 1;
                            if (eff_y_count == 3 || cand < x_count * 12)
                            {
                                eff_my_min = 0;
                                eff_y_count = 4;
                            }
                            unsigned int mode = 0u;
                            if (eff_y_count < 4)
                                mode = 2u;
                            else if (z_count < 4 && cand > 16)
                                mode = 1u;

                            if (mode == 0u)
                            {
                                out_begin_or_micro = p_begin;
                                out_packed_or_neg_cand = -cand;
                            }
                            else
                            {
                                const unsigned int packed =
                                    static_cast<unsigned int>(x_count)
                                    | (static_cast<unsigned int>(mz_min) << 4)
                                    | (static_cast<unsigned int>(mz_max) << 6)
                                    | (static_cast<unsigned int>(eff_my_min) << 8)
                                    | (static_cast<unsigned int>(eff_y_count) << 10)
                                    | (mode << 13);
                                out_begin_or_micro = micro_begin;
                                out_packed_or_neg_cand =
                                    static_cast<int>(packed);
                            }
                        }
                    }
                }
            }

            warp_rows[warp_lane].begin_or_micro = out_begin_or_micro;
            warp_rows[warp_lane].packed_or_neg_cand = out_packed_or_neg_cand;
        }
        __syncwarp(kFullWarpMask);
    }

    __device__ __forceinline__ bool advanceSegment(
        const SmsSharedRowDesc *warp_rows,
        const int *__restrict__ micro_cell_offsets)
    {
        while (true)
        {
            const unsigned int x_count = cur_state & 0xfu;
            unsigned int cur_x = (cur_state >> 20) & 0xfu;
            if (cur_x < x_count)
            {
                const unsigned int mode = (cur_state >> 13) & 0x3u;
                const unsigned int mz_min = (cur_state >> 4) & 0x3u;
                const unsigned int mz_max = (cur_state >> 6) & 0x3u;
                unsigned int cur_z = (cur_state >> 24) & 0x3u;
                int seg_begin_m;
                int seg_end_m;
                if (mode == 1u)
                {
                    seg_begin_m = cur_micro_base
                        + static_cast<int>((cur_x << 4) + (mz_min << 2));
                    seg_end_m = seg_begin_m
                        + static_cast<int>((mz_max - mz_min + 1u) << 2);
                    ++cur_x;
                }
                else
                {
                    const unsigned int my_min = (cur_state >> 8) & 0x3u;
                    const unsigned int y_count = (cur_state >> 10) & 0x7u;
                    seg_begin_m = cur_micro_base
                        + static_cast<int>((cur_x << 4) + (cur_z << 2) + my_min);
                    seg_end_m = seg_begin_m + static_cast<int>(y_count);
                    if (cur_z < mz_max)
                    {
                        ++cur_z;
                    }
                    else
                    {
                        cur_z = mz_min;
                        ++cur_x;
                    }
                }
                cur_state = (cur_state & 0x000fffffu)
                    | (cur_x << 20) | (cur_z << 24);

                const int p_begin = __ldg(&micro_cell_offsets[seg_begin_m]);
                const int p_end = __ldg(&micro_cell_offsets[seg_end_m]);
                if (p_end > p_begin)
                {
                    cur_seg_ptr = p_begin;
                    cur_seg_end = p_end;
                    return true;
                }
                continue;
            }

            unsigned int cur_row = (cur_state >> 16) & 0xfu;
            if (cur_row >= 9u)
                return false;

            const SmsSharedRowDesc row = warp_rows[cur_row];
            ++cur_row;

            if (row.packed_or_neg_cand == 0)
            {
                cur_state = (cur_row << 16);
                continue;
            }

            if (row.packed_or_neg_cand < 0)
            {
                cur_state = (cur_row << 16);
                cur_seg_ptr = row.begin_or_micro;
                cur_seg_end = row.begin_or_micro - row.packed_or_neg_cand;
                return true;
            }

            const unsigned int packed =
                static_cast<unsigned int>(row.packed_or_neg_cand);
            cur_micro_base = row.begin_or_micro;
            const unsigned int mz_min = (packed >> 4) & 0x3u;
            cur_state = packed | (cur_row << 16) | (mz_min << 24);
        }
    }

    template <int kBatchSize>
    __device__ __forceinline__ int nextBatch(
        const SmsSharedRowDesc *warp_rows,
        const int *__restrict__ micro_cell_offsets,
        int consumer_lane, int fallback_idx, int& out_neighbor_idx)
    {
        int filled = 0;
        int my_idx = fallback_idx;
        while (filled < kBatchSize)
        {
            const int avail = cur_seg_end - cur_seg_ptr;
            if (avail > 0)
            {
                const int need = kBatchSize - filled;
                const int take = (avail < need) ? avail : need;
                const int local_lane = consumer_lane - filled;
                if (local_lane >= 0 && local_lane < take)
                {
                    my_idx = cur_seg_ptr + local_lane;
                }
                cur_seg_ptr += take;
                filled += take;
                continue;
            }
            if (!advanceSegment(warp_rows, micro_cell_offsets))
                break;
        }
        out_neighbor_idx = my_idx;
        return filled;
    }
};
#endif

class SmsNeighborIterator
{
public:
    static constexpr int kNeighborRowCount = 9;

    __device__ __forceinline__ void initialize(
        int min_x, int max_x, int min_y, int max_y, int min_z, int max_z,
        const int *micro_cell_offsets, const ushort3 &cell_pos,
        const ushort3 &grid_size, int& iterator_cell, int& iterator_offset,
        int& iterator_segment)
    {
        const int task_lane = threadIdx.x & (kSmsTaskParticles - 1);
        const int task_in_block = threadIdx.x >> 5;
        const int metadata_base = task_in_block * kNeighborRowCount;

        for (int neighbor_slot = task_lane;
             neighbor_slot < kNeighborRowCount;
             neighbor_slot += kSmsTaskParticles)
        {
            const int metadata_index = metadata_base + neighbor_slot;
            initializeMetadataSlot(
                neighbor_slot, metadata_index,
                min_x, max_x, min_y, max_y, min_z, max_z,
                micro_cell_offsets, cell_pos, grid_size);
        }

        iterator_cell = metadata_base;
        iterator_offset = 0;
        iterator_segment = 0;
        __syncwarp(kFullWarpMask);
    }

    __device__ __forceinline__ void initializeShared(
        int min_x, int max_x, int min_y, int max_y, int min_z, int max_z,
        const int *micro_cell_offsets, const ushort3 &cell_pos,
        const ushort3 &grid_size, SmsSharedIteratorState& state)
    {
        const int block_lane = threadIdx.x;
        if (block_lane < kNeighborRowCount)
        {
            initializeMetadataSlot(
                block_lane, block_lane,
                min_x, max_x, min_y, max_y, min_z, max_z,
                micro_cell_offsets, cell_pos, grid_size);
        }
        if (block_lane == 0)
        {
            state.iterator_cell = 0;
            state.iterator_offset = 0;
            state.iterator_segment = 0;
            state.neighbor_begin = 0;
            state.neighbor_count = 0;
        }
        __syncthreads();
    }

    __device__ __forceinline__ int nextBatch(
        const int *micro_cell_offsets, int& neighbor_begin,
        int& iterator_cell, int& iterator_offset, int& iterator_segment)
    {
        const int metadata_end =
            ((threadIdx.x >> 5) + 1) * kNeighborRowCount;
        return advanceBatch<kSmsTaskParticles>(
            micro_cell_offsets, neighbor_begin,
            iterator_cell, iterator_offset, iterator_segment,
            metadata_end);
    }

    __device__ __forceinline__ int nextSharedBatch(
        const int *micro_cell_offsets, int& neighbor_begin,
        SmsSharedIteratorState& state)
    {
        if (threadIdx.x == 0)
        {
            state.neighbor_count = advanceBatch<kSmsBlockThreads>(
                micro_cell_offsets, state.neighbor_begin,
                state.iterator_cell, state.iterator_offset,
                state.iterator_segment, kNeighborRowCount);
        }
        __syncthreads();
        neighbor_begin = state.neighbor_begin;
        return state.neighbor_count;
    }

private:
    __device__ __forceinline__ void initializeMetadataSlot(
        int neighbor_slot, int metadata_index,
        int min_x, int max_x, int min_y, int max_y, int min_z, int max_z,
        const int *micro_cell_offsets, const ushort3 &cell_pos,
        const ushort3 &grid_size)
    {
        const int y_offset = neighbor_slot % 3 - 1;
        const int z_offset = neighbor_slot / 3 - 1;
        ushort3 neighbor_cell =
            cell_pos + make_ushort3(-1, y_offset, z_offset);
        int left_cell_id = CellPos2CellIdx(neighbor_cell, grid_size);
        ++neighbor_cell.x;
        const int middle_cell_id = CellPos2CellIdx(neighbor_cell, grid_size);
        ++neighbor_cell.x;
        const int right_cell_id = CellPos2CellIdx(neighbor_cell, grid_size);

        if (middle_cell_id == kInvalidCellIdx)
        {
            micro_cell_begin_[metadata_index] = 0;
            candidate_particle_count_[metadata_index] = 0;
            x_count_[metadata_index] = 0;
            z_begin_[metadata_index] = 0;
            z_count_[metadata_index] = 0;
            y_begin_[metadata_index] = 0;
            y_count_[metadata_index] = 0;
            requires_segmentation_[metadata_index] = 0;
            return;
        }

        const int left_count =
            left_cell_id == kInvalidCellIdx ? 0 : 4 - min_x;
        const int right_count =
            right_cell_id == kInvalidCellIdx ? 0 : max_x + 1;
        const int neighbor_x_count = left_count + 4 + right_count;
        const int micro_cell_begin = left_cell_id == kInvalidCellIdx
            ? (middle_cell_id << 6)
            : (left_cell_id << 6) + (min_x << 4);

        const int y_begin = y_offset < 0 ? min_y : 0;
        const int y_end = y_offset > 0 ? max_y : 3;
        const int z_begin = z_offset < 0 ? min_z : 0;
        const int z_end = z_offset > 0 ? max_z : 3;

        micro_cell_begin_[metadata_index] = micro_cell_begin;
        candidate_particle_count_[metadata_index] =
            __ldg(&micro_cell_offsets[
                micro_cell_begin + (neighbor_x_count << 4)]) -
            __ldg(&micro_cell_offsets[micro_cell_begin]);
        x_count_[metadata_index] =
            static_cast<unsigned char>(neighbor_x_count);
        z_begin_[metadata_index] = static_cast<unsigned char>(z_begin);
        z_count_[metadata_index] =
            static_cast<unsigned char>(z_end - z_begin + 1);
        y_begin_[metadata_index] = static_cast<unsigned char>(y_begin);
        y_count_[metadata_index] =
            static_cast<unsigned char>(y_end - y_begin + 1);
        requires_segmentation_[metadata_index] =
            static_cast<unsigned char>(
                y_begin != 0 || y_end != 3 ||
                z_begin != 0 || z_end != 3);
    }

    template <int kBatchSize>
    __device__ __forceinline__ int advanceBatch(
        const int *micro_cell_offsets, int& neighbor_begin,
        int& iterator_cell, int& iterator_offset, int& iterator_segment,
        int metadata_end)
    {

        while (iterator_cell < metadata_end)
        {
            const int candidate_count =
                candidate_particle_count_[iterator_cell];
            if (candidate_count <= 0)
            {
                ++iterator_cell;
                iterator_offset = 0;
                iterator_segment = 0;
                continue;
            }

            const int micro_cell_begin = micro_cell_begin_[iterator_cell];
            if (requires_segmentation_[iterator_cell] == 0)
            {
                const int remaining = candidate_count - iterator_offset;
                const int neighbor_count = remaining > kBatchSize
                    ? kBatchSize : remaining;
                neighbor_begin = __ldg(&micro_cell_offsets[micro_cell_begin])
                    + iterator_offset;
                if (remaining > kBatchSize)
                {
                    iterator_offset += kBatchSize;
                }
                else
                {
                    ++iterator_cell;
                    iterator_offset = 0;
                    iterator_segment = 0;
                }
                return neighbor_count;
            }

            const int x_count = x_count_[iterator_cell];
            const int z_begin = z_begin_[iterator_cell];
            const int z_count = z_count_[iterator_cell];
            const int y_begin = y_begin_[iterator_cell];
            const int y_count = y_count_[iterator_cell];
            const bool full_y = y_count == 4;
            const int segment_count = x_count * (full_y ? 1 : z_count);

            while (iterator_segment < segment_count)
            {
                int segment_begin;
                int segment_end;
                if (full_y)
                {
                    segment_begin = micro_cell_begin
                        + (iterator_segment << 4) + (z_begin << 2);
                    segment_end = segment_begin + (z_count << 2);
                }
                else
                {
                    const int x_layer = iterator_segment / z_count;
                    const int z_layer = z_begin + iterator_segment
                        - x_layer * z_count;
                    segment_begin = micro_cell_begin + (x_layer << 4)
                        + (z_layer << 2) + y_begin;
                    segment_end = segment_begin + y_count;
                }

                const int particle_begin =
                    __ldg(&micro_cell_offsets[segment_begin]);
                const int segment_particles =
                    __ldg(&micro_cell_offsets[segment_end]) - particle_begin;
                const int remaining = segment_particles - iterator_offset;
                if (remaining <= 0)
                {
                    ++iterator_segment;
                    iterator_offset = 0;
                    continue;
                }

                const int neighbor_count = remaining > kBatchSize
                    ? kBatchSize : remaining;
                neighbor_begin = particle_begin + iterator_offset;
                if (remaining > kBatchSize)
                {
                    iterator_offset += kBatchSize;
                }
                else
                {
                    ++iterator_segment;
                    iterator_offset = 0;
                }
                return neighbor_count;
            }
            ++iterator_cell;
            iterator_offset = 0;
            iterator_segment = 0;
        }

        return 0;
    }

    int micro_cell_begin_[kNeighborRowCount * kSmsTasksPerBlock];
    int candidate_particle_count_[kNeighborRowCount * kSmsTasksPerBlock];
    unsigned char x_count_[kNeighborRowCount * kSmsTasksPerBlock];
    unsigned char z_begin_[kNeighborRowCount * kSmsTasksPerBlock];
    unsigned char z_count_[kNeighborRowCount * kSmsTasksPerBlock];
    unsigned char y_begin_[kNeighborRowCount * kSmsTasksPerBlock];
    unsigned char y_count_[kNeighborRowCount * kSmsTasksPerBlock];
    unsigned char requires_segmentation_[
        kNeighborRowCount * kSmsTasksPerBlock];
};

class SimForSharedData
{
public:
    __device__ SimForSharedData(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < 9) {
            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, idx % 3 - 1, idx / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[idx] = 0;
                cell_nump_[idx] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[idx] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[idx] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(const ParticleBufferList& buff_list) {

        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
      //      register float3* tp = (float3*)(buff_list.position_d+read_idx);
            position_d[idx] = __ldg(&buff_list.position_d[read_idx]);
            ev_[idx] = __ldg(&buff_list.evaluated_velocity[read_idx]);
     //       pressure_[idx] = buff_list.pressure[read_idx];
       //     density_[idx] = buff_list.density[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__ float4 & getPosition(unsigned int idx) { return position_d[idx]; }

    __device__ float4 & getEV(unsigned int idx) { return ev_[idx]; }

    __device__ float & getPressure(unsigned int idx) { return pressure_[idx]; }

//    __device__ float & getDensity(unsigned int idx) { return density_[idx]; }
private:
    //  __device__ void addOneCellPos(ushort3 &cell_pos);

    float4 position_d[kNumSharedData];
    float4  ev_[kNumSharedData];
    float   pressure_[kNumSharedData];
//    float   density_[kNumSharedData];

    int cell_offset_[9];
    int cell_nump_[9];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];
};

class SimForSharedData128
{
public:
    __device__ SimForSharedData128(){}

	__device__ void initialize(const int& minz, const int& maxz, const int& min, const int& max, int *celloffM, const int& isSame, int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
		int bi = (idx>>5);
		int bj = idx % 32 + (isSame)*(bi<<5);

        if (bj < 9) {

            int kk = bi * 9 + bj;

			ushort3 neighbor_pos = cell_pos + make_ushort3(-1, bj % 3 - 1, bj / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[kk] = 0;
                cell_nump_[kk] = 0;
            }
            else {
				int nid_left, nid_mid, nid_right;
				nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
				++neighbor_pos.x;
				nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
				++neighbor_pos.x;
				nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
				cell_offset_[kk] =
					kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : celloffM[(nid_left << 6) + (min << 4)];
				int nc = 1;
				int my_cell_nump = cell_nump[nid_mid];
				if (kInvalidCellIdx != nid_left) {
					my_cell_nump += cell_offset[nid_mid] - celloffM[(nid_left << 6) + (min << 4)];
					nc++;
				}//cell_nump[nid_left];
				if (max == 3){
					if (kInvalidCellIdx != nid_right) {
						my_cell_nump += cell_nump[nid_right];
						nc++;
					}
				}
				else{
					if (kInvalidCellIdx != nid_right) {
						my_cell_nump += celloffM[(nid_right << 6) + ((max + 1) << 4)] - celloffM[(nid_right << 6)];//cell_nump[nid_right];
						nc++;
					}
				}
				int leftl = (kInvalidCellIdx == nid_left ? 0 : 4 - min);
				int rightl = (kInvalidCellIdx == nid_right ? 0 : 1 + max);
				int leng = 4 + leftl + rightl;

				if (my_cell_nump > leng * 22){
					if (((minz > 0) && ((kk % 9) < 3))){
						int begin_ = kInvalidCellIdx == nid_left ? (nid_mid << 6) : (nid_left << 6) + (min << 4);
						cell_begin[kk] = begin_;
						if (my_cell_nump>0){
							int lay = 0;
							while ((celloffM[begin_ + ((lay + 1) << 4)] - celloffM[begin_ + (minz << 2) + (lay << 4)]) == 0){
								lay++;
								if (lay >= leng){
									my_cell_nump = 0;
								}
							}
						}
					}
					else if (((maxz < 3) && ((kk % 9) > 5))){
						int begin_ = kInvalidCellIdx == nid_left ? (nid_mid << 6) : (nid_left << 6) + (min << 4);
						cell_begin[kk] = begin_;
						if (my_cell_nump > 0){
							int lay = 0;
							while ((celloffM[begin_ + (lay << 4) + ((maxz + 1) << 2)] - celloffM[begin_ + (lay << 4)]) == 0){
								lay++;
								if (lay >= leng){
									my_cell_nump = 0;
								}
							}
						}
					}
					else{
						cell_begin[kk] = -1;
					}
				}
				else{
					cell_begin[kk] = -1;
				}
				cell_nump_[kk] = my_cell_nump;
			}
        }

		if (bj == 31){
			ushort3 neighbor_pos = cell_pos + make_ushort3(-1, 0, 0);
			int nid_left, nid_mid, nid_right;
			nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
			++neighbor_pos.x;
			nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
			++neighbor_pos.x;
			nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
			int leftl = (kInvalidCellIdx == nid_left ? 0 : 4 - min);
			int rightl = (kInvalidCellIdx == nid_right ? 0 : 1 + max);
			length[bi] = 4 + leftl + rightl;
			iminz[bi] = minz;
			imaxz[bi] = maxz;
		}
		depth[idx] = 0;

		int noCombine = 1 - isSame;

		current_cell_index_[idx] = 9 + bi * 9 * noCombine;
        offset_in_cell_[idx] = 0;
		
		__syncthreads();
		for (int i = bi * 9 * noCombine; i < bi * 9 * noCombine + 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

	__device__ int read32Data(int *celloffM, const int& isSame, const ParticleBufferList& buff_list) {

		
        unsigned int idx = threadIdx.x;

		int bi = (idx >> 5);
		int bj = idx % 32 + (isSame)*(bi << 5);

        int curr_cell_index = current_cell_index_[idx];
		int noCombine = 1 - isSame;
		int readDataSize = kNumSharedData*(1 + isSame);
        // neighbors read complete
		if (9 + bi * 9 * noCombine <= curr_cell_index) return 0;
		int cell_begin_ = cell_begin[curr_cell_index];
		if (cell_begin_ == -1){
			int offset_in_cell = offset_in_cell_[idx];
			int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
			int num_read = remain_nump > readDataSize ? readDataSize : remain_nump;
			if (num_read > bj) {
				int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
				position_d[idx] = __ldg(&buff_list.position_d[read_idx]);
				ev_[idx] = __ldg(&buff_list.evaluated_velocity[read_idx]);
				//         position_d[idx] = buff_list.position_d[read_idx];
				//         ev_[idx] = buff_list.evaluated_velocity[read_idx];
			}
			if (remain_nump > readDataSize) offset_in_cell_[idx] += readDataSize;
			else {
				int next_cell_idx = curr_cell_index + 1;
				while (next_cell_idx < 9 + bi * 9 * noCombine) {
					if (0 != cell_nump_[next_cell_idx]) break;
					++next_cell_idx;
				}
				current_cell_index_[idx] = next_cell_idx;
				offset_in_cell_[idx] = 0;
			}
			return num_read;
		}
		else{
			int min = iminz[bi*(1 - isSame)];
			int max = imaxz[bi*(1 - isSame)];
			int lgth = length[bi*(1 - isSame)];
			if (((min > 0) && ((curr_cell_index % 9) < 3))){
				int lay = depth[idx];
				while ((celloffM[cell_begin_ + ((lay + 1) << 4)] - celloffM[cell_begin_ + (min << 2) + (lay << 4)]) == 0){
					lay++;
				}
				depth[idx] = lay;
				int celloff = celloffM[cell_begin_ + (min << 2) + (lay << 4)];
				int offset_in_cell = offset_in_cell_[idx];
				int remain_nump = celloffM[cell_begin_ + ((lay + 1) << 4)] - celloff - offset_in_cell;
				int num_read = remain_nump > readDataSize ? readDataSize : remain_nump;
				if (num_read > bj) {
					int read_idx = celloff + offset_in_cell + bj;
					position_d[idx] = __ldg(&buff_list.position_d[read_idx]);
					ev_[idx] = __ldg(&buff_list.evaluated_velocity[read_idx]);
					//         position_d[idx] = buff_list.position_d[read_idx];
					//         ev_[idx] = buff_list.evaluated_velocity[read_idx];
				}
				if (remain_nump > readDataSize) offset_in_cell_[idx] += readDataSize;
				else {
					depth[idx]++;
					if (depth[idx] < lgth){
						while ((celloffM[cell_begin_ + ((depth[idx] + 1) << 4)] - celloffM[cell_begin_ + (min << 2) + (depth[idx] << 4)]) == 0){
							depth[idx]++;
							if (depth[idx] >= lgth) break;
						}
					}
					if (depth[idx] >= lgth){
						int next_cell_idx = curr_cell_index + 1;
						while (next_cell_idx < 9 + bi * 9 * noCombine) {
							if (0 != cell_nump_[next_cell_idx]) break;
							++next_cell_idx;
						}
						current_cell_index_[idx] = next_cell_idx;
						depth[idx] = 0;
					}
					offset_in_cell_[idx] = 0;
				}
				return num_read;
			}
			else if (((max < 3) && ((curr_cell_index % 9) > 5))){
				int lay = depth[idx];
				while ((celloffM[cell_begin_ + (lay << 4) + ((max + 1) << 2)] - celloffM[cell_begin_ + (lay << 4)]) == 0){
					lay++;
				}
				depth[idx] = lay;


				int celloff = celloffM[cell_begin_ + (lay << 4)];

				int offset_in_cell = offset_in_cell_[idx];
				int remain_nump = celloffM[cell_begin_ + (lay << 4) + ((max + 1) << 2)] - celloff - offset_in_cell;

				int num_read = remain_nump > readDataSize ? readDataSize : remain_nump;
				if (num_read > bj) {
					int read_idx = celloff + offset_in_cell + bj;
					position_d[idx] = __ldg(&buff_list.position_d[read_idx]);
					ev_[idx] = __ldg(&buff_list.evaluated_velocity[read_idx]);
					//         position_d[idx] = buff_list.position_d[read_idx];
					//         ev_[idx] = buff_list.evaluated_velocity[read_idx];
				}
				if (remain_nump > readDataSize) offset_in_cell_[idx] += readDataSize;
				else {
					depth[idx]++;
					if (depth[idx] < lgth){
						while ((celloffM[cell_begin_ + (depth[idx] << 4) + ((max + 1) << 2)] - celloffM[cell_begin_ + (depth[idx] << 4)]) == 0){
							depth[idx]++;
							if (depth[idx] >= lgth) break;
						}
					}
					if (depth[idx] >= lgth){
						int next_cell_idx = curr_cell_index + 1;
						while (next_cell_idx < 9 + bi * 9 * noCombine) {
							if (0 != cell_nump_[next_cell_idx]) break;
							++next_cell_idx;
						}
						current_cell_index_[idx] = next_cell_idx;
						depth[idx] = 0;
					}
					offset_in_cell_[idx] = 0;
				}
				return num_read;
			}
			return 0;
		}
    }

	__device__ float4 & getPosition(unsigned int idx) { return position_d[idx]; }

	__device__ float4 & getEV(unsigned int idx) { return ev_[idx]; }

//    __device__ float & getPressure(unsigned int idx) { return pressure_[idx]; }

//    __device__ float & getDensity(unsigned int idx) { return density_[idx]; }

private:
    float4 position_d[kNumSharedData * rate];
	float4  ev_[kNumSharedData * rate];
    int cell_offset_[9 * rate];
    int cell_nump_[9 * rate];
	int cell_begin[9 * rate];
	uint offset_in_cell_[kNumSharedData * rate];
	char current_cell_index_[kNumSharedData * rate];
	char depth[kNumSharedData * rate];
	char length[rate];
	char iminz[rate];
	char imaxz[rate];
};

// Register-only metadata helper for the force SMS path.
// Neighbor positions and evaluated velocities are loaded into caller-owned
// registers; exchange is done through a small warp-level shared buffer.
class CfkSharedData128
{
public:
    __device__ CfkSharedData128(){}


    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        if (bj < kNumNeighborCells)
        {

            int kk = bi * 27 + bj;

            cell_offset_[kk] = 0;
            cell_nump_[kk] = 0;
            ushort3 neighbor_pos = cell_pos + make_ushort3(bj % 3 - 1, bj / 3 % 3 - 1, bj / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_offset_[kk] = kInvalidCellIdx;
            }
            else
            {
                cell_offset_[kk] = cell_offset[neighbor_id];
                cell_nump_[kk] = cell_nump[neighbor_id];
            }
        }

        current_cell_index_[idx] = kNumNeighborCells;
        offset_in_cell_[idx] = 0;

        for (int i = bi * 27; i < bi * 27 + kNumNeighborCells; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(ParticleBufferList &buff_list) {

        unsigned int idx = threadIdx.x;
        int bj = idx % 32;
        int bi = idx / 32;

        int curr_cell_index = current_cell_index_[idx];

        if (bi * 27 + kNumNeighborCells <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > bj) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
//            position[idx] = buff_list.position[read_idx];
            c_pressure[idx] = buff_list.correction_pressure[read_idx];
            pha_[idx] = buff_list.phase[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < kNumNeighborCells + bi * 27) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }
        return num_read;
    }
    __device__  float3 & getPos(uint idx) {
        return position[idx];
    }
    __device__  float & getCor_press(uint idx) {
        return c_pressure[idx];
    }
    __device__  condition & get_pha(uint idx) {
        return pha_[idx];
    }

private:
    //__device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position[kNumSharedData * 2];
    float c_pressure[kNumSharedData * 2];
    condition pha_[kNumSharedData * 2];

    int cell_offset_[kNumNeighborCells * 2];
    int cell_nump_[kNumNeighborCells * 2];
    int offset_in_cell_[kNumSharedData * 2];
    int current_cell_index_[kNumSharedData * 2];
};


class CfkSharedData
{
public:
    __device__ CfkSharedData(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {//knInitializeSharedMemory2(/*out*/int *sm_cell_offset, int *sm_cell_nump, int &offset_in_cell, int &curr_cell_index,
        //  /*in*/int* cell_offset, int* cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < kNumNeighborCells)
        {
            cell_offset_[idx] = 0;
            cell_nump_[idx] = 0;
            ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_offset_[idx] = kInvalidCellIdx;
            }
            else
            {
                cell_offset_[idx] = cell_offset[neighbor_id];
                cell_nump_[idx] = cell_nump[neighbor_id];
            }
        }
        //        syncthreads1D();

        current_cell_index_[idx] = kNumNeighborCells;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < kNumNeighborCells; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(ParticleBufferList &buff_list) {
        /*unsigned int idx = threadIdx.x;
        int num_read;
        __syncthreads();
        if (kNumNeighborCells <= current_cell_index_) return 0;
        int num_in_cell = cell_end_index_[current_cell_index_] - cell_start_index_[current_cell_index_];
        num_read = (num_in_cell - offset_in_cell_) > kNumSharedData ? kNumSharedData : (num_in_cell - offset_in_cell_);

        if (num_read > idx) {
        int read_idx = cell_start_index_[current_cell_index_] + offset_in_cell_ + idx;
        pred_positions[idx] = pos[read_idx];
        phase_[idx] = pha[read_idx];
        }

        __syncthreads();


        if (0 == idx) {
        if (num_in_cell > num_read + offset_in_cell_) {
        offset_in_cell_ += num_read;
        }
        else {
        int i = current_cell_index_ + 1;
        for (; i < kNumNeighborCells; ++i) {
        if (kInvalidCellIdx != cell_start_index_[i]) break;
        }
        current_cell_index_ = i;
        offset_in_cell_ = 0;
        }
        }
        return num_read;*/
        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (kNumNeighborCells <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
//            position[idx] = buff_list.position[read_idx];
            c_pressure[idx] = buff_list.correction_pressure[read_idx];
            pha_[idx] = buff_list.phase[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < kNumNeighborCells) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }
        return num_read;
    }

    __device__  float3 & getPos(uint idx) {
        return position[idx];
    }
    __device__  float & getCor_press(uint idx) {
        return c_pressure[idx];
    }
    __device__  condition & get_pha(uint idx) {
        return pha_[idx];
    }

private:
    //__device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position[kNumSharedData];
    float c_pressure[kNumSharedData];
    condition pha_[kNumSharedData];

    int cell_offset_[kNumNeighborCells];
    int cell_nump_[kNumNeighborCells];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];
};







class CKSharedData
{
public:
    __device__ CKSharedData(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < 9) {
            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, idx % 3 - 1, idx / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[idx] = 0;
                cell_nump_[idx] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[idx] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[idx] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int Read32Data_cf(const ParticleBufferList& buff_list) {

        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
//            position_[idx] = buff_list.position[read_idx];
            c_pressure[idx] = buff_list.correction_pressure[read_idx];
            pha_[idx] = buff_list.phase[read_idx];
            //    ev[idx] = buff_list.evaluated_velocity[read_idx];
            //pressure[idx] = buff_list.pressure[read_idx];
            //density[idx] = buff_list.density[read_idx];//1.0f / buff_list.density[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float3 & getPos(uint idx) {
        return position_[idx];
    }
    __device__  float & getCor_press(uint idx) {
        return c_pressure[idx];
    }
    __device__  condition & get_pha(uint idx) {
        return pha_[idx];
    }

private:
    //__device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position_[kNumSharedData];
    float c_pressure[kNumSharedData];
    condition pha_[kNumSharedData];
    int cell_offset_[9];
    int cell_nump_[9];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];
};









class CMDSharedData
{
public:
    __device__ CMDSharedData(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < 9) {
            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, idx % 3 - 1, idx / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[idx] = 0;
                cell_nump_[idx] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[idx] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[idx] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int Read32Data_den(float3* pre_pos, condition *pha) {

        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
            position_[idx] = pre_pos[read_idx];
            pha_[idx] = pha[read_idx];
            //    ev[idx] = buff_list.evaluated_velocity[read_idx];
            //pressure[idx] = buff_list.pressure[read_idx];
            //density[idx] = buff_list.density[read_idx];//1.0f / buff_list.density[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float3 & getPre_Pos(uint idx) {
        return position_[idx];
    }

private:
    //   __device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position_[kNumSharedData];
    int cell_offset_[9];
    int cell_nump_[9];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];
    condition pha_[kNumSharedData];
};



class CMFSharedData
{
public:
    __device__ CMFSharedData(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < 9) {
            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, idx % 3 - 1, idx / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[idx] = 0;
                cell_nump_[idx] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[idx] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[idx] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int Read32Data_other_Force(const ParticleBufferList& buff_list) {

        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
 //           register float3 *tp = (float3*)(buff_list.position_d+read_idx);
 //           position_[idx] = *tp;
//            ev[idx] = buff_list.evaluated_velocity[read_idx];
            //pressure[idx] = buff_list.pressure[read_idx];
            //density[idx] = buff_list.density[read_idx];//1.0f / buff_list.density[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float3 & getPos(uint idx) {
        return position_[idx];
    }
    __device__  float3 & getEV(uint idx) {
        return ev[idx];
    }

private:
    //  __device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position_[kNumSharedData];
    float3 ev[kNumSharedData];


    int cell_offset_[9];
    int cell_nump_[9];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];
};






class CdapSharedData
{
public:
    __device__ CdapSharedData(){}

    __device__ void initialize(int *cell_of, int *cell_nm, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < kNumNeighborCells) {
            ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id) {
                cell_start_index_[idx] = kInvalidCellIdx;
            }
            else {
                cell_start_index_[idx] = cell_of[neighbor_id];
                cell_end_index_[idx] = cell_of[neighbor_id] + cell_nm[neighbor_id];
            }
        }

        __syncthreads();

        if (0 == threadIdx.x) {
            current_cell_index_ = kNumNeighborCells;
            offset_in_cell_ = 0;

            for (int i = 0; i < kNumNeighborCells; ++i) {
                if (kInvalidCellIdx != cell_start_index_[i]) {
                    current_cell_index_ = i;
                    break;
                }
            }
        }
    }

    __device__ int read32Data(float3 *pos,condition *pha) {
        unsigned int idx = threadIdx.x;
        int num_read;

        __syncthreads();

        // neighbors read complete
        if (kNumNeighborCells <= current_cell_index_) return 0;

        // estimate nump will read
        int num_in_cell = cell_end_index_[current_cell_index_] - cell_start_index_[current_cell_index_];
        num_read = (num_in_cell - offset_in_cell_) > kNumSharedData ? kNumSharedData : (num_in_cell - offset_in_cell_);

        if (num_read > idx) {
            int read_idx = cell_start_index_[current_cell_index_] + offset_in_cell_ + idx;
            positions[idx] = pos[read_idx];
			phase_[idx] = pha[read_idx];
        }

        __syncthreads();

        // update info
        if (0 == idx) {
            // this cell has not been completed
            if (num_in_cell > num_read + offset_in_cell_) {
                offset_in_cell_ += num_read;
            }
            else { // new cell
                int i = current_cell_index_ + 1;
                for (; i < kNumNeighborCells; ++i) {
                    if (kInvalidCellIdx != cell_start_index_[i]) break;
                }
                current_cell_index_ = i;
                offset_in_cell_ = 0;
            }
        }
        return num_read;
    }

    __device__ float3 & getValue(unsigned int idx) {
        return positions[idx];
    }

	__device__ condition & getPhase(unsigned int idx) {
		return phase_[idx];
	}

private:
    __device__ void addOneCellPos(ushort3 &cell_pos);

    float3 positions[kNumSharedData];
	condition phase_[kNumSharedData];
    int cell_start_index_[kNumNeighborCells];
    int cell_end_index_[kNumNeighborCells];

    int offset_in_cell_;
    int current_cell_index_;
};

class CfSharedData
{
public:
    __device__ CfSharedData() {}

    __device__ void initialize(int *cell_of, int *cell_nb, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < kNumNeighborCells)
        {
            ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_start_index_[idx] = kInvalidCellIdx;
            }
            else
            {
                cell_start_index_[idx] = cell_of[neighbor_id];
                cell_end_index_[idx] = cell_of[neighbor_id] + cell_nb[neighbor_id];
            }
        }

        __syncthreads();

        if (0 == threadIdx.x)
        {
            current_cell_index_ = kNumNeighborCells;
            offset_in_cell_ = 0;

            for (int i = 0; i < kNumNeighborCells; ++i)
            {
                if (kInvalidCellIdx != cell_start_index_[i])
                {
                    current_cell_index_ = i;
                    break;
                }
            }
        }
    }

    __device__ unsigned int read32Data(ParticleBufferList &buff_list) {
        unsigned int idx = threadIdx.x;
        int num_read;

        __syncthreads();

        // neighbors read complete
        if (kNumNeighborCells <= current_cell_index_) return 0;

        // estimate num will read
        int num_in_cell = cell_end_index_[current_cell_index_] - cell_start_index_[current_cell_index_];
        num_read = (num_in_cell - offset_in_cell_) > kNumSharedData ? kNumSharedData : (num_in_cell - offset_in_cell_);

        if (num_read > idx)
        {
            // get index
            int read_idx = cell_start_index_[current_cell_index_] + offset_in_cell_ + idx;

            // read data
//            position_[idx] = buff_list.position[read_idx];
//            ev_[idx] = buff_list.evaluated_velocity[read_idx];
            pressure_[idx] = buff_list.pressure[read_idx];
//            density_[idx] = buff_list.density[read_idx];
			phase_[idx] = buff_list.phase[read_idx];
        }

        __syncthreads();

        // update info
        if (0 == idx)
        {
            // this cell has not been completed
            if (num_in_cell > num_read + offset_in_cell_)
            {
                offset_in_cell_ += num_read;
            }
            else // new cell
            {
                int i = current_cell_index_ + 1;
                for (; i < kNumNeighborCells; ++i)
                {
                    if (kInvalidCellIdx != cell_start_index_[i])
                    {
                        break;
                    }
                }
                current_cell_index_ = i;
                offset_in_cell_ = 0;
            }
        }

        return num_read;
    }

    __device__ float3 & getPos(unsigned int idx) { return position_[idx]; }

    __device__ float3 & getEV(unsigned int idx) { return ev_[idx]; }

    __device__ float & getPressure(unsigned int idx) { return pressure_[idx]; }

    __device__ float & getDensity(unsigned int idx) { return density_[idx]; }

	__device__ condition & getPhase(unsigned int idx) { return phase_[idx]; }  //sf add

private:
    float3  position_[kNumSharedData];
    float3  ev_[kNumSharedData];
    float   pressure_[kNumSharedData];
    float   density_[kNumSharedData];
	condition phase_[kNumSharedData]; //sf add

    int cell_start_index_[kNumNeighborCells];
    int cell_end_index_[kNumNeighborCells];

    int offset_in_cell_;
    int current_cell_index_;
};

//sf class PCISPH------------------------------------------------------------------------


class pmfCdapSharedData
{
public:
    __device__ pmfCdapSharedData(){}

    /*__device__ void initialize(int *cell_of, int *cell_nm, const ushort3 &cell_pos, const ushort3 &grid_size) {
    unsigned int idx = threadIdx.x;

    if (idx < kNumNeighborCells) {
    cell_end_index_[idx] = 0;
    ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
    int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
    if (kInvalidCellIdx == neighbor_id) {
    cell_start_index_[idx] = kInvalidCellIdx;
    }
    else {
    cell_start_index_[idx] = cell_of[neighbor_id];
    cell_end_index_[idx] = cell_of[neighbor_id] + cell_nm[neighbor_id];
    }
    }

    __syncthreads();

    if (0 == threadIdx.x) {
    current_cell_index_ = kNumNeighborCells;
    offset_in_cell_ = 0;

    for (int i = 0; i < kNumNeighborCells; ++i) {
    if (0 != cell_end_index_[i]) {
    current_cell_index_ = i;
    break;
    }
    }
    }
    }*/
    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {//knInitializeSharedMemory2(/*out*/int *sm_cell_offset, int *sm_cell_nump, int &offset_in_cell, int &curr_cell_index,
        //  /*in*/int* cell_offset, int* cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < kNumNeighborCells)
        {
            cell_offset_[idx] = 0;
            cell_nump_[idx] = 0;
            ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_offset_[idx] = kInvalidCellIdx;
            }
            else
            {
                cell_offset_[idx] = cell_offset[neighbor_id];
                cell_nump_[idx] = cell_nump[neighbor_id];
            }
        }
        //        syncthreads1D();

        current_cell_index_[idx] = kNumNeighborCells;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < kNumNeighborCells; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(ParticleBufferList &buff_list) {
        /*unsigned int idx = threadIdx.x;
        int num_read;
        __syncthreads();
        if (kNumNeighborCells <= current_cell_index_) return 0;
        int num_in_cell = cell_end_index_[current_cell_index_] - cell_start_index_[current_cell_index_];
        num_read = (num_in_cell - offset_in_cell_) > kNumSharedData ? kNumSharedData : (num_in_cell - offset_in_cell_);

        if (num_read > idx) {
        int read_idx = cell_start_index_[current_cell_index_] + offset_in_cell_ + idx;
        pred_positions[idx] = pos[read_idx];
        phase_[idx] = pha[read_idx];
        }

        __syncthreads();


        if (0 == idx) {
        if (num_in_cell > num_read + offset_in_cell_) {
        offset_in_cell_ += num_read;
        }
        else {
        int i = current_cell_index_ + 1;
        for (; i < kNumNeighborCells; ++i) {
        if (kInvalidCellIdx != cell_start_index_[i]) break;
        }
        current_cell_index_ = i;
        offset_in_cell_ = 0;
        }
        }
        return num_read;*/
        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (kNumNeighborCells <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
//            positions[idx] = buff_list.position[read_idx];
//            ev[idx] = buff_list.evaluated_velocity[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < kNumNeighborCells) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }
        return num_read;
    }

    __device__ float3 & getPos(unsigned int idx) {
        return positions[idx];
    }

    __device__ float3 & getEV(unsigned int idx) {
        return ev[idx];
    }

private:
    float3 positions[kNumSharedData];
    float3 ev[kNumSharedData];

    int cell_offset_[kNumNeighborCells];
    int cell_nump_[kNumNeighborCells];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];

    //int cell_start_index_[kNumNeighborCells];
    //int cell_end_index_[kNumNeighborCells];
    //int offset_in_cell_;
    //int current_cell_index_;
};





class CKSharedData128
{
public:
    __device__ CKSharedData128(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        if (bj < 9) {
            int kk = bi * 9 + bj;

            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, bj % 3 - 1, bj / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[kk] = 0;
                cell_nump_[kk] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[kk] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[kk] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9 + bi * 9;
        offset_in_cell_[idx] = 0;

        for (int i = bi * 9; i < bi * 9 + 9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int Read32Data_cf(const ParticleBufferList& buff_list) {

        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 +bi*9<= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > bj) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
//            position_[idx] = buff_list.position[read_idx];
            c_pressure[idx] = buff_list.correction_pressure[read_idx];
            pha_[idx] = buff_list.phase[read_idx];
            
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < bi*9+9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float3 & getPos(uint idx) {
        return position_[idx];
    }
    __device__  float & getCor_press(uint idx) {
        return c_pressure[idx];
    }
    __device__  condition & get_pha(uint idx) {
        return pha_[idx];
    }

private:
    //__device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position_[kNumSharedData*2];
    float c_pressure[kNumSharedData * 2];
    condition pha_[kNumSharedData * 2];
    int cell_offset_[9 * 2];
    int cell_nump_[9 * 2];
    int offset_in_cell_[kNumSharedData * 2];
    int current_cell_index_[kNumSharedData * 2];
};






class CMDSharedData128
{
public:
    __device__ CMDSharedData128(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        if (bj < 9) {
            int kk = bi * 9 + bj;

            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, bj % 3 - 1, bj / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[kk] = 0;
                cell_nump_[kk] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[kk] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[kk] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9+bi*9;
        offset_in_cell_[idx] = 0;

        for (int i = bi*9; i < bi*9+9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int Read32Data_den(float3* pre_pos, condition *pha) {

        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9 +bi*9<= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > bj) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
            position_[idx] = pre_pos[read_idx];
            pha_[idx] = pha[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9+bi*9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float3 & getPre_Pos(uint idx) {
        return position_[idx];
    }

private:
    //   __device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position_[kNumSharedData*2];
    int cell_offset_[9 * 2];
    int cell_nump_[9 * 2];
    int offset_in_cell_[kNumSharedData * 2];
    int current_cell_index_[kNumSharedData * 2];
    condition pha_[kNumSharedData * 2];
};

class CMFSharedData128
{
public:
    __device__ CMFSharedData128(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        if (bj < 9) {

            int kk = bi * 9 + bj;

            ushort3 neighbor_pos = cell_pos + make_ushort3(-1, bj % 3 - 1, bj / 3 % 3 - 1);
            if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
                neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
                cell_offset_[kk] = 0;
                cell_nump_[kk] = 0;
            }
            else {
                int nid_left, nid_mid, nid_right;
                nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
                ++neighbor_pos.x;
                nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
                cell_offset_[kk] =
                    kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
                int my_cell_nump = cell_nump[nid_mid];
                if (kInvalidCellIdx != nid_left) my_cell_nump += cell_nump[nid_left];
                if (kInvalidCellIdx != nid_right) my_cell_nump += cell_nump[nid_right];
                cell_nump_[kk] = my_cell_nump;
            }
        }
        current_cell_index_[idx] = 9+bi*9;
        offset_in_cell_[idx] = 0;

        for (int i = bi*9; i < bi*9+9; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int Read32Data_other_Force(const ParticleBufferList& buff_list) {

        unsigned int idx = threadIdx.x;

        int bj = idx % 32;
        int bi = idx / 32;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (9+bi*9 <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > bj) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
//            register float3 *tp = (float3*)(buff_list.position_d+read_idx);
 //           position_[idx] = *tp;
//            ev[idx] = buff_list.evaluated_velocity[read_idx];
            //pressure[idx] = buff_list.pressure[read_idx];
            //density[idx] = buff_list.density[read_idx];//1.0f / buff_list.density[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < 9+bi*9) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }

        return num_read;
    }

    __device__  float3 & getPos(uint idx) {
        return position_[idx];
    }
    __device__  float3 & getEV(uint idx) {
        return ev[idx];
    }

private:
    //  __device__ void addOneCellPos(ushort3 &cell_pos);

    float3 position_[kNumSharedData*2];
    float3 ev[kNumSharedData*2];


    int cell_offset_[9*2];
    int cell_nump_[9*2];
    int offset_in_cell_[kNumSharedData*2];
    int current_cell_index_[kNumSharedData*2];
};





class pmfCdapSharedData128
{
public:
    __device__ pmfCdapSharedData128(){}
    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        if (bj < kNumNeighborCells)
        {

            int kk = bi * 27 + bj;

            cell_offset_[kk] = 0;
            cell_nump_[kk] = 0;
            ushort3 neighbor_pos = cell_pos + make_ushort3(bj % 3 - 1, bj / 3 % 3 - 1, bj / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_offset_[kk] = kInvalidCellIdx;
            }
            else
            {
                cell_offset_[kk] = cell_offset[neighbor_id];
                cell_nump_[kk] = cell_nump[neighbor_id];
            }
        }
      
        current_cell_index_[idx] = kNumNeighborCells + bi * 27;
        offset_in_cell_[idx] = 0;

        for (int i = bi * 27; i < bi * 27 + kNumNeighborCells; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(ParticleBufferList &buff_list) {
       
        unsigned int idx = threadIdx.x;
        int bj = idx % 32;
        int bi = idx / 32;

        int curr_cell_index = current_cell_index_[idx];
      
        if (bi * 27 + kNumNeighborCells <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > bj) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
//            positions[idx] = buff_list.position[read_idx];
//            ev[idx] = buff_list.evaluated_velocity[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < kNumNeighborCells + bi * 27) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }
        return num_read;
    }

    __device__ float3 & getPos(unsigned int idx) {
        return positions[idx];
    }

    __device__ float3 & getEV(unsigned int idx) {
        return ev[idx];
    }

private:
    float3 positions[kNumSharedData * 2];
    float3 ev[kNumSharedData * 2];

    int cell_offset_[kNumNeighborCells * 2];
    int cell_nump_[kNumNeighborCells * 2];
    int offset_in_cell_[kNumSharedData * 2];
    int current_cell_index_[kNumSharedData * 2];
   
};


class pciCdapSharedData128
{
public:
    __device__ pciCdapSharedData128(){}

    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;
        int bi = idx / 32;
        int bj = idx % 32;

        if (bj < kNumNeighborCells)
        {

            int kk = bi * 27 + bj;

            cell_offset_[kk] = 0;
            cell_nump_[kk] = 0;
            ushort3 neighbor_pos = cell_pos + make_ushort3(bj % 3 - 1, bj / 3 % 3 - 1, bj / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_offset_[kk] = kInvalidCellIdx;
            }
            else
            {
                cell_offset_[kk] = cell_offset[neighbor_id];
                cell_nump_[kk] = cell_nump[neighbor_id];
            }
        }

        current_cell_index_[idx] = kNumNeighborCells;
        offset_in_cell_[idx] = 0;

        for (int i = bi * 27; i < bi * 27 + kNumNeighborCells; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

    __device__ int read32Data(float3 *pos, condition *pha) {

        unsigned int idx = threadIdx.x;
        int bj = idx % 32;
        int bi = idx / 32;

        int curr_cell_index = current_cell_index_[idx];

        if (bi * 27 + kNumNeighborCells <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > bj) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + bj;
            pred_positions[idx] = pos[read_idx];
            phase_[idx] = pha[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < kNumNeighborCells + bi * 27) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }
        return num_read;
    }

    __device__ float3 & getPre_Pos(unsigned int idx) {
        return pred_positions[idx];
    }

    __device__ condition & getPha(unsigned int idx) {
        return phase_[idx];
    }

private:
    float3 pred_positions[kNumSharedData * 2];
    condition phase_[kNumSharedData * 2];

    int cell_offset_[kNumNeighborCells * 2];
    int cell_nump_[kNumNeighborCells * 2];
    int offset_in_cell_[kNumSharedData * 2];
    int current_cell_index_[kNumSharedData * 2];

    //int cell_start_index_[kNumNeighborCells];
    //int cell_end_index_[kNumNeighborCells];
    //int offset_in_cell_;
    //int current_cell_index_;
};

class pciCdapSharedData
{
public:
	__device__ pciCdapSharedData(){}

    /*__device__ void initialize(int *cell_of, int *cell_nm, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < kNumNeighborCells) {
        cell_end_index_[idx] = 0;
        ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
        int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
        if (kInvalidCellIdx == neighbor_id) {
        cell_start_index_[idx] = kInvalidCellIdx;
        }
        else {
        cell_start_index_[idx] = cell_of[neighbor_id];
        cell_end_index_[idx] = cell_of[neighbor_id] + cell_nm[neighbor_id];
        }
        }

        __syncthreads();

        if (0 == threadIdx.x) {
        current_cell_index_ = kNumNeighborCells;
        offset_in_cell_ = 0;

        for (int i = 0; i < kNumNeighborCells; ++i) {
        if (0 != cell_end_index_[i]) {
        current_cell_index_ = i;
        break;
        }
        }
        }
        }*/
    __device__ void initialize(int *cell_offset, int *cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {//knInitializeSharedMemory2(/*out*/int *sm_cell_offset, int *sm_cell_nump, int &offset_in_cell, int &curr_cell_index,
        //  /*in*/int* cell_offset, int* cell_nump, const ushort3 &cell_pos, const ushort3 &grid_size) {
        unsigned int idx = threadIdx.x;

        if (idx < kNumNeighborCells)
        {
            cell_offset_[idx] = 0;
            cell_nump_[idx] = 0;
            ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
            int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
            if (kInvalidCellIdx == neighbor_id)
            {
                cell_offset_[idx] = kInvalidCellIdx;
            }
            else
            {
                cell_offset_[idx] = cell_offset[neighbor_id];
                cell_nump_[idx] = cell_nump[neighbor_id];
            }
        }
        //        syncthreads1D();

        current_cell_index_[idx] = kNumNeighborCells;
        offset_in_cell_[idx] = 0;

        for (int i = 0; i < kNumNeighborCells; i += 1) {
            if (0 != cell_nump_[i]) {
                current_cell_index_[idx] = i;
                break;
            }
        }
    }

	__device__ int read32Data(float3 *pos, condition *pha) {
        /*unsigned int idx = threadIdx.x;
        int num_read;
        __syncthreads();
        if (kNumNeighborCells <= current_cell_index_) return 0;
        int num_in_cell = cell_end_index_[current_cell_index_] - cell_start_index_[current_cell_index_];
        num_read = (num_in_cell - offset_in_cell_) > kNumSharedData ? kNumSharedData : (num_in_cell - offset_in_cell_);

        if (num_read > idx) {
        int read_idx = cell_start_index_[current_cell_index_] + offset_in_cell_ + idx;
        pred_positions[idx] = pos[read_idx];
        phase_[idx] = pha[read_idx];
        }

        __syncthreads();


        if (0 == idx) {
        if (num_in_cell > num_read + offset_in_cell_) {
        offset_in_cell_ += num_read;
        }
        else {
        int i = current_cell_index_ + 1;
        for (; i < kNumNeighborCells; ++i) {
        if (kInvalidCellIdx != cell_start_index_[i]) break;
        }
        current_cell_index_ = i;
        offset_in_cell_ = 0;
        }
        }
        return num_read;*/
        unsigned int idx = threadIdx.x;

        int curr_cell_index = current_cell_index_[idx];
        // neighbors read complete
        if (kNumNeighborCells <= curr_cell_index) return 0;
        int offset_in_cell = offset_in_cell_[idx];

        int remain_nump = cell_nump_[curr_cell_index] - offset_in_cell;
        int num_read = remain_nump > kNumSharedData ? kNumSharedData : remain_nump;

        if (num_read > idx) {
            int read_idx = cell_offset_[curr_cell_index] + offset_in_cell + idx;
            pred_positions[idx] = pos[read_idx];
            phase_[idx] = pha[read_idx];
        }

        if (remain_nump > kNumSharedData) offset_in_cell_[idx] += kNumSharedData;
        else {
            int next_cell_idx = curr_cell_index + 1;
            while (next_cell_idx < kNumNeighborCells) {
                if (0 != cell_nump_[next_cell_idx]) break;
                ++next_cell_idx;
            }
            current_cell_index_[idx] = next_cell_idx;
            offset_in_cell_[idx] = 0;
        }
        return num_read;
	}

    __device__ float3 & getPre_Pos(unsigned int idx) {
		return pred_positions[idx];
	}

	__device__ condition & getPha(unsigned int idx) {
		return phase_[idx];
	}

private:
	float3 pred_positions[kNumSharedData];
	condition phase_[kNumSharedData];
	
    int cell_offset_[kNumNeighborCells];
    int cell_nump_[kNumNeighborCells];
    int offset_in_cell_[kNumSharedData];
    int current_cell_index_[kNumSharedData];

    //int cell_start_index_[kNumNeighborCells];
    //int cell_end_index_[kNumNeighborCells];
	//int offset_in_cell_;
	//int current_cell_index_;
};

class pciCfSharedData
{
public:
	__device__ pciCfSharedData() {}

	__device__ void initialize(int *cell_of, int *cell_nm, const ushort3 &cell_pos, const ushort3 &grid_size) {
		unsigned int idx = threadIdx.x;

		if (idx < kNumNeighborCells)
		{
			ushort3 neighbor_pos = cell_pos + make_ushort3(idx % 3 - 1, idx / 3 % 3 - 1, idx / 9 % 3 - 1);
			int neighbor_id = CellPos2CellIdx(neighbor_pos, grid_size);
			if (kInvalidCellIdx == neighbor_id)
			{
				cell_start_index_[idx] = kInvalidCellIdx;
			}
			else
			{
				cell_start_index_[idx] = cell_of[neighbor_id];
                cell_end_index_[idx] = cell_of[neighbor_id] + cell_nm[neighbor_id];
			}
		}

		__syncthreads();

		if (0 == threadIdx.x)
		{
			current_cell_index_ = kNumNeighborCells;
			offset_in_cell_ = 0;

			for (int i = 0; i < kNumNeighborCells; ++i)
			{
				if (kInvalidCellIdx != cell_start_index_[i])
				{
					current_cell_index_ = i;
					break;
				}
			}
		}
	}

	__device__ unsigned int read32Data(ParticleBufferList &buff_list) {
		unsigned int idx = threadIdx.x;
		int num_read;

		__syncthreads();

		// neighbors read complete
		if (kNumNeighborCells <= current_cell_index_) return 0;

		// estimate num will read
		int num_in_cell = cell_end_index_[current_cell_index_] - cell_start_index_[current_cell_index_];
		num_read = (num_in_cell - offset_in_cell_) > kNumSharedData ? kNumSharedData : (num_in_cell - offset_in_cell_);

		if (num_read > idx)
		{
			// get index
			int read_idx = cell_start_index_[current_cell_index_] + offset_in_cell_ + idx;

			// read data
//			position_[idx] = buff_list.position[read_idx];
			//ev_[idx] = buff_list.evaluated_velocity[read_idx];
			correction_pressure_[idx] = buff_list.correction_pressure[read_idx];
			//density_[idx] = buff_list.density[read_idx];
			phase_[idx] = buff_list.phase[read_idx];
		}

		__syncthreads();

		// update info
		if (0 == idx)
		{
			// this cell has not been completed
			if (num_in_cell > num_read + offset_in_cell_)
			{
				offset_in_cell_ += num_read;
			}
			else // new cell
			{
				int i = current_cell_index_ + 1;
				for (; i < kNumNeighborCells; ++i)
				{
					if (kInvalidCellIdx != cell_start_index_[i])
					{
						break;
					}
				}
				current_cell_index_ = i;
				offset_in_cell_ = 0;
			}
		}

		return num_read;
	}

	__device__ float3 & getPosition(unsigned int idx) { return position_[idx]; }

	//__device__ float3 & getEV(unsigned int idx) { return ev_[idx]; }

	__device__ float & getPressure(unsigned int idx) { return correction_pressure_[idx]; }

	//__device__ float & getDensity(unsigned int idx) { return density_[idx]; }

	__device__ condition & getPhase(unsigned int idx) { return phase_[idx]; }

private:
	float3  position_[kNumSharedData];
	//float3  ev_[kNumSharedData];
	float   correction_pressure_[kNumSharedData];
	//float   density_[kNumSharedData];
	condition phase_[kNumSharedData];

	int cell_start_index_[kNumNeighborCells];
	int cell_end_index_[kNumNeighborCells];

	int offset_in_cell_;
	int current_cell_index_;
};
//sf class PCISPH over-------------------------------------------------------------------

}

#endif/*_SOLVER_KERNEL_COMMON_CUH_*/
