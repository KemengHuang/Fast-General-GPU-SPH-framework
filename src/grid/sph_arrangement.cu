//
// sph_arrangement.cu
// Hybrid_Parallel_SPH
//
// created by kmhuang and ruanjm on 2018/09/01
// Copyright (c) 2019 kmhuang and ruanjm. All rights reserved.
//

#include "grid/sph_arrangement.h"
#include <device_launch_parameters.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include "cuda_prescan/scan.cuh"
#include "io/gpu_model.cuh"
#include "core/sph_utils.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <fstream>
#include <vector>

namespace sph
{


/****************************GPU_COUNT_SORT**************************/

__global__ void CountingSort_Cell_Sum(int *p_offset, int *hashId, int *cell_numbers, int iSize, float4 *position, float inv_cell_size, ushort3 grid_size)
{
    int x_id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;

    if (x_id < iSize)
    {
        int hid = ParticlePos2CellIdx(position[x_id], grid_size, inv_cell_size);
        hashId[x_id] = hid;
        p_offset[x_id] = atomicAdd(cell_numbers + hid, 1);
    }
}
__global__ void CountingSort_Cell_Sum_two(int *p_offset, int *hashId, int *cell_numbers, int iSize, int *block_reqs, int numc)
{
    int x_id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (x_id < iSize)
    {
        int selfHash = hashId[x_id];
//        selfHash = block_reqs[selfHash] > 0 ? (selfHash + numc) : selfHash;
        

        selfHash = block_reqs[selfHash] * 32 > p_offset[x_id] ? (selfHash + numc) : selfHash;
     /*   int thd = block_reqs[selfHash] * 32;
        if (thd <= p_offset[x_id]){
            selfHash = selfHash;
        }
        else{
            selfHash = (selfHash + numc);
        }*/
        hashId[x_id] = selfHash;
        p_offset[x_id] = atomicAdd(cell_numbers + selfHash, 1);
    }
}
__global__ void CountingSort_Cell_Sum_two9(int *p_offset, int *hashId, int *cell_numbers, int iSize, float4 *position, float inv_cell_size, ushort3 grid_size,int *block_reqs, int numc)
{
    int x_id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (x_id < iSize)
    {
        int selfHash = ParticlePos2CellIdx(position[x_id], grid_size, inv_cell_size);
        selfHash = block_reqs[selfHash] > 0 ? (selfHash + numc) : selfHash;
        hashId[x_id] = selfHash;
        p_offset[x_id] = atomicAdd(cell_numbers + selfHash, 1);
    }
}
__global__
void CountingSort_Offset(int *cell_offset, int cellNum, int iSize)
{
    int x_id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    x_id++;
    if (x_id <= cellNum)
    {
        int P = x_id & (iSize - 1);
        if (0 == P)
            P = iSize;
        if (P > (iSize >> 1))
        {
            x_id--;
            cell_offset[x_id] = cell_offset[x_id] + cell_offset[x_id + (iSize >> 1) - P];
        }
    }
}

__global__ void CountingSort_Cell_Sum_two_M(
    int *__restrict__ hashp, int *__restrict__ p_offset,
    const int *__restrict__ hashId, int *__restrict__ cell_numbers,
    int iSize, const int *__restrict__ block_reqs, int numc,
    const int *__restrict__ cell_offsets)
{
    const int particle_index =
        __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (particle_index >= iSize) return;

    const int coarse_cell = hashId[particle_index] >> 6;
    const int offset_in_cell =
        particle_index - cell_offsets[coarse_cell];
    const int destination_cell =
        block_reqs[coarse_cell] * kSmsTaskParticles > offset_in_cell
        ? coarse_cell + numc : coarse_cell;

    hashp[particle_index] = destination_cell;
    p_offset[particle_index] = atomicAdd(
        &cell_numbers[destination_cell], 1);
}
__global__ void clean_data(int *cell_Numx, int numc)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < numc)
    {
        cell_Numx[id] = 0;
    }
}

__global__ void clean_data_two(int *cell_Numx, int numc, int* start_i, int* end_i)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < numc)
    {
        cell_Numx[id] = 0;
        if (id < (numc >> 1)){
            start_i[id] = -1;
            end_i[id] = 0;
        }
    }
}

void CountingSort_Offest_P(int block_cell, int cell_s, int *cell_offset, int cellNum)
{
    int iSize = 1;
    while (iSize < cellNum)
    {
        iSize <<= 1;
        CountingSort_Offset << <block_cell, cell_s >> >(cell_offset, cellNum, iSize);
    }
}
__global__ void CountingSort_Result9(int *p_offset, int *hash, int *hash_new, int *cell_offset, int *index, int* index_new, int num, ParticleBufferList old_data, ParticleBufferList new_data)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < num)
    {
        int x_id = hash[id];
        int iStart = cell_offset[x_id];
        int p_id = iStart + p_offset[id];
        hash_new[p_id] = x_id;
        new_data.position_d[p_id] = old_data.position_d[id];
        new_data.velocity[p_id] = old_data.velocity[id];
        new_data.evaluated_velocity[p_id] = old_data.evaluated_velocity[id];
        //new_data.color[p_id] = old_data.color[id];
        new_data.phase[p_id] = old_data.phase[id];
    }
}
__global__ void CountingSort_Result(int *p_offset_p, int *p_offset, int *hash, int *hash_new, int *cell_offset, int num, ParticleBufferList old_data, ParticleBufferList new_data)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < num)
    {
        int x_id = hash[id];
        int iStart = cell_offset[x_id];
        int p_id = iStart + p_offset[id];
        hash_new[p_id] = x_id;

        p_offset_p[p_id] = p_offset[id];

        new_data.position_d[p_id] = old_data.position_d[id];
        new_data.velocity[p_id] = old_data.velocity[id];
        new_data.evaluated_velocity[p_id] = old_data.evaluated_velocity[id];
        if (new_data.color && old_data.color && new_data.color != old_data.color)
            new_data.color[p_id] = old_data.color[id];
    }
}
__global__ void CountingSort_Result_two(int *p_offset, int *hash, int *hash_new, int *cell_offset,int num, ParticleBufferList old_data, ParticleBufferList new_data)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < num)
    {
        int iStart = 0;
        int x_id = hash[id];
        if (0 != x_id)
            iStart = cell_offset[x_id - 1];
        int p_id = iStart + p_offset[id];

        //index_new[p_id] = index[id];
        hash_new[p_id] = x_id;
        new_data.position_d[p_id] = old_data.position_d[id];
        new_data.velocity[p_id] = old_data.velocity[id];
        new_data.evaluated_velocity[p_id] = old_data.evaluated_velocity[id];
        new_data.phase[p_id] = old_data.phase[id];
    }
}
__global__ void CountingSort_Result_two9(int *p_offset, int *hash, int *hash_new, int *cell_offset, int *index,int num)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < num)
    {
        int iStart = 0;
        int x_id = hash[id];
        if (0 != x_id)
            iStart = cell_offset[x_id - 1];
        int p_id = iStart + p_offset[id];
        index[p_id] = id;
        hash_new[p_id] = x_id;
    }
}
__global__ void copy_data(int *des_hash, int *des_index, int *src_hash, int *src_index, int numbers)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < numbers)
    {
        des_hash[id] = src_hash[id];
        des_index[id] = src_index[id];
    }
}
__global__ void Get_offset_and_num(int *cell_type, int *pcell_num_two, int *pd_cell_offset_, int *pd_cell_num_, int numc) //(int *des_hash, int *des_index, int *src_hash, int *src_index, int numbers)
{
    int id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
    if (id < numc)
    {
        if (id == 0) {
            if (cell_type[id] == 0){
                pd_cell_offset_[id] = 0;
                pd_cell_num_[id] = 0;
                return;
            }
            if (cell_type[id] == 1) {
                pd_cell_offset_[id] = 0;
                pd_cell_num_[id] = pcell_num_two[id];
                return;
            }
            if (cell_type[id] == 2){
                pd_cell_offset_[id] = pcell_num_two[id+numc-1];
                pd_cell_num_[id] = pcell_num_two[id + numc] - pcell_num_two[id + numc - 1];
                return;
            }
        }
        else{
            if (cell_type[id] == 0){
                pd_cell_offset_[id] = pcell_num_two[id - 1];
                pd_cell_num_[id] = 0;
                return;
            }
            if (cell_type[id] == 1) {
                pd_cell_offset_[id] = pcell_num_two[id - 1];
                pd_cell_num_[id] = pcell_num_two[id] - pcell_num_two[id - 1];
                return;
            }
            if (cell_type[id] == 2){
                pd_cell_offset_[id] = pcell_num_two[id + numc - 1];
                pd_cell_num_[id] = pcell_num_two[id + numc] - pcell_num_two[id + numc - 1];
                return;
            }
        }
    }
}
void Arrangement::CountingSortCUDA()
{
    ensureLegacyBuffersAllocated();
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);
    int num_blockc = ceil_int(numc_+1, num_thread);

    clean_data << <num_blockc, num_thread >> >(d_cell_nump_, numc_);
    CountingSort_Cell_Sum << <num_block, num_thread >> >(d_p_offset_, d_hash_, d_cell_nump_, nump_, buff_list_.get_buff_list().position_d, inv_cell_size_, grid_size_);
    cudaMemcpy(d_cell_offset_+ 1, d_cell_nump_, sizeof(int) * numc_, cudaMemcpyDeviceToDevice);
    CountingSort_Offest_P(num_blockc, num_thread, d_cell_offset_, numc_+1);
    CountingSort_Result << <num_block, num_thread >> >(d_p_offset_p,d_p_offset_, d_hash_, hashp, d_cell_offset_, nump_, buff_list_.get_buff_list(), buff_temp_.get_buff_list());

    //copy_data << <num_block, num_thread >> >(d_hash_, d_index_, hashp, indexp, nump_);
    //cudaMemcpy(d_hash_, hashp, sizeof(int) * nump_, cudaMemcpyDeviceToDevice);

    int *p = d_hash_;
    d_hash_ = hashp;
    hashp = p;
    buff_list_.swapObj(buff_temp_);

    /*unsigned int nc = numc_;
    std::ofstream out("xixixixixixixixixixixixixi.txt");
    int *ha = new int[nump_];
    int *cnp = new int[nc];
    cudaMemcpy(ha, buff_temp_.get_buff_list().position, nump_*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnp, d_cell_offset_, nc*sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < nc; i++){
        out << cnp[i] << std::endl;;
    }
    for (int i = 0; i < nump_; i++){
        out << ha[i] << std::endl;;
    }
    std::cout << middle_value_;
    std::cout << "---------------- ";*/

   /* unsigned int nc = numc_;
    std::ofstream out("xixixixixixixixixixixixixi.txt");
    int *ha = new int[nump_];
    int *cof = new int[nc];
    int *cnp = new int[nc];
    cudaMemcpy(ha, d_hash_, nump_*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cof, d_cell_nump_, nc*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnp, d_cell_offset_, nc*sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < nc; i++){
       
        out << cnp[i] << "            " << cof[i] << std::endl;;
    }
    std::cout << middle_value_;
    std::cout << "---------------- ";*/
    /*unsigned int nc = numc_;

    std::ofstream out("xixixixixixixixixixixixixi.txt");
    int *cof = new int[nc];
    int *cnp = new int[nc];

    cudaMemcpy(cof, d_cell_nump_, nc*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnp, d_cell_offset_, nc*sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < nc; i++){
        out << cnp[i] << std::endl;
    }
    std::cout << "---------------- ";*/
}
__device__
inline int hash2cellid(int base, int num) { return base % num; }
__device__
inline int hash2blockeq(int base, int num) { return base / num; }
__global__
void knFindCellRangeAndHybridModeMiddleValue(int numc, int *start_idx, int *end_idx, int *mid_val, int *hash, unsigned int nump)
{
    extern __shared__ int shared_hash[];
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);
    int self_hash;
    if (idx < nump){
        self_hash = hash[idx];
        shared_hash[threadIdx.x + 1] = self_hash;
        if (idx > 0 && threadIdx.x == 0){
            shared_hash[0] = hash[idx - 1];
        }
    }
    __syncthreads();
    if (idx < nump) {
        int prior_hash = idx == 0 ? -1 : shared_hash[threadIdx.x];
        if (self_hash != prior_hash){
            start_idx[hash2cellid(self_hash, numc)] = idx;
            if (idx > 0){
                end_idx[hash2cellid(shared_hash[threadIdx.x], numc)] = idx;
            }
            if (hash2blockeq(self_hash, numc) > 0) {
                if (idx == 0 || hash2blockeq(prior_hash, numc) == 0){
                    *mid_val = idx;
                }
            }
        }
        if (idx == nump - 1){
            end_idx[hash2cellid(self_hash, numc)] = idx + 1;
        }
    }
}
__global__
void knFindHybridModeMiddleValue(int numc, int *mid_val, int *hash, unsigned int nump)
{
    extern __shared__ int shared_hash[];
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);
    // *mid_val is initialized to -1 via cudaMemsetAsync before this kernel is launched;
    // initializing it here would race with the transition write below.
    int self_hash;
    if (idx < nump){
        self_hash = hash[idx];
        shared_hash[threadIdx.x + 1] = self_hash;
        if (idx > 0 && threadIdx.x == 0){
            shared_hash[0] = hash[idx - 1];
        }
    }
    __syncthreads();
    if (idx < nump) {
        int prior_hash = idx == 0 ? -1 : shared_hash[threadIdx.x];
        if (self_hash != prior_hash){
            if (hash2blockeq(self_hash, numc) > 0) {
                if (idx == 0 || hash2blockeq(prior_hash, numc) == 0){
                    *mid_val = idx;
                }
            }
        }
    }
}


__global__
void get_num_offset(int *start_i, int *end_i, int *cell_of, int* cell_num, unsigned int numc)
{
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= numc) return;
    if (start_i[idx] > -1){
        cell_of[idx] = start_i[idx];
        cell_num[idx] = end_i[idx] - start_i[idx];
    }
    else{
        cell_num[idx] = 0;
        //cell_of[idx] = start_i[idx];
    }
}


void Arrangement::CountingSortCUDA_Two()
{
    ensureLegacyBuffersAllocated();
    int numCell = numc_ << 1;
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);
    int num_blockc = ceil_int(numCell, num_thread);


    //clean_data_two<<<num_blockc, num_thread >>>(cell_num_two, numCell, d_start_index_, d_end_index_);
    clean_data << <num_blockc, num_thread >> >(cell_num_two, numCell);

    CountingSort_Cell_Sum_two <<<num_block, num_thread >>>(d_p_offset_, d_hash_, cell_num_two, nump_, d_block_reqs_, numc_);

    cub::DeviceScan::InclusiveSum(d_cub_temp_, cub_temp_bytes_,
                                  cell_num_two, cell_num_two, numCell);

    CountingSort_Result_two <<<num_block, num_thread >>>(d_p_offset_, d_hash_, hashp, cell_num_two, nump_, buff_list_.get_buff_list(), buff_temp_.get_buff_list());

    Get_offset_and_num << <ceil_int(numc_, num_thread), num_thread >> >(cell_type, cell_num_two, d_cell_offset_, d_cell_nump_, numc_);
    unsigned int shared_mem_size = (num_thread + 1) * sizeof(int);

    /*int nc = numc_;
    std::ofstream out("xixixixixixixixixixixixixi.txt");
    int *cof = new int[nc];
    int *cnp = new int[nc];
    cudaMemcpy(cof, d_cell_offset_, nc*sizeof(int), cudaMemcpyDeviceToHost);
    //cudaMemcpy(cnp, cell_nump, nc*sizeof(int), cudaMemcpyDeviceToHost);
    for (int i = 0; i < nc; i++){
        out << cof[i] << ' ' << std::endl;//<< cnp[i];
    }
    std::cout << "---------------- ";*/


    int *p = d_hash_;
    d_hash_ = hashp;
    hashp = p;


    CUDA_SAFE_CALL(cudaMemsetAsync(d_middle_value_, 0xFF, sizeof(int), 0));
    knFindHybridModeMiddleValue << <num_block, num_thread, shared_mem_size >> >(numc_, d_middle_value_, d_hash_, nump_);
    //CUDA_SAFE_CALL(cudaMemset(d_middle_value_, 0xffffffff, sizeof(int)));
    //knFindCellRangeAndHybridModeMiddleValue <<<num_block, num_thread, shared_mem_size >>>(numc_, d_start_index_, d_end_index_, d_middle_value_, d_hash_, nump_);
    //int bck = ceil_int(numc_, num_thread);
    //get_num_offset << <bck, num_thread >> >(d_start_index_, d_end_index_, d_cell_offset_, d_cell_nump_, numc_);


        CUDA_SAFE_CALL(cudaMemcpyAsync(h_middle_value_pinned_, d_middle_value_, sizeof(int), cudaMemcpyDeviceToHost, 0));
    CUDA_SAFE_CALL(cudaStreamSynchronize(0));
    middle_value_ = *h_middle_value_pinned_;

   // std::cout << "asdfas9999999999999999999999999999999999999999999" << std::endl;

    buff_list_.swapObj(buff_temp_);
}


/**********************************************************************************************************/


/****************************** Kernel ******************************/

#define HASH2CELLIDX(X) (X & 0x3fffffff)
#define HASH2BLOCKREQ(X) (X >> 30)

__global__
void knCalculateHash(int *hash, int *index, float4 *position, float inv_cell_size, ushort3 grid_size, unsigned int nump)
{
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= nump) return;

    hash[idx] = ParticlePos2CellIdx(position[idx], grid_size, inv_cell_size);
    index[idx] = idx;
}

__global__
void knCalculateHashWithBlockReq(int numc, int *hash, int *index, int *block_reqs, unsigned int nump)
{
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);
    if (idx >= nump) return;
    int selfHash = hash[idx];
    hash[idx] = block_reqs[selfHash] > 0 ? (selfHash + numc) : selfHash;
    index[idx] = idx;
}

__global__
void knReindexParticles(ParticleBufferList old_data, ParticleBufferList new_data, int *index, unsigned int nump)
{
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx < nump)
    {
        int sorted_idx = index[idx];

        new_data.position_d[idx] = old_data.position_d[sorted_idx];
        new_data.velocity[idx] = old_data.velocity[sorted_idx];
        new_data.evaluated_velocity[idx] = old_data.evaluated_velocity[sorted_idx];
        new_data.color[idx] = old_data.color[sorted_idx];

		//sf add
		new_data.phase[idx] = old_data.phase[sorted_idx];
    }
}

__global__
void knFindCellRange(int *start_idx, int *end_idx, int *hash, unsigned int nump)
{
    extern __shared__ int shared_hash[];
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    int self_hash;

    if (idx < nump)
    {
        self_hash = hash[idx];
        shared_hash[threadIdx.x + 1] = self_hash;

        if (idx > 0 && threadIdx.x == 0)
        {
            shared_hash[0] = hash[idx - 1];
        }
    }

    __syncthreads();

    if (idx < nump)
    {
        if (idx == 0 || self_hash != shared_hash[threadIdx.x])
        {
            start_idx[self_hash] = idx;

            if (idx > 0)
            {
                end_idx[shared_hash[threadIdx.x]] = idx;
            }
        }

        if (idx == nump - 1)
        {
            end_idx[self_hash] = idx + 1;
        }
    }
}






//__global__
//void knArrangeBlockTasks(BlockTask *block_tasks, int *num_block, int *block_reqs, int *breqs_offset, ushort3 grid_size, int numc)
//{
//    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);
//
//    if (idx >= numc) return;
//
//    int offset = breqs_offset[idx];
//    int numb = block_reqs[idx];
//
//    for (int i = offset; i < offset + numb; ++i)
//    {
//        BlockTask bt;
//        bt.cell_pos = CellIdx2CellPos(idx, grid_size);
//        bt.sub_idx = i - offset;
//        block_tasks[i] = bt;
//    }
//
//    if (idx == numc - 1) *num_block = offset + numb;
//}

__global__
void countCellNum(int *hash, float4 *position, float inv_cell_size, ushort3 grid_size, int *cell_num, unsigned int nump)
{
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);
    if (idx >= nump) return;
    int hav = ParticlePos2CellIdx(position[idx], grid_size, inv_cell_size);
    hash[idx] = hav;
    atomicAdd(cell_num + hav, 1);
}




//__global__ void countCellNum(int *hashId, int *cell_numbers, int iSize, float3 *position, float inv_cell_size, ushort3 grid_size)
//{
//    unsigned int x_id = __umul24(blockDim.x, blockIdx.x) + threadIdx.x;
//
//    if (x_id < iSize)
//    {
//        int hid = ParticlePos2CellIdx(position[x_id], grid_size, inv_cell_size);
//        hashId[x_id] = hid;
//        atomicAdd(cell_numbers + hid, 1);
//    }
//}







/****************************** Arrangement ******************************/

// Keep task counts and the active window in one pinned readback. The six
// extrema follow [TRA particles, SMS tasks, active SMS cells].
#if GSPH_ADAPTIVE_GRID
constexpr int kReadbackInts = 9;
// A single global atomic target per axis serializes densely occupied grids.
// Stripe across one warp, then fold the stripes in the task kernel.
constexpr int kBoundStripes = 32;
constexpr int kBoundSlots = 6 * kBoundStripes;
#else
constexpr int kReadbackInts = 2;
#endif

namespace {
constexpr size_t kMaxCells = (INT_MAX - 1) / 64;

size_t cellVolume(ushort3 size)
{
    return size_t(size.x) * size.y * size.z;
}

size_t taskBound(unsigned particles, size_t cells)
{
    // One partial task per occupied cell, at least one particle per task.
    const size_t full = ceil_int(static_cast<int>(particles), kSmsTaskParticles);
    return (std::min)(size_t(particles), full + cells);
}

unsigned checkedCellCount(ushort3 size)
{
    const size_t cells = cellVolume(size);
    if (cells > kMaxCells)
        throw std::runtime_error("Search grid exceeds 32-bit micro-cell offsets");
    return static_cast<unsigned>(cells);
}
} // namespace

Arrangement::Arrangement(ParticleBufferObject &buff_list,
                         ParticleBufferObject &buff_temp, unsigned int nump,
                         unsigned int nump_capacity, float inv_cell_size,
                         ushort3 grid_size)
    : buff_list_(buff_list), buff_temp_(buff_temp), nump_(nump),
      nump_capacity_(nump_capacity), inv_cell_size_(inv_cell_size),
      world_grid_size_(grid_size), grid_size_(grid_size)
{
#if !GSPH_ADAPTIVE_GRID
    numc_ = checkedCellCount(grid_size);
#endif
    allocateParticleStorage();

#if GSPH_ADAPTIVE_GRID
    constexpr int count_slots = kReadbackInts + kBoundSlots;
#else
    constexpr int count_slots = 3;
#endif
    CUDA_SAFE_CALL(cudaMalloc(&d_hybrid_counts_, count_slots * sizeof(int)));
    d_middle_value_ = d_hybrid_counts_;
    d_num_cta_ = d_hybrid_counts_ + 1;
    d_num_sms_cells_ = d_hybrid_counts_ + 2;
    CUDA_SAFE_CALL(cudaMallocHost(
        &h_hybrid_counts_pinned_, kReadbackInts * sizeof(int)));
    h_middle_value_pinned_ = h_hybrid_counts_pinned_;
    h_num_cta_pinned_ = h_hybrid_counts_pinned_ + 1;
    CUDA_SAFE_CALL(cudaEventCreateWithFlags(
        &counts_ready_event_, cudaEventDisableTiming));

#if !GSPH_ADAPTIVE_GRID
    reserveCells(numc_);
#endif
    CUDA_SAFE_CALL(cudaMemset(d_hybrid_counts_, 0, count_slots * sizeof(int)));
}

void Arrangement::reserveCells(unsigned count)
{
    if (count <= cell_capacity_) return;
    const unsigned world = static_cast<unsigned>((std::min)(kMaxCells, cellVolume(world_grid_size_)));
    const unsigned grown = cell_capacity_ + cell_capacity_ / 2;
    cell_capacity_ = (std::min)(world, (std::max)(count, grown));

    // Reuse a single high-water allocation. Only d_cell_offset_M owns
    // storage. Leave a sentinel and align the starts of all scan arrays.
    const size_t micro = size_t(cell_capacity_) * 64 + 32;
    const size_t stride = (size_t(cell_capacity_) + 32) & ~size_t(31);
    const size_t slots = micro + stride * (GSPH_USE_REGISTER_SMS ? 5 : 4);
    if (d_cell_offset_M) CUDA_SAFE_CALL(cudaFree(d_cell_offset_M));
    CUDA_SAFE_CALL(cudaMalloc(&d_cell_offset_M, slots * sizeof(int)));
    d_cell_offset_ = d_cell_offset_M + micro;
    d_cell_nump_ = d_cell_offset_ + stride;
    d_block_reqs_ = d_cell_nump_ + stride;
    d_task_array_offset_32_ = d_block_reqs_ + stride;
#if GSPH_USE_REGISTER_SMS
    d_active_sms_cells_ = d_task_array_offset_32_ + stride;
#endif
    allocateCubTempStorage();
}

void Arrangement::allocateParticleStorage()
{
    // The default stream finishes reading all uint2 pairs in CountingSort_Result_M
    // before knArrangeSmsTasks and knBuildHilbertSmsIndices write either view.
    static_assert(sizeof(uint2) == 2 * sizeof(int));
    CUDA_SAFE_CALL(cudaMalloc(&d_sort_pairs_, nump_capacity_ * sizeof(uint2)));
    d_index_ = reinterpret_cast<int *>(d_sort_pairs_);
    d_index_alt_ = d_index_ + nump_capacity_;

    const size_t task_capacity = taskBound(nump_capacity_, cellVolume(world_grid_size_))
        + kHybridSmsTasksPerBlock + kSmsTasksPerBlock;
    CUDA_SAFE_CALL(cudaMalloc(&d_block_task_,
                              task_capacity * sizeof(BlockTask)));
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
    CUDA_SAFE_CALL(cudaMalloc(
        &d_same_cell_force_accum_,
        nump_capacity_ * sizeof(SameCellForceAccum)));
#endif
}

void Arrangement::freeParticleStorage()
{
    if (d_sort_pairs_) CUDA_SAFE_CALL(cudaFree(d_sort_pairs_));
    if (d_block_task_) CUDA_SAFE_CALL(cudaFree(d_block_task_));
    if (d_same_cell_force_accum_) CUDA_SAFE_CALL(cudaFree(d_same_cell_force_accum_));
    d_sort_pairs_ = nullptr;
    d_index_ = nullptr;
    d_index_alt_ = nullptr;
    d_block_task_ = nullptr;
    d_same_cell_force_accum_ = nullptr;
}

void Arrangement::ensureLegacyBuffersAllocated()
{
    origin_ = {};
    grid_size_ = world_grid_size_;
    numc_ = checkedCellCount(grid_size_);
    reserveCells(numc_);
    if (!d_hash_)
        CUDA_SAFE_CALL(cudaMalloc(&d_hash_, nump_capacity_ * sizeof(int)));
    if (!hashp)
        CUDA_SAFE_CALL(cudaMalloc(&hashp, nump_capacity_ * sizeof(int)));
    if (!d_p_offset_)
        CUDA_SAFE_CALL(cudaMalloc(&d_p_offset_, nump_capacity_ * sizeof(int)));
    if (!d_hash_p)
        CUDA_SAFE_CALL(cudaMalloc(&d_hash_p, nump_capacity_ * sizeof(int)));
    if (!d_p_offset_p)
        CUDA_SAFE_CALL(cudaMalloc(&d_p_offset_p, nump_capacity_ * sizeof(int)));
    if (!cell_num_two)
        CUDA_SAFE_CALL(cudaMalloc(&cell_num_two, (2 * numc_ + 1) * sizeof(int)));
    if (!d_breqs_offset_)
        CUDA_SAFE_CALL(cudaMalloc(&d_breqs_offset_, numc_ * sizeof(int)));
    if (!cell_type)
        CUDA_SAFE_CALL(cudaMalloc(&cell_type, numc_ * sizeof(int)));
    if (!d_num_block_)
        CUDA_SAFE_CALL(cudaMalloc(&d_num_block_, sizeof(int)));
    if (!d_start_index_)
        CUDA_SAFE_CALL(cudaMalloc(&d_start_index_, numc_ * sizeof(int)));
    if (!d_end_index_)
        CUDA_SAFE_CALL(cudaMalloc(&d_end_index_, numc_ * sizeof(int)));
    if (!legacy_prescan_allocated_)
    {
        preallocBlockSumsInt(numc_);
        legacy_prescan_allocated_ = true;
    }
}

Arrangement::~Arrangement()
{
    if (counts_ready_event_)
    {
        CUDA_SAFE_CALL(cudaEventDestroy(counts_ready_event_));
        counts_ready_event_ = nullptr;
    }
    if (cell_type) CUDA_SAFE_CALL(cudaFree(cell_type));
    freeParticleStorage();
    if (d_p_offset_) CUDA_SAFE_CALL(cudaFree(d_p_offset_));
    if (d_p_offset_p) CUDA_SAFE_CALL(cudaFree(d_p_offset_p));
    if (hashp) CUDA_SAFE_CALL(cudaFree(hashp));
    if (d_hash_) CUDA_SAFE_CALL(cudaFree(d_hash_));
    if (d_hash_p) CUDA_SAFE_CALL(cudaFree(d_hash_p));
    if (d_start_index_) CUDA_SAFE_CALL(cudaFree(d_start_index_));
    if (d_end_index_) CUDA_SAFE_CALL(cudaFree(d_end_index_));
    if (d_breqs_offset_) CUDA_SAFE_CALL(cudaFree(d_breqs_offset_));
    if (d_num_block_) CUDA_SAFE_CALL(cudaFree(d_num_block_));
    if (d_hybrid_counts_) CUDA_SAFE_CALL(cudaFree(d_hybrid_counts_));
    d_hybrid_counts_ = nullptr;
    d_middle_value_ = nullptr;
    d_num_cta_ = nullptr;
    d_num_sms_cells_ = nullptr;
    if (h_hybrid_counts_pinned_)
        CUDA_SAFE_CALL(cudaFreeHost(h_hybrid_counts_pinned_));
    h_hybrid_counts_pinned_ = nullptr;
    h_middle_value_pinned_ = nullptr;
    h_num_cta_pinned_ = nullptr;
    if (cell_num_two) CUDA_SAFE_CALL(cudaFree(cell_num_two));

    if (d_cell_offset_M) CUDA_SAFE_CALL(cudaFree(d_cell_offset_M));
    d_cell_offset_M = nullptr;

    if (d_cub_temp_) {
        CUDA_SAFE_CALL(cudaFree(d_cub_temp_));
        d_cub_temp_ = nullptr;
        cub_temp_bytes_ = 0;
    }

    if (legacy_prescan_allocated_) {
        deallocBlockSumsInt();
        legacy_prescan_allocated_ = false;
    }
}

void Arrangement::allocateCubTempStorage()
{
    size_t bytes_for_cell_scan = 0;
    size_t bytes_for_task_scan = 0;
    size_t bytes_for_key_sort = 0;
    size_t bytes_for_pair_sort = 0;
    const int particle_capacity = static_cast<int>(nump_capacity_);
    int *null_keys = nullptr;

    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes_for_cell_scan, d_cell_offset_M, d_cell_offset_M,
        cell_capacity_ * 64 + 1));
    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(
        nullptr, bytes_for_task_scan, d_block_reqs_,
        d_task_array_offset_32_, cell_capacity_));
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortKeys(
        nullptr, bytes_for_key_sort, null_keys, null_keys,
        particle_capacity));
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(
        nullptr, bytes_for_pair_sort, null_keys, null_keys,
        d_index_, d_index_alt_, particle_capacity));

    const size_t required = (std::max)({bytes_for_cell_scan, bytes_for_task_scan,
                                        bytes_for_key_sort, bytes_for_pair_sort});
    if (required <= cub_temp_bytes_) return;
    cub_temp_bytes_ = required;

    if (d_cub_temp_) CUDA_SAFE_CALL(cudaFree(d_cub_temp_));
    CUDA_SAFE_CALL(cudaMalloc(&d_cub_temp_, cub_temp_bytes_));
}

int Arrangement::arrangeTRAMode()
{
    calculateHash();
    //sortIndexByHash();
    CountingSortCUDA();
    reindexParticles();
    findCellRange();

    buff_list_.swapObj(buff_temp_);

    return nump_;
}


__global__
void knInsertParticles(int *cell_nump, int* p_offset, float4 *position, float inv_cell_size, ushort3 grid_size, unsigned int nump) {
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= nump) return;

    int cell_id = ParticlePos2CellIdx(position[idx], grid_size, inv_cell_size);
    p_offset[idx] = atomicAdd(cell_nump + cell_id, 1);
}

__global__
void s_clean_data(int *cell_nump, unsigned int nump) {
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= nump) return;

    cell_nump[idx] = 0;
}

void Arrangement::CSInsertParticles() {
    ensureLegacyBuffersAllocated();
    int num_thread = 128;
    int num_block = ceil_int(nump_, num_thread);
    int num_blockc = ceil_int(numc_, num_thread);
    s_clean_data << <num_blockc, num_thread >> >(d_cell_nump_, numc_);
    //CUDA_SAFE_CALL(cudaMemset(d_cell_nump_, 0, numc_ * sizeof(int)));
    knInsertParticles << <num_block, num_thread >> >(d_cell_nump_, d_p_offset_, buff_list_.get_buff_list().position_d, inv_cell_size_, grid_size_, nump_);
}

__global__
void knCountingSortFull(ParticleBufferList old_data, ParticleBufferList new_data,
int *cell_offset, int *p_offset, float inv_cell_size, ushort3 grid_size, unsigned int nump) {
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= nump) return;

    int cell_id = ParticlePos2CellIdx(old_data.position_d[idx], grid_size, inv_cell_size);
    int sorted_idx = cell_offset[cell_id] + p_offset[idx];

    new_data.position_d[sorted_idx] = old_data.position_d[idx];
    new_data.velocity[sorted_idx] = old_data.velocity[idx];
    new_data.evaluated_velocity[sorted_idx] = old_data.evaluated_velocity[idx];
}

void Arrangement::CSCountingSortFull() {
    int num_thread = 128;
    int num_block = ceil_int(nump_, num_thread);

    knCountingSortFull << <num_block, num_thread >> >(buff_list_.get_buff_list(), buff_temp_.get_buff_list(), d_cell_offset_, d_p_offset_, inv_cell_size_, grid_size_, nump_);
}

void Arrangement::sortParticles() {



    CSInsertParticles();
    prescanArrayRecursiveInt(d_cell_offset_, d_cell_nump_, numc_, 0);
    CSCountingSortFull();

    buff_list_.swapObj(buff_temp_);
}


__global__
void knCalculateRequiredCTAs(int *cta_offset, int *cta_reqs, int *cell_nump, int cta_size, unsigned int numc) {
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= numc) return;
    register int nm = ceil_int(cell_nump[idx], cta_size);
    cta_reqs[idx] = nm;
    cta_offset[idx + 1] = nm;
}


void Arrangement::CSCalculateRequiredCTAsFixed(int *cta_offset, int* d_cta_reqs, int cta_size) {
    int num_thread = 256;
    int num_block = ceil_int(numc_, num_thread);

    knCalculateRequiredCTAs << <num_block, num_thread >> >(cta_offset, d_cta_reqs, d_cell_nump_, cta_size, numc_);
}
__global__
void knArrangeTasksFixed(BlockTask *block_tasks, int *num_block, int *block_reqs, int *breqs_offset, ushort3 grid_size, int cta_size, int numc) {
    unsigned int idx = threadIdx.x + __umul24(blockDim.x, blockIdx.x);

    if (idx >= numc) return;

    int offset = breqs_offset[idx];
    int numb = block_reqs[idx];
    int p_offset = 0;
    ushort3 cell_pos = CellIdx2CellPos(idx, grid_size);

    for (int i = offset; i < offset + numb; ++i) {
        BlockTask bt;
//        bt.cell_pos = cell_pos;
        bt.p_offset = p_offset;
		bt.cellid = idx;
        block_tasks[i] = bt;
        p_offset += cta_size;
    }

    if (idx == numc - 1) {
        *num_block = offset + numb;
        //num_block[0] = num_block[1] = num_block[2] = 0;
        /*switch (cta_size) {
        case 32: num_block[0] = offset + numb; break;
        case 96: num_block[1] = offset + numb; break;
        case 288: num_block[2] = offset + numb; break;
        default:break;
        }*/
    }
}

__global__
void knCompactTraParticles(
    const int *__restrict__ cell_offsets,
    const int *__restrict__ cell_particle_counts,
    const int *__restrict__ cell_task_counts,
    int *__restrict__ total_tra_count,
    int *__restrict__ tra_indices,
    int cell_count)
{
    const int cell_id = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                      + static_cast<int>(threadIdx.x);
    const int particle_count =
        (cell_id < cell_count) ? __ldg(&cell_particle_counts[cell_id]) : 0;

    int particle_begin = 0;
    int sms_particle_count = 0;
    int tra_count = 0;
    if (particle_count > 0)
    {
        particle_begin = __ldg(&cell_offsets[cell_id]);
        const int task_count = __ldg(&cell_task_counts[cell_id]);
        sms_particle_count = min(particle_count, task_count * kSmsTaskParticles);
        tra_count = particle_count - sms_particle_count;
    }

    const unsigned int tra_mask = __ballot_sync(kFullWarpMask, tra_count > 0);
    if (tra_mask == 0u) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    int prefix = tra_count;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1)
    {
        const int n = __shfl_up_sync(kFullWarpMask, prefix, offset);
        if (lane >= offset) prefix += n;
    }
    int warp_base = 0;
    if (lane == 31)
    {
        warp_base = atomicAdd(total_tra_count, prefix);
    }
    warp_base = __shfl_sync(kFullWarpMask, warp_base, 31);
    if (tra_count > 0)
    {
        const int dst = warp_base + (prefix - tra_count);
        const int src = particle_begin + sms_particle_count;
        for (int k = 0; k < tra_count; ++k)
        {
            tra_indices[dst + k] = src + k;
        }
    }
}

__device__ __forceinline__ int findMicroCellForParticle(
    const int *__restrict__ micro_cell_offsets,
    int mc_base,
    int target_idx)
{
    int lo = 0;
    #pragma unroll
    for (int step = 32; step > 0; step >>= 1)
    {
        if (__ldg(&micro_cell_offsets[mc_base + lo + step]) <= target_idx)
            lo += step;
    }
    return lo;
}

#if GSPH_ADAPTIVE_GRID
// Bounds are six non-negative maxima. A reversed coordinate gives the
// minimum, so the same zero initialization works for both ends of each axis.
template<int Stride = 1>
__device__ __forceinline__ void includeCells(
    int *bounds, ushort3 dims, ushort3 first, ushort3 last)
{
    int lx = int(dims.x) - 1 - first.x;
    int ly = int(dims.y) - 1 - first.y;
    int lz = int(dims.z) - 1 - first.z;
    int hx = last.x, hy = last.y, hz = last.z;
#if __CUDA_ARCH__ >= 800
    const unsigned mask = __activemask();
    lx = __reduce_max_sync(mask, lx);
    ly = __reduce_max_sync(mask, ly);
    lz = __reduce_max_sync(mask, lz);
    hx = __reduce_max_sync(mask, hx);
    hy = __reduce_max_sync(mask, hy);
    hz = __reduce_max_sync(mask, hz);
    if ((threadIdx.x & 31) != __ffs(mask) - 1) return;
#endif
    atomicMax(bounds + 0 * Stride, lx);
    atomicMax(bounds + 1 * Stride, ly);
    atomicMax(bounds + 2 * Stride, lz);
    atomicMax(bounds + 3 * Stride, hx);
    atomicMax(bounds + 4 * Stride, hy);
    atomicMax(bounds + 5 * Stride, hz);
}

// Bootstrap and recovery only. Min/max commute with the clamped, monotone
// global micro-cell conversion used by the histogram and TRA traversal.
__global__ void knMeasureGrid(const float4 *__restrict__ positions, int count,
                              float inv_cell, ushort3 world, int *bounds)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    float4 lo = __ldg(positions + tid), hi = lo;
    for (unsigned i = tid + gridDim.x * blockDim.x; i < unsigned(count);
         i += gridDim.x * blockDim.x)
    {
        const float4 p = __ldg(positions + i);
        lo.x = fminf(lo.x, p.x); hi.x = fmaxf(hi.x, p.x);
        lo.y = fminf(lo.y, p.y); hi.y = fmaxf(hi.y, p.y);
        lo.z = fminf(lo.z, p.z); hi.z = fmaxf(hi.z, p.z);
    }
    const ushort3 a = ParticlePos2CellPosM(lo, inv_cell, world);
    const ushort3 b = ParticlePos2CellPosM(hi, inv_cell, world);
    includeCells(bounds, world, make_ushort3(a.x >> 2, a.y >> 2, a.z >> 2),
                                make_ushort3(b.x >> 2, b.y >> 2, b.z >> 2));
}

SearchGrid Arrangement::occupiedWindow() const
{
    const int *limits = h_hybrid_counts_pinned_ + 3;
    // One layer for the neighbor stencil and one for particle motion.
    SearchGrid window{};
    auto fit = [&](int padding, int axis, int origin, int size, int world,
                   unsigned short &first, unsigned short &length)
    {
        const int lo = origin + size - 1 - limits[axis];
        const int hi = origin + limits[axis + 3];
        first = static_cast<unsigned short>((std::max)(0, lo - padding));
        const int end = (std::min)(world, hi + 1 + padding);
        length = static_cast<unsigned short>(end - first);
    };
    // Optional margins must not push an otherwise valid scan past INT_MAX.
    for (int padding = 2; padding >= 0; --padding)
    {
        fit(padding, 0, origin_.x, grid_size_.x, world_grid_size_.x, window.origin.x, window.size.x);
        fit(padding, 1, origin_.y, grid_size_.y, world_grid_size_.y, window.origin.y, window.size.y);
        fit(padding, 2, origin_.z, grid_size_.z, world_grid_size_.z, window.origin.z, window.size.z);
        if (cellVolume(window.size) <= kMaxCells) break;
    }
    return window;
}

bool Arrangement::touchesInteriorEdge() const
{
    // Out-of-window points were clamped to a boundary cell. A non-empty
    // boundary is therefore sufficient to detect every escaped particle.
    const int *limits = h_hybrid_counts_pinned_ + 3;
    auto touched = [&](int axis, int origin, int size, int world)
    {
        return (origin > 0 && limits[axis] == size - 1)
            || (origin + size < world && limits[axis + 3] == size - 1);
    };
    return touched(0, origin_.x, grid_size_.x, world_grid_size_.x)
        || touched(1, origin_.y, grid_size_.y, world_grid_size_.y)
        || touched(2, origin_.z, grid_size_.z, world_grid_size_.z);
}

void Arrangement::measureGrid()
{
    constexpr int threads = 256;
    const int blocks = (std::min)(1024, ceil_int(static_cast<int>(nump_), threads));
    CUDA_SAFE_CALL(cudaMemsetAsync(d_hybrid_counts_ + 3, 0, 6 * sizeof(int)));
    knMeasureGrid<<<blocks, threads>>>(buff_list_.get_buff_list().position_d,
        static_cast<int>(nump_), inv_cell_size_, world_grid_size_, d_hybrid_counts_ + 3);
    CUDA_SAFE_CALL(cudaGetLastError());
    CUDA_SAFE_CALL(cudaMemcpyAsync(h_hybrid_counts_pinned_ + 3, d_hybrid_counts_ + 3,
                                  6 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_SAFE_CALL(cudaEventRecord(counts_ready_event_));
    CUDA_SAFE_CALL(cudaEventSynchronize(counts_ready_event_));
    origin_ = {};
    grid_size_ = world_grid_size_;
    next_grid_ = occupiedWindow();
}

void Arrangement::selectGrid(SearchGrid grid)
{
    origin_ = grid.origin;
    grid_size_ = grid.size;
    numc_ = checkedCellCount(grid_size_);
}
#endif

__global__
void knBuildCoarseCellsAndBlockReqs(
    const int *__restrict__ micro_cell_offsets,
    int *__restrict__ cell_particle_counts,
    int *__restrict__ cell_offsets,
    int *__restrict__ block_reqs,
    int *__restrict__ hybrid_counts,
    ushort3 grid_size)
{
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                  + static_cast<int>(threadIdx.x);
    if (idx == 0)
    {
        hybrid_counts[0] = 0; // d_middle_value_
        hybrid_counts[2] = 0; // d_num_sms_cells_
    }

    const int grid_x = static_cast<int>(grid_size.x);
    const int grid_y = static_cast<int>(grid_size.y);
    const int slice_size = grid_x * grid_y;
    const int numc = slice_size * static_cast<int>(grid_size.z);
    if (idx >= numc) return;

    const int idi = idx << 6;
    const int begin = __ldg(&micro_cell_offsets[idi]);
    const int end = __ldg(&micro_cell_offsets[idi + 64]);
    const int nump_self = end - begin;
    cell_offsets[idx] = begin;
    cell_particle_counts[idx] = nump_self;
    if (idx == numc - 1)
    {
        cell_offsets[numc] = end;
    }

    if (nump_self == 0)
    {
        block_reqs[idx] = 0;
        return;
    }

    int totaln = nump_self;
    const int x = idx % grid_x;
    const int yz = idx / grid_x;
    const int y = yz % grid_y;
#if GSPH_ADAPTIVE_GRID && !HYBRID_DEVICE_GRID_SIZING
    const ushort3 cell = make_ushort3(x, y, yz / grid_y);
    const int stripe = (idx >> 5) & (kBoundStripes - 1);
    includeCells<kBoundStripes>(hybrid_counts + kReadbackInts + stripe, grid_size, cell, cell);
#endif

    if (x > 0)
        totaln += begin - __ldg(&micro_cell_offsets[idi - 64]);
    if (x + 1 < grid_x)
        totaln += __ldg(&micro_cell_offsets[idi + 128]) - end;
    if (y > 0)
    {
        const int n_idi = (idx - grid_x) << 6;
        totaln += __ldg(&micro_cell_offsets[n_idi + 64])
                - __ldg(&micro_cell_offsets[n_idi]);
    }
    if (y + 1 < grid_y)
    {
        const int n_idi = (idx + grid_x) << 6;
        totaln += __ldg(&micro_cell_offsets[n_idi + 64])
                - __ldg(&micro_cell_offsets[n_idi]);
    }
    if (idx >= slice_size)
    {
        const int n_idi = (idx - slice_size) << 6;
        totaln += __ldg(&micro_cell_offsets[n_idi + 64])
                - __ldg(&micro_cell_offsets[n_idi]);
    }
    if (idx + slice_size < numc)
    {
        const int n_idi = (idx + slice_size) << 6;
        totaln += __ldg(&micro_cell_offsets[n_idi + 64])
                - __ldg(&micro_cell_offsets[n_idi]);
    }

    if (totaln < 96 && nump_self < 15)
    {
        block_reqs[idx] = 0;
    }
    else if (totaln < 60)
    {
        block_reqs[idx] = (nump_self + 27) >> 5;
    }
    else
    {
        block_reqs[idx] = (nump_self + 31) >> 5;
    }
}

__global__
void knArrangeSmsTasks(
    const int *__restrict__ micro_cell_offsets,
    const int *__restrict__ cell_offsets,
    const int *__restrict__ cell_particle_counts,
    BlockTask *__restrict__ block_tasks,
    int *__restrict__ hybrid_counts,
    int *__restrict__ tra_indices,
    int *__restrict__ active_sms_cells,
    const int *__restrict__ cell_task_counts,
    const int *__restrict__ cell_task_offsets,
    int cell_count,
    ushort3 grid_size)
{
    const int cell_id = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x)
                      + static_cast<int>(threadIdx.x);
    int *total_tra_count = hybrid_counts;
    int *total_task_count = hybrid_counts + 1;
    int *total_sms_cells = hybrid_counts + 2;
#if GSPH_ADAPTIVE_GRID && !HYBRID_DEVICE_GRID_SIZING
    if (cell_id < kBoundStripes)
    {
        const int *partials = hybrid_counts + kReadbackInts + cell_id;
        #pragma unroll
        for (int i = 0; i < 6; ++i)
        {
            int v = partials[i * kBoundStripes];
#if __CUDA_ARCH__ >= 800
            v = __reduce_max_sync(kFullWarpMask, v);
#else
            #pragma unroll
            for (int step = 16; step; step >>= 1)
                v = max(v, __shfl_down_sync(kFullWarpMask, v, step));
#endif
            if (!cell_id) hybrid_counts[3 + i] = v;
        }
    }
#endif
    const int particle_count =
        (cell_id < cell_count) ? __ldg(&cell_particle_counts[cell_id]) : 0;

    int particle_begin = 0;
    int task_count = 0;
    int sms_particle_count = 0;
    int tra_count = 0;
    if (particle_count > 0)
    {
        particle_begin = __ldg(&cell_offsets[cell_id]);
        task_count = __ldg(&cell_task_counts[cell_id]);
        sms_particle_count = min(particle_count, task_count * kSmsTaskParticles);
        tra_count = particle_count - sms_particle_count;
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const unsigned int tra_mask = __ballot_sync(kFullWarpMask, tra_count > 0);
    if (tra_mask != 0u)
    {
        int prefix = tra_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1)
        {
            const int n = __shfl_up_sync(kFullWarpMask, prefix, offset);
            if (lane >= offset) prefix += n;
        }
        int warp_base = 0;
        if (lane == 31)
        {
            warp_base = atomicAdd(total_tra_count, prefix);
        }
        warp_base = __shfl_sync(kFullWarpMask, warp_base, 31);
        if (tra_count > 0)
        {
            const int dst = warp_base + (prefix - tra_count);
            const int src = particle_begin + sms_particle_count;
            for (int k = 0; k < tra_count; ++k)
            {
                tra_indices[dst + k] = src + k;
            }
        }
    }

#if GSPH_USE_REGISTER_SMS
    const unsigned int sms_cell_mask =
        __ballot_sync(kFullWarpMask, task_count > 0);
    if (sms_cell_mask != 0u)
    {
        const int leader = __ffs(sms_cell_mask) - 1;
        int warp_cell_base = 0;
        if (lane == leader)
        {
            warp_cell_base =
                atomicAdd(total_sms_cells, __popc(sms_cell_mask));
        }
        warp_cell_base = __shfl_sync(kFullWarpMask, warp_cell_base, leader);
        if (task_count > 0)
        {
            unsigned int lanemask_lt;
            asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));
            active_sms_cells[
                warp_cell_base + __popc(sms_cell_mask & lanemask_lt)] = cell_id;
        }
    }
#else
    (void)total_sms_cells;
    (void)active_sms_cells;
#endif

    if (cell_id >= cell_count) return;
    if (cell_id == cell_count - 1)
    {
        *total_task_count = __ldg(&cell_task_offsets[cell_id]) + task_count;
    }
    if (task_count == 0) return;

    const int task_begin = __ldg(&cell_task_offsets[cell_id]);
    const ushort3 cell_pos = CellIdx2CellPos(cell_id, grid_size);
    const int mc_base = cell_id << 6;

    for (int local_task = 0; local_task < task_count; ++local_task)
    {
        const int particle_offset = local_task * kSmsTaskParticles;
        const int first_hash = findMicroCellForParticle(
            micro_cell_offsets, mc_base, particle_begin + particle_offset);
        const int last_offset = min(
            particle_offset + kSmsTaskParticles - 1, sms_particle_count - 1);
        const int last_hash = findMicroCellForParticle(
            micro_cell_offsets, mc_base, particle_begin + last_offset);

        const int min_x = (first_hash >> 4) & 3;
        const int max_x = (last_hash >> 4) & 3;
        const int min_z = (first_hash >> 2) & 3;
        const int max_z = (last_hash >> 2) & 3;
        const int min_y = first_hash & 3;
        const int max_y = last_hash & 3;

        BlockTask task;
        task.cellid = cell_id;
        task.cell_pos = cell_pos;
        task.cell_begin = particle_begin;
        task.cell_particle_count = sms_particle_count;
        task.p_offset = particle_offset;
        task.isSame = 0;
        task.xxi = static_cast<char>(min_x);
        task.xxx = static_cast<char>(max_x);

        if (min_x == max_x)
        {
            task.zzi = static_cast<char>(min_z);
            task.zzz = static_cast<char>(max_z);
            if (min_z == max_z)
            {
                task.yyi = static_cast<char>(min_y);
                task.yyy = static_cast<char>(max_y);
            }
            else
            {
                task.yyi = 0;
                task.yyy = 3;
            }
        }
        else
        {
            task.zzi = 0;
            task.zzz = 3;
            task.yyi = 0;
            task.yyy = 3;
        }
        task.paired_bounds = packSmsTaskBounds(
            task.xxi, task.xxx, task.yyi,
            task.yyy, task.zzi, task.zzz);
        block_tasks[task_begin + local_task] = task;
    }
}
__global__
void judgeTask(BlockTask *block_tasks, const int *num_block)
{
    const int pair_index =
        static_cast<int>(threadIdx.x)
        + static_cast<int>(blockDim.x) * static_cast<int>(blockIdx.x);
    const int first_index = pair_index << 1;
    const int task_count = __ldg(num_block);
    if (first_index >= task_count) return;

    const int second_index = first_index + 1;
    if (second_index >= task_count)
    {
        // Keep the historical odd-tail classification. Copy all bounds too:
        // host diagnostics inspect the padded descriptor even for partial pairs.
        block_tasks[first_index].isSame = 1;
        block_tasks[second_index] = block_tasks[first_index];
        block_tasks[second_index].p_offset += kSmsTaskParticles;
        return;
    }

    if (block_tasks[first_index].cellid !=
        block_tasks[second_index].cellid)
    {
        block_tasks[first_index].isSame = 0;
        block_tasks[second_index].isSame = 0;
        return;
    }

    block_tasks[first_index].isSame = 1;
    block_tasks[second_index].isSame = 1;
    int paired_min_z = block_tasks[first_index].zzi;
    int paired_max_z = block_tasks[first_index].zzz;
    if (block_tasks[first_index].xxi ==
        block_tasks[second_index].xxx)
    {
        paired_max_z = block_tasks[second_index].zzz;
    }
    else
    {
        paired_min_z = 0;
        paired_max_z = 3;
    }
    block_tasks[first_index].paired_bounds = packSmsTaskBounds(
        block_tasks[first_index].xxi,
        block_tasks[second_index].xxx,
        block_tasks[first_index].yyi,
        block_tasks[first_index].yyy,
        paired_min_z, paired_max_z);
}

__global__
void padIndependentSmsTasks(BlockTask *block_tasks,
                            const int *device_task_count)
{
    const int task_count = __ldg(device_task_count);
    if (task_count <= 0 || (task_count & 1) == 0) return;
    block_tasks[task_count] = block_tasks[task_count - 1];
    block_tasks[task_count].p_offset += kSmsTaskParticles;
}

#if GSPH_USE_REGISTER_SMS
// Face-connected 3D Hilbert Hamiltonian path over the 4x4x4 micro-cell grid
// ((mx << 4) | (mz << 2) | my). Every step has Manhattan distance 1 and every
// aligned 8-entry block is an exact 2x2x2 spatial octant. Grouping SMS warp
// lanes along this curve shrinks each 32-particle warp AABB while keeping all
// particles inside each micro-cell contiguous for coalesced global loads/stores,
// without altering physical storage or neighbor accumulation order (0-ULP).
__constant__ unsigned char kHilbert64[64] = {
    0x00, 0x10, 0x14, 0x04, 0x05, 0x15, 0x11, 0x01,
    0x02, 0x12, 0x13, 0x03, 0x07, 0x17, 0x16, 0x06,
    0x0a, 0x0b, 0x0f, 0x0e, 0x1e, 0x1f, 0x1b, 0x1a,
    0x19, 0x09, 0x08, 0x18, 0x1c, 0x0c, 0x0d, 0x1d,
    0x2d, 0x3d, 0x3c, 0x2c, 0x28, 0x38, 0x39, 0x29,
    0x2a, 0x2b, 0x2f, 0x2e, 0x3e, 0x3f, 0x3b, 0x3a,
    0x36, 0x26, 0x27, 0x37, 0x33, 0x23, 0x22, 0x32,
    0x31, 0x21, 0x25, 0x35, 0x34, 0x24, 0x20, 0x30
};

__device__ __forceinline__ int hilbertParticle(
    const int *prefix, const int *source, int index)
{
    int lo = 0;
    #pragma unroll
    for (int step = 32; step > 0; step >>= 1)
        if (prefix[lo + step] <= index) lo += step;
    return source[lo] + (index - prefix[lo]);
}

#if __CUDA_ARCH__ >= 800
// Refine two neighboring Hilbert tasks by one balanced longest-axis KD cut.
// Fixed-point coordinates are used only for grouping. Particle storage and
// the order of all contributions to density and force remain unchanged.
__device__ __forceinline__ int kdCoordinate(float value, float scale)
{
    // Clamp transient overshoots before integer conversion. A valid grid axis
    // has at most 16384 coarse cells, with 256 bins per cell for this test.
    return __float2int_rn(fminf(fmaxf(value * scale, 0.0f), 4194304.0f));
}

__device__ __forceinline__ int3 kdPoint(const float4 &p, float scale)
{
    return make_int3(kdCoordinate(p.x, scale),
                     kdCoordinate(p.y, scale),
                     kdCoordinate(p.z, scale));
}

__device__ __forceinline__ int kdSpan(int p, int q, bool lo_p, bool lo_q)
{
    constexpr int inf = 0x3fffffff;
    const int min0 = __reduce_min_sync(kFullWarpMask, min(lo_p ? p : inf, lo_q ? q : inf));
    const int max0 = __reduce_max_sync(kFullWarpMask, max(lo_p ? p : -inf, lo_q ? q : -inf));
    const int min1 = __reduce_min_sync(kFullWarpMask, min(lo_p ? inf : p, lo_q ? inf : q));
    const int max1 = __reduce_max_sync(kFullWarpMask, max(lo_p ? -inf : p, lo_q ? -inf : q));
    return (max0 - min0) + (max1 - min1);
}

__device__ __forceinline__ void kdSplit(int lane, int a, int b,
                                       const float4 *positions, float scale, int *out)
{
    const int3 p = kdPoint(__ldg(positions + a), scale);
    const int3 q = kdPoint(__ldg(positions + b), scale);
    const int minx = __reduce_min_sync(kFullWarpMask, min(p.x, q.x));
    const int miny = __reduce_min_sync(kFullWarpMask, min(p.y, q.y));
    const int minz = __reduce_min_sync(kFullWarpMask, min(p.z, q.z));
    const int dx = __reduce_max_sync(kFullWarpMask, max(p.x, q.x)) - minx;
    const int dy = __reduce_max_sync(kFullWarpMask, max(p.y, q.y)) - miny;
    const int dz = __reduce_max_sync(kFullWarpMask, max(p.z, q.z)) - minz;
    const int axis = dx >= max(dy, dz) ? 0 : (dy >= dz ? 1 : 2);
    const int origin = axis == 0 ? minx : (axis == 1 ? miny : minz);
    const int x = min(255, (axis == 0 ? p.x : (axis == 1 ? p.y : p.z)) - origin);
    const int y = min(255, (axis == 0 ? q.x : (axis == 1 ? q.y : q.z)) - origin);

    // Locate the 32nd order statistic in eight warp-wide ballots per half.
    int pivot = 0;
    #pragma unroll
    for (int bit = 128; bit != 0; bit >>= 1)
    {
        const int threshold = pivot | bit;
        const int n = __popc(__ballot_sync(kFullWarpMask, x < threshold))
                    + __popc(__ballot_sync(kFullWarpMask, y < threshold));
        if (n < 32) pivot = threshold;
    }
    // Break ties by original Hilbert lane order across the two warps.
    const int smaller = __popc(__ballot_sync(kFullWarpMask, x < pivot))
                      + __popc(__ballot_sync(kFullWarpMask, y < pivot));
    const unsigned int ties0 = __ballot_sync(kFullWarpMask, x == pivot);
    const unsigned int ties1 = __ballot_sync(kFullWarpMask, y == pivot);
    const unsigned int lower = (1u << lane) - 1;
    const bool left0 = x < pivot ||
        (x == pivot && smaller + __popc(ties0 & lower) < 32);
    const bool left1 = y < pivot ||
        (y == pivot && smaller + __popc(ties0) + __popc(ties1 & lower) < 32);
    const unsigned int mask0 = __ballot_sync(kFullWarpMask, left0);
    const unsigned int mask1 = __ballot_sync(kFullWarpMask, left1);
    if (mask0 != 0 && mask1 != 0)
    {
        const int before = kdSpan(p.x, q.x, true, false) +
            kdSpan(p.y, q.y, true, false) + kdSpan(p.z, q.z, true, false);
        const int after = kdSpan(p.x, q.x, left0, left1) +
            kdSpan(p.y, q.y, left0, left1) + kdSpan(p.z, q.z, left0, left1);
        // Avoid scattering the original self loads unless the combined
        // bounding boxes shrink. The two stable partitions each have 32 items.
        if (after < before)
        {
            const int off0 = __popc(mask0 & lower);
            const int off1 = __popc(mask0) + __popc(mask1 & lower);
            out[left0 ? off0 : 32 + lane - off0] = a;
            out[left1 ? off1 : 64 + lane - off1] = b;
            return;
        }
    }
    out[lane] = a;
    out[lane + 32] = b;
}
#endif

__global__
void knBuildHilbertSmsIndices(
    const int *__restrict__ micro_cell_offsets,
    const int *__restrict__ cell_offsets,
    const int *__restrict__ cell_particle_counts,
    const int *__restrict__ cell_task_counts,
    const int *__restrict__ cell_task_offsets,
    const int *__restrict__ active_sms_cells,
    const int *__restrict__ active_sms_cell_count,
    int *__restrict__ sms_self_indices,
    const float4 *__restrict__ positions, float inv_cell_size)
{
    constexpr int kWarpsPerBlock = 4;
    __shared__ int s_raw_begin[kWarpsPerBlock][65];
    __shared__ int s_hilbert_src[kWarpsPerBlock][64];
    __shared__ int s_hilbert_prefix[kWarpsPerBlock][65];

    const int active_count = __ldg(active_sms_cell_count);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp =
        static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    const int total_warps =
        static_cast<int>(gridDim.x) * kWarpsPerBlock;

    const int sub0 = static_cast<int>(kHilbert64[lane]);
    const int sub1 = static_cast<int>(kHilbert64[32 + lane]);

    for (int active_idx = global_warp;
         active_idx < active_count;
         active_idx += total_warps)
    {
        const int cell_id = __ldg(&active_sms_cells[active_idx]);
        const int task_count = __ldg(&cell_task_counts[cell_id]);
        const int cell_begin = __ldg(&cell_offsets[cell_id]);
        const int raw_particle_count = __ldg(&cell_particle_counts[cell_id]);
        const int particle_count =
            min(raw_particle_count, task_count * kSmsTaskParticles);
        if (particle_count <= 0) continue;

        const int sms_end = cell_begin + particle_count;
        const int mc_base = cell_id << 6;
        s_raw_begin[warp_id][lane] =
            min(__ldg(&micro_cell_offsets[mc_base + lane]), sms_end);
        s_raw_begin[warp_id][32 + lane] =
            min(__ldg(&micro_cell_offsets[mc_base + kSmsTaskParticles + lane]), sms_end);
        if (lane == 0)
        {
            s_raw_begin[warp_id][64] = sms_end;
        }
        __syncwarp(kFullWarpMask);

        const int b0 = s_raw_begin[warp_id][sub0];
        const int c0 = s_raw_begin[warp_id][sub0 + 1] - b0;
        const int b1 = s_raw_begin[warp_id][sub1];
        const int c1 = s_raw_begin[warp_id][sub1 + 1] - b1;
        s_hilbert_src[warp_id][lane] = b0;
        s_hilbert_src[warp_id][32 + lane] = b1;

        int p0 = c0;
        int p1 = c1;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1)
        {
            const int n0 = __shfl_up_sync(kFullWarpMask, p0, offset);
            const int n1 = __shfl_up_sync(kFullWarpMask, p1, offset);
            if (lane >= offset)
            {
                p0 += n0;
                p1 += n1;
            }
        }
        const int half_total = __shfl_sync(kFullWarpMask, p0, 31);
        if (lane == 0)
        {
            s_hilbert_prefix[warp_id][0] = 0;
        }
        s_hilbert_prefix[warp_id][lane + 1] = p0;
        s_hilbert_prefix[warp_id][33 + lane] = half_total + p1;
        __syncwarp(kFullWarpMask);

        const int *prefix = s_hilbert_prefix[warp_id];
        const int *source = s_hilbert_src[warp_id];
        int base = 0;
#if __CUDA_ARCH__ >= 800
        // Only repartition globally aligned pairs from this cell. Leave the
        // leading odd task and the tail alone so no particle changes task color.
        if ((__ldg(&cell_task_offsets[cell_id]) & 1) != 0)
        {
            if (lane < particle_count)
                sms_self_indices[cell_begin + lane] = hilbertParticle(prefix, source, lane);
            base = kSmsTaskParticles;
        }
        for (; base + kSmsBlockThreads <= particle_count; base += kSmsBlockThreads)
        {
            const int a = hilbertParticle(prefix, source, base + lane);
            const int b = hilbertParticle(prefix, source, base + 32 + lane);
            kdSplit(lane, a, b, positions, 256.0f * inv_cell_size,
                    sms_self_indices + cell_begin + base);
        }
#endif
        for (int out_i = base + lane; out_i < particle_count; out_i += 32)
        {
            sms_self_indices[cell_begin + out_i] = hilbertParticle(prefix, source, out_i);
        }
        __syncwarp(kFullWarpMask);
    }
}
#endif

void Arrangement::arrangeSmsTasks(
    const int *micro_cell_offsets, const int *cell_offsets,
    const int *cell_particle_counts, BlockTask *tasks,
    const int *cell_task_counts, const int *cell_task_offsets)
{
    constexpr int thread_count = 128;
    const int block_count = ceil_int(numc_, thread_count);

    knArrangeSmsTasks<<<block_count, thread_count>>>(
        micro_cell_offsets, cell_offsets, cell_particle_counts, tasks,
        d_hybrid_counts_, d_index_,
        d_active_sms_cells_, cell_task_counts, cell_task_offsets,
        numc_, grid_size_);

#if !HYBRID_DEVICE_GRID_SIZING
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        h_hybrid_counts_pinned_, d_hybrid_counts_, kReadbackInts * sizeof(int),
        cudaMemcpyDeviceToHost, 0));
    CUDA_SAFE_CALL(cudaEventRecord(counts_ready_event_, 0));
#endif

#if GSPH_ENABLE_HISTORICAL_ISSAME
    // Enqueue judgeTask and Hilbert index generation before synchronizing on
    // counts_ready_event_, so the GPU executes both in parallel with PCIe D2H
    // and host thread wakeup instead of stalling the stream.
    const int pair_bound = ceil_int(smsTaskUpperBound(), kSmsTasksPerBlock);
    judgeTask<<<ceil_int(pair_bound, thread_count), thread_count>>>(
        tasks, d_num_cta_);
#else
    padIndependentSmsTasks<<<1, 1>>>(tasks, d_num_cta_);
#endif

#if GSPH_USE_REGISTER_SMS
    constexpr int kHilbertMaxBlocks = 1024;
    const int max_needed_blocks = ceil_int(static_cast<int>(numc_), 4);
    const int hilbert_blocks =
        max_needed_blocks < kHilbertMaxBlocks ? max_needed_blocks : kHilbertMaxBlocks;
    if (hilbert_blocks > 0)
    {
        knBuildHilbertSmsIndices<<<hilbert_blocks, 128>>>(
            micro_cell_offsets, cell_offsets, cell_particle_counts,
            cell_task_counts, cell_task_offsets, d_active_sms_cells_, d_num_sms_cells_,
            d_index_alt_, buff_list_.get_buff_list().position_d, inv_cell_size_);
    }
#endif

#if !HYBRID_DEVICE_GRID_SIZING
    CUDA_SAFE_CALL(cudaEventSynchronize(counts_ready_event_));
    middle_value_ = *h_middle_value_pinned_;
    h_num_cta_ = *h_num_cta_pinned_;
#endif
}

void Arrangement::arrangeBlockTasksFixed(BlockTask* d_task_array, int* d_cta_reqs, int* d_task_array_offset, int cta_size) {
    int num_thread = 128;
    int num_block = ceil_int(numc_, num_thread);

    knArrangeTasksFixed << <num_block, num_thread >> >(d_task_array, d_num_cta_, d_cta_reqs, d_task_array_offset, grid_size_, cta_size, numc_);

    CUDA_SAFE_CALL(cudaMemcpyAsync(h_num_cta_pinned_, d_num_cta_, sizeof(int), cudaMemcpyDeviceToHost, 0));
    CUDA_SAFE_CALL(cudaStreamSynchronize(0));
    h_num_cta_ = *h_num_cta_pinned_;

	judgeTask << <ceil_int(ceil_int(h_num_cta_, kSmsTasksPerBlock), num_thread), num_thread >> >(d_task_array, d_num_cta_);

	//BlockTask *h_task = new BlockTask[h_num_cta_[0]];
	//std::ofstream outt("hkhkhkhkhkhkhkhkhkhkhkhkhkhkhkhkhkhkhkhkhk.txt");
	//CUDA_SAFE_CALL(cudaMemcpy(h_task, d_task_array, h_num_cta_[0] * sizeof(BlockTask), cudaMemcpyDeviceToHost));
	//for (int i = 0; i < h_num_cta_[0]; i++){
	//	if (i % 2 == 0){
	//		if (h_task[i].isSame != h_task[i + 1].isSame)
	//			outt << 404 << std::endl;
	//		//outt << h_task[i].cell_pos.x << "     " << h_task[i].cell_pos.y << "     " << h_task[i].cell_pos.z << "     " << h_task[i].isSame << "     " << h_task[i].p_offset << std::endl;
	//	}
	//}
//	std::cout << "asdfasdf";

}
void Arrangement::assignTasksFixedCTA() {
    ensureLegacyBuffersAllocated();
    int num_thread = 128;
    int num_block = ceil_int(nump_, num_thread);
    int num_blockc = ceil_int(numc_ + 1, num_thread);

    clean_data << <num_blockc, num_thread >> >(d_cell_nump_, numc_);
    CountingSort_Cell_Sum << <num_block, num_thread >> >(d_p_offset_, d_hash_, d_cell_nump_, nump_, buff_list_.get_buff_list().position_d, inv_cell_size_, grid_size_);
    cudaMemcpy(d_cell_offset_ + 1, d_cell_nump_, sizeof(int) * numc_, cudaMemcpyDeviceToDevice);
    CountingSort_Offest_P(num_blockc, num_thread, d_cell_offset_, numc_ + 1);
    CountingSort_Result << <num_block, num_thread >> >(d_p_offset_p, d_p_offset_, d_hash_, hashp, d_cell_offset_, nump_, buff_list_.get_buff_list(), buff_temp_.get_buff_list());

    //copy_data << <num_block, num_thread >> >(d_hash_, d_index_, hashp, indexp, nump_);
    //cudaMemcpy(d_hash_, hashp, sizeof(int) * nump_, cudaMemcpyDeviceToDevice);

    int *p = d_hash_;
    d_hash_ = hashp;
    hashp = p;
    buff_list_.swapObj(buff_temp_);


    knCalculateRequiredCTAs << <num_blockc, num_thread >> >(d_task_array_offset_32_, d_block_reqs_, d_cell_nump_, 32, numc_);
    CountingSort_Offest_P(num_blockc, num_thread, d_task_array_offset_32_, numc_ + 1);
//        prescanArrayRecursiveInt(d_task_array_offset_32_, d_block_reqs_, numc_, 0);
    knArrangeTasksFixed << <num_blockc, num_thread >> >(d_block_task_, d_num_cta_, d_block_reqs_, d_task_array_offset_32_, grid_size_, 32, numc_);

    CUDA_SAFE_CALL(cudaMemcpyAsync(h_num_cta_pinned_, d_num_cta_, sizeof(int), cudaMemcpyDeviceToHost, 0));
    CUDA_SAFE_CALL(cudaStreamSynchronize(0));
    h_num_cta_ = *h_num_cta_pinned_;
	judgeTask << <ceil_int(ceil_int(h_num_cta_, kSmsTasksPerBlock), num_thread), num_thread >> >(d_block_task_, d_num_cta_);
}












void Arrangement::arrangeSMSMode()
{
    ensureLegacyBuffersAllocated();
    //cudaEvent_t start, end;
    //CUDA_SAFE_CALL(cudaEventCreate(&start));
    //CUDA_SAFE_CALL(cudaEventCreate(&end));
    //CUDA_SAFE_CALL(cudaEventRecord(start));

    calculateHash();
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    //sortIndexByHash();
    CountingSortCUDA();
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    reindexParticles();  // reorder particles after sorting; add temperature/other per-particle attributes here if needed
	// especially properties needed in the next time step, e.g. temperature

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    findCellRange();
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());

    gpu_model::calculateBlockRequirementSMSMode(d_block_reqs_, d_start_index_, d_end_index_, 32, numc_);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    prescanArrayRecursiveInt(d_breqs_offset_, d_block_reqs_, numc_, 0);
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    arrangeBlockTasks();
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());

    buff_list_.swapObj(buff_temp_);

    //CUDA_SAFE_CALL(cudaEventRecord(end));
    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    //float time;
    //CUDA_SAFE_CALL(cudaEventElapsedTime(&time, start, end));
    //std::cout << "gpu model time: " << time << "ms" << std::endl;
    //CUDA_SAFE_CALL(cudaEventDestroy(start));
    //CUDA_SAFE_CALL(cudaEventDestroy(end));

  //  return 0;
}

void Arrangement::countNum()
{

    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);
    //CUDA_SAFE_CALL(cudaMemset(cell_num_, 0x00000000, numc_ * sizeof(int)));
    countCellNum << <num_block, num_thread >> >(d_hash_, buff_list_.get_buff_list().position_d, inv_cell_size_, grid_size_, cell_num_, nump_);
    //countCellNum << <num_block, num_thread >> >(d_hash_, cell_num_, nump_, buff_list_.get_buff_list().position, inv_cell_size_, grid_size_);
}


int xixi = 0;
void Arrangement::CountingSort_O()
{
    ensureLegacyBuffersAllocated();



    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);
    int num_blockc = ceil_int(numc_ + 1, num_thread);

    clean_data << <num_blockc, num_thread >> >(d_cell_nump_, numc_);

    CountingSort_Cell_Sum << <num_block, num_thread >> >(d_p_offset_, d_hash_, d_cell_nump_, nump_, buff_list_.get_buff_list().position_d, inv_cell_size_, grid_size_);

    cudaMemcpy(d_cell_offset_ + 1, d_cell_nump_, sizeof(int) * numc_, cudaMemcpyDeviceToDevice);
    CountingSort_Offest_P(num_blockc, num_thread, d_cell_offset_, numc_ + 1);








  //  xixi++;
   








    CountingSort_Result << <num_block, num_thread >> >(d_p_offset_p, d_p_offset_, d_hash_, hashp, d_cell_offset_, nump_, buff_list_.get_buff_list(), buff_temp_.get_buff_list());



	//std::ofstream out("xixixixixixixixixixixixixi.txt");


	//int *cellnum = new int[numc_];
	//int *celloff = new int[numc_];
	//cudaMemcpy(celloff, d_cell_offset_, numc_*sizeof(int), cudaMemcpyDeviceToHost);
	//cudaMemcpy(cellnum, d_cell_nump_, numc_*sizeof(int), cudaMemcpyDeviceToHost);

	//for (int i = 0; i < numc_; i++){
	//	out << cellnum[i] << "   " << celloff[i] << std::endl;
	//}





	//copy_data << <num_block, num_thread >> >(d_hash_, d_index_, hashp, indexp, nump_);
	//cudaMemcpy(d_hash_, hashp, sizeof(int) * nump_, cudaMemcpyDeviceToDevice);




    //copy_data << <num_block, num_thread >> >(d_hash_, d_index_, hashp, indexp, nump_);
    //cudaMemcpy(d_hash_, hashp, sizeof(int) * nump_, cudaMemcpyDeviceToDevice);

    int *p = d_hash_;
    d_hash_ = hashp;
    hashp = p;
    buff_list_.swapObj(buff_temp_);









 /*   int nc = nump_;
    std::ofstream out("xixixixixixixixixixixixixi.txt");
    int *cof = new int[nc];
    int *cnp = new int[nc];

    int *cnmb = new int[numc_];

    int *brq = new int[numc_];
    cudaMemcpy(cof, d_p_offset_p, nc*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnmb, d_cell_nump_, numc_*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnp, d_hash_, nc*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(brq, d_block_reqs_, numc_*sizeof(int), cudaMemcpyDeviceToHost);
    for (int i = 0; i < nc; i++){
        out << cof[i] << "      " << cnp[i] << "     ";// << brq[cnp[i]] << std::endl;//;
        if (cnp[i] >= numc_){
            out << cnmb[cnp[i] - numc_] << "    " << brq[cnp[i] - numc_] << std::endl;
            //     out <<brq[cnp[i] - numc_] << std::endl;
        }
        else{
            out << cnmb[cnp[i]] << "    " << brq[cnp[i]] << std::endl;
            //         out << brq[cnp[i]] << std::endl;
        }
    }
    for (int i = 0; i < numc_; i++){
        //           out << brq[i] << std::endl;
    }
    std::cout << "---------------- ";*/














}

__global__ void CountingSort_Result_M(
    const uint2 *__restrict__ sort_pairs,
    const int *__restrict__ cell_offset,
    int num, ParticleBufferList old_data, ParticleBufferList new_data)
{
    const int source_index =
        static_cast<int>(blockDim.x) * static_cast<int>(blockIdx.x)
        + static_cast<int>(threadIdx.x);
    if (source_index >= num) return;

    const uint2 key_off = __ldcs(&sort_pairs[source_index]);
    const int destination_index =
        __ldg(&cell_offset[key_off.x]) + static_cast<int>(key_off.y);

    // Keep sorted position_d L2-resident because the density pass consumes it
    // immediately; stream dead old buffers and deferred velocity buffers (.cs)
    // so they do not evict position_d or d_cell_offset_M from the L2 cache.
    new_data.position_d[destination_index] =
        __ldcs(&old_data.position_d[source_index]);

    const float *__restrict__ src_vel =
        reinterpret_cast<const float *>(&old_data.velocity[source_index]);
    float *__restrict__ dst_vel =
        reinterpret_cast<float *>(&new_data.velocity[destination_index]);
    const float vx = __ldcs(&src_vel[0]);
    const float vy = __ldcs(&src_vel[1]);
    const float vz = __ldcs(&src_vel[2]);
    __stcs(&dst_vel[0], vx);
    __stcs(&dst_vel[1], vy);
    __stcs(&dst_vel[2], vz);

    __stcs(&new_data.evaluated_velocity[destination_index],
           __ldcs(&old_data.evaluated_velocity[source_index]));
}

__global__ void CountingSort_Cell_SumM(
    uint2 *__restrict__ sort_pairs,
    int *__restrict__ cell_numbers,
    int iSize,
    const float4 *__restrict__ position,
    float inv_cell_size, SearchGrid search, int *hybrid_counts)
{
    const int x_id =
        static_cast<int>(blockDim.x) * static_cast<int>(blockIdx.x)
        + static_cast<int>(threadIdx.x);
#if GSPH_ADAPTIVE_GRID && !HYBRID_DEVICE_GRID_SIZING
    // The first CTA exists even for one particle. Only the subsequent
    // coarse-cell kernel consumes these slots.
    if (x_id < kBoundSlots) hybrid_counts[kReadbackInts + x_id] = 0;
#endif
    if (x_id >= iSize) return;

    const int hid = microCellIndex(
        search.microCell(__ldg(&position[x_id]), inv_cell_size), search.size);
    const unsigned int active_mask = __activemask();
    const unsigned int peer_mask = __match_any_sync(active_mask, hid);
    const int leader = __ffs(peer_mask) - 1;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int base_offset = 0;
    if (lane == leader)
    {
        base_offset = atomicAdd(&cell_numbers[hid], __popc(peer_mask));
    }
    base_offset = __shfl_sync(peer_mask, base_offset, leader);
    unsigned int lanemask_lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));
    const int offset = base_offset + __popc(peer_mask & lanemask_lt);

    sort_pairs[x_id] = make_uint2(
        static_cast<unsigned int>(hid),
        static_cast<unsigned int>(offset));
}

__global__ void calculate_cell_info(int *cell_Numx, int *cell_Offset, int *cell_Offset_M, int numc)
{
    const int id =
        static_cast<int>(blockDim.x) * static_cast<int>(blockIdx.x)
        + static_cast<int>(threadIdx.x);
    if (id < numc)
    {
        const int idi = (id << 6);
        const int begin = __ldg(&cell_Offset_M[idi]);
        cell_Numx[id] = __ldg(&cell_Offset_M[idi + 64]) - begin;
        cell_Offset[id] = begin;
    }
}

void Arrangement::sortParticlesMicroGrid()
{
    // Standalone sorts have no task readback to validate a cached window.
    origin_ = {};
    grid_size_ = world_grid_size_;
    numc_ = checkedCellCount(grid_size_);
    sortCurrentGrid();
}

void Arrangement::sortCurrentGrid()
{
    reserveCells(numc_);
    constexpr int num_thread = 256;
#if GSPH_ADAPTIVE_GRID
    static_assert(num_thread >= kBoundSlots);
#endif
    const int num_block = ceil_int(static_cast<int>(nump_), num_thread);
    const int numCN = static_cast<int>(numc_) << 6;

    CUDA_SAFE_CALL(cudaMemsetAsync(
        d_cell_offset_M, 0x00, sizeof(int) * (numCN + 1), 0));
    CountingSort_Cell_SumM<<<num_block, num_thread>>>(
        d_sort_pairs_, d_cell_offset_M, static_cast<int>(nump_),
        buff_list_.get_buff_list().position_d,
        inv_cell_size_, searchGrid(), d_hybrid_counts_);

    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(
        d_cub_temp_, cub_temp_bytes_,
        d_cell_offset_M, d_cell_offset_M, numCN + 1));

    CountingSort_Result_M<<<num_block, num_thread>>>(
        d_sort_pairs_, d_cell_offset_M, static_cast<int>(nump_),
        buff_list_.get_buff_list(), buff_temp_.get_buff_list());

    buff_list_.swapObj(buff_temp_);
}

void Arrangement::CountingSort_O_M()
{
    constexpr int num_thread = 256;
    sortParticlesMicroGrid();
    calculate_cell_info<<<ceil_int(static_cast<int>(numc_), num_thread), num_thread>>>(
        d_cell_nump_, d_cell_offset_, d_cell_offset_M, static_cast<int>(numc_));
}

void Arrangement::CountingSortCUDA_Two9()
{
    ensureLegacyBuffersAllocated();
    int numCell = numc_ << 1;
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);
    int num_blockc = ceil_int(numCell, num_thread);
    clean_data << <num_blockc, num_thread >> >(cell_num_two, numCell);
    CountingSort_Cell_Sum_two << <num_block, num_thread >> >(d_p_offset_p, d_hash_, cell_num_two, nump_, d_block_reqs_, numc_);

 //   cudaDeviceSynchronize();

 //   xixi++;
/*    if (xixi == -1){
        int nc = nump_;
        std::ofstream out("xixixixixixixixixixixixixi.txt");
        int *cof = new int[nc];
        int *cnp = new int[nc];

        int *cnmb = new int[numc_];

        int *brq = new int[numc_];
        cudaMemcpy(cof, d_p_offset_p, nc*sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(cnmb, d_cell_nump_, numc_*sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(cnp, d_hash_, nc*sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(brq, d_block_reqs_, numc_*sizeof(int), cudaMemcpyDeviceToHost);
        for (int i = 0; i < nc; i++){
            out << cof[i] << "      " << cnp[i] << "     ";// << brq[cnp[i]] << std::endl;//;
            if (cnp[i] >= numc_){
                out << cnmb[cnp[i] - numc_]<<"    "<<brq[cnp[i] - numc_] << std::endl;
           //     out <<brq[cnp[i] - numc_] << std::endl;
            }
            else{
                out << cnmb[cnp[i]] << "    " << brq[cnp[i]] << std::endl;
       //         out << brq[cnp[i]] << std::endl;
            }
        }
        for (int i = 0; i < numc_; i++){
 //           out << brq[i] << std::endl;
        }
        std::cout << "---------------- ";
    }*/










    cub::DeviceScan::InclusiveSum(d_cub_temp_, cub_temp_bytes_,
                                  cell_num_two, cell_num_two, numCell);
    CountingSort_Result_two9 << <num_block, num_thread >> >(d_p_offset_p, d_hash_, hashp, cell_num_two, d_index_, nump_);
    unsigned int shared_mem_size = (num_thread + 1) * sizeof(int);
    CUDA_SAFE_CALL(cudaMemsetAsync(d_middle_value_, 0xFF, sizeof(int), 0));
    knFindHybridModeMiddleValue << <num_block, num_thread, shared_mem_size >> >(numc_, d_middle_value_, hashp, nump_);
        CUDA_SAFE_CALL(cudaMemcpyAsync(h_middle_value_pinned_, d_middle_value_, sizeof(int), cudaMemcpyDeviceToHost, 0));
    CUDA_SAFE_CALL(cudaStreamSynchronize(0));
    middle_value_ = *h_middle_value_pinned_;
}

void Arrangement::CountingSortCUDA_Two9_M()
{
    constexpr int thread_count = 128;
    const int block_count = ceil_int(static_cast<int>(numc_), thread_count);
    CUDA_SAFE_CALL(cudaMemsetAsync(d_middle_value_, 0, sizeof(int), 0));
    knCompactTraParticles<<<block_count, thread_count>>>(
        d_cell_offset_, d_cell_nump_, d_block_reqs_,
        d_middle_value_, d_index_, static_cast<int>(numc_));
}

int Arrangement::arrangeHybridMode9(){
    ensureLegacyBuffersAllocated();
    CountingSort_O();
    gpu_model::calculateBlockRequirementHybridMode(
        d_cell_nump_, d_block_reqs_, grid_size_);
    CountingSortCUDA_Two9();
    prescanArrayRecursiveInt(d_task_array_offset_32_, d_block_reqs_, numc_, 0);
    arrangeBlockTasksFixed(d_block_task_, d_block_reqs_, d_task_array_offset_32_, 32);
    return (middle_value_ > nump_ || middle_value_ < 0) ? nump_ : middle_value_;
}
void Arrangement::arrangeHybridFrame()
{
    if (nump_ == 0)
    {
        middle_value_ = 0;
        h_num_cta_ = 0;
        return;
    }

#if GSPH_ADAPTIVE_GRID
    // Normally use the last frame's measured extent. Device-sized launches
    // have no task-count readback, so they measure the current input directly.
    const bool measured = !next_grid_.size.x || HYBRID_DEVICE_GRID_SIZING;
    if (measured) measureGrid();
    selectGrid(next_grid_);
#endif
    buildHybridGrid();
#if GSPH_ADAPTIVE_GRID && !HYBRID_DEVICE_GRID_SIZING
    if (!measured && touchesInteriorEdge())
    {
        // Scatter preserved the input in the alternate buffer. Undo its
        // swap and redo the sort from exact current bounds before physics.
        // All reads of the discarded result are on the same stream.
        buff_list_.swapObj(buff_temp_);
        ++grid_retries_;
        measureGrid();
        selectGrid(next_grid_);
        buildHybridGrid();
    }
    next_grid_ = occupiedWindow();
#endif
}

void Arrangement::buildHybridGrid()
{
    sortCurrentGrid();
    constexpr int kCoarseThreads = 256;
    knBuildCoarseCellsAndBlockReqs<<<
        ceil_int(static_cast<int>(numc_), kCoarseThreads), kCoarseThreads>>>(
        d_cell_offset_M, d_cell_nump_, d_cell_offset_,
        d_block_reqs_, d_hybrid_counts_, grid_size_);

    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(
        d_cub_temp_, cub_temp_bytes_,
        d_block_reqs_, d_task_array_offset_32_, numc_));

    arrangeSmsTasks(
        d_cell_offset_M, d_cell_offset_, d_cell_nump_, d_block_task_,
        d_block_reqs_, d_task_array_offset_32_);
}
int Arrangement::arrangeHybridMode(){
    ensureLegacyBuffersAllocated();
    //calculateHash();
    //CountingSort_O();






    //CountingSortCUDA();
    countNum();
    //findCellRange();
    gpu_model::calculateBlockRequirementHybridMode(
        cell_num_, d_block_reqs_, grid_size_);

    // sort particles
    //calculateHashWithBlockReq();
    //sortIndexByHash();
    CountingSortCUDA_Two();
    

//    std::cout << xixi << "----------OOOOOOOOOOOOOOOOOO" << std::endl;

    //reindexParticles();
    // get block tasks
    //findCellRangeAndHybridModeMiddleValue();
    //prescanArrayRecursiveInt(d_breqs_offset_, d_block_reqs_, numc_, 0);
    //arrangeBlockTasks();
    //CUDA_SAFE_CALL(cudaEventRecord(end));
    //CUDA_SAFE_CALL(cudaMemcpyAsync(h_middle_value_pinned_, d_middle_value_, sizeof(int), cudaMemcpyDeviceToHost, 0));
    //buff_list_.swapObj(buff_temp_);

    //CUDA_SAFE_CALL(cudaDeviceSynchronize());
    //float time;
    //CUDA_SAFE_CALL(cudaEventElapsedTime(&time, start, end));
    //std::cout << "gpu model time: " << time << "ms" << std::endl;
    //CUDA_SAFE_CALL(cudaEventDestroy(start));
    //CUDA_SAFE_CALL(cudaEventDestroy(end));

    prescanArrayRecursiveInt(d_task_array_offset_32_, d_block_reqs_, numc_, 0);




    /*unsigned int nc = numc_;
    std::ofstream out("xixixixixixixixixixixixixi.txt");
    int *ha = new int[nump_];
    int *cof = new int[nc];
    int *cnp = new int[nc];
    cudaMemcpy(ha, d_hash_, nump_*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cof, d_cell_nump_, nc*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnp, d_cell_offset_, nc*sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < numc_; i++){
        for (int j = 0; j < d_cell_nump_[i]; j++){
                out << d_cell_offset_[j] << "  " << d_cell_nump_[j];
        }
        out<<std::endl;;
    }
    std::cout << middle_value_;
    std::cout << "---------------- ";*/
    






    arrangeBlockTasksFixed(d_block_task_, d_block_reqs_, d_task_array_offset_32_, 32);
    return (middle_value_ > nump_ || middle_value_ < 0) ? nump_ : middle_value_;
}


int* Arrangement::getDevCellStartIdx()
{
    return d_start_index_;
}

int* Arrangement::getDevCellEndIdx()
{
    return d_end_index_;
}

int Arrangement::smsTaskUpperBound() const
{
    return static_cast<int>(taskBound(nump_, numc_));
}

int Arrangement::getSmsTaskCount() const
{
    return h_num_cta_;
}

SmsTaskPairStats Arrangement::getSmsTaskPairStats() const
{
    SmsTaskPairStats stats;
#if HYBRID_DEVICE_GRID_SIZING
    // Device-sized launches skip the host readback during the timed loop.
    int counts[2];
    CUDA_SAFE_CALL(cudaMemcpy(counts, d_hybrid_counts_, sizeof(counts), cudaMemcpyDeviceToHost));
    stats.tra_particles = counts[0];
    stats.sms_tasks = counts[1];
#else
    stats.tra_particles = middle_value_;
    stats.sms_tasks = h_num_cta_;
#endif
    const int task_count = stats.sms_tasks;
    if (task_count <= 0) return stats;

    const int descriptor_count = task_count + (task_count & 1);
    std::vector<BlockTask> tasks(descriptor_count);
    CUDA_SAFE_CALL(cudaMemcpy(
        tasks.data(), d_block_task_,
        descriptor_count * sizeof(BlockTask), cudaMemcpyDeviceToHost));
    stats.total_pairs = (task_count + 1) / 2;
    for (int task_index = 0; task_index < task_count;
         task_index += kSmsTasksPerBlock)
    {
        const BlockTask &first = tasks[task_index];
        const BlockTask &second = tasks[task_index + 1];
        if (first.isSame != 0)
        {
            ++stats.is_same_pairs;
            const int second_particle_count =
                first.cell_particle_count - second.p_offset;
            if (second_particle_count >= kSmsTaskParticles)
                ++stats.full_is_same_pairs;
            else
                ++stats.partial_is_same_pairs;
            if (first.xxi == second.xxx)
                ++stats.compact_is_same_pairs;
            else
                ++stats.widened_is_same_pairs;
        }
        if (first.cellid == second.cellid) ++stats.same_cell_pairs;
    }
    return stats;
}

const BlockTask *Arrangement::getSmsTasks() const
{
    return d_block_task_;
}

void Arrangement::resetNumParticle(unsigned int nump)
{
#if GSPH_ADAPTIVE_GRID
    next_grid_ = {};
#endif
    nump_ = nump;
    if (nump_ <= nump_capacity_) return;

    freeParticleStorage();
    nump_capacity_ = nump_;
    allocateParticleStorage();

    // Only grow legacy buffers that have already been requested.
    for (int **buffer : {&d_hash_, &hashp, &d_p_offset_, &d_hash_p, &d_p_offset_p})
    {
        if (*buffer)
        {
            CUDA_SAFE_CALL(cudaFree(*buffer));
            CUDA_SAFE_CALL(cudaMalloc(buffer, nump_capacity_ * sizeof(int)));
        }
    }
    if (cell_capacity_) allocateCubTempStorage();
}

void Arrangement::calculateHash()
{
    ensureLegacyBuffersAllocated();
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);

    knCalculateHash<<<num_block, num_thread>>>(d_hash_, d_index_, 
                                               buff_list_.get_buff_list().position_d, 
                                               inv_cell_size_, grid_size_, nump_);
}

void Arrangement::calculateHashWithBlockReq()
{
    ensureLegacyBuffersAllocated();
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);
    knCalculateHashWithBlockReq << <num_block, num_thread >> >(numc_, d_hash_, d_index_, d_block_reqs_, nump_);
}

void Arrangement::sortHash()
{
    if (0 == nump_) return;
    ensureLegacyBuffersAllocated();

    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortKeys(
        d_cub_temp_, cub_temp_bytes_, d_hash_, hashp,
        static_cast<int>(nump_)));
    int *old_keys = d_hash_;
    d_hash_ = hashp;
    hashp = old_keys;
}

void Arrangement::sortIndexByHash()
{
    if (0 == nump_) return;
    ensureLegacyBuffersAllocated();

    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(
        d_cub_temp_, cub_temp_bytes_, d_hash_, hashp,
        d_index_, d_index_alt_, static_cast<int>(nump_)));
    int *old_keys = d_hash_;
    d_hash_ = hashp;
    hashp = old_keys;
    int *old_values = d_index_;
    d_index_ = d_index_alt_;
    d_index_alt_ = old_values;
}

void Arrangement::reindexParticles()
{
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);

    knReindexParticles<<<num_block, num_thread>>>(buff_list_.get_buff_list(), buff_temp_.get_buff_list(), d_index_, nump_);
}

void Arrangement::reindexParticles2()
{

}

void Arrangement::findCellRange()
{
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);

    CUDA_SAFE_CALL(cudaMemset(d_start_index_, 0xffffffff, numc_ * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(d_end_index_, 0x0, numc_ * sizeof(int)));

    unsigned int shared_mem_size = (num_thread + 1) * sizeof(int);

    knFindCellRange<<<num_block, num_thread, shared_mem_size>>>(d_start_index_, 
                                                                d_end_index_, 
                                                                d_hash_, nump_);
}

void Arrangement::findCellRangeAndHybridModeMiddleValue()
{
    int num_thread = 256;
    int num_block = ceil_int(nump_, num_thread);

    CUDA_SAFE_CALL(cudaMemset(d_start_index_, 0xffffffff, numc_ * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(d_end_index_, 0x0, numc_ * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(d_middle_value_, 0xffffffff, sizeof(int)));

    unsigned int shared_mem_size = (num_thread + 1) * sizeof(int);

    knFindCellRangeAndHybridModeMiddleValue << <num_block, num_thread, shared_mem_size >> >
        (numc_, d_start_index_, d_end_index_, d_middle_value_, d_hash_, nump_);
}

void Arrangement::insertParticles()
{

}

void Arrangement::arrangeBlockTasks()
{
    int num_thread = 256;
    int num_block = ceil_int(numc_, num_thread);

//    knArrangeBlockTasks<<<num_block, num_thread>>>(d_block_task_, d_num_block_, d_block_reqs_, d_breqs_offset_, grid_size_, numc_);

    CUDA_SAFE_CALL(cudaMemcpy(&h_num_block_, d_num_block_, sizeof(int), cudaMemcpyDeviceToHost));
}

}
