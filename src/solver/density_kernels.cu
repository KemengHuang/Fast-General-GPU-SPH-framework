// Auto-generated from src/sph_kernel.cu during solver reorganization.

#include "solver/kernel_common.cuh"

// Select the live SMS implementation:
// 0 = legacy shared-memory iterator and neighbor staging
// 1 = register iterator state with warp-local neighbor staging
namespace sph {
__device__
inline void knComputeCellDensitySMS64(const int& isSame, SimDenSharedData128 *sdata, CDAPData *self_data, int read_num)
{
    //   register float total_cell_density = 0;
    int kk = (1-isSame)*(threadIdx.x>>5);
    for (int i = (kk <<5); i < (kk<<5) + read_num; ++i)
    {
        float4 neighbor_position = sdata->getPos(i);
        float dis_2 = distance_square(self_data->pos, neighbor_position);
        if (kDevSysPara.kernel_2 < dis_2 || kFloatSmall > dis_2)
            continue;
        self_data->pos.w += powf_3(kDevSysPara.kernel_2 - dis_2);
    }

    //    return total_cell_density;
}
__device__
inline void knComputeCellDensitySMS(SimDenSharedData *sdata, CDAPData *self_data, int read_num)
{
    register float total_cell_density = 0;
    //  int kk = threadIdx.x / 32;
    for (int i = 0; i < read_num; ++i)
    {
        float4 neighbor_position = sdata->getPos(i);
        float dis_2 = distance_square(self_data->pos, neighbor_position);
        if (kDevSysPara.kernel_2 < dis_2 || kFloatSmall > dis_2)
            continue;
        self_data->pos.w += powf_3(kDevSysPara.kernel_2 - dis_2);
    }

    //   return total_cell_density;
}
// WARNING: dead/broken kernel kept for reference only — cell_id and the shared-memory
// staging calls are commented out, so launching it is undefined behavior.
__global__ //__launch_bounds__(kDefaultNumThreadSMS, kDefulatMinBlocksSMS)
void knComputeDensitySMS(ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task)
{
    BlockTask bt = block_task[blockIdx.x];

	int cell_id;// = CellPos2CellIdx(bt.cell_pos, kDevSysPara.grid_size);

    register int self_idx = cell_offset[cell_id] + bt.p_offset + threadIdx.x; //__mul24(bt.sub_idx, blockDim.x) + threadIdx.x;

    register int temp_cell_end = cell_offset[cell_id] + cell_num[cell_id];


    register float total_density = 0.0f;
    register CDAPData data;

    if (self_idx < temp_cell_end)   // initialize self data
    {
        data.pos = buff_list.position_d[self_idx];
    }
    __shared__ SimDenSharedData sdata;
//    sdata.initialize(cell_offset, cell_num, bt.cell_pos, kDevSysPara.grid_size);
    while (true)
    {
        int r = sdata.read32Data(buff_list);

        if (0 == r) break;  // neighbor cells read complete
        __syncthreads();
        if (self_idx < temp_cell_end)
        {
            knComputeCellDensitySMS(&sdata, &data, r);
        }
    }
    if (self_idx < temp_cell_end)
    {
        data.pos.w *= kDevSysPara.mass * kDevSysPara.poly6_value;
        data.pos.w += kDevSysPara.self_density;
        float stored_density = data.pos.w < kFloatSmall ? kDevSysPara.rest_density : data.pos.w;
        buff_list.position_d[self_idx].w = __fdividef(1.0f, stored_density);  // position_d.w stores 1/density
        buff_list.pressure[self_idx] = (powf_7(__fdividef(data.pos.w, kDevSysPara.rest_density)) - 1) * kDevSysPara.gas_constant;
    }
}
// WARNING: dead/broken kernel kept for reference only — cell_id and the shared-memory
// staging calls are commented out, so launching it is undefined behavior.
__global__ //__launch_bounds__(kDefaultNumThreadSMS, kDefulatMinBlocksSMS)
void knComputeDensitySMS64(ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task)
{
    int t = blockIdx.x;// -bt_offset;
    int n = 2 * t + threadIdx.x / 32;
    BlockTask bt = block_task[n];
	int isSame = bt.isSame;
	int cell_id;// = CellPos2CellIdx(bt.cell_pos, kDevSysPara.grid_size);

    register int self_idx = cell_offset[cell_id] + bt.p_offset + threadIdx.x % 32; //__mul24(bt.sub_idx, blockDim.x) + threadIdx.x;

    register int temp_cell_end = cell_offset[cell_id] + cell_num[cell_id];


    register float total_density = 0.0f;
    register CDAPData data;

    if (self_idx < temp_cell_end)   // initialize self data
    {
        data.pos = buff_list.position_d[self_idx];
    //    data.pos =buff_list.position_d[self_idx];
        data.pos.w = 0;
    }
    __shared__ SimDenSharedData128 sdata;
//    sdata.initialize(bt.xxi, bt.xxx, nullptr, isSame, cell_offset, cell_num, bt.cell_pos, kDevSysPara.grid_size);
    while (true)
    {
		int r;// = sdata.read32Data(isSame, buff_list);

        if (0 == r) break;  // neighbor cells read complete
        __syncthreads();
        if (self_idx < temp_cell_end)
        {
            knComputeCellDensitySMS64(isSame, &sdata, &data, r);
        }
    }
    if (self_idx < temp_cell_end)
    {
        data.pos.w *= kDevSysPara.mass * kDevSysPara.poly6_value;
        data.pos.w += kDevSysPara.self_density;
        float stored_density = data.pos.w < kFloatSmall ? kDevSysPara.rest_density : data.pos.w;
        buff_list.position_d[self_idx].w = __fdividef(1.0f, stored_density);  // position_d.w stores 1/density
        buff_list.evaluated_velocity[self_idx].w = (powf_7(__fdividef(data.pos.w, kDevSysPara.rest_density)) - 1) * kDevSysPara.gas_constant;
    }
}
__device__
void knComputeCellDensityTRA(ParticleBufferList &buff_list, CDAPData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{
    //    float total_density = 0.0f;

    int cell_id = CellPos2CellIdx(cell_pos, kDevSysPara.grid_size);
    if (kInvalidCellIdx == cell_id) return;

    int start_idx = cell_offset[cell_id];
    int end_idx = start_idx + cell_num[cell_id];

    if (0xffffffff == start_idx) return;

    for (int i = start_idx; i < end_idx; ++i)
    {
        float4 neighbor_pos = __ldg(&buff_list.position_d[i]);
        //      float4 neighbor_pos = buff_list.position_d[i];


        float3 rel_pos = cal_rePos(neighbor_pos, self_data->pos);// self_data->pos - neighbor_pos;
        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (dis_2 < kFloatSmall || dis_2 > kDevSysPara.kernel_2) continue;

        self_data->pos.w += __powf(kDevSysPara.kernel_2 - dis_2, 3);
    }

    //    return total_density;
}
__device__
void knComputeCellDensityTRA9(ParticleBufferList &buff_list, CDAPData *self_data, int cell_offset, int cell_num)
{
    if (0 == cell_num) return;
    int end_idx = cell_offset + cell_num;
#if GSPH_USE_REGISTER_SMS
    #pragma unroll 4
#endif
    for (int i = cell_offset; i < end_idx; ++i)
    {
        float4 neighbor_pos = __ldg(&buff_list.position_d[i]);

        float3 rel_pos = cal_rePos(neighbor_pos, self_data->pos);
        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (dis_2 < kFloatSmall || dis_2 > kDevSysPara.kernel_2) continue;

        float h2_r2 = kDevSysPara.kernel_2 - dis_2;
        self_data->pos.w += h2_r2 * h2_r2 * h2_r2;
    }

    //    return total_density;
}
__device__
float knComputeCellMixDensityTRA(ParticleBufferList &buff_list, CDAPData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{
    float total_density = 0.0f;

    int cell_id = CellPos2CellIdx(cell_pos, kDevSysPara.grid_size);
    if (kInvalidCellIdx == cell_id) return 0.0f;

    int start_idx = cell_offset[cell_id];
    int end_idx = start_idx + cell_num[cell_id];

    if (0xffffffff == start_idx) return 0.0f;

    for (int i = start_idx; i < end_idx; ++i)
    {
        float4 neighbor_pos = buff_list.position_d[i];

        float3 rel_pos = cal_rePos(neighbor_pos, self_data->pos);
        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (dis_2 < kFloatSmall || dis_2 > kDevSysPara.kernel_2) continue;

        total_density += __powf(kDevSysPara.kernel_2 - dis_2, 3)*(kDevSysPara.mass1*buff_list.vlfrt[i].a1 + kDevSysPara.mass2*buff_list.vlfrt[i].a2);
    }

    return total_density;
}
__global__
void knComputeDensityTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{
    int self_idx = threadIdx.x + __umul24(blockIdx.x, blockDim.x) + range.begin;

    if (self_idx >= range.end) return;

    register CDAPData self_data;
    self_data.pos = buff_list.position_d[self_idx];
    //    self_data.pos = buff_list.position_d[self_idx];

    self_data.pos.w = 0;


    ushort3 cell_pos = ParticlePos2CellPos(self_data.pos, kDevSysPara.inv_cell_size);

    register ushort3 grid_size = kDevSysPara.grid_size;
    register int cell_offset_;
    register int cell_nump_;

    for (int i = 0; i < 9; i++){
        ushort3 neighbor_pos = cell_pos + make_ushort3(-1, i % 3 - 1, i / 3 % 3 - 1);
        if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
            neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
            cell_offset_ = 0;
            cell_nump_ = 0;
        }
        else {
            int nid_left, nid_mid, nid_right;
            nid_left = CellPos2CellIdx(neighbor_pos, grid_size);
            ++neighbor_pos.x;
            nid_mid = CellPos2CellIdx(neighbor_pos, grid_size);
            ++neighbor_pos.x;
            nid_right = CellPos2CellIdx(neighbor_pos, grid_size);
            cell_offset_ =
                kInvalidCellIdx == nid_left ? cell_offset[nid_mid] : cell_offset[nid_left];
            int my_cell_nump = cell_num[nid_mid];
            if (kInvalidCellIdx != nid_left) my_cell_nump += cell_num[nid_left];
            if (kInvalidCellIdx != nid_right) my_cell_nump += cell_num[nid_right];
            cell_nump_ = my_cell_nump;
            knComputeCellDensityTRA9(buff_list, &self_data, cell_offset_, cell_nump_);
        }
    }

    



    //for (int z = -1; z <= 1; ++z)
    //{
    //for (int y = -1; y <= 1; ++y)
    //{
    //for (int x = -1; x <= 1; ++x)
    //{
    //ushort3 neigbor_cell_pos = cell_pos + make_ushort3(x, y, z);
    //knComputeCellDensityTRA(buff_list, &self_data, cell_offset, cell_num, neigbor_cell_pos);
    //}
    //}
    //}

    self_data.pos.w *= kDevSysPara.mass * kDevSysPara.poly6_value;
    self_data.pos.w += kDevSysPara.self_density;
    buff_list.position_d[self_idx].w = __fdividef(1.0f, self_data.pos.w);  // position_d.w stores 1/density
    buff_list.evaluated_velocity[self_idx].w = (__powf(__fdividef(self_data.pos.w, kDevSysPara.rest_density), 7) - 1) * kDevSysPara.gas_constant;
}
__global__
void knComputeMixDensityTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{

}

#if GSPH_USE_REGISTER_SMS
constexpr int kDensityIndepTileCap = 95;
constexpr int kDensityIndepFlushBatch = 64;

__device__ __forceinline__
void accumulateDensityOneNeighbor(
    const float4& neighbor_position, CDAPData *self_data, float kernel_h2)
{
    const float dis_2 = distance_square(self_data->pos, neighbor_position);
    if (kernel_h2 < dis_2 || kFloatSmall > dis_2)
        return;
    const float h2_r2 = kernel_h2 - dis_2;
    self_data->pos.w += h2_r2 * h2_r2 * h2_r2;
}

template <int kFixedCount>
__device__ __forceinline__
void accumulateDensityNeighborBatchFixed(
    const float4 *__restrict__ neighbor_positions,
    CDAPData *self_data, float kernel_h2)
{
    #pragma unroll 8
    for (int src = 0; src < kFixedCount; ++src)
    {
        const float4 neighbor_position = neighbor_positions[src];
        const float dis_2 = distance_square(self_data->pos, neighbor_position);
        if (kernel_h2 < dis_2 || kFloatSmall > dis_2)
            continue;
        const float h2_r2 = kernel_h2 - dis_2;
        self_data->pos.w += h2_r2 * h2_r2 * h2_r2;
    }
}

__device__ __forceinline__
void accumulateDensityNeighborBatchTail(
    const float4 *__restrict__ neighbor_positions,
    CDAPData *self_data, int neighbor_count, float kernel_h2)
{
    #pragma unroll 1
    for (int src = 0; src < neighbor_count; ++src)
    {
        const float4 neighbor_position = neighbor_positions[src];
        const float dis_2 = distance_square(self_data->pos, neighbor_position);
        if (kernel_h2 < dis_2 || kFloatSmall > dis_2)
            continue;
        const float h2_r2 = kernel_h2 - dis_2;
        self_data->pos.w += h2_r2 * h2_r2 * h2_r2;
    }
}
#endif

template <bool kSmsOnly>
__global__ __launch_bounds__(kHybridBlockThreads, 1536 / kHybridBlockThreads)
void computeDensityHybridKernel(
    int *__restrict__ micro_cell_offsets, ParticleIdxRange tra_range,
    ParticleBufferList buffers, int *__restrict__ compact_indices,
    int *__restrict__ cell_offsets,
    int *__restrict__ cell_particle_counts,
    const BlockTask *__restrict__ block_tasks,
    const int *__restrict__ device_sms_task_count,
    const int *__restrict__ device_middle,
    const int *__restrict__ sms_self_indices)
{
    int tra_block_count = 0;
    if constexpr (!kSmsOnly)
    {
        // Device-side TRA/SMS split: the host over-provisions the grid and excess
        // blocks exit immediately, so the frame needs no host readback/synchronization.
#if HYBRID_DEVICE_GRID_SIZING
        int tra_particle_count = __ldg(device_middle);
        if (tra_particle_count < 0 || tra_particle_count > tra_range.end)
            tra_particle_count = tra_range.end;
#else
        const int tra_particle_count = tra_range.end;
#endif
        tra_block_count = ceil_int(
            tra_particle_count - tra_range.begin, kHybridBlockThreads);

        if (blockIdx.x < tra_block_count)
        {
            int sorted_index = static_cast<int>(threadIdx.x
                + blockIdx.x * blockDim.x) + tra_range.begin;
            if (sorted_index >= tra_particle_count) return;

            const int self_idx = __ldg(&compact_indices[sorted_index]);
            CDAPData self_data;
            self_data.pos = __ldg(&buffers.position_d[self_idx]);
            self_data.pos.w = 0;

            const ushort3 micro_cell = ParticlePos2CellPosM(
                self_data.pos, kDevSysPara.inv_cell_size,
                kDevSysPara.grid_size);
            const ushort3 coarse_cell = calCI(micro_cell);
#if GSPH_USE_REGISTER_SMS
            const float cell_size = kDevSysPara.cell_size;
            const float inv_cell_size = kDevSysPara.inv_cell_size;
            const float eps_r2 = kDevSysPara.kernel_2 * 1.0001f + 1e-12f;
            const float eps_d = cell_size * 1e-4f;
            const ushort3 grid_size = kDevSysPara.grid_size;
            #pragma unroll 1
            for (int dz = -1; dz <= 1; ++dz)
            {
                const int nz = static_cast<int>(coarse_cell.z) + dz;
                if (nz < 0 || nz >= static_cast<int>(grid_size.z)) continue;
                #pragma unroll 1
                for (int dy = -1; dy <= 1; ++dy)
                {
                    const int ny = static_cast<int>(coarse_cell.y) + dy;
                    if (ny < 0 || ny >= static_cast<int>(grid_size.y)) continue;
                    const ParticleIdxRange neighbor_range =
                        findTraNeighborParticleRangeSpherical(
                            micro_cell_offsets, self_data.pos, coarse_cell,
                            ny, nz, grid_size, cell_size, inv_cell_size,
                            eps_r2, eps_d);
                    knComputeCellDensityTRA9(
                        buffers, &self_data, neighbor_range.begin,
                        neighbor_range.end - neighbor_range.begin);
                }
            }
#else
            const int local_micro_x = micro_cell.x & 3;

            for (int neighbor_row = 0; neighbor_row < 9; ++neighbor_row)
            {
                const ParticleIdxRange neighbor_range =
                    findTraNeighborParticleRange(
                        micro_cell_offsets, cell_offsets,
                        cell_particle_counts, coarse_cell,
                        local_micro_x, neighbor_row % 3 - 1,
                        neighbor_row / 3 - 1, kDevSysPara.grid_size);
                knComputeCellDensityTRA9(
                    buffers, &self_data, neighbor_range.begin,
                    neighbor_range.end - neighbor_range.begin);
            }
#endif

            self_data.pos.w *= kDevSysPara.density_scale;
            self_data.pos.w += kDevSysPara.self_density;
            buffers.position_d[self_idx].w =
                __fdividef(1.0f, self_data.pos.w);
            buffers.evaluated_velocity[self_idx].w =
                (powf_7(self_data.pos.w
                    * kDevSysPara.inv_rest_density) - 1)
                * kDevSysPara.gas_constant;

#if !GSPH_HEADLESS
            const float density_color = (5000 - self_data.pos.w) / 6000;
            buffers.color[self_idx] =
                COLORA(density_color, 0.0f, density_color, 1.0f);
#endif
            return;
        }
    }
    {

        int sms_block_index = blockIdx.x - tra_block_count;
#if HYBRID_DEVICE_GRID_SIZING
        if (sms_block_index * kHybridSmsTasksPerBlock >=
            __ldg(device_sms_task_count))
            return;
#endif
        const int first_task_index =
            sms_block_index * kHybridSmsTasksPerBlock;
        int task_index = first_task_index
            + (threadIdx.x >> 5);
#if GSPH_USE_REGISTER_SMS
        if (task_index >= __ldg(device_sms_task_count))
            return;
#endif
        const BlockTask task = block_tasks[task_index];

        ushort3 cell_pos = task.cell_pos;

        const int cell_begin = task.cell_begin;
        const int cell_particle_count = task.cell_particle_count;
        int raw_self_idx = cell_begin + task.p_offset
            + (threadIdx.x & (kSmsTaskParticles - 1));

        int cell_end = cell_begin + cell_particle_count;
        const bool active = raw_self_idx < cell_end;

        CDAPData self_data;

#if GSPH_USE_REGISTER_SMS
        // Partial tasks still execute warp-uniform neighbor loops. Give
        // inactive lanes the last Hilbert-ordered particle of this cell so warp
        // AABB reductions stay tight and never read out-of-task particles.
        const int safe_raw_idx = active ? raw_self_idx : (cell_end - 1);
        const int self_idx = __ldg(&sms_self_indices[safe_raw_idx]);
        self_data.pos = __ldg(&buffers.position_d[self_idx]);
        self_data.pos.w = 0;
#else
        const int self_idx = raw_self_idx;
        if (active)
        {
            self_data.pos = __ldg(&buffers.position_d[self_idx]);
            self_data.pos.w = 0;
        }
#endif

#if GSPH_USE_REGISTER_SMS
        // Lock-free multi-warp CTA: 8 contiguous same/adjacent-cell warps share
        // the SM's expanded L1 cache with zero CTA-wide barrier stalls, while
        // each warp streams tight AABB survivors through a constant-base 95-slot
        // shared tile for 64-neighbor uniform-broadcast consumption.
        {
            __shared__ float4 warp_staging_all[
                kHybridSmsTasksPerBlock * kDensityIndepTileCap];
            __shared__ SmsSharedRowDesc shared_rows[
                kHybridSmsTasksPerBlock][9];

            const float kernel_h2 = kDevSysPara.kernel_2;
            const float cull_h2 = kernel_h2 * 1.0001f + 1e-12f;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp_id = tid >> 5;
            const int task_lane = tid & (kSmsTaskParticles - 1);
            float4 *warp_positions =
                warp_staging_all + warp_id * kDensityIndepTileCap;

            float3 bmin, bmax;
            computeWarpPositionBounds(self_data.pos, bmin, bmax);

            SmsSharedRowDesc *my_rows = shared_rows[warp_id];
            SmsWarpSharedNeighborStream stream;
            stream.initialize(
                bmin, bmax, my_rows, micro_cell_offsets, cell_pos,
                kDevSysPara.grid_size, kDevSysPara.cell_size,
                kDevSysPara.inv_cell_size, kernel_h2);

            int staged = 0;
            while (true)
            {
                int neighbor_idx = 0;
                const int filled = stream.nextBatch<kSmsTaskParticles>(
                    my_rows, micro_cell_offsets,
                    task_lane, 0, neighbor_idx);
                if (filled == 0) break;

                float4 cand_pos;
                bool keep = false;
                if (task_lane < filled)
                {
                    cand_pos = __ldg(&buffers.position_d[neighbor_idx]);
                    const float cx =
                        fminf(fmaxf(cand_pos.x, bmin.x), bmax.x)
                        - cand_pos.x;
                    const float cy =
                        fminf(fmaxf(cand_pos.y, bmin.y), bmax.y)
                        - cand_pos.y;
                    const float cz =
                        fminf(fmaxf(cand_pos.z, bmin.z), bmax.z)
                        - cand_pos.z;
                    keep = (cx * cx + cy * cy + cz * cz <= cull_h2);
                }

                const unsigned int keep_mask =
                    __ballot_sync(kFullWarpMask, keep);
                if (keep_mask == 0u) continue;

                if (keep)
                {
                    unsigned int lanemask_lt;
                    asm("mov.u32 %0, %%lanemask_lt;"
                        : "=r"(lanemask_lt));
                    const int dst =
                        staged + __popc(keep_mask & lanemask_lt);
                    warp_positions[dst] = cand_pos;
                }
                staged += __popc(keep_mask);

                if (staged >= kDensityIndepFlushBatch)
                {
                    __syncwarp(kFullWarpMask);
                    accumulateDensityNeighborBatchFixed<
                        kDensityIndepFlushBatch>(
                        warp_positions, &self_data, kernel_h2);
                    staged -= kDensityIndepFlushBatch;
                    __syncwarp(kFullWarpMask);
                    if (task_lane < staged)
                    {
                        warp_positions[task_lane] = warp_positions[
                            kDensityIndepFlushBatch + task_lane];
                    }
                    __syncwarp(kFullWarpMask);
                }
            }
            if (staged > 0)
            {
                __syncwarp(kFullWarpMask);
                accumulateDensityNeighborBatchTail(
                    warp_positions, &self_data, staged, kernel_h2);
            }
        }
#else
        // Original shared-memory SMS path for both same-cell and different-cell tasks.
        const int is_same = task.isSame;
        const unsigned int iteration_bounds = is_same != 0
            ? block_tasks[first_task_index].paired_bounds
            : task.paired_bounds;
        __shared__ SimDenSharedData128 shared_data;
        shared_data.initialize((iteration_bounds >> 8) & 3,
                               (iteration_bounds >> 10) & 3,
                               iteration_bounds & 3,
                               (iteration_bounds >> 2) & 3,
                               micro_cell_offsets, is_same, cell_offsets, cell_particle_counts,
                               cell_pos, kDevSysPara.grid_size);
        while (true)
        {
            __syncthreads();
            int neighbor_count = shared_data.read32Data(
                micro_cell_offsets, is_same, buffers);
            __syncthreads();
            if (neighbor_count == 0) break;
            if (active)
            {
                knComputeCellDensitySMS64(
                    is_same, &shared_data, &self_data, neighbor_count);
            }
        }
#endif

        if (active)
        {
            self_data.pos.w *= kDevSysPara.density_scale;
            self_data.pos.w += kDevSysPara.self_density;
            float stored_density = self_data.pos.w < kFloatSmall ? kDevSysPara.rest_density : self_data.pos.w;
            buffers.position_d[self_idx].w = __fdividef(1.0f, stored_density);  // position_d.w stores 1/density
            buffers.evaluated_velocity[self_idx].w =
                (powf_7(self_data.pos.w
                    * kDevSysPara.inv_rest_density) - 1)
                * kDevSysPara.gas_constant;

#if !GSPH_HEADLESS
            const float density_color =
                (5000 - self_data.pos.w) / 6000;
            if (task.isSame != 0)
            {
                // Historical merged-task color: cyan.
                buffers.color[self_idx] = COLORA(
                    0.0f, density_color, density_color, 1.0f);
            }
            else
            {
                // Historical independent-task color: yellow.
                buffers.color[self_idx] = COLORA(
                    density_color, density_color, 0.0f, 1.0f);
            }
#endif
        }
    }
}

void launchDensityHybridKernel(
    int block_count, bool sms_only, int *micro_cell_offsets,
    ParticleIdxRange tra_range, ParticleBufferList buffers,
    int *compact_indices, int *cell_offsets, int *cell_particle_counts,
    const BlockTask *block_tasks, const int *device_sms_task_count,
    const int *device_middle, const int *sms_self_indices)
{
    if (sms_only)
    {
        computeDensityHybridKernel<true><<<block_count, kHybridBlockThreads>>>(
            micro_cell_offsets, tra_range, buffers, compact_indices,
            cell_offsets, cell_particle_counts, block_tasks,
            device_sms_task_count, device_middle, sms_self_indices);
    }
    else
    {
        computeDensityHybridKernel<false><<<block_count, kHybridBlockThreads>>>(
            micro_cell_offsets, tra_range, buffers, compact_indices,
            cell_offsets, cell_particle_counts, block_tasks,
            device_sms_task_count, device_middle, sms_self_indices);
    }
}

}
