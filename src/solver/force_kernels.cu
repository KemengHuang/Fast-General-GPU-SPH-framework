// Auto-generated from src/sph_kernel.cu during solver reorganization.

#include "solver/kernel_common.cuh"

// Select the live SMS implementation:
// 0 = legacy shared-memory iterator and neighbor staging
// 1 = register iterator state with warp-local neighbor staging
namespace sph {
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
constexpr int kSameCellPairCapacity = 512;

__device__ __forceinline__ SameCellForceAccum zeroSameCellForceAccum()
{
    SameCellForceAccum value;
    value.pressure = make_float3(0.0f, 0.0f, 0.0f);
    value.viscosity = make_float3(0.0f, 0.0f, 0.0f);
    value.gradient = make_float3(0.0f, 0.0f, 0.0f);
    value.laplacian = 0.0f;
    return value;
}

__device__ __forceinline__ void atomicAddSameCellForce(
    SameCellForceAccum *target, const SameCellForceAccum& value)
{
    atomicAdd(&target->pressure.x, value.pressure.x);
    atomicAdd(&target->pressure.y, value.pressure.y);
    atomicAdd(&target->pressure.z, value.pressure.z);
    atomicAdd(&target->viscosity.x, value.viscosity.x);
    atomicAdd(&target->viscosity.y, value.viscosity.y);
    atomicAdd(&target->viscosity.z, value.viscosity.z);
    atomicAdd(&target->gradient.x, value.gradient.x);
    atomicAdd(&target->gradient.y, value.gradient.y);
    atomicAdd(&target->gradient.z, value.gradient.z);
    atomicAdd(&target->laplacian, value.laplacian);
}

__device__ __forceinline__ void accumulateSameCellPair(
    const float4& position_i, const float4& velocity_i,
    const float4& position_j, const float4& velocity_j,
    SameCellForceAccum *sum_i, SameCellForceAccum *sum_j)
{
    const float3 relative_position = cal_rePos(position_j, position_i);
    const float distance_squared =
        relative_position.x * relative_position.x
        + relative_position.y * relative_position.y
        + relative_position.z * relative_position.z;
    if (kDevSysPara.kernel_2 < distance_squared ||
        kFloatSmall > distance_squared)
        return;

    const float inverse_distance = rsqrtf(distance_squared);
    const float distance = distance_squared * inverse_distance;
    const float kernel_distance = kDevSysPara.kernel - distance;
    const float pressure_sum = velocity_i.w + velocity_j.w;

    const float weighted_kernel_i = position_j.w * kernel_distance;
    const float pressure_weight_i =
        weighted_kernel_i * pressure_sum * kernel_distance;
    sum_i->pressure -= relative_position
        * (pressure_weight_i * inverse_distance);

    const float weighted_kernel_j = position_i.w * kernel_distance;
    const float pressure_weight_j =
        weighted_kernel_j * pressure_sum * kernel_distance;
    sum_j->pressure += relative_position
        * (pressure_weight_j * inverse_distance);

    const float3 relative_velocity = cal_rePos(velocity_i, velocity_j);
    sum_i->viscosity += relative_velocity * weighted_kernel_i;
    sum_j->viscosity -= relative_velocity * weighted_kernel_j;

    const float h2_r2 = kDevSysPara.kernel_2 - distance_squared;
    const float h2_squared = h2_r2 * h2_r2;
    sum_i->gradient += relative_position * (position_j.w * h2_squared);
    sum_j->gradient -= relative_position * (position_i.w * h2_squared);

    const float laplacian_kernel =
        h2_r2 * (distance_squared - 0.75f * h2_r2);
    sum_i->laplacian += position_j.w * laplacian_kernel;
    sum_j->laplacian += position_i.w * laplacian_kernel;
}

__global__ __launch_bounds__(128)
void computeSameCellPairForceKernel(
    ParticleBufferList buffers, const int *__restrict__ cell_offsets,
    const int *__restrict__ cell_particle_counts,
    SameCellForceAccum *__restrict__ output, int cell_count)
{
    const int cell_id = blockIdx.x;
    if (cell_id >= cell_count) return;
    const int particle_count = __ldg(&cell_particle_counts[cell_id]);
    if (particle_count <= 0 || particle_count > kSameCellPairCapacity)
        return;
    const int particle_begin = __ldg(&cell_offsets[cell_id]);

    __shared__ float4 positions[kSameCellPairCapacity];
    __shared__ float4 velocities[kSameCellPairCapacity];
    __shared__ SameCellForceAccum sums[kSameCellPairCapacity];
    for (int local_index = threadIdx.x; local_index < particle_count;
         local_index += blockDim.x)
    {
        const int particle_index = particle_begin + local_index;
        positions[local_index] = __ldg(&buffers.position_d[particle_index]);
        velocities[local_index] = __ldg(
            &buffers.evaluated_velocity[particle_index]);
        sums[local_index] = zeroSameCellForceAccum();
    }
    __syncthreads();

    for (int particle_i = threadIdx.x; particle_i < particle_count;
         particle_i += blockDim.x)
    {
        SameCellForceAccum local_sum = zeroSameCellForceAccum();
        for (int particle_j = particle_i + 1;
             particle_j < particle_count; ++particle_j)
        {
            SameCellForceAccum neighbor_sum = zeroSameCellForceAccum();
            accumulateSameCellPair(
                positions[particle_i], velocities[particle_i],
                positions[particle_j], velocities[particle_j],
                &local_sum, &neighbor_sum);
            atomicAddSameCellForce(&sums[particle_j], neighbor_sum);
        }
        atomicAddSameCellForce(&sums[particle_i], local_sum);
    }
    __syncthreads();

    for (int local_index = threadIdx.x; local_index < particle_count;
         local_index += blockDim.x)
        output[particle_begin + local_index] = sums[local_index];
}

void launchSameCellPairForceKernel(
    int cell_count, ParticleBufferList buffers, const int *cell_offsets,
    const int *cell_particle_counts, SameCellForceAccum *output)
{
    computeSameCellPairForceKernel<<<cell_count, 128>>>(
        buffers, cell_offsets, cell_particle_counts, output, cell_count);
}
#endif

__device__
inline void knComputeCellForceSMS64(const int& isSame, float3 *pres_kn, float3 *vis_kn, SimForSharedData128 *sdata, CFData *self_data, int read_num)
{
    //#pragma unroll 16
	int kk = (1 - isSame)*(threadIdx.x>>5);
    //float vis_kn;
    for (int i = (kk <<5); i < (kk <<5) + read_num; ++i)
    {

        float4 neighbor_position = sdata->getPosition(i);
        float3 rel_pos = cal_rePos(neighbor_position, self_data->pos);

        //          self_data->pos - neighbor_position;

        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (kDevSysPara.kernel_2 < dis_2 || kFloatSmall > dis_2)
            continue;

        float inv_dis = rsqrtf(dis_2);
        float dis = dis_2 * inv_dis;
        float V = neighbor_position.w;  // position_d.w stores 1/density
        float kernel_r = kDevSysPara.kernel - dis;

        // pressure force
        float temp_pres_kn = V * (self_data->ev.w + sdata->getEV(i).w) * kernel_r * kernel_r;
        *pres_kn -= rel_pos * (temp_pres_kn * inv_dis);

        // viscosity force
        float3 rel_vel = cal_rePos(self_data->ev, sdata->getEV(i));// sdata->getEV(i) - self_data->ev;
        float temp_vis_kn = V * kernel_r;
        *vis_kn += rel_vel * temp_vis_kn;

        // surface force
        float temp = V * powf_2(kDevSysPara.kernel_2 - dis_2);
        self_data->grad_color += rel_pos * temp;
        self_data->lplc_color += V * (kDevSysPara.kernel_2 - dis_2) *
            (dis_2 - 0.75f * (kDevSysPara.kernel_2 - dis_2));
    }
}
__device__
inline void knComputeCellForceSMS(float3 *pres_kn, float3 *vis_kn, SimForSharedData *sdata, CFData *self_data, int read_num)
{
    //#pragma unroll 16

    //float vis_kn;
    for (int i = 0; i < read_num; ++i)
    {
        float4 neighbor_position = sdata->getPosition(i);
        float3 rel_pos = cal_rePos(neighbor_position, self_data->pos);
        //           self_data->pos - neighbor_position;

        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (kDevSysPara.kernel_2 < dis_2 || kFloatSmall > dis_2)
            continue;

        float dis = sqrtf(dis_2);
        float V = neighbor_position.w;  // position_d.w stores 1/density
        float kernel_r = kDevSysPara.kernel - dis;

        // pressure force
        float temp_pres_kn = V * (self_data->ev.w + sdata->getEV(i).w) * kernel_r * kernel_r;
        *pres_kn -= rel_pos * __fdividef(temp_pres_kn, dis);

        // viscosity force
        float3 rel_vel = cal_rePos(self_data->ev, sdata->getEV(i));// sdata->getEV(i) - self_data->ev;
        float temp_vis_kn = V * kernel_r;
        *vis_kn += rel_vel * temp_vis_kn;

        // surface force
        float temp = V * powf_2(kDevSysPara.kernel_2 - dis_2);
        self_data->grad_color += rel_pos * temp;
        self_data->lplc_color += V * (kDevSysPara.kernel_2 - dis_2) *
            (dis_2 - 0.75f * (kDevSysPara.kernel_2 - dis_2));
    }
}
// WARNING: dead/broken kernel kept for reference only — cell_id and the shared-memory
// staging calls are commented out, so launching it is undefined behavior.
__global__ //__launch_bounds__(kDefaultNumThreadSMS, kDefulatMinBlocksSMS)
void knComputeForceSMS(ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task)
{
    BlockTask bt = block_task[blockIdx.x];

	int cell_id;// = CellPos2CellIdx(bt.cell_pos, kDevSysPara.grid_size);

    register int self_idx = cell_offset[cell_id] + bt.p_offset + threadIdx.x; //__mul24(bt.sub_idx, blockDim.x) + threadIdx.x;

    register int temp_cell_end = cell_offset[cell_id] + cell_num[cell_id];

    register float3 pres_kn = make_float3(0.0f, 0.0f, 0.0f);
    register float3 vis_kn = make_float3(0.0f, 0.0f, 0.0f);
    register CFData self_data;

    if (self_idx < temp_cell_end)   // init self data
    {
        self_data.pos = __ldg(&buff_list.position_d[self_idx]);
        self_data.ev = __ldg(&buff_list.evaluated_velocity[self_idx]);
        //        self_data.pres = buff_list.pressure[self_idx];
        self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
        self_data.lplc_color = 0.0f;
    }


    __shared__ SimForSharedData sdata;
  //  sdata.initialize(cell_offset, cell_num, bt.cell_pos, kDevSysPara.grid_size);
    while (true)
    {
        int r = sdata.read32Data(buff_list);

        if (0 == r) break;  // neighbor cells read complete
        __syncthreads();
        if (self_idx < temp_cell_end)
        {
            knComputeCellForceSMS(&pres_kn, &vis_kn, &sdata, &self_data, r);
        }
    }
    if (self_idx < temp_cell_end)
    {
        register float3 total_force = pres_kn * kDevSysPara.spiky_value / 2 + vis_kn * kDevSysPara.viscosity * kDevSysPara.visco_value;

        self_data.grad_color *= kDevSysPara.grad_poly6 * kDevSysPara.mass;
        self_data.lplc_color *= kDevSysPara.lplc_poly6 * kDevSysPara.mass;

        self_data.lplc_color = self_data.lplc_color * buff_list.position_d[self_idx].w;  // position_d.w stores 1/density
        float sur_nor = sqrtf(self_data.grad_color.x * self_data.grad_color.x +
                              self_data.grad_color.y * self_data.grad_color.y +
                              self_data.grad_color.z * self_data.grad_color.z);
        // buff_list.surface_normal_vector[self_idx] = sur_nor;

        float3 force;
        //force = self_data.grad_color * kDevSysPara.surface_coe * self_data.lplc_color / sur_nor;
        if (sur_nor > kDevSysPara.surface_normal)
        {
            force = self_data.grad_color * kDevSysPara.surface_coe * self_data.lplc_color / sur_nor;
        }
        else
        {
            force = make_float3(0.0f, 0.0f, 0.0f);
        }

        total_force *= kDevSysPara.mass;
        buff_list.acceleration[self_idx] = total_force + force;
    }
}
// WARNING: dead/broken kernel kept for reference only — cell_id and the shared-memory
// staging calls are commented out, so launching it is undefined behavior.
__global__ //__launch_bounds__(kDefaultNumThreadSMS, kDefulatMinBlocksSMS)
void knComputeForceSMS64(ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task)
{
    int t = blockIdx.x;// -bt_offset;
    int n = 2 * t + threadIdx.x / 32;
    BlockTask bt = block_task[n];
	int isSame = bt.isSame;
	int cell_id;// = CellPos2CellIdx(bt.cell_pos, kDevSysPara.grid_size);

    register int self_idx = cell_offset[cell_id] + bt.p_offset + threadIdx.x % 32; //__mul24(bt.sub_idx, blockDim.x) + threadIdx.x;

    register int temp_cell_end = cell_offset[cell_id] + cell_num[cell_id];

    register float3 pres_kn = make_float3(0.0f, 0.0f, 0.0f);
    register float3 vis_kn = make_float3(0.0f, 0.0f, 0.0f);
    register CFData self_data;

    if (self_idx < temp_cell_end)   // init self data
    {
        self_data.pos = buff_list.position_d[self_idx];
     //   self_data.pos = buff_list.position_d[self_idx];
        self_data.ev = buff_list.evaluated_velocity[self_idx];
   //     self_data.ev = buff_list.evaluated_velocity[self_idx];

        self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
        self_data.lplc_color = 0.0f;
    }


    __shared__ SimForSharedData128 sdata;
//	sdata.initialize(bt.xxi, bt.xxx, nullptr, isSame, cell_offset, cell_num, bt.cell_pos, kDevSysPara.grid_size);
    while (true)
    {
		int r;// = sdata.read32Data(isSame, buff_list);

        if (0 == r) break;  // neighbor cells read complete
        __syncthreads();
        if (self_idx < temp_cell_end)
        {
            knComputeCellForceSMS64(isSame, &pres_kn, &vis_kn, &sdata, &self_data, r);
        }
    }
    if (self_idx < temp_cell_end)
    {
        register float3 total_force = pres_kn * kDevSysPara.spiky_value / 2 + vis_kn * kDevSysPara.viscosity * kDevSysPara.visco_value;

        self_data.grad_color *= kDevSysPara.grad_poly6 * kDevSysPara.mass;
        self_data.lplc_color *= kDevSysPara.lplc_poly6 * kDevSysPara.mass;

        self_data.lplc_color = self_data.lplc_color * buff_list.position_d[self_idx].w;  // position_d.w stores 1/density
        float sur_nor = sqrtf(self_data.grad_color.x * self_data.grad_color.x +
                              self_data.grad_color.y * self_data.grad_color.y +
                              self_data.grad_color.z * self_data.grad_color.z);
        // buff_list.surface_normal_vector[self_idx] = sur_nor;

        float3 force;
        //force = self_data.grad_color * kDevSysPara.surface_coe * self_data.lplc_color / sur_nor;
        if (sur_nor > kDevSysPara.surface_normal)
        {
            force = self_data.grad_color * kDevSysPara.surface_coe * self_data.lplc_color / sur_nor;
        }
        else
        {
            force = make_float3(0.0f, 0.0f, 0.0f);
        }

        total_force *= kDevSysPara.mass;
        buff_list.acceleration[self_idx] = total_force + force;
    }
}
__device__
inline void knComputeCellOtherForceSMS(float3 *boundary_force, float3 *vis_kn, pmfCdapSharedData *sdata, CFData *self_data, int read_num)
{
    //#pragma unroll 16

}
__device__
inline void knComputeCellOtherForceSMS9(float3 *boundary_force, float3 *vis_kn, CMFSharedData *sdata, CFData *self_data, int read_num)
{
    //#pragma unroll 16

}
__device__
inline void knComputeCellOtherForceSMS9_64(float3 *boundary_force, float3 *vis_kn, CMFSharedData128 *sdata, CFData *self_data, int read_num)
{


}

#if GSPH_USE_REGISTER_SMS
__device__ __forceinline__
void accumulateForceOneNeighbor(const float4& neighbor_position,
                                const float4 *__restrict__ neighbor_velocities,
                                int slot, float kernel_h, float kernel_h2,
                                float3 *pressure_sum, float3 *viscosity_sum,
                                CFData *self_data)
{
    const float3 rel_pos = cal_rePos(neighbor_position, self_data->pos);
    const float distance_squared = rel_pos.x * rel_pos.x
        + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

    if (kernel_h2 < distance_squared || kFloatSmall > distance_squared)
        return;

    const float4 neighbor_velocity = neighbor_velocities[slot];
    const float inverse_distance = rsqrtf(distance_squared);
    const float distance = distance_squared * inverse_distance;
    const float inverse_density = neighbor_position.w;
    const float kernel_distance = kernel_h - distance;

    // pressure force
    const float pressure_weight = inverse_density
        * (self_data->ev.w + neighbor_velocity.w)
        * kernel_distance * kernel_distance;
    *pressure_sum -= rel_pos * (pressure_weight * inverse_distance);

    // viscosity force
    const float3 relative_velocity = cal_rePos(self_data->ev, neighbor_velocity);
    const float weighted_kernel_distance = inverse_density * kernel_distance;
    *viscosity_sum += relative_velocity * weighted_kernel_distance;

    // surface force
    const float h2_r2 = kernel_h2 - distance_squared;
    const float gradient_weight = inverse_density * powf_2(h2_r2);
    self_data->grad_color += rel_pos * gradient_weight;
    self_data->lplc_color += inverse_density * h2_r2
        * (distance_squared - 0.75f * h2_r2);
}

constexpr int kForceIndepTileCap = 79;
constexpr int kForceIndepFlushBatch = 48;

template <int kVelOffset, int kBatchCount>
__device__ __forceinline__
void accumulateForceNeighborBatchFull(
    const float4 *__restrict__ warp_staging,
    float kernel_h, float kernel_h2,
    float3 *pressure_sum, float3 *viscosity_sum, CFData *self_data)
{
    const float4 *__restrict__ warp_vel = warp_staging + kVelOffset;
    #pragma unroll 2
    for (int slot = 0; slot < kBatchCount; slot += 2)
    {
        const float4 pos0 = warp_staging[slot];
        const float4 pos1 = warp_staging[slot + 1];
        accumulateForceOneNeighbor(
            pos0, warp_vel, slot, kernel_h, kernel_h2,
            pressure_sum, viscosity_sum, self_data);
        accumulateForceOneNeighbor(
            pos1, warp_vel, slot + 1, kernel_h, kernel_h2,
            pressure_sum, viscosity_sum, self_data);
    }
}

template <int kVelOffset>
__device__ __forceinline__
void accumulateForceNeighborBatchTail(
    const float4 *__restrict__ warp_staging,
    int neighbor_count, float kernel_h, float kernel_h2,
    float3 *pressure_sum, float3 *viscosity_sum, CFData *self_data)
{
    const float4 *__restrict__ warp_vel = warp_staging + kVelOffset;
    #pragma unroll 1
    for (int slot = 0; slot < neighbor_count; ++slot)
    {
        const float4 neighbor_position = warp_staging[slot];
        accumulateForceOneNeighbor(
            neighbor_position, warp_vel, slot, kernel_h, kernel_h2,
            pressure_sum, viscosity_sum, self_data);
    }
}

__device__ __forceinline__
void accumulateForceNeighborBatch(const float4 *neighbor_positions,
                                  const float4 *neighbor_velocities,
                                  int batch_base, float3 *pressure_sum,
                                  float3 *viscosity_sum, CFData *self_data,
                                  int neighbor_count
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
                                  , int neighbor_begin,
                                  int self_cell_begin, int self_cell_end,
                                  bool skip_same_cell
#endif
                                  )
{
    for (int i = batch_base; i < batch_base + neighbor_count; ++i)
    {
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
        const int neighbor_index = neighbor_begin + i - batch_base;
        if (skip_same_cell && neighbor_index >= self_cell_begin &&
            neighbor_index < self_cell_end)
            continue;
#endif
        accumulateForceOneNeighbor(
            neighbor_positions[i], neighbor_velocities, i,
            kDevSysPara.kernel, kDevSysPara.kernel_2,
            pressure_sum, viscosity_sum, self_data);
    }
}
#endif

__device__
inline void knComputeCellOtherForceSMS128(float3 *boundary_force, float3 *vis_kn, pmfCdapSharedData128 *sdata, CFData *self_data, int read_num)
{

}
__global__ __launch_bounds__(kDefaultNumThreadSMS, kDefulatMinBlocksSMS)
void knComputeOtherForceSMS(ParticleBufferList buff_list, int *cell_offset, int *cell_number, BlockTask *block_task)
{

}
__global__ //__launch_bounds__(kDefaultNumThreadSMS, kDefulatMinBlocksSMS)
void knComputeOtherForceSMS64(ParticleBufferList buff_list, int *cell_offset, int *cell_number, BlockTask *block_task)
{


}
__device__
void knComputeCellOtherForceTRA(float3 *vis_kn, ParticleBufferList &buff_list, CFData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{

}

__global__
__launch_bounds__(kDefaultNumThreadTRA, 8)
void knComputeOtherForceTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{

}






__device__
void knComputeCellForceTRA(float3 *pres_kn, float3 *vis_kn, ParticleBufferList &buff_list, CFData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{
    //float3 total_force = make_float3(0.0f, 0.0f, 0.0f);

    int cell_id = CellPos2CellIdx(cell_pos, kDevSysPara.grid_size);
    if (kInvalidCellIdx == cell_id) return;// total_force;

    int start_idx = cell_offset[cell_id];
    int end_idx = start_idx + cell_num[cell_id];
    if (0xffffffff == start_idx) return;// total_force;

    for (int i = start_idx; i < end_idx; ++i)
    {
             register float4 neighbor_pos = __ldg(&buff_list.position_d[i]);
             register float4 neighbor_ev = __ldg(&buff_list.evaluated_velocity[i]);

   //     register float4 neighbor_pos = buff_list.position_d[i];
   //     register float4 neighbor_ev = buff_list.evaluated_velocity[i];

        float3 rel_pos = cal_rePos(neighbor_pos, self_data->pos);
        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (dis_2 < kFloatSmall || dis_2 > kDevSysPara.kernel_2) continue;

        float dis = sqrtf(dis_2);
        float V = (neighbor_pos.w);  // position_d.w stores 1/density
        float kernel_r = kDevSysPara.kernel - dis;

        // pressure force
        float temp_pres_kn = V * (self_data->ev.w + neighbor_ev.w) * kernel_r * kernel_r;
        *pres_kn -= rel_pos * __fdividef(temp_pres_kn, dis);
        //float pressure_kernel = kDevSysPara.spiky_value * kernel_r * kernel_r;
        //float temp_force = V * (self_data->pres + buff_list.pressure[i]) * pressure_kernel;
        //total_force -= rel_pos * __fdividef(temp_force, dis);

        // viscosity force
        float3 rel_vel = cal_rePos(self_data->ev, neighbor_ev);//buff_list.evaluated_velocity[i] - self_data->ev;
        float temp_vis_kn = V * kernel_r;
        *vis_kn += rel_vel * temp_vis_kn;
        //float3 rel_vel = buff_list.evaluated_velocity[i] - self_data->ev;
        //float viscosity_kernel = kDevSysPara.visco_value * kernel_r;
        //float temp_force2 = V * kDevSysPara.viscosity * viscosity_kernel;
        //total_force += rel_vel * temp_force2;

        // surface force
        float temp = V * powf_2(kDevSysPara.kernel_2 - dis_2);
        self_data->grad_color += rel_pos * temp;
        self_data->lplc_color += V * (kDevSysPara.kernel_2 - dis_2) *
            (dis_2 - 0.75f * (kDevSysPara.kernel_2 - dis_2));
    }

    // return total_force;
}
__device__
void knComputeCellForceTRA9(float3 *pres_kn, float3 *vis_kn, ParticleBufferList &buff_list, CFData *self_data, int cell_offset, int cell_num)
{

    if (0 == cell_num) return;
    int end_idx = cell_offset + cell_num;
#if GSPH_USE_REGISTER_SMS
    #pragma unroll 2
#endif
    for (int i = cell_offset; i < end_idx; ++i)
    {
        float4 neighbor_pos = __ldg(&buff_list.position_d[i]);
#if !GSPH_USE_REGISTER_SMS
        float4 neighbor_ev  = __ldg(&buff_list.evaluated_velocity[i]);
#endif

        float3 rel_pos = cal_rePos(neighbor_pos, self_data->pos);
        float dis_2 = rel_pos.x * rel_pos.x + rel_pos.y * rel_pos.y + rel_pos.z * rel_pos.z;

        if (dis_2 < kFloatSmall || dis_2 > kDevSysPara.kernel_2) continue;
#if GSPH_USE_REGISTER_SMS
        float4 neighbor_ev  = __ldg(&buff_list.evaluated_velocity[i]);
#endif

        float inv_dis = rsqrtf(dis_2);
        float dis = dis_2 * inv_dis;
        float V = (neighbor_pos.w);  // position_d.w stores 1/density
        float kernel_r = kDevSysPara.kernel - dis;

        float temp_pres_kn = V * (self_data->ev.w + neighbor_ev.w) * kernel_r * kernel_r;
        *pres_kn -= rel_pos * (temp_pres_kn * inv_dis);

        float3 rel_vel = cal_rePos(self_data->ev, neighbor_ev);
        float temp_vis_kn = V * kernel_r;
        *vis_kn += rel_vel * temp_vis_kn;

        float h2_r2 = kDevSysPara.kernel_2 - dis_2;
        float temp = V * h2_r2 * h2_r2;
        self_data->grad_color += rel_pos * temp;
        self_data->lplc_color += V * h2_r2 *
            (dis_2 - 0.75f * h2_r2);
    }

    // return total_force;
}
__device__
void knComputeCellGradDataTRA(ParticleBufferList &buff_list, GrediData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{

}


__device__
void knComputeVFracTRA(ParticleBufferList &buff_list, DivergData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{

}
__device__
void knComputeAccTRA(ParticleBufferList &buff_list, DivergTenData *self_data, int *cell_offset, int *cell_num, ushort3 cell_pos)
{

}


__global__
void knComputeForceTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{
    int self_idx = threadIdx.x + __umul24(blockIdx.x, blockDim.x) + range.begin;

    if (self_idx >= range.end) return;

    register CFData self_data;
    self_data.pos = buff_list.position_d[self_idx];
    self_data.ev = buff_list.evaluated_velocity[self_idx];

    //    self_data.pos = buff_list.position_d[self_idx];
    //    self_data.ev = buff_list.evaluated_velocity[self_idx];


    self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
    self_data.lplc_color = 0.0f;


    ushort3 cell_pos = ParticlePos2CellPos(self_data.pos, kDevSysPara.inv_cell_size);

    //float3 total_force = make_float3(0.0f, 0.0f, 0.0f);
    register float3 pres_kn = make_float3(0.0f, 0.0f, 0.0f);
    register float3 vis_kn = make_float3(0.0f, 0.0f, 0.0f);






    register ushort3 grid_size = kDevSysPara.grid_size;
    register int cell_offset_;
    register int cell_nump_;

    for (int i = 0; i < 9; i++){
        ushort3 neighbor_pos = cell_pos + make_ushort3(-1, i % 3 - 1, i / 3 % 3 - 1);
        if (neighbor_pos.y < 0 || neighbor_pos.y >= grid_size.y ||
            neighbor_pos.z < 0 || neighbor_pos.z >= grid_size.z) {
            continue;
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
            cell_nump_ = cell_num[nid_mid];
            if (kInvalidCellIdx != nid_left) cell_nump_ += cell_num[nid_left];
            if (kInvalidCellIdx != nid_right) cell_nump_ += cell_num[nid_right];
            knComputeCellForceTRA9(&pres_kn, &vis_kn, buff_list, &self_data, cell_offset_, cell_nump_);
        }
    }

    






    //for (int z = -1; z <= 1; ++z)
    //{
    //for (int y = -1; y <= 1; ++y)
    //{
    //for (int x = -1; x <= 1; ++x)
    //{
    //ushort3 neigbor_cell_pos = cell_pos + make_ushort3(x, y, z);
    //knComputeCellForceTRA(&pres_kn, &vis_kn, buff_list, &self_data, cell_offset, cell_num, neigbor_cell_pos);
    //}
    //}
    //}

    register float3 total_force = pres_kn * kDevSysPara.spiky_value / 2 + vis_kn * kDevSysPara.viscosity * kDevSysPara.visco_value;

    self_data.grad_color *= kDevSysPara.grad_poly6 * kDevSysPara.mass;
    self_data.lplc_color *= kDevSysPara.lplc_poly6 * kDevSysPara.mass;

    self_data.lplc_color = self_data.lplc_color * self_data.pos.w;  // pos.w holds 1/density (loaded from position_d)
    float sur_nor_sq = self_data.grad_color.x * self_data.grad_color.x +
                       self_data.grad_color.y * self_data.grad_color.y +
                       self_data.grad_color.z * self_data.grad_color.z;
    float inv_sur_nor = rsqrtf(sur_nor_sq);
    float sur_nor = sur_nor_sq * inv_sur_nor;
    //buff_list.surface_normal_vector[self_idx] = sur_nor;

    float3 force;
    if (sur_nor > kDevSysPara.surface_normal)
    {
        force = self_data.grad_color * (kDevSysPara.surface_coe * self_data.lplc_color * inv_sur_nor);
    }
    else
    {
        force = make_float3(0.0f, 0.0f, 0.0f);
    }

    total_force *= kDevSysPara.mass;
    buff_list.acceleration[self_idx] = total_force + force;
}

__global__
void knComputeDriftVelocityTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{

}

__global__
void kncomputeVolumeFracTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{

}
__global__
void kncomputeAccelTRA(ParticleBufferList buff_list, int *cell_offset, int *cell_num, ParticleIdxRange range)
{


}
__global__ //__launch_bounds__(128, kDefulatMinBlocksSMS)
void knComputeOtherForceTRAS(ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task)
{

}
__global__ __launch_bounds__(128, kDefulatMinBlocksSMS)
void knComputeOtherForceHybrid(ParticleIdxRange range, ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task, int bt_offset)
{

}




__global__ //__launch_bounds__(128, kDefulatMinBlocksSMS)
void knComputeOtherForceHybrid128(ParticleIdxRange range, ParticleBufferList buff_list, int *cell_offset, int *cell_num, BlockTask *block_task, int bt_offset)
{

}

__global__ //__launch_bounds__(128, kDefulatMinBlocksSMS)
void knComputeOtherForceHybrid128n(ParticleIdxRange range, ParticleBufferList buff_list_n, int *cindex, int *cell_offset, int *cell_num, BlockTask *block_task, int bt_offset)
{

}
template <bool kSmsOnly>
__global__ __launch_bounds__(kHybridBlockThreads, 1024 / kHybridBlockThreads)
void computeForceHybridKernel(
    int *__restrict__ micro_cell_offsets, ParticleIdxRange tra_range,
    ParticleBufferList buffers, int *__restrict__ compact_indices,
    int *__restrict__ cell_offsets,
    int *__restrict__ cell_particle_counts,
    const BlockTask *__restrict__ block_tasks,
    const int *__restrict__ device_sms_task_count,
    const int *__restrict__ device_middle,
    const int *__restrict__ sms_self_indices
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
    , const SameCellForceAccum *__restrict__ same_cell_force_accum
#endif
    )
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
            CFData self_data;
            self_data.pos = __ldg(&buffers.position_d[self_idx]);
            self_data.ev = __ldg(&buffers.evaluated_velocity[self_idx]);
            self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
            self_data.lplc_color = 0.0f;

            const ushort3 micro_cell = ParticlePos2CellPosM(
                self_data.pos, kDevSysPara.inv_cell_size,
                kDevSysPara.grid_size);
            const ushort3 coarse_cell = calCI(micro_cell);
            float3 pressure_sum = make_float3(0.0f, 0.0f, 0.0f);
            float3 viscosity_sum = make_float3(0.0f, 0.0f, 0.0f);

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
                    knComputeCellForceTRA9(
                        &pressure_sum, &viscosity_sum, buffers, &self_data,
                        neighbor_range.begin,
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
                knComputeCellForceTRA9(
                    &pressure_sum, &viscosity_sum, buffers, &self_data,
                    neighbor_range.begin,
                    neighbor_range.end - neighbor_range.begin);
            }
#endif

            float3 total_force =
                pressure_sum * kDevSysPara.half_spiky_value
                + viscosity_sum * kDevSysPara.viscosity_visco_value;
            self_data.grad_color *= kDevSysPara.grad_color_scale;
            self_data.lplc_color *= kDevSysPara.lplc_color_scale;
            self_data.lplc_color *= self_data.pos.w;

            const float surface_normal = sqrtf(
                self_data.grad_color.x * self_data.grad_color.x
                + self_data.grad_color.y * self_data.grad_color.y
                + self_data.grad_color.z * self_data.grad_color.z);
            float3 surface_force = make_float3(0.0f, 0.0f, 0.0f);
            if (surface_normal > kDevSysPara.surface_normal)
            {
                surface_force = self_data.grad_color
                    * kDevSysPara.surface_coe * self_data.lplc_color
                    / surface_normal;
            }

            total_force *= kDevSysPara.mass;
            buffers.acceleration[self_idx] = total_force + surface_force;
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

        float3 pressure_sum = make_float3(0.0f, 0.0f, 0.0f);
        float3 viscosity_sum = make_float3(0.0f, 0.0f, 0.0f);
        CFData self_data;

#if GSPH_USE_REGISTER_SMS && !GSPH_ENABLE_SAME_CELL_PAIR_FORCE && !(GSPH_ENABLE_SMS_LOCAL_MERGE && GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE)
        {
            if (task_index >= __ldg(device_sms_task_count))
                return;

            const int tid = static_cast<int>(threadIdx.x);
            const int warp_id = tid >> 5;
            const int task_lane = tid & (kSmsTaskParticles - 1);
            ushort3 cell_pos;
            {
                const BlockTask task = block_tasks[task_index];
                cell_pos = task.cell_pos;
                const int cell_begin = task.cell_begin;
                const int cell_particle_count = task.cell_particle_count;
                const int raw_self_idx =
                    cell_begin + task.p_offset + task_lane;
                const int cell_end = cell_begin + cell_particle_count;
                const int safe_raw_idx =
                    (raw_self_idx < cell_end) ? raw_self_idx : (cell_end - 1);
                const int safe_self_idx =
                    __ldg(&sms_self_indices[safe_raw_idx]);
                const float4 pos4 = __ldg(&buffers.position_d[safe_self_idx]);
                self_data.pos = make_float4(pos4.x, pos4.y, pos4.z, 0.0f);
                self_data.ev = __ldg(&buffers.evaluated_velocity[safe_self_idx]);
                self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
                self_data.lplc_color = 0.0f;
            }

            __shared__ float4 warp_staging_all[
                kHybridSmsTasksPerBlock * 2 * kForceIndepTileCap];
            __shared__ SmsSharedRowDesc shared_rows[
                kHybridSmsTasksPerBlock][9];

            const float kernel_h = kDevSysPara.kernel;
            const float kernel_h2 = kDevSysPara.kernel_2;
            const float cull_h2 = kernel_h2 * 1.0001f + 1e-12f;
            float4 *warp_staging =
                warp_staging_all + warp_id * (2 * kForceIndepTileCap);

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
                    warp_staging[dst] = cand_pos;
                    warp_staging[kForceIndepTileCap + dst] =
                        __ldg(&buffers.evaluated_velocity[neighbor_idx]);
                }
                staged += __popc(keep_mask);

                if (staged >= kForceIndepFlushBatch)
                {
                    __syncwarp(kFullWarpMask);
                    accumulateForceNeighborBatchFull<
                        kForceIndepTileCap, kForceIndepFlushBatch>(
                        warp_staging, kernel_h, kernel_h2,
                        &pressure_sum, &viscosity_sum, &self_data);
                    staged -= kForceIndepFlushBatch;
                    __syncwarp(kFullWarpMask);
                    if (task_lane < staged)
                    {
                        warp_staging[task_lane] =
                            warp_staging[kForceIndepFlushBatch + task_lane];
                        warp_staging[kForceIndepTileCap + task_lane] =
                            warp_staging[kForceIndepTileCap
                                         + kForceIndepFlushBatch
                                         + task_lane];
                    }
                    __syncwarp(kFullWarpMask);
                }
            }
            if (staged > 0)
            {
                __syncwarp(kFullWarpMask);
                accumulateForceNeighborBatchTail<kForceIndepTileCap>(
                    warp_staging, staged, kernel_h, kernel_h2,
                    &pressure_sum, &viscosity_sum, &self_data);
            }

            const BlockTask out_task = block_tasks[task_index];
            const int raw_out_idx = out_task.cell_begin + out_task.p_offset
                + (threadIdx.x & (kSmsTaskParticles - 1));
            const bool active =
                raw_out_idx < (out_task.cell_begin + out_task.cell_particle_count);
            if (active)
            {
                const int self_idx = __ldg(&sms_self_indices[raw_out_idx]);
                self_data.pos.w = __ldg(&buffers.position_d[self_idx].w);
                float3 total_force =
                    pressure_sum * kDevSysPara.half_spiky_value
                    + viscosity_sum * kDevSysPara.viscosity_visco_value;

                self_data.grad_color *= kDevSysPara.grad_color_scale;
                self_data.lplc_color *= kDevSysPara.lplc_color_scale;
                self_data.lplc_color *= self_data.pos.w;
                float surface_normal_squared =
                    self_data.grad_color.x * self_data.grad_color.x
                    + self_data.grad_color.y * self_data.grad_color.y
                    + self_data.grad_color.z * self_data.grad_color.z;
                float inverse_surface_normal = rsqrtf(surface_normal_squared);
                float surface_normal =
                    surface_normal_squared * inverse_surface_normal;

                float3 surface_force;
                if (surface_normal > kDevSysPara.surface_normal)
                {
                    surface_force = self_data.grad_color
                        * (kDevSysPara.surface_coe * self_data.lplc_color
                           * inverse_surface_normal);
                }
                else
                {
                    surface_force = make_float3(0.0f, 0.0f, 0.0f);
                }

                total_force *= kDevSysPara.mass;
                buffers.acceleration[self_idx] = total_force + surface_force;
            }
            return;
        }
#endif

        const BlockTask task = block_tasks[task_index];

        ushort3 cell_pos = task.cell_pos;
        (void)cell_pos;

        const int cell_begin = task.cell_begin;
        const int cell_particle_count = task.cell_particle_count;
        int self_idx = cell_begin + task.p_offset
            + (threadIdx.x & (kSmsTaskParticles - 1));

        int cell_end = cell_begin + cell_particle_count;
        const bool active = self_idx < cell_end;

#if GSPH_USE_REGISTER_SMS
        const int pair_first_idx = block_tasks[first_task_index].cell_begin
            + block_tasks[first_task_index].p_offset;
        const int fallback_self_idx =
            (task.p_offset < cell_particle_count)
                ? (cell_end - 1) : pair_first_idx;
        const int safe_self_idx = active ? self_idx : fallback_self_idx;
        self_data.pos = __ldg(&buffers.position_d[safe_self_idx]);
        self_data.ev = __ldg(&buffers.evaluated_velocity[safe_self_idx]);
        self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
        self_data.lplc_color = 0.0f;
#else
        if (active)
        {
            self_data.pos = __ldg(&buffers.position_d[self_idx]);
            self_data.ev = __ldg(&buffers.evaluated_velocity[self_idx]);
            self_data.grad_color = make_float3(0.0f, 0.0f, 0.0f);
            self_data.lplc_color = 0.0f;
        }
#endif

#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
        const bool same_cell_pair_handled =
            cell_particle_count <= kSameCellPairCapacity;
        if (same_cell_pair_handled)
        {
            const int pair_self_idx = active ? self_idx : cell_end - 1;
            const SameCellForceAccum pair_sum =
                same_cell_force_accum[pair_self_idx];
            pressure_sum = pair_sum.pressure;
            viscosity_sum = pair_sum.viscosity;
            self_data.grad_color = pair_sum.gradient;
            self_data.lplc_color = pair_sum.laplacian;
        }
#endif

#if GSPH_USE_REGISTER_SMS
#if !GSPH_ENABLE_SAME_CELL_PAIR_FORCE && !(GSPH_ENABLE_SMS_LOCAL_MERGE && GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE)
        // Handled above.
#else
        // Fallback for experimental GSPH_ENABLE_SAME_CELL_PAIR_FORCE or
        // GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE configurations.
        {
            __shared__ SmsNeighborIterator neighbor_iterator;
            __shared__ float4 neighbor_positions[kSmsBlockThreads];
            __shared__ float4 neighbor_velocities[kSmsBlockThreads];
#if GSPH_ENABLE_SMS_LOCAL_MERGE && GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE
            __shared__ SmsSharedIteratorState shared_iterator_state;
            const bool share_neighbor_space =
                block_tasks[first_task_index].isSame != 0;
#else
            constexpr bool share_neighbor_space = false;
#endif

            if (share_neighbor_space)
            {
#if GSPH_ENABLE_SMS_LOCAL_MERGE && GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE
                const unsigned int paired_bounds =
                    block_tasks[first_task_index].paired_bounds;
                neighbor_iterator.initializeShared(
                    paired_bounds & 3,
                    (paired_bounds >> 2) & 3,
                    (paired_bounds >> 4) & 3,
                    (paired_bounds >> 6) & 3,
                    (paired_bounds >> 8) & 3,
                    (paired_bounds >> 10) & 3,
                    micro_cell_offsets,
                    cell_pos, kDevSysPara.grid_size,
                    shared_iterator_state);
                while (true)
                {
                    int neighbor_begin = 0;
                    const int neighbor_count =
                        neighbor_iterator.nextSharedBatch(
                            micro_cell_offsets, neighbor_begin,
                            shared_iterator_state);
                    if (neighbor_count == 0) break;

                    if (threadIdx.x < neighbor_count)
                    {
                        const int neighbor_idx =
                            neighbor_begin + threadIdx.x;
                        neighbor_positions[threadIdx.x] = __ldg(
                            &buffers.position_d[neighbor_idx]);
                        neighbor_velocities[threadIdx.x] = __ldg(
                            &buffers.evaluated_velocity[neighbor_idx]);
                    }
                    __syncthreads();
                    if (active)
                    {
                        accumulateForceNeighborBatch(
                            neighbor_positions, neighbor_velocities, 0,
                            &pressure_sum, &viscosity_sum, &self_data,
                            neighbor_count
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
                            , neighbor_begin, cell_begin, cell_end,
                            same_cell_pair_handled
#endif
                            );
                    }
                    __syncthreads();
                }
#endif
            }
            else
            {
                const bool warp_has_work =
                    task.p_offset < cell_particle_count;
                if (warp_has_work)
                {
                    int iterator_cell;
                    int iterator_offset;
                    int iterator_segment;
                    neighbor_iterator.initialize(
                        task.xxi, task.xxx, task.yyi, task.yyy,
                        task.zzi, task.zzz, micro_cell_offsets,
                        cell_pos, kDevSysPara.grid_size,
                        iterator_cell, iterator_offset,
                        iterator_segment);
                    while (true)
                    {
                        const int task_lane =
                            threadIdx.x & (kSmsTaskParticles - 1);
                        int neighbor_begin = 0;
                        int neighbor_count = neighbor_iterator.nextBatch(
                            micro_cell_offsets, neighbor_begin,
                            iterator_cell, iterator_offset,
                            iterator_segment);
                        if (neighbor_count == 0) break;

                        if (task_lane < neighbor_count)
                        {
                            const int neighbor_idx =
                                neighbor_begin + task_lane;
                            neighbor_positions[threadIdx.x] = __ldg(
                                &buffers.position_d[neighbor_idx]);
                            neighbor_velocities[threadIdx.x] = __ldg(
                                &buffers.evaluated_velocity[neighbor_idx]);
                        }
                        const int task_base = threadIdx.x - task_lane;
                        __syncwarp(kFullWarpMask);
                        accumulateForceNeighborBatch(
                            neighbor_positions, neighbor_velocities,
                            task_base, &pressure_sum, &viscosity_sum,
                            &self_data, neighbor_count
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
                            , neighbor_begin, cell_begin, cell_end,
                            same_cell_pair_handled
#endif
                            );
                        __syncwarp(kFullWarpMask);
                    }
                }
            }
        }
#endif
#else
        // Original shared-memory SMS path for both same-cell and different-cell tasks.
        const int is_same = task.isSame;
        const unsigned int iteration_bounds = is_same != 0
            ? block_tasks[first_task_index].paired_bounds
            : task.paired_bounds;
        __shared__ SimForSharedData128 shared_data;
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
                knComputeCellForceSMS64(
                    is_same, &pressure_sum, &viscosity_sum,
                    &shared_data, &self_data, neighbor_count);
            }
        }
#endif

        if (active)
        {
            float3 total_force =
                pressure_sum * kDevSysPara.half_spiky_value
                + viscosity_sum * kDevSysPara.viscosity_visco_value;

            self_data.grad_color *= kDevSysPara.grad_color_scale;
            self_data.lplc_color *= kDevSysPara.lplc_color_scale;

            // position_d.w, loaded into self_data.pos.w, stores 1/density.
            self_data.lplc_color *= self_data.pos.w;
            float surface_normal_squared =
                self_data.grad_color.x * self_data.grad_color.x
                + self_data.grad_color.y * self_data.grad_color.y
                + self_data.grad_color.z * self_data.grad_color.z;
            float inverse_surface_normal = rsqrtf(surface_normal_squared);
            float surface_normal =
                surface_normal_squared * inverse_surface_normal;

            float3 surface_force;
            if (surface_normal > kDevSysPara.surface_normal)
            {
                surface_force = self_data.grad_color
                    * (kDevSysPara.surface_coe * self_data.lplc_color
                       * inverse_surface_normal);
            }
            else
            {
                surface_force = make_float3(0.0f, 0.0f, 0.0f);
            }

            total_force *= kDevSysPara.mass;
            buffers.acceleration[self_idx] = total_force + surface_force;
        }
    }
}

void launchForceHybridKernel(
    int block_count, bool sms_only, int *micro_cell_offsets,
    ParticleIdxRange tra_range, ParticleBufferList buffers,
    int *compact_indices, int *cell_offsets, int *cell_particle_counts,
    const BlockTask *block_tasks, const int *device_sms_task_count,
    const int *device_middle, const int *sms_self_indices
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
    , const SameCellForceAccum *same_cell_force_accum
#endif
    )
{
    if (sms_only)
    {
        computeForceHybridKernel<true><<<block_count, kHybridBlockThreads>>>(
            micro_cell_offsets, tra_range, buffers, compact_indices,
            cell_offsets, cell_particle_counts, block_tasks,
            device_sms_task_count, device_middle, sms_self_indices
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
            , same_cell_force_accum
#endif
            );
    }
    else
    {
        computeForceHybridKernel<false><<<block_count, kHybridBlockThreads>>>(
            micro_cell_offsets, tra_range, buffers, compact_indices,
            cell_offsets, cell_particle_counts, block_tasks,
            device_sms_task_count, device_middle, sms_self_indices
#if GSPH_ENABLE_SAME_CELL_PAIR_FORCE
            , same_cell_force_accum
#endif
            );
    }
}
}
