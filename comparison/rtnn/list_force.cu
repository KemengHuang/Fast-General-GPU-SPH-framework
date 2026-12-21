#include "rtnn_params.h"
#include "core/cuda_call_check.h"
#include "core/cuda_math.cuh"

namespace sph {
namespace {

__device__ float reduceWarp(float value)
{
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, offset);
    return value;
}

template<bool Transposed>
__global__ void listForceKernel(RtnnParams params, unsigned int count)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int ray = Transposed ? tid : tid / 32;
    if (ray >= count) return;

    const unsigned int i = params.ray_to_query ? __ldg(params.ray_to_query + ray) : ray;
    const unsigned int n = __ldg(params.neighbor_counts + i);
    // OptiX handles the entire row on overflow, with no partial contribution here.
    if (n > params.capacity) return;

    const auto &s = params.physics;
    const float4 self = __ldg(params.position_d + i);
    const float4 velocity = __ldg(params.evaluated_velocity + i);
    float3 pressure = {};
    float3 viscosity = {};
    float3 gradient = {};
    float laplacian = 0.0f;

    // One warp per query coalesces the reads of a query-major list.
    const size_t base = Transposed
        ? static_cast<size_t>(ray >> 5) * params.capacity * 32 + (ray & 31)
        : static_cast<size_t>(i) * params.capacity;
    #pragma unroll 2
    for (unsigned int k = Transposed ? 0u : (tid & 31); k < n; k += Transposed ? 1 : 32)
    {
        const unsigned int j = __ldg(params.neighbors + base + static_cast<size_t>(k) * (Transposed ? 32 : 1));
        const float4 pos = __ldg(params.position_d + j);
        const float4 other = __ldg(params.evaluated_velocity + j);
        const float3 d = make_float3(self.x - pos.x, self.y - pos.y, self.z - pos.z);
        // The density trace already tested the exact squared distance cutoff.
        const float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
        const float inv_r = rsqrtf(r2);
        const float q = s.kernel - r2 * inv_r;
        const float pressure_weight = pos.w * (velocity.w + other.w) * q * q;
        pressure -= d * (pressure_weight * inv_r);

        const float3 dv = make_float3(other.x - velocity.x, other.y - velocity.y,
                                      other.z - velocity.z);
        viscosity += dv * (pos.w * q);

        const float t = s.kernel_2 - r2;
        gradient += d * (pos.w * (t * t));
        laplacian += pos.w * t * (r2 - 0.75f * t);
    }

    if constexpr (!Transposed)
    {
        pressure = make_float3(reduceWarp(pressure.x), reduceWarp(pressure.y), reduceWarp(pressure.z));
        viscosity = make_float3(reduceWarp(viscosity.x), reduceWarp(viscosity.y), reduceWarp(viscosity.z));
        gradient = make_float3(reduceWarp(gradient.x), reduceWarp(gradient.y), reduceWarp(gradient.z));
        laplacian = reduceWarp(laplacian);
        if (tid & 31) return;
    }
    float3 force = pressure * s.half_spiky_value + viscosity * s.viscosity_visco_value;
    gradient *= s.grad_color_scale;
    laplacian *= s.lplc_color_scale;
    laplacian *= self.w;
    const float norm2 = gradient.x * gradient.x + gradient.y * gradient.y + gradient.z * gradient.z;
    const float inv_norm = rsqrtf(norm2);
    float3 surface = {};
    if (norm2 * inv_norm > s.surface_normal)
        surface = gradient * (s.surface_coe * laplacian * inv_norm);
    force *= s.mass;
    params.acceleration[i] = force + surface;
}

} // namespace

void listForce(const RtnnParams &params, unsigned int count, cudaStream_t stream)
{
    if (count == 0) return;
    constexpr unsigned int threads = 128;
    if (params.transposed)
        listForceKernel<true><<<1 + (count - 1) / threads, threads, 0, stream>>>(params, count);
    else
        listForceKernel<false><<<1 + (count - 1) / (threads / 32), threads, 0, stream>>>(params, count);
    CUDA_SAFE_CALL(cudaGetLastError());
}

} // namespace sph
