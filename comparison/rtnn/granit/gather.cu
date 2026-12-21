#include "solver/kernel_common.cuh"

namespace sph {
namespace {

// One warp owns a CSR row. The default lattice has > 2^32 directed edges.
constexpr unsigned kThreads = 128;
constexpr unsigned kRows = kThreads / 32;
using Offset = unsigned long long;

template<class T>
__device__ __forceinline__ T warpSum(T x)
{
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        x += __shfl_down_sync(kFullWarpMask, x, delta);
    return x;
}

__device__ __forceinline__ float3 warpSum(float3 v)
{
    return make_float3(warpSum(v.x), warpSum(v.y), warpSum(v.z));
}

__device__ __forceinline__ float3 xyz(const float4 *p)
{
    // Density writes position.w concurrently. Only the coordinates are read-only.
    return make_float3(__ldg(&p->x), __ldg(&p->y), __ldg(&p->z));
}

__device__ __forceinline__ float normSquared(float3 v)
{
    return v.x * v.x + v.y * v.y + v.z * v.z;
}

__device__ __forceinline__ bool supported(float r2, float h2)
{
    // The Verlet skin may admit extra candidates. Recheck on both passes.
    return r2 >= kFloatSmall && r2 <= h2;
}

__global__ void densityKernel(ParticleBufferList buffers, SystemParameter s, unsigned n,
                              const Offset *__restrict__ offsets, const unsigned *__restrict__ ids,
                              unsigned *__restrict__ counts)
{
    const unsigned i = blockIdx.x * kRows + threadIdx.x / 32;
    if (i >= n) return;
    const unsigned lane = threadIdx.x & 31;
    const float3 self = xyz(buffers.position_d + i);
    const Offset end = offsets[i + 1];
    unsigned hits = 0;
    float sum = 0.f;
    #pragma unroll 2
    for (Offset k = offsets[i] + lane; k < end; k += 32)
    {
        const float r2 = normSquared(self - xyz(buffers.position_d + ids[k]));
        if (!supported(r2, s.kernel_2)) continue;
        sum += powf_3(s.kernel_2 - r2);
        ++hits;
    }
    sum = warpSum(sum);
#if !GSPH_COMPARE_CSR
    hits = warpSum(hits);
#endif
    if (lane) return;

    const float rho = sum * s.density_scale + s.self_density;
#if !GSPH_COMPARE_CSR
    counts[i] = hits;
#endif
    buffers.position_d[i].w = __fdividef(1.f, rho < kFloatSmall ? s.rest_density : rho);
    buffers.evaluated_velocity[i].w = (powf_7(rho * s.inv_rest_density) - 1.f) * s.gas_constant;
}

__global__ void forceKernel(ParticleBufferList buffers, SystemParameter s, unsigned n,
                            const Offset *__restrict__ offsets, const unsigned *__restrict__ ids)
{
    const unsigned i = blockIdx.x * kRows + threadIdx.x / 32;
    if (i >= n) return;
    const unsigned lane = threadIdx.x & 31;
    const float4 self = __ldg(buffers.position_d + i);
    const float4 velocity = __ldg(buffers.evaluated_velocity + i);
    const Offset end = offsets[i + 1];
    float3 pressure{}, viscosity{}, gradient{};
    float laplacian = 0.f;
    #pragma unroll 2
    for (Offset k = offsets[i] + lane; k < end; k += 32)
    {
        const unsigned j = ids[k];
        const float4 pos = __ldg(buffers.position_d + j);
        const float3 d = cal_rePos(pos, self);
        const float r2 = normSquared(d);
        if (!supported(r2, s.kernel_2)) continue;

        const float4 other = __ldg(buffers.evaluated_velocity + j);
        const float inv_r = rsqrtf(r2);
        const float q = s.kernel - r2 * inv_r;
        const float weight = pos.w * (velocity.w + other.w) * q * q;
        pressure -= d * (weight * inv_r);
        viscosity += cal_rePos(velocity, other) * (pos.w * q);
        const float t = s.kernel_2 - r2;
        gradient += d * (pos.w * powf_2(t));
        laplacian += pos.w * t * (r2 - 0.75f * t);
    }
    pressure = warpSum(pressure);
    viscosity = warpSum(viscosity);
    gradient = warpSum(gradient);
    laplacian = warpSum(laplacian);
    if (lane) return;

    float3 force = pressure * s.half_spiky_value + viscosity * s.viscosity_visco_value;
    gradient *= s.grad_color_scale;
    laplacian *= s.lplc_color_scale;
    laplacian *= self.w;
    const float norm2 = normSquared(gradient);
    const float inv_norm = rsqrtf(norm2);
    float3 surface{};
    if (norm2 * inv_norm > s.surface_normal)
        surface = gradient * (s.surface_coe * laplacian * inv_norm);
    buffers.acceleration[i] = force * s.mass + surface;
}

} // namespace

void granitDensity(ParticleBufferList buffers, SystemParameter physics, unsigned n,
                   const unsigned long long *offsets, const unsigned *ids,
                   unsigned *counts, cudaStream_t stream)
{
    if (!n) return;
    densityKernel<<<1 + (n - 1) / kRows, kThreads, 0, stream>>>(
        buffers, physics, n, offsets, ids, counts);
    CUDA_SAFE_CALL(cudaGetLastError());
}

void granitForce(ParticleBufferList buffers, SystemParameter physics, unsigned n,
                 const unsigned long long *offsets, const unsigned *ids, cudaStream_t stream)
{
    if (!n) return;
    forceKernel<<<1 + (n - 1) / kRows, kThreads, 0, stream>>>(
        buffers, physics, n, offsets, ids);
    CUDA_SAFE_CALL(cudaGetLastError());
}

} // namespace sph
