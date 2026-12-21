#pragma once

// Experimental list-free consumers of the PeriDyno hash. These kernels are
// not part of upstream PeriDyno. Both evaluate the project's FP32 SPH model.
#include "hash.h"
#include "solver/kernel_common.cuh"

namespace sph::peri {

template<bool Force>
__device__ __forceinline__ float4 position(const float4 *p)
{
    if constexpr (Force) return __ldg(p);
    // Other density threads update the reciprocal density in w.
    return make_float4(__ldg(&p->x), __ldg(&p->y), __ldg(&p->z), 0.f);
}

template<bool Force, bool Audit>
struct Sums
{
    float4 self{}, v{};
    float3 pressure{}, viscosity{}, gradient{};
    float laplacian = 0, density = 0;
    unsigned hits = 0;
    unsigned long long fingerprint = 0;

    __device__ __forceinline__ void consume(const float4 &p, const float4 *velocity, unsigned slot,
                                            const SystemParameter &s)
    {
        const float3 delta = cal_rePos(p, self);
        const float r2 = delta.x*delta.x + delta.y*delta.y + delta.z*delta.z;
        if (r2 < kFloatSmall || r2 > s.kernel_2) return;
        const float t = s.kernel_2 - r2;
        if constexpr (Force)
        {
            const float4 other = velocity[slot];
            const float inv = rsqrtf(r2);
            const float q = s.kernel - r2 * inv;
            const float weight = p.w * (v.w + other.w) * q * q;
            pressure -= delta * (weight * inv);
            viscosity += cal_rePos(v, other) * (p.w * q);
            gradient += delta * (p.w * powf_2(t));
            laplacian += p.w * t * (r2 - 0.75f * t);
        }
        else
        {
            density += powf_3(t);
            if constexpr (Audit)
            {
                hits++;
                fingerprint += audit::mixId(__float_as_uint(p.w));
            }
        }
    }

    __device__ __forceinline__ void finish(unsigned i, ParticleBufferList b, const SystemParameter &s,
                                           const unsigned *input, audit::Row *rows)
    {
        if constexpr (Force)
        {
            float3 result = (pressure * s.half_spiky_value + viscosity * s.viscosity_visco_value) * s.mass;
            gradient *= s.grad_color_scale;
            const float norm2 = gradient.x*gradient.x + gradient.y*gradient.y + gradient.z*gradient.z;
            const float inv = rsqrtf(norm2);
            if (norm2 * inv > s.surface_normal)
                result += gradient * (s.surface_coe * (laplacian * s.lplc_color_scale * self.w) * inv);
            b.acceleration[i] = result;
        }
        else
        {
            const float rho = density * s.density_scale + s.self_density;
            b.position_d[i].w = __fdividef(1.f, rho < kFloatSmall ? s.rest_density : rho);
            b.evaluated_velocity[i].w = (powf_7(rho * s.inv_rest_density) - 1.f) * s.gas_constant;
            if constexpr (Audit) rows[i] = {input ? input[i] : i, hits, fingerprint};
        }
    }
};

// Retain the upstream query assignment, cell order and ID indirection.
template<bool Force, bool Audit>
__device__ __forceinline__ void visit27(PeriGrid hash, ParticleBufferList b, const SystemParameter &s,
                                        Sums<Force, Audit> &sum, const unsigned *input)
{
    const int3 cell = hash.getIndex3(sum.self);
    for (int k = 0; k < 27; ++k)
    {
        const int c = hash.getIndex(cell.x + offset_nq[k][0], cell.y + offset_nq[k][1],
                                    cell.z + offset_nq[k][2]);
        if (c < 0) continue;
        const int size = hash.getCounter(c);
        for (int j = 0; j < size; ++j)
        {
            const unsigned id = hash.getParticleId(c, j);
            float4 p = position<Force>(b.position_d + id);
            if constexpr (Audit) p.w = __uint_as_float(input ? input[id] : id);
            sum.consume(p, b.evaluated_velocity, id, s);
        }
    }
}

constexpr int batch = 32;
constexpr int capacity = batch + 31;

__device__ __forceinline__ float gap(float x, float lo, float hi)
{
    return fmaxf(0.f, fmaxf(x - hi, lo - x));
}

// Optional optimization specific to this comparison. Share the union of
// nearby hash buckets within each warp, then reject candidates against its
// position bounds. The final support check is still per particle.
template<bool Force, bool Audit>
__device__ __forceinline__ void visitTiled(PeriGrid hash, ParticleBufferList b, const SystemParameter &s,
                                           Sums<Force, Audit> &sum, const unsigned *input, float4 *tile)
{
    const unsigned lane = threadIdx.x & 31;
    const unsigned mask = 0xffffffffu;
    float3 lo, hi;
    computeWarpPositionBounds(sum.self, lo, hi);
    const int3 a = hash.getIndex3(make_float4(lo.x, lo.y, lo.z, 0));
    const int3 z = hash.getIndex3(make_float4(hi.x, hi.y, hi.z, 0));
    if (z.x - a.x > 2 || z.y - a.y > 2 || z.z - a.z > 2)
    {
        // Spatially dispersed tails are cheaper to visit independently.
        visit27(hash, b, s, sum, input);
        return;
    }

    int staged = 0;
    float4 *vel = Force ? tile + capacity : nullptr;
    const float limit = s.kernel_2 * 1.0001f + kFloatSmall;
    for (int iz = a.z - 1; iz <= z.z + 1; ++iz)
    for (int iy = a.y - 1; iy <= z.y + 1; ++iy)
    for (int ix = a.x - 1; ix <= z.x + 1; ++ix)
    {
        const int c = hash.getIndex(ix, iy, iz);
        if (c < 0) continue;
        const int size = hash.getCounter(c);
        for (int j = 0; j < size; j += 32)
        {
            const int k = j + lane;
            const bool valid = k < size;
            const unsigned id = valid ? hash.getParticleId(c, k) : 0;
            float4 p = valid ? position<Force>(b.position_d + id) : float4{};
            const float x = gap(p.x, lo.x, hi.x);
            const float y = gap(p.y, lo.y, hi.y);
            const float zz = gap(p.z, lo.z, hi.z);
            const bool keep = valid && x*x + y*y + zz*zz <= limit;
            const unsigned active = __ballot_sync(mask, keep);
            const int slot = staged + __popc(active & ((1u << lane) - 1));
            if (keep)
            {
                if constexpr (Audit) p.w = __uint_as_float(input ? input[id] : id);
                tile[slot] = p;
                if constexpr (Force) vel[slot] = __ldg(b.evaluated_velocity + id);
            }
            staged += __popc(active);
            if (staged < batch) continue;
            __syncwarp(mask);
            #pragma unroll 2
            for (int t = 0; t < batch; ++t) sum.consume(tile[t], vel, t, s);
            __syncwarp(mask);
            staged -= batch;
            if (lane < staged)
            {
                tile[lane] = tile[batch + lane];
                if constexpr (Force) vel[lane] = vel[batch + lane];
            }
            __syncwarp(mask);
        }
    }
    __syncwarp(mask);
    for (int j = 0; j < staged; ++j) sum.consume(tile[j], vel, j, s);
}

template<bool Force, bool Audit, bool Tiled>
__global__ void gather(ParticleBufferList b, const SystemParameter s, unsigned n, PeriGrid hash,
                       const unsigned *input, audit::Row *rows)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((i & ~31u) >= n) return;
    const unsigned own = min(i, n - 1);
    Sums<Force, Audit> sum;
    sum.self = position<Force>(b.position_d + own);
    if constexpr (Force) sum.v = __ldg(b.evaluated_velocity + own);
    if constexpr (Tiled)
    {
        constexpr unsigned stride = capacity * (Force ? 2 : 1);
        __shared__ float4 tiles[4 * stride];
        visitTiled(hash, b, s, sum, input, tiles + (threadIdx.x / 32) * stride);
    }
    else if (i < n) visit27(hash, b, s, sum, input);
    if (i < n) sum.finish(i, b, s, input, rows);
}

} // namespace sph::peri
