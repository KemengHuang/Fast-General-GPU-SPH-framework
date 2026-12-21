// Port of GPUOpen HIPRTSDK sample 16's point query and two on-hit gathers.
// Copyright (c) 2021-2023 Advanced Micro Devices, Inc. See LICENSE.
// Physics and support semantics match the production SMS/TRA solver.
#include <optix.h>
#include "params.h"
#include "core/cuda_math.cuh"

extern "C" {
__constant__ sph::HiprtOptixParams params;
}

static __device__ __forceinline__ unsigned query()
{
    const unsigned ray = optixGetLaunchIndex().x;
    return params.order ? params.order[ray] : ray;
}

static __device__ __forceinline__ float3 position(unsigned i)
{
    // Avoid reading w while other density rays are storing inverse densities.
    const float4 *p = params.positions + i;
    return make_float3(__ldg(&p->x), __ldg(&p->y), __ldg(&p->z));
}

static __device__ __forceinline__ float norm2(float3 d)
{
    return d.x*d.x + d.y*d.y + d.z*d.z;
}

static __device__ __forceinline__ bool inSupport(float r2)
{
    return r2 >= kFloatSmall && r2 <= params.physics.kernel_2;
}

template<bool Fused>
static __device__ __forceinline__ void traceDensity()
{
    const unsigned i = query();
    unsigned sum = 0, count = 0;
    optixTrace(params.handle, position(i), make_float3(0, 0, 1), 0.f, 0.f, 0.f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | (Fused ? OPTIX_RAY_FLAG_DISABLE_ANYHIT : 0),
               0, 1, 0, sum, count);
    const auto &p = params.physics;
    const float rho = __uint_as_float(sum) * p.density_scale + p.self_density;
    const float r = rho * p.inv_rest_density;
    params.positions[i].w = __fdividef(1.f, rho < kFloatSmall ? p.rest_density : rho);
    params.velocities[i].w = (r*r*r*r*r*r*r - 1.f) * p.gas_constant;
#if !GSPH_SKIP_COUNTS
    params.counts[i] = count;
#endif
}

static __device__ __forceinline__ void addDensity(float r2)
{
    const float t = params.physics.kernel_2 - r2;
    optixSetPayload_0(__float_as_uint(__uint_as_float(optixGetPayload_0()) + t*t*t));
#if !GSPH_SKIP_COUNTS
    optixSetPayload_1(optixGetPayload_1() + 1u);
#endif
}

template<bool Fused>
static __device__ __forceinline__ void traceForce()
{
    const unsigned i = query();
    const float4 v = params.velocities[i];
    unsigned px=0, py=0, pz=0, vx=0, vy=0, vz=0, gx=0, gy=0, gz=0, lap=0;
    unsigned x=__float_as_uint(v.x), y=__float_as_uint(v.y), z=__float_as_uint(v.z), p=__float_as_uint(v.w);
    // Ten separate FP32 sums, plus four invariant inputs. No per-ray local array.
    optixTrace(params.handle, position(i), make_float3(0, 0, 1), 0.f, 0.f, 0.f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | (Fused ? OPTIX_RAY_FLAG_DISABLE_ANYHIT : 0),
               0, 1, 0, px,py,pz,vx,vy,vz,gx,gy,gz,lap,x,y,z,p);
    const auto &s = params.physics;
    const float3 pressure = make_float3(__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz));
    const float3 visc = make_float3(__uint_as_float(vx), __uint_as_float(vy), __uint_as_float(vz));
    const float3 grad = make_float3(__uint_as_float(gx), __uint_as_float(gy), __uint_as_float(gz)) * s.grad_color_scale;
    const float l = __uint_as_float(lap) * s.lplc_color_scale * params.positions[i].w;
    const float g2 = norm2(grad);
    const float inv = rsqrtf(g2);
    float3 force = (pressure * s.half_spiky_value + visc * s.viscosity_visco_value) * s.mass;
    if (g2 * inv > s.surface_normal) force += grad * (s.surface_coe * l * inv);
    // advance() applies the self inverse density exactly once.
    params.accelerations[i] = force;
}

static __device__ __forceinline__ void addForce(float3 d, float r2, float invDensity)
{
    const float4 v = params.velocities[optixGetPrimitiveIndex()];
    const float invR = rsqrtf(r2);
    const float q = params.physics.kernel - r2 * invR;
    const float wp = invDensity * (__uint_as_float(optixGetPayload_13()) + v.w) * q*q*invR;
    const float wv = invDensity * q;
    const float t = params.physics.kernel_2 - r2;
    const float wg = invDensity * (t*t);
#define ADD(slot, term) optixSetPayload_##slot(__float_as_uint(__uint_as_float(optixGetPayload_##slot()) + (term)))
    ADD(0, -d.x * wp);
    ADD(1, -d.y * wp);
    ADD(2, -d.z * wp);
    ADD(3, (v.x - __uint_as_float(optixGetPayload_10())) * wv);
    ADD(4, (v.y - __uint_as_float(optixGetPayload_11())) * wv);
    ADD(5, (v.z - __uint_as_float(optixGetPayload_12())) * wv);
    ADD(6, d.x * wg);
    ADD(7, d.y * wg);
    ADD(8, d.z * wg);
    ADD(9, invDensity * t * (r2 - .75f*t));
#undef ADD
}

// Map the tutorial's custom-intersection / getNextHit loop to the OptiX
// intersection / any-hit pair. Ignore every accepted hit to keep traversing.
extern "C" __global__ void __raygen__density() { traceDensity<false>(); }
extern "C" __global__ void __raygen__force() { traceForce<false>(); }

extern "C" __global__ void __intersection__density()
{
    const float r2 = norm2(optixGetWorldRayOrigin() - position(optixGetPrimitiveIndex()));
    if (inSupport(r2)) optixReportIntersection(0.f, 0, __float_as_uint(r2));
}

extern "C" __global__ void __anyhit__density()
{
    addDensity(__uint_as_float(optixGetAttribute_0()));
    optixIgnoreIntersection();
}

extern "C" __global__ void __intersection__force()
{
    const float3 d = optixGetWorldRayOrigin() - position(optixGetPrimitiveIndex());
    const float r2 = norm2(d);
    if (inSupport(r2))
        optixReportIntersection(0.f, 0, __float_as_uint(r2), __float_as_uint(d.x),
                                __float_as_uint(d.y), __float_as_uint(d.z));
}

extern "C" __global__ void __anyhit__force()
{
    const float3 d = make_float3(__uint_as_float(optixGetAttribute_1()),
                                 __uint_as_float(optixGetAttribute_2()),
                                 __uint_as_float(optixGetAttribute_3()));
    addForce(d, __uint_as_float(optixGetAttribute_0()), params.positions[optixGetPrimitiveIndex()].w);
    optixIgnoreIntersection();
}

// Optional controlled variant: combine callback and reduction in the custom
// intersection program. No accepted hit, termination, or bounded neighbor list.
extern "C" __global__ void __raygen__density_fused() { traceDensity<true>(); }
extern "C" __global__ void __raygen__force_fused() { traceForce<true>(); }

extern "C" __global__ void __intersection__density_fused()
{
    const float r2 = norm2(optixGetWorldRayOrigin() - position(optixGetPrimitiveIndex()));
    if (inSupport(r2)) addDensity(r2);
}

extern "C" __global__ void __intersection__force_fused()
{
    const float4 p = params.positions[optixGetPrimitiveIndex()];
    const float3 d = optixGetWorldRayOrigin() - make_float3(p.x, p.y, p.z);
    const float r2 = norm2(d);
    if (inSupport(r2)) addForce(d, r2, p.w);
}
