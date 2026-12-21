// Adapted from RTNN's camera.cu and geometry.cu (see NOTICE).
// Keep the point-in-AABB trace, but reduce all precise hits into SPH accumulators.
#include <optix.h>
#include "rtnn_params.h"
#include "core/cuda_math.cuh"

extern "C" {
__constant__ sph::RtnnParams params;
}

static __forceinline__ __device__ float squaredNorm(float3 d)
{
    return d.x * d.x + d.y * d.y + d.z * d.z;
}

static __forceinline__ __device__ bool inSupport(float r2)
{
    return r2 >= kFloatSmall && r2 <= params.physics.kernel_2;
}

static __forceinline__ __device__ unsigned queryIndex()
{
    const unsigned ray = optixGetLaunchIndex().x;
    return params.ray_to_query ? params.ray_to_query[ray] : ray;
}

// RTNN paper, Section 4 and Listing 2. Search points are already in
// Morton order, so the first leaf ID is a spatial key for each query.
extern "C" __global__ void __raygen__first_hit()
{
    const unsigned ray = optixGetLaunchIndex().x;
    unsigned key = ray;
    optixTrace(params.handle, params.points[ray], make_float3(1, 0, 0),
               0.0f, 1.e-16f, 0.0f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
               OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 0, key);
    params.first_hit[ray] = key;
}

extern "C" __global__ void __intersection__first_hit()
{
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixReportIntersection(5.e-17f, 0);
}

static __forceinline__ __device__ void saveNeighbor(unsigned int index)
{
    if (index >= params.capacity) return;
    const unsigned ray = optixGetLaunchIndex().x;
    const size_t slot = (static_cast<size_t>(ray >> 5) * params.capacity + index)
                      * 32 + (ray & 31);
    params.neighbors[slot] = optixGetPrimitiveIndex();
}

static __forceinline__ __device__ void finishList(
    unsigned i, unsigned count, unsigned a, unsigned b, unsigned c)
{
    if (!params.transposed && count <= params.capacity && (count & 3))
    {
        unsigned *tail = params.neighbors + size_t(i) * params.capacity + (count & ~3u);
        tail[0] = a;
        if ((count & 3) > 1) tail[1] = b;
        if ((count & 3) > 2) tail[2] = c;
    }
    params.neighbor_counts[i] = count;
}

static __forceinline__ __device__ void recordHit()
{
    const unsigned count = optixGetPayload_0();
    if (params.transposed)
        saveNeighbor(count);
    else if (count < params.capacity)
    {
        // RTNN's original query-major output, using 64-bit addressing and
        // four IDs per store. Keep up to three pending IDs in the payload.
        const unsigned j = optixGetPrimitiveIndex();
        switch (count & 3u)
        {
        case 0: optixSetPayload_1(j); break;
        case 1: optixSetPayload_2(j); break;
        case 2: optixSetPayload_3(j); break;
        default:
            const size_t slot = size_t(optixGetPayload_4()) * params.capacity + count - 3;
            *reinterpret_cast<uint4 *>(params.neighbors + slot) =
                make_uint4(optixGetPayload_1(), optixGetPayload_2(), optixGetPayload_3(), j);
        }
    }
    optixSetPayload_0(count + 1u);
}

// Separate fixed-input benchmark, returning all neighbor IDs without SPH work.
extern "C" __global__ void __raygen__range()
{
    const unsigned i = queryIndex();
    unsigned count = 0, a = 0, b = 0, c = 0, query = i;
    optixTrace(params.handle, params.points[i], make_float3(1, 0, 0),
               0.0f, 1.e-16f, 0.0f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 0, count, a, b, c, query);
    finishList(i, count, a, b, c);
}

extern "C" __global__ void __intersection__range()
{
    const float3 d = optixGetWorldRayOrigin() - params.points[optixGetPrimitiveIndex()];
    if (!inSupport(squaredNorm(d))) return;
    recordHit();
}

extern "C" __global__ void __raygen__density()
{
    const unsigned i = queryIndex();
    unsigned count = 0, a = 0, b = 0, c = 0, query = i, sum = 0;
    optixTrace(params.handle, params.points[i], make_float3(1, 0, 0),
               0.0f, 1.e-16f, 0.0f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 0, count, a, b, c, query, sum);
    const auto &s = params.physics;
    const float rho = __uint_as_float(sum) * s.density_scale + s.self_density;
    const float ratio = rho * s.inv_rest_density;
    const float p = (ratio * ratio * ratio * ratio * ratio * ratio * ratio - 1.0f) * s.gas_constant;
    params.position_d[i].w = __fdividef(1.0f, rho < kFloatSmall ? s.rest_density : rho);
    params.evaluated_velocity[i].w = p;
    finishList(i, count, a, b, c);
}

extern "C" __global__ void __intersection__density()
{
    const float3 d = optixGetWorldRayOrigin() - params.points[optixGetPrimitiveIndex()];
    const float r2 = squaredNorm(d);
    if (!inSupport(r2)) return;

    const float h2_r2 = params.physics.kernel_2 - r2;
    const float sum = __uint_as_float(optixGetPayload_5()) + h2_r2 * h2_r2 * h2_r2;
    optixSetPayload_5(__float_as_uint(sum));
    recordHit();
    // Never call optixReportIntersection or terminate a ray at a neighbor limit.
}

extern "C" __global__ void __raygen__force()
{
    const unsigned i = queryIndex();
    // CUDA processes complete cached rows. Re-trace the entire sphere for
    // any row that did not fit, including every row in the uncached mode.
    if (params.capacity && params.neighbor_counts[i] <= params.capacity) return;
    // OptiX 7.1 has eight payload words. Six hold pressure and viscosity,
    // the remaining two address ray-local gradient and laplacian sums.
    unsigned px = 0, py = 0, pz = 0, vx = 0, vy = 0, vz = 0;
    float4 surface = {};
    const auto address = reinterpret_cast<unsigned long long>(&surface);
    unsigned hi = static_cast<unsigned>(address >> 32);
    unsigned lo = static_cast<unsigned>(address);
    optixTrace(params.handle, params.points[i], make_float3(1, 0, 0),
               0.0f, 1.e-16f, 0.0f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 0, px, py, pz, vx, vy, vz, hi, lo);

    const auto &s = params.physics;
    const float3 pressure = make_float3(__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz));
    const float3 viscosity = make_float3(__uint_as_float(vx), __uint_as_float(vy), __uint_as_float(vz));
    const float3 gradient = make_float3(surface.x, surface.y, surface.z) * s.grad_color_scale;
    const float laplacian = surface.w * s.lplc_color_scale * params.position_d[i].w;
    const float norm2 = squaredNorm(gradient);
    const float inv_norm = rsqrtf(norm2);
    float3 force = (pressure * s.half_spiky_value + viscosity * s.viscosity_visco_value) * s.mass;
    if (norm2 * inv_norm > s.surface_normal)
        force += gradient * (s.surface_coe * laplacian * inv_norm);
    params.acceleration[i] = force;
}

extern "C" __global__ void __intersection__force()
{
    const unsigned j = optixGetPrimitiveIndex();
    const float4 pos = params.position_d[j];
    const float3 d = optixGetWorldRayOrigin() - make_float3(pos.x, pos.y, pos.z);
    const float r2 = squaredNorm(d);
    if (!inSupport(r2)) return;

    const float4 self = params.evaluated_velocity[queryIndex()];
    const float4 other = params.evaluated_velocity[j];
    const float inv_r = rsqrtf(r2);
    const float q = params.physics.kernel - r2 * inv_r;
    const float wp = pos.w * (self.w + other.w) * q * q * inv_r;
    const float wv = pos.w * q;
    optixSetPayload_0(__float_as_uint(__uint_as_float(optixGetPayload_0()) - d.x * wp));
    optixSetPayload_1(__float_as_uint(__uint_as_float(optixGetPayload_1()) - d.y * wp));
    optixSetPayload_2(__float_as_uint(__uint_as_float(optixGetPayload_2()) - d.z * wp));
    optixSetPayload_3(__float_as_uint(__uint_as_float(optixGetPayload_3()) + (other.x - self.x) * wv));
    optixSetPayload_4(__float_as_uint(__uint_as_float(optixGetPayload_4()) + (other.y - self.y) * wv));
    optixSetPayload_5(__float_as_uint(__uint_as_float(optixGetPayload_5()) + (other.z - self.z) * wv));

    auto *surface = reinterpret_cast<float4 *>(
        (static_cast<unsigned long long>(optixGetPayload_6()) << 32) | optixGetPayload_7());
    const float h2_r2 = params.physics.kernel_2 - r2;
    const float wg = pos.w * (h2_r2 * h2_r2);
    surface->x += d.x * wg;
    surface->y += d.y * wg;
    surface->z += d.z * wg;
    surface->w += pos.w * h2_r2 * (r2 - 0.75f * h2_r2);
}
