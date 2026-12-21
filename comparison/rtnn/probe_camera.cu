// Build the original RTNN ray generation code alongside one instrumentation ray.
#include "camera.cu"

extern "C" __global__ void __raygen__count()
{
    const unsigned i = optixGetLaunchIndex().x;
    unsigned calls = 0, inside = 0;
    optixTrace(params.handle, params.queries[i], make_float3(1, 0, 0),
               0.f, 1.e-16f, 0.f, OptixVisibilityMask(1),
               OPTIX_RAY_FLAG_NONE, 0, 1, 0, calls, inside);
    params.frame_buffer[2 * i] = calls;
    params.frame_buffer[2 * i + 1] = inside;
}

extern "C" __global__ void __intersection__count()
{
    optixSetPayload_0(optixGetPayload_0() + 1u);
    const float3 d = optixGetWorldRayOrigin() - params.points[optixGetPrimitiveIndex()];
    const float d2 = dot(d, d);
    if (d2 >= 1.e-12f && d2 <= params.radius * params.radius)
        optixSetPayload_1(optixGetPayload_1() + 1u);
}
