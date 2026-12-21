#include "particle/particle_buffer.h"

namespace sph {
namespace {

__global__ void publish(ParticleBufferList out, unsigned n, const float2 *values,
                        const float3 *accelerations)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out.position_d[i].w = values[i].x;
    out.evaluated_velocity[i].w = values[i].y;
    out.acceleration[i] = accelerations[i];
}

} // namespace

void publishDxr(ParticleBufferList out, unsigned n, const float2 *values,
                const float3 *accelerations)
{
    publish<<<(n + 255u) / 256u, 256, 0, cudaStreamPerThread>>>(out, n, values, accelerations);
    CUDA_SAFE_CALL(cudaGetLastError());
}

} // namespace sph
