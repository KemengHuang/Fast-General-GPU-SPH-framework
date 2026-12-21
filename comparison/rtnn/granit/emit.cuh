// Included after GRANIT's original ray-generation and intersection programs.
// Each accepted unordered pair contributes exactly one entry in both rows.
#include "append.cuh"

extern "C" __global__ void __anyhit__neighbors()
{
    const unsigned i = optixGetLaunchIndex().x;
    const unsigned j = optixGetPrimitiveIndex();
    sph::appendNeighbor(params, i, j);
    sph::appendNeighbor(params, j, i);
    optixIgnoreIntersection();
}
