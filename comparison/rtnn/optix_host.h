#pragma once

#include <cuda_runtime.h>
#include <optix_types.h>
#include <memory>

namespace sph {

#if GSPH_HIPRT_OPTIX
struct HiprtOptixParams;
using TraceParams = HiprtOptixParams;
#elif GSPH_GRANIT
struct GranitParams;
using TraceParams = GranitParams;
#else
struct RtnnParams;
using TraceParams = RtnnParams;
#endif
void setRtnnStackSize(OptixPipeline pipeline, const OptixProgramGroup *groups, unsigned count);
#ifdef GSPH_PROBE_CAMERA
void referenceProbe(OptixDeviceContext, const RtnnParams &, unsigned, cudaStream_t);
#endif

#if GSPH_HIPRT_OPTIX
enum class RtnnPass { Density, Force, DensityFused, ForceFused, Count };
#elif GSPH_GRANIT
enum class RtnnPass { Pairs, Count };
#else
enum class RtnnPass { Density, Force, FirstHit, Range, Count };
#endif

// A single CUDA stream orders each GAS rebuild and its two SPH launches.
class RtnnTrace
{
public:
    explicit RtnnTrace(unsigned int particle_count, bool fastBuild = false, const char *ptxPath = nullptr);
    ~RtnnTrace();

    OptixTraversableHandle build(const OptixAabb *aabbs, cudaStream_t stream, bool refit = false);
    void launch(RtnnPass pass, const TraceParams &params, unsigned int count, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sph
