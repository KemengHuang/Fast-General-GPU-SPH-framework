#include "gpu_timing.h"
#include "core/cuda_call_check.h"

// One marker kernel per boundary. Only the kernels between markers are
// counted. No marker duration, launch gap, memcpy, memset, or API duration
// contributes to the reported compute time.
#define GPU_PHASES(F) F(Prepare) F(Build) F(Count) F(Scan) F(Scatter) \
    F(Density) F(Force) F(Integrate) F(Auxiliary) F(End)
#define DEFINE_MARKER(name) extern "C" __global__ void gsphMark##name() {}
GPU_PHASES(DEFINE_MARKER)

void sph::timing::phase(Phase id)
{
    switch (id)
    {
#define LAUNCH_MARKER(name) case name: gsphMark##name<<<1, 1, 0, cudaStreamPerThread>>>(); break;
        GPU_PHASES(LAUNCH_MARKER)
    }
    CUDA_SAFE_CALL(cudaGetLastError());
}
