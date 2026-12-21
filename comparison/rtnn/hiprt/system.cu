// GPUOpen's per-step point geometry, using the project's OptiX host pipeline.
#include "system.h"
#include "params.h"
#include "optix_host.h"
#include "audit_counts.h"
#include "gpu_timing.h"
#include "particle/particle_buffer.h"
#include <cub/device/device_radix_sort.cuh>
#include <helper_mortonCode.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace sph {
namespace {

bool option(const char *name)
{
    const char *s = std::getenv(name);
    if (!s || std::string(s) == "0") return false;
    if (std::string(s) == "1") return true;
    throw std::invalid_argument(std::string(name) + " requires 0 or 1");
}

template<class T>
struct Buffer
{
    T *p = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { if (p) cudaFree(p); }
    void allocate(size_t n) { CUDA_SAFE_CALL(cudaMalloc(&p, n * sizeof(T))); }
};

__device__ unsigned quantize(float value, float scale)
{
    return static_cast<unsigned>(fminf(1023.f, fmaxf(0.f, value * scale)));
}

template<bool Ordered>
__global__ void prepareBoxes(const float4 *p, unsigned n, float h, float scale, OptixAabb *boxes,
                             unsigned *keys, unsigned *ids)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 a = p[i];
    boxes[i] = {a.x-h, a.y-h, a.z-h, a.x+h, a.y+h, a.z+h};
    if constexpr (Ordered)
    {
        keys[i] = MortonCode3(quantize(a.x, scale), quantize(a.y, scale), quantize(a.z, scale));
        ids[i] = i;
    }
}

} // namespace

struct HiprtOptixSystem::Impl
{
    const unsigned n;
    const bool fused = option("GSPH_HIPRT_FUSED");
    const bool fastTrace = option("GSPH_HIPRT_FAST_TRACE");
    const bool ordered = option("GSPH_HIPRT_MORTON");
    const bool timed = option("GSPH_HIPRT_TIMED") && !std::getenv("GSPH_AUDIT_COUNTS");
    RtnnTrace trace;
    HiprtOptixParams p{};
    Buffer<OptixAabb> boxes;
    Buffer<unsigned> hits, keys, sortedKeys, ids, sortedIds;
    Buffer<unsigned char> scratch;
    size_t bytes = 0;

    Impl(unsigned count, const SystemParameter &physics) : n(count), trace(count, !fastTrace, timed ? GSPH_HIPRT_TIMED_PTX : nullptr)
    {
        p.physics = physics;
        boxes.allocate(n);
        if (!timed) hits.allocate(n);
        p.counts = hits.p;
        if (ordered)
        {
            keys.allocate(n);
            sortedKeys.allocate(n);
            ids.allocate(n);
            sortedIds.allocate(n);
            CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, sortedKeys.p,
                                                           ids.p, sortedIds.p, n, 0, 30));
            scratch.allocate(bytes);
            p.order = sortedIds.p;
        }
    }
};

HiprtOptixSystem::HiprtOptixSystem(unsigned n, const SystemParameter &s)
    : impl_(std::make_unique<Impl>(n, s))
{
    std::cout << "HIPRT-OptiX SPH, zero-length queries, no list, fused " << impl_->fused
              << ", fast trace " << impl_->fastTrace << ", Morton " << impl_->ordered
              << ", diagnostics " << !impl_->timed << ", radius " << s.kernel << ", dt " << s.time_step << std::endl;
}

HiprtOptixSystem::~HiprtOptixSystem() = default;

void HiprtOptixSystem::arrange(ParticleBufferObject &particles, ParticleBufferObject &)
{
    auto &s = *impl_;
    const auto &b = particles.get_buff_list();
    s.p.positions = b.position_d;
    s.p.velocities = b.evaluated_velocity;
    s.p.accelerations = b.acceleration;
    // Generate fresh bounds from the actual input, including after snapshot restore.
    // Pad the broad phase only. Both SPH programs use the original squared radius.
    const auto stream = cudaStreamPerThread;
    const float h = s.p.physics.kernel * 1.0001f;
    const unsigned blocks = (s.n + 255) / 256;
    if (s.ordered)
    {
        prepareBoxes<true><<<blocks,256,0,stream>>>(s.p.positions, s.n, h,
            8.f * s.p.physics.inv_cell_size, s.boxes.p, s.keys.p, s.ids.p);
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(s.scratch.p, s.bytes, s.keys.p,
                        s.sortedKeys.p, s.ids.p, s.sortedIds.p, s.n, 0, 30, stream));
    }
    else
        prepareBoxes<false><<<blocks,256,0,stream>>>(s.p.positions, s.n, h, 0, s.boxes.p, nullptr, nullptr);
    CUDA_SAFE_CALL(cudaGetLastError());
    s.p.handle = s.trace.build(s.boxes.p, stream);
}

void HiprtOptixSystem::density()
{
    auto &s = *impl_;
    s.trace.launch(s.fused ? RtnnPass::DensityFused : RtnnPass::Density, s.p, s.n, cudaStreamPerThread);
}

void HiprtOptixSystem::force()
{
    auto &s = *impl_;
    s.trace.launch(s.fused ? RtnnPass::ForceFused : RtnnPass::Force, s.p, s.n, cudaStreamPerThread);
}

void HiprtOptixSystem::report() const
{
    if (impl_->timed) return;
    std::vector<unsigned> counts(impl_->n);
    CUDA_SAFE_CALL(cudaMemcpy(counts.data(), impl_->p.counts, counts.size()*sizeof(unsigned),
                              cudaMemcpyDeviceToHost));
    writeAuditCounts(counts);
    const auto mm = std::minmax_element(counts.begin(), counts.end());
    std::cout << "HIPRT-OptiX directed neighbors: "
              << std::accumulate(counts.begin(), counts.end(), 0ULL)
              << " (min " << *mm.first << ", max " << *mm.second << ")\n";
}
} // namespace sph
