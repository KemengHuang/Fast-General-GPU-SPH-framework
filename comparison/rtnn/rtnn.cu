#include "rtnn.h"
#include "gpu_timing.h"
#include "optix_host.h"
#include "rtnn_params.h"
#include "core/cuda_call_check.h"

#include <cub/device/device_radix_sort.cuh>
#include <helper_mortonCode.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

// Built directly from the supplied RTNN src/optixNSearch/aabb.cu.
void kGenAABB(float3 *, float, unsigned int, OptixAabb *, cudaStream_t);

namespace sph {

void listForce(const RtnnParams &, unsigned int count, cudaStream_t stream);

namespace {

unsigned int setting(const char *name, unsigned int fallback)
{
    const char *str = std::getenv(name);
    if (!str) return fallback;
    unsigned int value = 0;
    const char *end = str + std::strlen(str);
    const auto r = std::from_chars(str, end, value);
    if (r.ec != std::errc{} || r.ptr != end)
        throw std::invalid_argument(std::string("Invalid setting: ") + name);
    return value;
}

__device__ unsigned int quantize(float x, float scale)
{
    return static_cast<unsigned int>(fminf(1023.0f, fmaxf(x * scale, 0.0f)));
}

__global__ void mortonKeys(const float4 *pos, unsigned int *keys, unsigned int *indices,
                           float scale, unsigned int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float4 p = pos[i];
    keys[i] = MortonCode3(quantize(p.x, scale), quantize(p.y, scale), quantize(p.z, scale));
    indices[i] = i;
}

__global__ void gather(ParticleBufferList input, ParticleBufferList output,
                       const unsigned int *order, float3 *points, unsigned int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned int j = order[i];
    const float4 p = input.position_d[j];
    points[i] = make_float3(p.x, p.y, p.z);
    output.position_d[i] = p;
    output.velocity[i] = input.velocity[j];
    output.evaluated_velocity[i] = input.evaluated_velocity[j];
}

} // namespace

struct RtnnSystem::Impl
{
    const unsigned int n;
    RtnnParams params{};
    const bool firstHit = setting("GSPH_RTNN_FIRST_HIT", 1) != 0;
    const unsigned int capacity = setting("GSPH_RANGE_ONLY", 0) == 1
        ? 1280 : setting("GSPH_RTNN_CACHE", 0);
    RtnnTrace trace;
    unsigned int *keys[2]{}, *indices[2]{};
    unsigned int *counts = nullptr;
    float3 *points = nullptr;
    OptixAabb *boxes = nullptr;
    void *scratch = nullptr;
    size_t bytes = 0;

    Impl(unsigned int count, const SystemParameter &physics) : n(count), trace(count)
    {
        for (int i = 0; i < 2; ++i)
        {
            CUDA_SAFE_CALL(cudaMalloc(&keys[i], n * sizeof(unsigned int)));
            CUDA_SAFE_CALL(cudaMalloc(&indices[i], n * sizeof(unsigned int)));
        }
        CUDA_SAFE_CALL(cudaMalloc(&points, n * sizeof(float3)));
        CUDA_SAFE_CALL(cudaMalloc(&boxes, n * sizeof(OptixAabb)));
        CUDA_SAFE_CALL(cudaMalloc(&counts, n * sizeof(unsigned int)));
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(
            nullptr, bytes, keys[0], keys[1], indices[0], indices[1], n, 0, 30));
        CUDA_SAFE_CALL(cudaMalloc(&scratch, bytes));
        params.physics = physics;
        params.points = points;
        params.neighbor_counts = counts;
        params.first_hit = firstHit ? keys[0] : nullptr;
        params.ray_to_query = firstHit ? indices[1] : nullptr;
        params.transposed = setting("GSPH_RANGE_TRANSPOSED", 0) != 0;
        params.capacity = std::min((n + 3u) & ~3u, capacity);
        // Query-major stores are vectors of four IDs. Other capacities use
        // the transposed fallback without rounding away the requested limit.
        if (params.capacity % 4 != 0) params.transposed = 1;
        if (params.capacity > 0)
        {
            const size_t padded = (static_cast<size_t>(n) + 31) & ~size_t{31};
            const size_t cacheBytes = padded * params.capacity * sizeof(unsigned int);
            CUDA_SAFE_CALL(cudaMalloc(&params.neighbors, cacheBytes));
        }
    }

    ~Impl()
    {
        if (params.neighbors) cudaFree(params.neighbors);
        cudaFree(scratch);
        cudaFree(counts);
        cudaFree(points);
        cudaFree(boxes);
        for (int i = 0; i < 2; ++i)
        {
            cudaFree(keys[i]);
            cudaFree(indices[i]);
        }
    }
};

RtnnSystem::RtnnSystem(unsigned int count, const SystemParameter &physics)
    : impl_(std::make_unique<Impl>(count, physics))
{
    std::cout << "RTNN OptiX exact radius, no K cap, Morton points = queries, radius "
              << physics.kernel << ", dt " << physics.time_step
              << ", first hit " << impl_->firstHit << ", cache slots " << impl_->params.capacity
              << ", transposed " << impl_->params.transposed << std::endl;
}

RtnnSystem::~RtnnSystem() = default;

void RtnnSystem::arrange(ParticleBufferObject &particles, ParticleBufferObject &alternate)
{
    auto &s = *impl_;
    const int blocks = (s.n + 255u) / 256u;
    const cudaStream_t stream = cudaStreamPerThread;
    // RTNN's h/8 Morton order affects traversal locality only. Positions and
    // both velocity fields must always follow the same permutation.
    mortonKeys<<<blocks, 256, 0, stream>>>(
        particles.get_buff_list().position_d, s.keys[0], s.indices[0],
        8.0f * s.params.physics.inv_cell_size, s.n);
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(s.scratch, s.bytes, s.keys[0], s.keys[1],
        s.indices[0], s.indices[1], s.n, 0, 30, stream));
    gather<<<blocks, 256, 0, stream>>>(particles.get_buff_list(), alternate.get_buff_list(),
                                      s.indices[1], s.points, s.n);
    particles.swapObj(alternate);
    const auto &buff = particles.get_buff_list();
    s.params.position_d = buff.position_d;
    s.params.evaluated_velocity = buff.evaluated_velocity;
    s.params.acceleration = buff.acceleration;

    // Expand only the broad phase. Both intersection programs use the
    // original kernel radius squared, including on its floating-point boundary.
    timing::phase(timing::Build);
    kGenAABB(s.points, s.params.physics.kernel * 1.0001f, s.n, s.boxes, stream);
    CUDA_SAFE_CALL(cudaGetLastError());
    s.params.handle = s.trace.build(s.boxes, stream);
    if (s.firstHit)
    {
        // Out-of-place SortPairs preserves the identity permutation in indices[0].
        // The sorted primitive IDs play the same role as RTNN sortQueriesByFHIdx.
        s.trace.launch(RtnnPass::FirstHit, s.params, s.n, stream);
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(s.scratch, s.bytes, s.keys[0], s.keys[1],
            s.indices[0], s.indices[1], s.n, 0, 30, stream));
    }
}

void RtnnSystem::density()
{
    impl_->trace.launch(RtnnPass::Density, impl_->params, impl_->n, cudaStreamPerThread);
}

void RtnnSystem::force()
{
#ifdef GSPH_PROBE_CAMERA
    const bool profile = setting("GSPH_RTNN_FORCE_TIMING", 0) == 1;
    cudaEvent_t events[3]{};
    if (profile)
    {
        for (auto &event : events) CUDA_SAFE_CALL(cudaEventCreate(&event));
        CUDA_SAFE_CALL(cudaEventRecord(events[0], cudaStreamPerThread));
    }
#endif
    if (impl_->params.capacity)
        listForce(impl_->params, impl_->n, cudaStreamPerThread);
#ifdef GSPH_PROBE_CAMERA
    if (profile) CUDA_SAFE_CALL(cudaEventRecord(events[1], cudaStreamPerThread));
#endif
    impl_->trace.launch(RtnnPass::Force, impl_->params, impl_->n, cudaStreamPerThread);
#ifdef GSPH_PROBE_CAMERA
    if (profile)
    {
        CUDA_SAFE_CALL(cudaEventRecord(events[2], cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaEventSynchronize(events[2]));
        float cached, retrace;
        CUDA_SAFE_CALL(cudaEventElapsedTime(&cached, events[0], events[1]));
        CUDA_SAFE_CALL(cudaEventElapsedTime(&retrace, events[1], events[2]));
        std::cout << "Force probe cached_ms " << cached << " retrace_ms " << retrace << "\n";
        for (auto event : events) CUDA_SAFE_CALL(cudaEventDestroy(event));
    }
#endif
}

void RtnnSystem::range()
{
    impl_->trace.launch(RtnnPass::Range, impl_->params, impl_->n, cudaStreamPerThread);
}

const RtnnParams &RtnnSystem::parameters() const
{
    return impl_->params;
}

void RtnnSystem::report() const
{
    std::vector<unsigned int> counts(impl_->n);
    CUDA_SAFE_CALL(cudaMemcpy(counts.data(), impl_->counts, counts.size() * sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
    const auto range = std::minmax_element(counts.begin(), counts.end());
    const auto total = std::accumulate(counts.begin(), counts.end(), std::uint64_t{0});
    if (impl_->params.capacity)
    {
        const auto cap = impl_->params.capacity;
        const auto overflow = std::count_if(counts.begin(), counts.end(),
                                            [cap](unsigned int c) { return c > cap; });
        std::cout << "RTNN retraced queries: " << overflow << "\n";
    }
    std::cout << "RTNN directed neighbors: " << total << " (min " << *range.first
              << ", max " << *range.second << ", mean "
              << static_cast<double>(total) / counts.size() << ")\n";
}

} // namespace sph
