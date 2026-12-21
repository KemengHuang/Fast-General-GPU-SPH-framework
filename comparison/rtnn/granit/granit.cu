// GRANIT SPH pair search, adapted for a fixed-radius FP32 solver.
// Upstream rt_device.cu is compiled by sph_backends.cmake. See LICENSE.
#include "granit.h"
#include "gpu_timing.h"
#include "audit_counts.h"
#include "params.h"
#if GSPH_GRANIT_SINGLE_PASS
#include "pairs.cuh"
#include <climits>
#endif
#if GSPH_GRANIT_LBVH
#include "lbvh.h"
#else
#include "optix_host.h"
#endif
#include "core/cuda_call_check.h"

#include <cub/device/device_scan.cuh>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace sph {
using Offset = unsigned long long;

void granitDensity(ParticleBufferList, SystemParameter, unsigned, const Offset *,
                   const unsigned *, unsigned *, cudaStream_t);
void granitForce(ParticleBufferList, SystemParameter, unsigned, const Offset *,
                 const unsigned *, cudaStream_t);

namespace {

template<class T>
struct Storage
{
    T *ptr = nullptr;
    Storage() = default;
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;
    ~Storage() { if (ptr) cudaFree(ptr); }
    void allocate(size_t n)
    {
        if (ptr) CUDA_SAFE_CALL(cudaFree(ptr));
        ptr = nullptr;
        CUDA_SAFE_CALL(cudaMalloc(&ptr, n * sizeof(T)));
    }
};

float skinSetting()
{
    const char *setting = std::getenv("GSPH_GRANIT_SKIN");
    if (!setting) return 0.f;
    char *end = nullptr;
    const float skin = std::strtof(setting, &end);
    if (end == setting || *end || !std::isfinite(skin) || skin < 0)
        throw std::invalid_argument("Invalid GRANIT Verlet skin");
    return skin;
}

__global__ void pack(const float4 *particles, unsigned n, double *coords, float *length,
                     OptixAabb *boxes, float radius, float skin)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = particles[i];
    coords[i] = p.x;
    coords[n + i] = p.y;
    coords[2 * n + i] = p.z;
    length[i] = radius * .5f;
    // Round the proxy outwards. The accepted support is filtered in the two gathers.
    const double extent = (double(radius) + skin) * (1.0 + 8.0 * FLT_EPSILON);
    if (!boxes) return;
    boxes[i] = {__double2float_rd(p.x - extent), __double2float_rd(p.y - extent),
                __double2float_rd(p.z - extent), __double2float_ru(p.x + extent),
                __double2float_ru(p.y + extent), __double2float_ru(p.z + extent)};
}

// Particle order is stable between frames. Reject reuse unless the total
// displacement since the last query is strictly below half the padding.
__global__ void checkMotion(const float4 *particles, unsigned n, const double *coords,
                            float skin, float radius, unsigned *invalidate)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned mask = __ballot_sync(0xffffffffu, i < n);
    if (i >= n) return;
    const float4 p = particles[i];
    const double x = p.x - coords[i], y = p.y - coords[n+i], z = p.z - coords[2*n+i];
    const double margin = 16.0 * FLT_EPSILON * (double(radius) + skin);
    const double slack = .5 * skin - margin;
    if (__any_sync(mask, !(slack > 0 && x*x+y*y+z*z < slack*slack)))
        if ((threadIdx.x & 31) == 0) atomicExch(invalidate, 1u);
}

#if !GSPH_GRANIT_SINGLE_PASS
__global__ void widenCounts(unsigned n, const unsigned *counts, Offset *offsets)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) offsets[i] = counts[i];
    if (!i) offsets[n] = 0;
}

__global__ void checkRows(unsigned n, const unsigned *cursor, const Offset *offsets,
                          unsigned *error, unsigned *ids)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && offsets[i+1] - offsets[i] != cursor[i])
    {
        atomicExch(error, 1u);
        // The final report rejects the whole run. Make any unwritten entries
        // safe for intervening kernels by filling with a zero-distance index.
        for (Offset k = offsets[i] + cursor[i]; k < offsets[i+1]; ++k) ids[k] = i;
    }
}
#endif

} // namespace

struct GranitSystem::Impl
{
    const unsigned n;
    const SystemParameter s;
    const float skin = skinSetting();
    const bool replay = std::getenv("GSPH_REPLAY") != nullptr;
#if GSPH_GRANIT_LBVH
    GranitLbvh trace;
#else
    RtnnTrace trace;
#endif
    GranitParams params{};
    ParticleBufferList buffers{};
    Storage<OptixAabb> boxes;
    Storage<double> coords;
    Storage<float> lengths;
    Storage<Offset> offsets;
    Storage<unsigned> counts, ids, invalid, error;
#if GSPH_GRANIT_SINGLE_PASS
    Storage<cudadem::ContactPair> pairs;
    Storage<Offset> pairCount, fillCursor;
    unsigned retries = 0;
#else
    Storage<unsigned> cursor;
#endif
    Storage<unsigned char> temp;
    size_t tempBytes = 0;
    Offset edges = 0, capacity = 0;
    unsigned steps = 0, builds = 0, updates = 0, reused = 0;
    bool ready = false;

    Impl(unsigned count, const SystemParameter &physics) : n(count), s(physics), trace(n)
    {
#if !GSPH_GRANIT_LBVH
        boxes.allocate(n);
#endif
        coords.allocate(size_t(n)*3);
        lengths.allocate(n);
        counts.allocate(n);
        offsets.allocate(n+1);
#if GSPH_GRANIT_SINGLE_PASS
        pairCount.allocate(1);
        fillCursor.allocate(n+1);
        params.count = pairCount.ptr;
        // Enough for 1,536 mean directed neighbors. This is a storage hint
        // only: a larger result is reissued at its exact capacity or rejected.
        reservePairs(std::max<Offset>(1, std::min<Offset>(Offset(n)*768, Offset(n)*(n-1)/2)));
#else
        cursor.allocate(n);
#endif
        error.allocate(1);
        invalid.allocate(1);
        CUDA_SAFE_CALL(cudaMemset(error.ptr, 0, sizeof(unsigned)));
        auto &in = params.input;
        in.pos_x = coords.ptr;
        in.pos_y = coords.ptr + n;
        in.pos_z = coords.ptr + 2*n;
        in.smoothing_length = lengths.ptr;
        in.kernel_cutoff_factor = 2.f;
        in.count = n;
        // Upstream uses strict sqrt(d2) < support. Preserve r == h in our
        // inclusive physical predicate by slightly enlarging candidates only.
        in.skin = skin + 8.f * FLT_EPSILON * (skin + s.kernel);
#if !GSPH_GRANIT_SINGLE_PASS
        params.cursor = cursor.ptr;
        params.offsets = offsets.ptr;
#endif
        params.error = error.ptr;
        CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(nullptr, tempBytes,
                      offsets.ptr, offsets.ptr, n+1));
        temp.allocate(tempBytes);
    }

#if GSPH_GRANIT_SINGLE_PASS
    void reservePairs(Offset requested)
    {
        if (requested > INT_MAX)
            throw std::runtime_error("GRANIT ContactPair count exceeds original int32 capacity. Use the two-pass build.");
        size_t available, total;
        CUDA_SAFE_CALL(cudaMemGetInfo(&available, &total));
        const size_t oldBytes = size_t(params.capacity) * sizeof(cudadem::ContactPair);
        const Offset extraEdges = requested*2 > capacity ? requested*2 - capacity : 0;
        if (requested * sizeof(cudadem::ContactPair) + extraEdges * sizeof(unsigned) > available + oldBytes)
            throw std::runtime_error("Not enough GPU memory for ContactPair and CSR. Use the two-pass build.");
        pairs.allocate(requested);
        params.pairs = pairs.ptr;
        params.capacity = static_cast<int>(requested);
    }
#endif

    void reserveEdges()
    {
        if (edges <= capacity && capacity) return;
        // Free the old table before growing. Never truncate, even at > 2^32 IDs.
        if (ids.ptr) CUDA_SAFE_CALL(cudaFree(ids.ptr));
        ids.ptr = nullptr;
        size_t available, total;
        CUDA_SAFE_CALL(cudaMemGetInfo(&available, &total));
        if (edges > available / sizeof(unsigned))
            throw std::runtime_error("Insufficient GPU memory for full GRANIT CSR");
        capacity = std::max<Offset>(1, edges);
        if (edges + edges / 12 < available / sizeof(unsigned))
            capacity += edges / 12;
        ids.allocate(capacity);
    }
};

GranitSystem::GranitSystem(unsigned n, const SystemParameter &physics)
    : impl_(std::make_unique<Impl>(n, physics))
{
#if GSPH_GRANIT_LBVH
    std::cout << "GRANIT SPH CUDA LBVH"
#else
    std::cout << "GRANIT SPH OptiX hardware traversal"
#endif
#if GSPH_GRANIT_SINGLE_PASS
              << ", single-pass ContactPair + CSR, skin "
#else
              << ", 64-bit two-pass CSR, skin "
#endif
              << impl_->skin << "\n";
}
GranitSystem::~GranitSystem() = default;

void GranitSystem::arrange(ParticleBufferObject &particles, ParticleBufferObject &)
{
    auto &g = *impl_;
    g.buffers = particles.get_buff_list();
    const auto stream = cudaStreamPerThread;
    const unsigned blocks = (g.n+255)/256;
    // Like upstream, cap the number of steps between full GAS rebuilds.
    // Replay must pay for fresh adjacency on every measured step.
    const bool full = g.replay || g.steps++ % 10 == 0;
    if (g.skin > 0 && !full && g.ready)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(g.invalid.ptr, 0, sizeof(unsigned), stream));
        checkMotion<<<blocks,256,0,stream>>>(g.buffers.position_d, g.n, g.coords.ptr,
            g.skin, g.s.kernel, g.invalid.ptr);
        unsigned invalid = 0;
        CUDA_SAFE_CALL(cudaMemcpyAsync(&invalid, g.invalid.ptr, sizeof(invalid),
                                       cudaMemcpyDeviceToHost, stream));
        CUDA_SAFE_CALL(cudaStreamSynchronize(stream));
        if (!invalid)
        {
            ++g.reused;
            return;
        }
    }
    timing::phase(timing::Build);
    pack<<<blocks,256,0,stream>>>(g.buffers.position_d, g.n, g.coords.ptr, g.lengths.ptr,
                                  g.boxes.ptr, g.s.kernel, g.params.input.skin);
    CUDA_SAFE_CALL(cudaGetLastError());
#if GSPH_GRANIT_LBVH
    g.trace.build(g.params, !full, stream);
    auto traverse = [&] { g.trace.launch(g.params, stream); };
#else
    g.params.traversable = g.trace.build(g.boxes.ptr, stream, !full);
    auto traverse = [&] { g.trace.launch(RtnnPass::Pairs, g.params, g.n, stream); };
#endif
    if (full) ++g.builds;
    else ++g.updates;

#if GSPH_GRANIT_SINGLE_PASS
    // Both upstream kernels return the full unordered count even on overflow.
    // Keep the pair pool separate from the CSR. No second tree traversal
    // occurs if the pool fits. Profiled comparisons explicitly check this.
    Offset pairs = 0;
    do
    {
        timing::phase(timing::Count);
        CUDA_SAFE_CALL(cudaMemsetAsync(g.pairCount.ptr, 0, sizeof(Offset), stream));
        traverse();
        CUDA_SAFE_CALL(cudaMemcpyAsync(&pairs, g.pairCount.ptr, sizeof(pairs),
                                       cudaMemcpyDeviceToHost, stream));
        CUDA_SAFE_CALL(cudaStreamSynchronize(stream));
        if (pairs <= static_cast<Offset>(g.params.capacity)) break;
        ++g.retries;
        g.reservePairs(pairs);
    } while (true);
    g.edges = pairs * 2;
    g.reserveEdges();
    timing::phase(timing::Scan);
    const size_t bytes = sizeof(Offset) * (size_t(g.n) + 1);
    CUDA_SAFE_CALL(cudaMemsetAsync(g.offsets.ptr, 0, bytes, stream));
    countPairRows(g.pairs.ptr, int(pairs), g.offsets.ptr, stream);
    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(g.temp.ptr, g.tempBytes,
                  g.offsets.ptr, g.offsets.ptr, g.n+1, stream));
    CUDA_SAFE_CALL(cudaMemcpyAsync(g.fillCursor.ptr, g.offsets.ptr, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    timing::phase(timing::Scatter);
    fillPairRows(g.pairs.ptr, int(pairs), g.fillCursor.ptr, g.ids.ptr, stream);
    timing::phase(timing::Auxiliary);
    checkPairRows(g.n, g.offsets.ptr, g.fillCursor.ptr, g.ids.ptr, g.error.ptr, stream);
#else
    // First traversal counts both endpoints of every unordered pair.
    timing::phase(timing::Count);
    g.params.ids = nullptr;
    CUDA_SAFE_CALL(cudaMemsetAsync(g.cursor.ptr, 0, sizeof(unsigned)*g.n, stream));
    traverse();
    timing::phase(timing::Scan);
    widenCounts<<<blocks,256,0,stream>>>(g.n, g.cursor.ptr, g.offsets.ptr);
    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(g.temp.ptr, g.tempBytes,
                  g.offsets.ptr, g.offsets.ptr, g.n+1, stream));
    CUDA_SAFE_CALL(cudaMemcpyAsync(&g.edges, g.offsets.ptr+g.n, sizeof(g.edges),
                                   cudaMemcpyDeviceToHost, stream));
    CUDA_SAFE_CALL(cudaStreamSynchronize(stream));
    if (g.edges & 1ULL) throw std::runtime_error("Odd number of directed GRANIT edges");
    g.reserveEdges();
    // Second traversal materializes CSR without a 12-byte global pair pool.
    timing::phase(timing::Scatter);
    g.params.ids = g.ids.ptr;
    CUDA_SAFE_CALL(cudaMemsetAsync(g.cursor.ptr, 0, sizeof(unsigned)*g.n, stream));
    traverse();
    timing::phase(timing::Auxiliary);
    checkRows<<<blocks,256,0,stream>>>(g.n, g.cursor.ptr, g.offsets.ptr, g.error.ptr, g.ids.ptr);
    CUDA_SAFE_CALL(cudaGetLastError());
#endif
    g.ready = true;
}

void GranitSystem::density()
{
    auto &g = *impl_;
    granitDensity(g.buffers, g.s, g.n, g.offsets.ptr, g.ids.ptr, g.counts.ptr, cudaStreamPerThread);
}

void GranitSystem::force()
{
    auto &g = *impl_;
    granitForce(g.buffers, g.s, g.n, g.offsets.ptr, g.ids.ptr, cudaStreamPerThread);
}

void GranitSystem::report() const
{
    const auto &g = *impl_;
    unsigned failed;
    CUDA_SAFE_CALL(cudaMemcpy(&failed, g.error.ptr, sizeof(failed), cudaMemcpyDeviceToHost));
    if (failed) throw std::runtime_error("GRANIT CSR degree mismatch between traversals");
    std::vector<unsigned> counts(g.n);
    CUDA_SAFE_CALL(cudaMemcpy(counts.data(), g.counts.ptr, sizeof(unsigned)*g.n, cudaMemcpyDeviceToHost));
    writeAuditCounts(counts);
    const auto hits = std::accumulate(counts.begin(), counts.end(), Offset{0});
#if GSPH_GRANIT_SINGLE_PASS
    std::cout << "GRANIT pair retries: " << g.retries << "\n"
              << "GRANIT pairs: " << g.edges/2 << ", capacity: " << g.params.capacity << "\n";
#endif
    std::cout << "GRANIT directed neighbors: " << hits << "\n"
              << "GRANIT candidate edges: " << g.edges << ", capacity: " << g.capacity << "\n"
              << "GRANIT builds: " << g.builds << ", refits: " << g.updates
              << ", reused: " << g.reused << "\n";
}
} // namespace sph
