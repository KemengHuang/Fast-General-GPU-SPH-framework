// Fixed-input check for assets/scene_default.json. Both implementations
// rebuild their spatial index and materialize the same full GPU neighbor list.
#include "simulation/sph_hybrid_system.h"
#include "core/cuda_math.cuh"
#include "core/cuda_call_check.h"
#if GSPH_RTNN
#include "rtnn.h"
#include "rtnn_params.h"
#else
#include "grid_range.h"
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace sph {
namespace {

constexpr unsigned side = 158;
constexpr float spacing = 0.03f * 0.15f;

template<class T>
struct DeviceArray
{
    T *data = nullptr;
    explicit DeviceArray(size_t n) { CUDA_SAFE_CALL(cudaMalloc(&data, n * sizeof(T))); }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
};

// For this lattice, squared offsets 1..44 are in support and 45 is outside.
// Count all translations of every admissible offset, including both directions.
std::uint64_t expectedPairs()
{
    std::uint64_t pairs = 0;
    for (int x = -6; x <= 6; ++x)
        for (int y = -6; y <= 6; ++y)
            for (int z = -6; z <= 6; ++z)
            {
                const int d2 = x*x + y*y + z*z;
                if (d2 > 0 && d2 <= 44)
                    pairs += (side - abs(x)) * (side - abs(y)) * (side - abs(z));
            }
    return pairs;
}

// One block per query. Test every emitted ID for support and duplicates,
// after timing. The 13^3 bitset indexes the relative lattice offset.
__global__ void verify(const float4 *points, unsigned int n, const unsigned int *map,
                       unsigned int capacity, const unsigned int *counts,
                       const unsigned int *neighbors, float h2, unsigned int *visits,
                       unsigned int *errors, bool transposed)
{
    const unsigned int ray = blockIdx.x;
    const unsigned int i = map ? map[ray] : ray;
    const unsigned int lane = threadIdx.x;
    __shared__ unsigned int seen[(13 * 13 * 13 + 31) / 32];
    if (i >= n)
    {
        if (lane == 0) atomicOr(errors, 1u);
        return;
    }
    if (lane == 0 && atomicAdd(visits + i, 1u)) atomicOr(errors, 2u);
    if (lane < sizeof(seen) / sizeof(seen[0])) seen[lane] = 0;
    __syncthreads();
    const float4 p = points[i];
    const size_t base = static_cast<size_t>(ray & ~31u) * capacity + (ray & 31u);
    for (unsigned int k = lane; k < counts[i]; k += blockDim.x)
    {
        const size_t index = transposed ? base + size_t(k) * 32 : size_t(i) * capacity + k;
        const unsigned int j = neighbors[index];
        if (j >= n)
        {
            atomicOr(errors, 4u);
            continue;
        }
        const float4 q = points[j];
        const float r2 = distance_square(p, q);
        const int x = __float2int_rn((p.x - q.x) / spacing);
        const int y = __float2int_rn((p.y - q.y) / spacing);
        const int z = __float2int_rn((p.z - q.z) / spacing);
        const int d2 = x*x + y*y + z*z;
        if (!(r2 >= kFloatSmall && r2 <= h2 && d2 > 0 && d2 <= 44))
        {
            atomicOr(errors, 8u);
            continue;
        }
        const int slot = ((x + 6) * 13 + y + 6) * 13 + z + 6;
        const unsigned int bit = 1u << (slot & 31);
        if (atomicOr(&seen[slot >> 5], bit) & bit) atomicOr(errors, 16u);
    }
}

} // namespace

void HybridSystem::runRangeBenchmark(int frames)
{
    if (frames <= 5 || nump_ != side * side * side || sys_para_.kernel != 0.03f)
        throw std::runtime_error("Use the default 158^3 lattice and at least six iterations.");
    const size_t bytes = sizeof(float4) * nump_;
    DeviceArray<float4> original(nump_);
    CUDA_SAFE_CALL(cudaMemcpy(original.data, device_buff_.get_buff_list().position_d,
                             bytes, cudaMemcpyDeviceToDevice));
#if GSPH_RTNN
    const auto &params = comparison_->parameters();
    const unsigned capacity = params.capacity;
    const auto *neighbors = params.neighbors;
    const auto *counts = params.neighbor_counts;
    const auto *map = params.ray_to_query;
    const bool transposed = params.transposed != 0;
#else
    const char *layout = std::getenv("GSPH_RANGE_TRANSPOSED");
    const bool transposed = layout && std::strcmp(layout, "1") == 0;
    constexpr unsigned capacity = 1280;
    DeviceArray<unsigned> ids(((size_t(nump_) + 31) & ~size_t{31}) * capacity);
    DeviceArray<unsigned> sizes(nump_), order(nump_);
    auto *neighbors = ids.data;
    auto *counts = sizes.data;
    auto *map = order.data;
#endif
    if (capacity != 1280) throw std::runtime_error("Range-only requires 1280 slots per particle.");

    double elapsed = 0;
    HighResolutionTimerForWin timer;
    for (int f = 0; f < frames; ++f)
    {
        // Initial velocities are all zero. Only positions need restoring.
        CUDA_SAFE_CALL(cudaMemcpy(device_buff_.get_buff_list().position_d, original.data,
                                  bytes, cudaMemcpyDeviceToDevice));
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        timer.set_start();
#if GSPH_RTNN
        comparison_->arrange(device_buff_, device_buff_temp_);
        comparison_->range();
#else
        arrangement_->arrangeHybridFrame();
        gridRange(*arrangement_, device_buff_.get_buff_list(), nump_, neighbors, counts,
                  capacity, map, transposed ? RangeMode::Transposed : RangeMode::Full);
#endif
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        timer.set_end();
        if (f >= 5) elapsed += timer.get_millisecond();
    }

    std::vector<unsigned> sizesHost(nump_);
    CUDA_SAFE_CALL(cudaMemcpy(sizesHost.data(), counts, nump_ * sizeof(unsigned), cudaMemcpyDeviceToHost));
    for (auto size : sizesHost)
        if (size > capacity) throw std::runtime_error("Incomplete radius output.");
    const auto total = std::accumulate(sizesHost.begin(), sizesHost.end(), std::uint64_t{0});
    if (total != expectedPairs()) throw std::runtime_error("Unexpected lattice pair count.");
    DeviceArray<unsigned> visits(nump_), errors(1);
    CUDA_SAFE_CALL(cudaMemset(visits.data, 0, nump_ * sizeof(unsigned)));
    CUDA_SAFE_CALL(cudaMemset(errors.data, 0, sizeof(unsigned)));
    verify<<<nump_, 128>>>(device_buff_.get_buff_list().position_d, nump_, map,
                           capacity, counts, neighbors, sys_para_.kernel_2, visits.data, errors.data, transposed);
    unsigned errorMask = 0;
    CUDA_SAFE_CALL(cudaMemcpy(&errorMask, errors.data, sizeof(errorMask), cudaMemcpyDeviceToHost));
    if (errorMask) throw std::runtime_error("Invalid radius output, mask " + std::to_string(errorMask));

    std::cout << "Output layout: " << (transposed ? "transposed" : "query-major") << "\n"
              << "Verified directed neighbors: " << total << "\n"
              << "Frozen radius search (" << frames - 5 << " measured + 5 warm-up iterations)\n"
              << "Average search time: " << elapsed / (frames - 5) << " ms\n";
}
} // namespace sph
