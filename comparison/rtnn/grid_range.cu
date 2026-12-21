#include "grid_range.h"

#include "core/cuda_call_check.h"
#include "core/search_grid.h"
#include "solver/kernel_common.cuh"
#include <cstdint>
#include <type_traits>

namespace sph {
namespace {

// Same warp-private geometry stream and tile size as the SMS density pass.
constexpr int kBatch = 64;
constexpr int kTile = kBatch + kSmsTaskParticles - 1;

enum class Layout { QueryMajor, Transposed, Unaligned, Bounded, CsrCount, CsrFill };

template<Layout layout>
struct Query
{
    using Row = std::conditional_t<layout == Layout::CsrCount, unsigned long long,
                std::conditional_t<layout == Layout::CsrFill, const unsigned long long, unsigned>>;

    float4 self;
    unsigned int *neighbors;
    size_t first;
    unsigned int capacity;
    unsigned int hits;
    uint3 recent;

    __device__ Query(float4 p, unsigned int *output, unsigned int i, unsigned int ray,
                     unsigned int cap, const Row *rows)
        : self(p), neighbors(output), capacity(cap), hits(0), recent{}
    {
        if constexpr (layout == Layout::CsrFill)
        {
            first = rows[i];
            capacity = static_cast<unsigned>(rows[i + 1] - first);
        }
        else if constexpr (layout == Layout::Transposed)
            first = static_cast<size_t>(ray & ~31u) * cap + (ray & 31u);
        else
            first = static_cast<size_t>(i) * cap;
    }

    __device__ __forceinline__ void visit(float4 p, unsigned int id, float h2)
    {
        const float r2 = distance_square(self, p);
        if constexpr (layout == Layout::CsrCount)
        {
            hits += r2 >= kFloatSmall && r2 <= h2;
            return;
        }
        if constexpr (layout == Layout::Bounded)
        {
            if (hits < capacity && r2 < h2) neighbors[first + hits++] = id;
            return;
        }
        if (!(r2 >= kFloatSmall && r2 <= h2)) return;
        const unsigned int slot = hits++;
        if (slot >= capacity) return;
        if constexpr (layout == Layout::QueryMajor)
        {
            // Shift in registers so the fourth hit can issue a single aligned
            // 16-byte store. No dynamically indexed local array or atomics.
            if ((slot & 3u) == 3u)
                reinterpret_cast<uint4 *>(neighbors + first)[slot >> 2] =
                    make_uint4(recent.x, recent.y, recent.z, id);
            recent = make_uint3(recent.y, recent.z, id);
        }
        else if constexpr (layout == Layout::CsrFill)
        {
            // A packed row can begin in the middle of a uint4. Store its
            // short prefix individually, then issue only aligned vectors.
            const size_t index = first + slot;
            if (index < ((first + 3) & ~size_t{3}))
                neighbors[index] = id;
            else if ((index & 3u) == 3u)
                *reinterpret_cast<uint4 *>(neighbors + (index - 3)) =
                    make_uint4(recent.x, recent.y, recent.z, id);
            recent = make_uint3(recent.y, recent.z, id);
        }
        else if constexpr (layout == Layout::Transposed)
            neighbors[first + static_cast<size_t>(slot) * 32] = id;
        else
            neighbors[first + slot] = id;
    }

    __device__ __forceinline__ void finish(Row *counts, unsigned int i) const
    {
        if constexpr (layout == Layout::QueryMajor || layout == Layout::CsrFill)
        {
            const unsigned int written = min(hits, capacity);
            const size_t end = first + written;
            if constexpr (layout == Layout::CsrFill)
                if (end < ((first + 3) & ~size_t{3})) return;
            const unsigned int tail = static_cast<unsigned int>(end & 3u);
            if (tail >= 1) neighbors[end - 1] = recent.z;
            if (tail >= 2) neighbors[end - 2] = recent.y;
            if (tail == 3) neighbors[end - 3] = recent.x;
        }
        if constexpr (layout != Layout::CsrFill) counts[i] = hits;
    }

    __device__ __forceinline__ void consume(const float4 *tile, int size, float h2)
    {
        // stageBatch stores the physical neighbor index in the tile's unused
        // W component. The original particle array retains its inverse density.
        #pragma unroll 4
        for (int i = 0; i < size; ++i)
            visit(tile[i], __float_as_uint(tile[i].w), h2);
    }
};

template<Layout layout>
__global__ __launch_bounds__(kHybridBlockThreads, 1024 / kHybridBlockThreads)
void gridRangeKernel(SearchGrid search, ParticleBufferList buffers, const int *offsets, const int *traIndices,
                     const BlockTask *tasks, const int *smsIndices, const int *deviceTraCount,
                     const int *deviceTaskCount, unsigned int *neighbors, typename Query<layout>::Row *counts,
                     unsigned int capacity, unsigned int *rayToQuery)
{
    const int traCount = __ldg(deviceTraCount);
    const int traBlocks = ceil_int(traCount, kHybridBlockThreads);
    const float h2 = kDevSysPara.kernel_2;
    const float cullH2 = h2 * 1.0001f + 1e-12f;
    const ushort3 dims = search.size;
    if (blockIdx.x < traBlocks)
    {
        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid >= traCount) return;
        const int i = __ldg(traIndices + tid);
        Query<layout> query(__ldg(buffers.position_d + i), neighbors, i, i, capacity, counts);
        const float h = kDevSysPara.cell_size;
        const float invH = kDevSysPara.inv_cell_size;
        const ushort3 cell = calCI(search.microCell(query.self, invH));
        for (int z = cell.z - 1; z <= cell.z + 1; ++z)
        {
            if (z < 0 || z >= dims.z) continue;
            for (int y = cell.y - 1; y <= cell.y + 1; ++y)
            {
                if (y < 0 || y >= dims.y) continue;
                const ParticleIdxRange r = findTraNeighborParticleRangeSpherical(
                    offsets, query.self, cell, y, z, search, h, invH, cullH2, h * 1e-4f);
                for (int j = r.begin; j < r.end; ++j)
                {
                    query.visit(__ldg(buffers.position_d + j), j, h2);
                    if constexpr (layout == Layout::Bounded)
                        if (query.hits == capacity) return;
                }
            }
        }
        if constexpr (layout != Layout::Bounded)
        {
            query.finish(counts, i);
            if constexpr (layout != Layout::CsrCount && layout != Layout::CsrFill)
                rayToQuery[i] = i;
        }
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int taskId = (blockIdx.x - traBlocks) * kHybridSmsTasksPerBlock + warp;
    if (taskId >= __ldg(deviceTaskCount)) return;
    const BlockTask task = tasks[taskId];
    const int end = task.cell_begin + task.cell_particle_count;
    // The SMS prefix and the TRA tail have disjoint raw index ranges.
    const int ray = task.cell_begin + task.p_offset + lane;
    const bool active = ray < end;
    const int i = __ldg(smsIndices + (active ? ray : end - 1));
    Query<layout> query(__ldg(buffers.position_d + i), neighbors, i, ray, capacity, counts);
    float3 lo, hi;
    computeWarpPositionBounds(query.self, lo, hi);
    __shared__ float4 tiles[kHybridSmsTasksPerBlock][kTile];
    __shared__ SmsSharedRowDesc rows[kHybridSmsTasksPerBlock][9];
    float4 *tile = tiles[warp];
    SmsWarpSharedNeighborStream stream;
    stream.initialize(lo, hi, rows[warp], offsets, task.cell_pos, search,
                      kDevSysPara.cell_size, kDevSysPara.inv_cell_size, h2);
    int staged = 0;
    while (stream.stageBatch<kBatch, false, layout != Layout::CsrCount>(
        rows[warp], offsets, lane, buffers, lo, hi, cullH2, tile, staged))
    {
        if (staged < kBatch) continue;
        __syncwarp(kFullWarpMask);
        if (active) query.consume(tile, kBatch, h2);
        if constexpr (layout == Layout::Bounded)
            if (!__any_sync(kFullWarpMask, active && query.hits < capacity)) return;
        staged -= kBatch;
        __syncwarp(kFullWarpMask);
        if (lane < staged) tile[lane] = tile[kBatch + lane];
        __syncwarp(kFullWarpMask);
    }
    if (staged) __syncwarp(kFullWarpMask);
    if (!active) return;
    if (staged) query.consume(tile, staged, h2);
    if constexpr (layout != Layout::Bounded)
    {
        query.finish(counts, i);
        if constexpr (layout != Layout::CsrCount && layout != Layout::CsrFill)
            rayToQuery[ray] = i;
    }
}

template<Layout layout>
void launch(int blocks, Arrangement &grid, ParticleBufferList buffers,
            unsigned int *neighbors, typename Query<layout>::Row *counts, unsigned int capacity,
            unsigned int *rayToQuery)
{
    gridRangeKernel<layout><<<blocks, kHybridBlockThreads>>>(
        grid.searchGrid(), buffers, grid.getDevCellOffsetM(), grid.getDevCellIndex(), grid.getSmsTasks(),
        grid.getSmsSelfIndices(), grid.getDeviceTraParticleCount(), grid.getDeviceSmsTaskCount(),
        neighbors, counts, capacity, rayToQuery);
}

int blockCount(Arrangement &grid, unsigned int count)
{
#if HYBRID_DEVICE_GRID_SIZING
    const int tra = static_cast<int>(count);
    const int sms = grid.smsTaskUpperBound();
#else
    const int tra = grid.getTraParticleCount();
    const int sms = grid.getSmsTaskCount();
#endif
    return ceil_int(tra, kHybridBlockThreads) + ceil_int(sms, kHybridSmsTasksPerBlock);
}

} // namespace

#if GSPH_GRID_CSR
void gridCountCsr(Arrangement &grid, ParticleBufferList buffers, unsigned n,
                  unsigned long long *counts)
{
    if (!n) return;
    launch<Layout::CsrCount>(blockCount(grid, n), grid, buffers, nullptr, counts, 0, nullptr);
    CUDA_SAFE_CALL(cudaGetLastError());
}

void gridFillCsr(Arrangement &grid, ParticleBufferList buffers, unsigned n,
                 const unsigned long long *offsets, unsigned *ids)
{
    if (!n) return;
    launch<Layout::CsrFill>(blockCount(grid, n), grid, buffers, ids, offsets, 0, nullptr);
    CUDA_SAFE_CALL(cudaGetLastError());
}
#endif

void gridRange(Arrangement &grid, ParticleBufferList buffers, unsigned int count,
               unsigned int *neighbors, unsigned int *counts, unsigned int capacity,
               unsigned int *rayToQuery, RangeMode mode)
{
    if (!count) return;
    const int blocks = blockCount(grid, count);
    if (mode == RangeMode::Bounded)
        launch<Layout::Bounded>(blocks, grid, buffers, neighbors, nullptr, capacity, nullptr);
    else if (mode == RangeMode::Transposed)
        launch<Layout::Transposed>(blocks, grid, buffers, neighbors, counts, capacity, rayToQuery);
    else if (capacity % 4 == 0 && reinterpret_cast<std::uintptr_t>(neighbors) % alignof(uint4) == 0)
        launch<Layout::QueryMajor>(blocks, grid, buffers, neighbors, counts, capacity, rayToQuery);
    else
        launch<Layout::Unaligned>(blocks, grid, buffers, neighbors, counts, capacity, rayToQuery);
    CUDA_SAFE_CALL(cudaGetLastError());
}

} // namespace sph
