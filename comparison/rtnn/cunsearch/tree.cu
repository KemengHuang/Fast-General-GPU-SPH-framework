// Independent CUDA adaptation of the fixed-radius TreeNSearch algorithm.
// This is NOT an upstream TreeNSearch or SPlisHSPlasH backend. We split
// Morton intervals by exact occupancy, and gather ghosts on demand instead
// of duplicating cells recursively. Morton bits below the minimum cell size
// only order the points within a leaf.
#include "tree.h"
#include "core/cuda_call_check.h"
#include "core/cuda_math.cuh"
#include "gpu_timing.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace sph {
namespace {
using Offset = unsigned long long;
constexpr unsigned kWarp = 0xffffffffu;
constexpr unsigned kBits = 10;
constexpr unsigned kThreads = 128;
constexpr unsigned kNotFound = ~0u;

unsigned leafCap()
{
    const char *env = std::getenv("GSPH_TREE_CAP");
    if (!env || !*env) return 1000;
    char *end;
    const long long cap = std::strtoll(env, &end, 10);
    if (*end || cap < 1 || cap > INT_MAX)
        throw std::invalid_argument("GSPH_TREE_CAP must be a positive integer <= INT_MAX");
    return static_cast<unsigned>(cap);
}

__device__ __forceinline__ unsigned dilate(float f)
{
    unsigned x = __float2uint_rd(fminf(1023.0f, fmaxf(0.0f, f)));
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x << 8)) & 0x0300f00fu;
    x = (x | (x << 4)) & 0x030c30c3u;
    return (x | (x << 2)) & 0x09249249u;
}

__device__ __forceinline__ unsigned morton(float3 p, float scale)
{
    return dilate(p.x * scale) | (dilate(p.y * scale) << 1) | (dilate(p.z * scale) << 2);
}

__global__ void encode(const float4 *pos, unsigned n, float scale, unsigned *keys, unsigned *ids)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = pos[i];
    keys[i] = morton(make_float3(p.x, p.y, p.z), scale);
    ids[i] = i;
}

__global__ void reorder(const float4 *pos, unsigned n, const unsigned *ids, float4 *sorted)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned original = ids[i];
    float4 p = pos[original];
    p.w = __uint_as_float(original);
    sorted[i] = p;
}

// next points past the entire subtree for stackless traversal. Siblings are
// physically consecutive, children of different parents need not be.
struct Node
{
    unsigned first, end, child, next, lowKey, highKey;
};

struct Stats
{
    unsigned level[kBits + 1];
    unsigned tasks;
};

__global__ void initTree(Node *nodes, Stats *stats, unsigned n)
{
    *stats = {};
    stats->level[0] = 1;
    nodes[0] = {0, n, kNotFound, kNotFound, 0, (1u << (3 * kBits)) - 1};
}

// One warp per populated node. Only the seven internal boundaries require
// binary searches. Terminal nodes distribute their own queries, never ghosts.
__global__ void split(Node *nodes, Stats *stats, uint2 *tasks, const unsigned *keys,
                      unsigned level, unsigned begin, unsigned nextBegin, unsigned cap,
                      unsigned maxDepth)
{
    const unsigned idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (idx >= stats->level[level]) return;
    const unsigned lane = threadIdx.x & 31;
    const Node node = nodes[begin + idx];
    if (level == maxDepth || node.end - node.first <= cap)
    {
        const unsigned size = (node.end - node.first + 31) / 32;
        unsigned first = 0;
        if (lane == 0) first = atomicAdd(&stats->tasks, size);
        first = __shfl_sync(kWarp, first, 0);
        for (unsigned i = lane; i < size; i += 32)
        {
            const unsigned q = node.first + 32 * i;
            tasks[first + i] = make_uint2(q, min(q + 32, node.end));
        }
        return;
    }

    const unsigned width = 1u << (3 * (kBits - level - 1));
    const unsigned target = node.lowKey + lane * width;
    unsigned start = lane == 0 ? node.first : node.end;
    if (lane > 0 && lane < 8)
    {
        start = node.first;
        unsigned end = node.end;
        while (start < end)
        {
            const unsigned mid = start + (end - start) / 2;
            if (keys[mid] < target) start = mid + 1;
            else end = mid;
        }
    }
    const unsigned stop = __shfl_down_sync(kWarp, start, 1);
    const unsigned active = __ballot_sync(kWarp, lane < 8 && start < stop);
    const unsigned count = __popc(active);
    unsigned base = 0;
    if (lane == 0)
    {
        base = nextBegin + atomicAdd(&stats->level[level + 1], count);
        nodes[begin + idx].child = base;
    }
    base = __shfl_sync(kWarp, base, 0);
    if (lane < 8 && start < stop)
    {
        const unsigned rank = __popc(active & ((1u << lane) - 1));
        const unsigned next = rank + 1 == count ? node.next : base + rank + 1;
        nodes[base + rank] = {start, stop, kNotFound, next, target, target + width - 1};
    }
}

__device__ __forceinline__ bool intersects(const Node &node, unsigned low, unsigned high)
{
    // A Morton prefix is an axis-aligned cube. Dilated coordinates preserve
    // integer ordering independently on each axis, including clamped edges.
    #pragma unroll
    for (unsigned axis = 0; axis < 3; ++axis)
    {
        const unsigned mask = 0x09249249u << axis;
        if ((node.highKey & mask) < (low & mask) || (node.lowKey & mask) > (high & mask))
            return false;
    }
    return true;
}

__device__ __forceinline__ float gap(float p, float lo, float hi)
{
    return fmaxf(0.f, fmaxf(lo - p, p - hi));
}

// CSR rows need not start or end at an aligned address. Handle each partial
// vector with scalar stores and never overwrite a neighboring query's row.
struct RowWriter
{
    Offset cursor, aligned;
    uint3 pending;

    __device__ __forceinline__ void push(unsigned *out, unsigned id)
    {
        if (cursor < aligned) out[cursor] = id;
        else if ((cursor & 3) == 3)
            *reinterpret_cast<uint4 *>(out + cursor - 3) =
                make_uint4(pending.x, pending.y, pending.z, id);
        pending = make_uint3(pending.y, pending.z, id);
        ++cursor;
    }

    __device__ __forceinline__ void flush(unsigned *out) const
    {
        if (cursor <= aligned) return;
        const unsigned tail = cursor & 3;
        if (tail >= 1) out[cursor - 1] = pending.z;
        if (tail >= 2) out[cursor - 2] = pending.y;
        if (tail == 3) out[cursor - 3] = pending.x;
    }
};

template<bool Scatter>
__global__ void visitLeaves(const Node *nodes, const Stats *stats, const uint2 *tasks,
                            const float4 *sorted, float scale, float h2, float radius,
                            Offset *rows, unsigned *out)
{
    const unsigned idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (idx >= stats->tasks) return;
    const unsigned lane = threadIdx.x & 31;
    const uint2 task = tasks[idx];
    const bool valid = task.x + lane < task.y;
    const float4 q = sorted[valid ? task.x + lane : task.x];
    const unsigned row = __float_as_uint(q.w);
    [[maybe_unused]] RowWriter writer{};
    if constexpr (Scatter)
    {
        writer.cursor = rows[row];
        writer.aligned = (writer.cursor + 3) & ~3ull;
    }
    [[maybe_unused]] unsigned hits = 0;
    float3 lo = make_float3(q.x, q.y, q.z), hi = lo;
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
    {
        lo.x = fminf(lo.x, __shfl_xor_sync(kWarp, lo.x, delta));
        lo.y = fminf(lo.y, __shfl_xor_sync(kWarp, lo.y, delta));
        lo.z = fminf(lo.z, __shfl_xor_sync(kWarp, lo.z, delta));
        hi.x = fmaxf(hi.x, __shfl_xor_sync(kWarp, hi.x, delta));
        hi.y = fmaxf(hi.y, __shfl_xor_sync(kWarp, hi.y, delta));
        hi.z = fmaxf(hi.z, __shfl_xor_sync(kWarp, hi.z, delta));
    }

    // The expanded warp box covers every ghost required by these queries,
    // even for adjacent leaves with different depths. Only the final point
    // test uses the exact inclusive radius. Each leaf is visited at most once.
    const unsigned low = morton(make_float3(lo.x - radius, lo.y - radius, lo.z - radius), scale);
    const unsigned high = morton(make_float3(hi.x + radius, hi.y + radius, hi.z + radius), scale);
    const float cull = h2 * 1.0001f + kFloatSmall;
    unsigned current = 0;
    while (current != kNotFound)
    {
        const Node node = nodes[current];
        current = node.next;
        if (!intersects(node, low, high)) continue;
        if (node.child != kNotFound)
        {
            current = node.child;
            continue;
        }
        for (unsigned base = node.first; base < node.end; base += 32)
        {
            const unsigned i = base + lane;
            const float4 p = i < node.end ? sorted[i] : float4{};
            const float x = gap(p.x, lo.x, hi.x);
            const float y = gap(p.y, lo.y, hi.y);
            const float z = gap(p.z, lo.z, hi.z);
            unsigned keep = __ballot_sync(kWarp, i < node.end && x*x + y*y + z*z <= cull);
            while (keep)
            {
                const int src = __ffs(keep) - 1;
                keep &= keep - 1;
                const float4 b = make_float4(__shfl_sync(kWarp, p.x, src),
                                           __shfl_sync(kWarp, p.y, src),
                                           __shfl_sync(kWarp, p.z, src), 0.f);
                const float r2 = distance_square(q, b);
                const bool hit = r2 >= kFloatSmall && r2 <= h2;
                if constexpr (Scatter)
                {
                    const unsigned id = __shfl_sync(kWarp, __float_as_uint(p.w), src);
                    if (hit && valid) writer.push(out, id);
                }
                else hits += hit;
            }
        }
    }
    if (!valid) return;
    if constexpr (Scatter) writer.flush(out);
    else rows[row] = hits;
}

template<class T>
void allocate(T *&ptr, size_t n)
{
    CUDA_SAFE_CALL(cudaMalloc(&ptr, n * sizeof(T)));
}

} // namespace

struct TreeCuda::Impl
{
    unsigned n, cap, depth = 0, taskLimit;
    unsigned begin[kBits + 2]{};
    float scale, h2, radius;
    Node *nodes;
    Stats *stats;
    uint2 *tasks;
    float4 *sorted;
    unsigned *keys, *indices, *sortedKeys, *sortedIds;
    Offset *rows, size = 0, capacity = 0;
    unsigned *neighbors = nullptr;
    size_t scratchBytes;
    void *scratch;

    Impl(unsigned count, const SystemParameter &sys) : n(count), cap(leafCap()), h2(sys.kernel_2)
    {
        if (!n || n >= INT_MAX || !(h2 > 0.f) || !(sys.kernel > 0.f))
            throw std::invalid_argument("TreeCuda requires 0 < n < INT_MAX and a positive radius");
        const float extent = std::max({sys.world_size.x, sys.world_size.y, sys.world_size.z});
        float side = 1.5f * sys.kernel;
        while (side < extent && depth < kBits) { side *= 2.f; ++depth; }
        if (side < extent) throw std::invalid_argument("TreeCuda requires <= 1024 cells per axis");
        scale = 1024.f / side;
        radius = std::sqrt(h2 * 1.0001f + kFloatSmall);

        // Disjoint internal nodes at one level each own at least cap+1
        // particles. Bound the level queues without a host count readback.
        size_t total = 0, limit = 1;
        for (unsigned d = 0; d <= depth; ++d)
        {
            total += limit;
            if (total >= UINT_MAX) throw std::overflow_error("TreeCuda node index overflow");
            begin[d + 1] = static_cast<unsigned>(total);
            limit = std::min<size_t>(n, 8 * std::min<size_t>(limit, n / (cap + 1)));
            if (!limit) { depth = d; break; }
        }
        taskLimit = static_cast<unsigned>(std::min<size_t>(n, n / 32 + total));
        allocate(nodes, total);
        allocate(stats, 1);
        allocate(tasks, taskLimit);
        allocate(sorted, n);
        allocate(keys, n);
        allocate(indices, n);
        allocate(sortedKeys, n);
        allocate(sortedIds, n);
        allocate(rows, n + 1);
        CUDA_SAFE_CALL(cudaMemsetAsync(rows + n, 0, sizeof(Offset)));
        size_t sortBytes = 0, scanBytes = 0;
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(nullptr, sortBytes, keys, sortedKeys,
                                                      indices, sortedIds, n, 0, 3 * kBits));
        CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, rows, rows, n + 1));
        scratchBytes = std::max(sortBytes, scanBytes);
        CUDA_SAFE_CALL(cudaMalloc(&scratch, scratchBytes));
    }

    ~Impl()
    {
        cudaFree(scratch);
        cudaFree(neighbors);
        cudaFree(rows);
        cudaFree(sortedIds);
        cudaFree(sortedKeys);
        cudaFree(indices);
        cudaFree(keys);
        cudaFree(sorted);
        cudaFree(tasks);
        cudaFree(stats);
        cudaFree(nodes);
    }

    void run(const float4 *positions)
    {
        timing::phase(timing::Build);
        const unsigned blocks = (n + kThreads - 1) / kThreads;
        encode<<<blocks, kThreads>>>(positions, n, scale, keys, indices);
        size_t bytes = scratchBytes;
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, sortedKeys,
                                                      indices, sortedIds, n, 0, 3 * kBits));
        reorder<<<blocks, kThreads>>>(positions, n, sortedIds, sorted);
        initTree<<<1, 1>>>(nodes, stats, n);
        constexpr unsigned warps = kThreads / 32;
        for (unsigned d = 0; d <= depth; ++d)
        {
            const unsigned limit = begin[d + 1] - begin[d];
            split<<<(limit + warps - 1) / warps, kThreads>>>(
                nodes, stats, tasks, sortedKeys, d, begin[d], begin[d + 1], cap, depth);
        }
        CUDA_SAFE_CALL(cudaGetLastError());

        timing::phase(timing::Count);
        const unsigned grid = (taskLimit + warps - 1) / warps;
        visitLeaves<false><<<grid, kThreads>>>(nodes, stats, tasks, sorted, scale, h2, radius,
                                              rows, nullptr);
        CUDA_SAFE_CALL(cudaGetLastError());

        timing::phase(timing::Scan);
        bytes = scratchBytes;
        // The final input element is excluded from every prefix, so the
        // previous total in rows[n] does not need clearing between frames.
        CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(scratch, bytes, rows, rows, n + 1));
        CUDA_SAFE_CALL(cudaMemcpyAsync(&size, rows + n, sizeof(size), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaStreamSynchronize(0));
        if (size > capacity)
        {
            if (neighbors) CUDA_SAFE_CALL(cudaFree(neighbors));
            capacity = size + std::min<Offset>(size / 32, 1ull << 26);
            allocate(neighbors, capacity);
        }
        timing::phase(timing::Scatter);
        visitLeaves<true><<<grid, kThreads>>>(nodes, stats, tasks, sorted, scale, h2, radius,
                                             rows, neighbors);
        CUDA_SAFE_CALL(cudaGetLastError());
    }
};

TreeCuda::TreeCuda(unsigned n, const SystemParameter &sys) : impl_(new Impl(n, sys)) {}
TreeCuda::~TreeCuda() { delete impl_; }
void TreeCuda::search(const float4 *positions) { impl_->run(positions); }
const unsigned long long *TreeCuda::offsets() const { return impl_->rows; }
const unsigned *TreeCuda::ids() const { return impl_->neighbors; }
unsigned long long TreeCuda::edges() const { return impl_->size; }

} // namespace sph
