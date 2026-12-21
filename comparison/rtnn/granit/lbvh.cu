// GRANIT CUDA LBVH backend. The generated header contains the original
// Karras tree builder, propagation, and SPH traversal. See granit/LICENSE.
#include "lbvh.h"
#if GSPH_GRANIT_SINGLE_PASS
#include "params.h"
#else
#include "append.cuh"
#endif
#include "core/cuda_call_check.h"
#include "../sph_pair.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <math_constants.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <stdexcept>

namespace cudadem::lbvh {
#include "granit_lbvh_kernels.cuh"
#include "lbvh_leaf_bounds.cuh"
} // namespace cudadem::lbvh

namespace sph {
namespace {

namespace tree = cudadem::lbvh;
constexpr int threads = 256;

template<class T>
struct DeviceStorage
{
    T *p = nullptr;
    DeviceStorage() = default;
    DeviceStorage(const DeviceStorage &) = delete;
    DeviceStorage &operator=(const DeviceStorage &) = delete;
    ~DeviceStorage() { if (p) cudaFree(p); }
    void allocate(size_t size) { CUDA_SAFE_CALL(cudaMalloc(&p, size * sizeof(T))); }
};

// Replace thrust::sequence and derive the support_extent field that GRANIT
// normally receives from its material kernels. The upstream leaf scale is 1/2.
__global__ void prepare(const float *lengths, float cutoff, float *support, uint32_t *indices, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    support[i] = cutoff * lengths[i];
    if (indices) indices[i] = i;
}

} // namespace

struct GranitLbvh::Impl
{
    int n = 0;
    DeviceStorage<tree::LBVHNode> nodes;
    DeviceStorage<tree::LBVHAABB> boxes, domain;
    DeviceStorage<uint32_t> keys, sortedKeys, indices, order;
    DeviceStorage<unsigned long long> unique;
    DeviceStorage<float> support;
    DeviceStorage<int32_t> flags;
    DeviceStorage<unsigned char> scratch;
    size_t bytes = 0;
    tree::LBVHAABB seed{};

    explicit Impl(unsigned count)
    {
        if (!count || count > (INT_MAX - threads) / 2)
            throw std::invalid_argument("Invalid GRANIT LBVH particle count");
        n = static_cast<int>(count);
        if (n == 1) return;
        nodes.allocate(2*n - 1);
        boxes.allocate(2*n - 1);
        domain.allocate(1);
        keys.allocate(n);
        sortedKeys.allocate(n);
        unique.allocate(n);
        indices.allocate(n);
        order.allocate(n);
        support.allocate(n);
        flags.allocate(n - 1);
        seed.lower = make_float4(1.e30f, 1.e30f, 1.e30f, 0.f);
        seed.upper = make_float4(-1.e30f, -1.e30f, -1.e30f, 0.f);
        size_t reduceBytes = 0, sortBytes = 0;
        CUDA_SAFE_CALL(cub::DeviceReduce::Reduce(nullptr, reduceBytes,
            static_cast<const tree::LBVHAABB *>(boxes.p + n - 1), domain.p, n,
            tree::AABBMergeOp(), seed));
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(nullptr, sortBytes,
            keys.p, sortedKeys.p, indices.p, order.p, n, 0, 32));
        bytes = std::max(reduceBytes, sortBytes);
        scratch.allocate(bytes);
    }
};

GranitLbvh::GranitLbvh(unsigned count) : impl_(std::make_unique<Impl>(count)) {}
GranitLbvh::~GranitLbvh() = default;

void GranitLbvh::build(const GranitParams &params, bool refit, cudaStream_t stream)
{
    auto &g = *impl_;
    const int n = g.n;
    if (n < 2) return;
    const auto &in = params.input;
    const int blocks = (n + threads - 1) / threads;
    prepare<<<blocks, threads, 0, stream>>>(in.smoothing_length, in.kernel_cutoff_factor,
                                           g.support.p, refit ? nullptr : g.indices.p, n);
    if (!refit)
    {
        tree::init_nodes_kernel<<<(2*n - 2 + threads) / threads, threads, 0, stream>>>(
            g.nodes.p, 2*n - 1);
        tree::lbvh_compute_aabbs_kernel<<<blocks, threads, 0, stream>>>(
            in.pos_x, in.pos_y, in.pos_z, g.support.p, g.boxes.p, n, n-1, 0.5f);
        CUDA_SAFE_CALL(cub::DeviceReduce::Reduce(g.scratch.p, g.bytes,
            static_cast<const tree::LBVHAABB *>(g.boxes.p + n - 1), g.domain.p,
            n, tree::AABBMergeOp(), g.seed, stream));
        tree::lbvh_compute_morton_codes_kernel<<<blocks, threads, 0, stream>>>(
            g.boxes.p, g.keys.p, n, n-1, g.domain.p);
        CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(g.scratch.p, g.bytes,
            g.keys.p, g.sortedKeys.p, g.indices.p, g.order.p, n, 0, 32, stream));
    }
    tree::lbvh_refresh_leaf_aabbs_kernel<<<blocks, threads, 0, stream>>>(
        in.pos_x, in.pos_y, in.pos_z, g.support.p, g.order.p, g.boxes.p, n, n-1, 0.f, 0.5f);
    if (!refit)
    {
        tree::lbvh_construct_leaves_kernel<<<blocks, threads, 0, stream>>>(
            g.order.p, g.nodes.p, n, n-1);
        tree::lbvh_make_unique_codes_kernel<<<blocks, threads, 0, stream>>>(
            g.sortedKeys.p, g.unique.p, n);
        tree::lbvh_construct_internal_nodes_kernel<unsigned long long>
            <<<(n - 2 + threads) / threads, threads, 0, stream>>>(
                g.unique.p, g.nodes.p, g.boxes.p, n);
    }
    CUDA_SAFE_CALL(cudaMemsetAsync(g.flags.p, 0, size_t(n-1) * sizeof(int32_t), stream));
    tree::lbvh_propagate_aabbs_kernel<<<blocks, threads, 0, stream>>>(
        g.nodes.p, g.boxes.p, g.flags.p, n-1, n);
    CUDA_SAFE_CALL(cudaGetLastError());
}

void GranitLbvh::launch(const GranitParams &params, cudaStream_t stream)
{
    auto &g = *impl_;
    if (g.n < 2) return;
    const auto &in = params.input;
    tree::sph_find_pairs_kernel<<<(g.n + threads - 1) / threads, threads, 0, stream>>>(
        in.pos_x, in.pos_y, in.pos_z, in.smoothing_length, g.nodes.p, g.boxes.p, g.order.p,
#if GSPH_GRANIT_SINGLE_PASS
        params.pairs, params.count, params.capacity, g.n, g.n, in.kernel_cutoff_factor, in.skin,
        reinterpret_cast<int32_t *>(params.error));
#else
        params, g.n, g.n, in.kernel_cutoff_factor, in.skin, params.error);
#endif
    CUDA_SAFE_CALL(cudaGetLastError());
}

} // namespace sph
