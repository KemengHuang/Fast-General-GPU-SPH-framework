#pragma once

#include "params.h"
#include "core/cuda_call_check.h"
#include <cstdint>

namespace cudadem::lbvh {
// Extracted from GRANIT's lbvh_sph.cuh by CMake. See granit/LICENSE.
#include "granit_csr.cuh"
} // namespace cudadem::lbvh

namespace sph {

// The caller clears n+1 counts before counting, then initializes the fill
// cursors from the exclusive sum. Both passes consume the same pair buffer.
inline void countPairRows(const cudadem::ContactPair *pairs, int pairCount,
                          unsigned long long *rows, cudaStream_t stream)
{
    if (!pairCount) return;
    constexpr int threads = 256;
    cudadem::lbvh::sph_count_rows_kernel<<<1 + (pairCount - 1) / threads, threads, 0, stream>>>(
        pairs, pairCount, reinterpret_cast<uint64_t *>(rows));
    CUDA_SAFE_CALL(cudaGetLastError());
}

inline void fillPairRows(const cudadem::ContactPair *pairs, int pairCount,
                         unsigned long long *cursor, unsigned *ids, cudaStream_t stream)
{
    if (!pairCount) return;
    constexpr int threads = 256;
    cudadem::lbvh::sph_fill_rows_kernel<<<1 + (pairCount - 1) / threads, threads, 0, stream>>>(
        pairs, pairCount, reinterpret_cast<uint64_t *>(cursor), reinterpret_cast<int32_t *>(ids));
    CUDA_SAFE_CALL(cudaGetLastError());
}

namespace {

__global__ void checkPairRowsKernel(unsigned n, const unsigned long long *offsets,
                                    const unsigned long long *cursor, unsigned *ids, unsigned *error)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto end = offsets[i + 1];
    if (cursor[i] == end) return;
    atomicExch(error, 1u);
    // These cursors are absolute offsets. Keep unwritten slots harmless
    // while the sticky validation error propagates to the final report.
    const auto first = cursor[i] < offsets[i] ? offsets[i] : cursor[i];
    for (auto k = first; k < end; ++k) ids[k] = i;
}

} // namespace

inline void checkPairRows(unsigned n, const unsigned long long *offsets,
                          const unsigned long long *cursor, unsigned *ids, unsigned *error,
                          cudaStream_t stream)
{
    if (!n) return;
    constexpr unsigned threads = 256;
    checkPairRowsKernel<<<1 + (n - 1) / threads, threads, 0, stream>>>(n, offsets, cursor, ids, error);
    CUDA_SAFE_CALL(cudaGetLastError());
}

} // namespace sph
