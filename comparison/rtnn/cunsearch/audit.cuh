#pragma once

// Optional single-step audit. Disabled for all performance runs. A sorted
// row maps to the corresponding input index, even for coincident points.
#include "core/cuda_call_check.h"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sph::audit {

__global__ void tag(float4 *positions, unsigned n)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // All backends replace w in the density pass.
    if (i < n) positions[i].w = __uint_as_float(i);
}

__global__ void unpack(const float4 *positions, unsigned *input, unsigned n)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) input[i] = __float_as_uint(positions[i].w);
}

struct Row
{
    unsigned input, count;
    unsigned long long sum;
};

__device__ __forceinline__ unsigned long long mixId(unsigned id)
{
    unsigned long long x = id + 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__global__ void fingerprint(const unsigned long long *offsets, const unsigned *ids,
                            const unsigned *input, Row *rows, unsigned n)
{
    const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const unsigned lane = threadIdx.x % 32;
    unsigned long long sum = 0;
    for (auto k = offsets[i] + lane; k < offsets[i + 1]; k += 32)
    {
        const unsigned j = ids[k];
        if (j >= n || i == j) __trap();
        // Sum a 64-bit mix of input IDs to ignore the enumeration order.
        sum += mixId(input[j]);
    }
    for (int d = 16; d; d /= 2) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) rows[i] = {input[i], unsigned(offsets[i + 1] - offsets[i]), sum};
}

class Rows
{
    unsigned *input_ = nullptr;
    const wchar_t *path_ = _wgetenv(L"GSPH_AUDIT_IDS");
    unsigned n_;
public:
    explicit Rows(unsigned n) : n_(n)
    {
        if (path_) CUDA_SAFE_CALL(cudaMalloc(&input_, n * sizeof(unsigned)));
    }
    ~Rows() { if (input_) cudaFree(input_); }

    void before(float4 *pos) const
    {
        if (input_) tag<<<1 + (n_ - 1) / 256, 256>>>(pos, n_);
    }

    void after(const float4 *pos) const
    {
        if (input_) unpack<<<1 + (n_ - 1) / 256, 256>>>(pos, input_, n_);
    }

    void write(const unsigned long long *offsets, const unsigned *ids) const
    {
        if (!input_) return;
        static_assert(sizeof(Row) == 16);
        std::vector<Row> rows(n_);
        Row *device;
        CUDA_SAFE_CALL(cudaMalloc(&device, n_ * sizeof(Row)));
        fingerprint<<<1 + (n_ - 1) / 4, 128>>>(offsets, ids, input_, device, n_);
        CUDA_SAFE_CALL(cudaMemcpy(rows.data(), device, n_ * sizeof(Row), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaFree(device));
        writeRows(rows);
    }

    const unsigned *input() const { return input_; }

    void writeRows(const std::vector<Row> &rows) const
    {
        if (!input_) return;
        if (rows.size() != n_) throw std::runtime_error("Incomplete row audit");
        using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
        File out(_wfopen(path_, L"wbx"), &std::fclose);
        if (!out || std::fwrite(rows.data(), sizeof(Row), n_, out.get()) != n_
            || std::fclose(out.release()))
            throw std::runtime_error("Cannot save CSR row fingerprints");
    }
};

} // namespace sph::audit
