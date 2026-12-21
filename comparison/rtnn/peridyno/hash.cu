#include "hash.h"
#include "core/cuda_call_check.h"
#include "core/cuda_math.cuh"
#include "gpu_timing.h"

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace sph {
namespace peri {

using Offset = unsigned long long;
constexpr int INVALID = -1;
constexpr int kThreads = 64;  // PeriDyno src/Core/Typedef.inl

struct Fluid { using Coord = float4; };
template<class T> using GridHash = PeriGrid;

// Minimal device views for the extracted PeriDyno kernels. The particle
// array belongs to the solver. Each query writes its own packed CSR row.
template<class T>
struct DArray
{
    using Element = std::conditional_t<std::is_same_v<T, float4>, const T, T>;
    Element *data;
    int length;
    __device__ int size() const { return length; }
    __device__ Element &operator[](int i) const { return data[i]; }
};

template<class T>
struct List
{
    unsigned *out;
    Offset cursor;
    __device__ void insert(T id) { out[cursor++] = static_cast<unsigned>(id); }
};

template<class T>
struct DArrayList
{
    const Offset *offset;
    unsigned *out;
    __device__ List<T> operator[](int i) const { return {out, offset[i]}; }
};

#include "peridyno_kernels.cuh"

template<bool Minimum>
struct Bound
{
    __host__ __device__ float combine(float a, float b) const
    {
        return Minimum ? fminf(a, b) : fmaxf(a, b);
    }
    __host__ __device__ float4 operator()(float4 a, float4 b) const
    {
        return make_float4(combine(a.x, b.x), combine(a.y, b.y), combine(a.z, b.z), 0.f);
    }
};

// Match GridHash::setSpace after expanding the particle bounds by h on
// both sides. Add the two extra padding cells per side from that function.
int dimension(float lo, float hi, float h)
{
    const float cells = std::ceil(((hi + h) - (lo - h)) / h);
    if (!(cells >= 0.f && cells < float(INT_MAX)))
        throw std::overflow_error("Invalid PeriDyno hash extent");
    return std::max(1, static_cast<int>(cells)) + 4;
}

int volume(int x, int y, int z)
{
    if (x > INT_MAX / y / z) throw std::overflow_error("PeriDyno grid exceeds signed indexing");
    return x * y * z;
}

} // namespace peri

struct PeriHash::Impl
{
    int n, blocks, capacity;
    float h, h2;
    PeriGrid grid{};
    float4 *limits = nullptr;
    void *scratch = nullptr;
    size_t scratchBytes = 0;
    peri::Offset *rows = nullptr;
    peri::Offset size = 0, reserved = 0;
    unsigned *neighbors = nullptr;

    template<bool Minimum>
    void reduce(void *temp, size_t &bytes, const float4 *positions)
    {
        const float v = Minimum ? FLT_MAX : -FLT_MAX;
        CUDA_SAFE_CALL(cub::DeviceReduce::Reduce(
            temp, bytes, positions, limits + (Minimum ? 0 : 1), n, peri::Bound<Minimum>{},
            make_float4(v, v, v, 0.f)));
    }

    Impl(unsigned count, const SystemParameter &s) : h(s.kernel), h2(s.kernel_2)
    {
        if (!count || count > INT_MAX || !(h > 0.f && h2 > 0.f))
            throw std::invalid_argument("Invalid PeriDyno particle count or radius");
        n = static_cast<int>(count);
        blocks = 1 + (n - 1) / peri::kThreads;
        // Allocate once for the whole scene. The active extent still follows
        // the particles, with two spare cells for FP32 boundary rounding.
        capacity = peri::volume(peri::dimension(0, s.world_size.x, h) + 2,
                                peri::dimension(0, s.world_size.y, h) + 2,
                                peri::dimension(0, s.world_size.z, h) + 2);
        // PeriDyno floors FP32 (x - lo) / ds. Rounding near both ends of
        // a cell can put a supported pair two buckets apart. Bound the
        // error of subtraction and fast division at the largest grid
        // coordinate, with a margin for both endpoints. Only the broad
        // phase uses the enlarged width. The final test still uses h2.
        const float extent = std::max({s.world_size.x, s.world_size.y, s.world_size.z});
        const float maxCell = std::ceil(extent / h) + 8.f;
        grid.ds = h * (1.f + 8.f * FLT_EPSILON * maxCell);
        grid.particle_num = n;
        CUDA_SAFE_CALL(cudaMalloc(&grid.index, capacity * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&grid.counter, capacity * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&grid.ids, n * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc(&limits, 2 * sizeof(float4)));
        CUDA_SAFE_CALL(cudaMalloc(&rows, (size_t(n) + 1) * sizeof(*rows)));
        CUDA_SAFE_CALL(cudaMemset(rows, 0, sizeof(*rows)));
        size_t low = 0, high = 0, index = 0, prefix = 0;
        reduce<true>(nullptr, low, nullptr);
        reduce<false>(nullptr, high, nullptr);
        CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(nullptr, index, grid.index, grid.index, capacity));
        CUDA_SAFE_CALL(cub::DeviceScan::InclusiveSum(nullptr, prefix, rows + 1, rows + 1, n));
        scratchBytes = std::max({low, high, index, prefix});
        CUDA_SAFE_CALL(cudaMalloc(&scratch, scratchBytes));
    }

    ~Impl()
    {
        if (neighbors) cudaFree(neighbors);
        cudaFree(rows);
        cudaFree(scratch);
        cudaFree(limits);
        cudaFree(grid.ids);
        cudaFree(grid.counter);
        cudaFree(grid.index);
    }
};

PeriHash::PeriHash(unsigned n, const SystemParameter &s) : impl_(std::make_unique<Impl>(n, s)) {}
PeriHash::~PeriHash() = default;

void PeriHash::build(const float4 *positions)
{
    auto &p = *impl_;
    auto &g = p.grid;
    timing::phase(timing::Build);
    size_t bytes = p.scratchBytes;
    p.reduce<true>(p.scratch, bytes, positions);
    bytes = p.scratchBytes;
    p.reduce<false>(p.scratch, bytes, positions);
    float4 bounds[2];
    CUDA_SAFE_CALL(cudaMemcpy(bounds, p.limits, sizeof(bounds), cudaMemcpyDeviceToHost));
    const auto lo = bounds[0], hi = bounds[1];
    const float h = g.ds;
    g.lo = make_float3((lo.x - h) - 2*h, (lo.y - h) - 2*h, (lo.z - h) - 2*h);
    g.nx = peri::dimension(lo.x, hi.x, h);
    g.ny = peri::dimension(lo.y, hi.y, h);
    g.nz = peri::dimension(lo.z, hi.z, h);
    g.num = peri::volume(g.nx, g.ny, g.nz);
    if (g.num > p.capacity) throw std::runtime_error("PeriDyno grid exceeds the scene extent");

    // All particles fit inside the padded dynamic box, hence the final
    // particle count is n and does not require a second sum of the histogram.
    CUDA_SAFE_CALL(cudaMemsetAsync(g.index, 0, g.num * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemsetAsync(g.counter, 0, g.num * sizeof(int)));
    const peri::DArray<float4> points{positions, p.n};
    peri::K_CalculateParticleNumber<peri::Fluid><<<p.blocks, peri::kThreads>>>(g, points);
    CUDA_SAFE_CALL(cudaGetLastError());
    bytes = p.scratchBytes;
    CUDA_SAFE_CALL(cub::DeviceScan::ExclusiveSum(p.scratch, bytes, g.index, g.index, g.num));
    peri::K_ConstructHashTable<peri::Fluid><<<p.blocks, peri::kThreads>>>(g, points);
    CUDA_SAFE_CALL(cudaGetLastError());
}

void PeriHash::search(const float4 *positions)
{
    build(positions);
    auto &p = *impl_;
    const peri::DArray<float4> points{positions, p.n};
    const peri::DArray<peri::Offset> counts{p.rows + 1, p.n};
    timing::phase(timing::Count);
    peri::K_CalNeighborSize<float, float4, peri::Fluid><<<p.blocks, peri::kThreads>>>(
        counts, points, points, p.grid, p.h2);
    CUDA_SAFE_CALL(cudaGetLastError());

    timing::phase(timing::Scan);
    size_t bytes = p.scratchBytes;
    CUDA_SAFE_CALL(cub::DeviceScan::InclusiveSum(p.scratch, bytes, p.rows + 1, p.rows + 1, p.n));
    CUDA_SAFE_CALL(cudaMemcpy(&p.size, p.rows + p.n, sizeof(p.size), cudaMemcpyDeviceToHost));
    if (p.size > p.reserved)
    {
        if (p.neighbors) CUDA_SAFE_CALL(cudaFree(p.neighbors));
        p.reserved = p.size + p.size / 16;
        CUDA_SAFE_CALL(cudaMalloc(&p.neighbors, p.reserved * sizeof(unsigned)));
    }
    timing::phase(timing::Scatter);
    if (!p.size) return;
    const peri::DArrayList<int> lists{p.rows, p.neighbors};
    peri::K_GetNeighborElements<float, float4, peri::Fluid><<<p.blocks, peri::kThreads>>>(
        lists, points, points, p.grid, p.h2);
    CUDA_SAFE_CALL(cudaGetLastError());
}

PeriGrid PeriHash::grid() const { return impl_->grid; }
const unsigned long long *PeriHash::offsets() const { return impl_->rows; }
const unsigned *PeriHash::ids() const { return impl_->neighbors; }
unsigned long long PeriHash::edges() const { return impl_->size; }

} // namespace sph
