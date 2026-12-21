// CUDA adaptation of PeriDyno's GL_ParticleFluid reshuffle (6bb01b4).
// Its 0.005 spatial quantization is independent of the SPH support radius.
#include "morton.h"
#include "particle/particle_buffer.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cfloat>
#include <climits>
#include <stdexcept>

namespace sph {
namespace {
constexpr unsigned kThreads = 64;

struct LowerCorner
{
    __host__ __device__ float4 operator()(float4 a, float4 b) const
    {
        return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), 0.f);
    }
};

__device__ __forceinline__ unsigned spread(unsigned x)
{
    // ParticleSystemHelper.cu shifts unsigned 32-bit OcIndex expressions
    // before widening to OcKey. Thus only the low 32 Morton bits survive.
    x &= 0x7ffu;
    x = (x | (x << 16)) & 0x070000ffu;
    x = (x | (x << 8)) & 0x0700f00fu;
    x = (x | (x << 4)) & 0x430c30c3u;
    return (x | (x << 2)) & 0x49249249u;
}

__global__ void makeKeys(const float4 *pos, const float4 *lower, unsigned n,
                         unsigned *keys, unsigned *indices)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float4 p = pos[i], lo = *lower;
    // Preserve upstream round-to-nearest division even under --use_fast_math.
    const unsigned x = __float2uint_rz(__fdiv_rn(p.x - lo.x, 0.005f));
    const unsigned y = __float2uint_rz(__fdiv_rn(p.y - lo.y, 0.005f));
    const unsigned z = __float2uint_rz(__fdiv_rn(p.z - lo.z, 0.005f));
    keys[i] = spread(x) | (spread(y) << 1) | (spread(z) << 2);
    indices[i] = i;
}

__global__ void gather(ParticleBufferList src, ParticleBufferList dst,
                       const unsigned *sortedIndices, unsigned n)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned j = sortedIndices[i];
    // Carry all live fields, including position.w (audit label during checks).
    // Acceleration aliases both buffers and the next force pass overwrites it.
    dst.position_d[i] = src.position_d[j];
    dst.velocity[i] = src.velocity[j];
    dst.evaluated_velocity[i] = src.evaluated_velocity[j];
}
} // namespace

PeriMorton::PeriMorton(unsigned n) : n_(n)
{
    if (!n || n > INT_MAX)
        throw std::invalid_argument("PeriMorton requires a positive signed 32-bit particle count");
    CUDA_SAFE_CALL(cudaMalloc(&lower_, sizeof(float4)));
    CUDA_SAFE_CALL(cudaMalloc(&keys_, n * sizeof(unsigned)));
    CUDA_SAFE_CALL(cudaMalloc(&sortedKeys_, n * sizeof(unsigned)));
    CUDA_SAFE_CALL(cudaMalloc(&indices_, n * sizeof(unsigned)));
    CUDA_SAFE_CALL(cudaMalloc(&sortedIndices_, n * sizeof(unsigned)));

    std::size_t reduceBytes = 0, sortBytes = 0;
    CUDA_SAFE_CALL(cub::DeviceReduce::Reduce(
        nullptr, reduceBytes, static_cast<const float4 *>(nullptr), lower_, n_,
        LowerCorner{}, make_float4(FLT_MAX, FLT_MAX, FLT_MAX, 0.f)));
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(
        nullptr, sortBytes, keys_, sortedKeys_, indices_, sortedIndices_, n_));
    bytes_ = reduceBytes > sortBytes ? reduceBytes : sortBytes;
    CUDA_SAFE_CALL(cudaMalloc(&scratch_, bytes_));
}

PeriMorton::~PeriMorton()
{
    CUDA_SAFE_CALL(cudaFree(scratch_));
    CUDA_SAFE_CALL(cudaFree(sortedIndices_));
    CUDA_SAFE_CALL(cudaFree(indices_));
    CUDA_SAFE_CALL(cudaFree(sortedKeys_));
    CUDA_SAFE_CALL(cudaFree(keys_));
    CUDA_SAFE_CALL(cudaFree(lower_));
}

void PeriMorton::sort(ParticleBufferObject &particles, ParticleBufferObject &alternate)
{
    if (&particles == &alternate || particles.get_capacity() < n_ || alternate.get_capacity() < n_)
        throw std::invalid_argument("PeriMorton needs two distinct particle buffers of sufficient size");

    const float4 *pos = particles.get_buff_list().position_d;
    auto bytes = bytes_;
    CUDA_SAFE_CALL(cub::DeviceReduce::Reduce(
        scratch_, bytes, pos, lower_, n_, LowerCorner{}, make_float4(FLT_MAX, FLT_MAX, FLT_MAX, 0.f)));
    const unsigned blocks = (n_ + kThreads - 1) / kThreads;
    makeKeys<<<blocks, kThreads>>>(pos, lower_, n_, keys_, indices_);
    CUDA_SAFE_CALL(cudaGetLastError());
    bytes = bytes_;
    CUDA_SAFE_CALL(cub::DeviceRadixSort::SortPairs(
        scratch_, bytes, keys_, sortedKeys_, indices_, sortedIndices_, n_));
    gather<<<blocks, kThreads>>>(particles.get_buff_list(), alternate.get_buff_list(), sortedIndices_, n_);
    CUDA_SAFE_CALL(cudaGetLastError());
    particles.swapObj(alternate);
}

} // namespace sph
